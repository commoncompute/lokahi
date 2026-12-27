// Metal backend for decoders (Gemma 3, Gemma 4, the Llama family, DeepSeek and
// Qwen3.5).
//
// One serial compute encoder per command buffer runs a whole prefill (all
// chunks) or one decode step: embedding, every layer, the last-row
// vocabulary projection, and device-side argmax or seeded sampling.
// Generation keeps two decode steps in flight; each step reads the previous
// token from GPU memory, so the host never sits on the critical path between
// tokens.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include "metal/metal_decoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <unistd.h>

#include "common.h"
#include "decoder_kernels_source.h"
#include "kv_spill.h"
#include "metal/metal_common.h"
#include "metal/gpu_cores.h"
#include "metal/metal_paged_kv.h"
#include "metal/metal_weight_io.h"
#include "thread_pool.h"
#include "turboquant_attention_source.h"
#if defined(LOKAHI_HAS_PRECOMPILED_METALLIB)
#include <dispatch/dispatch.h>
#include "decoder_kernels_30_metallib.h"
#include "decoder_kernels_31_metallib.h"
#include "turboquant_attention_30_metallib.h"
#endif

@interface LokahiBufferReservation : NSObject {
 @public
  lokahi::ByteBudget::Lease lease;
}
@end

@implementation LokahiBufferReservation
@end

@interface LokahiMappedFileOwner : NSObject {
 @public
  std::shared_ptr<lokahi::MappedFile> file;
}
@end

@implementation LokahiMappedFileOwner
@end

namespace lokahi {

MetalDeviceProfile query_metal_device_profile(id<MTLDevice> device) {
  MetalDeviceProfile p;
  p.gpu_cores = gpu_core_count();
  p.apple_family = 7;
  if (device != nil) {
    // MTLGPUFamilyApple7 = 1007 (M1) through Apple11 = 1011 (M6 2nm N2).
    // Querying numerically keeps builds compatible with older macOS SDK headers
    // while detecting M5/M6 capabilities at runtime.
    for (int fam = 7; fam <= 12; ++fam) {
      if ([device supportsFamily:static_cast<MTLGPUFamily>(1000 + fam)]) {
        p.apple_family = fam;
      }
    }
  }
  p.has_dynamic_caching = p.apple_family >= 9;
  p.supports_bfloat_mma = p.apple_family >= 9;
  p.has_gpu_neural_accelerators = p.apple_family >= 10;
  return p;
}

id<MTLBuffer> allocate_metal_buffer(id<MTLDevice> device, size_t bytes, MTLResourceOptions options) {
  const auto& account = inference_budget();
  if (!account) return [device newBufferWithLength:bytes options:options];
  auto* reservation = [LokahiBufferReservation new];
  reservation->lease = ByteBudget::Lease(account, page_aligned_bytes(bytes));
  id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:options];
  if (buffer != nil) {
    static char reservation_key;
    objc_setAssociatedObject(buffer, &reservation_key, reservation, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  }
  return buffer;
}

std::string ns_error(NSError* error) {
  return error ? std::string([[error localizedDescription] UTF8String]) : std::string("unknown error");
}

namespace {

uint64_t fnv1a_bytes(const char* data, size_t len, uint64_t seed = 14695981039346656037ull) {
  uint64_t h = seed;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<unsigned char>(data[i]);
    h *= 1099511628211ull;
  }
  return h;
}

std::string shader_build_digest() {
  static const std::string digest = [] {
    uint64_t h = fnv1a_bytes(kDecoderKernelSource, std::strlen(kDecoderKernelSource));
    h = fnv1a_bytes(kTurboQuantAttentionSource, std::strlen(kTurboQuantAttentionSource), h);
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
  }();
  return digest;
}

std::string sanitize_slug(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
      out.push_back(c);
    } else if (!out.empty() && out.back() != '_') {
      out.push_back('_');
    }
  }
  return out.empty() ? "metal" : out;
}

std::mutex g_metal_cache_mutex;
std::set<uint64_t> g_verified_layout_devices;
std::unordered_map<uint64_t, MetalCompileResult> g_decoder_libraries;
std::unordered_map<std::string, MetalCompileResult> g_paged_libraries;

struct PipelineCacheState {
  struct DeviceArchive {
    id<MTLBinaryArchive> archive = nil;
    std::string path;
    bool loaded_from_disk = false;
    bool dirty = false;
  };
  std::mutex mutex;
  std::unordered_map<uint64_t, DeviceArchive> archives;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
  std::unordered_map<uint64_t, std::vector<MTLComputePipelineDescriptor*>> device_descriptors;
};

PipelineCacheState& pipeline_cache_state() {
  static auto* state = new PipelineCacheState();
  return *state;
}

}  // namespace

void check_fragment_layout(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library) {
  const uint64_t dev_id = static_cast<uint64_t>([device registryID]);
  {
    std::lock_guard<std::mutex> lock(g_metal_cache_mutex);
    if (g_verified_layout_devices.count(dev_id) != 0) return;
  }
  id<MTLComputePipelineState> probe =
      MetalPipelineCache::shared().get_or_compile(device, library, "decoder", "simdgroup_layout_probe");
  id<MTLBuffer> out = allocate_metal_buffer(device, 192 * sizeof(float), MTLResourceStorageModeShared);
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:probe];
  [enc setBuffer:out offset:0 atIndex:0];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  end_encoding(enc);
  [cb commit];
  [cb waitUntilCompleted];
  bool matches = cb.status == MTLCommandBufferStatusCompleted;
  const float* got = static_cast<const float*>(out.contents);
  for (int lane = 0; matches && lane < 32; ++lane) {
    const int row = (lane / 4 & 4) + lane / 2 % 4;
    const int col = (lane / 4 & 2) * 2 + lane % 2 * 2;
    for (int j = 0; j < 2; ++j) {
      const float want = static_cast<float>(row * 8 + col + j);
      if (got[lane * 6 + j] != want || got[lane * 6 + 2 + j] != want || got[lane * 6 + 4 + j] != want) matches = false;
    }
  }
  LK_CHECK(matches, std::string("metal: ") + [[device name] UTF8String] +
                        " holds simdgroup matrix elements in a layout the kernels do not assume; use --backend cpu");
  std::lock_guard<std::mutex> lock(g_metal_cache_mutex);
  g_verified_layout_devices.insert(dev_id);
}

MetalCompileResult compile_kernels_cached(id<MTLDevice> device) {
  const uint64_t dev_id = static_cast<uint64_t>([device registryID]);
  {
    std::lock_guard<std::mutex> lock(g_metal_cache_mutex);
    auto it = g_decoder_libraries.find(dev_id);
    if (it != g_decoder_libraries.end() && it->second.library != nil) {
      MetalCompileResult hit = it->second;
      hit.cache_hit = true;
      return hit;
    }
  }
  const MetalDeviceProfile profile = query_metal_device_profile(device);
  MetalCompileResult res;
  NSError* error = nil;
#if defined(LOKAHI_HAS_PRECOMPILED_METALLIB)
  auto load_metallib = [&](const unsigned char* bytes, size_t size) -> id<MTLLibrary> {
    dispatch_data_t data = dispatch_data_create(bytes, size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    if (!data) return nil;
    NSError* err = nil;
    return [device newLibraryWithData:data error:&err];
  };
  if (profile.supports_bfloat_mma) {
    res.library = load_metallib(kDecoderMetallib31, kDecoderMetallib31_size);
  }
  if (res.library == nil) {
    res.library = load_metallib(kDecoderMetallib30, kDecoderMetallib30_size);
  }
  if (res.library != nil) {
    res.metallib_hit = true;
  }
#endif
  if (res.library == nil && profile.supports_bfloat_mma) {
    // Metal 3.1 ((3 << 16) | 1) unlocks native bfloat and simdgroup_bfloat8x8 on M3-M6+.
    MTLCompileOptions* msl31 = [MTLCompileOptions new];
    msl31.languageVersion = static_cast<MTLLanguageVersion>((3u << 16) | 1u);
    id<MTLLibrary> lib31 = [device newLibraryWithSource:@(kDecoderKernelSource) options:msl31 error:&error];
    if (lib31 != nil) res.library = lib31;
    else error = nil;
  }
  if (res.library == nil) {
    MTLCompileOptions* compile = [MTLCompileOptions new];
    compile.languageVersion = MTLLanguageVersion3_0;
    res.library = [device newLibraryWithSource:@(kDecoderKernelSource) options:compile error:&error];
    LK_CHECK(res.library != nil, "metal: kernel compilation failed: " + ns_error(error));
  }
  std::lock_guard<std::mutex> lock(g_metal_cache_mutex);
  auto [it, inserted] = g_decoder_libraries.emplace(dev_id, res);
  if (!inserted) {
    MetalCompileResult hit = it->second;
    hit.cache_hit = true;
    return hit;
  }
  return res;
}

id<MTLLibrary> compile_kernels(id<MTLDevice> device) {
  return compile_kernels_cached(device).library;
}

MetalCompileResult compile_paged_library_cached(id<MTLDevice> device, const std::string& cache_key,
                                                NSString* source, bool safe_math) {
  const uint64_t dev_id = static_cast<uint64_t>([device registryID]);
  const std::string full_key = std::to_string(dev_id) + "|" + cache_key + "|" + (safe_math ? "safe" : "fast");
  {
    std::lock_guard<std::mutex> lock(g_metal_cache_mutex);
    auto it = g_paged_libraries.find(full_key);
    if (it != g_paged_libraries.end() && it->second.library != nil) {
      MetalCompileResult hit = it->second;
      hit.cache_hit = true;
      return hit;
    }
  }
  MetalCompileResult res;
  NSError* error = nil;
#if defined(LOKAHI_HAS_PRECOMPILED_METALLIB)
  if (cache_key == "default" && !safe_math) {
    dispatch_data_t data =
        dispatch_data_create(kTurboQuantMetallib30, kTurboQuantMetallib30_size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    if (data) {
      NSError* err = nil;
      res.library = [device newLibraryWithData:data error:&err];
      if (res.library != nil) res.metallib_hit = true;
    }
  }
#endif
  if (res.library == nil) {
    MTLCompileOptions* compile = [MTLCompileOptions new];
    compile.languageVersion = MTLLanguageVersion3_0;
    if (safe_math) {
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
      if (@available(macOS 15.0, *)) compile.mathMode = MTLMathModeSafe;
      else
#endif
      {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        compile.fastMathEnabled = false;
#pragma clang diagnostic pop
      }
    }
    res.library = [device newLibraryWithSource:source options:compile error:&error];
    LK_CHECK(res.library != nil,
             std::string("metal: ") + (safe_math ? "safe-math " : "") + "paged attention compilation failed: " +
                 ns_error(error));
  }
  std::lock_guard<std::mutex> lock(g_metal_cache_mutex);
  auto [it, inserted] = g_paged_libraries.emplace(full_key, res);
  if (!inserted) {
    MetalCompileResult hit = it->second;
    hit.cache_hit = true;
    return hit;
  }
  return res;
}

MetalPipelineCache& MetalPipelineCache::shared() {
  static MetalPipelineCache instance;
  return instance;
}

bool MetalPipelineCache::attach_binary_archive(id<MTLDevice> device, const std::string& cache_dir) {
  std::string dir = cache_dir;
  if (dir.empty()) {
    if (const char* env = std::getenv("LOKAHI_METAL_CACHE_DIR"); env != nullptr && *env != '\0') {
      dir = env;
    }
  }
  if (dir.empty() || device == nil) return false;
  const uint64_t dev_id = static_cast<uint64_t>([device registryID]);
  const std::string gpu_slug = sanitize_slug(std::string([[device name] UTF8String]));
  const std::string file_path = dir + "/lokahi_pso_" + shader_build_digest() + "_" + gpu_slug + ".metallib";

  auto& state = pipeline_cache_state();
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.archives.find(dev_id);
    if (it != state.archives.end() && it->second.path == file_path && it->second.archive != nil) {
      return it->second.loaded_from_disk;
    }
  }

  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) return false;

  id<MTLBinaryArchive> archive = nil;
  bool loaded_from_disk = false;
  if (@available(macOS 11.0, *)) {
    NSError* err = nil;
    if (std::filesystem::exists(file_path, ec) && !ec) {
      MTLBinaryArchiveDescriptor* desc = [MTLBinaryArchiveDescriptor new];
      desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file_path.c_str()]];
      archive = [device newBinaryArchiveWithDescriptor:desc error:&err];
      if (archive != nil) loaded_from_disk = true;
    }
    if (archive == nil) {
      MTLBinaryArchiveDescriptor* desc = [MTLBinaryArchiveDescriptor new];
      desc.url = nil;
      archive = [device newBinaryArchiveWithDescriptor:desc error:&err];
    }
  }
  if (archive == nil) return false;
  std::lock_guard<std::mutex> lock(state.mutex);
  bool dirty = false;
  if (!loaded_from_disk) {
    auto dit = state.device_descriptors.find(dev_id);
    if (dit != state.device_descriptors.end()) {
      for (MTLComputePipelineDescriptor* desc : dit->second) {
        NSError* add_err = nil;
        if ([archive addComputePipelineFunctionsWithDescriptor:desc error:&add_err]) dirty = true;
      }
    }
  }
  state.archives[dev_id] = PipelineCacheState::DeviceArchive{archive, file_path, loaded_from_disk, dirty};
  return loaded_from_disk;
}

id<MTLComputePipelineState> MetalPipelineCache::get_or_compile(id<MTLDevice> device, id<MTLLibrary> library,
                                                               const std::string& lib_tag, const std::string& name,
                                                               MTLFunctionConstantValues* constants,
                                                               const std::string& variant_key) {
  const uint64_t dev_id = static_cast<uint64_t>([device registryID]);
  const std::string full_key = std::to_string(dev_id) + "|" + lib_tag + "|" + name + "|" + variant_key;
  auto& state = pipeline_cache_state();
  id<MTLBinaryArchive> archive = nil;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.pipelines.find(full_key);
    if (it != state.pipelines.end()) return it->second;
    auto ait = state.archives.find(dev_id);
    if (ait != state.archives.end()) archive = ait->second.archive;
  }

  NSError* error = nil;
  id<MTLFunction> function = nil;
  if (constants != nil) {
    function = [library newFunctionWithName:@(name.c_str()) constantValues:constants error:&error];
    LK_CHECK(function != nil, "metal: kernel " + name + "/" + variant_key + ": " + ns_error(error));
  } else {
    function = [library newFunctionWithName:@(name.c_str())];
    LK_CHECK(function != nil, "metal: missing kernel " + name);
  }

  id<MTLComputePipelineState> pso = nil;
  MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
  desc.computeFunction = function;
  if (archive != nil) {
    desc.binaryArchives = [NSArray arrayWithObject:archive];
  }
  pso = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&error];
  LK_CHECK(pso != nil, "metal: pipeline " + name + (variant_key.empty() ? "" : "/" + variant_key) + ": " + ns_error(error));

  std::lock_guard<std::mutex> lock(state.mutex);
  auto [it, inserted] = state.pipelines.emplace(full_key, pso);
  if (inserted) {
    // Store descriptor without binaryArchives pointer so a newly attached archive can seed from it.
    MTLComputePipelineDescriptor* seed_desc = [MTLComputePipelineDescriptor new];
    seed_desc.computeFunction = function;
    state.device_descriptors[dev_id].push_back(seed_desc);
    if (archive != nil) {
      auto ait = state.archives.find(dev_id);
      if (ait != state.archives.end() && ait->second.archive == archive) {
        NSError* add_err = nil;
        if ([archive addComputePipelineFunctionsWithDescriptor:seed_desc error:&add_err]) {
          ait->second.dirty = true;
        }
      }
    }
  }
  return it->second;
}

void MetalPipelineCache::flush_binary_archive(id<MTLDevice> device) {
  if (device == nil) return;
  const uint64_t dev_id = static_cast<uint64_t>([device registryID]);
  auto& state = pipeline_cache_state();
  id<MTLBinaryArchive> archive = nil;
  std::string path;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.archives.find(dev_id);
    if (it == state.archives.end() || !it->second.dirty || it->second.archive == nil) return;
    archive = it->second.archive;
    path = it->second.path;
    it->second.dirty = false;
  }
  const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
  NSURL* tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];
  NSError* err = nil;
  if ([archive serializeToURL:tmp_url error:&err]) {
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
      std::error_code ec;
      std::filesystem::remove(tmp_path, ec);
    }
  } else {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
  }
}

namespace {

struct BufRef {
  id<MTLBuffer> buffer = nil;
  NSUInteger offset = 0;
};

struct GpuLinear {
  BufRef words, scales, biases;
  int rows = 0;
  int cols = 0;
  int bits = 0;
  int group = 0;
  bool bf16 = true;
  bool mxfp4 = false;  // scales hold E8M0 exponents; no biases
  bool dense = false;
  int dense_dtype = 0;  // 0 F32, 1 BF16, 2 F16

  bool same_format(const GpuLinear& other) const {
    return !dense && !other.dense && bits == other.bits && group == other.group && bf16 == other.bf16 &&
           cols == other.cols && mxfp4 == other.mxfp4;
  }
};

// A stack of same-shape expert matrices stored contiguously, expert-major.
struct GpuExperts {
  BufRef words, scales, biases;
  int rows = 0, cols = 0, bits = 0, group = 0;
  bool bf16 = true, mxfp4 = false;
  BufRef bias;  // [experts, rows] (GPT-OSS), or the placeholder
  GpuLinear format() const {
    GpuLinear l;
    l.rows = rows;
    l.cols = cols;
    l.bits = bits;
    l.group = group;
    l.bf16 = bf16;
    l.mxfp4 = mxfp4;
    return l;
  }
};

// A dense matrix (GLM's unquantized router): dtype 0 F32, 1 BF16, 2 F16.
struct GpuDense {
  BufRef data;
  int rows = 0, cols = 0, dtype = 0;
};

struct GpuLayer {
  GpuLinear q, k, v, o, gate, up, down;
  GpuLinear attn_gate;                       // the output gate's own projection (Muse Glimmer)
  GpuLinear router;                          // mixture-of-experts layers
  GpuDense dense_router;                     // when the router is not quantized
  bool router_dense = false;
  GpuLinear shared_gate, shared_up, shared_down;  // GLM's shared expert
  BufRef router_correction;                  // GLM's selection bias, or the placeholder
  GpuExperts expert_gate, expert_up, expert_down;
  bool moe = false;
  BufRef o_bias, sinks, router_bias;          // GPT-OSS, or the placeholder
  GpuLinear pl_gate, pl_proj;  // Gemma 4's per-layer input gate and projection
  // Norms and biases a family does not have are bound to a placeholder and
  // never read.
  BufRef attn_norm, attn_post_norm, mlp_norm, mlp_post_norm, q_norm, k_norm, q_bias, k_bias, v_bias, pl_norm;
  // Gemma 4's experts beside the dense MLP: the router's input scale, the
  // per-expert weight scales, and the extra norms.
  BufRef router_input_scale, per_expert_scale, mlp_post_norm_1, expert_norm, expert_post_norm;
  // Multi-head latent attention: the query's down projection (q is q_b_proj
  // then) and the latent projection with their norms; the query absorption,
  // stacked per head (embed_q) or as kv_b_proj's key rows; and the per-head
  // expansion, stacked (unembed_out, or kv_b_proj's value rows copied
  // contiguous). The latent cache is k_cache, and also v_cache.
  GpuLinear q_a, kv_a, kv_b;
  GpuExperts embed_q, unembed_out;
  bool absorbed = false;  // embed_q, rather than kv_b_proj's key rows
  BufRef q_a_norm, kv_a_norm;
  // Gated DeltaNet (Qwen3.5, Qwen3-Next): Qwen3.5's four input projections or
  // Qwen3-Next's two grouped ones, the conv taps, decay rates exp(A_log),
  // dt_bias and the gated norm's weight, out_proj; and the conv history and
  // states, double-buffered by position parity (see gdn_recurrence).
  bool linear = false, grouped = false;
  GpuLinear in_qkv, in_z, in_b, in_a, in_qkvz, in_ba, out_proj;
  BufRef conv_taps, decay_rate, dt_bias, linear_norm;
  std::array<id<MTLBuffer>, 2> conv_history = {nil, nil};
  std::array<id<MTLBuffer>, 2> delta_state = {nil, nil};
  GpuLinear shared_expert_gate;  // Qwen's [1, hidden] gate on the shared expert
  // A KV-shared layer's caches and capacity are its source layer's. Each
  // holds one slot of slot_bytes per sequence, one after another.
  id<MTLBuffer> k_cache = nil;
  id<MTLBuffer> v_cache = nil;
  int capacity = 0;
  size_t slot_bytes = 0;
  bool sliding = false;
  int head_dim = 0, kv_heads = 0, inter = 0;
  bool own_kv = true;  // computes and stores its own keys and values
  bool k_eq_v = false;  // values are the raw key projection
  float scalar = 1.0f;  // Gemma 4's layer_scalar
};

// Only weight regions enter this table. KV, recurrent state, scratch and
// command queues are allocated independently by each decoder.
struct UploadedWeightRegions {
  struct Region { BufRef ref; size_t bytes; };
  id<MTLDevice> device = nil;
  std::vector<Region> regions;
  size_t allocation_bytes = 0;
  size_t zero_copy_bytes = 0;
  size_t copied_bytes = 0;
};

// Packs read-only host regions into a few large GPU buffers, or wraps aligned
// MappedFile tensors zero-copy in unified memory via newBufferWithBytesNoCopy:.
// Zero-copy is decided per tensor (not all-or-nothing per shard), so a single
// misaligned 1-D norm never forces a multi-GB shard copy, and shards up to
// [device maxBufferLength] (or page-aligned sub-windows above it) stay zero-copy.
class WeightArena {
 public:
  explicit WeightArena(id<MTLDevice> device) : device_(device) {}

  void register_mapped_files(const std::vector<std::shared_ptr<MappedFile>>& files) {
    for (const auto& f : files) {
      if (f && f->data() != nullptr && f->mapped_size() > 0) mapped_files_.push_back(f);
    }
  }

  size_t add(const void* data, size_t bytes, size_t required_align = 8) {
    items_.push_back({data, bytes, std::max<size_t>(1, required_align), {}});
    return items_.size() - 1;
  }

  void finalize(UploadedWeightRegions* shared, bool exclusive_owner, bool allow_zero_copy = true) {
    if (shared && !shared->regions.empty()) {
      LK_CHECK(shared->device == device_ && shared->regions.size() == items_.size(),
               "metal: incompatible shared weight arena");
      for (size_t i = 0; i < items_.size(); ++i) {
        auto& item = items_[i];
        const auto& region = shared->regions[i];
        const auto* base = static_cast<const uint8_t*>([region.ref.buffer contents]);
        LK_CHECK(item.bytes == region.bytes &&
                     (item.data == base + region.ref.offset ||
                      std::memcmp(item.data, base + region.ref.offset, item.bytes) == 0),
                 "metal: shared weight region differs from the checkpoint");
        item.ref = region.ref;
      }
      bytes_ = shared->allocation_bytes;
      zero_copy_bytes_ = shared->zero_copy_bytes;
      copied_bytes_ = shared->copied_bytes;
      return;
    }
    const size_t max_buf = static_cast<size_t>([device_ maxBufferLength]);
    const size_t copy_limit = std::min<size_t>(max_buf, size_t(1) << 32);
    const size_t page = page_aligned_bytes(1);

    // Map each tensor to its owning MappedFile shard and check per-tensor alignment.
    std::vector<std::vector<size_t>> file_zc_items(mapped_files_.size());
    for (size_t idx = 0; idx < items_.size(); ++idx) {
      const auto& item = items_[idx];
      if (item.bytes == 0 || !allow_zero_copy) continue;
      if ((reinterpret_cast<uintptr_t>(item.data) & (item.align - 1)) != 0) continue;
      for (size_t f = 0; f < mapped_files_.size(); ++f) {
        if (mapped_files_[f]->contains_range(item.data, item.bytes)) {
          file_zc_items[f].push_back(idx);
          break;
        }
      }
    }

    auto make_zc_buffer = [&](const std::shared_ptr<MappedFile>& mf, size_t start_off, size_t length) -> id<MTLBuffer> {
      id<MTLBuffer> zbuf = [device_ newBufferWithBytesNoCopy:const_cast<uint8_t*>(mf->data() + start_off)
                                                      length:length
                                                     options:MTLResourceStorageModeShared |
                                                             MTLResourceHazardTrackingModeUntracked
                                                 deallocator:nil];
      if (zbuf != nil) {
        auto* owner = [LokahiMappedFileOwner new];
        owner->file = mf;
        static char mapped_owner_key;
        objc_setAssociatedObject(zbuf, &mapped_owner_key, owner, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        buffers_.push_back(zbuf);
        bytes_ += length;
      }
      return zbuf;
    };

    for (size_t f = 0; f < mapped_files_.size(); ++f) {
      auto& candidates = file_zc_items[f];
      const auto& mf = mapped_files_[f];
      bool bound_any = false;
      if (!candidates.empty()) {
        if (mf->mapped_size() <= max_buf) {
          id<MTLBuffer> zbuf = make_zc_buffer(mf, 0, mf->mapped_size());
          if (zbuf != nil) {
            for (size_t idx : candidates) {
              const auto off = static_cast<NSUInteger>(static_cast<const uint8_t*>(items_[idx].data) - mf->data());
              items_[idx].ref = {zbuf, off};
              zero_copy_bytes_ += items_[idx].bytes;
            }
            bound_any = true;
          }
        } else {
          // Shard exceeds [device maxBufferLength]: partition aligned tensors into
          // page-aligned zero-copy windows that each fit within max_buf.
          std::sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
            return static_cast<const uint8_t*>(items_[a].data) < static_cast<const uint8_t*>(items_[b].data);
          });
          size_t k = 0;
          while (k < candidates.size()) {
            const size_t first_off =
                static_cast<size_t>(static_cast<const uint8_t*>(items_[candidates[k]].data) - mf->data());
            const size_t win_start = (first_off / page) * page;
            size_t win_end = std::min(mf->mapped_size(), align_up(first_off + items_[candidates[k]].bytes, page));
            if (win_end - win_start > max_buf) {
              ++k;  // Single tensor exceeds max_buf; fallback path will fail closed or handle.
              continue;
            }
            size_t end_k = k + 1;
            while (end_k < candidates.size()) {
              const size_t off =
                  static_cast<size_t>(static_cast<const uint8_t*>(items_[candidates[end_k]].data) - mf->data());
              const size_t next_end = std::min(mf->mapped_size(), align_up(off + items_[candidates[end_k]].bytes, page));
              if (next_end - win_start > max_buf) break;
              win_end = std::max(win_end, next_end);
              ++end_k;
            }
            id<MTLBuffer> zbuf = make_zc_buffer(mf, win_start, win_end - win_start);
            if (zbuf != nil) {
              for (size_t t = k; t < end_k; ++t) {
                const size_t idx = candidates[t];
                const auto off = static_cast<NSUInteger>(
                    static_cast<size_t>(static_cast<const uint8_t*>(items_[idx].data) - mf->data()) - win_start);
                items_[idx].ref = {zbuf, off};
                zero_copy_bytes_ += items_[idx].bytes;
              }
              bound_any = true;
            }
            k = end_k;
          }
        }
      }
      // If zero tensors from this shard stayed zero-copy and this decoder exclusively
      // owns the weights, release the mmap ByteBudget lease before copying below.
      if (!bound_any && exclusive_owner) mf->release_lease();
    }

    std::vector<size_t> to_copy;
    to_copy.reserve(items_.size());
    for (size_t idx = 0; idx < items_.size(); ++idx) {
      if (items_[idx].ref.buffer == nil) to_copy.push_back(idx);
    }

    size_t i = 0;
    while (i < to_copy.size()) {
      size_t total = 0;
      size_t j = i;
      while (j < to_copy.size() && total + align_up(items_[to_copy[j]].bytes, 256) <= copy_limit) {
        total += align_up(items_[to_copy[j]].bytes, 256);
        ++j;
      }
      LK_CHECK(j > i, "metal: tensor exceeds maxBufferLength");
      id<MTLBuffer> buffer = allocate_metal_buffer(
          device_, std::max<size_t>(total, 16), MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked);
      LK_CHECK(buffer != nil, "metal: weight allocation failed");
      uint8_t* base = static_cast<uint8_t*>([buffer contents]);
      std::vector<std::pair<size_t, size_t>> jobs;
      jobs.reserve(j - i);
      size_t offset = 0;
      for (size_t k = i; k < j; ++k) {
        auto& item = items_[to_copy[k]];
        item.ref = {buffer, offset};
        if (item.bytes > 0) {
          jobs.push_back({to_copy[k], offset});
          copied_bytes_ += item.bytes;
        }
        offset += align_up(item.bytes, 256);
      }
      if (total >= 4ull * 1024 * 1024 && jobs.size() > 1) {
        const unsigned threads = std::min<unsigned>(8u, std::max<unsigned>(2u, std::thread::hardware_concurrency()));
        ThreadPool pool(threads);
        pool.parallel_for(jobs.size(), [&](size_t b, size_t e) {
          for (size_t t = b; t < e; ++t) {
            const auto& item = items_[jobs[t].first];
            std::memcpy(base + jobs[t].second, item.data, item.bytes);
          }
        });
      } else {
        for (const auto& [idx, dst_off] : jobs) {
          const auto& item = items_[idx];
          std::memcpy(base + dst_off, item.data, item.bytes);
        }
      }
      buffers_.push_back(buffer);
      bytes_ += std::max<size_t>(total, 16);
      i = j;
    }
    if (shared) {
      shared->device = device_;
      shared->allocation_bytes = bytes_;
      shared->zero_copy_bytes = zero_copy_bytes_;
      shared->copied_bytes = copied_bytes_;
      for (const auto& item : items_) shared->regions.push_back({item.ref, item.bytes});
    }
  }

  BufRef get(size_t index) const { return items_[index].ref; }
  size_t bytes() const { return bytes_; }
  size_t zero_copy_bytes() const { return zero_copy_bytes_; }
  size_t copied_bytes() const { return copied_bytes_; }

 private:
  struct Item {
    const void* data;
    size_t bytes;
    size_t align;
    BufRef ref;
  };
  id<MTLDevice> device_;
  std::vector<std::shared_ptr<MappedFile>> mapped_files_;
  std::vector<Item> items_;
  std::vector<id<MTLBuffer>> buffers_;
  size_t bytes_ = 0;
  size_t zero_copy_bytes_ = 0;
  size_t copied_bytes_ = 0;
};

// Parameter blocks; layouts match the structs in decoder_kernels.metal.
struct EmbedParams { int cols; int n; float scale; };
struct NormParams { int cols; float eps; float offset; };
struct ResidualNormParams { int cols; float eps; float post_eps; float offset; int post_norm; int has_next; float scale; };
struct QmvParams { int rows; int cols; int add_dst; };
struct QmvSplitParams { int rows; int cols; int splits; int step_unit; int add_dst; };
constexpr int kSplitKMaxRows = 4096;
constexpr int kMaxSplitK = 8;
struct GluParams { int rows; int cols; int silu; };
struct QkvParams { int q_rows; int kv_rows; int cols; int head_dim; };
struct Gdn4QmvParams { int rows0, rows1, rows2, rows3; int tg0, tg1, tg2; int cols; };
struct Gdn2QmvParams { int rows_qkvz, rows_ba; int tg_qkvz; int cols; int key_heads, key_dim, ratio, value_dim; };
struct QmmParams { int n; int rows; int cols; };
struct QmmGluParams { int n; int rows; int cols; int silu; };
struct QmvNParams { int rows; int cols; int n; };
constexpr int kQmvNMax = 8;  // QMV_N_MAX in decoder_kernels.metal
struct ElementwiseParams { int count; };
struct GluMulParams { int count; int silu; };
struct RopeParams {
  int heads; int kv_heads; int head_dim; int start_pos; int capacity; float eps; float offset; int qk_norm;
  int qkv_bias; int v_norm; int rotary; int mrope; int rope_given; int rope_offset; int first_head; int batched = 0;
  int paged_stride = 0; int paged_base = 0; int even_odd = 0;
  float rope_mscale = 1.0f; float llama4_beta = 0.0f; float llama4_orig_max = 8192.0f;
};
struct PerLayerCombineParams { int size; int layers; float eps; float offset; float proj_scale; float input_scale; };
struct PerLayerGateParams { int size; int layers; int layer; int count; };
struct MoeRouteParams {
  int experts; int k; int topk_softmax; int norm_topk; int has_bias; int has_scale; int groups; int topk_groups;
  float scaling;
};
struct GatherParams { int rows; int cols; int k; int input_rows; int act; int has_bias; float limit; int x_stride; int y_stride; };
struct MoeSortParams { int pairs; int experts; };
struct HeadTilesParams { int n; int heads; };
struct AbsorbParams { int heads; int nope; int head_rows; int cols; int x_stride; int y_stride; };
struct MlaRopeParams {
  int heads; int nope; int rope; int rank; int start_pos; float eps; int pairs; float factor; int capacity = 0;
  int batched = 0;
};
struct MoeCombineParams { int cols; int k; int count; int has_shared; };
struct GdnSplitParams { int key_heads; int key_dim; int ratio; int value_dim; int n; };
struct GdnConvParams { int channels; int taps; int n; };
struct GdnNormParams { int key_heads; int key_dim; int channels; float q_scale; };
struct GdnGateParams { int value_heads; int count; };
struct GdnPrepFusedParams {
  int key_heads; int value_heads; int key_dim; int value_dim; int channels; int taps; int n; float q_scale;
  int batched;
};
struct GatedNormSimdParams { int cols; int rows; float eps; };
struct GdnRecurrenceParams { int key_heads; int value_heads; int key_dim; int value_dim; int channels; int n; };
struct GdnHistoryParams { int channels; int taps; int kept; };
struct SplitGateParams { int head_dim; int count; };
struct SigmoidScaleParams { int cols; int count; };
struct MoeGroupedParams { int experts; int k; int groups; int topk_groups; int norm_topk; float scaling; int exclude; };
struct DenseParams { int rows; int cols; int dtype; };
struct DenseEmbedParams { int cols; int n; int dtype; float scale; };
struct DenseMvParams { int rows; int cols; int dtype; int add_dst; };
struct DenseMmParams { int n; int rows; int cols; int dtype; };
struct AttnParams {
  int heads; int kv_heads; int head_dim; int start_pos; int window; int capacity; int block; int n_blocks;
  float scale; float softcap; int has_last_key; int groups_per_kv; int batched = 0;
};
struct AttnMmParams {
  int heads; int kv_heads; int head_dim; int start_pos; int row0; int rows; int key_base; int keys; int window;
  int capacity; float scale; float softcap; int has_last_key; int head_rows = 0; int block_keys = 0; int has_bounds = 0;
  int batched = 0;
};
struct ReplaceParams { int cols; int n; };
struct ReduceParams { int heads; int head_dim; int n_blocks; int has_sinks; };
struct BiasParams { int cols; int count; };
struct ArgmaxParams { int vocab; int history_index; };
struct SampleParams {
  int vocab;
  int history_index;  // also the step that keys the sampling noise
  float inv_temperature;
  float top_p;      // >= 1 disables
  int top_k;        // <= 0 or >= vocab disables
  float log_min_p;  // -inf disables
  uint32_t seed_lo;
  uint32_t seed_hi;
};

SampleParams sample_params(const SamplingParams& sp, int vocab, int history_index) {
  return SampleParams{vocab, history_index, 1.0f / sp.temperature, sp.top_p, sp.top_k,
                      sp.min_p > 0.0f ? std::log(sp.min_p) : -INFINITY, static_cast<uint32_t>(sp.seed),
                      static_cast<uint32_t>(sp.seed >> 32)};
}

// The most query and accumulator values per lane attn_partial takes before
// a kv head's query heads split over threadgroups (encode_attention).
constexpr int kAttnLaneValues = 16;
// Simdgroup-matrix attention (attn_qk, softmax_rows, attn_pv) holds its
// scores in at most this many floats.
constexpr size_t kAttnScoresBudget = size_t{1} << 24;

class DecoderMetal final : public Model {
 public:
  DecoderMetal(std::shared_ptr<DecoderWeights> weights, const LoadOptions& options,
               UploadedWeightRegions* shared = nullptr)
      : w_(std::move(weights)), c_(w_->config), max_context_(options.max_context), sequences_(options.max_sequences),
        chunk_(std::max(1, std::min(options.prefill_chunk, options.max_context))),
        kv_f16_(kv_cache_f16(options, c_, true)),
        kv_mode_(options.kv_cache),
        // Half-rounded projection inputs can flip a centered key's quantization bin.
        prefill_f32_inputs_(c_.num_experts == 0 && options.prefill_f32_inputs.value_or(
            !c_.has_linear() && options.kv_cache == "tq2_5" && options.kv_center_keys &&
            options.kv_page_layout == "standard" && !options.kv_orthogonal_sketch)),
        max_resident_weight_bytes_(options.max_resident_weight_bytes),
        weight_prefetch_distance_(options.weight_prefetch_distance),
        expert_pack_path_(options.expert_pack_path),
        build_expert_pack_(options.build_expert_pack),
        ssd_reserve_bytes_(options.ssd_reserve_bytes),
        tuning_(options.tuning) {
    @autoreleasepool {
      device_ = shared && shared->device ? shared->device : MTLCreateSystemDefaultDevice();
      LK_CHECK(device_ != nil, "metal: no Metal device");
      queue_ = [device_ newCommandQueue];
      profile_ = query_metal_device_profile(device_);
      gpu_cores_ = profile_.gpu_cores;
      const double t_metal0 = now_seconds();
      load_stats_.metal_binary_archive_hit =
          MetalPipelineCache::shared().attach_binary_archive(device_, options.metal_cache_dir);
      const MetalCompileResult compiled = compile_kernels_cached(device_);
      library_ = compiled.library;
      load_stats_.metal_metallib_hit = compiled.metallib_hit;
      has_msl_bfloat_ = profile_.supports_bfloat_mma && ([library_ newFunctionWithName:@"qmm_bf"] != nil);
      check_fragment_layout(device_, queue_, library_);
      load_stats_.metal_compile_seconds = now_seconds() - t_metal0;
      validate();
      const double t_upload0 = now_seconds();
      upload(shared);
      if (shared == nullptr && w_.use_count() == 1) {
        w_->release_host_backing();
      }
      load_stats_.weight_upload_seconds = now_seconds() - t_upload0;
      const double t_kv0 = now_seconds();
      if (uses_paged_kv(kv_mode_)) {
        if (sequences_ > 1) paged_slot_info_.resize(static_cast<size_t>(sequences_));
        retain_hybrid_prefix_ = options.reuse_paged_prefix && c_.has_linear();
        const auto layers = paged_kv_layers(c_, options.kv_fp16_layers, paged_slots_);
        paged_.emplace(device_, queue_, layers, paged_kv_options(options, max_context_, chunk_),
                       options.reuse_paged_prefix && !c_.has_linear(), tuning_.paged_matrix_attention != 0,
                       tuning_.paged_channel_words != 0, tuning_.paged_paired_heads != 0, tuning_.paged_paired_prefill != 0,
                       sequences_, sequences_ > 1 && !options.reuse_paged_prefix);
      }
      allocate_state();
      zero_states(/*all=*/true);
      load_stats_.kv_alloc_seconds = now_seconds() - t_kv0;
      const double t_warm0 = now_seconds();
      prewarm_pipelines();
      MetalPipelineCache::shared().flush_binary_archive(device_);
      load_stats_.pso_warm_seconds = now_seconds() - t_warm0;
    }
  }

  ~DecoderMetal() override { drain(); }

  const char* backend() const override { return "metal"; }
  const char* architecture() const override { return c_.architecture.c_str(); }
  int vocab_size() const override { return c_.vocab_size; }
  int max_context() const override { return max_context_; }
  std::pair<size_t, size_t> paged_matrix_dispatches() const override {
    return paged_ ? paged_->matrix_dispatches() : std::pair<size_t, size_t>{};
  }
  size_t paged_flash_dispatches() const override { return paged_flash_dispatches_; }
  size_t paged_channel_word_dispatches() const override { return paged_ ? paged_->channel_word_dispatches() : 0; }
  size_t paged_paired_head_dispatches() const override { return paged_ ? paged_->paired_head_dispatches() : 0; }
  size_t corrected_metal_attention_calls() const override { return paged_ ? paged_->corrected_attention_calls() : 0; }
  void set_kv_budget(KvBudgetResource resource, size_t bytes) override {
    LK_CHECK(paged_, "KV budgets require a paged cache");
    drain();
    paged_->set_budget(resource, bytes);
  }
  std::optional<KvPageMemory> paged_kv_memory() const override {
    if (!paged_) return std::nullopt;
    auto memory = paged_->memory();
    if (hybrid_prefix_) {
      memory.checkpoint_token_bytes = hybrid_prefix_->tokens.capacity() * sizeof(int32_t);
      memory.checkpoint_private_row_bytes = hybrid_prefix_->kv.private_row_allocation_bytes();
      for (const auto& bank : hybrid_prefix_->banks)
        memory.checkpoint_recurrent_bytes += [bank.conv length] + [bank.delta length];
    }
    return memory;
  }
  const char* kv_cache() const override { return paged_ ? kv_mode_.c_str() : kv_f16_ ? "f16" : "f32"; }
  std::string device() const override {
    return std::string([[device_ name] UTF8String]) + ", " + std::to_string(gpu_cores_) + "-core GPU";
  }
  double kv_bytes() const { return kv_f16_ ? 2.0 : 4.0; }
  int position() const override { return position_; }
  size_t weight_bytes() const override { return total_matrix_bytes_; }
  size_t resident_weight_bytes() const override {
    return weight_streaming_active() ? device_weight_bytes_ : total_matrix_bytes_;
  }
  std::optional<WeightStreamStats> weight_stream_stats() const override {
    if (!weight_streaming_active()) return std::nullopt;
    WeightStreamStats st;
    st.active = true;
    st.moe_expert_streaming = moe_streaming_;
    st.rolling_layer_streaming = rolling_slots_ > 0;
    st.using_metal_io_queue = weight_io_ && (weight_io_->used_metal_io_queue() || weight_io_->has_metal_io_queue());
    st.budget_bytes = max_resident_weight_bytes_.value_or(0);
    st.resident_weight_bytes = device_weight_bytes_;
    st.total_weight_bytes = total_matrix_bytes_;
    st.pinned_layers = rolling_slots_ > 0 ? pinned_layers_ : static_cast<size_t>(c_.num_layers);
    st.rolling_slots = rolling_slots_;
    st.expert_cache_slots = moe_cache_ ? moe_cache_->capacity_slots() : 0;
    st.expert_anchor_slots = moe_cache_ ? moe_cache_->anchor_slots() : 0;
    st.expert_row_pack_active = moe_row_pack_active_;
    st.bytes_loaded = weight_io_ ? weight_io_->bytes_loaded() : 0;
    st.rolling_layer_loads = rolling_layer_loads_;
    st.expert_hits = moe_expert_hits_;
    st.expert_misses = moe_expert_misses_;
    st.wave_prefill_waves = moe_wave_prefill_waves_;
    st.io_seconds = weight_io_ ? weight_io_->io_seconds() : 0.0;
    st.stall_seconds = weight_io_ ? weight_io_->stall_seconds() : 0.0;
    st.overlap_saved_seconds = weight_io_ ? weight_io_->overlap_saved_seconds() : 0.0;
    return st;
  }

  size_t expert_cache_slots() const override { return moe_cache_ ? moe_cache_->capacity_slots() : 0; }
  size_t pinned_backbone_weight_bytes() const override {
    return moe_streaming_ ? moe_pinned_backbone_bytes_ : resident_weight_bytes();
  }
  size_t expert_row_weight_bytes() const override { return moe_streaming_ ? moe_slot_bytes_est_ : 0; }
  size_t min_expert_cache_slots() const override { return moe_streaming_ ? moe_min_slots_ : 0; }
  size_t max_expert_cache_slots() const override { return moe_streaming_ ? moe_max_slots_ : 0; }

  bool resize_expert_cache(size_t target_slots) override {
    if (!moe_streaming_ || !moe_cache_) return false;
    const size_t clamped = std::clamp(target_slots, moe_min_slots_, moe_max_slots_);
    if (clamped == moe_cache_->capacity_slots()) return true;
    drain();
    @autoreleasepool {
      const size_t old_bytes = moe_cache_buf_ != nil ? static_cast<size_t>([moe_cache_buf_ length]) : 0;
      std::array<size_t, 12> new_offsets{};
      const size_t new_bytes = compute_moe_cache_layout(clamped, new_offsets);
      id<MTLBuffer> next_buf = nil;
      bool preserved = false;
      try {
        next_buf = allocate_metal_buffer(device_, new_bytes, MTLResourceStorageModeShared);
        preserved = (next_buf != nil);
      } catch (const ByteBudgetExceeded&) {
        if (new_bytes >= old_bytes) return false;
        // Tight-budget shrink: release the old cache buffer first so its ByteBudget lease
        // drops before allocating the smaller buffer (anchors reload cleanly on demand).
        rebind_moe_layers(nil, new_offsets);
        moe_cache_buf_ = nil;
        moe_cache_->clear();
        try {
          next_buf = allocate_metal_buffer(device_, new_bytes, MTLResourceStorageModeShared);
        } catch (const ByteBudgetExceeded&) {
          // Restore minimum working slots if even the shrunk target could not fit.
          std::array<size_t, 12> min_offsets{};
          const size_t min_bytes = compute_moe_cache_layout(moe_min_slots_, min_offsets);
          moe_cache_buf_ = allocate_metal_buffer(device_, min_bytes, MTLResourceStorageModeShared);
          std::memset([moe_cache_buf_ contents], 0, min_bytes);
          (void)moe_cache_->resize(moe_min_slots_, moe_min_slots_);
          moe_region_offsets_ = min_offsets;
          rebind_moe_layers(moe_cache_buf_, moe_region_offsets_);
          device_weight_bytes_ = moe_pinned_backbone_bytes_ + min_bytes;
          return false;
        }
      }
      if (next_buf == nil) return false;
      auto rp = moe_cache_->resize(clamped, moe_min_slots_);
      if (!rp.has_value()) return false;
      auto* dst = static_cast<uint8_t*>([next_buf contents]);
      std::memset(dst, 0, new_bytes);
      if (preserved && moe_cache_buf_ != nil) {
        const auto* src = static_cast<const uint8_t*>([moe_cache_buf_ contents]);
        for (const auto& cp : rp->copies) {
          for (size_t p = 0; p < moe_part_bytes_.size(); ++p) {
            const size_t part = moe_part_bytes_[p];
            if (part == 0) continue;
            std::memcpy(dst + new_offsets[p] + static_cast<size_t>(cp.new_slot) * part,
                        src + moe_region_offsets_[p] + static_cast<size_t>(cp.old_slot) * part, part);
          }
        }
      }
      moe_cache_buf_ = next_buf;
      moe_region_offsets_ = new_offsets;
      rebind_moe_layers(moe_cache_buf_, moe_region_offsets_);
      device_weight_bytes_ = moe_pinned_backbone_bytes_ + new_bytes;
      return true;
    }
  }

  int max_sequences() const override { return sequences_; }
  int sequence() const override { return current_; }

  // Each sequence keeps its own position and RoPE offset (and its slot of
  // every cache); the selected one's live in position_ and rope_offset_.
  void select_sequence(int sequence) override {
    LK_CHECK(sequence >= 0 && sequence < sequences_, "metal: sequence out of range");
    if (sequence == current_) return;
    drain();
    LK_CHECK(verify_n_ == 0, "metal: accept or decode before selecting another sequence");
    sequence_state_[static_cast<size_t>(current_)] = SequenceState{position_, rope_offset_, parity_};
    if (paged_) {
      paged_->select_sequence(static_cast<size_t>(sequence));
      auto& old = paged_slot_info_[current_];
      old = {reused_prefix_tokens_, last_prefill_packed_pages_, std::move(injection_)};
      auto& next = paged_slot_info_[sequence];
      reused_prefix_tokens_ = next.reused;
      last_prefill_packed_pages_ = next.packed;
      injection_ = std::move(next.pending);
    }
    current_ = sequence;
    position_ = sequence_state_[static_cast<size_t>(current_)].position;
    rope_offset_ = sequence_state_[static_cast<size_t>(current_)].rope_offset;
    parity_ = sequence_state_[static_cast<size_t>(current_)].parity;
  }
  size_t spill_cold_prefix(std::shared_ptr<const KvSpillStore> store) override {
    LK_CHECK(paged_ && verify_n_ == 0, "metal: prefix spill requires an idle paged sequence");
    drain();
    return paged_->spill_cold_prefix(std::move(store));
  }
  bool try_prefetch_spilled_prefix() override {
    return paged_ && paged_->try_prefetch_spilled_prefix();
  }
  void restore_spilled_prefix() override {
    LK_CHECK(paged_, "metal: prefix restore requires paged KV");
    paged_->restore_spilled_prefix();
  }
  SealedTextPrefix sealed_text_prefix() const override {
    @autoreleasepool {
      const_cast<DecoderMetal*>(this)->drain();
      LK_CHECK(paged_ && !mtp_on_ && !verify_n_ && injection_.empty() && active_.empty() && !rope_offset_,
               "checkpoint requires an idle text model");
      SealedTextPrefix snapshot{paged_->dense_prefix_pages(), {}};
      recurrent_snapshot_ = capture_recurrent_bytes(snapshot.recurrent);
      return snapshot;
    }
  }
  void load_text_prefix(size_t tokens, std::span<const std::string> pages, std::span<const std::string> recurrent,
                        const KvSpillStore& store) override {
    @autoreleasepool {
      drain();
      LK_CHECK(paged_ && !mtp_on_ && !position_ && !verify_n_ && injection_.empty(),
               "restore requires an empty text model");
      std::vector<std::byte> storage;
      std::vector<std::span<const std::byte>> spans;
      if (c_.has_linear()) {
        size_t expected = 0;
        size_t total_bytes = 0;
        for (int l = 0; l < c_.num_layers; ++l) {
          if (!c_.is_linear(l)) continue;
          if (history_slot_bytes_ > 0) {
            ++expected;
            total_bytes += history_slot_bytes_;
          }
          ++expected;
          total_bytes += state_slot_bytes_;
        }
        LK_CHECK(recurrent.size() == expected, "recurrent checkpoint bank count mismatch");
        storage.resize(total_bytes);
        spans.reserve(expected);
        size_t off = 0, idx = 0;
        for (int l = 0; l < c_.num_layers; ++l) {
          if (!c_.is_linear(l)) continue;
          if (history_slot_bytes_ > 0) {
            store.read(recurrent[idx++], {storage.data() + off, history_slot_bytes_});
            spans.emplace_back(storage.data() + off, history_slot_bytes_);
            off += history_slot_bytes_;
          }
          store.read(recurrent[idx++], {storage.data() + off, state_slot_bytes_});
          spans.emplace_back(storage.data() + off, state_slot_bytes_);
          off += state_slot_bytes_;
        }
      } else {
        LK_CHECK(recurrent.empty(), "unexpected recurrent checkpoint banks for dense model");
      }
      paged_->load_dense_prefix(tokens, pages, store);
      if (c_.has_linear()) upload_recurrent_spans(tokens, spans);
      position_ = static_cast<int>(tokens);
      parity_ = 0;
      reused_prefix_tokens_ = position_;
      sequence_state_[static_cast<size_t>(current_)] = SequenceState{position_, rope_offset_, parity_};
    }
  }
  bool supports_conversation_snapshot() const override { return paged_.has_value() && !mtp_on_; }
  bool is_hybrid_recurrent() const override { return c_.has_linear(); }
  std::vector<std::byte> export_conversation_state() const override {
    @autoreleasepool {
      const_cast<DecoderMetal*>(this)->drain();
      LK_CHECK(paged_ && !mtp_on_ && !verify_n_ && injection_.empty() && active_.empty() && !rope_offset_,
               "conversation snapshot requires an idle paged text model");
      const std::vector<std::byte> kv = paged_->serialize_snapshot();
      std::vector<std::span<const std::byte>> recurrent_spans;
      const std::vector<std::byte> recurrent_bytes = capture_recurrent_bytes(recurrent_spans);
      (void)recurrent_bytes;
      return pack_conversation_state(static_cast<size_t>(position_), c_.has_linear(), kv, recurrent_spans);
    }
  }
  int restore_conversation_state(std::span<const int32_t> max_prefix, std::span<const std::byte> blob) override {
    @autoreleasepool {
      drain();
      LK_CHECK(paged_ && !mtp_on_ && position_ == 0 && !verify_n_ && injection_.empty(),
               "conversation restore requires an empty paged text model");
      if (max_prefix.empty()) return 0;
      validate_tokens(max_prefix.data(), static_cast<int>(max_prefix.size()));
      const UnpackedConversationState state = unpack_conversation_state(blob);
      LK_CHECK(state.has_linear == c_.has_linear(), "conversation snapshot hybrid architecture mismatch");
      if (state.position == 0) return 0;
      if (c_.has_linear() && max_prefix.size() < state.position) return 0;
      if (c_.has_linear()) {
        size_t expected = 0;
        for (int l = 0; l < c_.num_layers; ++l) {
          if (!c_.is_linear(l)) continue;
          if (history_slot_bytes_ > 0) {
            LK_CHECK(expected < state.recurrent.size() && state.recurrent[expected].size() == history_slot_bytes_,
                     "recurrent conv bank mismatch in conversation snapshot");
            ++expected;
          }
          LK_CHECK(expected < state.recurrent.size() && state.recurrent[expected].size() == state_slot_bytes_,
                   "recurrent delta bank mismatch in conversation snapshot");
          ++expected;
        }
        LK_CHECK(expected == state.recurrent.size(), "unexpected recurrent banks in conversation snapshot");
      } else {
        LK_CHECK(state.recurrent.empty(), "unexpected recurrent banks for dense model");
      }
      const size_t restored = paged_->restore_snapshot(state.kv_blob, max_prefix);
      if (c_.has_linear() && restored != state.position) {
        paged_->reset();
        return 0;
      }
      if (c_.has_linear()) upload_recurrent_spans(restored, state.recurrent);
      position_ = static_cast<int>(restored);
      parity_ = 0;
      reused_prefix_tokens_ = position_;
      sequence_state_[static_cast<size_t>(current_)] = SequenceState{position_, rope_offset_, parity_};
      return position_;
    }
  }
  const std::vector<int32_t>& eos_token_ids() const override { return eos_token_ids_; }
  void add_eos_token_id(int32_t id) override {
    if (id >= 0 && id < c_.vocab_size &&
        std::find(eos_token_ids_.begin(), eos_token_ids_.end(), id) == eos_token_ids_.end()) {
      eos_token_ids_.push_back(id);
    }
  }

  // The selected sequence's; the others keep their contexts.
  void reset() override {
    @autoreleasepool {
      drain();
      if (paged_) paged_->reset();
      position_ = 0;
      reused_prefix_tokens_ = 0;
      last_prefill_packed_pages_ = 0;
      rope_offset_ = 0;
      injection_ = {};
      verify_n_ = 0;
      parity_ = 0;
      zero_states();
    }
  }

  const float* prefill(const int32_t* tokens, int n) override {
    @autoreleasepool {
      drain();
      run_prefill(tokens, n);
      return static_cast<const float*>([logits_ contents]);
    }
  }

  const float* decode(int32_t token) override {
    @autoreleasepool {
      drain();
      validate_tokens(&token, 1);
      if (paged_ && verify_n_ > 0) accept(verify_n_);
      verify_n_ = 0;
      if (paged_) {
        if (position_ == 0) discard_paged_prefix();
        paged_->prepare(position_, 1);
      }
      static_cast<int32_t*>([token_ contents])[0] = token;
      id<MTLCommandBuffer> cb = encode_decode_step(position_, 0);
      [cb commit];
      wait(cb);
      if (paged_) publish_paged_pass({&token, 1});
      else ++position_;
      return static_cast<const float*>([logits_ contents]);
    }
  }

  bool can_verify() const override { return true; }
  int verify_limit(int requested) const override {
    const int limit = std::min(requested, chunk_);
    return paged_ ? static_cast<int>(paged_->prefill_limit(position_, limit)) : limit;
  }

  // One pass over the tokens with every row's logits. Keys and values rewind
  // by position. The pass reads each Gated DeltaNet layer's buffers for the
  // current position and writes the other ones, which then hold the
  // position after the pass, as a prefill's would; the state before it
  // survives, with the pass's conv inputs and recurrence inputs recorded,
  // for accept.
  const float* verify(const int32_t* tokens, int n) override {
    @autoreleasepool {
      drain();
      LK_CHECK(n > 0 && n <= verify_limit(n), "verify exceeds the current pass limit");
      LK_CHECK(injection_.empty(), "verify cannot take an injection");
      validate_tokens(tokens, n);
      if (paged_ && verify_n_ > 0) accept(verify_n_);
      verify_n_ = 0;
      if (paged_) {
        if (position_ == 0) discard_paged_prefix();
        paged_->prepare(position_, n);
      }
      reserve_verify(n);
      std::memcpy([prompt_ contents], tokens, sizeof(int32_t) * static_cast<size_t>(n));
      struct Clear {
        bool& flag;
        ~Clear() { flag = false; }
      } clear{verifying_};
      verifying_ = true;
      active_cb_ = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [active_cb_ computeCommandEncoder];
      const EncodingScope encoding{enc};
      encode_forward(enc, prompt_, 0, n, position_, false, 0);
      // The last layer's residual leaves every row final-normed in h_.
      encode_qmm(enc, lm_head_, h_, n, verify_logits_);
      if (c_.final_logit_softcapping > 0.0f) {
        [enc setComputePipelineState:pipeline("softcap")];
        bind(enc, verify_logits_, 0, 0);
        bytes(enc, c_.final_logit_softcapping, 1);
        bytes(enc, ElementwiseParams{n * c_.vocab_size}, 2);
        encode_elementwise(enc, n * c_.vocab_size);
      }
      section(enc, "lm_head", profiler_ != nullptr ? traffic::linear(w_->lm_head, n) : 0.0);
      end_encoding(enc);
      id<MTLCommandBuffer> cb = active_cb_;
      [cb commit];
      wait(cb);
      if (paged_) paged_->stage({tokens, static_cast<size_t>(n)});
      verify_read_ = state_buffer(position_);
      verify_start_ = position_;
      verify_n_ = n;
      position_ += n;
      parity_ = static_cast<int>((1 - verify_read_ + static_cast<size_t>(position_)) % 2);
      return static_cast<const float*>([verify_logits_ contents]);
    }
  }

  // Keeps the first `kept` tokens of the last verify. When it rejects some,
  // each Gated DeltaNet layer's written buffers are rebuilt from the ones the
  // pass read and the kept tokens' recorded inputs, and then hold the kept
  // position's state.
  void accept(int kept) override {
    LK_CHECK(verify_n_ > 0 && kept >= 1 && kept <= verify_n_, "accept needs 1 to n tokens of the last verify");
    if (paged_) paged_->accept(kept);
    const int n = verify_n_;
    verify_n_ = 0;
    const size_t read = verify_read_, written = 1 - read;
    const bool replay = kept < n && c_.has_linear();
    if (replay || mtp_on_) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (replay) encode_replay(enc, kept, read, written);
        // The kept row's hidden state is pending for the MTP head; rows past
        // it are rewritten before a draft reads them.
        const size_t row = static_cast<size_t>(c_.hidden_size) * sizeof(float);
        if (mtp_on_) encode_copy(enc, mtp_h_, mtp_h_, c_.hidden_size, row * static_cast<size_t>(kept), 0);
        end_encoding(enc);
        [cb commit];
        wait(cb);
      }
    }
    position_ = verify_start_ + kept;
    parity_ = static_cast<int>((written + static_cast<size_t>(position_)) % 2);
  }

  // One pass over every step's token, each row at its own sequence's
  // position and slot of the caches (batched_: qk_norm_rope_store and
  // attn_partial read batch_rows_), then lm_head over every row and each
  // row's sampling.
  std::vector<int32_t> decode_batch(const std::vector<BatchStep>& steps) override {
    @autoreleasepool {
      const int n = static_cast<int>(steps.size());
      LK_CHECK(sequences_ > 1, "metal: decode_batch needs a model loaded with several sequences");
      LK_CHECK(n >= 1 && n <= sequences_, "metal: decode_batch takes 1 to max_sequences steps");
      LK_CHECK(!mtp_on_, "metal: decode_batch cannot run while the MTP head follows");
      drain();
      LK_CHECK(verify_n_ == 0, "metal: accept before decode_batch");
      sequence_state_[static_cast<size_t>(current_)] = SequenceState{position_, rope_offset_, parity_};
      int32_t* tokens = static_cast<int32_t*>([batch_tokens_ contents]);
      int32_t* rows = static_cast<int32_t*>([batch_rows_ contents]);
      std::vector<bool> seen(static_cast<size_t>(sequences_), false);
      int keys = 0;
      for (int i = 0; i < n; ++i) {
        const BatchStep& step = steps[static_cast<size_t>(i)];
        LK_CHECK(step.sequence >= 0 && step.sequence < sequences_, "metal: sequence out of range");
        LK_CHECK(!seen[static_cast<size_t>(step.sequence)], "metal: decode_batch takes each sequence once");
        seen[static_cast<size_t>(step.sequence)] = true;
        LK_CHECK(step.token >= 0 && step.token < c_.vocab_size, "token id out of range");
        LK_CHECK(step.step >= 0 && step.step < max_context_, "metal: generation step out of range");
        validate_sampling(step.sampling);
        const SequenceState& state = sequence_state_[static_cast<size_t>(step.sequence)];
        LK_CHECK(state.position + 1 <= max_context_, "context length exceeded");
        tokens[i] = step.token;
        rows[4 * i] = step.sequence;
        rows[4 * i + 1] = state.position;
        rows[4 * i + 2] = state.position + state.rope_offset;
        rows[4 * i + 3] = (state.position + state.parity) % 2;  // the Gated DeltaNet buffer its position reads
        keys = std::max(keys, state.position + 1);
      }
      struct Clear {
        bool& flag;
        ~Clear() { flag = false; }
      } clear{batched_};
      const size_t vocab_bytes = static_cast<size_t>(c_.vocab_size) * sizeof(float);
      id<MTLComputeCommandEncoder> enc = nil;
      const EncodingScope encoding{enc};
      if (paged_ && n == 1) {
        struct Undo {
          int lane, position, parity;
          std::unique_ptr<PagedKvCache::Sequence> boundary;
        };
        const int initial = current_;
        std::vector<Undo> undo;
        undo.reserve(1);
        auto* dst = static_cast<float*>([batch_logits_ contents]);
        try {
          select_sequence(steps[0].sequence);
          undo.push_back({current_, position_, parity_, paged_->checkpoint_next_append()});
          const float* logits = decode(steps[0].token);
          std::memcpy(dst, logits, vocab_bytes);
          select_sequence(initial);
          active_cb_ = [queue_ commandBuffer];
          enc = [active_cb_ computeCommandEncoder];
          return sample_batch(enc, steps);
        } catch (...) {
          end_encoding(enc);
          for (auto& prior : undo) {
            select_sequence(prior.lane);
            paged_->rollback_append(prior.position, std::move(prior.boundary));
            position_ = prior.position;
            parity_ = prior.parity;
          }
          select_sequence(initial);
          throw;
        }
      } else if (paged_) {
        struct Undo {
          int lane, position, rope_offset, parity;
          std::unique_ptr<PagedKvCache::Sequence> boundary;
        };
        const int initial = current_;
        std::vector<Undo> undo;
        undo.reserve(n);
        try {
          for (int i = 0; i < n; ++i) {
            select_sequence(steps[static_cast<size_t>(i)].sequence);
            if (position_ == 0) discard_paged_prefix();
            undo.push_back({current_, position_, rope_offset_, parity_, paged_->checkpoint_next_append()});
            paged_->prepare(position_, 1);
          }
          select_sequence(initial);
          struct ClearBatchSteps {
            const std::vector<BatchStep>*& ptr;
            ~ClearBatchSteps() { ptr = nullptr; }
          } clear_steps{active_batch_steps_};
          active_batch_steps_ = &steps;
          batched_ = true;
          batch_keys_ = keys;
          active_cb_ = [queue_ commandBuffer];
          enc = [active_cb_ computeCommandEncoder];
          encode_forward(enc, batch_tokens_, 0, n, 0, false, 0);
          encode_qmm(enc, lm_head_, h_, n, batch_logits_);
          if (c_.final_logit_softcapping > 0.0f) {
            [enc setComputePipelineState:pipeline("softcap")];
            bind(enc, batch_logits_, 0, 0);
            bytes(enc, c_.final_logit_softcapping, 1);
            bytes(enc, ElementwiseParams{n * c_.vocab_size}, 2);
            encode_elementwise(enc, n * c_.vocab_size);
          }
          section(enc, "lm_head", profiler_ != nullptr ? traffic::linear(w_->lm_head, n) : 0.0);
          auto result = sample_batch(enc, steps);
          for (int i = 0; i < n; ++i) {
            select_sequence(steps[static_cast<size_t>(i)].sequence);
            publish_paged_pass({&steps[static_cast<size_t>(i)].token, 1});
          }
          select_sequence(initial);
          return result;
        } catch (...) {
          end_encoding(enc);
          for (auto& prior : undo) {
            select_sequence(prior.lane);
            paged_->rollback_append(prior.position, std::move(prior.boundary));
            position_ = prior.position;
            rope_offset_ = prior.rope_offset;
            parity_ = prior.parity;
            sequence_state_[static_cast<size_t>(prior.lane)] = SequenceState{position_, rope_offset_, parity_};
          }
          select_sequence(initial);
          throw;
        }
      } else {
        batched_ = true;
        batch_keys_ = keys;
        active_cb_ = [queue_ commandBuffer];
        enc = [active_cb_ computeCommandEncoder];
        encode_forward(enc, batch_tokens_, 0, n, 0, false, 0);
        // The last layer's residual leaves every row final-normed in h_.
        encode_qmm(enc, lm_head_, h_, n, batch_logits_);
        if (c_.final_logit_softcapping > 0.0f) {
          [enc setComputePipelineState:pipeline("softcap")];
          bind(enc, batch_logits_, 0, 0);
          bytes(enc, c_.final_logit_softcapping, 1);
          bytes(enc, ElementwiseParams{n * c_.vocab_size}, 2);
          encode_elementwise(enc, n * c_.vocab_size);
        }
        section(enc, "lm_head", profiler_ != nullptr ? traffic::linear(w_->lm_head, n) : 0.0);
      }
      auto result = sample_batch(enc, steps);
      for (const BatchStep& step : steps) sequence_state_[static_cast<size_t>(step.sequence)].position += 1;
      position_ = sequence_state_[static_cast<size_t>(current_)].position;
      return result;
    }
  }

  const float* batch_logits() const override {
    return batch_logits_ != nil ? static_cast<const float*>([batch_logits_ contents]) : nullptr;
  }

  bool has_mtp() const override { return !paged_ && layers_.size() > static_cast<size_t>(c_.num_layers); }

  void follow_mtp(bool on) override {
    if (on == mtp_on_) return;
    LK_CHECK(!on || !paged_, "metal: paged KV does not support an MTP draft model");
    LK_CHECK(!on || w_->mtp.has_value(), c_.architecture + ": this checkpoint has no multi-token prediction head");
    LK_CHECK(!on || mtp_refused_.empty(), "the MTP head cannot run on Metal: " + mtp_refused_);
    LK_CHECK(!on || position_ == 0, "the MTP head must follow the model from an empty context");
    LK_CHECK(!on || sequences_ == 1, "the MTP head follows a model that holds one sequence");
    mtp_on_ = on;
  }

  // The whole block in one command buffer: each draft's step runs the head's
  // layer on one row at the next position, then its norm, lm_head and an
  // argmax on the device, whose token the next step embeds.
  std::vector<int32_t> mtp_draft(int32_t token, int count, std::vector<float>* logits) override {
    @autoreleasepool {
      drain();
      LK_CHECK(mtp_on_ && position_ > 0, "the MTP head drafts once it has followed a pass");
      LK_CHECK(token >= 0 && token < c_.vocab_size, "token id out of range");
      LK_CHECK(count >= 0 && position_ - 1 + count <= max_context_, "context length exceeded");
      if (logits != nullptr) logits->clear();
      if (count == 0) return {};
      const size_t vocab = static_cast<size_t>(c_.vocab_size);
      if (logits != nullptr && count > mtp_logits_rows_) {
        mtp_logits_ = shared_buffer(static_cast<size_t>(count) * vocab * sizeof(float));
        mtp_logits_rows_ = count;
      }
      static_cast<int32_t*>([token_ contents])[0] = token;
      const size_t layer = static_cast<size_t>(c_.num_layers);
      const GpuLayer& G = layers_[layer];
      active_cb_ = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [active_cb_ computeCommandEncoder];
      const EncodingScope encoding{enc};
      id<MTLComputePipelineState> pick = pipeline("argmax_vocab");
      for (int step = 0; step < count; ++step) {
        // The first draft starts from the pending hidden state, each later
        // one from the head's output (h_).
        encode_mtp_input(enc, token_, 0, step == 0 ? mtp_h_ : h_, 0, 1);
        encode_qmm(enc, mtp_fc_, mtp_in_, 1, x_);
        encode_rms_norm(enc, x_, G.attn_norm, h_, 1);
        encode_layer(enc, layer, 1, position_ - 1 + step, &mtp_final_norm_);
        encode_qmv(enc, lm_head_, h_, 0, logits_, 0);
        if (c_.final_logit_softcapping > 0.0f) {
          [enc setComputePipelineState:pipeline("softcap")];
          bind(enc, logits_, 0, 0);
          bytes(enc, c_.final_logit_softcapping, 1);
          bytes(enc, ElementwiseParams{c_.vocab_size}, 2);
          encode_elementwise(enc, c_.vocab_size);
        }
        section(enc, "lm_head", profiler_ != nullptr ? traffic::linear(w_->lm_head, 1) : 0.0);
        if (logits != nullptr) {
          encode_copy(enc, logits_, mtp_logits_, c_.vocab_size, 0, static_cast<size_t>(step) * vocab * sizeof(float));
        }
        [enc setComputePipelineState:pick];
        bind(enc, logits_, 0, 0);
        bind(enc, token_, 0, 1);
        bind(enc, history_, 0, 2);
        bytes(enc, ArgmaxParams{c_.vocab_size, step}, 3);
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(1024, [pick maxTotalThreadsPerThreadgroup] / 32 * 32),
                                              1, 1)];
        section(enc, "sample", profiler_ != nullptr ? 4.0 * c_.vocab_size : 0.0);
      }
      end_encoding(enc);
      id<MTLCommandBuffer> cb = active_cb_;
      [cb commit];
      wait(cb);
      const int32_t* history = static_cast<const int32_t*>([history_ contents]);
      if (logits != nullptr) {
        const float* rows = static_cast<const float*>([mtp_logits_ contents]);
        logits->assign(rows, rows + static_cast<size_t>(count) * vocab);
      }
      return std::vector<int32_t>(history, history + count);
    }
  }

  std::vector<int32_t> generate(const std::vector<int32_t>& prompt, int max_new, const SamplingParams& sampling,
                                bool stop_at_eos, GenerationTiming* timing, const TokenCallback& on_token,
                                std::vector<float>* first_logits) override {
    if (weight_streaming_active()) {
      return Model::generate(prompt, max_new, sampling, stop_at_eos, timing, on_token, first_logits);
    }
    std::vector<int32_t> out;
    if (first_logits) first_logits->clear();
    if (max_new <= 0) return out;
    validate_sampling(sampling);
    @autoreleasepool {
      drain();
      // Steps encoded during this call sample with these parameters.
      struct Restore {
        SamplingParams& target;
        ~Restore() { target = SamplingParams{}; }
      } restore{sampling_};
      sampling_ = sampling;
      const int available = max_context_ - position_;
      LK_CHECK(prompt.size() <= static_cast<size_t>(available), "context length exceeded");
      const int prompt_len = static_cast<int>(prompt.size());
      LK_CHECK(max_new - 1 <= available - prompt_len, "context length exceeded");
      speculation_stats_ = {};
      // Greedy generation with speculation verifies drafts; it waits for each
      // pass instead of pipelining steps.
      if (speculation_.max_draft > 0 && sampling.greedy()) {
        return generate_speculative(prompt, max_new, sampling, stop_at_eos, timing, on_token, first_logits);
      }
      if (inference_budget()) out.reserve(static_cast<size_t>(max_new));
      const auto& eos = eos_token_ids_;
      auto is_eos = [&](int32_t t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
      const int32_t* history = static_cast<const int32_t*>([history_ contents]);

      const double start = now_seconds();
      run_prefill(prompt.data(), prompt_len);
      if (first_logits) {
        const auto* scores = static_cast<const float*>([logits_ contents]);
        first_logits->assign(scores, scores + vocab_size());
      }
      const double first = now_seconds();
      out.push_back(history[0]);
      InferenceVector<double> times = {first};

      const int base = position_;  // position of the first generated token
      bool stopped = (stop_at_eos && is_eos(out[0])) || (on_token && !on_token(out[0]));
      if (paged_) {
        const int max_inflight = std::max(1, tuning_.inflight_steps);
        int step = 1;
        std::vector<int32_t> page_tokens;
        page_tokens.reserve(PagedKvCache::page_tokens);
        while (!stopped && static_cast<int>(out.size()) < max_new) {
          const int remaining = max_new - static_cast<int>(out.size());
          const int page_room = static_cast<int>(paged_->page_remaining(static_cast<size_t>(position_)));
          const int window = std::max(
              1, static_cast<int>(paged_->prefill_limit(
                     static_cast<size_t>(position_), static_cast<size_t>(std::min({remaining, page_room, chunk_})))));
          paged_->prepare(static_cast<size_t>(position_), static_cast<size_t>(window));
          static_cast<int32_t*>([token_ contents])[0] = out.back();
          std::deque<std::pair<id<MTLCommandBuffer>, int>> inflight;
          int submitted = 0;
          page_tokens.clear();
          while (!stopped && static_cast<int>(page_tokens.size()) < window) {
            while (submitted < window && static_cast<int>(inflight.size()) < max_inflight) {
              id<MTLCommandBuffer> cb = encode_decode_step(position_ + submitted, step + submitted);
              [cb commit];
              inflight.emplace_back(cb, step + submitted);
              ++submitted;
            }
            auto [cb, s] = inflight.front();
            inflight.pop_front();
            wait(cb);
            page_tokens.push_back(out.back());
            times.push_back(now_seconds());
            out.push_back(history[s]);
            if (stop_at_eos && is_eos(out.back())) stopped = true;
            if (on_token && !on_token(out.back())) stopped = true;
          }
          for (auto& [cb, s] : inflight) wait(cb);
          if (!inflight.empty()) mtp_on_ = false;
          if (!page_tokens.empty()) {
            paged_->publish_prefix(page_tokens);
            position_ += static_cast<int>(page_tokens.size());
          }
          step += static_cast<int>(page_tokens.size());
        }
        if (timing) {
          timing->prefill_seconds = first - start;
          timing->decode_seconds = times.back() - first;
          timing->token_times.assign(times.begin(), times.end());
        }
        return out;
      }
      std::deque<std::pair<id<MTLCommandBuffer>, int>> inflight;
      int next_step = 1;
      while (!stopped && static_cast<int>(out.size()) < max_new) {
        while (next_step < max_new && static_cast<int>(inflight.size()) < tuning_.inflight_steps) {
          id<MTLCommandBuffer> cb = encode_decode_step(base + next_step - 1, next_step);
          [cb commit];
          inflight.emplace_back(cb, next_step);
          ++next_step;
        }
        auto [cb, step] = inflight.front();
        inflight.pop_front();
        wait(cb);
        times.push_back(now_seconds());
        out.push_back(history[step]);
        if (stop_at_eos && is_eos(out.back())) stopped = true;
        if (on_token && !on_token(out.back())) stopped = true;
      }
      for (auto& [cb, step] : inflight) wait(cb);
      // A discarded step has moved the MTP head's pending state on, so the
      // head stops following (drafting with it fails closed until reset).
      if (!inflight.empty()) mtp_on_ = false;
      // Steps launched past a stop token are discarded; only consumed tokens advance.
      position_ = base + static_cast<int>(out.size()) - 1;
      if (timing) {
        timing->prefill_seconds = first - start;
        timing->decode_seconds = times.back() - first;
        timing->token_times = std::move(times);
      }
    }
    return out;
  }

 protected:
  bool accepts_injection() const override { return c_.accepts_paged_images(paged_kv_bits(kv_mode_)); }

 private:
  // ---- setup --------------------------------------------------------------

  void validate() {
    LK_CHECK(sequences_ >= 1 && sequences_ <= chunk_, "metal: max_sequences must be 1 to prefill_chunk");
    if (c_.has_linear()) {
      // The conv keeps its taps in registers, and each lane of the recurrence
      // at most 8 rows of a state column.
      LK_CHECK(c_.linear_conv <= 8, "metal: Gated DeltaNet is built for at most 8 conv taps");
      LK_CHECK(c_.linear_k_dim <= 256 && c_.linear_v_dim <= 1024,
               "metal: Gated DeltaNet is built for key heads up to 256 and value heads up to 1024 wide");
    }
    // Experts run only through the quantized matrix-vector kernels, which also
    // read MXFP4; other matrices may be affine-quantized or dense F32/BF16/F16.
    auto check_any = [&](const Linear& l) {
      LK_CHECK(l.quant.quantized(), "metal: " + l.name + " is not quantized; use --backend cpu");
      LK_CHECK(l.cols % 32 == 0 && l.quant.group_size % 32 == 0,
               "metal: " + l.name + " needs cols and group_size divisible by 32");
    };
    auto check = [&](const Linear& l) {
      if (!l.quant.quantized()) {
        LK_CHECK(l.dense != nullptr &&
                     (l.dense_dtype == DType::F32 || l.dense_dtype == DType::BF16 || l.dense_dtype == DType::F16),
                 "metal: " + l.name + " has an unsupported dense dtype");
        return;
      }
      check_any(l);
      LK_CHECK(!l.quant.mxfp4(), "metal: " + l.name + " is mxfp4, which the Metal kernels implement only for "
               "experts so far; use --backend cpu");
    };
    check(w_->embed);
    check(w_->lm_head);
    if (c_.per_layer_input > 0) {
      check(w_->embed_per_layer);
      check(w_->per_layer_model_proj);
    }
    LK_CHECK(c_.num_experts <= 512, "metal: at most 512 experts");
    LK_CHECK(c_.n_group <= 32, "metal: at most 32 expert groups");
    if (c_.mla()) {
      // Four query heads per attention threadgroup over the latent, whose
      // width the kernels are instantiated for.
      const int width = c_.latent_width();
      LK_CHECK(c_.num_heads % 4 == 0, "metal: latent attention needs a multiple of 4 heads");
      LK_CHECK(width == 96 || width == 576, "metal: latent attention is built for kv_lora_rank + "
                                            "qk_rope_head_dim of 576 (or 96); this model has " + std::to_string(width));
    }
    auto check_layer = [&](const DecoderLayer& L, int i) {
      if (c_.is_linear(i)) {
        const bool grouped = L.in_proj_qkvz.rows > 0;
        for (const Linear* l : {&L.in_proj_qkvz, &L.in_proj_ba, &L.in_proj_qkv, &L.in_proj_z, &L.in_proj_b,
                                &L.in_proj_a}) {
          if ((l == &L.in_proj_qkvz || l == &L.in_proj_ba) == grouped) check(*l);
        }
        check(L.out_proj);
      } else {
        for (const Linear* l : {&L.q_proj, &L.o_proj}) check(*l);
      }
      if (c_.mla()) {
        if (c_.q_lora_rank > 0) check(L.q_a_proj);
        check(L.kv_a_proj);
        for (const auto* heads : {&L.embed_q, &L.unembed_out}) {
          for (const Linear& h : *heads) check(h);
        }
        if (L.embed_q.empty()) {
          check(L.kv_b_proj);
        }
      }
      if (c_.is_moe(i)) {
        if (L.router.quant.quantized()) {
          check(L.router);
        } else {
          LK_CHECK(L.router.dense_dtype == DType::F32 || L.router.dense_dtype == DType::BF16 ||
                       L.router.dense_dtype == DType::F16,
                   "metal: " + L.router.name + " has an unsupported dense dtype");
        }
        if (c_.shared_intermediate > 0) {
          for (const Linear* l : {&L.shared_gate, &L.shared_up, &L.shared_down}) check(*l);
        }
        if (c_.shared_expert_gate) check(L.shared_expert_gate);
        for (const auto* experts : {&L.expert_gate, &L.expert_up, &L.expert_down}) {
          for (const Linear& e : *experts) check_any(e);
        }
        const Linear &g = L.expert_gate[0], &u = L.expert_up[0];
        LK_CHECK(g.quant.bits == u.quant.bits && g.quant.group_size == u.quant.group_size &&
                     g.quant.mode == u.quant.mode && g.scale_dtype == u.scale_dtype,
                 "metal: expert gate and up projections must share a format");
      }
      if (!c_.is_moe(i) || c_.experts_beside_mlp) {
        for (const Linear* l : {&L.gate_proj, &L.up_proj, &L.down_proj}) check(*l);
      }
      if (c_.per_layer_input > 0) {
        check(L.per_layer_gate);
        check(L.per_layer_proj);
      }
      if (c_.mla() || c_.is_linear(i)) return;  // no k/v projections
      if (!c_.shares_kv(i)) check(L.k_proj);
      if (!c_.shares_kv(i) && !c_.k_eq_v(i)) check(L.v_proj);
      const int dim = c_.head_dim_of(i), dpl = dim / 32;
      LK_CHECK(dim % 32 == 0 && (dpl == 2 || dpl == 4 || dpl == 8 || dpl == 16),
               "metal: head_dim must be 64, 128, 256 or 512");
      const int kv_heads = c_.kv_heads_of(i);
      LK_CHECK(kv_heads > 0 && c_.num_heads > 0 && c_.num_heads % kv_heads == 0,
               "metal: query heads must be a positive multiple of KV heads");
    };
    for (int i = 0; i < c_.num_layers; ++i) check_layer(w_->layers[static_cast<size_t>(i)], i);
    // An MTP head the kernels cannot read leaves the decoder running here and
    // refuses MTP drafting with the reason.
    if (w_->mtp) {
      try {
        check(w_->mtp->fc);
        check_layer(w_->mtp->layer, c_.num_layers);
      } catch (const Error& e) {
        // The reason is quoted inside another error, so without its prefix.
        const std::string reason = e.what(), prefix = "lokahi: ";
        mtp_refused_ = reason.rfind(prefix, 0) == 0 ? reason.substr(prefix.size()) : reason;
      }
    }
  }

  static int dense_dtype_code(DType dt) {
    return dt == DType::BF16 ? 1 : dt == DType::F16 ? 2 : 0;
  }

  GpuLinear add_linear(WeightArena& arena, const Linear& l, std::vector<std::pair<GpuLinear*, std::array<size_t, 3>>>& fix,
                       GpuLinear* target) {
    GpuLinear g;
    g.rows = static_cast<int>(l.rows);
    g.cols = static_cast<int>(l.cols);
    if (!l.quant.quantized()) {
      g.dense = true;
      g.dense_dtype = dense_dtype_code(l.dense_dtype);
      g.bf16 = l.dense_dtype == DType::BF16;
      const size_t bytes = static_cast<size_t>(l.rows) * static_cast<size_t>(l.cols) * dtype_size(l.dense_dtype);
      const size_t data_id = arena.add(l.dense, bytes, 8);
      fix.push_back({target, {data_id, data_id, data_id}});
      return g;
    }
    g.bits = l.quant.bits;
    g.group = l.quant.group_size;
    g.bf16 = l.scale_dtype == DType::BF16;
    const size_t words = static_cast<size_t>(l.rows * l.words_per_row()) * 4;
    const size_t scales = static_cast<size_t>(l.rows * l.groups_per_row()) * 2;
    fix.push_back({target, {arena.add(l.words, words, 8), arena.add(l.scales, scales, 2), arena.add(l.biases, scales, 2)}});
    return g;
  }

  // Binds a stack of expert matrices zero-copy when already contiguous in the
  // mapped checkpoint (MLX stacked expert tensors); falls back to staging copy
  // only for per-expert split tensors.
  void add_experts(WeightArena& arena, const std::vector<Linear>& experts, GpuExperts* target) {
    const Linear& first = experts[0];
    target->rows = static_cast<int>(first.rows);
    target->cols = static_cast<int>(first.cols);
    target->bits = first.quant.bits;
    target->group = first.quant.group_size;
    target->bf16 = first.scale_dtype == DType::BF16;
    target->mxfp4 = first.quant.mxfp4();
    const size_t words = static_cast<size_t>(first.rows * first.words_per_row()) * 4;
    // MXFP4 groups carry one exponent byte and no biases (a 4-byte stand-in).
    const size_t scales = static_cast<size_t>(first.rows * first.groups_per_row()) * (target->mxfp4 ? 1 : 2);
    std::array<size_t, 3> ids{};
    const std::array<size_t, 3> sizes = {words, scales, target->mxfp4 ? 0 : scales};
    auto part_ptr = [&](int part, size_t e) -> const void* {
      return part == 0   ? static_cast<const void*>(experts[e].words)
             : part == 1 ? (target->mxfp4 ? static_cast<const void*>(experts[e].exponents)
                                          : static_cast<const void*>(experts[e].scales))
                         : static_cast<const void*>(experts[e].biases);
    };
    for (int part = 0; part < 3; ++part) {
      if (sizes[part] == 0) {
        std::vector<uint8_t>& stage = staged_.emplace_back(4, 0);
        ids[static_cast<size_t>(part)] = arena.add(stage.data(), stage.size(), 4);
        continue;
      }
      const size_t req_align = (part == 0) ? 8 : (target->mxfp4 ? 1 : 2);
      const auto* base_ptr = static_cast<const uint8_t*>(part_ptr(part, 0));
      bool contiguous = (base_ptr != nullptr);
      for (size_t e = 1; contiguous && e < experts.size(); ++e) {
        if (static_cast<const uint8_t*>(part_ptr(part, e)) != base_ptr + e * sizes[part]) {
          contiguous = false;
        }
      }
      if (contiguous) {
        ids[static_cast<size_t>(part)] = arena.add(base_ptr, sizes[part] * experts.size(), req_align);
        continue;
      }
      const size_t total = sizes[part] * experts.size();
      std::vector<uint8_t>& stage = staged_.emplace_back(total);
      if (total >= 4ull * 1024 * 1024 && experts.size() > 1) {
        const unsigned threads = std::min<unsigned>(8u, std::max<unsigned>(2u, std::thread::hardware_concurrency()));
        ThreadPool pool(threads);
        pool.parallel_for(experts.size(), [&](size_t b, size_t end_e) {
          for (size_t e = b; e < end_e; ++e) {
            std::memcpy(stage.data() + e * sizes[part], part_ptr(part, e), sizes[part]);
          }
        });
      } else {
        for (size_t e = 0; e < experts.size(); ++e) {
          std::memcpy(stage.data() + e * sizes[part], part_ptr(part, e), sizes[part]);
        }
      }
      ids[static_cast<size_t>(part)] = arena.add(stage.data(), stage.size(), req_align);
    }
    expert_fix_.push_back({target, ids});
  }

  bool weight_streaming_active() const noexcept { return moe_streaming_ || rolling_slots_ > 0; }

  FileSlice locate_file_slice(const void* ptr, size_t bytes, size_t dst_offset) const {
    if (bytes == 0) return {};
    LK_CHECK(w_->checkpoint != nullptr, "metal: weight streaming requires a file-backed checkpoint");
    for (const auto& mf : w_->checkpoint->files()) {
      if (mf && mf->contains_range(ptr, bytes)) {
        const auto off = static_cast<uint64_t>(static_cast<const uint8_t*>(ptr) - mf->data());
        return FileSlice{mf->path(), off, bytes, dst_offset};
      }
    }
    throw Error("metal: streamed weight tensor does not map to a checkpoint file shard");
  }

  static size_t linear_slot_bytes(const Linear& l) {
    if (l.rows == 0 || l.cols == 0) return 0;
    if (!l.quant.quantized()) {
      return align_up(static_cast<size_t>(l.rows) * static_cast<size_t>(l.cols) * dtype_size(l.dense_dtype), 256);
    }
    const size_t words = static_cast<size_t>(l.rows * l.words_per_row()) * 4;
    const size_t scales = static_cast<size_t>(l.rows * l.groups_per_row()) * 2;
    return align_up(words, 256) + 2 * align_up(scales, 256);
  }

  size_t estimate_layer_matrix_bytes(const DecoderLayer& L, int layer) const {
    size_t b = 0;
    if (c_.is_linear(layer)) {
      if (L.in_proj_qkvz.rows > 0) {
        b += linear_slot_bytes(L.in_proj_qkvz) + linear_slot_bytes(L.in_proj_ba);
      } else {
        b += linear_slot_bytes(L.in_proj_qkv) + linear_slot_bytes(L.in_proj_z) +
             linear_slot_bytes(L.in_proj_b) + linear_slot_bytes(L.in_proj_a);
      }
      b += linear_slot_bytes(L.out_proj);
    } else {
      b += linear_slot_bytes(L.q_proj) + linear_slot_bytes(L.o_proj);
      if (!c_.shares_kv(layer) && !c_.mla()) b += linear_slot_bytes(L.k_proj);
      if (!c_.shares_kv(layer) && !c_.k_eq_v(layer) && !c_.mla()) b += linear_slot_bytes(L.v_proj);
      if (c_.attn_gate_proj) b += linear_slot_bytes(L.attn_gate);
    }
    if (c_.per_layer_input > 0) {
      b += linear_slot_bytes(L.per_layer_gate) + linear_slot_bytes(L.per_layer_proj);
    }
    if (!c_.is_moe(layer) || c_.experts_beside_mlp) {
      b += linear_slot_bytes(L.gate_proj) + linear_slot_bytes(L.up_proj) + linear_slot_bytes(L.down_proj);
    }
    return b;
  }

  GpuLinear add_rolling_linear(const Linear& l, id<MTLBuffer> buf, size_t& cursor, std::vector<FileSlice>& slices) {
    GpuLinear g;
    g.rows = static_cast<int>(l.rows);
    g.cols = static_cast<int>(l.cols);
    if (!l.quant.quantized()) {
      g.dense = true;
      g.dense_dtype = dense_dtype_code(l.dense_dtype);
      g.bf16 = l.dense_dtype == DType::BF16;
      const size_t bytes = static_cast<size_t>(l.rows) * static_cast<size_t>(l.cols) * dtype_size(l.dense_dtype);
      g.words = {buf, cursor};
      g.scales = g.words;
      g.biases = g.words;
      slices.push_back(locate_file_slice(l.dense, bytes, cursor));
      cursor += align_up(bytes, 256);
      return g;
    }
    g.bits = l.quant.bits;
    g.group = l.quant.group_size;
    g.bf16 = l.scale_dtype == DType::BF16;
    const size_t words = static_cast<size_t>(l.rows * l.words_per_row()) * 4;
    const size_t scales = static_cast<size_t>(l.rows * l.groups_per_row()) * 2;
    g.words = {buf, cursor};
    slices.push_back(locate_file_slice(l.words, words, cursor));
    cursor += align_up(words, 256);
    g.scales = {buf, cursor};
    slices.push_back(locate_file_slice(l.scales, scales, cursor));
    cursor += align_up(scales, 256);
    g.biases = {buf, cursor};
    slices.push_back(locate_file_slice(l.biases, scales, cursor));
    cursor += align_up(scales, 256);
    return g;
  }

  void upload(UploadedWeightRegions* shared) {
    total_matrix_bytes_ = w_->matrix_bytes();
    const bool want_stream =
        shared == nullptr && max_resident_weight_bytes_.has_value() && *max_resident_weight_bytes_ < total_matrix_bytes_;
    if (want_stream && w_->checkpoint) {
      for (const auto& mf : w_->checkpoint->files()) {
        if (mf) validate_ssd_weight_path(mf->path());
      }
    }
    const bool try_moe_stream = want_stream && c_.num_experts > 0;
    const bool try_rolling_stream = want_stream && c_.num_experts == 0 && !c_.mla();
    if (want_stream && !try_moe_stream && !try_rolling_stream) {
      throw ByteBudgetExceeded("metal: max_resident_weight_bytes (" +
                               std::to_string(*max_resident_weight_bytes_) +
                               ") is below checkpoint weight bytes (" + std::to_string(total_matrix_bytes_) + ")");
    }

    WeightArena arena(device_);
    if (!want_stream) {
      if (w_->checkpoint) arena.register_mapped_files(w_->checkpoint->files());
      if (w_->mtp && w_->mtp->checkpoint) arena.register_mapped_files(w_->mtp->checkpoint->files());
    }
    std::vector<std::pair<GpuLinear*, std::array<size_t, 3>>> linear_fix;
    std::vector<std::pair<BufRef*, size_t>> vector_fix;
    auto add_vector = [&](std::span<const float> v, BufRef* target) {
      vector_fix.push_back({target, arena.add(v.data(), v.size() * sizeof(float), 4)});
    };

    embed_ = add_linear(arena, w_->embed, linear_fix, &embed_);
    if (w_->tied_lm_head) {
      tied_ = true;
    } else {
      lm_head_ = add_linear(arena, w_->lm_head, linear_fix, &lm_head_);
    }
    add_vector(w_->final_norm, &final_norm_);
    // A scale-free norm is one with weights making (norm_offset + weight) one.
    // The arena reads its sources at upload, so the weights live in a member.
    if (c_.embed_norm) {
      unit_norm_data_.assign(static_cast<size_t>(c_.hidden_size), 1.0f - c_.norm_offset);
      add_vector(unit_norm_data_, &unit_norm_);
    }
    if (c_.per_layer_input > 0) {
      embed_per_layer_ = add_linear(arena, w_->embed_per_layer, linear_fix, &embed_per_layer_);
      per_layer_model_proj_ = add_linear(arena, w_->per_layer_model_proj, linear_fix, &per_layer_model_proj_);
      add_vector(w_->per_layer_proj_norm, &per_layer_proj_norm_);
    }
    for (int i = 0; i < c_.num_layers; ++i) {
      max_head_dim_ = std::max(max_head_dim_, c_.head_dim_of(i));
      max_kv_width_ = std::max(max_kv_width_, c_.kv_heads_of(i) * c_.head_dim_of(i));
      max_inter_ = std::max(max_inter_, c_.intermediate_of(i));
    }
    if (c_.mla()) {  // attention runs over latent-wide heads
      max_head_dim_ = std::max(max_head_dim_, c_.latent_width());
      max_kv_width_ = std::max(max_kv_width_, c_.latent_width());
    }
    // Bound in place of norms a family does not have; kernels never read it.
    placeholder_data_.assign(static_cast<size_t>(std::max({c_.hidden_size, max_head_dim_, c_.num_heads * max_head_dim_,
                                                            c_.per_layer_input})),
                             0.0f);
    add_vector(placeholder_data_, &placeholder_);

    for (const double f : c_.rope_inv_freq(true)) inv_freq_local_.push_back(static_cast<float>(f));
    for (const double f : c_.rope_inv_freq(false)) inv_freq_global_.push_back(static_cast<float>(f));
    add_vector(inv_freq_local_, &inv_freq_local_buf_);
    add_vector(inv_freq_global_, &inv_freq_global_buf_);

    std::vector<std::pair<BufRef*, BufRef*>> placeholders;
    auto add_optional = [&](std::span<const float> v, BufRef* target) {
      if (v.empty()) placeholders.push_back({target, &placeholder_});
      else add_vector(v, target);
    };
    // The MTP head's layer, when it runs here, follows the decoder's.
    const bool mtp = w_->mtp.has_value() && mtp_refused_.empty();
    layers_.resize(w_->layers.size() + (mtp ? 1 : 0));

    // Pre-plan dense rolling-layer window when requested.
    RollingLayerPlan rolling_plan{};
    if (try_rolling_stream) {
      std::vector<size_t> layer_bytes(w_->layers.size(), 0);
      size_t backbone_est = linear_slot_bytes(w_->embed) + (w_->tied_lm_head ? 0 : linear_slot_bytes(w_->lm_head)) +
                            linear_slot_bytes(w_->embed_per_layer) + linear_slot_bytes(w_->per_layer_model_proj);
      backbone_est += align_up(w_->final_norm.size() * sizeof(float), 256) + 8192;
      for (size_t i = 0; i < w_->layers.size(); ++i) {
        const DecoderLayer& L = w_->layers[i];
        layer_bytes[i] = estimate_layer_matrix_bytes(L, static_cast<int>(i));
        // 1D norms/taps stay pinned in the arena.
        for (const auto* vec : {&L.attn_norm, &L.mlp_norm, &L.attn_post_norm, &L.mlp_post_norm, &L.q_norm, &L.k_norm,
                                &L.q_bias, &L.k_bias, &L.v_bias, &L.o_bias, &L.sinks, &L.conv, &L.decay_rate,
                                &L.dt_bias, &L.linear_norm, &L.per_layer_norm}) {
          if (!vec->empty()) backbone_est += align_up(vec->size() * sizeof(float), 256);
        }
      }
      if (mtp) {
        backbone_est += linear_slot_bytes(w_->mtp->fc) +
                        estimate_layer_matrix_bytes(w_->mtp->layer, c_.num_layers) + 16384;
      }
      rolling_plan = plan_rolling_layers(backbone_est, layer_bytes, *max_resident_weight_bytes_,
                                         weight_prefetch_distance_);
      if (rolling_plan.rolling_slots > 0) {
        pinned_layers_ = rolling_plan.pinned_layers;
        rolling_slots_ = rolling_plan.rolling_slots;
        unpinned_layer_slices_.resize(w_->layers.size());
        for (size_t s = 0; s < rolling_slots_; ++s) {
          rolling_bufs_[s] = allocate_metal_buffer(
              device_, std::max<size_t>(rolling_plan.slot_bytes, 256),
              MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked);
          LK_CHECK(rolling_bufs_[s] != nil, "metal: rolling layer slot allocation failed");
        }
        weight_io_ = std::make_unique<MetalWeightIO>(device_);
      }
    }

    for (size_t i = 0; i < layers_.size(); ++i) {
      const DecoderLayer& L = i < w_->layers.size() ? w_->layers[i] : w_->mtp->layer;
      GpuLayer& G = layers_[i];
      const int layer = static_cast<int>(i);
      const bool unpinned_dense = rolling_slots_ > 0 && i < w_->layers.size() && i >= pinned_layers_;
      id<MTLBuffer> roll_buf = unpinned_dense ? rolling_bufs_[(i - pinned_layers_) % rolling_slots_] : nil;
      size_t roll_cursor = 0;
      auto bind_lin = [&](const Linear& lin, GpuLinear* target) -> GpuLinear {
        if (unpinned_dense) return add_rolling_linear(lin, roll_buf, roll_cursor, unpinned_layer_slices_[i]);
        return add_linear(arena, lin, linear_fix, target);
      };

      G.head_dim = c_.head_dim_of(layer);
      G.kv_heads = c_.kv_heads_of(layer);
      G.inter = c_.intermediate_of(layer);
      G.own_kv = !c_.shares_kv(layer);
      G.k_eq_v = c_.k_eq_v(layer);
      G.scalar = L.layer_scalar;
      G.linear = c_.is_linear(layer);
      if (G.linear) {
        G.grouped = L.in_proj_qkvz.rows > 0;
        if (G.grouped) {
          G.in_qkvz = bind_lin(L.in_proj_qkvz, &G.in_qkvz);
          G.in_ba = bind_lin(L.in_proj_ba, &G.in_ba);
        } else {
          G.in_qkv = bind_lin(L.in_proj_qkv, &G.in_qkv);
          G.in_z = bind_lin(L.in_proj_z, &G.in_z);
          G.in_b = bind_lin(L.in_proj_b, &G.in_b);
          G.in_a = bind_lin(L.in_proj_a, &G.in_a);
        }
        G.out_proj = bind_lin(L.out_proj, &G.out_proj);
      } else {
        G.q = bind_lin(L.q_proj, &G.q);
        if (G.own_kv && !c_.mla()) G.k = bind_lin(L.k_proj, &G.k);
        if (G.own_kv && !G.k_eq_v && !c_.mla()) G.v = bind_lin(L.v_proj, &G.v);
        G.o = bind_lin(L.o_proj, &G.o);
        if (c_.attn_gate_proj) G.attn_gate = bind_lin(L.attn_gate, &G.attn_gate);
      }
      add_optional(L.conv, &G.conv_taps);
      add_optional(L.decay_rate, &G.decay_rate);
      add_optional(L.dt_bias, &G.dt_bias);
      add_optional(L.linear_norm, &G.linear_norm);
      if (c_.mla()) {
        if (c_.q_lora_rank > 0) G.q_a = add_linear(arena, L.q_a_proj, linear_fix, &G.q_a);
        G.kv_a = add_linear(arena, L.kv_a_proj, linear_fix, &G.kv_a);
        G.absorbed = !L.embed_q.empty();
        if (G.absorbed) {
          add_experts(arena, L.embed_q, &G.embed_q);
        } else {
          G.kv_b = add_linear(arena, L.kv_b_proj, linear_fix, &G.kv_b);
        }
        add_experts(arena, L.unembed_out, &G.unembed_out);
      }
      add_optional(L.q_a_norm, &G.q_a_norm);
      add_optional(L.kv_a_norm, &G.kv_a_norm);
      G.moe = c_.is_moe(layer);
      if (G.moe) {
        G.router_dense = !L.router.quant.quantized();
        if (G.router_dense) {
          G.dense_router.rows = static_cast<int>(L.router.rows);
          G.dense_router.cols = static_cast<int>(L.router.cols);
          G.dense_router.dtype = L.router.dense_dtype == DType::BF16 ? 1 : L.router.dense_dtype == DType::F16 ? 2 : 0;
          const size_t bytes = static_cast<size_t>(L.router.rows * L.router.cols) * dtype_size(L.router.dense_dtype);
          dense_fix_.push_back({&G.dense_router.data, arena.add(L.router.dense, bytes)});
        } else {
          G.router = add_linear(arena, L.router, linear_fix, &G.router);
        }
        if (c_.shared_intermediate > 0) {
          G.shared_gate = add_linear(arena, L.shared_gate, linear_fix, &G.shared_gate);
          G.shared_up = add_linear(arena, L.shared_up, linear_fix, &G.shared_up);
          G.shared_down = add_linear(arena, L.shared_down, linear_fix, &G.shared_down);
        }
        if (c_.shared_expert_gate) {
          G.shared_expert_gate = add_linear(arena, L.shared_expert_gate, linear_fix, &G.shared_expert_gate);
        }
        if (!try_moe_stream || i >= w_->layers.size()) {
          add_experts(arena, L.expert_gate, &G.expert_gate);
          add_experts(arena, L.expert_up, &G.expert_up);
          add_experts(arena, L.expert_down, &G.expert_down);
        }
      }
      add_optional(L.router_bias, &G.router_bias);
      add_optional(L.router_correction, &G.router_correction);
      if (!try_moe_stream || i >= w_->layers.size() || !G.moe) {
        add_optional(L.expert_gate_bias, &G.expert_gate.bias);
        add_optional(L.expert_up_bias, &G.expert_up.bias);
        add_optional(L.expert_down_bias, &G.expert_down.bias);
      }
      add_optional(L.o_bias, &G.o_bias);
      add_optional(L.sinks, &G.sinks);
      if (c_.per_layer_input > 0) {
        G.pl_gate = bind_lin(L.per_layer_gate, &G.pl_gate);
        G.pl_proj = bind_lin(L.per_layer_proj, &G.pl_proj);
      }
      add_optional(L.per_layer_norm, &G.pl_norm);
      add_optional(L.router_input_scale, &G.router_input_scale);
      add_optional(L.per_expert_scale, &G.per_expert_scale);
      add_optional(L.mlp_post_norm_1, &G.mlp_post_norm_1);
      add_optional(L.expert_norm, &G.expert_norm);
      add_optional(L.expert_post_norm, &G.expert_post_norm);
      if (!G.moe || c_.experts_beside_mlp) {
        G.gate = bind_lin(L.gate_proj, &G.gate);
        G.up = bind_lin(L.up_proj, &G.up);
        G.down = bind_lin(L.down_proj, &G.down);
      }
      add_vector(L.attn_norm, &G.attn_norm);
      add_vector(L.mlp_norm, &G.mlp_norm);
      add_optional(L.attn_post_norm, &G.attn_post_norm);
      add_optional(L.mlp_post_norm, &G.mlp_post_norm);
      add_optional(L.q_norm, &G.q_norm);
      add_optional(L.k_norm, &G.k_norm);
      add_optional(L.q_bias, &G.q_bias);
      add_optional(L.k_bias, &G.k_bias);
      add_optional(L.v_bias, &G.v_bias);
    }
    if (mtp) {
      mtp_fc_ = add_linear(arena, w_->mtp->fc, linear_fix, &mtp_fc_);
      add_vector(w_->mtp->embedding_norm, &mtp_embedding_norm_);
      add_vector(w_->mtp->hidden_norm, &mtp_hidden_norm_);
      add_vector(w_->mtp->final_norm, &mtp_final_norm_);
    }
    arena.finalize(shared, shared == nullptr && w_.use_count() == 1, /*allow_zero_copy=*/!want_stream);
    load_stats_.zero_copy_weight_bytes = arena.zero_copy_bytes();
    load_stats_.copied_weight_bytes = arena.copied_bytes();
    staged_.clear();  // the arena has copied the staged expert stacks
    for (auto& [target, ids] : expert_fix_) {
      target->words = arena.get(ids[0]);
      target->scales = arena.get(ids[1]);
      target->biases = arena.get(ids[2]);
    }
    expert_fix_.clear();
    for (auto& [target, id] : dense_fix_) *target = arena.get(id);
    dense_fix_.clear();
    for (auto& [target, ids] : linear_fix) {
      target->words = arena.get(ids[0]);
      target->scales = arena.get(ids[1]);
      target->biases = arena.get(ids[2]);
    }
    for (auto& [target, id] : vector_fix) *target = arena.get(id);
    for (auto& [target, source] : placeholders) *target = *source;
    if (tied_) lm_head_ = embed_;

    if (try_moe_stream) {
      setup_moe_expert_streamer(arena.bytes());
      device_weight_bytes_ = arena.bytes() + [moe_cache_buf_ length];
    } else if (rolling_slots_ > 0) {
      if (weight_io_) {
        std::vector<std::string> backing_paths;
        for (const auto& layer_slices : unpinned_layer_slices_) {
          for (const auto& s : layer_slices) {
            if (!s.path.empty() &&
                std::find(backing_paths.begin(), backing_paths.end(), s.path) == backing_paths.end()) {
              backing_paths.push_back(s.path);
            }
          }
        }
        weight_io_->warm_handles(backing_paths);
      }
      device_weight_bytes_ = arena.bytes() + rolling_slots_ * [rolling_bufs_[0] length];
      LK_CHECK(device_weight_bytes_ <= *max_resident_weight_bytes_,
               "metal: rolling residency exceeded max_resident_weight_bytes");
    } else {
      device_weight_bytes_ = arena.bytes();
    }
  }

  size_t compute_moe_cache_layout(size_t slots, std::array<size_t, 12>& out_offsets) const noexcept {
    size_t cursor = 0;
    for (size_t p = 0; p < moe_part_bytes_.size(); ++p) {
      out_offsets[p] = cursor;
      cursor += align_up(std::max<size_t>(16, slots * moe_part_bytes_[p]), 256);
    }
    return cursor;
  }

  void rebind_moe_layers(id<MTLBuffer> buf, const std::array<size_t, 12>& offsets) {
    for (size_t i = 0; i < w_->layers.size(); ++i) {
      if (!c_.is_moe(static_cast<int>(i))) continue;
      GpuLayer& G = layers_[i];
      auto rebind = [&](GpuExperts& target, size_t p0, size_t bias_p) {
        target.words = {buf, offsets[p0]};
        target.scales = {buf, offsets[p0 + 1]};
        target.biases = {buf, offsets[p0 + 2]};
        target.bias = c_.expert_bias ? BufRef{buf, offsets[bias_p]} : placeholder_;
      };
      rebind(G.expert_gate, 0, 9);
      rebind(G.expert_up, 3, 10);
      rebind(G.expert_down, 6, 11);
    }
  }

  void setup_moe_expert_streamer(size_t pinned_arena_bytes) {
    const size_t budget = *max_resident_weight_bytes_;
    if (budget <= pinned_arena_bytes) {
      throw ByteBudgetExceeded("metal: max_resident_weight_bytes (" + std::to_string(budget) +
                               ") is below pinned MoE backbone (" + std::to_string(pinned_arena_bytes) + " bytes)");
    }
    int ref_layer = -1;
    size_t moe_layer_count = 0;
    for (size_t i = 0; i < w_->layers.size(); ++i) {
      if (c_.is_moe(static_cast<int>(i))) {
        if (ref_layer < 0) ref_layer = static_cast<int>(i);
        ++moe_layer_count;
      }
    }
    LK_CHECK(ref_layer >= 0, "metal: MoE model has no MoE layers");
    const DecoderLayer& R = w_->layers[static_cast<size_t>(ref_layer)];
    const Linear &rg = R.expert_gate[0], &ru = R.expert_up[0], &rd = R.expert_down[0];
    const bool mxfp4_gu = rg.quant.mxfp4(), mxfp4_d = rd.quant.mxfp4();
    const size_t gu_words = static_cast<size_t>(rg.rows * rg.words_per_row()) * 4;
    const size_t gu_scales = static_cast<size_t>(rg.rows * rg.groups_per_row()) * (mxfp4_gu ? 1 : 2);
    const size_t gu_biases = mxfp4_gu ? 0 : gu_scales;
    const size_t d_words = static_cast<size_t>(rd.rows * rd.words_per_row()) * 4;
    const size_t d_scales = static_cast<size_t>(rd.rows * rd.groups_per_row()) * (mxfp4_d ? 1 : 2);
    const size_t d_biases = mxfp4_d ? 0 : d_scales;
    const size_t gu_out_bias = c_.expert_bias ? static_cast<size_t>(rg.rows) * sizeof(float) : 0;
    const size_t d_out_bias = c_.expert_bias ? static_cast<size_t>(rd.rows) * sizeof(float) : 0;

    moe_part_bytes_ = {gu_words, gu_scales, gu_biases, gu_words, gu_scales, gu_biases,
                       d_words, d_scales, d_biases, gu_out_bias, gu_out_bias, d_out_bias};
    moe_pinned_backbone_bytes_ = pinned_arena_bytes;
    moe_slot_bytes_est_ = 0;
    moe_slots_cacheline_disjoint_ = true;
    for (size_t p = 0; p < 9; ++p) {
      moe_slot_bytes_est_ += moe_part_bytes_[p];
      if (moe_part_bytes_[p] > 0 && (moe_part_bytes_[p] % 64) != 0) moe_slots_cacheline_disjoint_ = false;
    }
    moe_slot_bytes_est_ += moe_part_bytes_[9] + moe_part_bytes_[10] + moe_part_bytes_[11];
    auto cache_bytes_for = [&](size_t slots) {
      std::array<size_t, 12> tmp{};
      return compute_moe_cache_layout(slots, tmp);
    };

    const size_t headroom = budget - pinned_arena_bytes;
    const size_t min_slots = static_cast<size_t>(c_.experts_per_token);
    if (cache_bytes_for(min_slots) > headroom) {
      throw ByteBudgetExceeded("metal: max_resident_weight_bytes (" + std::to_string(budget) +
                               ") cannot hold pinned MoE backbone plus top-" + std::to_string(min_slots) + " experts");
    }
    const size_t max_slots = moe_layer_count * static_cast<size_t>(c_.num_experts);
    moe_min_slots_ = min_slots;
    moe_max_slots_ = max_slots;
    size_t lo = min_slots, hi = max_slots;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo + 1) / 2;
      if (cache_bytes_for(mid) <= headroom) lo = mid;
      else hi = mid - 1;
    }
    const size_t slots = lo;
    const size_t total_buf = compute_moe_cache_layout(slots, moe_region_offsets_);
    moe_cache_buf_ = allocate_metal_buffer(device_, total_buf, MTLResourceStorageModeShared);
    LK_CHECK(moe_cache_buf_ != nil, "metal: ExpertCache buffer allocation failed");
    std::memset([moe_cache_buf_ contents], 0, total_buf);

    // Precompute contiguous packed expert-row layout (for LOKAHIPK single-read I/O).
    size_t row_cur = 0;
    for (size_t p = 0; p < 9; ++p) {
      moe_row_bank_offsets_[p] = row_cur;
      if (moe_part_bytes_[p] > 0) row_cur = align_up(row_cur + moe_part_bytes_[p], 16);
    }
    moe_row_packed_bytes_ = row_cur;
    moe_row_stride_ = align_up(std::max<size_t>(16, moe_row_packed_bytes_), 256);

    moe_expert_slices_.resize(w_->layers.size());
    if (c_.expert_bias) moe_expert_out_biases_.resize(w_->layers.size());
    for (size_t i = 0; i < w_->layers.size(); ++i) {
      if (!c_.is_moe(static_cast<int>(i))) continue;
      const DecoderLayer& L = w_->layers[i];
      GpuLayer& G = layers_[i];
      const Linear &lg = L.expert_gate[0], &lu = L.expert_up[0], &ld = L.expert_down[0];
      LK_CHECK(lg.rows == rg.rows && lg.cols == rg.cols && lg.quant.bits == rg.quant.bits &&
                   lg.quant.group_size == rg.quant.group_size && lg.scale_dtype == rg.scale_dtype &&
                   lg.quant.mxfp4() == mxfp4_gu && lu.rows == ru.rows && ld.rows == rd.rows &&
                   ld.cols == rd.cols && ld.quant.bits == rd.quant.bits &&
                   ld.quant.group_size == rd.quant.group_size && ld.scale_dtype == rd.scale_dtype &&
                   ld.quant.mxfp4() == mxfp4_d,
               "metal: heterogeneous MoE expert shapes across layers are not supported by ExpertCache");
      auto init_exp = [&](GpuExperts& target, const Linear& first, size_t p0, size_t bias_p) {
        target.rows = static_cast<int>(first.rows);
        target.cols = static_cast<int>(first.cols);
        target.bits = first.quant.bits;
        target.group = first.quant.group_size;
        target.bf16 = first.scale_dtype == DType::BF16;
        target.mxfp4 = first.quant.mxfp4();
        target.words = {moe_cache_buf_, moe_region_offsets_[p0]};
        target.scales = {moe_cache_buf_, moe_region_offsets_[p0 + 1]};
        target.biases = {moe_cache_buf_, moe_region_offsets_[p0 + 2]};
        target.bias = c_.expert_bias ? BufRef{moe_cache_buf_, moe_region_offsets_[bias_p]} : placeholder_;
      };
      init_exp(G.expert_gate, lg, 0, 9);
      init_exp(G.expert_up, lu, 3, 10);
      init_exp(G.expert_down, ld, 6, 11);

      auto& layer_slices = moe_expert_slices_[i];
      layer_slices.resize(static_cast<size_t>(c_.num_experts));
      for (int e = 0; e < c_.num_experts; ++e) {
        const auto ue = static_cast<size_t>(e);
        auto& es = layer_slices[ue];
        auto rec = [&](const Linear& m, bool mxfp4, size_t p0) {
          es[p0] = locate_file_slice(m.words, moe_part_bytes_[p0], 0);
          es[p0 + 1] = locate_file_slice(mxfp4 ? static_cast<const void*>(m.exponents)
                                               : static_cast<const void*>(m.scales),
                                         moe_part_bytes_[p0 + 1], 0);
          if (!mxfp4) es[p0 + 2] = locate_file_slice(m.biases, moe_part_bytes_[p0 + 2], 0);
        };
        rec(L.expert_gate[ue], mxfp4_gu, 0);
        rec(L.expert_up[ue], mxfp4_gu, 3);
        rec(L.expert_down[ue], mxfp4_d, 6);
      }
      if (c_.expert_bias) {
        moe_expert_out_biases_[i] = {
            std::vector<float>(L.expert_gate_bias.begin(), L.expert_gate_bias.end()),
            std::vector<float>(L.expert_up_bias.begin(), L.expert_up_bias.end()),
            std::vector<float>(L.expert_down_bias.begin(), L.expert_down_bias.end()),
        };
      }
    }

    // Optional contiguous 4 KiB-aligned LOKAHIPK expert-row pack (turns 9 scattered reads
    // per cold expert into 1 contiguous direct NVMe I/O).
    std::filesystem::path pack_path;
    if (!expert_pack_path_.empty()) {
      pack_path = expert_pack_path_;
    } else if (w_->checkpoint && !w_->checkpoint->files().empty() && w_->checkpoint->files()[0]) {
      pack_path = std::filesystem::path(w_->checkpoint->files()[0]->path()).parent_path() / "lokahi_experts.pack";
    }
    if (!pack_path.empty()) {
      std::error_code ec;
      const bool exists = std::filesystem::exists(pack_path, ec) && !ec;
      if (!exists && build_expert_pack_) {
        std::vector<std::vector<std::byte>> row_blobs;
        std::vector<WeightPackWriteEntry> entries;
        row_blobs.reserve(moe_layer_count * static_cast<size_t>(c_.num_experts));
        entries.reserve(moe_layer_count * static_cast<size_t>(c_.num_experts));
        for (size_t i = 0; i < w_->layers.size(); ++i) {
          if (!c_.is_moe(static_cast<int>(i))) continue;
          const DecoderLayer& L = w_->layers[i];
          for (int e = 0; e < c_.num_experts; ++e) {
            const auto ue = static_cast<size_t>(e);
            std::vector<std::byte> blob(moe_row_packed_bytes_, std::byte{0});
            auto copy_bank = [&](const Linear& m, bool mxfp4, size_t p0) {
              if (moe_part_bytes_[p0] > 0) {
                std::memcpy(blob.data() + moe_row_bank_offsets_[p0], m.words, moe_part_bytes_[p0]);
              }
              if (moe_part_bytes_[p0 + 1] > 0) {
                const void* sp = mxfp4 ? static_cast<const void*>(m.exponents)
                                       : static_cast<const void*>(m.scales);
                std::memcpy(blob.data() + moe_row_bank_offsets_[p0 + 1], sp, moe_part_bytes_[p0 + 1]);
              }
              if (!mxfp4 && moe_part_bytes_[p0 + 2] > 0) {
                std::memcpy(blob.data() + moe_row_bank_offsets_[p0 + 2], m.biases, moe_part_bytes_[p0 + 2]);
              }
            };
            copy_bank(L.expert_gate[ue], mxfp4_gu, 0);
            copy_bank(L.expert_up[ue], mxfp4_gu, 3);
            copy_bank(L.expert_down[ue], mxfp4_d, 6);
            row_blobs.push_back(std::move(blob));
            entries.push_back(WeightPackWriteEntry{
                "moe.L" + std::to_string(i) + ".E" + std::to_string(e),
                std::span<const std::byte>(row_blobs.back())});
          }
        }
        write_native_weight_pack(pack_path, entries, 4096, ssd_reserve_bytes_);
      }
      if (std::filesystem::exists(pack_path, ec) && !ec) {
        NativeWeightPack pack(pack_path);
        std::vector<std::vector<FileSlice>> row_slices(w_->layers.size());
        bool all_match = true;
        for (size_t i = 0; i < w_->layers.size() && all_match; ++i) {
          if (!c_.is_moe(static_cast<int>(i))) continue;
          row_slices[i].resize(static_cast<size_t>(c_.num_experts));
          for (int e = 0; e < c_.num_experts; ++e) {
            const std::string key = "moe.L" + std::to_string(i) + ".E" + std::to_string(e);
            const auto* entry = pack.find(key);
            if (!entry || entry->length != moe_row_packed_bytes_) {
              all_match = false;
              break;
            }
            row_slices[i][static_cast<size_t>(e)] = FileSlice{pack.path().string(), entry->offset, entry->length, 0};
          }
        }
        if (all_match) {
          moe_expert_row_slices_ = std::move(row_slices);
          moe_row_pack_active_ = true;
        }
      }
    }

    const size_t min_dyn = std::max<size_t>(2, min_slots);
    moe_cache_ = std::make_unique<ExpertCache>(c_.num_layers, c_.num_experts, slots,
                                               /*anchor_slots_per_layer=*/1, min_dyn);
    weight_io_ = std::make_unique<MetalWeightIO>(device_);
    // Eagerly open MTLIOFileHandle and F_NOCACHE fds for all backing expert files so
    // streamed cold misses stay valid even if the host unlinks temporary snapshot paths.
    {
      std::vector<std::string> backing_paths;
      auto record_path = [&](const std::string& p) {
        if (!p.empty() && std::find(backing_paths.begin(), backing_paths.end(), p) == backing_paths.end()) {
          backing_paths.push_back(p);
        }
      };
      if (moe_row_pack_active_) {
        for (const auto& layer_rows : moe_expert_row_slices_) {
          for (const auto& s : layer_rows) record_path(s.path);
        }
      } else {
        for (const auto& layer_slices : moe_expert_slices_) {
          for (const auto& exp_slices : layer_slices) {
            for (const auto& s : exp_slices) record_path(s.path);
          }
        }
      }
      weight_io_->warm_handles(backing_paths);
    }
    const size_t max_pairs = static_cast<size_t>(chunk_) * static_cast<size_t>(c_.experts_per_token);
    streamed_chosen_ = shared_buffer(max_pairs * sizeof(int32_t));
    warm_chosen_ = shared_buffer(max_pairs * sizeof(int32_t));
    miss_chosen_ = shared_buffer(max_pairs * sizeof(int32_t));
    const size_t max_tiles = moe_tile_capacity(static_cast<size_t>(chunk_));
    for (size_t i = 0; i < 3; ++i) {
      wave_chosen_[i] = shared_buffer(max_pairs * sizeof(int32_t));
      wave_order_[i] = shared_buffer(max_pairs * sizeof(int32_t));
      wave_tiles_[i] = shared_buffer(max_tiles * 4 * sizeof(int32_t));
      wave_tile_count_[i] = shared_buffer(sizeof(int32_t));
    }
    moe_streaming_ = true;
  }

  id<MTLBuffer> private_buffer(size_t bytes) {
    id<MTLBuffer> buffer = allocate_metal_buffer(device_, std::max<size_t>(bytes, 16), MTLResourceStorageModePrivate);
    LK_CHECK(buffer != nil, "metal: allocation failed");
    return buffer;
  }

  id<MTLBuffer> shared_buffer(size_t bytes) {
    id<MTLBuffer> buffer = allocate_metal_buffer(device_, std::max<size_t>(bytes, 16), MTLResourceStorageModeShared);
    LK_CHECK(buffer != nil, "metal: allocation failed");
    return buffer;
  }

  bool uses_flash_prefill(const GpuLayer& G) const {
    // Eight float keys of width 512 exceed threadgroup memory.
    return !c_.attention_sinks && (G.head_dim == 64 || G.head_dim == 128 || G.head_dim == 256 ||
                                   (G.head_dim == 512 && kv_f16_));
  }

  void allocate_state() {
    const size_t f = sizeof(float);
    const size_t H = static_cast<size_t>(c_.num_heads);
    const size_t D = static_cast<size_t>(max_head_dim_), hidden = static_cast<size_t>(c_.hidden_size);
    const size_t chunk = static_cast<size_t>(chunk_);
    for (size_t i = 0; i < layers_.size(); ++i) {
      GpuLayer& G = layers_[i];
      G.sliding = c_.layer_is_sliding[i];
      if (G.linear) {  // no keys or values: the conv history and the states, two of each
        const size_t history = static_cast<size_t>(c_.linear_conv - 1) * static_cast<size_t>(c_.linear_channels());
        const size_t state = static_cast<size_t>(c_.linear_v_heads) * static_cast<size_t>(c_.linear_k_dim) *
                             static_cast<size_t>(c_.linear_v_dim);
        history_slot_bytes_ = history * f;
        state_slot_bytes_ = state * f;
        const size_t slots = static_cast<size_t>(sequences_);
        for (int parity = 0; parity < 2; ++parity) {
          G.conv_history[static_cast<size_t>(parity)] = private_buffer(slots * history_slot_bytes_);
          G.delta_state[static_cast<size_t>(parity)] = private_buffer(slots * state_slot_bytes_);
        }
        continue;
      }
      if (paged_) continue;
      const size_t slots = static_cast<size_t>(sequences_);
      if (c_.mla()) {  // one latent per position, whose prefix is also the value
        G.capacity = max_context_;
        G.slot_bytes = static_cast<size_t>(c_.latent_width()) * static_cast<size_t>(G.capacity) * f;
        G.k_cache = private_buffer(slots * G.slot_bytes);
        G.v_cache = G.k_cache;
        continue;
      }
      if (!G.own_kv) {  // reads its source layer's caches, allocated earlier
        const GpuLayer& source = layers_[static_cast<size_t>(c_.kv_source(static_cast<int>(i)))];
        G.k_cache = source.k_cache;
        G.v_cache = source.v_cache;
        G.capacity = source.capacity;
        G.slot_bytes = source.slot_bytes;
        continue;
      }
      // Sliding layers keep window + chunk slots so a whole chunk can be
      // written before its queries read the preceding window.
      G.capacity = G.sliding ? std::min(max_context_, c_.sliding_window + chunk_) : max_context_;
      const size_t width = static_cast<size_t>(G.kv_heads) * static_cast<size_t>(G.head_dim);
      const size_t element = kv_f16_ ? sizeof(uint16_t) : sizeof(float);
      G.slot_bytes = width * static_cast<size_t>(G.capacity) * element;
      G.k_cache = private_buffer(slots * G.slot_bytes);
      G.v_cache = private_buffer(slots * G.slot_bytes);
    }
    sequence_state_.assign(static_cast<size_t>(sequences_), SequenceState{});
    if (sequences_ > 1) {  // decode_batch's tokens, rows, logits, sampled tokens and sampling history
      const size_t slots = static_cast<size_t>(sequences_);
      batch_tokens_ = shared_buffer(slots * sizeof(int32_t));
      batch_rows_ = shared_buffer(slots * 4 * sizeof(int32_t));
      batch_logits_ = shared_buffer(slots * static_cast<size_t>(c_.vocab_size) * f);
      batch_out_ = shared_buffer(slots * sizeof(int32_t));
      batch_history_ = shared_buffer(slots * static_cast<size_t>(max_context_) * sizeof(int32_t));
    }
    if (has_mtp()) {
      mtp_h_ = private_buffer((chunk + 1) * hidden * f);
      mtp_e_ = private_buffer(chunk * hidden * f);
      mtp_in_ = private_buffer(chunk * 2 * hidden * f);
    }
    x_ = private_buffer(chunk * hidden * f);
    h_ = private_buffer(chunk * hidden * f);
    r_ = private_buffer(chunk * hidden * f);
    split_k_scratch_ = private_buffer(static_cast<size_t>(kMaxSplitK) * static_cast<size_t>(kSplitKMaxRows) * f);
    q_ = private_buffer(chunk * H * D * f);
    kt_ = private_buffer(chunk * static_cast<size_t>(max_kv_width_) * f);
    vt_ = private_buffer(chunk * static_cast<size_t>(max_kv_width_) * f);
    attn_ = private_buffer(chunk * H * D * f);
    const size_t widest = static_cast<size_t>(std::max(max_inter_, c_.shared_intermediate));
    gate_ = private_buffer(chunk * widest * f);
    // qmm_glu's half output, which a float16 checkpoint's down projection reads.
    if (c_.num_experts == 0 && !prefill_f32_inputs_) {
      gate16_ = private_buffer(chunk * widest * sizeof(uint16_t));
      h16_ = private_buffer(chunk * hidden * sizeof(uint16_t));
    }
    up_ = private_buffer(chunk * widest * f);
    if (c_.shared_intermediate > 0) shared_out_ = private_buffer(chunk * hidden * f);
    if (c_.experts_beside_mlp) {
      router_in_ = private_buffer(chunk * hidden * f);
      moe_out_ = private_buffer(chunk * hidden * f);
    }
    if (c_.num_experts > 0) {
      const size_t slots = chunk * static_cast<size_t>(c_.experts_per_token);
      route_ = private_buffer(chunk * static_cast<size_t>(c_.num_experts) * f);
      chosen_ = shared_buffer(slots * sizeof(int32_t));  // shared: profiling reads which experts ran
      expert_weights_ = private_buffer(slots * f);
      expert_hidden_ = private_buffer(slots * static_cast<size_t>(c_.moe_intermediate) * f);
      expert_out_ = private_buffer(slots * hidden * f);
      // moe_sort's pair order and tiles (each expert's run cut into 32s).
      moe_order_ = private_buffer(slots * sizeof(int32_t));
      moe_tiles_ = private_buffer(moe_tile_capacity(chunk) * 4 * sizeof(int32_t));
      moe_tile_count_ = private_buffer(sizeof(int32_t));
    }
    if (c_.per_layer_input > 0) {
      const size_t width = static_cast<size_t>(c_.num_layers) * static_cast<size_t>(c_.per_layer_input);
      per_layer_ = private_buffer(chunk * width * f);
      per_layer_lookup_ = private_buffer(chunk * width * f);
      per_layer_proj_ = private_buffer(chunk * width * f);
      per_layer_gate_ = private_buffer(chunk * static_cast<size_t>(c_.per_layer_input) * f);
    }
    if (c_.has_linear()) {
      const size_t values = static_cast<size_t>(c_.linear_v_heads) * static_cast<size_t>(c_.linear_v_dim);
      const size_t heads = static_cast<size_t>(c_.linear_v_heads);
      mixed_ = private_buffer(chunk * static_cast<size_t>(c_.linear_channels()) * f);
      lin_z_ = private_buffer(chunk * values * f);
      lin_out_ = private_buffer(chunk * values * f);
      lin_b_ = private_buffer(chunk * heads * f);
      lin_a_ = private_buffer(chunk * heads * f);
      grouped_ = private_buffer(chunk * (static_cast<size_t>(c_.linear_channels()) + values) * f);
      grouped_ba_ = private_buffer(chunk * 2 * heads * f);
    }
    if (c_.attn_output_gate) {
      q_gate_ = private_buffer(chunk * H * D * 2 * f);
      out_gate_ = private_buffer(chunk * H * D * f);
    }
    if (c_.shared_expert_gate) shared_scale_ = private_buffer(chunk * f);
    if (c_.mla()) {
      const size_t width = static_cast<size_t>(c_.latent_width());
      latent_q_ = private_buffer(chunk * H * width * f);
      latent_out_ = private_buffer(chunk * H * width * f);
      if (c_.q_lora_rank > 0) q_latent_ = private_buffer(chunk * static_cast<size_t>(c_.q_lora_rank) * f);
      head_order_ = private_buffer(chunk * H * sizeof(int32_t));
      head_tiles_ = private_buffer(H * ((chunk + 31) / 32) * 4 * sizeof(int32_t));
      head_tile_count_ = private_buffer(sizeof(int32_t));
      // Each (token, head) pair's head, the expert index of the per-head
      // gathered kernels.
      head_index_ = shared_buffer(chunk * H * sizeof(int32_t));
      int32_t* heads = static_cast<int32_t*>([head_index_ contents]);
      for (size_t i = 0; i < chunk * H; ++i) heads[i] = static_cast<int32_t>(i % H);
    }
    if (!paged_) {  // Paged attention owns its own reduction buffers.
      int partial_rows = chunk_;
      if (!c_.mla() && std::all_of(layers_.begin(), layers_.end(), [this](const GpuLayer& G) {
            return G.linear || uses_flash_prefill(G);
          })) {
        // Flash prefill writes directly to attn_. Short passes and batched
        // decode still reduce partials, even when the batch exceeds the threshold.
        partial_rows = std::max(sequences_, std::min(chunk_, tuning_.attn_mm_min_rows - 1));
      }
      const size_t partials = H * std::max<size_t>(tuning_.decode_max_blocks,
                                                   size_t(partial_rows) * tuning_.prefill_max_blocks);
      part_o_ = private_buffer(partials * D * f);
      part_ml_ = private_buffer(partials * 2 * f);
    }
    logits_ = shared_buffer(static_cast<size_t>(c_.vocab_size) * f);
    token_ = shared_buffer(sizeof(int32_t));
    history_ = shared_buffer(static_cast<size_t>(max_context_) * sizeof(int32_t));
    prompt_ = shared_buffer(static_cast<size_t>(max_context_) * sizeof(int32_t));
    // An injection's row index and last key per prompt token; always bound.
    inject_index_ = shared_buffer(static_cast<size_t>(max_context_) * sizeof(int32_t));
    if (c_.per_layer_input > 0) per_layer_tokens_ = shared_buffer(static_cast<size_t>(max_context_) * sizeof(int32_t));
    last_key_ = shared_buffer(static_cast<size_t>(max_context_) * sizeof(int32_t));
    if (!c_.rope_axes.empty()) {
      // M-RoPE: each prompt token's three positions, and each frequency's axis.
      rope_pos_ = shared_buffer(static_cast<size_t>(max_context_) * 3 * sizeof(int32_t));
      rope_axes_ = shared_buffer(c_.rope_axes.size() * sizeof(int32_t));
      int32_t* axes = static_cast<int32_t*>([rope_axes_ contents]);
      for (size_t i = 0; i < c_.rope_axes.size(); ++i) axes[i] = c_.rope_axes[i];
    }
  }

  // Zeroes every conv history and state (private buffers start undefined).
  // The Gated DeltaNet conv histories and states of every sequence, or
  // (`all` false) of the selected one.
  void zero_states(bool all = false) {
    if (!c_.has_linear()) return;
    const int slots = all ? sequences_ : 1;
    const int history = slots * (c_.linear_conv - 1) * c_.linear_channels();
    const int state = slots * c_.linear_v_heads * c_.linear_k_dim * c_.linear_v_dim;
    const size_t history_at = all ? 0 : history_offset(), state_at = all ? 0 : state_offset();
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline("zero_floats")];
    for (const GpuLayer& G : layers_) {
      if (!G.linear) continue;
      for (size_t parity = 0; parity < 2; ++parity) {
        for (auto [buffer, at, count] : {std::tuple{G.conv_history[parity], history_at, history},
                                         std::tuple{G.delta_state[parity], state_at, state}}) {
          bind(enc, buffer, at, 0);
          bytes(enc, ElementwiseParams{count}, 1);
          encode_elementwise(enc, count);
        }
      }
    }
    end_encoding(enc);
    [cb commit];
    wait(cb);
  }

  // pipeline(name), failing closed unless this GPU's compile of it takes
  // `threads` per threadgroup: Metal runs a larger dispatch without an error
  // and computes garbage (attn_flash_mla_576 once fell to 448 of its 512).
  id<MTLComputePipelineState> pipeline(const std::string& name, NSUInteger threads) {
    return checked(pipeline(name), name, threads);
  }

  static id<MTLComputePipelineState> checked(id<MTLComputePipelineState> pso, const std::string& name,
                                             NSUInteger threads) {
    LK_CHECK(threads <= [pso maxTotalThreadsPerThreadgroup],
             "metal: " + name + " compiles for at most " + std::to_string([pso maxTotalThreadsPerThreadgroup]) +
                 " threads per threadgroup; its dispatch needs " + std::to_string(threads));
    return pso;
  }

  id<MTLComputePipelineState> pipeline(const std::string& name) {
    auto it = pipelines_.find(name);
    if (it != pipelines_.end()) return it->second;
    id<MTLComputePipelineState> pso =
        MetalPipelineCache::shared().get_or_compile(device_, library_, "decoder", name);
    pipelines_[name] = pso;
    return pso;
  }

  id<MTLComputePipelineState> quant_pipeline(const std::string& name, const GpuLinear& l) {
    const std::string variant = std::to_string(l.bits) + "/" + std::to_string(l.group) + "/" +
                                (l.bf16 ? "bf16" : "f16") + (l.mxfp4 ? "/mxfp4" : "");
    const std::string key = name + "/" + variant;
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    int bits = l.bits, group = l.group;
    bool bf16 = l.bf16, mxfp4 = l.mxfp4;
    [values setConstantValue:&bits type:MTLDataTypeInt atIndex:0];
    [values setConstantValue:&group type:MTLDataTypeInt atIndex:1];
    [values setConstantValue:&bf16 type:MTLDataTypeBool atIndex:2];
    [values setConstantValue:&mxfp4 type:MTLDataTypeBool atIndex:3];
    id<MTLComputePipelineState> pso =
        MetalPipelineCache::shared().get_or_compile(device_, library_, "decoder", name, values, variant);
    pipelines_[key] = pso;
    return pso;
  }

  // Compiles the model's hot prefill and decode pipelines in parallel during load
  // so the first prompt token (TTFT) never pays Metal JIT compilation latency.
  void prewarm_pipelines() {
    struct WarmJob {
      std::string name;
      bool quantized = false;
      int bits = 0, group = 0;
      bool bf16 = false, mxfp4 = false;
    };
    std::vector<WarmJob> jobs;
    std::set<std::string> seen;
    auto add_plain = [&](const std::string& name) {
      if (name.empty() || !seen.insert("P|" + name).second) return;
      if ([library_ newFunctionWithName:@(name.c_str())] == nil) return;
      jobs.push_back({name, false, 0, 0, false, false});
    };
    auto add_quant = [&](const std::string& name, int bits, int group, bool bf16, bool mxfp4) {
      if (bits <= 0 || group <= 0) return;
      const std::string key = "Q|" + name + "/" + std::to_string(bits) + "/" + std::to_string(group) + "/" +
                              (bf16 ? "bf16" : "f16") + (mxfp4 ? "/mxfp4" : "");
      if (!seen.insert(key).second) return;
      jobs.push_back({name, true, bits, group, bf16, mxfp4});
    };

    // Core non-quantized ops used on every prefill & decode pass.
    add_plain(embed_.dense ? "dense_embed_rows" : "");
    add_plain("rms_norm_rows");
    add_plain("residual_norm_rows");
    add_plain("argmax_vocab");
    add_plain("floats_to_half");
    if (c_.final_logit_softcapping > 0.0f) add_plain("softcap");
    if (paged_) {
      add_plain("qk_norm_rope_store_paged");
    } else if (!c_.mla()) {
      add_plain(kv_f16_ ? "qk_norm_rope_store_h" : "qk_norm_rope_store");
      add_plain("attn_reduce");
    }
    if (c_.attn_output_gate) {
      add_plain("split_query_gate");
      add_plain("mul_sigmoid");
    }

    // Collect distinct quantized matrix formats and head dims in this checkpoint.
    using QFmt = std::tuple<int, int, bool, bool>;
    std::set<QFmt> linear_fmts;
    std::set<QFmt> expert_fmts;
    std::set<int> head_dims;
    bool has_dense_linear = false;
    auto record_linear = [&](const GpuLinear& l) {
      if (l.rows <= 0 || l.cols <= 0) return;
      if (l.dense) has_dense_linear = true;
      else linear_fmts.emplace(l.bits, l.group, l.bf16, l.mxfp4);
    };
    record_linear(embed_);
    if (!tied_) record_linear(lm_head_);
    for (size_t i = 0; i < static_cast<size_t>(c_.num_layers); ++i) {
      const GpuLayer& G = layers_[i];
      if (G.linear) {
        if (G.grouped) {
          record_linear(G.in_qkvz);
          record_linear(G.in_ba);
        } else {
          record_linear(G.in_qkv);
          record_linear(G.in_z);
          record_linear(G.in_b);
          record_linear(G.in_a);
        }
        record_linear(G.out_proj);
      } else {
        record_linear(G.q);
        if (G.own_kv && !c_.mla()) record_linear(G.k);
        if (G.own_kv && !G.k_eq_v && !c_.mla()) record_linear(G.v);
        record_linear(G.o);
        if (G.head_dim > 0) head_dims.insert(G.head_dim);
      }
      if (!G.moe || c_.experts_beside_mlp) {
        record_linear(G.gate);
        record_linear(G.up);
        record_linear(G.down);
      }
      if (G.moe) {
        if (!G.router_dense) record_linear(G.router);
        else add_plain("dense_rows");
        if (c_.shared_intermediate > 0) {
          record_linear(G.shared_gate);
          record_linear(G.shared_up);
          record_linear(G.shared_down);
        }
        if (G.expert_gate.rows > 0)
          expert_fmts.emplace(G.expert_gate.bits, G.expert_gate.group, G.expert_gate.bf16, G.expert_gate.mxfp4);
        if (G.expert_down.rows > 0)
          expert_fmts.emplace(G.expert_down.bits, G.expert_down.group, G.expert_down.bf16, G.expert_down.mxfp4);
      }
    }

    if (has_dense_linear) {
      add_plain("dense_mv");
      add_plain("dense_mv_n");
      add_plain("dense_mm_f");
    }
    if (!embed_.dense) {
      add_quant("embed_rows", embed_.bits, embed_.group, embed_.bf16, embed_.mxfp4);
    }
    for (const auto& [bits, group, bf16, mxfp4] : linear_fmts) {
      add_quant("qmv", bits, group, bf16, mxfp4);
      add_quant("qmv_qkv", bits, group, bf16, mxfp4);
      add_quant("qmv_glu", bits, group, bf16, mxfp4);
      add_quant("qmv_split_k", bits, group, bf16, mxfp4);
      add_plain("qmv_split_reduce");
      add_quant("qmv_n", bits, group, bf16, mxfp4);
      if (bits == 4 && !mxfp4) {
        add_quant("qmv_mma", bits, group, bf16, mxfp4);
        add_quant("qmv_mma16", bits, group, bf16, mxfp4);
      }
      if (c_.num_experts == 0 && !prefill_f32_inputs_) {
        add_quant("qmm_hx", bits, group, bf16, mxfp4);
        add_quant("qmm_h", bits, group, bf16, mxfp4);
        add_quant("qmm_pair_hx", bits, group, bf16, mxfp4);
        add_quant("qmm_glu_hx", bits, group, bf16, mxfp4);
        add_quant("qmm_glu_hxh", bits, group, bf16, mxfp4);
        if (profile_.has_dynamic_caching) {
          add_quant("qmm_32x64_hx", bits, group, bf16, mxfp4);
          add_quant("qmm_64x64_hx", bits, group, bf16, mxfp4);
        }
      } else {
        const char* mm = has_msl_bfloat_ ? "qmm_bf" : "qmm_fh";
        add_quant(mm, bits, group, bf16, mxfp4);
        if (profile_.has_dynamic_caching) {
          add_quant(has_msl_bfloat_ ? "qmm_32x64_bf" : "qmm_32x64_fh", bits, group, bf16, mxfp4);
          if (has_msl_bfloat_) add_quant("qmm_64x64_bf", bits, group, bf16, mxfp4);
        }
      }
      if (c_.has_linear()) {
        add_quant("qmv_gdn4", bits, group, bf16, mxfp4);
        add_quant("qmv_gdn2", bits, group, bf16, mxfp4);
      }
    }
    if (!expert_fmts.empty()) {
      add_plain(c_.n_group > 1 ? "moe_route_grouped" : "moe_route");
      add_plain("moe_sort");
      add_plain("moe_combine");
      for (const auto& [bits, group, bf16, mxfp4] : expert_fmts) {
        add_quant("qmv_gather_glu", bits, group, bf16, mxfp4);
        add_quant("qmv_gather", bits, group, bf16, mxfp4);
        if (!mxfp4) {
          add_quant(has_msl_bfloat_ ? "moe_qmm_bf" : "moe_qmm_h", bits, group, bf16, mxfp4);
          add_quant(has_msl_bfloat_ ? "moe_qmm_glu_bf" : "moe_qmm_glu_h", bits, group, bf16, mxfp4);
        }
      }
    }
    for (int d : head_dims) {
      if (paged_) {
        add_plain("attn_flash_paged_d" + std::to_string(d));
      } else {
        add_plain("attn_flash_d" + std::to_string(d) + (kv_f16_ ? "_h" : ""));
      }
    }
    if (c_.has_linear()) {
      add_plain("gdn_prep_fused");
      add_plain("gdn_conv_rows");
      add_plain("gdn_qk_norm");
      add_plain("gdn_gates");
      add_plain("gated_rms_norm_simd");
      const std::string k_suffix = "_k" + std::to_string(c_.linear_k_dim);
      add_plain("gdn_recurrence" + k_suffix);
      add_plain("gdn_recurrence_rows" + k_suffix);
      add_plain("gdn_chunk" + k_suffix);
    }

    if (jobs.empty()) return;
    std::vector<std::pair<std::string, id<MTLComputePipelineState>>> compiled(jobs.size());
    auto run_job = [&](size_t idx) {
      @autoreleasepool {
        const WarmJob& job = jobs[idx];
        if (!job.quantized) {
          id<MTLComputePipelineState> pso =
              MetalPipelineCache::shared().get_or_compile(device_, library_, "decoder", job.name);
          compiled[idx] = {job.name, pso};
        } else {
          const std::string variant = std::to_string(job.bits) + "/" + std::to_string(job.group) + "/" +
                                      (job.bf16 ? "bf16" : "f16") + (job.mxfp4 ? "/mxfp4" : "");
          MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
          int bits = job.bits, group = job.group;
          bool bf16 = job.bf16, mxfp4 = job.mxfp4;
          [values setConstantValue:&bits type:MTLDataTypeInt atIndex:0];
          [values setConstantValue:&group type:MTLDataTypeInt atIndex:1];
          [values setConstantValue:&bf16 type:MTLDataTypeBool atIndex:2];
          [values setConstantValue:&mxfp4 type:MTLDataTypeBool atIndex:3];
          id<MTLComputePipelineState> pso =
              MetalPipelineCache::shared().get_or_compile(device_, library_, "decoder", job.name, values, variant);
          compiled[idx] = {job.name + "/" + variant, pso};
        }
      }
    };
    const unsigned threads = std::min<unsigned>(4u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    if (threads > 1 && jobs.size() > 2) {
      ThreadPool pool(threads);
      pool.parallel_for(jobs.size(), [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) run_job(i);
      });
    } else {
      for (size_t i = 0; i < jobs.size(); ++i) run_job(i);
    }
    for (auto& [key, pso] : compiled) {
      if (pso != nil) pipelines_[key] = pso;
    }
  }

  // ---- encoding helpers ---------------------------------------------------

  static void bind(id<MTLComputeCommandEncoder> enc, const BufRef& ref, NSUInteger index) {
    [enc setBuffer:ref.buffer offset:ref.offset atIndex:index];
  }
  static void bind(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buffer, size_t offset, NSUInteger index) {
    [enc setBuffer:buffer offset:offset atIndex:index];
  }
  template <typename T>
  static void bytes(id<MTLComputeCommandEncoder> enc, const T& value, NSUInteger index) {
    [enc setBytes:&value length:sizeof(T) atIndex:index];
  }
  static void bind_weights(id<MTLComputeCommandEncoder> enc, const GpuLinear& l, NSUInteger first) {
    bind(enc, l.words, first);
    bind(enc, l.scales, first + 1);
    bind(enc, l.biases, first + 2);
  }

  static NSUInteger qmv_groups(int rows) { return static_cast<NSUInteger>((rows + 7) / 8); }

  void encode_embed_rows(id<MTLComputeCommandEncoder> enc, const GpuLinear& l, id<MTLBuffer> tokens,
                         size_t tokens_offset, id<MTLBuffer> out, int cols, int rows, float scale) {
    if (l.dense) {
      [enc setComputePipelineState:pipeline("dense_embed_rows")];
      bind(enc, l.words, 0);
      bind(enc, tokens, tokens_offset, 1);
      bind(enc, out, 0, 2);
      bytes(enc, DenseEmbedParams{cols, rows, l.dense_dtype, scale}, 3);
    } else {
      [enc setComputePipelineState:quant_pipeline("embed_rows", l)];
      bind_weights(enc, l, 0);
      bind(enc, tokens, tokens_offset, 3);
      bind(enc, out, 0, 4);
      bytes(enc, EmbedParams{cols, rows, scale}, 5);
    }
    [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(cols), static_cast<NSUInteger>(rows), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_qmv(id<MTLComputeCommandEncoder> enc, const GpuLinear& l, id<MTLBuffer> x, size_t x_off,
                  id<MTLBuffer> y, size_t y_off, bool add_dst = false) {
    if (l.dense) {
      [enc setComputePipelineState:pipeline("dense_mv")];
      bind(enc, l.words, 0);
      bind(enc, x, x_off, 1);
      bind(enc, y, y_off, 2);
      bytes(enc, DenseMvParams{l.rows, l.cols, l.dense_dtype, add_dst ? 1 : 0}, 3);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((l.rows + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    const int base_tgs = static_cast<int>(qmv_groups(l.rows));
    const int max_splits = std::min(tuning_.qmv_split_k_max, kMaxSplitK);
    if (max_splits > 1 && l.rows <= kSplitKMaxRows && l.cols >= 1024 && base_tgs < profile_.min_resident_tgs()) {
      const int step_unit = std::max(l.bits == 4 && !l.mxfp4 ? 256 : 512, l.group);
      const int units = l.cols / step_unit;
      int splits = 1;
      while (splits * 2 <= max_splits && splits * 2 <= units && splits * base_tgs < profile_.min_resident_tgs()) {
        splits *= 2;
      }
      if (splits > 1) {
        const QmvSplitParams sp{l.rows, l.cols, splits, step_unit, add_dst ? 1 : 0};
        [enc setComputePipelineState:quant_pipeline("qmv_split_k", l)];
        bind_weights(enc, l, 0);
        bind(enc, x, x_off, 3);
        bind(enc, split_k_scratch_, 0, 4);
        bytes(enc, sp, 5);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(base_tgs), static_cast<NSUInteger>(splits), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:quant_pipeline("qmv_split_reduce", l)];
        bind(enc, split_k_scratch_, 0, 0);
        bind(enc, y, y_off, 1);
        bytes(enc, sp, 2);
        encode_elementwise(enc, l.rows);
        return;
      }
    }
    [enc setComputePipelineState:quant_pipeline("qmv", l)];
    bind_weights(enc, l, 0);
    bind(enc, x, x_off, 3);
    bind(enc, y, y_off, 4);
    bytes(enc, QmvParams{l.rows, l.cols, add_dst ? 1 : 0}, 5);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(base_tgs), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  }

  // exact: a router's logits, staged in float throughout (a top-k choice
  // near a tie must not move).
  // Whether an n-row pass is a batched decode's that keeps decode's float
  // kernels (up to 16 rows: the same results as each sequence alone); larger
  // batches take prefill's (qmm, half-staged inputs) for their throughput.
  bool decode_rows(int n) const { return batched_ && n <= 2 * kQmvNMax; }

  // Whether a pass of n tokens over l runs qmv_mma16: 9 to 16 tokens (a
  // batched decode's rows past 8, or a short prefill) of 4-bit affine
  // weights, whose x stays float. On M1 16 rows cost 2.8x one row's qmv,
  // against 3.2x for two qmv_mma passes and a whole 32-row qmm tile's 3.4x.
  static bool short_mma16(const GpuLinear& l, int n) {
    return !l.dense && n > kQmvNMax && n <= 2 * kQmvNMax && l.bits == 4 && !l.mxfp4 && l.group % 32 == 0;
  }

  void encode_qmm(id<MTLComputeCommandEncoder> enc, const GpuLinear& l, id<MTLBuffer> x, int n,
                  id<MTLBuffer> y, bool exact = false) {
    if (n == 1) {
      encode_qmv(enc, l, x, 0, y, 0);
      return;
    }
    if (l.dense) {
      if (n <= kQmvNMax) {
        [enc setComputePipelineState:pipeline("dense_mv_n")];
        bind(enc, l.words, 0);
        bind(enc, x, 0, 1);
        bind(enc, y, 0, 2);
        bytes(enc, DenseMmParams{n, l.rows, l.cols, l.dense_dtype}, 3);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((l.rows + 3) / 4), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        [enc setComputePipelineState:pipeline("dense_mm_f")];
        bind(enc, l.words, 0);
        bind(enc, x, 0, 1);
        bind(enc, y, 0, 2);
        bytes(enc, DenseMmParams{n, l.rows, l.cols, l.dense_dtype}, 3);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((l.rows + 31) / 32),
                                              static_cast<NSUInteger>((n + 31) / 32), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      return;
    }
    if (short_mma16(l, n) && x != h16_) {  // two 8-token blocks per dequantized fragment (qmv_mma16)
      [enc setComputePipelineState:checked(quant_pipeline("qmv_mma16", l), "qmv_mma16", 256)];
      bind_weights(enc, l, 0);
      bind(enc, x, 0, 3);
      bind(enc, y, 0, 4);
      bytes(enc, QmvNParams{l.rows, l.cols, n}, 5);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((l.rows + 15) / 16), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return;
    }
    if (decode_rows(n) && n > kQmvNMax && !l.mxfp4) {
      // A batched decode's rows past 8 over weights qmv_mma16 does not take:
      // qmv_n per 8 rows, in float as one sequence's decode would compute them.
      const size_t x_row = static_cast<size_t>(l.cols) * sizeof(float);
      const size_t y_row = static_cast<size_t>(l.rows) * sizeof(float);
      [enc setComputePipelineState:quant_pipeline("qmv_n", l)];
      bind_weights(enc, l, 0);
      for (int first = 0; first < n; first += kQmvNMax) {
        bind(enc, x, x_row * static_cast<size_t>(first), 3);
        bind(enc, y, y_row * static_cast<size_t>(first), 4);
        bytes(enc, QmvNParams{l.rows, l.cols, std::min(kQmvNMax, n - first)}, 5);
        [enc dispatchThreadgroups:MTLSizeMake(qmv_groups(l.rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }
      return;
    }
    if (n <= kQmvNMax && !l.mxfp4) {  // a short pass: read the weights once for all n tokens
      // 4-bit weights on simdgroup matrices: one dequantization for all n
      // (its 32-code steps need groups of a multiple of 32).
      if (l.bits == 4 && l.group % 32 == 0 && n >= tuning_.qmv_mma_min_rows) {
        [enc setComputePipelineState:checked(quant_pipeline("qmv_mma", l), "qmv_mma", 256)];
        bind_weights(enc, l, 0);
        bind(enc, x, 0, 3);
        bind(enc, y, 0, 4);
        bytes(enc, QmvNParams{l.rows, l.cols, n}, 5);
        // QMV_MMA_ROWS rows per threadgroup of QMV_MMA_SG simdgroups.
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((l.rows + 15) / 16), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
      }
      [enc setComputePipelineState:quant_pipeline("qmv_n", l)];
      bind_weights(enc, l, 0);
      bind(enc, x, 0, 3);
      bind(enc, y, 0, 4);
      bytes(enc, QmvNParams{l.rows, l.cols, n}, 5);
      [enc dispatchThreadgroups:MTLSizeMake(qmv_groups(l.rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      return;
    }
    // qmm (32x32 tiles, any width of affine codes; validate() refuses dense
    // MXFP4), staged in half for a norm's output (h_, whose values half
    // holds), or for any input when the checkpoint itself is float16 (F16
    // scales: its reference runs in half, as MLX does). A bfloat16
    // checkpoint's other inputs keep float (their range may exceed half's)
    // beside half weights (qmm_fh). Mixture-of-experts models stage X in
    // float (half X's rounding reached later layers' routers and flipped
    // their top-k near a tie) beside half weights, and routers in float.
    enum class QmmBackend { Simdgroup32x32, Simdgroup32x64, Simdgroup64x64, Metal4TensorOps };
    QmmBackend backend = QmmBackend::Simdgroup32x32;
    if (!exact) {
#if defined(LOKAHI_HAS_METAL4_TENSOR_OPS)
      if (profile_.has_gpu_neural_accelerators) backend = QmmBackend::Metal4TensorOps;
#endif
      if (backend == QmmBackend::Simdgroup32x32 && profile_.has_dynamic_caching) {
        if (n >= 64 && l.rows >= 64) {
          backend = QmmBackend::Simdgroup64x64;
        } else if (l.rows >= 64 && n >= 32) {
          backend = QmmBackend::Simdgroup32x64;
        }
      }
    }

    const bool use_bf = !exact && has_msl_bfloat_ && x != h16_ && (l.bf16 || c_.num_experts > 0);
    const char* kernel = exact ? "qmm_f" : (use_bf ? "qmm_bf" : "qmm_fh");
    if (c_.num_experts == 0 && !prefill_f32_inputs_ && !exact) {
      kernel = x == h16_ ? "qmm_hx" : (x == h_ || !l.bf16) ? "qmm_h" : (use_bf ? "qmm_bf" : "qmm_fh");
    }

    NSUInteger tile_m = 32, tile_n = 32;
    if (backend == QmmBackend::Simdgroup64x64 && std::strcmp(kernel, "qmm_fh") != 0 &&
        std::strcmp(kernel, "qmm_f") != 0) {
      tile_m = 64;
      tile_n = 64;
      kernel = std::strcmp(kernel, "qmm_hx") == 0   ? "qmm_64x64_hx"
               : std::strcmp(kernel, "qmm_bf") == 0 ? "qmm_64x64_bf"
                                                    : "qmm_64x64_h";
    } else if (backend == QmmBackend::Simdgroup32x64 && std::strcmp(kernel, "qmm_f") != 0) {
      tile_m = 32;
      tile_n = 64;
      kernel = std::strcmp(kernel, "qmm_hx") == 0   ? "qmm_32x64_hx"
               : std::strcmp(kernel, "qmm_h") == 0  ? "qmm_32x64_h"
               : std::strcmp(kernel, "qmm_bf") == 0 ? "qmm_32x64_bf"
                                                    : "qmm_32x64_fh";
    }
    [enc setComputePipelineState:quant_pipeline(kernel, l)];
    bind_weights(enc, l, 0);
    bind(enc, x, 0, 3);
    bind(enc, y, 0, 4);
    bytes(enc, QmmParams{n, l.rows, l.cols}, 5);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((l.rows + tile_n - 1) / tile_n),
                                          static_cast<NSUInteger>((n + tile_m - 1) / tile_m), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  // Runs two equal-shape affine matrices (e.g. k+v or DeltaNet in_b+in_a) in a
  // single pass over staged X during prefill, cutting X global reads in half.
  bool try_encode_qmm_pair(id<MTLComputeCommandEncoder> enc, const GpuLinear& l0, const GpuLinear& l1,
                           id<MTLBuffer> x, int n, id<MTLBuffer> y0, id<MTLBuffer> y1) {
    if (n <= kQmvNMax || short_mma16(l0, n) || decode_rows(n) || l0.rows != l1.rows || !l0.same_format(l1) ||
        l0.mxfp4) {
      return false;
    }
    const bool use_bf = has_msl_bfloat_ && x != h16_ && (l0.bf16 || c_.num_experts > 0);
    const char* kernel = use_bf ? "qmm_pair_bf" : "qmm_pair_fh";
    if (c_.num_experts == 0 && !prefill_f32_inputs_) {
      kernel = x == h16_ ? "qmm_pair_hx" : (x == h_ || !l0.bf16) ? "qmm_pair_h" : (use_bf ? "qmm_pair_bf" : "qmm_pair_fh");
    }
    [enc setComputePipelineState:quant_pipeline(kernel, l0)];
    bind_weights(enc, l0, 0);
    bind_weights(enc, l1, 3);
    bind(enc, x, 0, 6);
    bind(enc, y0, 0, 7);
    bind(enc, y1, 0, 8);
    bytes(enc, QmmParams{n, l0.rows, l0.cols}, 9);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((l0.rows + 31) / 32),
                                          static_cast<NSUInteger>((n + 31) / 32), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
  }

  void encode_elementwise(id<MTLComputeCommandEncoder> enc, int count) {
    [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  // The norm output h_ as the projections reading it in an n-token pass take
  // it: a dense model's prefill reads it in half (h16_, converted once per
  // group of projections), which qmm would round it to while staging anyway
  // -- the same products, at 2.05 TFLOPS against 1.89 reading float on M1.
  // Passes that l (the group's first matrix) takes on qmv_mma16 keep float.
  id<MTLBuffer> prefill_input(id<MTLComputeCommandEncoder> enc, int n, const GpuLinear& l) {
    if (l.dense || n <= kQmvNMax || short_mma16(l, n) || decode_rows(n) || h16_ == nil) return h_;
    [enc setComputePipelineState:pipeline("floats_to_half")];
    bind(enc, h_, 0, 0);
    bind(enc, h16_, 0, 1);
    const int count = n * c_.hidden_size;
    bytes(enc, ElementwiseParams{count}, 2);
    encode_elementwise(enc, count);
    return h16_;
  }

  NSUInteger norm_threads(id<MTLComputePipelineState> pso) const {
    NSUInteger wanted = c_.hidden_size >= 4096 ? 1024 : 256;
    return std::min(wanted, [pso maxTotalThreadsPerThreadgroup] / 32 * 32);
  }

  void encode_rms_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, const BufRef& weight,
                       id<MTLBuffer> out, int n) {
    encode_rms_norm(enc, in, weight, out, n, NormParams{c_.hidden_size, c_.rms_norm_eps, c_.norm_offset});
  }

  // Rows of params.cols values (in place when in is out).
  void encode_rms_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, const BufRef& weight,
                       id<MTLBuffer> out, int n, const NormParams& params) {
    id<MTLComputePipelineState> pso = pipeline("rms_norm_rows");
    [enc setComputePipelineState:pso];
    bind(enc, in, 0, 0);
    bind(enc, weight, 1);
    bind(enc, out, 0, 2);
    bytes(enc, params, 3);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(norm_threads(pso), 1, 1)];
  }

  void encode_residual_norm(id<MTLComputeCommandEncoder> enc, const BufRef& w_post, const BufRef* w_next, int n,
                            float scale = 1.0f) {
    id<MTLComputePipelineState> pso = pipeline("residual_norm_rows");
    [enc setComputePipelineState:pso];
    bind(enc, x_, 0, 0);
    bind(enc, r_, 0, 1);
    bind(enc, w_post, 2);
    bind(enc, w_next ? *w_next : w_post, 3);
    bind(enc, h_, 0, 4);
    const float post_eps = c_.post_norm_eps > 0.0f ? c_.post_norm_eps : c_.rms_norm_eps;
    bytes(enc, ResidualNormParams{c_.hidden_size, c_.rms_norm_eps, post_eps, c_.norm_offset, c_.sandwich_norms ? 1 : 0,
                                  w_next ? 1 : 0, scale},
          5);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(norm_threads(pso), 1, 1)];
  }

  // into += norm(rows) * (offset + weight), row by row.
  void encode_add_normed(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> into, id<MTLBuffer> rows, const BufRef& weight,
                         int n) {
    id<MTLComputePipelineState> pso = pipeline("residual_norm_rows");
    [enc setComputePipelineState:pso];
    bind(enc, into, 0, 0);
    bind(enc, rows, 0, 1);
    bind(enc, weight, 2);
    bind(enc, weight, 3);
    bind(enc, h_, 0, 4);  // unread without a next norm
    bytes(enc, ResidualNormParams{c_.hidden_size, c_.rms_norm_eps, c_.rms_norm_eps, c_.norm_offset, 1, 0, 1.0f}, 5);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(norm_threads(pso), 1, 1)];
  }

  // q_proj into q_ (or, with an output gate, into q_gate_ and then split into
  // q_ and out_gate_; or the gate's own projection into out_gate_), and k and
  // v into kt_ and vt_.
  void encode_qkv(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n) {
    if (c_.attn_gate_proj) {
      encode_qkv_into(enc, G, n, q_, /*fuse_gate_split=*/false);
      encode_qmm(enc, G.attn_gate, h_, n, out_gate_);
      return;
    }
    const bool fuse_split = c_.attn_output_gate && n == 1 && G.own_kv && !G.k_eq_v &&
                            G.q.same_format(G.k) && G.q.same_format(G.v);
    if (fuse_split) {
      encode_qkv_into(enc, G, n, q_, /*fuse_gate_split=*/true);
      return;
    }
    encode_qkv_into(enc, G, n, c_.attn_output_gate ? q_gate_ : q_, /*fuse_gate_split=*/false);
    if (!c_.attn_output_gate) return;
    [enc setComputePipelineState:pipeline("split_query_gate")];
    bind(enc, q_gate_, 0, 0);
    bind(enc, q_, 0, 1);
    bind(enc, out_gate_, 0, 2);
    const int count = n * c_.num_heads * G.head_dim;
    bytes(enc, SplitGateParams{G.head_dim, count}, 3);
    encode_elementwise(enc, count);
  }

  void encode_qkv_into(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, id<MTLBuffer> q_out,
                       bool fuse_gate_split) {
    if (!G.own_kv || G.k_eq_v) {  // queries only, or queries and the keys that double as values
      const id<MTLBuffer> x = prefill_input(enc, n, G.q);
      encode_qmm(enc, G.q, x, n, q_out);
      if (G.own_kv) encode_qmm(enc, G.k, x, n, kt_);
      return;
    }
    if (n == 1 && G.q.same_format(G.k) && G.q.same_format(G.v)) {
      [enc setComputePipelineState:quant_pipeline("qmv_qkv", G.q)];
      bind_weights(enc, G.q, 0);
      bind_weights(enc, G.k, 3);
      bind_weights(enc, G.v, 6);
      bind(enc, h_, 0, 9);
      bind(enc, q_out, 0, 10);
      bind(enc, kt_, 0, 11);
      bind(enc, vt_, 0, 12);
      bytes(enc, QkvParams{G.q.rows, G.k.rows, G.q.cols, fuse_gate_split ? G.head_dim : 0}, 13);
      bind(enc, fuse_gate_split ? out_gate_ : q_out, 0, 14);
      [enc dispatchThreadgroups:MTLSizeMake(qmv_groups(G.q.rows + 2 * G.k.rows), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      return;
    }
    const id<MTLBuffer> x = prefill_input(enc, n, G.q);
    encode_qmm(enc, G.q, x, n, q_out);
    if (!try_encode_qmm_pair(enc, G.k, G.v, x, n, kt_, vt_)) {
      encode_qmm(enc, G.k, x, n, kt_);
      encode_qmm(enc, G.v, x, n, vt_);
    }
  }

  // x[i] *= sigmoid(scales[i / cols]) over `count` values.
  void encode_mul_sigmoid(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> scales, int cols, int count) {
    [enc setComputePipelineState:pipeline("mul_sigmoid")];
    bind(enc, x, 0, 0);
    bind(enc, scales, 0, 1);
    bytes(enc, SigmoidScaleParams{cols, count}, 2);
    encode_elementwise(enc, count);
  }

  // ---- Gated DeltaNet -----------------------------------------------------

  // The input projections into mixed_ ([q | k | v] channels), lin_z_, and the
  // raw b and a in lin_b_ and lin_a_; Qwen3-Next's grouped rows are split.
  void encode_gdn_projections(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n) {
    if (n == 1 && !G.grouped && G.in_qkv.same_format(G.in_z) && G.in_qkv.same_format(G.in_b) &&
        G.in_qkv.same_format(G.in_a)) {
      const int tg0 = static_cast<int>(qmv_groups(G.in_qkv.rows));
      const int tg1 = static_cast<int>(qmv_groups(G.in_z.rows));
      const int tg2 = static_cast<int>(qmv_groups(G.in_b.rows));
      const int tg3 = static_cast<int>(qmv_groups(G.in_a.rows));
      [enc setComputePipelineState:quant_pipeline("qmv_gdn4", G.in_qkv)];
      bind_weights(enc, G.in_qkv, 0);
      bind_weights(enc, G.in_z, 3);
      bind_weights(enc, G.in_b, 6);
      bind_weights(enc, G.in_a, 9);
      bind(enc, h_, 0, 12);
      bind(enc, mixed_, 0, 13);
      bind(enc, lin_z_, 0, 14);
      bind(enc, lin_b_, 0, 15);
      bind(enc, lin_a_, 0, 16);
      bytes(enc, Gdn4QmvParams{G.in_qkv.rows, G.in_z.rows, G.in_b.rows, G.in_a.rows, tg0, tg1, tg2, G.in_qkv.cols}, 17);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tg0 + tg1 + tg2 + tg3), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      return;
    }
    if (n == 1 && G.grouped && G.in_qkvz.same_format(G.in_ba)) {
      const int hk = c_.linear_k_heads, ratio = c_.linear_v_heads / hk;
      const int tg0 = static_cast<int>(qmv_groups(G.in_qkvz.rows));
      const int tg1 = static_cast<int>(qmv_groups(G.in_ba.rows));
      [enc setComputePipelineState:quant_pipeline("qmv_gdn2", G.in_qkvz)];
      bind_weights(enc, G.in_qkvz, 0);
      bind_weights(enc, G.in_ba, 3);
      bind(enc, h_, 0, 6);
      bind(enc, mixed_, 0, 7);
      bind(enc, lin_z_, 0, 8);
      bind(enc, lin_b_, 0, 9);
      bind(enc, lin_a_, 0, 10);
      bytes(enc, Gdn2QmvParams{G.in_qkvz.rows, G.in_ba.rows, tg0, G.in_qkvz.cols, hk, c_.linear_k_dim, ratio,
                               c_.linear_v_dim},
            11);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tg0 + tg1), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      return;
    }
    const id<MTLBuffer> x = prefill_input(enc, n, G.grouped ? G.in_qkvz : G.in_qkv);
    if (!G.grouped) {
      encode_qmm(enc, G.in_qkv, x, n, mixed_);
      encode_qmm(enc, G.in_z, x, n, lin_z_);
      if (!try_encode_qmm_pair(enc, G.in_b, G.in_a, x, n, lin_b_, lin_a_)) {
        encode_qmm(enc, G.in_b, x, n, lin_b_);
        encode_qmm(enc, G.in_a, x, n, lin_a_);
      }
      return;
    }
    encode_qmm(enc, G.in_qkvz, x, n, grouped_);
    encode_qmm(enc, G.in_ba, x, n, grouped_ba_);
    const int hk = c_.linear_k_heads, ratio = c_.linear_v_heads / hk;
    const int per_head = 2 * c_.linear_k_dim + 2 * ratio * c_.linear_v_dim + 2 * ratio;
    [enc setComputePipelineState:pipeline("gdn_split")];
    bind(enc, grouped_, 0, 0);
    bind(enc, grouped_ba_, 0, 1);
    bind(enc, mixed_, 0, 2);
    bind(enc, lin_z_, 0, 3);
    bind(enc, lin_b_, 0, 4);
    bind(enc, lin_a_, 0, 5);
    bytes(enc, GdnSplitParams{hk, c_.linear_k_dim, ratio, c_.linear_v_dim, n}, 6);
    [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(hk * per_head), static_cast<NSUInteger>(n), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  // The buffer of each Gated DeltaNet pair holding the conv history and
  // state at position p.
  size_t state_buffer(int p) const { return static_cast<size_t>((p + parity_) % 2); }
  // The buffer a pass from `start` writes: the one for its end position, or
  // during a verify or paged pass always the other one. Publishing a KV
  // page can fail after GPU completion, so the input bank must survive.
  size_t written_buffer(int start, int n) const {
    return verifying_ || paged_ ? 1 - state_buffer(start) : state_buffer(start + n);
  }

  // The conv (history from the start position's buffer to the written one)
  // and SiLU, the q/k L2 norms, and beta and the decay.
  void encode_gdn_conv(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, int start) {
    const int channels = c_.linear_channels();
    if ((n == 1 || batched_) && c_.linear_k_dim <= 256) {
      [enc setComputePipelineState:pipeline("gdn_prep_fused")];
      bind(enc, mixed_, 0, 0);
      bind(enc, G.conv_taps, 1);
      if (batched_) {
        bind(enc, G.conv_history[0], 0, 2);
        bind(enc, G.conv_history[1], 0, 3);
      } else {
        bind(enc, G.conv_history[state_buffer(start)], history_offset(), 2);
        bind(enc, G.conv_history[written_buffer(start, n)], history_offset(), 3);
      }
      bind(enc, lin_b_, 0, 4);
      bind(enc, lin_a_, 0, 5);
      bind(enc, G.decay_rate, 6);
      bind(enc, G.dt_bias, 7);
      bytes(enc, GdnPrepFusedParams{c_.linear_k_heads, c_.linear_v_heads, c_.linear_k_dim, c_.linear_v_dim,
                                    channels, c_.linear_conv, n,
                                    1.0f / std::sqrt(static_cast<float>(c_.linear_k_dim)), batched_ ? 1 : 0},
            8);
      if (batched_) bind(enc, batch_rows_, 0, 9);
      else bind(enc, placeholder_, 9);
      const int total_heads = 2 * c_.linear_k_heads + c_.linear_v_heads;
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((total_heads + 3) / 4),
                                            static_cast<NSUInteger>(n), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    if (batched_) {  // each row its sequence's history (batch_rows_ .w: the buffer its position reads)
      [enc setComputePipelineState:pipeline("gdn_conv_rows")];
      bind(enc, mixed_, 0, 0);
      bind(enc, G.conv_taps, 1);
      bind(enc, G.conv_history[0], 0, 2);
      bind(enc, G.conv_history[1], 0, 3);
      bytes(enc, GdnConvParams{channels, c_.linear_conv, n}, 4);
      bind(enc, batch_rows_, 0, 5);
      [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(channels), static_cast<NSUInteger>(n), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      [enc setComputePipelineState:pipeline("gdn_conv")];
      bind(enc, mixed_, 0, 0);
      bind(enc, G.conv_taps, 1);
      bind(enc, G.conv_history[state_buffer(start)], history_offset(), 2);
      bind(enc, G.conv_history[written_buffer(start, n)], history_offset(), 3);
      bytes(enc, GdnConvParams{channels, c_.linear_conv, n}, 4);
      encode_elementwise(enc, channels);
    }
    [enc setComputePipelineState:pipeline("gdn_qk_norm")];
    bind(enc, mixed_, 0, 0);
    bytes(enc, GdnNormParams{c_.linear_k_heads, c_.linear_k_dim, channels,
                             1.0f / std::sqrt(static_cast<float>(c_.linear_k_dim))},
          1);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(2 * c_.linear_k_heads), static_cast<NSUInteger>(n), 1)
        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(c_.linear_k_dim), 1, 1)];
    [enc setComputePipelineState:pipeline("gdn_gates")];
    bind(enc, lin_b_, 0, 0);
    bind(enc, lin_a_, 0, 1);
    bind(enc, G.decay_rate, 2);
    bind(enc, G.dt_bias, 3);
    const int count = n * c_.linear_v_heads;
    bytes(enc, GdnGateParams{c_.linear_v_heads, count}, 4);
    encode_elementwise(enc, count);
  }

  void encode_gdn_recurrence(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, int start) {
    if (batched_) {  // each row its sequence's state
      const int dk = c_.linear_k_dim;
      const bool specialized = (dk == 32 || dk == 64 || dk == 128 || dk == 256);
      [enc setComputePipelineState:pipeline(specialized ? "gdn_recurrence_rows_k" + std::to_string(dk)
                                                        : std::string("gdn_recurrence_rows"))];
      bind(enc, mixed_, 0, 0);
      bind(enc, lin_b_, 0, 1);
      bind(enc, lin_a_, 0, 2);
      bind(enc, G.delta_state[0], 0, 3);
      bind(enc, G.delta_state[1], 0, 4);
      bind(enc, lin_out_, 0, 5);
      bytes(enc, GdnRecurrenceParams{c_.linear_k_heads, c_.linear_v_heads, c_.linear_k_dim, c_.linear_v_dim,
                                     c_.linear_channels(), n},
            6);
      bind(enc, batch_rows_, 0, 7);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((c_.linear_v_dim + 3) / 4),
                                            static_cast<NSUInteger>(c_.linear_v_heads), static_cast<NSUInteger>(n))
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    encode_delta_rule(enc, mixed_, lin_b_, lin_a_, G.delta_state[state_buffer(start)],
                      G.delta_state[written_buffer(start, n)], n);
  }

  // The gated delta rule over n tokens' rows (q, k, v; normed), betas and
  // decays, from state_in into state_out; the outputs go to lin_out_.
  void encode_delta_rule(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> rows, id<MTLBuffer> beta,
                         id<MTLBuffer> decay, id<MTLBuffer> state_in, id<MTLBuffer> state_out, int n) {
    // A long pass in chunks of 8 tokens on simdgroup matrices (gdn_chunk),
    // for the key widths it is built for.
    const int dk = c_.linear_k_dim;
    const bool chunked = n >= tuning_.gdn_chunk_min_rows && c_.linear_v_dim % 8 == 0 &&
                         (dk == 16 || dk == 32 || dk == 64 || dk == 128 || dk == 256);
    const bool specialized = !chunked && (dk == 32 || dk == 64 || dk == 128 || dk == 256);
    [enc setComputePipelineState:pipeline(chunked       ? "gdn_chunk_k" + std::to_string(dk)
                                          : specialized ? "gdn_recurrence_k" + std::to_string(dk)
                                                        : std::string("gdn_recurrence"))];
    bind(enc, rows, 0, 0);
    bind(enc, beta, 0, 1);
    bind(enc, decay, 0, 2);
    bind(enc, state_in, state_offset(), 3);
    bind(enc, state_out, state_offset(), 4);
    bind(enc, lin_out_, 0, 5);
    bytes(enc, GdnRecurrenceParams{c_.linear_k_heads, c_.linear_v_heads, c_.linear_k_dim, c_.linear_v_dim,
                                   c_.linear_channels(), n},
          6);
    // Four simdgroups per threadgroup: four value columns each, or four
    // blocks of 8 chunked.
    const int columns = chunked ? 32 : 4;
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((c_.linear_v_dim + columns - 1) / columns),
                                          static_cast<NSUInteger>(c_.linear_v_heads), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  // dst[0, count) = src[0, count), from byte offsets into each.
  void encode_copy(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, int count,
                   size_t src_offset = 0, size_t dst_offset = 0) {
    [enc setComputePipelineState:pipeline("copy_floats")];
    bind(enc, src, src_offset, 0);
    bind(enc, dst, dst_offset, 1);
    bytes(enc, ElementwiseParams{count}, 2);
    encode_elementwise(enc, count);
  }

  // ---- multi-token prediction ---------------------------------------------

  // mtp_in_'s `rows` rows: [norm_e(embedding) | norm_h(hidden)] for the
  // tokens at tokens + tokens_offset and the hidden states at `hidden` +
  // hidden_offset.
  void encode_mtp_input(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> tokens, size_t tokens_offset,
                        id<MTLBuffer> hidden, size_t hidden_offset, int rows) {
    encode_embed_rows(enc, embed_, tokens, tokens_offset, mtp_e_, c_.hidden_size, rows, c_.embed_scale);
    if (c_.embed_norm) encode_rms_norm(enc, mtp_e_, unit_norm_, mtp_e_, rows);
    id<MTLComputePipelineState> pso = pipeline("mtp_concat_norms");
    [enc setComputePipelineState:pso];
    bind(enc, mtp_e_, 0, 0);
    bind(enc, hidden, hidden_offset, 1);
    bind(enc, mtp_embedding_norm_, 2);
    bind(enc, mtp_hidden_norm_, 3);
    bind(enc, mtp_in_, 0, 4);
    bytes(enc, NormParams{c_.hidden_size, c_.rms_norm_eps, c_.norm_offset}, 5);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(norm_threads(pso), 1, 1)];
  }

  // The head follows the pass (DecoderCpu::mtp_follow): its rows for
  // positions [start - 1, start + n - 1) pair each token with the hidden
  // state before it, and only their keys and values are computed; the
  // pass's last hidden state is left pending in mtp_h_'s row 0.
  void encode_mtp_follow(__strong id<MTLComputeCommandEncoder>& enc, id<MTLBuffer> tokens, size_t tokens_offset,
                         int n, int start) {
    const GpuLayer& G = layers_[static_cast<size_t>(c_.num_layers)];
    const DecoderWeights::Mtp& M = *w_->mtp;
    const int hidden = c_.hidden_size;
    const size_t row = static_cast<size_t>(hidden) * sizeof(float);
    encode_copy(enc, h_, mtp_h_, n * hidden, 0, row);
    const int first = start == 0 ? 1 : 0;  // position 0's token follows no hidden state
    const int rows = n - first;
    if (rows > 0) {
      encode_mtp_input(enc, tokens, tokens_offset + sizeof(int32_t) * static_cast<size_t>(first), mtp_h_,
                       row * static_cast<size_t>(first), rows);
      encode_qmm(enc, mtp_fc_, mtp_in_, rows, x_);
      encode_rms_norm(enc, x_, G.attn_norm, r_, rows);
      encode_qmm(enc, G.k, r_, rows, kt_);
      encode_qmm(enc, G.v, r_, rows, vt_);
      encode_rope(enc, G, rows, start - 1 + first, true);
    }
    encode_copy(enc, mtp_h_, mtp_h_, hidden, row * static_cast<size_t>(n), 0);
    section(enc, "mtp",
            profiler_ != nullptr && rows > 0
                ? traffic::linear(M.fc, rows) + traffic::linear(M.layer.k_proj, rows) +
                      traffic::linear(M.layer.v_proj, rows) + traffic::embed(w_->embed, rows)
                : 0.0);
  }

  // Each Gated DeltaNet layer's conv history and state after the first
  // `kept` tokens of the last verify, from the buffers it read into the ones
  // it wrote.
  void encode_replay(id<MTLComputeCommandEncoder> enc, int kept, size_t read, size_t written) {
    const int channels = c_.linear_channels(), history = c_.linear_conv - 1;
    for (size_t l = 0; l < layers_.size(); ++l) {
      const GpuLayer& G = layers_[l];
      if (!G.linear) continue;
      const VerifyRecord& record = records_[l];
      if (history > 0) {
        [enc setComputePipelineState:pipeline("gdn_history_replay")];
        bind(enc, G.conv_history[read], history_offset(), 0);
        bind(enc, record.raw, 0, 1);
        bind(enc, G.conv_history[written], history_offset(), 2);
        bytes(enc, GdnHistoryParams{channels, c_.linear_conv, kept}, 3);
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(channels), static_cast<NSUInteger>(history), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      encode_delta_rule(enc, record.rows, record.beta, record.decay, G.delta_state[read], G.delta_state[written],
                        kept);
    }
  }

  // Room for a verify pass of n tokens: every row's logits, and each Gated
  // DeltaNet layer's records.
  void reserve_verify(int n) {
    if (n <= verify_capacity_) return;
    const size_t f = sizeof(float), rows = static_cast<size_t>(n);
    verify_logits_ = shared_buffer(rows * static_cast<size_t>(c_.vocab_size) * f);
    records_.assign(layers_.size(), {});
    for (size_t l = 0; l < layers_.size(); ++l) {
      if (!layers_[l].linear) continue;
      const size_t channels = rows * static_cast<size_t>(c_.linear_channels()) * f;
      const size_t gates = rows * static_cast<size_t>(c_.linear_v_heads) * f;
      records_[l] = {private_buffer(channels), private_buffer(channels), private_buffer(gates), private_buffer(gates)};
    }
    verify_capacity_ = n;
  }

  // The gated norm per value head, then out_proj into r_ (or directly += x_ when add_to_x).
  void encode_gdn_out(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, bool add_to_x = false) {
    const int rows = n * c_.linear_v_heads;
    if (c_.linear_v_dim <= 256) {
      [enc setComputePipelineState:pipeline("gated_rms_norm_simd")];
      bind(enc, lin_out_, 0, 0);
      bind(enc, G.linear_norm, 1);
      bind(enc, lin_z_, 0, 2);
      bytes(enc, GatedNormSimdParams{c_.linear_v_dim, rows, c_.rms_norm_eps}, 3);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      id<MTLComputePipelineState> pso = pipeline("gated_rms_norm_rows");
      [enc setComputePipelineState:pso];
      bind(enc, lin_out_, 0, 0);
      bind(enc, G.linear_norm, 1);
      bind(enc, lin_z_, 0, 2);
      bytes(enc, NormParams{c_.linear_v_dim, c_.rms_norm_eps, 0.0f}, 3);
      const NSUInteger threads = std::min<NSUInteger>(256, static_cast<NSUInteger>((c_.linear_v_dim + 31) / 32 * 32));
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    if (add_to_x && n == 1) {
      encode_qmv(enc, G.out_proj, lin_out_, 0, x_, 0, /*add_dst=*/true);
    } else {
      encode_qmm(enc, G.out_proj, lin_out_, n, r_);
    }
  }

  void encode_paged_batch_row_rope(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int row_idx,
                                   int pos, int rope_off, size_t layer) {
    const size_t q_off = static_cast<size_t>(row_idx) * static_cast<size_t>(c_.num_heads) *
                         static_cast<size_t>(G.head_dim) * sizeof(float);
    const size_t kv_off = static_cast<size_t>(row_idx) * static_cast<size_t>(G.kv_heads) *
                          static_cast<size_t>(G.head_dim) * sizeof(float);
    const size_t scratch_off = paged_->layer_half_offset(paged_slots_.at(layer)) * sizeof(uint16_t);
    [enc setComputePipelineState:pipeline("qk_norm_rope_store_paged")];
    bind(enc, q_, q_off, 0);
    bind(enc, kt_, kv_off, 1);
    bind(enc, G.k_eq_v ? kt_ : vt_, kv_off, 2);
    bind(enc, paged_->scratch(), scratch_off, 3);
    bind(enc, paged_->scratch(), scratch_off, 4);
    bind(enc, G.q_norm, 5);
    bind(enc, G.k_norm, 6);
    bind(enc, G.sliding ? inv_freq_local_buf_ : inv_freq_global_buf_, 7);
    bytes(enc, RopeParams{c_.num_heads, G.kv_heads, G.head_dim, pos, G.capacity, c_.rms_norm_eps,
                          c_.norm_offset, c_.qk_norm ? 1 : 0, c_.qkv_bias ? 1 : 0, c_.v_norm ? 1 : 0,
                          c_.rotary_dim > 0 ? c_.rotary_dim : G.head_dim, rope_axes_ != nil ? 1 : 0, 0,
                          rope_off, 0, 0, static_cast<int>(paged_->row_half_elements()),
                          static_cast<int>(paged_->scratch_base()), c_.rope_even_odd ? 1 : 0,
                          c_.rope_mscale, c_.llama4_scaling_beta, c_.llama4_orig_max_pos},
          8);
    bind(enc, G.q_bias, 9);
    bind(enc, G.k_bias, 10);
    bind(enc, G.v_bias, 11);
    bind(enc, placeholder_, 12);
    if (rope_axes_ != nil) bind(enc, rope_axes_, 0, 13);
    else bind(enc, placeholder_, 13);
    bind(enc, placeholder_, 14);
    const int heads = c_.num_heads + (G.own_kv ? G.kv_heads : 0);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(heads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(G.head_dim / 2), 1, 1)];
  }

  // With kv_only, only the keys and values are normed, rotated and stored.
  void encode_rope(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, int start,
                   bool kv_only = false, size_t layer = 0) {
    [enc setComputePipelineState:pipeline(paged_ ? "qk_norm_rope_store_paged"
                                               : kv_f16_ ? "qk_norm_rope_store_h" : "qk_norm_rope_store")];
    bind(enc, q_, 0, 0);
    bind(enc, kt_, 0, 1);
    bind(enc, vt_, 0, 2);
    if (paged_) {
      const size_t offset = paged_->layer_half_offset(paged_slots_.at(layer)) * sizeof(uint16_t);
      bind(enc, paged_->scratch(), offset, 3);
      bind(enc, paged_->scratch(), offset, 4);
    } else {
      bind(enc, G.k_cache, kv_offset(G), 3);
      bind(enc, G.v_cache, kv_offset(G), 4);
    }
    bind(enc, G.q_norm, 5);
    bind(enc, G.k_norm, 6);
    bind(enc, G.sliding ? inv_freq_local_buf_ : inv_freq_global_buf_, 7);
    // An M-RoPE prefill with images reads the plan's positions; every other
    // pass offsets the KV positions by rope_offset_.
    const bool given = !plan_.rope.empty();
    bytes(enc, RopeParams{c_.num_heads, G.kv_heads, G.head_dim, start, G.capacity, c_.rms_norm_eps,
                          c_.norm_offset, c_.qk_norm ? 1 : 0, c_.qkv_bias ? 1 : 0, c_.v_norm ? 1 : 0,
                          c_.rotary_dim > 0 ? c_.rotary_dim : G.head_dim, rope_axes_ != nil ? 1 : 0, given ? 1 : 0,
                          rope_offset_, kv_only ? c_.num_heads : 0, batched_ ? 1 : 0,
                          paged_ ? static_cast<int>(paged_->row_half_elements()) : 0,
                          paged_ ? static_cast<int>(paged_->scratch_base()) + (start - position_) : 0,
                          c_.rope_even_odd ? 1 : 0,
                          c_.rope_mscale, c_.llama4_scaling_beta, c_.llama4_orig_max_pos},
          8);
    if (batched_) {
      bind(enc, batch_rows_, 0, 14);
    } else {
      bind(enc, placeholder_, 14);
    }
    bind(enc, G.q_bias, 9);
    bind(enc, G.k_bias, 10);
    bind(enc, G.v_bias, 11);
    if (given) {
      bind(enc, rope_pos_, sizeof(int32_t) * 3 * static_cast<size_t>(start - plan_.base), 12);
    } else {
      bind(enc, placeholder_, 12);
    }
    if (rope_axes_ != nil) {
      bind(enc, rope_axes_, 0, 13);
    } else {
      bind(enc, placeholder_, 13);
    }
    if (G.k_eq_v) bind(enc, kt_, 0, 2);  // values are the raw keys, before k_norm
    // KV-shared layers only rotate their queries.
    const int heads = kv_only ? G.kv_heads : c_.num_heads + (G.own_kv ? G.kv_heads : 0);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(heads), static_cast<NSUInteger>(n), 1)
        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(G.head_dim / 2), 1, 1)];
  }

  void encode_attention(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, int start) {
    const int window = G.sliding ? c_.sliding_window : (1 << 30);
    // Image blocks let a query also see up to plan_.reach later keys.
    const bool blocks = !plan_.empty() && plan_.reach > 0 && c_.image_blocks_apply(G.sliding);
    // A batched pass's rows are different sequences: attn_partial, row by row.
    if (n >= tuning_.attn_mm_min_rows && !c_.attention_sinks && !batched_) {
      if (uses_flash_prefill(G)) {
        encode_attention_flash(enc, G, n, start, window, blocks);
        return;
      }
      if (G.head_dim % 64 == 0 && encode_attention_mm(enc, G, n, start, window, blocks)) return;
    }
    // The most keys a query sees (a batched pass: its furthest sequence's).
    const int keys_max = std::min(window + (blocks ? plan_.reach : 0), batched_ ? batch_keys_ : start + n);
    // A threadgroup takes g of a kv head's query heads, each lane holding g *
    // head_dim / 32 query and accumulator values; past kAttnLaneValues they
    // spill (Gemma 4's 8 heads of 512 ran at 2.4 GB/s), so wide heads split
    // their group over threadgroups that each re-read the keys (from cache).
    const int group = c_.num_heads / G.kv_heads;
    // Each compiled kernel handles at most eight heads (64-wide heads use
    // two values per lane). Any larger group tiles the same physical KV head.
    int g = std::min(group, kAttnLaneValues / (G.head_dim / 32));
    while (group % g != 0) --g;
    const int head_groups = G.kv_heads * (group / g);
    const int max_blocks =
        n == 1 ? std::clamp(tuning_.decode_groups_per_core * gpu_cores_ / head_groups, 1, tuning_.decode_max_blocks)
               : tuning_.prefill_max_blocks;
    const int min_block = n == 1 ? 32 : 64;
    const int block = std::max(min_block, (keys_max + max_blocks - 1) / max_blocks);
    const int n_blocks = (keys_max + block - 1) / block;
    const std::string name =
        "attn_partial_g" + std::to_string(g) + "_d" + std::to_string(G.head_dim / 32) + (kv_f16_ ? "_h" : "");
    [enc setComputePipelineState:pipeline(name)];
    bind(enc, q_, 0, 0);
    bind(enc, G.k_cache, kv_offset(G), 1);
    bind(enc, G.v_cache, kv_offset(G), 2);
    bind(enc, part_o_, 0, 3);
    bind(enc, part_ml_, 0, 4);
    bytes(enc,
          AttnParams{c_.num_heads, G.kv_heads, G.head_dim, start, window, G.capacity, block, n_blocks,
                     c_.attn_scale, c_.attn_logit_softcapping, blocks ? 1 : 0, group / g, batched_ ? 1 : 0},
          5);
    bind(enc, last_key_, blocks ? sizeof(int32_t) * static_cast<size_t>(start - plan_.base) : 0, 6);
    if (batched_) {
      bind(enc, batch_rows_, 0, 7);
    } else {
      bind(enc, placeholder_, 7);
    }
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_blocks),
                                          static_cast<NSUInteger>(head_groups), static_cast<NSUInteger>(n))
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:pipeline("attn_reduce")];
    bind(enc, part_o_, 0, 0);
    bind(enc, part_ml_, 0, 1);
    bind(enc, attn_, 0, 2);
    bytes(enc, ReduceParams{c_.num_heads, G.head_dim, n_blocks, c_.attention_sinks ? 1 : 0}, 3);
    bind(enc, G.sinks, 4);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(c_.num_heads), static_cast<NSUInteger>(n), 1)
        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(G.head_dim), 1, 1)];
  }

  // A long pass's attention in one fused kernel (attn_flash), 32 query rows
  // of one head per threadgroup, for head_dim 64, 128, 256 and 512 (two
  // simdgroups per 8 rows, each holding half of the dimensions).
  void encode_attention_flash(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, int start, int window,
                              bool blocks, bool paged_flash = false) {
    const int key_base = std::max(0, start - window + 1);  // the earliest key any row of the pass sees
    const AttnMmParams params{c_.num_heads, G.kv_heads, G.head_dim, start, 0, n, key_base, start + n - key_base,
                              window, G.capacity, c_.attn_scale, c_.attn_logit_softcapping, blocks ? 1 : 0};
    const NSUInteger threads = G.head_dim == 512 ? 256 : 128;
    const std::string kernel = paged_flash ? "attn_flash_paged_d" + std::to_string(G.head_dim) :
                                            "attn_flash_d" + std::to_string(G.head_dim) + (kv_f16_ ? "_h" : "");
    [enc setComputePipelineState:pipeline(kernel, threads)];
    bind(enc, q_, 0, 0);
    if (paged_flash) {
      // The pager already bound the page table and FP16 row layout.
      bind(enc, placeholder_, 2);
    } else {
      bind(enc, G.k_cache, kv_offset(G), 1);
      bind(enc, G.v_cache, kv_offset(G), 2);
      bind(enc, placeholder_, 8);
    }
    bind(enc, attn_, 0, 3);
    bytes(enc, params, 4);
    bind(enc, last_key_, blocks ? sizeof(int32_t) * static_cast<size_t>(start - plan_.base) : 0, 5);
    bind(enc, placeholder_, 6);
    bind(enc, placeholder_, 7);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n + 31) / 32), static_cast<NSUInteger>(c_.num_heads),
                                          1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  }

  // A long pass's attention as S = Q K^T, softmax, P V on simdgroup matrices,
  // over query rows in sub-passes whose scores fit kAttnScoresBudget; false
  // (leaving attn_partial to it) when 64 rows would not.
  bool encode_attention_mm(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, int start, int window,
                           bool blocks) {
    const int H = c_.num_heads, D = G.head_dim;
    const int key_base = std::max(0, start - window + 1);  // the earliest key any row of the pass sees
    const int keys = start + n - key_base;
    const size_t per_row = static_cast<size_t>(H) * static_cast<size_t>(keys);
    const int fit = static_cast<int>(std::min<size_t>(kAttnScoresBudget / per_row, static_cast<size_t>(n)));
    const int sub = fit >= n ? n : fit / 64 * 64;
    if (sub < std::min(n, 64)) return false;
    const size_t scores_bytes = per_row * static_cast<size_t>(sub) * sizeof(float);
    if (attn_scores_bytes_ < scores_bytes) {
      attn_scores_ = private_buffer(scores_bytes);
      attn_scores_bytes_ = scores_bytes;
    }
    const std::string kv = kv_f16_ ? "_h" : "";
    for (int row0 = 0; row0 < n; row0 += sub) {
      const int rows = std::min(sub, n - row0);
      const AttnMmParams params{H, G.kv_heads, D, start, row0, rows, key_base, keys, window, G.capacity,
                                c_.attn_scale, c_.attn_logit_softcapping, blocks ? 1 : 0};
      const NSUInteger row_tiles = static_cast<NSUInteger>((rows + 63) / 64);
      [enc setComputePipelineState:pipeline("attn_qk" + kv)];
      bind(enc, q_, 0, 0);
      bind(enc, G.k_cache, kv_offset(G), 1);
      bind(enc, attn_scores_, 0, 2);
      bytes(enc, params, 3);
      bind(enc, last_key_, blocks ? sizeof(int32_t) * static_cast<size_t>(start - plan_.base) : 0, 4);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((keys + 63) / 64), row_tiles,
                                            static_cast<NSUInteger>(H))
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:pipeline("softmax_rows")];
      bind(enc, attn_scores_, 0, 0);
      bytes(enc, ElementwiseParams{keys}, 1);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(H * rows), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc setComputePipelineState:pipeline("attn_pv" + kv)];
      bind(enc, attn_scores_, 0, 0);
      bind(enc, G.v_cache, kv_offset(G), 1);
      bind(enc, attn_, 0, 2);
      bytes(enc, params, 3);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(D / 64), row_tiles, static_cast<NSUInteger>(H))
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return true;
  }

  // ---- multi-head latent attention ---------------------------------------

  // The query (through the query rank when there is one) and the latent
  // projection into kt_, then each head's query absorbed into
  // latent_q_[t, h, :rank]: through the stacked embed_q, or straight from
  // kv_b_proj's key rows.
  void encode_latent_qkv(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n) {
    const id<MTLBuffer> x = prefill_input(enc, n, G.kv_a);
    if (c_.q_lora_rank > 0) {
      encode_qmm(enc, G.q_a, x, n, q_latent_);
      encode_rms_norm(enc, q_latent_, G.q_a_norm, q_latent_, n, NormParams{c_.q_lora_rank, c_.latent_norm_eps, 0.0f});
      encode_qmm(enc, G.q, q_latent_, n, q_);
    } else {
      encode_qmm(enc, G.q, x, n, q_);
    }
    encode_qmm(enc, G.kv_a, x, n, kt_);
    const int H = c_.num_heads, nope = c_.qk_nope_dim, rank = c_.kv_lora_rank, width = c_.latent_width();
    const NSUInteger pairs = static_cast<NSUInteger>(n * H);
    if (G.absorbed) {
      encode_per_head(enc, G.embed_q, q_, latent_q_, GatherParams{rank, nope, 1, 0, 0, 0, 0.0f, c_.head_dim, width}, n);
      return;
    }
    id<MTLComputePipelineState> pso = quant_pipeline("qmv_t_heads", G.kv_b);
    [enc setComputePipelineState:pso];
    bind_weights(enc, G.kv_b, 0);
    bind(enc, q_, 0, 3);
    bind(enc, latent_q_, 0, 4);
    bytes(enc, AbsorbParams{H, nope, nope + c_.v_head_dim, rank, c_.head_dim, width}, 5);
    // One thread per word, or per 16 codes when codes straddle words.
    const NSUInteger units = static_cast<NSUInteger>(32 % G.kv_b.bits == 0 ? rank * G.kv_b.bits / 32 : rank / 16);
    const NSUInteger threads =
        std::min<NSUInteger>((units + 31) / 32 * 32, std::min<NSUInteger>(256, [pso maxTotalThreadsPerThreadgroup] / 32 * 32));
    [enc dispatchThreadgroups:MTLSizeMake(pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  }

  // Whether moe_qmm can take a stacked matrix: it steps K 32 codes at a time
  // within one group.
  static bool groupable(const GpuExperts& w) { return w.cols % 32 == 0 && w.group % 32 == 0; }

  // Per-head matrices over a pass's (token, head) pairs: one matrix-vector
  // product per pair for short passes (qmv_gather with head_index_), else
  // grouped by head (head_tiles, moe_qmm), so each head's matrix is read
  // once per 32 tokens rather than once per token.
  void encode_per_head(id<MTLComputeCommandEncoder> enc, const GpuExperts& w, id<MTLBuffer> x, id<MTLBuffer> y,
                       const GatherParams& params, int n) {
    const int H = c_.num_heads;
    if (n < tuning_.moe_grouped_min_tokens || !groupable(w)) {
      [enc setComputePipelineState:quant_pipeline("qmv_gather", w.format())];
      bind(enc, w.words, 0);
      bind(enc, w.scales, 1);
      bind(enc, w.biases, 2);
      bind(enc, x, 0, 3);
      bind(enc, y, 0, 4);
      bytes(enc, params, 5);
      bind(enc, head_index_, 0, 6);
      bind(enc, placeholder_, 7);
      [enc dispatchThreadgroups:MTLSizeMake(qmv_groups(params.rows), static_cast<NSUInteger>(n * H), 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      return;
    }
    const int tiles = H * ((n + 31) / 32);
    [enc setComputePipelineState:pipeline("head_tiles")];
    bind(enc, head_order_, 0, 0);
    bind(enc, head_tiles_, 0, 1);
    bind(enc, head_tile_count_, 0, 2);
    bytes(enc, HeadTilesParams{n, H}, 3);
    encode_elementwise(enc, std::max(n * H, tiles));
    [enc setComputePipelineState:quant_pipeline("moe_qmm", w.format())];
    for (int i = 0; i < 2; ++i) {  // buffers 3-5 (GLU's up) are unused
      bind(enc, w.words, 3 * i);
      bind(enc, w.scales, 3 * i + 1);
      bind(enc, w.biases, 3 * i + 2);
    }
    bind(enc, x, 0, 6);
    bind(enc, y, 0, 7);
    bytes(enc, params, 8);
    bind(enc, head_order_, 0, 9);
    bind(enc, head_tiles_, 0, 10);
    bind(enc, head_tile_count_, 0, 11);
    bind(enc, placeholder_, 12);
    bind(enc, placeholder_, 13);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((params.rows + 31) / 32),
                                          static_cast<NSUInteger>(tiles), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  // RoPE on the rope queries (into latent_q_[t, h, rank:]) and the pass's
  // latents normed and rotated into the cache.
  void encode_latent_rope(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, int start) {
    [enc setComputePipelineState:pipeline("mla_rope_store")];
    bind(enc, q_, 0, 0);
    bind(enc, latent_q_, 0, 1);
    bind(enc, kt_, 0, 2);
    bind(enc, G.k_cache, kv_offset(G), 3);
    bind(enc, G.kv_a_norm, 4);
    bind(enc, inv_freq_global_buf_, 5);
    bytes(enc, MlaRopeParams{c_.num_heads, c_.qk_nope_dim, c_.qk_rope_dim, c_.kv_lora_rank, start,
                             c_.latent_norm_eps, c_.rope_pairs ? 1 : 0, c_.rope_factor, G.capacity, batched_ ? 1 : 0},
          6);
    if (batched_) {
      bind(enc, batch_rows_, 0, 7);
    } else {
      bind(enc, placeholder_, 7);
    }
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(c_.num_heads + 1), static_cast<NSUInteger>(n), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  // Causal attention of the absorbed queries over the cached latents (one
  // key head, values its first kv_lora_rank dimensions) into latent_out_
  // (whose rope dimensions are unused): attn_flash for long passes, else
  // attn_partial with one query head per threadgroup.
  void encode_latent_attention(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, int start) {
    // One query head per threadgroup: four of 576 spilled each lane's 72
    // query and 72 accumulator values (decode 1.9x slower on M1).
    constexpr int kHeadsPerGroup = 1;
    const int H = c_.num_heads, width = c_.latent_width();
    // A long pass on simdgroup matrices: attn_flash with values the first
    // kv_lora_rank of the latents, four simdgroups per 8 query rows.
    const bool flash_shape = (width == 576 && c_.kv_lora_rank == 512) || (width == 96 && c_.kv_lora_rank == 64);
    // A batched pass's rows are different sequences: attn_partial, row by row.
    if (n >= tuning_.attn_mm_min_rows && flash_shape && !batched_) {
      [enc setComputePipelineState:pipeline("attn_flash_mla_" + std::to_string(width), 512)];
      bind(enc, latent_q_, 0, 0);
      bind(enc, G.k_cache, kv_offset(G), 1);
      bind(enc, G.k_cache, kv_offset(G), 2);
      bind(enc, latent_out_, 0, 3);
      bytes(enc, AttnMmParams{H, 1, width, start, 0, n, 0, start + n, 1 << 30, G.capacity, c_.attn_scale, 0.0f, 0}, 4);
      bind(enc, placeholder_, 5);
      bind(enc, placeholder_, 6);
      bind(enc, placeholder_, 7);
      bind(enc, placeholder_, 8);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n + 31) / 32), static_cast<NSUInteger>(H), 1)
          threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
      return;
    }
    if (flash_shape && (n == 1 || batched_)) {
      // A decode step, or a batched pass's rows (each its own sequence, grid
      // z): the heads as attn_flash's rows over the shared cache, read once
      // per 32 heads (attn_partial read it once per head), split into key
      // blocks sized to the GPU, then attn_reduce over the values.
      const int row_tiles = (H + 31) / 32, keys = batched_ ? batch_keys_ : start + 1;
      const int wanted = std::clamp(tuning_.decode_groups_per_core * gpu_cores_ / (row_tiles * n), 1,
                                    batched_ ? tuning_.prefill_max_blocks : tuning_.decode_max_blocks);
      const int block = (std::max(tuning_.latent_min_block_keys, (keys + wanted - 1) / wanted) + 7) / 8 * 8;
      const int n_blocks = (keys + block - 1) / block;
      [enc setComputePipelineState:pipeline("attn_flash_mla_" + std::to_string(width) + (batched_ ? "_rows" : ""), 512)];
      bind(enc, latent_q_, 0, 0);
      bind(enc, G.k_cache, kv_offset(G), 1);
      bind(enc, G.k_cache, kv_offset(G), 2);
      bind(enc, latent_out_, 0, 3);
      bytes(enc,
            AttnMmParams{1, 1, width, start, 0, H, 0, keys, 1 << 30, G.capacity, c_.attn_scale, 0.0f, 0, 1, block, 0,
                         batched_ ? 1 : 0},
            4);
      bind(enc, placeholder_, 5);
      bind(enc, part_o_, 0, 6);
      bind(enc, part_ml_, 0, 7);
      if (batched_) {
        bind(enc, batch_rows_, 0, 8);
      } else {
        bind(enc, placeholder_, 8);
      }
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(row_tiles), static_cast<NSUInteger>(n_blocks),
                                            static_cast<NSUInteger>(n))
          threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
      [enc setComputePipelineState:pipeline("attn_reduce")];
      bind(enc, part_o_, 0, 0);
      bind(enc, part_ml_, 0, 1);
      bind(enc, latent_out_, 0, 2);
      bytes(enc, ReduceParams{H, width, n_blocks, 0}, 3);
      bind(enc, placeholder_, 4);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(H), static_cast<NSUInteger>(n), 1)
          threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(c_.kv_lora_rank), 1, 1)];
      return;
    }
    const int keys_max = batched_ ? batch_keys_ : start + n;
    const int max_blocks =
        n == 1 ? std::clamp(tuning_.decode_groups_per_core * gpu_cores_ * kHeadsPerGroup / H, 1,
                            tuning_.decode_max_blocks)
               : tuning_.prefill_max_blocks;
    const int block = std::max(n == 1 ? 32 : 64, (keys_max + max_blocks - 1) / max_blocks);
    const int n_blocks = (keys_max + block - 1) / block;
    [enc setComputePipelineState:pipeline("attn_partial_g" + std::to_string(kHeadsPerGroup) + "_d" +
                                          std::to_string(width / 32))];
    bind(enc, latent_q_, 0, 0);
    bind(enc, G.k_cache, kv_offset(G), 1);
    bind(enc, G.k_cache, kv_offset(G), 2);
    bind(enc, part_o_, 0, 3);
    bind(enc, part_ml_, 0, 4);
    bytes(enc, AttnParams{H, 1, width, start, 1 << 30, G.capacity, block, n_blocks, c_.attn_scale, 0.0f, 0,
                          H / kHeadsPerGroup, batched_ ? 1 : 0},
          5);
    bind(enc, last_key_, 0, 6);
    if (batched_) {
      bind(enc, batch_rows_, 0, 7);
    } else {
      bind(enc, placeholder_, 7);
    }
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_blocks), static_cast<NSUInteger>(H / kHeadsPerGroup),
                                          static_cast<NSUInteger>(n))
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:pipeline("attn_reduce")];
    bind(enc, part_o_, 0, 0);
    bind(enc, part_ml_, 0, 1);
    bind(enc, latent_out_, 0, 2);
    bytes(enc, ReduceParams{H, width, n_blocks, 0}, 3);
    bind(enc, placeholder_, 4);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(H), static_cast<NSUInteger>(n), 1)
        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(width), 1, 1)];
  }

  // Each head's latent output expanded (unembed_out) into attn_ [n, heads *
  // v_head_dim], then o_proj into r_.
  void encode_latent_out(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, bool add_to_x = false) {
    const int V = c_.v_head_dim;
    encode_per_head(enc, G.unembed_out, latent_out_, attn_,
                    GatherParams{V, c_.kv_lora_rank, 1, 0, 0, 0, 0.0f, c_.latent_width(), 0}, n);
    if (add_to_x && n == 1) {
      encode_qmv(enc, G.o, attn_, 0, x_, 0, /*add_dst=*/true);
    } else {
      encode_qmm(enc, G.o, attn_, n, r_);
    }
  }

  // Gemma 4's per-layer inputs for the pass into per_layer_: the per-layer
  // embedding lookup (times sqrt(P)) plus the normed projection of the
  // scaled embedding in x_.
  void encode_per_layer_inputs(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> tokens, size_t tokens_offset, int n) {
    const int width = c_.num_layers * c_.per_layer_input;
    encode_embed_rows(enc, embed_per_layer_, tokens, tokens_offset, per_layer_lookup_, width, n, c_.per_layer_embed_scale);
    encode_qmm(enc, per_layer_model_proj_, x_, n, per_layer_proj_);
    id<MTLComputePipelineState> pso = pipeline("per_layer_combine");
    [enc setComputePipelineState:pso];
    bind(enc, per_layer_proj_, 0, 0);
    bind(enc, per_layer_lookup_, 0, 1);
    bind(enc, per_layer_proj_norm_, 2);
    bind(enc, per_layer_, 0, 3);
    bytes(enc, PerLayerCombineParams{c_.per_layer_input, c_.num_layers, c_.rms_norm_eps, c_.norm_offset,
                                     c_.per_layer_projection_scale, c_.per_layer_input_scale},
          4);
    const NSUInteger threads = std::min<NSUInteger>(
        std::max<NSUInteger>(32, static_cast<NSUInteger>((c_.per_layer_input + 31) / 32 * 32)),
        std::min<NSUInteger>(256, [pso maxTotalThreadsPerThreadgroup] / 32 * 32));
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(c_.num_layers), static_cast<NSUInteger>(n), 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  }

  // r_ = per_layer_projection(gelu(per_layer_input_gate(x)) * this layer's input).
  void encode_per_layer_gate(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int layer, int n) {
    encode_qmm(enc, G.pl_gate, x_, n, per_layer_gate_);
    [enc setComputePipelineState:pipeline("per_layer_gate")];
    bind(enc, per_layer_gate_, 0, 0);
    bind(enc, per_layer_, 0, 1);
    const int count = n * c_.per_layer_input;
    bytes(enc, PerLayerGateParams{c_.per_layer_input, c_.num_layers, layer, count}, 2);
    encode_elementwise(enc, count);
    encode_qmm(enc, G.pl_proj, per_layer_gate_, n, r_);
  }

  // Routing of the rows in `input` (h_ unless Gemma 4's router input). It
  // runs on the GPU, so the host never waits for the chosen experts.
  void encode_router(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, id<MTLBuffer> input) {
    if (G.router_dense) {
      [enc setComputePipelineState:pipeline("dense_rows")];
      bind(enc, G.dense_router.data, 0);
      bind(enc, input, 0, 1);
      bind(enc, route_, 0, 2);
      bytes(enc, DenseParams{G.dense_router.rows, G.dense_router.cols, G.dense_router.dtype}, 3);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((G.dense_router.rows + 1) / 2),
                                            static_cast<NSUInteger>(n), 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
      encode_qmm(enc, G.router, input, n, route_, /*exact=*/true);
    }
    if (c_.router == DecoderConfig::Router::SigmoidGrouped) {
      [enc setComputePipelineState:pipeline("moe_route_grouped")];
      bind(enc, route_, 0, 0);
      bind(enc, chosen_, 0, 1);
      bind(enc, expert_weights_, 0, 2);
      bytes(enc, MoeGroupedParams{c_.num_experts, c_.experts_per_token, c_.n_group, c_.topk_group,
                                  c_.norm_topk_prob ? 1 : 0, c_.routed_scaling, c_.exclude_dropped_groups ? 1 : 0},
            3);
      bind(enc, G.router_correction, 4);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      return;
    }
    [enc setComputePipelineState:pipeline("moe_route")];
    bind(enc, route_, 0, 0);
    bind(enc, chosen_, 0, 1);
    bind(enc, expert_weights_, 0, 2);
    bytes(enc, MoeRouteParams{c_.num_experts, c_.experts_per_token,
                              c_.router == DecoderConfig::Router::TopKSoftmax ? 1 : 0, c_.norm_topk_prob ? 1 : 0,
                              c_.router_bias ? 1 : 0, c_.experts_beside_mlp ? 1 : 0, c_.n_group, c_.topk_group,
                              c_.routed_scaling},
          3);
    bind(enc, G.router_bias, 4);
    bind(enc, G.per_expert_scale, 5);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }

  // Tiles moe_sort can cut the pairs of `tokens` tokens into: every 32
  // pairs, plus one partial tile per expert.
  size_t moe_tile_capacity(size_t tokens) const {
    return (tokens * static_cast<size_t>(c_.experts_per_token) + 31) / 32 + static_cast<size_t>(c_.num_experts);
  }

  // The pass's (token, slot) pairs grouped by expert: moe_sort orders them
  // and cuts tiles, then each tile runs as qmm tiles against its expert.
  void encode_experts_grouped(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, id<MTLBuffer> input,
                              int act, int has_bias) {
    const int K = c_.experts_per_token, I = c_.moe_intermediate, pairs = n * K;
    [enc setComputePipelineState:pipeline("moe_sort")];
    bind(enc, chosen_, 0, 0);
    bind(enc, moe_order_, 0, 1);
    bind(enc, moe_tiles_, 0, 2);
    bind(enc, moe_tile_count_, 0, 3);
    bytes(enc, MoeSortParams{pairs, c_.num_experts}, 4);
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    const NSUInteger tiles = static_cast<NSUInteger>(moe_tile_capacity(static_cast<size_t>(n)));
    const bool moe_bf = has_msl_bfloat_ && G.expert_gate.bf16 && G.expert_down.bf16;
    [enc setComputePipelineState:quant_pipeline(moe_bf ? "moe_qmm_glu_bf" : "moe_qmm_glu_h", G.expert_gate.format())];
    bind(enc, G.expert_gate.words, 0);
    bind(enc, G.expert_gate.scales, 1);
    bind(enc, G.expert_gate.biases, 2);
    bind(enc, G.expert_up.words, 3);
    bind(enc, G.expert_up.scales, 4);
    bind(enc, G.expert_up.biases, 5);
    bind(enc, input, 0, 6);
    bind(enc, expert_hidden_, 0, 7);
    bytes(enc, GatherParams{I, c_.hidden_size, K, 1, act, has_bias, c_.swiglu_limit, 0, 0}, 8);
    bind(enc, moe_order_, 0, 9);
    bind(enc, moe_tiles_, 0, 10);
    bind(enc, moe_tile_count_, 0, 11);
    bind(enc, G.expert_gate.bias, 12);
    bind(enc, G.expert_up.bias, 13);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((I + 31) / 32), tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:quant_pipeline(moe_bf ? "moe_qmm_bf" : "moe_qmm_h", G.expert_down.format())];
    bind(enc, G.expert_down.words, 0);
    bind(enc, G.expert_down.scales, 1);
    bind(enc, G.expert_down.biases, 2);
    bind(enc, G.expert_down.words, 3);  // unused without GLU
    bind(enc, G.expert_down.scales, 4);
    bind(enc, G.expert_down.biases, 5);
    bind(enc, expert_hidden_, 0, 6);
    bind(enc, expert_out_, 0, 7);
    bytes(enc, GatherParams{c_.hidden_size, I, K, 0, 0, has_bias, c_.swiglu_limit, 0, 0}, 8);
    bind(enc, moe_order_, 0, 9);
    bind(enc, moe_tiles_, 0, 10);
    bind(enc, moe_tile_count_, 0, 11);
    bind(enc, G.expert_down.bias, 12);
    bind(enc, G.expert_down.bias, 13);
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((c_.hidden_size + 31) / 32), tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  // One matrix-vector product per (token, slot) pair, for short passes.
  void encode_experts_per_pair(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, id<MTLBuffer> input,
                               int act, int has_bias, size_t input_off = 0, size_t out_off = 0,
                               id<MTLBuffer> chosen_buf = nil) {
    const int K = c_.experts_per_token, I = c_.moe_intermediate, pairs = n * K;
    id<MTLBuffer> active_chosen = chosen_buf != nil ? chosen_buf : chosen_;
    [enc setComputePipelineState:quant_pipeline("qmv_gather_glu", G.expert_gate.format())];
    bind(enc, G.expert_gate.words, 0);
    bind(enc, G.expert_gate.scales, 1);
    bind(enc, G.expert_gate.biases, 2);
    bind(enc, G.expert_up.words, 3);
    bind(enc, G.expert_up.scales, 4);
    bind(enc, G.expert_up.biases, 5);
    bind(enc, input, input_off, 6);
    bind(enc, expert_hidden_, 0, 7);
    bytes(enc, GatherParams{I, c_.hidden_size, K, 1, act, has_bias, c_.swiglu_limit, 0, 0}, 8);
    bind(enc, active_chosen, 0, 9);
    bind(enc, G.expert_gate.bias, 10);
    bind(enc, G.expert_up.bias, 11);
    [enc dispatchThreadgroups:MTLSizeMake(qmv_groups(I), static_cast<NSUInteger>(pairs), 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc setComputePipelineState:quant_pipeline("qmv_gather", G.expert_down.format())];
    bind(enc, G.expert_down.words, 0);
    bind(enc, G.expert_down.scales, 1);
    bind(enc, G.expert_down.biases, 2);
    bind(enc, expert_hidden_, 0, 3);
    bind(enc, expert_out_, out_off, 4);
    bytes(enc, GatherParams{c_.hidden_size, I, K, 0, 0, has_bias, c_.swiglu_limit, 0, 0}, 5);
    bind(enc, active_chosen, 0, 6);
    bind(enc, G.expert_down.bias, 7);
    [enc dispatchThreadgroups:MTLSizeMake(qmv_groups(c_.hidden_size), static_cast<NSUInteger>(pairs), 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  }

  void ensure_moe_row_staging(size_t idx, size_t miss_count) {
    const size_t needed = std::max<size_t>(1, miss_count) * moe_row_stride_;
    if (moe_row_staging_[idx] == nil || [moe_row_staging_[idx] length] < needed) {
      moe_row_staging_[idx] = allocate_metal_buffer(device_, needed, MTLResourceStorageModeShared);
      LK_CHECK(moe_row_staging_[idx] != nil, "metal: MoE expert-row staging allocation failed");
    }
  }

  MetalWeightIO::PendingLoad submit_moe_misses(size_t layer_idx, std::span<const ExpertCache::Miss> misses,
                                               size_t staging_idx) {
    if (misses.empty()) return {};
    if (moe_row_pack_active_) {
      ensure_moe_row_staging(staging_idx, misses.size());
      std::vector<FileSlice> slices;
      slices.reserve(misses.size());
      const auto& row_table = moe_expert_row_slices_[layer_idx];
      for (size_t i = 0; i < misses.size(); ++i) {
        FileSlice s = row_table[static_cast<size_t>(misses[i].expert)];
        s.dst_offset = i * moe_row_stride_;
        slices.push_back(std::move(s));
      }
      return weight_io_->submit_async(std::move(slices), moe_row_staging_[staging_idx], static_cast<int>(staging_idx));
    }
    std::vector<FileSlice> slices;
    slices.reserve(misses.size() * 9);
    const auto& layer_table = moe_expert_slices_[layer_idx];
    for (const auto& miss : misses) {
      const auto& es = layer_table[static_cast<size_t>(miss.expert)];
      for (size_t p = 0; p < 9; ++p) {
        if (es[p].length == 0) continue;
        FileSlice s = es[p];
        s.dst_offset = moe_region_offsets_[p] + static_cast<size_t>(miss.slot) * moe_part_bytes_[p];
        slices.push_back(std::move(s));
      }
    }
    return weight_io_->submit_async(std::move(slices), moe_cache_buf_, static_cast<int>(staging_idx));
  }

  void copy_moe_miss_biases(size_t layer_idx, std::span<const ExpertCache::Miss> misses) {
    if (!c_.expert_bias || misses.empty()) return;
    auto* cache_bytes = static_cast<uint8_t*>([moe_cache_buf_ contents]);
    const auto& ob = moe_expert_out_biases_[layer_idx];
    for (const auto& miss : misses) {
      for (size_t b = 0; b < 3; ++b) {
        const size_t part_idx = 9 + b;
        const size_t row_bytes = moe_part_bytes_[part_idx];
        std::memcpy(cache_bytes + moe_region_offsets_[part_idx] + static_cast<size_t>(miss.slot) * row_bytes,
                    reinterpret_cast<const uint8_t*>(ob[b].data()) + static_cast<size_t>(miss.expert) * row_bytes,
                    row_bytes);
      }
    }
  }

  void encode_scatter_packed_rows(id<MTLCommandBuffer> cb, std::span<const ExpertCache::Miss> misses,
                                  size_t staging_idx) {
    if (!moe_row_pack_active_ || misses.empty()) return;
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    id<MTLBuffer> src = moe_row_staging_[staging_idx];
    for (size_t i = 0; i < misses.size(); ++i) {
      const size_t src_base = i * moe_row_stride_;
      const size_t slot = static_cast<size_t>(misses[i].slot);
      for (size_t p = 0; p < 9; ++p) {
        const size_t len = moe_part_bytes_[p];
        if (len == 0) continue;
        [blit copyFromBuffer:src
                sourceOffset:src_base + moe_row_bank_offsets_[p]
                    toBuffer:moe_cache_buf_
           destinationOffset:moe_region_offsets_[p] + slot * len
                        size:len];
      }
    }
    [blit endEncoding];
  }

  void encode_shared_with_gate(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, id<MTLBuffer> input) {
    if (c_.shared_intermediate <= 0) return;
    encode_shared_expert(enc, G, n);
    if (c_.shared_expert_gate) {
      encode_qmm(enc, G.shared_expert_gate, input, n, shared_scale_);
      encode_mul_sigmoid(enc, shared_out_, shared_scale_, c_.hidden_size, n * c_.hidden_size);
    }
  }

  void encode_wave_compute(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, id<MTLBuffer> input,
                           int act, int has_bias, const ExpertCache::Wave& wave, size_t buf_idx) {
    if (wave.experts.empty()) return;
    const int K = c_.experts_per_token, I = c_.moe_intermediate;
    const size_t pairs = static_cast<size_t>(n) * static_cast<size_t>(K);
    size_t wave_pairs = 0;
    for (const auto& we : wave.experts) wave_pairs += we.pairs.size();
    const bool use_grouped =
        wave_pairs >= static_cast<size_t>(tuning_.moe_grouped_min_tokens) &&
        groupable(G.expert_gate) && groupable(G.expert_down);
    if (use_grouped) {
      auto* order = static_cast<int32_t*>([wave_order_[buf_idx] contents]);
      auto* tiles = static_cast<int32_t*>([wave_tiles_[buf_idx] contents]);
      int32_t offset = 0, tile_count = 0;
      for (const auto& we : wave.experts) {
        const int32_t count = static_cast<int32_t>(we.pairs.size());
        for (int32_t p : we.pairs) order[offset++] = p;
        const int32_t base = offset - count;
        for (int32_t first = 0; first < count; first += 32) {
          const int32_t t = tile_count++;
          tiles[4 * t + 0] = we.slot;
          tiles[4 * t + 1] = base + first;
          tiles[4 * t + 2] = base + std::min(first + 32, count);
          tiles[4 * t + 3] = 0;
        }
      }
      *static_cast<int32_t*>([wave_tile_count_[buf_idx] contents]) = tile_count;
      const NSUInteger ntiles = static_cast<NSUInteger>(tile_count);
      const bool moe_bf = has_msl_bfloat_ && G.expert_gate.bf16 && G.expert_down.bf16;
      [enc setComputePipelineState:quant_pipeline(moe_bf ? "moe_qmm_glu_bf" : "moe_qmm_glu_h", G.expert_gate.format())];
      bind(enc, G.expert_gate.words, 0);
      bind(enc, G.expert_gate.scales, 1);
      bind(enc, G.expert_gate.biases, 2);
      bind(enc, G.expert_up.words, 3);
      bind(enc, G.expert_up.scales, 4);
      bind(enc, G.expert_up.biases, 5);
      bind(enc, input, 0, 6);
      bind(enc, expert_hidden_, 0, 7);
      bytes(enc, GatherParams{I, c_.hidden_size, K, 1, act, has_bias, c_.swiglu_limit, 0, 0}, 8);
      bind(enc, wave_order_[buf_idx], 0, 9);
      bind(enc, wave_tiles_[buf_idx], 0, 10);
      bind(enc, wave_tile_count_[buf_idx], 0, 11);
      bind(enc, G.expert_gate.bias, 12);
      bind(enc, G.expert_up.bias, 13);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((I + 31) / 32), ntiles, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:quant_pipeline(moe_bf ? "moe_qmm_bf" : "moe_qmm_h", G.expert_down.format())];
      bind(enc, G.expert_down.words, 0);
      bind(enc, G.expert_down.scales, 1);
      bind(enc, G.expert_down.biases, 2);
      bind(enc, G.expert_down.words, 3);
      bind(enc, G.expert_down.scales, 4);
      bind(enc, G.expert_down.biases, 5);
      bind(enc, expert_hidden_, 0, 6);
      bind(enc, expert_out_, 0, 7);
      bytes(enc, GatherParams{c_.hidden_size, I, K, 0, 0, has_bias, c_.swiglu_limit, 0, 0}, 8);
      bind(enc, wave_order_[buf_idx], 0, 9);
      bind(enc, wave_tiles_[buf_idx], 0, 10);
      bind(enc, wave_tile_count_[buf_idx], 0, 11);
      bind(enc, G.expert_down.bias, 12);
      bind(enc, G.expert_down.bias, 13);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((c_.hidden_size + 31) / 32), ntiles, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    auto* masked = static_cast<int32_t*>([wave_chosen_[buf_idx] contents]);
    std::fill(masked, masked + pairs, -1);
    for (const auto& we : wave.experts) {
      for (int32_t p : we.pairs) masked[p] = we.slot;
    }
    encode_experts_per_pair(enc, G, n, input, act, has_bias, 0, 0, wave_chosen_[buf_idx]);
  }

  // Double-buffered A/B wave prefill for streamed MoE: groups all chunk tokens by expert,
  // runs Wave 0 (warm hits + shared expert) while prefetching Wave 1 into Pool A, and
  // alternates Pool A/B prefetching with GPU compute across Waves 1..W.
  void encode_streamed_experts_waves(__strong id<MTLComputeCommandEncoder>& enc, const GpuLayer& G, size_t layer_idx,
                                     int n, id<MTLBuffer> input, int act, int has_bias,
                                     const int32_t* chosen_host, size_t pairs) {
    auto wp = moe_cache_->plan_waves(static_cast<int>(layer_idx), {chosen_host, pairs});
    moe_expert_hits_ += wp.unique_hits;
    moe_expert_misses_ += wp.unique_misses;
    moe_wave_prefill_waves_ += wp.miss_waves.size() + (wp.warm_wave.experts.empty() ? 0 : 1);

    const bool safe_concurrent_cache = moe_row_pack_active_ || moe_slots_cacheline_disjoint_;
    const bool has_warm = !wp.warm_wave.experts.empty();
    const bool has_shared = c_.shared_intermediate > 0;
    const bool overlap_w1 =
        !wp.miss_waves.empty() && wp.wave1_overlaps_warm && (safe_concurrent_cache || !has_warm);

    MetalWeightIO::PendingLoad pending;
    if (overlap_w1) {
      pending = submit_moe_misses(layer_idx, wp.miss_waves[0].misses, static_cast<size_t>(wp.miss_waves[0].pool_id));
    }

    id<MTLCommandBuffer> warm_cb = nil;
    if (has_warm || has_shared || wp.miss_waves.empty()) {
      active_cb_ = [queue_ commandBuffer];
      enc = [active_cb_ computeCommandEncoder];
      encode_shared_with_gate(enc, G, n, input);
      if (has_warm) encode_wave_compute(enc, G, n, input, act, has_bias, wp.warm_wave, /*buf_idx=*/2);
      if (wp.miss_waves.empty()) return;
      end_encoding(enc);
      warm_cb = active_cb_;
      [warm_cb commit];
    }

    if (!overlap_w1 && !wp.miss_waves.empty()) {
      if (warm_cb != nil) {
        wait(warm_cb);
        warm_cb = nil;
      }
      pending = submit_moe_misses(layer_idx, wp.miss_waves[0].misses, static_cast<size_t>(wp.miss_waves[0].pool_id));
    }

    std::array<id<MTLCommandBuffer>, 2> pool_cb = {nil, nil};
    for (size_t w = 0; w < wp.miss_waves.size(); ++w) {
      const auto& wave = wp.miss_waves[w];
      const size_t cur_pool = static_cast<size_t>(wave.pool_id);
      const bool has_next = (w + 1) < wp.miss_waves.size();

      active_cb_ = [queue_ commandBuffer];
      const bool gpu_waited = weight_io_->encode_wait(pending, active_cb_);
      if (!gpu_waited) weight_io_->wait(pending);
      copy_moe_miss_biases(layer_idx, wave.misses);
      encode_scatter_packed_rows(active_cb_, wave.misses, cur_pool);
      enc = [active_cb_ computeCommandEncoder];
      encode_wave_compute(enc, G, n, input, act, has_bias, wave, cur_pool);

      if (has_next) {
        end_encoding(enc);
        id<MTLCommandBuffer> cur_cb = active_cb_;
        [cur_cb commit];
        pool_cb[cur_pool] = cur_cb;

        const auto& next_wave = wp.miss_waves[w + 1];
        const size_t next_pool = static_cast<size_t>(next_wave.pool_id);
        // Ensure no in-flight GPU work is still reading `next_pool` before async SSD fill.
        if (warm_cb != nil) {
          wait(warm_cb);
          warm_cb = nil;
        }
        if (next_pool == cur_pool || !safe_concurrent_cache) {
          wait(cur_cb);
          pool_cb[cur_pool] = nil;
        } else if (pool_cb[next_pool] != nil) {
          wait(pool_cb[next_pool]);
          pool_cb[next_pool] = nil;
        }
        pending = submit_moe_misses(layer_idx, next_wave.misses, next_pool);
      }
    }
    LK_CHECK(!weight_io_->had_async_io_error(), "metal_weight_io: asynchronous SSD load failed");
  }

  // Returns true if `shared_expert` (+ optional `shared_expert_gate`) was already encoded.
  bool encode_streamed_experts(__strong id<MTLComputeCommandEncoder>& enc, const GpuLayer& G, size_t layer_idx, int n,
                               id<MTLBuffer> input, int act, int has_bias) {
    // Commit the router pass so `chosen_` is readable on the host.
    end_encoding(enc);
    id<MTLCommandBuffer> router_cb = active_cb_;
    [router_cb commit];
    wait(router_cb);

    const int K = c_.experts_per_token;
    const size_t pairs = static_cast<size_t>(n) * static_cast<size_t>(K);
    const int32_t* chosen_host = static_cast<const int32_t*>([chosen_ contents]);

    // Count unique routed experts to decide between overlapped single-batch decode and A/B wave prefill.
    size_t unique_count = 0;
    if (n > 1) {
      std::vector<uint8_t> seen(static_cast<size_t>(c_.num_experts), 0u);
      for (size_t i = 0; i < pairs; ++i) {
        const int32_t e = chosen_host[i];
        if (e >= 0 && e < c_.num_experts && !seen[static_cast<size_t>(e)]) {
          seen[static_cast<size_t>(e)] = 1u;
          ++unique_count;
        }
      }
    }
    if (n > 1 && (unique_count > moe_cache_->capacity_slots() || n >= tuning_.moe_grouped_min_tokens)) {
      encode_streamed_experts_waves(enc, G, layer_idx, n, input, act, has_bias, chosen_host, pairs);
      return true;
    }

    // Overlapped single-batch decode: start async SSD reads for cold misses first, then run
    // the resident shared expert + all warm cache-hit routed experts concurrently on the GPU.
    auto plan = moe_cache_->plan_batch(static_cast<int>(layer_idx), {chosen_host, pairs});
    moe_expert_hits_ += plan.unique_hits;
    moe_expert_misses_ += plan.unique_misses;

    const bool has_warm = plan.unique_hits > 0;
    const bool has_miss = !plan.misses.empty();
    const bool has_shared = c_.shared_intermediate > 0;

    if (!has_miss) {
      std::memcpy([warm_chosen_ contents], plan.remapped_slots.data(), pairs * sizeof(int32_t));
      active_cb_ = [queue_ commandBuffer];
      enc = [active_cb_ computeCommandEncoder];
      encode_shared_with_gate(enc, G, n, input);
      encode_experts_per_pair(enc, G, n, input, act, has_bias, 0, 0, warm_chosen_);
      return true;
    }

    if (has_warm) {
      std::memcpy([warm_chosen_ contents], plan.warm_remapped_slots.data(), pairs * sizeof(int32_t));
    }
    std::memcpy([miss_chosen_ contents], plan.miss_remapped_slots.data(), pairs * sizeof(int32_t));

    const bool safe_overlap_warm = moe_row_pack_active_ || moe_slots_cacheline_disjoint_;
    if (has_warm && !safe_overlap_warm) {
      // Tiny-tensor fallback (< 64 B per bank): finish warm reads before writing miss slots.
      active_cb_ = [queue_ commandBuffer];
      enc = [active_cb_ computeCommandEncoder];
      encode_shared_with_gate(enc, G, n, input);
      encode_experts_per_pair(enc, G, n, input, act, has_bias, 0, 0, warm_chosen_);
      end_encoding(enc);
      id<MTLCommandBuffer> warm_cb = active_cb_;
      [warm_cb commit];
      wait(warm_cb);
      auto pending = submit_moe_misses(layer_idx, plan.misses, 0);
      active_cb_ = [queue_ commandBuffer];
      if (!weight_io_->encode_wait(pending, active_cb_)) weight_io_->wait(pending);
      copy_moe_miss_biases(layer_idx, plan.misses);
      encode_scatter_packed_rows(active_cb_, plan.misses, 0);
      enc = [active_cb_ computeCommandEncoder];
      encode_experts_per_pair(enc, G, n, input, act, has_bias, 0, 0, miss_chosen_);
      LK_CHECK(!weight_io_->had_async_io_error(), "metal_weight_io: asynchronous SSD load failed");
      return true;
    }

    // 1. Kick off async SSD reads for cold misses IMMEDIATELY.
    auto pending = submit_moe_misses(layer_idx, plan.misses, 0);
    copy_moe_miss_biases(layer_idx, plan.misses);

    // 2. Concurrently encode resident shared_expert + warm-hit routed experts on the GPU.
    active_cb_ = [queue_ commandBuffer];
    if (has_shared || has_warm) {
      enc = [active_cb_ computeCommandEncoder];
      encode_shared_with_gate(enc, G, n, input);
      if (has_warm) encode_experts_per_pair(enc, G, n, input, act, has_bias, 0, 0, warm_chosen_);
      end_encoding(enc);
    }

    // 3. Synchronize I/O -> miss compute via GPU MTLSharedEvent (zero CPU stall), or commit
    //    warm+shared work first so GPU overlaps host wait() on the pread/probe path.
    if (!weight_io_->encode_wait(pending, active_cb_)) {
      if (has_shared || has_warm) {
        [active_cb_ commit];
      }
      weight_io_->wait(pending);
      active_cb_ = [queue_ commandBuffer];
    }
    encode_scatter_packed_rows(active_cb_, plan.misses, 0);
    enc = [active_cb_ computeCommandEncoder];
    encode_experts_per_pair(enc, G, n, input, act, has_bias, 0, 0, miss_chosen_);
    LK_CHECK(!weight_io_->had_async_io_error(), "metal_weight_io: asynchronous SSD load failed");
    return true;
  }

  // `out` = the experts of the rows in `input`, weighted (plus the shared expert).
  void encode_experts(__strong id<MTLComputeCommandEncoder>& enc, const GpuLayer& G, size_t layer_idx, int n,
                      id<MTLBuffer> input, id<MTLBuffer> out) {
    const int K = c_.experts_per_token;
    const int act = c_.activation == Activation::ClampedSwiglu ? 2 : c_.activation == Activation::Silu ? 1 : 0;
    const int has_bias = c_.expert_bias ? 1 : 0;
    bool shared_encoded = false;
    if (moe_streaming_ && layer_idx < w_->layers.size()) {
      shared_encoded = encode_streamed_experts(enc, G, layer_idx, n, input, act, has_bias);
    } else if (n >= tuning_.moe_grouped_min_tokens && groupable(G.expert_gate) && groupable(G.expert_down)) {
      encode_experts_grouped(enc, G, n, input, act, has_bias);
    } else {
      encode_experts_per_pair(enc, G, n, input, act, has_bias);
    }
    const bool shared = c_.shared_intermediate > 0;
    if (shared && !shared_encoded) {
      encode_shared_with_gate(enc, G, n, input);
    }
    [enc setComputePipelineState:pipeline("moe_combine")];
    bind(enc, expert_out_, 0, 0);
    bind(enc, expert_weights_, 0, 1);
    bind(enc, out, 0, 2);
    const int count = n * c_.hidden_size;
    bytes(enc, MoeCombineParams{c_.hidden_size, K, count, shared ? 1 : 0}, 3);
    bind(enc, shared ? shared_out_ : out, 0, 4);
    encode_elementwise(enc, count);
  }

  // shared_out_ = the shared expert (a dense SiLU-gated MLP) of h_.
  void encode_shared_expert(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n) {
    const int silu = c_.activation == Activation::Silu ? 1 : 0;
    if (n == 1 && G.shared_gate.same_format(G.shared_up)) {
      [enc setComputePipelineState:quant_pipeline("qmv_glu", G.shared_gate)];
      bind_weights(enc, G.shared_gate, 0);
      bind_weights(enc, G.shared_up, 3);
      bind(enc, h_, 0, 6);
      bind(enc, gate_, 0, 7);
      bytes(enc, GluParams{G.shared_gate.rows, G.shared_gate.cols, silu}, 8);
      [enc dispatchThreadgroups:MTLSizeMake(qmv_groups(G.shared_gate.rows), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
      encode_qmm(enc, G.shared_gate, h_, n, gate_);
      encode_qmm(enc, G.shared_up, h_, n, up_);
      [enc setComputePipelineState:pipeline("glu_mul")];
      bind(enc, gate_, 0, 0);
      bind(enc, up_, 0, 1);
      const int count = n * c_.shared_intermediate;
      bytes(enc, GluMulParams{count, silu}, 2);
      encode_elementwise(enc, count);
    }
    encode_qmm(enc, G.shared_down, gate_, n, shared_out_);
  }

  // Bytes the experts of this pass read: each distinct routed expert once
  // (known after the router section has run, which profiling waits for).
  double expert_traffic(const DecoderLayer& L, int n) const {
    const int32_t* chosen = static_cast<const int32_t*>([chosen_ contents]);
    std::vector<int> count(static_cast<size_t>(c_.num_experts), 0);
    for (int i = 0; i < n * c_.experts_per_token; ++i) {
      if (chosen[i] >= 0 && chosen[i] < c_.num_experts) ++count[static_cast<size_t>(chosen[i])];
    }
    double bytes = 0.0;
    for (int e = 0; e < c_.num_experts; ++e) {
      const int m = count[static_cast<size_t>(e)];
      if (m == 0) continue;
      bytes += traffic::linear(L.expert_gate[static_cast<size_t>(e)], m) +
               traffic::linear(L.expert_up[static_cast<size_t>(e)], m) +
               traffic::linear(L.expert_down[static_cast<size_t>(e)], m);
    }
    if (c_.shared_intermediate > 0) {
      bytes += traffic::linear(L.shared_gate, n) + traffic::linear(L.shared_up, n) + traffic::linear(L.shared_down, n) +
               (c_.shared_expert_gate ? traffic::linear(L.shared_expert_gate, n) : 0.0);
    }
    return bytes + traffic::rows(c_.hidden_size, n, 1);
  }

  void encode_mlp(id<MTLComputeCommandEncoder> enc, const GpuLayer& G, int n, bool add_to_x = false) {
    const int silu = c_.activation == Activation::Silu ? 1 : 0;
    if (n == 1 && G.gate.same_format(G.up)) {
      [enc setComputePipelineState:quant_pipeline("qmv_glu", G.gate)];
      bind_weights(enc, G.gate, 0);
      bind_weights(enc, G.up, 3);
      bind(enc, h_, 0, 6);
      bind(enc, gate_, 0, 7);
      bytes(enc, GluParams{G.gate.rows, G.gate.cols, silu}, 8);
      [enc dispatchThreadgroups:MTLSizeMake(qmv_groups(G.gate.rows), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else if (n > kQmvNMax && !short_mma16(G.gate, n) && !decode_rows(n) && G.gate.same_format(G.up) &&
               !G.gate.mxfp4 && !prefill_f32_inputs_) {
      // Gate and up in one pass over the staged input (qmm_glu), which is
      // half for a dense model (prefill_input) and float otherwise. A
      // float16 checkpoint's down projection stages its input in half
      // anyway, so the product goes to it in half.
      const id<MTLBuffer> x = prefill_input(enc, n, G.gate);
      const bool half_x = x == h16_;
      const bool half_down = half_x && !G.down.bf16 && !G.down.mxfp4;
      const char* glu_kernel = half_down ? "qmm_glu_hxh" : half_x ? "qmm_glu_hx" : (has_msl_bfloat_ ? "qmm_glu_bf" : "qmm_glu_f");
      [enc setComputePipelineState:quant_pipeline(glu_kernel, G.gate)];
      bind_weights(enc, G.gate, 0);
      bind_weights(enc, G.up, 3);
      bind(enc, x, 0, 6);
      bind(enc, half_down ? gate16_ : gate_, 0, 7);
      bytes(enc, QmmGluParams{n, G.gate.rows, G.gate.cols, silu}, 8);
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((G.gate.rows + 31) / 32),
                                            static_cast<NSUInteger>((n + 31) / 32), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      if (half_down) {
        [enc setComputePipelineState:quant_pipeline("qmm_hx", G.down)];
        bind_weights(enc, G.down, 0);
        bind(enc, gate16_, 0, 3);
        bind(enc, r_, 0, 4);
        bytes(enc, QmmParams{n, G.down.rows, G.down.cols}, 5);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((G.down.rows + 31) / 32),
                                              static_cast<NSUInteger>((n + 31) / 32), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
      }
    } else {
      const id<MTLBuffer> x = prefill_input(enc, n, G.gate);
      encode_qmm(enc, G.gate, x, n, gate_);
      encode_qmm(enc, G.up, x, n, up_);
      [enc setComputePipelineState:pipeline("glu_mul")];
      bind(enc, gate_, 0, 0);
      bind(enc, up_, 0, 1);
      const int count = n * G.inter;
      bytes(enc, GluMulParams{count, silu}, 2);
      encode_elementwise(enc, count);
    }
    if (add_to_x && n == 1) {
      encode_qmv(enc, G.down, gate_, 0, x_, 0, /*add_dst=*/true);
    } else {
      encode_qmm(enc, G.down, gate_, n, r_);
    }
  }

  // The selected sequence's slot of G's caches (a batched pass binds them
  // whole: its kernels find each row's slot).
  size_t kv_offset(const GpuLayer& G) const {
    return batched_ ? 0 : static_cast<size_t>(current_) * G.slot_bytes;
  }

  // The selected sequence's slot of each Gated DeltaNet conv history and
  // state buffer (a batched pass's kernels find each row's).
  size_t history_offset() const { return static_cast<size_t>(current_) * history_slot_bytes_; }
  size_t state_offset() const { return static_cast<size_t>(current_) * state_slot_bytes_; }

  // While profiling, ends the work encoded since the previous section in its
  // own command buffer, waits for it, and books its GPU time as `name`; the
  // caller continues with a fresh encoder. A no-op otherwise.
  void section(__strong id<MTLComputeCommandEncoder>& enc, const char* name, std::optional<double> traffic_bytes) {
    if (profiler_ == nullptr) return;
    end_encoding(enc);
    [active_cb_ commit];
    [active_cb_ waitUntilCompleted];
    LK_CHECK([active_cb_ status] == MTLCommandBufferStatusCompleted,
             "metal: command buffer failed: " + ns_error([active_cb_ error]));
    profiler_->add(name, [active_cb_ GPUEndTime] - [active_cb_ GPUStartTime], traffic_bytes);
    active_cb_ = [queue_ commandBuffer];
    enc = [active_cb_ computeCommandEncoder];
  }

  // Layer l over the pass's n rows (h_ holds their norm), at positions
  // [start, start + n); its residual leaves norm `next` of x_ in h_.
  // After a layer's cache write, the last of n rows' query (q_width wide in
  // q) and residual go on alone, as row 0.
  void carry_last_row(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q, int q_width, int n) {
    const size_t last = static_cast<size_t>(n - 1);
    encode_copy(enc, q, q, q_width, last * static_cast<size_t>(q_width) * sizeof(float), 0);
    encode_copy(enc, x_, x_, c_.hidden_size, last * static_cast<size_t>(c_.hidden_size) * sizeof(float), 0);
  }

  // Which rows of a pass a layer carries past its keys and values: all of
  // them, only the last (the final layer of a pass whose logits are wanted
  // for its last row alone), or none (the final layer of an earlier chunk).
  enum class Rows { All, Last, None };

  void encode_layer(__strong id<MTLComputeCommandEncoder>& enc, size_t l, int n, int start, const BufRef* next,
                    Rows rows = Rows::All) {
    const bool profiling = profiler_ != nullptr;
    const int64_t hidden = c_.hidden_size;
    const GpuLayer& G = layers_[l];
    const DecoderLayer& L = l < w_->layers.size() ? w_->layers[l] : w_->mtp->layer;
    const int layer = static_cast<int>(l);
    // The residual kernel adds the sublayer output (normalized first with
    // sandwich norms) and applies the next norm in one pass.
    auto residual_bytes = [&] { return profiling ? traffic::rows(hidden, n, 4) + 8.0 * hidden : 0.0; };
    bool attn_added_to_x = false;
    if (G.linear) {
      encode_gdn_projections(enc, G, n);
      section(enc, "qkv", profiling ? traffic::linear_projections(L, n) : 0.0);
      // A verify pass records its conv inputs, then its recurrence's
      // inputs, for accept (each copy read and written once).
      const int channels = c_.linear_channels(), gates = n * c_.linear_v_heads;
      const VerifyRecord* record = verifying_ ? &records_[l] : nullptr;
      if (record != nullptr) encode_copy(enc, mixed_, record->raw, n * channels);
      encode_gdn_conv(enc, G, n, start);
      section(enc, "rope_kv",
              profiling ? traffic::linear_conv(c_, n) + (record ? traffic::rows(channels, n, 2) : 0.0) : 0.0);
      if (record != nullptr) {
        encode_copy(enc, mixed_, record->rows, n * channels);
        encode_copy(enc, lin_b_, record->beta, gates);
        encode_copy(enc, lin_a_, record->decay, gates);
      }
      encode_gdn_recurrence(enc, G, n, start);
      section(enc, profiling && profiler_->separate_recurrence ? "gdn_recurrence" : "attention",
              profiling ? traffic::linear_recurrence(c_, n) +
                              (record ? traffic::rows(channels, n, 2) + traffic::rows(c_.linear_v_heads, n, 4) : 0.0)
                        : 0.0);
      attn_added_to_x = (n == 1 && !c_.sandwich_norms);
      encode_gdn_out(enc, G, n, attn_added_to_x);
      section(enc, "o_proj", profiling ? traffic::linear_out(c_, L, n) : 0.0);
    } else if (c_.mla()) {
      encode_latent_qkv(enc, G, n);
      section(enc, "qkv", profiling ? traffic::latent_qkv(c_, L, n) : 0.0);
      encode_latent_rope(enc, G, n, start);
      section(enc, "rope_kv", profiling ? traffic::rows(c_.latent_width(), n, 2 * c_.num_heads + 3) : 0.0);
      if (rows == Rows::None) return;
      if (rows == Rows::Last && n > 1) {
        carry_last_row(enc, latent_q_, c_.num_heads * c_.latent_width(), n);
        start += n - 1;
        n = 1;
      }
      encode_latent_attention(enc, G, n, start);
      section(enc, "attention", profiling ? traffic::attention(c_, layer, start, n) : 0.0);
      attn_added_to_x = (n == 1 && !c_.sandwich_norms);
      encode_latent_out(enc, G, n, attn_added_to_x);
      section(enc, "o_proj", profiling ? traffic::latent_out(L, n) : 0.0);
    } else {
      encode_qkv(enc, G, n);
      section(enc, "qkv",
              profiling ? traffic::linear(L.q_proj, n) + (G.own_kv ? traffic::linear(L.k_proj, n) : 0.0) +
                              (G.own_kv && !G.k_eq_v ? traffic::linear(L.v_proj, n) : 0.0) +
                              (c_.attn_gate_proj ? traffic::linear(L.attn_gate, n) : 0.0)
                        : 0.0);
      if (paged_ && batched_ && active_batch_steps_ != nullptr) {
        for (int i = 0; i < n; ++i) {
          const int lane = (*active_batch_steps_)[static_cast<size_t>(i)].sequence;
          const SequenceState& st = sequence_state_[static_cast<size_t>(lane)];
          paged_->select_sequence(static_cast<size_t>(lane));
          encode_paged_batch_row_rope(enc, G, i, st.position, st.rope_offset, layer);
        }
        paged_->select_sequence(static_cast<size_t>(current_));
      } else {
        encode_rope(enc, G, n, start, false, layer);
      }
      // q in and out, k and v in, and k and v written to the cache.
      section(enc, "rope_kv",
              profiling ? traffic::rows(G.head_dim, n, 2 * c_.num_heads + (G.own_kv ? 2 * G.kv_heads : 0)) +
                              (G.own_kv ? kv_bytes() / 4.0 * traffic::rows(G.head_dim, n, 2 * G.kv_heads) : 0.0)
                        : 0.0);
      if (rows == Rows::None) return;
      if (rows == Rows::Last && n > 1) {
        const int q_width = c_.num_heads * G.head_dim;
        carry_last_row(enc, q_, q_width, n);
        if (c_.attn_output_gate) encode_copy(enc, out_gate_, out_gate_, q_width, (n - 1) * q_width * sizeof(float), 0);
        start += n - 1;
        n = 1;
      }
      const char* attention_section = "attention";
      if (paged_ && batched_ && active_batch_steps_ != nullptr) {
        const int window = G.sliding ? c_.sliding_window : max_context_;
        const size_t q_row_bytes = static_cast<size_t>(c_.num_heads) * static_cast<size_t>(G.head_dim) * sizeof(float);
        for (int i = 0; i < n; ++i) {
          const int lane = (*active_batch_steps_)[static_cast<size_t>(i)].sequence;
          const SequenceState& st = sequence_state_[static_cast<size_t>(lane)];
          paged_->select_sequence(static_cast<size_t>(lane));
          attention_section = paged_->attend(
              enc, q_, attn_, paged_slots_.at(layer), c_.num_heads, 1, st.position, window, c_.attn_scale,
              c_.attn_logit_softcapping, G.sinks.buffer, G.sinks.offset, c_.attention_sinks,
              nil, 0, nil, static_cast<size_t>(i) * q_row_bytes, static_cast<size_t>(i) * q_row_bytes);
        }
        paged_->select_sequence(static_cast<size_t>(current_));
      } else if (paged_) {
        const int window = G.sliding ? c_.sliding_window : max_context_;
        const bool blocks = plan_.reach > 0 && c_.image_blocks_apply(G.sliding);
        if (tuning_.paged_flash_prefill && n >= tuning_.attn_mm_min_rows && uses_flash_prefill(G) &&
            paged_->bind_fp16_flash(enc, paged_slots_.at(layer), std::max(0, start - window + 1))) {
          encode_attention_flash(enc, G, n, start, window, blocks, true);
          ++paged_flash_dispatches_;
        } else {
          MetalPagedKv::NextEncoder next = nil;
          if (profiling && profiler_->separate_paged_attention) {
            auto* current = &enc;
            next = ^id<MTLComputeCommandEncoder>(const char* name) {
              section(*current, name, std::nullopt);
              return *current;
            };
          }
          attention_section = paged_->attend(
              enc, q_, attn_, paged_slots_.at(layer), c_.num_heads, n, start, window, c_.attn_scale,
              c_.attn_logit_softcapping, G.sinks.buffer, G.sinks.offset, c_.attention_sinks,
              blocks ? last_key_ : nil, blocks ? sizeof(int32_t) * (start - plan_.base) : 0, next);
        }
      } else {
        encode_attention(enc, G, n, start);
      }
      section(enc, attention_section, profiling && paged_kv_bits(kv_mode_) <= 0
                                    ? std::optional{traffic::attention(c_, layer, start, n, kv_bytes())} : std::nullopt);
      const int gated = n * c_.num_heads * G.head_dim;
      if (c_.attn_output_gate) encode_mul_sigmoid(enc, attn_, out_gate_, 1, gated);
      if (n == 1 && !c_.sandwich_norms && !c_.o_bias) {
        attn_added_to_x = true;
        encode_qmv(enc, G.o, attn_, 0, x_, 0, /*add_dst=*/true);
      } else {
        encode_qmm(enc, G.o, attn_, n, r_);
        if (c_.o_bias) {
          [enc setComputePipelineState:pipeline("add_bias_rows")];
          bind(enc, r_, 0, 0);
          bind(enc, G.o_bias, 1);
          const int count = n * c_.hidden_size;
          bytes(enc, BiasParams{c_.hidden_size, count}, 2);
          encode_elementwise(enc, count);
        }
      }
      section(enc, "o_proj",
              profiling ? traffic::linear(L.o_proj, n) + (c_.attn_output_gate ? traffic::rows(gated, 1, 3) : 0.0)
                        : 0.0);
    }
    if (attn_added_to_x) {
      encode_rms_norm(enc, x_, G.mlp_norm, h_, n);
    } else {
      encode_residual_norm(enc, G.attn_post_norm, &G.mlp_norm, n);
    }
    section(enc, "residual_norm", residual_bytes());
    const bool fuse_mlp_add = !G.moe && c_.per_layer_input == 0 &&
                              (plan_.empty() || l >= active_.layer_rows.size()) &&
                              n == 1 && !c_.sandwich_norms && G.scalar == 1.0f;
    if (G.moe && c_.experts_beside_mlp) {
      // Gemma 4: r_ = mlp_post_norm_1(mlp(h_)) + expert_post_norm(experts(expert_norm(x))),
      // routed on rms(x) * router_input_scale.
      encode_mlp(enc, G, n);
      section(enc, "mlp",
              profiling ? traffic::linear(L.gate_proj, n) + traffic::linear(L.up_proj, n) +
                              traffic::linear(L.down_proj, n) + traffic::rows(G.inter, n, 1)
                        : 0.0);
      encode_rms_norm(enc, r_, G.mlp_post_norm_1, r_, n);
      encode_rms_norm(enc, x_, G.router_input_scale, router_in_, n);
      encode_rms_norm(enc, x_, G.expert_norm, h_, n);
      section(enc, "norm", profiling ? traffic::rows(c_.hidden_size, n, 6) + 12.0 * c_.hidden_size : 0.0);
      encode_router(enc, G, n, router_in_);
      section(enc, "router", profiling ? traffic::linear(L.router, n) + traffic::rows(c_.num_experts, n, 1) : 0.0);
      const double expert_bytes = profiling ? expert_traffic(L, n) : 0.0;
      encode_experts(enc, G, l, n, h_, moe_out_);
      section(enc, "experts", expert_bytes);
      encode_add_normed(enc, r_, moe_out_, G.expert_post_norm, n);
      section(enc, "norm", profiling ? traffic::rows(c_.hidden_size, n, 3) + 4.0 * c_.hidden_size : 0.0);
    } else if (G.moe) {
      encode_router(enc, G, n, h_);
      section(enc, "router", profiling ? traffic::linear(L.router, n) + traffic::rows(c_.num_experts, n, 1) : 0.0);
      // While profiling the router has finished here, so its choices are readable.
      const double expert_bytes = profiling ? expert_traffic(L, n) : 0.0;
      encode_experts(enc, G, l, n, h_, r_);
      section(enc, "experts", expert_bytes);
    } else {
      encode_mlp(enc, G, n, fuse_mlp_add);
      section(enc, "mlp",
              profiling ? traffic::linear(L.gate_proj, n) + traffic::linear(L.up_proj, n) +
                              traffic::linear(L.down_proj, n) + traffic::rows(G.inter, n, 1)
                        : 0.0);
    }
    if (c_.per_layer_input > 0) {
      // x += post_ff_norm(mlp); x += norm(per-layer input); x *= scalar.
      encode_residual_norm(enc, G.mlp_post_norm, nullptr, n);
      section(enc, "residual_norm", residual_bytes());
      encode_per_layer_gate(enc, G, layer, n);
      section(enc, "per_layer_input",
              profiling ? traffic::linear(L.per_layer_gate, n) + traffic::linear(L.per_layer_proj, n) +
                              traffic::rows(c_.per_layer_input, n, 2)
                        : 0.0);
      encode_residual_norm(enc, G.pl_norm, next, n, G.scalar);
    } else if (!plan_.empty() && l < active_.layer_rows.size()) {
      // Deepstack: x += mlp, then this layer's rows onto the image tokens,
      // then the next layer's norm.
      encode_residual_norm(enc, G.mlp_post_norm, nullptr, n, G.scalar);
      [enc setComputePipelineState:pipeline("add_rows_at")];
      bind(enc, layer_rows_, sizeof(float) * l * active_.rows.size(), 0);
      bind(enc, inject_index_, sizeof(int32_t) * static_cast<size_t>(start - plan_.base), 1);
      bind(enc, x_, 0, 2);
      bytes(enc, ReplaceParams{c_.hidden_size, n}, 3);
      [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(c_.hidden_size), static_cast<NSUInteger>(n), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      encode_rms_norm(enc, x_, *next, h_, n);
    } else if (fuse_mlp_add) {
      if (next != nullptr) encode_rms_norm(enc, x_, *next, h_, n);
    } else {
      encode_residual_norm(enc, G.mlp_post_norm, next, n, G.scalar);
    }
    section(enc, "residual_norm", residual_bytes());
  }

  void prefetch_rolling_layer(size_t l) {
    if (rolling_slots_ == 0 || l < pinned_layers_ || l >= w_->layers.size()) return;
    const size_t s = (l - pinned_layers_) % rolling_slots_;
    if (rolling_loaded_layer_[s] == static_cast<int>(l)) return;
    if (rolling_pending_[s].has_value() && rolling_pending_[s]->tag == static_cast<int>(l)) return;
    if (rolling_pending_[s].has_value()) {
      weight_io_->wait(*rolling_pending_[s]);
      rolling_pending_[s].reset();
    }
    if (rolling_reader_cb_[s] != nil) {
      wait(rolling_reader_cb_[s]);
      rolling_reader_cb_[s] = nil;
    }
    rolling_loaded_layer_[s] = -1;
    rolling_pending_[s] = weight_io_->submit_async(unpinned_layer_slices_[l], rolling_bufs_[s], static_cast<int>(l));
    ++rolling_layer_loads_;
  }

  void begin_rolling_layer(__strong id<MTLComputeCommandEncoder>& enc, size_t l, size_t pass_limit_layers) {
    if (rolling_slots_ == 0) return;
    if (l < pinned_layers_) {
      if (l + 1 == pinned_layers_ && pinned_layers_ < pass_limit_layers) {
        // Flush pinned prefix to the GPU so it runs in parallel with loading the first unpinned layer.
        prefetch_rolling_layer(pinned_layers_);
        end_encoding(enc);
        id<MTLCommandBuffer> pinned_cb = active_cb_;
        [pinned_cb commit];
        active_cb_ = [queue_ commandBuffer];
        enc = [active_cb_ computeCommandEncoder];
      }
      return;
    }
    const size_t s = (l - pinned_layers_) % rolling_slots_;
    if (rolling_loaded_layer_[s] != static_cast<int>(l)) {
      if (!(rolling_pending_[s].has_value() && rolling_pending_[s]->tag == static_cast<int>(l))) {
        prefetch_rolling_layer(l);
      }
      weight_io_->wait(*rolling_pending_[s]);
      rolling_pending_[s].reset();
      rolling_loaded_layer_[s] = static_cast<int>(l);
    }
    if (rolling_slots_ == 2 && l + 1 < pass_limit_layers) {
      prefetch_rolling_layer(l + 1);
    }
  }

  void end_rolling_layer(__strong id<MTLComputeCommandEncoder>& enc, size_t l, size_t pass_limit_layers) {
    if (rolling_slots_ == 0 || l < pinned_layers_) return;
    const size_t s = (l - pinned_layers_) % rolling_slots_;
    if (l + 1 < pass_limit_layers) {
      end_encoding(enc);
      id<MTLCommandBuffer> cb = active_cb_;
      [cb commit];
      rolling_reader_cb_[s] = cb;
      active_cb_ = [queue_ commandBuffer];
      enc = [active_cb_ computeCommandEncoder];
    } else {
      rolling_tail_slot_ = static_cast<int>(s);
    }
  }

  // Encodes n tokens at positions [start, start + n) whose ids are at
  // tokens + tokens_offset. When `last`, also the final projection and argmax.
  void encode_forward(__strong id<MTLComputeCommandEncoder>& enc, id<MTLBuffer> tokens, size_t tokens_offset, int n,
                      int start, bool last, int history_index) {
    const bool profiling = profiler_ != nullptr;
    const int64_t hidden = c_.hidden_size;
    rolling_tail_slot_ = -1;
    encode_embed_rows(enc, embed_, tokens, tokens_offset, x_, c_.hidden_size, n, c_.embed_scale);
    if (c_.embed_norm) encode_rms_norm(enc, x_, unit_norm_, x_, n);
    if (!plan_.empty()) {  // injected rows (image features) replace the scaled embeddings
      [enc setComputePipelineState:pipeline("replace_rows")];
      bind(enc, inject_rows_, 0, 0);
      bind(enc, inject_index_, sizeof(int32_t) * static_cast<size_t>(start - plan_.base), 1);
      bind(enc, x_, 0, 2);
      bytes(enc, ReplaceParams{c_.hidden_size, n}, 3);
      [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(c_.hidden_size), static_cast<NSUInteger>(n), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    section(enc, "embed", profiling ? traffic::embed(w_->embed, n) : 0.0);
    if (c_.per_layer_input > 0) {
      // During an image prefill the lookup reads the pad-substituted tokens,
      // laid out like the prompt.
      encode_per_layer_inputs(enc, plan_.empty() ? tokens : per_layer_tokens_, tokens_offset, n);
      const int64_t width = static_cast<int64_t>(c_.num_layers) * c_.per_layer_input;
      section(enc, "per_layer_input",
              profiling ? traffic::linear(w_->per_layer_model_proj, n) + traffic::embed(w_->embed_per_layer, n) +
                              traffic::rows(width, n, 2)
                        : 0.0);
    }
    encode_rms_norm(enc, x_, layers_[0].attn_norm, h_, n);
    section(enc, "norm", profiling ? traffic::rows(hidden, n, 2) + 4.0 * hidden : 0.0);

    const size_t decoder_layers = static_cast<size_t>(c_.num_layers);
    auto next_norm = [&](size_t l) { return l + 1 < decoder_layers ? &layers_[l + 1].attn_norm : &final_norm_; };
    // KV-shared trailing layers write no cache: a plain pass skips them
    // without logits and runs them on its last row with (shared_suffix()).
    const size_t full =
        verifying_ || mtp_on_ || batched_ ? decoder_layers : static_cast<size_t>(c_.shared_suffix());
    const size_t pass_limit_layers = (full < decoder_layers && !last) ? full : decoder_layers;
    if (rolling_slots_ > 0 && pinned_layers_ == 0 && pass_limit_layers > 0) {
      prefetch_rolling_layer(0);
    }
    // A plain pass wants its final layer's keys and values for every row but
    // its output for the last row only, and only in the last chunk (as MLX's
    // lazy graph computes it); attention layers (standard or latent) that own
    // their cache.
    const GpuLayer& final_layer = layers_[decoder_layers - 1];
    const bool tail = full == decoder_layers && !verifying_ && !mtp_on_ && !batched_ && n > 1 && plan_.empty() &&
                      c_.per_layer_input == 0 && !final_layer.linear && (c_.mla() || final_layer.own_kv);
    for (size_t l = 0; l < full; ++l) {
      begin_rolling_layer(enc, l, pass_limit_layers);
      if (tail && l + 1 == full) {
        encode_layer(enc, l, n, start, next_norm(l), last ? Rows::Last : Rows::None);
        end_rolling_layer(enc, l, pass_limit_layers);
        if (!last) return;
        n = 1;
      } else {
        encode_layer(enc, l, n, start, next_norm(l));
        end_rolling_layer(enc, l, pass_limit_layers);
      }
    }
    if (full < decoder_layers) {
      if (!last) return;
      if (n > 1) {  // the last row of x, of its normed copy and of the per-layer inputs into row 0
        const size_t row = static_cast<size_t>(n - 1) * c_.hidden_size * sizeof(float);
        encode_copy(enc, x_, x_, c_.hidden_size, row, 0);
        encode_copy(enc, h_, h_, c_.hidden_size, row, 0);
        if (c_.per_layer_input > 0) {
          const int width = c_.num_layers * c_.per_layer_input;
          encode_copy(enc, per_layer_, per_layer_, width, static_cast<size_t>(n - 1) * width * sizeof(float), 0);
        }
      }
      for (size_t l = full; l < decoder_layers; ++l) {
        begin_rolling_layer(enc, l, pass_limit_layers);
        encode_layer(enc, l, 1, start + n - 1, next_norm(l));
        end_rolling_layer(enc, l, pass_limit_layers);
      }
      n = 1;
    }
    if (mtp_on_) encode_mtp_follow(enc, tokens, tokens_offset, n, start);
    if (!last) return;
    const size_t last_row = static_cast<size_t>(n - 1) * c_.hidden_size * sizeof(float);
    encode_qmv(enc, lm_head_, h_, last_row, logits_, 0);
    if (c_.final_logit_softcapping > 0.0f) {
      [enc setComputePipelineState:pipeline("softcap")];
      bind(enc, logits_, 0, 0);
      bytes(enc, c_.final_logit_softcapping, 1);
      bytes(enc, ElementwiseParams{c_.vocab_size}, 2);
      encode_elementwise(enc, c_.vocab_size);
    }
    section(enc, "lm_head", profiling ? traffic::linear(w_->lm_head, 1) : 0.0);
    id<MTLComputePipelineState> pick = pipeline(sampling_.greedy() ? "argmax_vocab" : "sample_vocab");
    [enc setComputePipelineState:pick];
    bind(enc, logits_, 0, 0);
    bind(enc, token_, 0, 1);
    bind(enc, history_, 0, 2);
    if (sampling_.greedy()) {
      bytes(enc, ArgmaxParams{c_.vocab_size, history_index}, 3);
    } else {
      bytes(enc, sample_params(sampling_, c_.vocab_size, history_index), 3);
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(1024, [pick maxTotalThreadsPerThreadgroup] / 32 * 32), 1, 1)];
    section(enc, "sample", profiling ? 4.0 * c_.vocab_size : 0.0);
  }

  void publish_paged_pass(std::span<const int32_t> tokens) {
    const size_t written = 1 - state_buffer(position_);
    paged_->publish(tokens);
    position_ += static_cast<int>(tokens.size());
    parity_ = static_cast<int>((written + static_cast<size_t>(position_)) % 2);
  }

  struct RecurrentBank {
    id<MTLBuffer> conv, delta;
  };

  struct HybridPrefix {
    std::vector<int32_t> tokens;
    PagedKvCache::Sequence kv;
    std::vector<RecurrentBank> banks;
  };

  std::vector<int32_t> sample_batch(__strong id<MTLComputeCommandEncoder>& enc, const std::vector<BatchStep>& steps) {
    const int n = static_cast<int>(steps.size());
    const size_t vocab_bytes = static_cast<size_t>(c_.vocab_size) * sizeof(float);
    const size_t history_bytes = static_cast<size_t>(max_context_) * sizeof(int32_t);
    for (int i = 0; i < n; ++i) {
      const BatchStep& step = steps[static_cast<size_t>(i)];
      const bool greedy = step.sampling.greedy();
      id<MTLComputePipelineState> pick = pipeline(greedy ? "argmax_vocab" : "sample_vocab");
      [enc setComputePipelineState:pick];
      bind(enc, batch_logits_, static_cast<size_t>(i) * vocab_bytes, 0);
      bind(enc, batch_out_, static_cast<size_t>(i) * sizeof(int32_t), 1);
      bind(enc, batch_history_, static_cast<size_t>(i) * history_bytes, 2);
      if (greedy) {
        bytes(enc, ArgmaxParams{c_.vocab_size, step.step}, 3);
      } else {
        bytes(enc, sample_params(step.sampling, c_.vocab_size, step.step), 3);
      }
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(1024, [pick maxTotalThreadsPerThreadgroup] / 32 * 32),
                                            1, 1)];
    }
    section(enc, "sample", profiler_ != nullptr ? 4.0 * c_.vocab_size * n : 0.0);
    end_encoding(enc);
    id<MTLCommandBuffer> cb = active_cb_;
    [cb commit];
    wait(cb);
    const int32_t* out = static_cast<const int32_t*>([batch_out_ contents]);
    return std::vector<int32_t>(out, out + n);
  }

  void discard_paged_prefix() {
    hybrid_prefix_.reset();
    paged_->reuse_prefix({});
  }

  void transfer_recurrent_banks(size_t bank, std::vector<RecurrentBank>& saved, bool capture) {
    // A multi-slot recurrent buffer contains every sequence. Copy only this
    // slot into or out of the reusable checkpoint.
    if (sequences_ > 1) {
      id<MTLCommandBuffer> cb = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      auto transfer = [&](id<MTLBuffer> live, id<MTLBuffer> snapshot, size_t offset, size_t bytes) {
        const int count = static_cast<int>(bytes / sizeof(float));
        if (capture) encode_copy(enc, live, snapshot, count, offset, 0);
        else encode_copy(enc, snapshot, live, count, 0, offset);
      };
      size_t i = 0;
      for (const auto& layer : layers_) {
        if (!layer.linear) continue;
        transfer(layer.conv_history[bank], saved[i].conv, history_offset(), history_slot_bytes_);
        transfer(layer.delta_state[bank], saved[i].delta, state_offset(), state_slot_bytes_);
        ++i;
      }
      end_encoding(enc);
      [cb commit];
      wait(cb);
      return;
    }
    size_t i = 0;
    for (auto& layer : layers_) {
      if (!layer.linear) continue;
      std::swap(layer.conv_history[bank], saved[i].conv);
      std::swap(layer.delta_state[bank], saved[i].delta);
      ++i;
    }
  }

  std::vector<std::byte> capture_recurrent_bytes(std::vector<std::span<const std::byte>>& spans) const {
    spans.clear();
    if (!c_.has_linear()) return {};
    size_t total_bytes = 0;
    size_t num_banks = 0;
    for (int l = 0; l < c_.num_layers; ++l) {
      if (!c_.is_linear(l)) continue;
      if (history_slot_bytes_ > 0) {
        total_bytes += history_slot_bytes_;
        ++num_banks;
      }
      total_bytes += state_slot_bytes_;
      ++num_banks;
    }
    if (total_bytes == 0) return {};
    id<MTLBuffer> staging = allocate_metal_buffer(device_, total_bytes, MTLResourceStorageModeShared);
    LK_CHECK(staging != nil, "metal: recurrent snapshot staging allocation failed");
    const size_t bank = state_buffer(position_);
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    size_t off = 0;
    for (int l = 0; l < c_.num_layers; ++l) {
      const GpuLayer& G = layers_[static_cast<size_t>(l)];
      if (!G.linear) continue;
      if (history_slot_bytes_ > 0) {
        [blit copyFromBuffer:G.conv_history[bank]
                sourceOffset:history_offset()
                    toBuffer:staging
           destinationOffset:off
                        size:history_slot_bytes_];
        off += history_slot_bytes_;
      }
      [blit copyFromBuffer:G.delta_state[bank]
              sourceOffset:state_offset()
                  toBuffer:staging
         destinationOffset:off
                      size:state_slot_bytes_];
      off += state_slot_bytes_;
    }
    [blit endEncoding];
    [cb commit];
    const_cast<DecoderMetal*>(this)->wait(cb);

    std::vector<std::byte> out(total_bytes);
    std::memcpy(out.data(), [staging contents], total_bytes);
    spans.reserve(num_banks);
    off = 0;
    for (int l = 0; l < c_.num_layers; ++l) {
      if (!c_.is_linear(l)) continue;
      if (history_slot_bytes_ > 0) {
        spans.emplace_back(out.data() + off, history_slot_bytes_);
        off += history_slot_bytes_;
      }
      spans.emplace_back(out.data() + off, state_slot_bytes_);
      off += state_slot_bytes_;
    }
    return out;
  }

  void upload_recurrent_spans(size_t target_position, std::span<const std::span<const std::byte>> banks) {
    if (!c_.has_linear()) {
      LK_CHECK(banks.empty(), "metal: dense model takes no recurrent banks");
      return;
    }
    size_t total_bytes = 0;
    for (const auto& b : banks) total_bytes += b.size();
    if (total_bytes == 0) return;
    id<MTLBuffer> staging = allocate_metal_buffer(device_, total_bytes, MTLResourceStorageModeShared);
    LK_CHECK(staging != nil, "metal: recurrent restore staging allocation failed");
    auto* dst = static_cast<std::byte*>([staging contents]);
    size_t off = 0;
    for (const auto& b : banks) {
      if (!b.empty()) std::memcpy(dst + off, b.data(), b.size());
      off += b.size();
    }
    const size_t bank = target_position % 2;  // parity_ is set to 0 at restore
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    off = 0;
    size_t idx = 0;
    for (int l = 0; l < c_.num_layers; ++l) {
      const GpuLayer& G = layers_[static_cast<size_t>(l)];
      if (!G.linear) continue;
      if (history_slot_bytes_ > 0) {
        LK_CHECK(idx < banks.size() && banks[idx].size() == history_slot_bytes_, "metal: conv bank size mismatch");
        [blit copyFromBuffer:staging
                sourceOffset:off
                    toBuffer:G.conv_history[bank]
           destinationOffset:history_offset()
                        size:history_slot_bytes_];
        off += history_slot_bytes_;
        ++idx;
      }
      LK_CHECK(idx < banks.size() && banks[idx].size() == state_slot_bytes_, "metal: delta bank size mismatch");
      [blit copyFromBuffer:staging
              sourceOffset:off
                  toBuffer:G.delta_state[bank]
         destinationOffset:state_offset()
                      size:state_slot_bytes_];
      off += state_slot_bytes_;
      ++idx;
    }
    LK_CHECK(idx == banks.size(), "metal: unexpected recurrent bank count");
    [blit endEncoding];
    [cb commit];
    wait(cb);
  }

  void run_paged_prefill(std::span<const int32_t> tokens) {
    size_t begin = 0;
    size_t packed_pages = 0;
    const bool hybrid_prompt = retain_hybrid_prefix_ && position_ == 0 && active_.empty();
    std::vector<RecurrentBank> spares;
    std::optional<HybridPrefix> checkpoint;
    if (position_ == 0) {
      if (hybrid_prompt && hybrid_prefix_) {
        const auto& prefix = hybrid_prefix_->tokens;
        spares = std::move(hybrid_prefix_->banks);
        if (prefix.size() < tokens.size() && std::equal(prefix.begin(), prefix.end(), tokens.begin())) {
          begin = prefix.size();
          paged_->restore_checkpoint(std::move(hybrid_prefix_->kv));
          transfer_recurrent_banks(state_buffer(static_cast<int>(begin)), spares, false);
        }
        hybrid_prefix_.reset();
      } else {
        begin = paged_->reuse_prefix(tokens.first(tokens.size() - 1));
      }
      position_ = static_cast<int>(begin);
      reused_prefix_tokens_ = position_;
    }
    for (; begin < tokens.size();) {
      @autoreleasepool {
        const size_t limit = paged_->prefill_limit(position_, std::min<size_t>(chunk_, tokens.size() - begin));
        const size_t count = plan_.pass_length(static_cast<int>(begin), static_cast<int>(limit));
        const auto part = tokens.subspan(begin, count);
        if (hybrid_prompt && begin > 0 && begin + count == tokens.size()) {
          if (spares.empty()) {
            for (const auto& layer : layers_) {
              if (layer.linear) spares.push_back({private_buffer(history_slot_bytes_), private_buffer(state_slot_bytes_)});
            }
          }
          checkpoint.emplace(HybridPrefix{{tokens.begin(), tokens.begin() + begin}, paged_->fork_committed(),
                                          std::move(spares)});
        }
        paged_->prepare(position_, count);
        active_cb_ = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [active_cb_ computeCommandEncoder];
        const EncodingScope encoding{enc};
        encode_forward(enc, prompt_, begin * sizeof(int32_t), static_cast<int>(count), position_,
                       begin + count == tokens.size(), 0);
        end_encoding(enc);
        id<MTLCommandBuffer> cb = active_cb_;
        [cb commit];
        wait(cb);
        packed_pages = paged_->quantized_pages();
        publish_paged_pass(part);
        if (checkpoint) {
          // A paged pass writes the opposite bank. Once published, detach
          // its untouched input bank and leave independent scratch for decode.
          transfer_recurrent_banks(1 - state_buffer(position_), checkpoint->banks, true);
          hybrid_prefix_ = std::move(checkpoint);
        }
        begin += count;
        if (prefill_observer_) prefill_observer_(position_);
      }
    }
    last_prefill_packed_pages_ = packed_pages;
  }

  void run_prefill(const int32_t* tokens, int n) {
    LK_CHECK(n > 0, "prefill requires at least one token");
    validate_tokens(tokens, n);
    LK_CHECK(!mtp_on_ || injection_.empty(), "the MTP head does not take image features yet");
    auto plan = plan_injection(injection_, position_, n, c_.hidden_size, chunk_, c_.injection_rules(rope_offset_));
    LK_CHECK(plan.rope_offset <= std::numeric_limits<int>::max() - max_context_,
             "M-RoPE continuation exceeds integer range");
    if (paged_ && verify_n_ > 0) accept(verify_n_);
    verify_n_ = 0;
    active_ = std::exchange(injection_, {});
    plan_ = std::move(plan);
    PrefillInjectionScope scope{active_, plan_, position_, rope_offset_};
    if (!plan_.rope.empty()) std::memcpy([rope_pos_ contents], plan_.rope.data(), sizeof(int32_t) * plan_.rope.size());
    if (!plan_.empty()) {
      if (c_.per_layer_input > 0) {
        // Image positions look up the pad token's per-layer embedding.
        LK_CHECK(c_.pad_token_id >= 0 && c_.pad_token_id < embed_per_layer_.rows, "metal: pad token out of range");
        int32_t* lookup = static_cast<int32_t*>([per_layer_tokens_ contents]);
        for (int i = 0; i < n; ++i) lookup[i] = plan_.row[static_cast<size_t>(i)] >= 0 ? c_.pad_token_id : tokens[i];
      }
      std::memcpy([inject_index_ contents], plan_.row.data(), sizeof(int32_t) * static_cast<size_t>(n));
      std::memcpy([last_key_ contents], plan_.last_key.data(), sizeof(int32_t) * static_cast<size_t>(n));
      const size_t image_bytes = sizeof(float) * active_.rows.size();
      inject_rows_ = shared_buffer(image_bytes);
      std::memcpy([inject_rows_ contents], active_.rows.data(), image_bytes);
      if (!active_.layer_rows.empty()) {  // every deepstack layer's rows, one after another
        layer_rows_ = shared_buffer(sizeof(float) * active_.rows.size() * active_.layer_rows.size());
        float* at = static_cast<float*>([layer_rows_ contents]);
        for (const std::vector<float>& layer : active_.layer_rows) at = std::copy(layer.begin(), layer.end(), at);
      }
    }
    std::memcpy([prompt_ contents], tokens, sizeof(int32_t) * static_cast<size_t>(n));
    if (paged_) {
      if (!active_.empty()) {
        hybrid_prefix_.reset();
        paged_->isolate();
      }
      run_paged_prefill({tokens, static_cast<size_t>(n)});
      return;
    }
    const int pass_limit = weight_streaming_active()
                               ? 1
                               : (tuning_.prefill_passes_per_buffer > 0 ? tuning_.prefill_passes_per_buffer : n);
    for (int begin = 0; begin < n;) {
      @autoreleasepool {
        active_cb_ = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [active_cb_ computeCommandEncoder];
        const EncodingScope encoding{enc};
        for (int pass = 0; pass < pass_limit && begin < n; ++pass) {
          // Preserve image blocks and final logits across command-buffer boundaries.
          const int count = plan_.pass_length(begin, std::min(chunk_, n - begin));
          encode_forward(enc, prompt_, sizeof(int32_t) * static_cast<size_t>(begin), count, position_ + begin,
                         begin + count == n, 0);
          begin += count;
        }
        end_encoding(enc);
        id<MTLCommandBuffer> cb = active_cb_;
        [cb commit];
        wait(cb);
      }
      if (prefill_observer_) prefill_observer_(position_ + begin);
    }
    position_ += n;
  }

  id<MTLCommandBuffer> encode_decode_step(int pos, int history_index) {
    active_cb_ = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [active_cb_ computeCommandEncoder];
    const EncodingScope encoding{enc};
    encode_forward(enc, token_, 0, 1, pos, true, history_index);
    end_encoding(enc);
    if (rolling_tail_slot_ >= 0) {
      rolling_reader_cb_[static_cast<size_t>(rolling_tail_slot_)] = active_cb_;
      rolling_tail_slot_ = -1;
    }
    pending_.push_back(active_cb_);
    return active_cb_;
  }

  void wait(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    pending_.erase(std::remove(pending_.begin(), pending_.end(), cb), pending_.end());
    LK_CHECK([cb status] == MTLCommandBufferStatusCompleted, "metal: command buffer failed: " + ns_error([cb error]));
  }

  void drain() {
    active_cb_ = nil;
    std::vector<id<MTLCommandBuffer>> pending;
    pending.swap(pending_);
    for (id<MTLCommandBuffer> cb : pending) [cb waitUntilCompleted];
  }

  std::shared_ptr<DecoderWeights> w_;
  const DecoderConfig& c_;
  std::vector<int32_t> eos_token_ids_ = c_.eos_token_ids;
  int max_context_;
  // Sequences (select_sequence): the selected one, and every one's position
  // and RoPE offset while another is selected.
  struct SequenceState {
    int position = 0;
    int rope_offset = 0;
    int parity = 0;  // parity_
  };
  int sequences_ = 1;
  int current_ = 0;
  std::vector<SequenceState> sequence_state_;
  bool batched_ = false;  // decode_batch's pass: rows are sequences (batch_rows_)
  int batch_keys_ = 0;    // and the most keys any of its rows attends to
  const std::vector<BatchStep>* active_batch_steps_ = nullptr;
  size_t history_slot_bytes_ = 0, state_slot_bytes_ = 0;  // a sequence's share of each Gated DeltaNet buffer
  id<MTLBuffer> batch_tokens_ = nil, batch_rows_ = nil, batch_logits_ = nil, batch_out_ = nil, batch_history_ = nil;
  int chunk_;
  bool kv_f16_;  // standard attention's keys and values stored as FP16
  std::string kv_mode_;
  bool prefill_f32_inputs_;
  std::optional<size_t> max_resident_weight_bytes_;
  int weight_prefetch_distance_ = 1;
  std::string expert_pack_path_;
  bool build_expert_pack_ = false;
  uint64_t ssd_reserve_bytes_ = 40ull * 1024ull * 1024ull * 1024ull;
  size_t total_matrix_bytes_ = 0;
  std::unique_ptr<MetalWeightIO> weight_io_;
  // Mode 1: Sparse MoE ExpertCache streaming.
  bool moe_streaming_ = false;
  bool moe_row_pack_active_ = false;
  bool moe_slots_cacheline_disjoint_ = true;
  size_t moe_pinned_backbone_bytes_ = 0;
  size_t moe_slot_bytes_est_ = 0;
  size_t moe_min_slots_ = 0;
  size_t moe_max_slots_ = 0;
  size_t moe_row_packed_bytes_ = 0;
  size_t moe_row_stride_ = 0;
  std::unique_ptr<ExpertCache> moe_cache_;
  id<MTLBuffer> moe_cache_buf_ = nil;
  id<MTLBuffer> streamed_chosen_ = nil;
  id<MTLBuffer> warm_chosen_ = nil;
  id<MTLBuffer> miss_chosen_ = nil;
  std::array<id<MTLBuffer>, 2> moe_row_staging_ = {nil, nil};
  std::array<id<MTLBuffer>, 3> wave_chosen_ = {nil, nil, nil};
  std::array<id<MTLBuffer>, 3> wave_order_ = {nil, nil, nil};
  std::array<id<MTLBuffer>, 3> wave_tiles_ = {nil, nil, nil};
  std::array<id<MTLBuffer>, 3> wave_tile_count_ = {nil, nil, nil};
  std::array<size_t, 12> moe_part_bytes_{};
  std::array<size_t, 12> moe_region_offsets_{};
  std::array<size_t, 9> moe_row_bank_offsets_{};
  std::vector<std::vector<std::array<FileSlice, 9>>> moe_expert_slices_;
  std::vector<std::vector<FileSlice>> moe_expert_row_slices_;
  std::vector<std::array<std::vector<float>, 3>> moe_expert_out_biases_;
  uint64_t moe_expert_hits_ = 0, moe_expert_misses_ = 0, moe_wave_prefill_waves_ = 0;
  // Mode 2: Dense / hybrid rolling layer window.
  size_t pinned_layers_ = 0, rolling_slots_ = 0;
  std::array<id<MTLBuffer>, 2> rolling_bufs_ = {nil, nil};
  std::array<int, 2> rolling_loaded_layer_ = {-1, -1};
  std::array<id<MTLCommandBuffer>, 2> rolling_reader_cb_ = {nil, nil};
  std::array<std::optional<MetalWeightIO::PendingLoad>, 2> rolling_pending_;
  std::vector<std::vector<FileSlice>> unpinned_layer_slices_;
  int rolling_tail_slot_ = -1;
  uint64_t rolling_layer_loads_ = 0;
  std::vector<size_t> paged_slots_;
  std::optional<MetalPagedKv> paged_;
  struct PagedSlotInfo {
    int reused = 0;
    size_t packed = 0;
    PromptInjection pending;
  };
  std::vector<PagedSlotInfo> paged_slot_info_;
  bool retain_hybrid_prefix_ = false;
  std::optional<HybridPrefix> hybrid_prefix_;
  mutable std::vector<std::byte> recurrent_snapshot_;
  size_t paged_flash_dispatches_ = 0;
  int position_ = 0;

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> library_ = nil;
  const Tuning tuning_;  // dispatch thresholds (LoadOptions::tuning)
  MetalDeviceProfile profile_;
  bool has_msl_bfloat_ = false;
  int gpu_cores_ = 8;   // profile_.gpu_cores, for sizing decode attention
  std::map<std::string, id<MTLComputePipelineState>> pipelines_;

  GpuLinear embed_, lm_head_, embed_per_layer_, per_layer_model_proj_;
  bool tied_ = false;
  BufRef final_norm_, placeholder_, inv_freq_local_buf_, inv_freq_global_buf_, per_layer_proj_norm_;
  BufRef unit_norm_;  // weights for a scale-free hidden_size norm, with embed_norm
  int max_head_dim_ = 0, max_kv_width_ = 0, max_inter_ = 0;  // the largest over layers
  InferenceVector<float> inv_freq_local_, inv_freq_global_, placeholder_data_, unit_norm_data_;
  std::vector<GpuLayer> layers_;
  size_t device_weight_bytes_ = 0;

  id<MTLBuffer> x_ = nil, h_ = nil, r_ = nil, split_k_scratch_ = nil, q_ = nil, kt_ = nil, vt_ = nil, attn_ = nil, gate_ = nil, up_ = nil;
  id<MTLBuffer> gate16_ = nil;  // qmm_glu_hxh's output [chunk, widest] in half
  id<MTLBuffer> h16_ = nil;     // h_ in half for a dense model's prefill projections (prefill_input)
  id<MTLBuffer> part_o_ = nil, part_ml_ = nil;
  id<MTLBuffer> attn_scores_ = nil;  // [heads, rows, keys] for encode_attention_mm, grown on demand
  size_t attn_scores_bytes_ = 0;
  // Mixture of experts: router logits [chunk, E], each token's experts and
  // weights [chunk, K], and each slot's expert activations and outputs.
  id<MTLBuffer> route_ = nil, chosen_ = nil, expert_weights_ = nil, expert_hidden_ = nil, expert_out_ = nil;
  id<MTLBuffer> moe_order_ = nil, moe_tiles_ = nil, moe_tile_count_ = nil;
  // head_tiles' pair order and tiles for latent attention's per-head matrices.
  id<MTLBuffer> head_order_ = nil, head_tiles_ = nil, head_tile_count_ = nil;
  // Host copies of expert stacks, alive until the arena has copied them.
  std::deque<std::vector<uint8_t>> staged_;
  std::vector<std::pair<GpuExperts*, std::array<size_t, 3>>> expert_fix_;
  std::vector<std::pair<BufRef*, size_t>> dense_fix_;
  id<MTLBuffer> shared_out_ = nil;  // GLM's shared expert output [chunk, hidden]
  id<MTLBuffer> router_in_ = nil, moe_out_ = nil;  // Gemma 4: the router's input and the experts' output
  // Gemma 4's per-layer inputs [chunk, layers * P], their two parts, and one
  // layer's gate [chunk, P].
  id<MTLBuffer> per_layer_ = nil, per_layer_lookup_ = nil, per_layer_proj_ = nil, per_layer_gate_ = nil;
  id<MTLBuffer> logits_ = nil, token_ = nil, history_ = nil, prompt_ = nil;
  // The prefill in progress's injection and plan; its rows, and per prompt
  // token the row index and last key (shared, written before each prefill).
  PromptInjection active_;
  InjectionPlan plan_;
  id<MTLBuffer> inject_rows_ = nil, inject_index_ = nil, last_key_ = nil;
  id<MTLBuffer> layer_rows_ = nil;  // deepstack rows [layers, injected rows, hidden]
  // M-RoPE: the prefill's positions [n, 3] (shared, written before each
  // prefill), each frequency's axis, and how far RoPE positions run ahead
  // of KV positions until reset().
  id<MTLBuffer> rope_pos_ = nil, rope_axes_ = nil;
  int rope_offset_ = 0;
  id<MTLBuffer> per_layer_tokens_ = nil;  // the prompt with image tokens replaced by the pad token
  // Multi-head latent attention: absorbed queries and latent outputs [chunk,
  // heads, latent width], the query latent [chunk, q_lora_rank], and each
  // (token, head) pair's head.
  id<MTLBuffer> latent_q_ = nil, latent_out_ = nil, q_latent_ = nil, head_index_ = nil;
  // Gated DeltaNet: the [q | k | v] channels, z and the recurrence's outputs
  // [chunk, Hv * dv], b (then beta) and a (then the decay) [chunk, Hv], and
  // Qwen3-Next's grouped projections.
  id<MTLBuffer> mixed_ = nil, lin_z_ = nil, lin_out_ = nil, lin_b_ = nil, lin_a_ = nil, grouped_ = nil, grouped_ba_ = nil;
  // Gated attention: q_proj's [query | gate] rows and the gates; the shared
  // expert's gate logits [chunk].
  id<MTLBuffer> q_gate_ = nil, out_gate_ = nil, shared_scale_ = nil;
  std::vector<id<MTLCommandBuffer>> pending_;
  // The command buffer encode_forward is appending to (sections replace it
  // while profiling).
  id<MTLCommandBuffer> active_cb_ = nil;
  // How the final step picks a token; greedy outside generate().
  SamplingParams sampling_;
  // Speculative decoding. Each Gated DeltaNet pair holds position p's conv
  // history and state in buffer (p + parity_) % 2; verify and accept set the
  // parity so that the buffers a verify pass wrote hold the current
  // position's.
  int parity_ = 0;
  bool verifying_ = false;  // encode_forward is encoding a verify pass
  int verify_start_ = 0, verify_n_ = 0, verify_capacity_ = 0;
  size_t verify_read_ = 0;  // the buffer of each pair the last verify read
  id<MTLBuffer> verify_logits_ = nil;  // [verify capacity, vocab]
  // Per Gated DeltaNet layer, the last verify's conv inputs and its
  // recurrence's rows [capacity, channels], betas and decays [capacity, Hv].
  struct VerifyRecord {
    id<MTLBuffer> raw = nil, rows = nil, beta = nil, decay = nil;
  };
  std::vector<VerifyRecord> records_;
  // Multi-token prediction (DecoderWeights::mtp): the head's layer is
  // layers_[c_.num_layers] when it runs here, and mtp_refused_ says why it
  // does not otherwise. mtp_h_ [chunk + 1, hidden] holds the hidden state
  // each of a pass's head rows starts from: row 0 the one the previous pass
  // left pending, rows 1 to n the pass's own final-normed rows. mtp_e_
  // [chunk, hidden] holds token embeddings, mtp_in_ [chunk, 2 * hidden] the
  // head's inputs, and mtp_logits_ a draft block's logits.
  bool mtp_on_ = false;
  std::string mtp_refused_;
  GpuLinear mtp_fc_;
  BufRef mtp_embedding_norm_, mtp_hidden_norm_, mtp_final_norm_;
  id<MTLBuffer> mtp_h_ = nil, mtp_e_ = nil, mtp_in_ = nil, mtp_logits_ = nil;
  int mtp_logits_rows_ = 0;
};

}  // namespace

bool metal_available() {
  @autoreleasepool {
    return MTLCreateSystemDefaultDevice() != nil;
  }
}

std::string metal_device_name() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device ? std::string([[device name] UTF8String]) : std::string();
  }
}

std::unique_ptr<Model> make_decoder_metal(std::shared_ptr<DecoderWeights> weights, const LoadOptions& options) {
  return std::make_unique<DecoderMetal>(std::move(weights), options);
}

std::array<std::unique_ptr<Model>, 2> make_matched_metal_decoders(
    std::shared_ptr<DecoderWeights> weights, const std::array<LoadOptions, 2>& options, size_t& shared_weight_bytes) {
  UploadedWeightRegions shared;
  std::array<std::unique_ptr<Model>, 2> models;
  for (size_t i = 0; i < models.size(); ++i)
    models[i] = std::make_unique<DecoderMetal>(weights, options[i], &shared);
  shared_weight_bytes = shared.allocation_bytes;
  return models;
}

std::vector<int32_t> metal_sample_rows(const std::vector<float>& logits, int vocab, const SamplingParams& params,
                                       int first_step, int steps) {
  validate_sampling(params);
  LK_CHECK(vocab > 0 && !logits.empty() && logits.size() % static_cast<size_t>(vocab) == 0,
           "metal sample: logits are not whole rows");
  LK_CHECK(first_step >= 0 && steps > 0, "metal sample: bad step range");
  std::vector<int32_t> out;
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    LK_CHECK(device != nil, "metal: no Metal device");
    id<MTLLibrary> library = compile_kernels(device);
    const bool greedy = params.greedy();
    NSError* error = nil;
    id<MTLFunction> function = [library newFunctionWithName:greedy ? @"argmax_vocab" : @"sample_vocab"];
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:function error:&error];
    LK_CHECK(pso != nil, "metal: sampling pipeline: " + ns_error(error));
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLBuffer> rows = [device newBufferWithBytes:logits.data()
                                             length:logits.size() * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> token = [device newBufferWithLength:sizeof(int32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> history = [device newBufferWithLength:sizeof(int32_t) * static_cast<size_t>(first_step + steps)
                                                options:MTLResourceStorageModeShared];
    const NSUInteger threads = std::min<NSUInteger>(1024, [pso maxTotalThreadsPerThreadgroup] / 32 * 32);
    const size_t row_count = logits.size() / static_cast<size_t>(vocab);
    for (size_t row = 0; row < row_count; ++row) {
      for (int step = first_step; step < first_step + steps; ++step) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:rows offset:row * static_cast<size_t>(vocab) * sizeof(float) atIndex:0];
        [enc setBuffer:token offset:0 atIndex:1];
        [enc setBuffer:history offset:0 atIndex:2];
        if (greedy) {
          const ArgmaxParams p{vocab, step};
          [enc setBytes:&p length:sizeof(p) atIndex:3];
        } else {
          const SampleParams p = sample_params(params, vocab, step);
          [enc setBytes:&p length:sizeof(p) atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        end_encoding(enc);
        [cb commit];
        [cb waitUntilCompleted];
        LK_CHECK([cb status] == MTLCommandBufferStatusCompleted, "metal: command buffer failed: " + ns_error([cb error]));
        out.push_back(static_cast<const int32_t*>([history contents])[step]);
      }
    }
  }
  return out;
}

}  // namespace lokahi
