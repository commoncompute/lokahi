#import <Foundation/Foundation.h>

#include "metal/metal_paged_kv.h"

#include <algorithm>
#include <cstring>
#include <cmath>

#include "common.h"
#include "governor.h"
#include "metal/metal_common.h"
#include "turboquant.h"
#include "turboquant_attention_source.h"

namespace lokahi {
namespace {

struct PageAttention {
  uint32_t heads, kv_heads, width, query_pos;
  uint32_t first_key, keys, row_stride, layer_offset;
  uint32_t window, initialize, has_sinks;
  float scale, cap;
  uint32_t mixed, value_alias, bits, key_bytes, head_bytes, has_last_key;
  uint64_t center_offset, value_correction_offset;
};

struct PagedQuery { uint32_t width, bits; };

struct AttentionPage {
  uint64_t address;
  uint32_t first, tokens, compressed, padding;
};
static_assert(sizeof(AttentionPage) == 24);

struct SplitAttention {
  PageAttention attention;
  uint32_t first_page, page_end, pages_per_split, splits;
  uint32_t half_stride, half_offset, packed_stride, packed_offset;
  uint32_t packed_page_end, value_vectors;
  uint32_t matrix_begin, matrix_count, rows;
};

struct PackPage {
  uint32_t width, bits, half_stride, half_offset;
  uint32_t packed_stride, packed_offset, key_bytes, head_bytes, values_per_head, tokens;
  uint64_t center_offset, seed, first_token, value_correction_offset;
};

void bind(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buffer, size_t offset, size_t index) {
  [enc setBuffer:buffer offset:offset atIndex:index];
}

template <typename T>
void bytes(id<MTLComputeCommandEncoder> enc, const T& value, size_t index) {
  [enc setBytes:&value length:sizeof(value) atIndex:index];
}

}  // namespace

MetalPagedKv::MetalPagedKv(id<MTLDevice> device, id<MTLCommandQueue> queue, std::span<const PagedKvLayer> layers,
                           PagedKvOptions options, bool retain_prefix, bool matrix_attention, bool channel_words,
                           bool paired_heads, bool paired_prefill, size_t sequences, bool isolate_lanes)
    : parked_(sequences > 1 ? sequences : 0), device_(device), queue_(queue), cache_(layers, options), seq_(cache_.lookup({})),
      retain_prefix_(retain_prefix), isolate_lanes_(isolate_lanes),
      layers_(layers.begin(), layers.end()), scalar_bits_(options.scalar_bits), channel_keys_(options.channel_keys),
      paired_decode_(paired_heads), paired_prefill_(paired_prefill), cache_seed_(options.seed) {
  if (isolate_lanes_) seq_.isolate();
  LK_CHECK([device hasUnifiedMemory], "metal: paged KV requires unified memory");
  MTLCompileOptions* compile = [MTLCompileOptions new];
  compile.languageVersion = MTLLanguageVersion3_0;
  NSError* error = nil;
  NSString* source = @(kTurboQuantAttentionSource);
  bool wide_packed = false;
  for (size_t i = 0; i < layers.size(); ++i) {
    LK_CHECK(cache_.layer_packed_offset(i) <= UINT32_MAX && cache_.layer_packed_token_stride(i) <= UINT32_MAX,
             "metal: compressed KV layer address exceeds shader layout");
    if (layers[i].width == 512 && cache_.layer_codec(i)) wide_packed = true;
  }
  if (channel_keys_) {
    if (options.correct_page_values) {
      source = [@"#define LOKAHI_VALUE_CORRECTION 1\n" stringByAppendingString:source];
    }
    LK_CHECK(!matrix_attention, "experimental channel keys use scalar grouped-query attention");
    source = [@"#define LOKAHI_CHANNEL_KEYS 1\n" stringByAppendingString:source];
    if (channel_words)
      source = [@"#define LOKAHI_CHANNEL_WORDS 1\n" stringByAppendingString:source];
  }
  if (wide_packed) source = [@"#define LOKAHI_PACKED_HEAD_WIDTH 512\n" stringByAppendingString:source];
  if (matrix_attention && scalar_bits_ >= 2 && scalar_bits_ <= 3)
    source = [@"#define LOKAHI_PAGED_MATRIX 1\n" stringByAppendingString:source];
  if ((paired_heads || paired_prefill) && (scalar_bits_ == 2 || scalar_bits_ == 3))
    source = [@"#define LOKAHI_PAIRED_HEADS 1\n" stringByAppendingString:source];
  library_ = [device newLibraryWithSource:source options:compile error:&error];
  LK_CHECK(library_ != nil, "metal: paged attention compilation failed: " + ns_error(error));
  id<MTLLibrary> pack_library = library_;
  if (channel_keys_ && options.correct_page_values) {
    // Page sealing needs precise FP16 rounding. Compile the scalar and
    // word-read split kernels with the same math mode for bitwise parity.
    MTLCompileOptions* safe_compile = [MTLCompileOptions new];
    safe_compile.languageVersion = MTLLanguageVersion3_0;
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (@available(macOS 15.0, *)) safe_compile.mathMode = MTLMathModeSafe;
    else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      safe_compile.fastMathEnabled = false;
#pragma clang diagnostic pop
    }
    pack_library = [device newLibraryWithSource:source options:safe_compile error:&error];
    LK_CHECK(pack_library != nil, "metal: safe-math paged pack compilation failed: " + ns_error(error));
  }
  id<MTLLibrary> fp16_library = library_;
  if (channel_keys_) {
    // Hot pages still carry plain FP16. Use exactly the paged-FP16 shader
    // and compile options, including for the first queries before any seal.
    MTLCompileOptions* fp16_options = [MTLCompileOptions new];
    fp16_options.languageVersion = MTLLanguageVersion3_0;
    fp16_library = [device newLibraryWithSource:@(kTurboQuantAttentionSource) options:fp16_options error:&error];
    LK_CHECK(fp16_library != nil, "metal: FP16 attention compilation failed: " + ns_error(error));
  }
  raw_ = pipeline(@"paged_fp16_attention", fp16_library);
  finish_ = pipeline(@"paged_attention_finish", fp16_library);
  if (@available(macOS 13.0, *)) {
    if ([device argumentBuffersSupport] == MTLArgumentBuffersTier2) {
      split_ = pipeline(@"paged_attention_split", pack_library);
      if (channel_keys_ && channel_words && (scalar_bits_ == 2 || scalar_bits_ == 3))
        channel_word_split_ = pipeline(scalar_bits_ == 2 ? @"paged_channel_words_2" : @"paged_channel_words_3",
                                       pack_library);
      combine_ = pipeline(@"paged_attention_combine");
      fp16_split_ = channel_keys_ ? pipeline(@"paged_attention_split", fp16_library) : split_;
      fp16_combine_ = channel_keys_ ? pipeline(@"paged_attention_combine", fp16_library) : combine_;
      fp16_fast_[0] = pipeline(@"paged_fp16_fast_d2", fp16_library);
      fp16_fast_[1] = pipeline(@"paged_fp16_fast_d4", fp16_library);
      fp16_fast_[2] = pipeline(@"paged_fp16_fast_d8", fp16_library);
      fp16_fast_[3] = pipeline(@"paged_fp16_fast_d16", fp16_library);
    }
  }
  if (scalar_bits_) {
    if (options.center_keys) page_mean_ = pipeline(@"paged_key_mean", pack_library);
    pack_ = pipeline(@"paged_turboquant_pack", pack_library);
    if (options.correct_page_values) page_value_mean_ = pipeline(@"paged_value_mean", pack_library);
    pack_error_ = reserve(nil, sizeof(uint32_t), MTLResourceStorageModeShared);
    packed_ = pipeline(@"paged_turboquant_attention");
    prepare_query_ = pipeline(@"paged_turboquant_query");
    finish_mixed_ = pipeline(@"paged_turboquant_finish");
    if (wide_packed) {
      for (id<MTLComputePipelineState> state : {pack_, prepare_query_, finish_mixed_, page_mean_, page_value_mean_, combine_}) {
        LK_CHECK(state == nil || [state maxTotalThreadsPerThreadgroup] >= 512,
                 "metal: packed 512-wide heads require 512 threads per group for this kernel");
      }
    }
    for (size_t l = 0; l < layers.size(); ++l) {
      if (layers[l].source >= 0) {
        codec_tables_.push_back(codec_tables_[static_cast<size_t>(layers[l].source)]);
        continue;
      }
      const auto* codec = cache_.layer_codec(l);
      if (!codec) {
        codec_tables_.push_back(nil);
        continue;
      }
      const size_t width = layers[l].width;
      if (!channel_keys_ && split_ != nil && width <= 256 && scalar_bits_ <= 3 && packed_splits_[width / 128] == nil) {
        const std::string name = "paged_attention_split_tq" + std::to_string(scalar_bits_) +
                                 "_d" + std::to_string(width / 32);
        packed_splits_[width / 128] = pipeline(@(name.c_str()));
        if (matrix_attention) {
          const auto matrix = "paged_cold_matrix_" + std::to_string(width) + "_" + std::to_string(scalar_bits_);
          matrix_splits_[width / 128] = pipeline(@(matrix.c_str()));
        }
      }
      if ((paired_heads || paired_prefill) && scalar_bits_ <= 3 && split_ != nil && (width <= 256 || (channel_keys_ && width == 512)) &&
          paired_splits_[width / 128] == nil) {
        const auto name = "paged_cold_pair_" + std::to_string(width) + "_" + std::to_string(scalar_bits_);
        paired_splits_[width / 128] = pipeline(@(name.c_str()));
        if (paired_prefill) {
          paired_prefill_splits_[width / 128] = (pack_library == library_) ? paired_splits_[width / 128]
                                                                           : pipeline(@(name.c_str()), pack_library);
        }
        if (channel_keys_ && width <= 256 && quad_splits_[width / 128] == nil) {
          const auto quad_name = "paged_cold_quad_" + std::to_string(width) + "_" + std::to_string(scalar_bits_);
          quad_splits_[width / 128] = pipeline(@(quad_name.c_str()));
        }
      }
      if (!channel_keys_) {
        const size_t count = codec->metal_table_floats();
        id<MTLBuffer> table = allocate_metal_buffer(device_, count * sizeof(float), MTLResourceStorageModeShared);
        LK_CHECK(table != nil, "metal: cannot allocate TurboQuant tables");
        codec->write_metal_table({static_cast<float*>([table contents]), count});
        codec_tables_.push_back(table);
        continue;
      }
      InferenceVector<float> data;
      for (const auto table : {codec->centroids(), codec->rotation_signs()}) {
        data.insert(data.end(), table.begin(), table.end());
      }
      // The exact dyadic squared cutoffs fit the 60-fraction-bit encoding.
      const auto centers = codec->centroids();
      for (size_t i = 1; i < centers.size(); ++i) {
        const double cut = (centers[i-1] + centers[i]) * 0.5;
        const double scaled = std::ldexp(static_cast<double>(width) * cut * cut, 60);
        LK_CHECK(scaled >= 0 && scaled < 0x1p64 && scaled == std::floor(scaled), "unrepresentable value cutoff");
        const uint64_t word = static_cast<uint64_t>(scaled);
        const size_t offset = data.size();
        data.resize(offset + 2);
        std::memcpy(data.data() + offset, &word, sizeof(word));
      }
      if (options.correct_page_values) {
        for (double center : codec->centroids()) data.push_back(static_cast<float>(center - static_cast<float>(center)));
        const double inverse_width = 1.0 / std::sqrt(static_cast<double>(width));
        data.push_back(static_cast<float>(inverse_width));
        data.push_back(static_cast<float>(inverse_width - data.back()));
      }
      id<MTLBuffer> buffer = allocate_metal_buffer(device_, data.size() * sizeof(float), MTLResourceStorageModeShared);
      LK_CHECK(buffer != nil, "metal: cannot upload TurboQuant tables");
      std::memcpy([buffer contents], data.data(), data.size() * sizeof(float));
      codec_tables_.push_back(buffer);
    }
  }
}

id<MTLComputePipelineState> MetalPagedKv::pipeline(NSString* name, id<MTLLibrary> library) const {
  NSError* error = nil;
  id<MTLFunction> function = [(library != nil ? library : library_) newFunctionWithName:name];
  LK_CHECK(function != nil, std::string("metal: missing paged kernel ") + [name UTF8String]);
  id<MTLComputePipelineState> state = [device_ newComputePipelineStateWithFunction:function error:&error];
  LK_CHECK(state != nil, "metal: paged pipeline failed: " + ns_error(error));
  return state;
}

id<MTLBuffer> MetalPagedKv::reserve(id<MTLBuffer> buffer, size_t length, MTLResourceOptions options) const {
  if (buffer != nil && [buffer length] >= length) return buffer;
  buffer = allocate_metal_buffer(device_, length, options);
  LK_CHECK(buffer != nil, "metal: paged KV allocation failed");
  return buffer;
}

void MetalPagedKv::select_sequence(size_t target) {
  if (target == current_) return;
  LK_CHECK(target < parked_.size() && seq_.staged() == 0, "metal: invalid paged sequence switch");
  auto& next = parked_[target];
  if (!next) {
    next.emplace(ParkedSequence{cache_.lookup({}), {}, {}, std::nullopt, nil, nil, std::nullopt, 0, 0});
    if (isolate_lanes_) next->sequence.isolate();
  }
  parked_[current_].emplace(ParkedSequence{std::move(seq_), std::move(pages_), std::move(attention_resources_),
                                           mapped_packed_pages_, page_table_, scratch_, scratch_start_, partial_, rows_});
  seq_ = std::move(next->sequence);
  pages_ = std::move(next->pages);
  attention_resources_ = std::move(next->resources);
  mapped_packed_pages_ = next->packed_pages;
  page_table_ = next->table;
  scratch_ = next->scratch;
  scratch_start_ = next->scratch_start;
  partial_ = next->partial;
  rows_ = next->rows;
  next.reset();
  current_ = target;
  resource_encoder_ = nil;
}

void MetalPagedKv::reset() {
  resource_encoder_ = nil;
  auto empty = cache_.lookup({});
  if (isolate_lanes_) empty.isolate();
  seq_.accept(0);
  if (retain_prefix_ && !seq_.has_spilled_prefix() && seq_.shareable() && seq_.committed() > 0) retained_.emplace(std::move(seq_));
  seq_ = std::move(empty);
  scratch_start_.reset();
  mapped_packed_pages_.reset();
  pages_.clear();
  attention_resources_.clear();
}

size_t MetalPagedKv::spill_cold_prefix(std::shared_ptr<const KvSpillStore> store) {
  const size_t count = seq_.spill_cold_prefix(std::move(store));
  if (count) {
    pages_.clear();
    attention_resources_.clear();
    resource_encoder_ = nil;
    page_table_ = nil;
    mapped_packed_pages_.reset();
    scratch_start_.reset();
  }
  return count;
}

void MetalPagedKv::isolate() {
  retained_.reset();
  seq_.isolate();
}

size_t MetalPagedKv::reuse_prefix(std::span<const int32_t> tokens) {
  if (seq_.shareable() && retain_prefix_ && (retained_ || !parked_.empty())) {
    restore_checkpoint(cache_.lookup(tokens, retained_ ? &*retained_ : nullptr));
    retained_.reset();
  }
  return seq_.committed();
}

void MetalPagedKv::restore_checkpoint(PagedKvCache::Sequence sequence) {
  seq_ = std::move(sequence);
  pages_.clear();
  attention_resources_.clear();
  resource_encoder_ = nil;
  scratch_start_.reset();
  mapped_packed_pages_.reset();
}

void MetalPagedKv::rollback_append(size_t position, std::unique_ptr<PagedKvCache::Sequence> boundary) {
  seq_.rollback_append(position, std::move(boundary));
  pages_.clear();
  attention_resources_.clear();
  scratch_start_.reset();
  mapped_packed_pages_.reset();
  resource_encoder_ = nil;
}

void MetalPagedKv::prepare(size_t position, size_t rows) {
  LK_CHECK(!seq_.has_spilled_prefix(), "metal: restore the spilled KV prefix before preparing attention");
  LK_CHECK(position == seq_.committed() && seq_.staged() == 0, "metal: paged KV position mismatch");
  resource_encoder_ = nil;
  rows_ = rows;
  const size_t words = cache_.row_half_elements() * (rows + PagedKvCache::page_tokens - 1);
  const auto buffer = reserve(scratch_, words * sizeof(uint16_t), MTLResourceStorageModeShared);
  partial_ = seq_.partial_tokens();
  const size_t first = position - partial_;
  // The decoder writes only after the committed prefix. Accepted rows already
  // occupy their next pass's offsets until a page seals or the buffer grows.
  if (buffer != scratch_ || scratch_start_ != first) {
    seq_.copy_partial({static_cast<uint16_t*>([buffer contents]), words});
    scratch_ = buffer;
    scratch_start_ = first;
  }
  // Between a seal and a tier transition, every sealed page retains its
  // allocation. Only the trailing scratch entry varies on each decode pass.
  const size_t packed = seq_.packed_pages();
  if (pages_.size() != seq_.pages() || mapped_packed_pages_ != packed) {
    size_t first_changed = pages_.size();
    if (!mapped_packed_pages_) first_changed = 0;
    else if (*mapped_packed_pages_ < packed) first_changed = std::min(first_changed, 1 + *mapped_packed_pages_);
    mapped_packed_pages_.reset();  // A failed mapping must be retried, even after resize.
    map_sealed_pages(first_changed);
    mapped_packed_pages_ = packed;
  }
  if (@available(macOS 13.0, *)) {
    if (split_ != nil) {
      auto* table = static_cast<AttentionPage*>([page_table_ contents]);
      table[pages_.size()] = {[scratch_ gpuAddress], static_cast<uint32_t>(first),
                              static_cast<uint32_t>(partial_ + rows_), 0, 0};
      attention_resources_.back() = scratch_;
    }
  }
}

void MetalPagedKv::map_sealed_pages(size_t first_changed) {
  pages_.resize(seq_.pages());
  for (size_t i = first_changed; i < pages_.size(); ++i) {
    KvPageView view = page(i);
    if (view.bytes == pages_[i].page.bytes) continue;
    const auto lease = view.bytes;
    id<MTLBuffer> buffer = [device_ newBufferWithBytesNoCopy:const_cast<std::byte*>(lease.get())
          length:view.allocation_bytes options:MTLResourceStorageModeShared
          deallocator:^(void*, NSUInteger) { (void)lease.get(); }];
    LK_CHECK(buffer != nil, "metal: cannot map an aligned KV page");
    pages_[i] = {std::move(view), buffer};
  }
  if (@available(macOS 13.0, *)) {
    if (split_ != nil) {
      const size_t count = pages_.size() + 1;
      const size_t required = count * sizeof(AttentionPage);
      if ([page_table_ length] < required) {
        page_table_ = reserve(nil, std::max<size_t>(required, 2 * [page_table_ length]), MTLResourceStorageModeShared);
        first_changed = 0;
      }
      auto* table = static_cast<AttentionPage*>([page_table_ contents]);
      attention_resources_.resize(count);
      uint32_t first = first_changed ? table[first_changed - 1].first + table[first_changed - 1].tokens : 0;
      for (size_t i = first_changed; i < pages_.size(); ++i) {
        const auto& entry = pages_[i];
        const auto tokens = static_cast<uint32_t>(entry.page.tokens);
        table[i] = {[entry.buffer gpuAddress], first, tokens, entry.page.compressed ? 1u : 0u, 0};
        attention_resources_[i] = entry.buffer;
        first += tokens;
      }
    }
  }
}

std::span<const uint16_t> MetalPagedKv::completed_rows(size_t count) {
  resource_encoder_ = nil;
  LK_CHECK(count == rows_ && seq_.staged() == 0, "metal: paged KV staged row count mismatch");
  const size_t width = cache_.row_half_elements();
  const auto* values = static_cast<const uint16_t*>([scratch_ contents]) + partial_ * width;
  return {values, count * width};
}

void MetalPagedKv::stage(std::span<const int32_t> tokens) {
  const auto values = completed_rows(tokens.size());
  const size_t width = cache_.row_half_elements();
  try {
    for (size_t i = 0; i < tokens.size(); ++i) seq_.stage(tokens[i], values.subspan(i * width, width));
  } catch (...) {
    seq_.accept(0);
    throw;
  }
}

KvPagePacker MetalPagedKv::packer() {
  if (!scalar_bits_) return {};
  return [this](const KvPageView& source, std::span<std::byte> destination) {
    pack_page(source, destination);
  };
}

void MetalPagedKv::accept(size_t count) {
  seq_.accept(count, packer());
}

void MetalPagedKv::publish(std::span<const int32_t> tokens) {
  seq_.append(tokens, completed_rows(tokens.size()), packer());
}

void MetalPagedKv::publish_prefix(std::span<const int32_t> tokens) {
  resource_encoder_ = nil;
  LK_CHECK(tokens.size() <= rows_ && seq_.staged() == 0, "metal: paged KV prefix count mismatch");
  const size_t width = cache_.row_half_elements();
  const auto* values = static_cast<const uint16_t*>([scratch_ contents]) + partial_ * width;
  seq_.append(tokens, {values, tokens.size() * width}, packer());
}

void MetalPagedKv::pack_page(const KvPageView& source, std::span<std::byte> destination) {
  @autoreleasepool {
    constexpr auto options = MTLResourceStorageModeShared;
    // The radix transaction keeps both allocations alive through completion.
    id<MTLBuffer> input = [device_ newBufferWithBytesNoCopy:const_cast<std::byte*>(source.bytes.get())
          length:source.allocation_bytes options:options deallocator:nil];
    id<MTLBuffer> output = [device_ newBufferWithBytesNoCopy:destination.data()
          length:destination.size() options:options deallocator:nil];
    LK_CHECK(input != nil && output != nil, "metal: cannot map a TurboQuant pack page");
    auto* error = static_cast<uint32_t*>([pack_error_ contents]);
    *error = 0;
    id<MTLCommandBuffer> commands = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
    const EncodingScope encoding{enc};
    LK_CHECK(enc != nil, "metal: cannot encode a TurboQuant pack page");
    bind(enc, input, 0, 0);
    bind(enc, output, 0, 1);
    bind(enc, pack_error_, 0, 4);
    for (size_t l = 0; l < layers_.size(); ++l) {
      const auto& layer = layers_[l];
      if (layer.source >= 0) continue;
      const auto* codec = cache_.layer_codec(l);
      const size_t key_bytes = codec ? (channel_keys_ ? layer.width * (scalar_bits_ + 1) / 8 : codec->key_bytes()) : layer.width * sizeof(uint16_t);
      const size_t value_bytes = codec ? codec->value_bytes() : key_bytes;
      const size_t center = cache_.layer_center_offset(l);
      const bool packed_alias = layer.value_alias && center == 0;
      const PackPage params{static_cast<uint32_t>(layer.width), codec ? static_cast<uint32_t>(scalar_bits_) : 0u,
          static_cast<uint32_t>(cache_.row_half_elements()), static_cast<uint32_t>(cache_.layer_half_offset(l)),
          static_cast<uint32_t>(cache_.layer_packed_token_stride(l)), static_cast<uint32_t>(cache_.layer_packed_offset(l)),
          static_cast<uint32_t>(key_bytes),
          static_cast<uint32_t>(key_bytes + (packed_alias ? 0 : value_bytes)),
          layer.value_alias ? 1u : 2u, static_cast<uint32_t>(source.tokens), center, cache_seed_ ^ (l * 0x9e3779b97f4a7c15ULL), source.first_token, cache_.layer_value_correction_offset(l)};
      bind(enc, codec ? codec_tables_[l] : input, 0, 2);
      bytes(enc, params, 3);
      if (center) {
        [enc setComputePipelineState:page_mean_];
        [enc dispatchThreadgroups:MTLSizeMake(layer.heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(layer.width, 1, 1)];
      }
      [enc setComputePipelineState:pack_];
      [enc dispatchThreadgroups:MTLSizeMake(layer.heads, source.tokens, packed_alias ? 1 : 2)
          threadsPerThreadgroup:MTLSizeMake(layer.width, 1, 1)];
      if (params.value_correction_offset) {
        [enc setComputePipelineState:page_value_mean_];
        [enc dispatchThreadgroups:MTLSizeMake(layer.heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(layer.width, 1, 1)];
      }
    }
    end_encoding(enc);
    [commands commit];
    [commands waitUntilCompleted];
    LK_CHECK([commands status] == MTLCommandBufferStatusCompleted,
             "metal: TurboQuant packing failed: " + ns_error([commands error]));
    LK_CHECK(*error == 0, "metal: TurboQuant requires finite FP16 inputs");
  }
}

size_t MetalPagedKv::first_visible_page(size_t position) const {
  if (position < PagedKvCache::sink_tokens) return 0;
  return std::min(pages_.size(), 1 + (position - PagedKvCache::sink_tokens) / PagedKvCache::page_tokens);
}

void MetalPagedKv::declare_pages(id<MTLComputeCommandEncoder> enc, size_t first_page) {
  if (enc != resource_encoder_) {
    resource_encoder_ = enc;
    declared_first_page_ = attention_resources_.size();
  }
  if (first_page < declared_first_page_) {
    [enc useResources:attention_resources_.data() + first_page
                count:declared_first_page_ - first_page usage:MTLResourceUsageRead];
    declared_first_page_ = first_page;
  }
}

bool MetalPagedKv::bind_fp16_flash(id<MTLComputeCommandEncoder> enc, size_t layer, size_t first_key) {
  // flash_page_row in decoder_kernels.metal uses these two block lengths.
  static_assert(PagedKvCache::sink_tokens == 4 && PagedKvCache::page_tokens == 64);
  if (page_table_ == nil) return false;
  const size_t first_page = first_visible_page(first_key);
  if (seq_.packed_pages() && first_page <= seq_.packed_pages()) return false;
  const auto& kv = layers_.at(layer);
  const std::array<uint32_t, 4> layout{
      static_cast<uint32_t>(pages_.size()), static_cast<uint32_t>(cache_.row_half_elements()),
      static_cast<uint32_t>(cache_.layer_half_offset(layer)), static_cast<uint32_t>(kv.width * (kv.value_alias ? 1 : 2))};
  declare_pages(enc, first_page);
  bind(enc, page_table_, 0, 1);
  bytes(enc, layout, 8);
  return true;
}

const char* MetalPagedKv::attend(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> query, id<MTLBuffer> out,
                                 size_t layer, int heads, int rows, int start, int window, float scale, float soft_cap,
                                 id<MTLBuffer> sinks, size_t sink_offset, bool has_sinks,
                                 id<MTLBuffer> last_key, size_t last_key_offset, NextEncoder next,
                                 size_t query_offset, size_t out_offset) {
  const auto& layout = layers_.at(layer);
  const size_t queries = static_cast<size_t>(heads) * rows;
  const uint32_t width = static_cast<uint32_t>(layout.width);
  const size_t first_visible = static_cast<size_t>(std::max(0, start + 1 - window));
  const size_t first_page = first_visible_page(first_visible);
  const TurboQuant* codec = cache_.layer_codec(layer);
  const size_t packed = seq_.packed_pages();
  const bool mixed = codec && packed > 0 && first_page <= packed;
  const PagedQuery query_params{width, static_cast<uint32_t>(scalar_bits_)};
  if (mixed && !channel_keys_) {
    prepared_query_ = reserve(prepared_query_, queries * 2 * layout.width * sizeof(float),
                              MTLResourceStorageModePrivate);
    [enc setComputePipelineState:prepare_query_];
    bind(enc, query, query_offset, 0);
    bind(enc, codec_tables_[layer], 0, 1);
    bind(enc, prepared_query_, 0, 2);
    bytes(enc, query_params, 3);
    [enc dispatchThreadgroups:MTLSizeMake(queries, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    if (next) enc = next("packed_query");
  }
  const size_t center = cache_.layer_center_offset(layer);
  const bool packed_alias = layout.value_alias && center == 0;
  const uint32_t key_bytes = codec ? static_cast<uint32_t>(channel_keys_ ? layout.width * (scalar_bits_ + 1) / 8 : codec->key_bytes()) : 0u;
  PageAttention params{static_cast<uint32_t>(heads), static_cast<uint32_t>(layout.heads), width,
      static_cast<uint32_t>(start), 0, 0, 0, 0, static_cast<uint32_t>(window), 1,
      has_sinks ? 1u : 0u, scale, soft_cap, mixed ? 1u : 0u, layout.value_alias ? 1u : 0u, query_params.bits,
      key_bytes,
      codec ? static_cast<uint32_t>(key_bytes + (packed_alias ? 0 : codec->value_bytes())) : 0u,
      last_key != nil ? 1u : 0u, center, cache_.layer_value_correction_offset(layer)};
  if (mixed && params.value_correction_offset != 0) ++corrected_attention_calls_;
  if (split_ != nil) {
    // Fast register-resident, single-pass-capable FP16 paged attention.
    int fast_idx = -1;
    if (!mixed) {
      if (width == 64) fast_idx = 0;
      else if (width == 128) fast_idx = 1;
      else if (width == 256) fast_idx = 2;
      else if (width == 512) fast_idx = 3;
    }
    if (fast_idx >= 0 && fp16_fast_[static_cast<size_t>(fast_idx)] != nil) {
      constexpr size_t max_splits = 64;
      constexpr size_t partial_float_budget = 2 * 1024 * 1024;
      const size_t visible_pages = pages_.size() + 1 - first_page;
      size_t splits = 1;
      size_t pages_per_split = visible_pages;
      if (visible_pages > 1) {
        const size_t floats_per_split = queries * width;
        const size_t target = std::clamp(partial_float_budget / floats_per_split, size_t{1}, max_splits);
        pages_per_split = (visible_pages + target - 1) / target;
        splits = (visible_pages + pages_per_split - 1) / pages_per_split;
      }
      const SplitAttention split{params, static_cast<uint32_t>(first_page), static_cast<uint32_t>(pages_.size() + 1),
          static_cast<uint32_t>(pages_per_split), static_cast<uint32_t>(splits),
          static_cast<uint32_t>(cache_.row_half_elements()), static_cast<uint32_t>(cache_.layer_half_offset(layer)),
          static_cast<uint32_t>(cache_.layer_packed_token_stride(layer)), static_cast<uint32_t>(cache_.layer_packed_offset(layer)),
          0u, static_cast<uint32_t>(splits), 0u, 0u, static_cast<uint32_t>(rows)};
      declare_pages(enc, first_page);
      [enc setComputePipelineState:fp16_fast_[static_cast<size_t>(fast_idx)]];
      bind(enc, query, query_offset, 0);
      bind(enc, page_table_, 0, 1);
      if (splits == 1) {
        bind(enc, out, out_offset, 2);
        bind(enc, query, query_offset, 3);
      } else {
        sums_ = reserve(sums_, queries * splits * width * sizeof(float), MTLResourceStorageModePrivate);
        moments_ = reserve(moments_, queries * splits * 2 * sizeof(float), MTLResourceStorageModePrivate);
        bind(enc, sums_, 0, 2);
        bind(enc, moments_, 0, 3);
      }
      bind(enc, sinks, sink_offset, 4);
      bytes(enc, split, 5);
      bind(enc, last_key != nil ? last_key : query, last_key != nil ? last_key_offset : query_offset, 9);
      [enc dispatchThreadgroups:MTLSizeMake(heads, rows, splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      if (splits > 1) {
        [enc setComputePipelineState:fp16_combine_];
        bind(enc, sums_, 0, 0);
        bind(enc, moments_, 0, 1);
        bind(enc, out, out_offset, 2);
        bytes(enc, split, 3);
        bind(enc, query, query_offset, 5);
        [enc dispatchThreadgroups:MTLSizeMake(queries, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
      }
      return "attention";
    }
    // Bound partial buffers for wide multi-row prefill. Decode has room for
    // enough splits to keep the GPU occupied even for heads with few queries.
    constexpr size_t max_splits = 128;
    constexpr size_t partial_float_budget = 2 * 1024 * 1024;
    const size_t visible_pages = pages_.size() + 1 - first_page;
    const size_t floats_per_split = queries * width * (mixed ? 2 : 1);
    const size_t target = std::clamp(partial_float_budget / floats_per_split, size_t{1}, max_splits);
    const size_t pages_per_split = (visible_pages + target - 1) / target;
    const size_t splits = (visible_pages + pages_per_split - 1) / pages_per_split;
    const size_t partials = queries * splits;
    size_t value_vectors = splits;
    if (mixed) {
      // One extra vector for each distinct split crossing a precision boundary.
      const bool crosses_sink = first_page == 0 && pages_per_split > 1;
      const size_t tail = packed + 1 - first_page;
      const bool crosses_tail = tail % pages_per_split != 0;
      value_vectors += crosses_sink;
      value_vectors += crosses_tail && (!crosses_sink || tail >= pages_per_split);
    }
    sums_ = reserve(sums_, queries * value_vectors * width * sizeof(float), MTLResourceStorageModePrivate);
    moments_ = reserve(moments_, partials * 2 * sizeof(float), MTLResourceStorageModePrivate);
    // Keep mixed boundary splits on the scalar kernel. Pure packed splits
    // need only the ordinary value slot, in the rotated basis.
    const size_t group_queries = rows * (heads / layout.heads);
    size_t matrix_begin = 0, matrix_count = 0;
    // Each pair belongs to one query row and one KV head.
    const bool use_pairs = rows == 1 ? paired_decode_ : paired_prefill_;
    const bool aligned_packed = (cache_.layer_packed_token_stride(layer) % 4 == 0) &&
                                (cache_.layer_packed_offset(layer) % 4 == 0);
    const bool paired = mixed && width <= 512 && use_pairs && !last_key && (heads / layout.heads) % 2 == 0 &&
                        (!channel_keys_ || aligned_packed) && paired_splits_[width / 128] != nil;
    if (paired || (mixed && width <= 256 && group_queries >= 4 && matrix_splits_[width / 128] != nil)) {
      matrix_begin = first_page == 0 ? 1 : 0;
      const size_t end = (packed + 1 - first_page) / pages_per_split;
      if (end > matrix_begin) matrix_count = end - matrix_begin;
    }
    const SplitAttention split{params, static_cast<uint32_t>(first_page), static_cast<uint32_t>(pages_.size() + 1),
        static_cast<uint32_t>(pages_per_split), static_cast<uint32_t>(splits),
        static_cast<uint32_t>(cache_.row_half_elements()), static_cast<uint32_t>(cache_.layer_half_offset(layer)),
        static_cast<uint32_t>(cache_.layer_packed_token_stride(layer)), static_cast<uint32_t>(cache_.layer_packed_offset(layer)),
        mixed ? static_cast<uint32_t>(packed + 1) : 0u, static_cast<uint32_t>(value_vectors),
        static_cast<uint32_t>(matrix_begin), static_cast<uint32_t>(matrix_count), static_cast<uint32_t>(rows)};
    declare_pages(enc, first_page);
    id<MTLComputePipelineState> packed_split = mixed && width <= 256 ? packed_splits_[width / 128] : nil;
    if (mixed && rows == 1 && channel_word_split_ != nil &&
        (split.packed_stride % 4 == 0) && (split.packed_offset % 4 == 0)) {
      packed_split = channel_word_split_;
      ++channel_word_dispatches_;
    }
    const auto generic_split = mixed ? split_ : fp16_split_;
    [enc setComputePipelineState:packed_split != nil ? packed_split : generic_split];
    bind(enc, query, query_offset, 0);
    bind(enc, page_table_, 0, 1);
    bind(enc, sums_, 0, 2);
    bind(enc, moments_, 0, 3);
    bind(enc, sinks, sink_offset, 4);
    bytes(enc, split, 5);
    bind(enc, mixed ? codec_tables_[layer] : query, mixed ? 0 : query_offset, 7);
    bind(enc, mixed && !channel_keys_ ? prepared_query_ : query, mixed && !channel_keys_ ? 0 : query_offset, 8);
    bind(enc, last_key != nil ? last_key : query, last_key != nil ? last_key_offset : query_offset, 9);
    [enc dispatchThreadgroups:MTLSizeMake(heads, rows, splits - matrix_count) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (matrix_count) {
      const bool use_quad = rows == 1 && paired && channel_keys_ && aligned_packed && width <= 256 &&
                            pages_per_split <= 64 && (heads / layout.heads) % 4 == 0 &&
                            quad_splits_[width / 128] != nil;
      if (paired) ++paired_head_dispatches_;
      else if (rows == 1) ++matrix_single_;
      else ++matrix_multi_;
      id<MTLComputePipelineState> paired_pipe =
          (rows > 1 && paired_prefill_splits_[width / 128] != nil) ? paired_prefill_splits_[width / 128]
                                                                   : paired_splits_[width / 128];
      [enc setComputePipelineState:use_quad ? quad_splits_[width / 128]
                                            : (paired ? paired_pipe : matrix_splits_[width / 128])];
      const size_t groups = use_quad ? group_queries / 4 : (paired ? group_queries / 2 : (group_queries + 7) / 8);
      [enc dispatchThreadgroups:MTLSizeMake(layout.heads, groups, matrix_count)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    if (mixed && next) enc = next("packed_page_scan");
    [enc setComputePipelineState:mixed ? combine_ : fp16_combine_];
    bind(enc, sums_, 0, 0);
    bind(enc, moments_, 0, 1);
    bind(enc, out, out_offset, 2);
    bytes(enc, split, 3);
    bind(enc, mixed ? codec_tables_[layer] : query, mixed ? 0 : query_offset, 5);
    [enc dispatchThreadgroups:MTLSizeMake(queries, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    return mixed && next ? "packed_combine" : "attention";
  }

  sums_ = reserve(sums_, queries * width * sizeof(float), MTLResourceStorageModePrivate);
  moments_ = reserve(moments_, queries * 2 * sizeof(float), MTLResourceStorageModePrivate);
  if (mixed) rotated_sums_ = reserve(rotated_sums_, queries * width * sizeof(float), MTLResourceStorageModePrivate);
  auto accumulate = [&](id<MTLBuffer> buffer, size_t count, bool cold) {
    if (params.first_key + count > first_visible) {
      const bool compressed = cold && mixed;
      params.keys = static_cast<uint32_t>(count);
      const size_t units = compressed ? 1 : sizeof(uint16_t);
      params.row_stride = static_cast<uint32_t>(cold ? cache_.layer_packed_token_stride(layer) / units : cache_.row_half_elements());
      params.layer_offset = static_cast<uint32_t>(cold ? cache_.layer_packed_offset(layer) / units
                                                       : cache_.layer_half_offset(layer));
      [enc setComputePipelineState:compressed ? packed_ : raw_];
      bind(enc, compressed && !channel_keys_ ? prepared_query_ : query, compressed && !channel_keys_ ? 0 : query_offset, 0);
      bind(enc, buffer, 0, 1);
      bind(enc, sums_, 0, 2);
      bind(enc, moments_, 0, 3);
      bind(enc, sinks, sink_offset, 4);
      bytes(enc, params, 5);
      bind(enc, mixed ? rotated_sums_ : sums_, 0, 6);
      if (compressed) {
        bind(enc, codec_tables_[layer], 0, 7);
        bind(enc, query, query_offset, 8);
      } else {
        bind(enc, last_key != nil ? last_key : query, last_key != nil ? last_key_offset : query_offset, 9);
      }
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(heads), static_cast<NSUInteger>(rows), 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      params.initialize = 0;
    }
    params.first_key += static_cast<uint32_t>(count);
  };
  for (const auto& entry : pages_) accumulate(entry.buffer, entry.page.tokens, entry.page.compressed);
  accumulate(scratch_, partial_ + rows_, false);

  if (mixed && next) enc = next("packed_page_scan");
  [enc setComputePipelineState:mixed ? finish_mixed_ : finish_];
  bind(enc, sums_, 0, 0);
  bind(enc, moments_, 0, 1);
  bind(enc, out, out_offset, 2);
  if (mixed) {
    bytes(enc, query_params, 3);
    bind(enc, rotated_sums_, 0, 4);
    bind(enc, codec_tables_[layer], 0, 5);
    [enc dispatchThreadgroups:MTLSizeMake(queries, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
  } else {
    bytes(enc, width, 3);
    [enc dispatchThreadgroups:MTLSizeMake((width + 31) / 32, queries, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
  return mixed && next ? "packed_combine" : "attention";
}

}  // namespace lokahi
