// Helpers shared by the Metal host files (Objective-C++ only).
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <string>

#include "metal/gpu_cores.h"

namespace lokahi {

std::string ns_error(NSError* error);
MetalDeviceProfile query_metal_device_profile(id<MTLDevice> device);

// Reserve owned buffers before creation; release after the last Metal
// command or owner drops the buffer. No-copy views use the source's lease.
id<MTLBuffer> allocate_metal_buffer(id<MTLDevice> device, size_t bytes, MTLResourceOptions options);

inline void end_encoding(__strong id<MTLComputeCommandEncoder>& encoder) {
  [encoder endEncoding];
  encoder = nil;
}

// A reservation can fail after the encoder has bound earlier layers. End
// that encoder on unwind without submitting its incomplete command buffer.
struct EncodingScope {
  __strong id<MTLComputeCommandEncoder>& encoder;
  ~EncodingScope() { end_encoding(encoder); }
};

struct MetalCompileResult {
  id<MTLLibrary> library = nil;
  bool metallib_hit = false;
  bool cache_hit = false;
};

// The engine's kernels (decoder_kernels.metal), loaded from precompiled
// .metallib when available or compiled once per device and cached process-wide.
MetalCompileResult compile_kernels_cached(id<MTLDevice> device);
id<MTLLibrary> compile_kernels(id<MTLDevice> device);

// Paged/TurboQuant attention library, loaded from precompiled .metallib (default
// variant) or compiled once per (device, cache_key, safe_math) and cached.
MetalCompileResult compile_paged_library_cached(id<MTLDevice> device, const std::string& cache_key,
                                                NSString* source, bool safe_math);

// Thread-safe process-wide MTLComputePipelineState cache with optional on-disk
// MTLBinaryArchive persistence (when cache_dir or LOKAHI_METAL_CACHE_DIR is set).
class MetalPipelineCache {
 public:
  static MetalPipelineCache& shared();

  // Attaches (and loads if present) an on-disk MTLBinaryArchive for `device`.
  // Returns true if an existing archive file was loaded from disk.
  bool attach_binary_archive(id<MTLDevice> device, const std::string& cache_dir);

  id<MTLComputePipelineState> get_or_compile(id<MTLDevice> device, id<MTLLibrary> library,
                                             const std::string& lib_tag, const std::string& name,
                                             MTLFunctionConstantValues* constants = nil,
                                             const std::string& variant_key = "");

  // Atomically persists any newly added pipeline entries to disk.
  void flush_binary_archive(id<MTLDevice> device);
};

// Fails unless this GPU's simdgroup matrices hold the elements the kernels
// load and store per lane (qmm, dense_mm, attn_flash, gdn_chunk, ...): lane
// l, two adjacent elements of row (l / 4 & 4) + (l / 2 % 4) from column
// (l / 4 & 2) * 2 + (l % 2) * 2, for loaded matrices and for products alike.
// Runs once per MTLDevice registryID per process.
void check_fragment_layout(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library);

}  // namespace lokahi
