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

// The engine's kernels (decoder_kernels.metal), compiled from source.
id<MTLLibrary> compile_kernels(id<MTLDevice> device);

// Fails unless this GPU's simdgroup matrices hold the elements the kernels
// load and store per lane (qmm, dense_mm, attn_flash, gdn_chunk, ...): lane
// l, two adjacent elements of row (l / 4 & 4) + (l / 2 % 4) from column
// (l / 4 & 2) * 2 + (l % 2) * 2, for loaded matrices and for products alike.
// One dispatch of simdgroup_layout_probe.
void check_fragment_layout(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library);

}  // namespace lokahi
