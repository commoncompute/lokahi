#import <Foundation/Foundation.h>

#include "metal/metal_weight_io.h"

#include "common.h"

namespace lokahi {

MetalWeightIO::MetalWeightIO(id<MTLDevice> device, bool prefer_io_queue) : device_(device) {
  LK_CHECK(device_ != nil, "metal_weight_io: nil Metal device");
  if (prefer_io_queue) {
    if (@available(macOS 13.0, *)) {
      MTLIOCommandQueueDescriptor* desc = [MTLIOCommandQueueDescriptor new];
      desc.type = MTLIOCommandQueueTypeConcurrent;
      desc.priority = MTLIOPriorityHigh;
      NSError* err = nil;
      io_queue_ = [device_ newIOCommandQueueWithDescriptor:desc error:&err];
      if (io_queue_ != nil) {
        io_event_ = [device_ newSharedEvent];
        if (io_event_ == nil) io_queue_ = nil;
      }
    }
  }
}

MetalWeightIO::~MetalWeightIO() = default;

id<MTLIOFileHandle> MetalWeightIO::open_io_handle(const std::string& path) {
  if (io_queue_ == nil) return nil;
  std::lock_guard lock(handle_mutex_);
  auto it = handles_.find(path);
  if (it != handles_.end()) return it->second;
  validate_ssd_weight_path(path);
  if (@available(macOS 13.0, *)) {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    NSError* err = nil;
    id<MTLIOFileHandle> h = [device_ newIOFileHandleWithURL:url error:&err];
    if (h != nil) {
      handles_.emplace(path, h);
      return h;
    }
  }
  return nil;
}

MetalWeightIO::PendingLoad MetalWeightIO::submit_async(std::vector<FileSlice> slices, id<MTLBuffer> dst, int tag) {
  LK_CHECK(dst != nil, "metal_weight_io: nil destination buffer");
  PendingLoad pending;
  pending.tag = tag;
  pending.submitted_at = now_seconds();
  pending.dst = dst;
  const size_t cap = [dst length];
  for (const FileSlice& s : slices) {
    LK_CHECK(s.dst_offset <= cap && s.length <= cap - s.dst_offset,
             "metal_weight_io: slice exceeds destination MTLBuffer");
    pending.bytes += s.length;
  }
  pending.slices = std::move(slices);
  if (pending.bytes == 0) return pending;

  if (io_queue_ != nil) {
    if (@available(macOS 13.0, *)) {
      bool all_handles_ok = true;
      std::vector<id<MTLIOFileHandle>> slice_handles;
      slice_handles.reserve(pending.slices.size());
      for (const FileSlice& s : pending.slices) {
        if (s.length == 0) {
          slice_handles.push_back(nil);
          continue;
        }
        id<MTLIOFileHandle> h = open_io_handle(s.path);
        if (h == nil) {
          all_handles_ok = false;
          break;
        }
        slice_handles.push_back(h);
      }
      if (all_handles_ok) {
        id<MTLIOCommandBuffer> cmd = [io_queue_ commandBuffer];
        if (cmd != nil) {
          for (size_t i = 0; i < pending.slices.size(); ++i) {
            const FileSlice& s = pending.slices[i];
            if (s.length == 0) continue;
            [cmd loadBuffer:dst
                          offset:s.dst_offset
                            size:s.length
                    sourceHandle:slice_handles[i]
              sourceHandleOffset:s.file_offset];
          }
          pending.event_ticket = ++next_ticket_;
          [cmd signalEvent:io_event_ value:pending.event_ticket];
          [cmd commit];
          pending.io_cmd = cmd;
          return pending;
        }
      }
    }
  }

  pending.pread_future = pread_.submit_async(pending.slices, [dst contents], cap);
  return pending;
}

void MetalWeightIO::wait(PendingLoad& pending) {
  if (pending.bytes == 0) return;
  const double wait_t0 = now_seconds();
  if (pending.io_cmd != nil) {
    if (@available(macOS 13.0, *)) {
      [pending.io_cmd waitUntilCompleted];
      const double done = now_seconds();
      if ([pending.io_cmd status] == MTLIOStatusComplete) {
        used_metal_io_queue_ = true;
        bytes_loaded_ += pending.bytes;
        io_seconds_ += (done - pending.submitted_at);
        stall_seconds_ += (done - wait_t0);
        pending.io_cmd = nil;
        return;
      }
    }
    // Fail-safe fallback to F_NOCACHE pread if MTLIOCommandBuffer could not service the volume.
    pending.io_cmd = nil;
    const double io_dt = pread_.read_slices_sync(pending.slices, [pending.dst contents], [pending.dst length]);
    bytes_loaded_ += pending.bytes;
    io_seconds_ += io_dt;
    stall_seconds_ += (now_seconds() - wait_t0);
    return;
  }

  if (pending.pread_future.valid()) {
    const double io_dt = pending.pread_future.get();
    bytes_loaded_ += pending.bytes;
    io_seconds_ += io_dt;
    stall_seconds_ += (now_seconds() - wait_t0);
  }
}

void MetalWeightIO::load_sync(std::vector<FileSlice> slices, id<MTLBuffer> dst) {
  PendingLoad p = submit_async(std::move(slices), dst);
  wait(p);
}

}  // namespace lokahi
