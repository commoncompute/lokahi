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

void MetalWeightIO::warm_handles(std::span<const std::string> paths) {
  for (const std::string& path : paths) {
    if (path.empty()) continue;
    (void)open_io_handle(path);
    pread_.warm_file(path);
  }
}

MetalWeightIO::PendingLoad MetalWeightIO::submit_async(std::vector<FileSlice> slices, id<MTLBuffer> dst, int tag,
                                                       id<MTLSharedEvent> wait_event, uint64_t wait_value) {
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

  if (io_queue_ != nil && !stats_->async_io_error.load(std::memory_order_relaxed)) {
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
          if (wait_event != nil && wait_value > 0) {
            [cmd waitForEvent:wait_event value:wait_value];
          }
          for (size_t i = 0; i < pending.slices.size(); ++i) {
            const FileSlice& s = pending.slices[i];
            if (s.length == 0) continue;
            [cmd loadBuffer:dst
                          offset:s.dst_offset
                            size:s.length
                    sourceHandle:slice_handles[i]
              sourceHandleOffset:s.file_offset];
          }
          auto stats = stats_;
          const uint64_t load_bytes = pending.bytes;
          const double submitted_at = pending.submitted_at;
          auto done_time = std::make_shared<std::atomic<double>>(0.0);
          pending.io_done_time = done_time;
          [cmd addCompletedHandler:^(id<MTLIOCommandBuffer> completed) {
            const double done = now_seconds();
            done_time->store(done, std::memory_order_release);
            if ([completed status] != MTLIOStatusComplete) {
              stats->async_io_error.store(true, std::memory_order_relaxed);
              return;
            }
            stats->bytes_loaded.fetch_add(load_bytes, std::memory_order_relaxed);
            stats->used_metal_io_queue.store(true, std::memory_order_relaxed);
            std::lock_guard lock(stats->mutex);
            stats->io_seconds += std::max(0.0, done - submitted_at);
          }];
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

bool MetalWeightIO::encode_wait(PendingLoad& pending, id<MTLCommandBuffer> cb) {
  if (pending.bytes == 0) return true;
  if (!io_queue_verified_ || pending.io_cmd == nil || io_event_ == nil || cb == nil ||
      stats_->async_io_error.load(std::memory_order_relaxed)) {
    return false;
  }
  if (@available(macOS 13.0, *)) {
    const double encoded_at = now_seconds();
    [cb encodeWaitForEvent:io_event_ value:pending.event_ticket];
    const double done = pending.io_done_time ? pending.io_done_time->load(std::memory_order_acquire) : 0.0;
    const double overlap = done > pending.submitted_at
                               ? std::min(done - pending.submitted_at, std::max(0.0, encoded_at - pending.submitted_at))
                               : std::max(0.0, encoded_at - pending.submitted_at);
    {
      std::lock_guard lock(stats_->mutex);
      stats_->overlap_saved_seconds += overlap;
    }
    pending.io_cmd = nil;
    pending.bytes = 0;
    return true;
  }
  return false;
}

void MetalWeightIO::wait(PendingLoad& pending) {
  if (pending.bytes == 0) return;
  const double wait_t0 = now_seconds();
  if (pending.io_cmd != nil) {
    if (@available(macOS 13.0, *)) {
      [pending.io_cmd waitUntilCompleted];
      const double done = now_seconds();
      if ([pending.io_cmd status] == MTLIOStatusComplete) {
        io_queue_verified_ = true;
        const double io_dt = std::max(0.0, done - pending.submitted_at);
        const double stall_dt = std::max(0.0, done - wait_t0);
        {
          std::lock_guard lock(stats_->mutex);
          stats_->stall_seconds += stall_dt;
          stats_->overlap_saved_seconds += std::max(0.0, io_dt - stall_dt);
        }
        pending.io_cmd = nil;
        pending.bytes = 0;
        return;
      }
    }
    // Fail-safe fallback to F_NOCACHE pread if MTLIOCommandBuffer could not service the volume.
    pending.io_cmd = nil;
    const double io_dt = pread_.read_slices_sync(pending.slices, [pending.dst contents], [pending.dst length]);
    stats_->bytes_loaded.fetch_add(pending.bytes, std::memory_order_relaxed);
    const double stall_dt = std::max(0.0, now_seconds() - wait_t0);
    {
      std::lock_guard lock(stats_->mutex);
      stats_->io_seconds += io_dt;
      stats_->stall_seconds += stall_dt;
    }
    pending.bytes = 0;
    return;
  }

  if (pending.pread_future.valid()) {
    const double io_dt = pending.pread_future.get();
    const double done = now_seconds();
    stats_->bytes_loaded.fetch_add(pending.bytes, std::memory_order_relaxed);
    const double stall_dt = std::max(0.0, done - wait_t0);
    const double wall_dt = std::max(0.0, done - pending.submitted_at);
    {
      std::lock_guard lock(stats_->mutex);
      stats_->io_seconds += io_dt;
      stats_->stall_seconds += stall_dt;
      stats_->overlap_saved_seconds += std::max(0.0, wall_dt - stall_dt);
    }
    pending.bytes = 0;
  }
}

void MetalWeightIO::load_sync(std::vector<FileSlice> slices, id<MTLBuffer> dst) {
  PendingLoad p = submit_async(std::move(slices), dst);
  wait(p);
}

uint64_t MetalWeightIO::bytes_loaded() const noexcept {
  return stats_->bytes_loaded.load(std::memory_order_relaxed);
}

double MetalWeightIO::io_seconds() const noexcept {
  std::lock_guard lock(stats_->mutex);
  return stats_->io_seconds;
}

double MetalWeightIO::stall_seconds() const noexcept {
  std::lock_guard lock(stats_->mutex);
  return stats_->stall_seconds;
}

double MetalWeightIO::overlap_saved_seconds() const noexcept {
  std::lock_guard lock(stats_->mutex);
  return stats_->overlap_saved_seconds;
}

bool MetalWeightIO::used_metal_io_queue() const noexcept {
  return stats_->used_metal_io_queue.load(std::memory_order_relaxed);
}

bool MetalWeightIO::had_async_io_error() const noexcept {
  return stats_->async_io_error.load(std::memory_order_relaxed);
}

}  // namespace lokahi
