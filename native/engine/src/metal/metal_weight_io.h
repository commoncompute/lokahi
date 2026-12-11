// Metal 3/4 Fast Resource Loading (MTLIOCommandQueue + MTLSharedEvent) with
// automatic bounded 1-worker F_NOCACHE pread fallback into shared MTLBuffers.
#pragma once

#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <future>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "weight_streamer.h"

namespace lokahi {

class MetalWeightIO {
 public:
  struct PendingLoad {
    int tag = -1;
    size_t bytes = 0;
    double submitted_at = 0.0;
    id<MTLBuffer> dst = nil;
    std::vector<FileSlice> slices;
    id<MTLIOCommandBuffer> io_cmd = nil;
    uint64_t event_ticket = 0;
    std::future<double> pread_future;
  };

  explicit MetalWeightIO(id<MTLDevice> device, bool prefer_io_queue = true);
  ~MetalWeightIO();
  MetalWeightIO(const MetalWeightIO&) = delete;
  MetalWeightIO& operator=(const MetalWeightIO&) = delete;

  bool has_metal_io_queue() const noexcept { return io_queue_ != nil; }
  id<MTLSharedEvent> shared_event() const noexcept { return io_event_; }

  // Submits an async scatter load of `slices` into `dst`.
  PendingLoad submit_async(std::vector<FileSlice> slices, id<MTLBuffer> dst, int tag = -1);

  // Waits for `pending` to complete, falling back to F_NOCACHE pread if an
  // MTLIOCommandBuffer fails on an unsupported volume, and updates telemetry.
  void wait(PendingLoad& pending);

  // Synchronous load convenience wrapper.
  void load_sync(std::vector<FileSlice> slices, id<MTLBuffer> dst);

  uint64_t bytes_loaded() const noexcept { return bytes_loaded_; }
  double io_seconds() const noexcept { return io_seconds_; }
  double stall_seconds() const noexcept { return stall_seconds_; }
  bool used_metal_io_queue() const noexcept { return used_metal_io_queue_; }

 private:
  id<MTLIOFileHandle> open_io_handle(const std::string& path);

  id<MTLDevice> device_ = nil;
  id<MTLIOCommandQueue> io_queue_ = nil;
  id<MTLSharedEvent> io_event_ = nil;
  uint64_t next_ticket_ = 0;
  std::mutex handle_mutex_;
  std::map<std::string, id<MTLIOFileHandle>> handles_;
  PreadRangeLoader pread_;

  uint64_t bytes_loaded_ = 0;
  double io_seconds_ = 0.0;
  double stall_seconds_ = 0.0;
  bool used_metal_io_queue_ = false;
};

}  // namespace lokahi
