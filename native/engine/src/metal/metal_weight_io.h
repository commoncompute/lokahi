// Metal 3/4 Fast Resource Loading (MTLIOCommandQueue + MTLSharedEvent) with
// automatic bounded 1-worker F_NOCACHE pread fallback into shared MTLBuffers.
#pragma once

#import <Metal/Metal.h>

#include <atomic>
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
    std::shared_ptr<std::atomic<double>> io_done_time;
    std::future<double> pread_future;
  };

  explicit MetalWeightIO(id<MTLDevice> device, bool prefer_io_queue = true);
  ~MetalWeightIO();
  MetalWeightIO(const MetalWeightIO&) = delete;
  MetalWeightIO& operator=(const MetalWeightIO&) = delete;

  bool has_metal_io_queue() const noexcept { return io_queue_ != nil; }
  id<MTLSharedEvent> shared_event() const noexcept { return io_event_; }

  // Eagerly opens MTLIOFileHandles and fallback F_NOCACHE fds for all backing
  // weight files at load time so streaming stays valid even if the caller unlinks
  // a temporary materialized path before inference begins.
  void warm_handles(std::span<const std::string> paths);

  // Submits an async scatter load of `slices` into `dst`.
  // When `wait_event != nil`, the MTLIOCommandBuffer waits for `wait_event >= wait_value`
  // before writing into `dst` (enabling zero-CPU-stall GPU -> I/O double-buffering).
  PendingLoad submit_async(std::vector<FileSlice> slices, id<MTLBuffer> dst, int tag = -1,
                           id<MTLSharedEvent> wait_event = nil, uint64_t wait_value = 0);

  // GPU-side synchronization: once MTLIOCommandQueue has succeeded at least once on
  // this volume, encodes `[cb encodeWaitForEvent:io_event_ value:ticket]` directly
  // on `cb` without stalling the CPU. Returns true if GPU-side wait was encoded;
  // returns false when caller should call host `wait(pending)` instead.
  bool encode_wait(PendingLoad& pending, id<MTLCommandBuffer> cb);

  // Waits for `pending` to complete, falling back to F_NOCACHE pread if an
  // MTLIOCommandBuffer fails on an unsupported volume, and updates telemetry.
  void wait(PendingLoad& pending);

  // Synchronous load convenience wrapper.
  void load_sync(std::vector<FileSlice> slices, id<MTLBuffer> dst);

  uint64_t bytes_loaded() const noexcept;
  double io_seconds() const noexcept;
  double stall_seconds() const noexcept;
  double overlap_saved_seconds() const noexcept;
  bool used_metal_io_queue() const noexcept;
  bool had_async_io_error() const noexcept;

 private:
  struct StatsState {
    mutable std::mutex mutex;
    std::atomic<uint64_t> bytes_loaded{0};
    double io_seconds = 0.0;
    double stall_seconds = 0.0;
    double overlap_saved_seconds = 0.0;
    std::atomic<bool> used_metal_io_queue{false};
    std::atomic<bool> async_io_error{false};
  };

  id<MTLIOFileHandle> open_io_handle(const std::string& path);

  id<MTLDevice> device_ = nil;
  id<MTLIOCommandQueue> io_queue_ = nil;
  id<MTLSharedEvent> io_event_ = nil;
  uint64_t next_ticket_ = 0;
  bool io_queue_verified_ = false;
  std::mutex handle_mutex_;
  std::map<std::string, id<MTLIOFileHandle>> handles_;
  PreadRangeLoader pread_;
  std::shared_ptr<StatsState> stats_ = std::make_shared<StatsState>();
};

}  // namespace lokahi
