// Plane B native SSD weight pack reader, F_NOCACHE async range loader,
// sparse MoE ExpertCache, and dense rolling-layer residency planner.
//
// Enforces Lōkahi's storage and memory boundaries:
//  - Rejects failed/cold-archive HDD paths (/Volumes/Tyler HDD*).
//  - Opens weight shards with F_NOCACHE so streaming cold layers or experts
//    does not pollute the macOS Unified Buffer Cache or evict active memory.
//  - Computes warm weight residency from the unified-memory equation:
//      B_weights = min(B_user, B_runtime - B_KV - B_activation - B_temporary)
#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace lokahi {

struct WeightStreamStats {
  bool active = false;
  bool moe_expert_streaming = false;
  bool rolling_layer_streaming = false;
  bool using_metal_io_queue = false;
  size_t budget_bytes = 0;
  size_t resident_weight_bytes = 0;
  size_t total_weight_bytes = 0;
  size_t pinned_layers = 0;
  size_t rolling_slots = 0;
  size_t expert_cache_slots = 0;
  uint64_t bytes_loaded = 0;
  uint64_t rolling_layer_loads = 0;
  uint64_t expert_hits = 0;
  uint64_t expert_misses = 0;
  double io_seconds = 0.0;
  double stall_seconds = 0.0;
};

struct FileSlice {
  std::string path;
  uint64_t file_offset = 0;
  size_t length = 0;
  size_t dst_offset = 0;
};

// Validates that `path` is an existing regular file on an approved storage volume
// (never /Volumes/Tyler HDD or /Volumes/Tyler HDD 6TB).
void validate_ssd_weight_path(const std::filesystem::path& path);

// B_weights = min(B_user, max(0, B_runtime - B_KV - B_activation - B_temporary)).
size_t compute_weight_residency_budget(std::optional<size_t> user_cap, size_t runtime_budget,
                                       size_t kv_bytes, size_t activation_bytes,
                                       size_t temporary_bytes) noexcept;

// Computes SHA-256 digest (32 bytes) and lowercase hex string (64 chars).
std::array<uint8_t, 32> sha256_digest(std::span<const std::byte> data) noexcept;
std::string sha256_hex(std::span<const std::byte> data);

// Native reader for canonical `LOKAHIPK` v1 aligned immutable weight packs.
class NativeWeightPack {
 public:
  struct TensorEntry {
    std::string name;
    uint64_t offset = 0;
    size_t length = 0;
    std::string sha256;
  };

  explicit NativeWeightPack(const std::filesystem::path& path);
  ~NativeWeightPack();
  NativeWeightPack(const NativeWeightPack&) = delete;
  NativeWeightPack& operator=(const NativeWeightPack&) = delete;

  const std::filesystem::path& path() const noexcept { return path_; }
  size_t alignment() const noexcept { return alignment_; }
  uint64_t data_offset() const noexcept { return data_offset_; }
  uint64_t file_size() const noexcept { return file_size_; }
  const std::vector<TensorEntry>& tensors() const noexcept { return ordered_; }

  const TensorEntry* find(std::string_view name) const;
  const TensorEntry& tensor(std::string_view name) const;
  FileSlice tensor_slice(std::string_view name, size_t dst_offset = 0) const;
  std::vector<std::byte> read_tensor(std::string_view name, bool verify_checksum = true) const;

 private:
  std::filesystem::path path_;
  int fd_ = -1;
  size_t alignment_ = 4096;
  uint64_t data_offset_ = 0;
  uint64_t file_size_ = 0;
  std::vector<TensorEntry> ordered_;
  std::map<std::string, size_t, std::less<>> by_name_;
};

// Bounded 1-worker F_NOCACHE pread loader for streaming immutable weight ranges
// without polluting the OS page cache.
class PreadRangeLoader {
 public:
  PreadRangeLoader();
  ~PreadRangeLoader();
  PreadRangeLoader(const PreadRangeLoader&) = delete;
  PreadRangeLoader& operator=(const PreadRangeLoader&) = delete;

  // Synchronous scatter read of `slices` into `[dst_base, dst_base + dst_capacity)`.
  // Returns elapsed I/O seconds.
  double read_slices_sync(std::span<const FileSlice> slices, void* dst_base, size_t dst_capacity);

  // Submits a scatter read onto the single serialized I/O worker thread.
  std::future<double> submit_async(std::vector<FileSlice> slices, void* dst_base, size_t dst_capacity);

 private:
  int open_cached_fd(const std::string& path);
  void worker_loop();

  std::mutex fd_mutex_;
  std::map<std::string, int> fds_;
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<std::function<void()>> tasks_;
  bool stop_ = false;
  std::thread worker_;
};

// Frequency- and recency-aware warm expert cache with per-batch expert deduplication.
class ExpertCache {
 public:
  struct Miss {
    int expert = -1;
    int slot = -1;
  };

  struct BatchPlan {
    std::vector<int32_t> remapped_slots;  // [chosen.size()] -> slot index in [0, capacity_slots)
    std::vector<Miss> misses;             // unique cold experts to load before kernel dispatch
    size_t unique_hits = 0;
    size_t unique_misses = 0;
  };

  ExpertCache(int num_layers, int num_experts, size_t capacity_slots);

  size_t capacity_slots() const noexcept { return slots_.size(); }
  int num_layers() const noexcept { return num_layers_; }
  int num_experts() const noexcept { return num_experts_; }

  // Plans one MoE layer's routed `chosen_experts` ([n * K]).
  // Requires unique routed experts in `chosen_experts` <= capacity_slots().
  BatchPlan plan_batch(int layer, std::span<const int32_t> chosen_experts);

  void clear() noexcept;

 private:
  struct SlotEntry {
    int layer = -1;
    int expert = -1;
    uint64_t last_step = 0;
    uint32_t hits = 0;
  };

  int num_layers_ = 0;
  int num_experts_ = 0;
  uint64_t step_ = 0;
  std::vector<SlotEntry> slots_;
};

struct RollingLayerPlan {
  size_t pinned_layers = 0;
  size_t rolling_slots = 0;
  size_t slot_bytes = 0;
  size_t resident_weight_bytes = 0;
  size_t total_weight_bytes = 0;
};

// Derives the maximum safe pinned-layer prefix + rolling window (1 or 2 slots)
// that fits strictly within `max_resident_weight_bytes`. Throws ByteBudgetExceeded
// if even 0 pinned layers + 1 rolling slot cannot fit.
RollingLayerPlan plan_rolling_layers(size_t pinned_backbone_bytes,
                                     std::span<const size_t> layer_matrix_bytes,
                                     size_t max_resident_weight_bytes,
                                     int prefetch_distance = 1);

}  // namespace lokahi
