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
  size_t expert_anchor_slots = 0;
  bool expert_row_pack_active = false;
  uint64_t bytes_loaded = 0;
  uint64_t rolling_layer_loads = 0;
  uint64_t expert_hits = 0;
  uint64_t expert_misses = 0;
  uint64_t wave_prefill_waves = 0;
  double io_seconds = 0.0;
  double stall_seconds = 0.0;
  double overlap_saved_seconds = 0.0;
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

  // Eagerly opens and caches an F_NOCACHE file descriptor so later streaming reads
  // continue working safely even if the caller unlinks a temporary snapshot path.
  void warm_file(const std::string& path);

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

// Canonical `LOKAHIPK` v1 writer for contiguous aligned immutable weight packs
// (used for 4 KiB-aligned MoE expert rows). Rejects /Volumes/Tyler HDD* and
// verifies free space above `min_free_reserve_bytes` before writing atomically.
struct WeightPackWriteEntry {
  std::string name;
  std::span<const std::byte> data;
};

void write_native_weight_pack(const std::filesystem::path& path,
                              std::span<const WeightPackWriteEntry> entries,
                              size_t alignment = 4096,
                              uint64_t min_free_reserve_bytes = 40ull * 1024ull * 1024ull * 1024ull);

// Per-layer anchor + LRU warm expert cache with per-batch expert deduplication,
// hit/miss split planning, double-buffered A/B wave prefill planning, and safe
// between-step resizing.
class ExpertCache {
 public:
  struct Miss {
    int expert = -1;
    int slot = -1;
  };

  struct BatchPlan {
    std::vector<int32_t> remapped_slots;       // [chosen.size()] -> slot index in [0, capacity_slots)
    std::vector<int32_t> warm_remapped_slots;  // [chosen.size()] -> slot for warm hits, -1 for cold misses
    std::vector<int32_t> miss_remapped_slots;  // [chosen.size()] -> slot for cold misses, -1 for warm hits
    std::vector<Miss> misses;                  // unique cold experts to load before miss-kernel dispatch
    size_t unique_hits = 0;
    size_t unique_misses = 0;
  };

  struct WaveExpert {
    int expert = -1;
    int slot = -1;
    std::vector<int32_t> pairs;  // original [0, n*K) pair indices routed to this expert
  };

  struct Wave {
    int pool_id = 0;  // -1 = warm hits across whole cache, 0 = Pool A, 1 = Pool B
    std::vector<WaveExpert> experts;
    std::vector<Miss> misses;
  };

  struct WavePlan {
    Wave warm_wave;                  // Wave 0: already-resident experts (pool_id = -1)
    std::vector<Wave> miss_waves;    // Waves 1..W: alternating Pool A (0) / Pool B (1)
    bool wave1_overlaps_warm = false;  // true iff Wave 1's slots are disjoint from warm_wave's slots
    size_t unique_hits = 0;
    size_t unique_misses = 0;
  };

  struct ResizeCopy {
    int old_slot = -1;
    int new_slot = -1;
  };

  struct ResizePlan {
    size_t old_slots = 0;
    size_t new_slots = 0;
    size_t new_anchor_slots = 0;
    std::vector<ResizeCopy> copies;
  };

  ExpertCache(int num_layers, int num_experts, size_t capacity_slots,
              int anchor_slots_per_layer = 1, size_t min_dynamic_slots = 1);

  size_t capacity_slots() const noexcept { return slots_.size(); }
  size_t anchor_slots() const noexcept { return anchor_total_; }
  int num_layers() const noexcept { return num_layers_; }
  int num_experts() const noexcept { return num_experts_; }

  // Plans one MoE layer's routed `chosen_experts` ([n * K]).
  // Requires unique routed experts in `chosen_experts` <= capacity_slots().
  BatchPlan plan_batch(int layer, std::span<const int32_t> chosen_experts);

  // Plans an arbitrarily large prefill chunk's routed `chosen_experts` ([n * K])
  // into Wave 0 (warm hits) + alternating double-buffered A/B miss waves.
  WavePlan plan_waves(int layer, std::span<const int32_t> chosen_experts);

  // Safely resizes the warm expert cache between steps, preserving per-layer anchors
  // and the hottest/most-recent slots. Returns std::nullopt without mutating state
  // if `new_capacity_slots < min_slots`.
  std::optional<ResizePlan> resize(size_t new_capacity_slots, size_t min_slots);

  void clear() noexcept;

 private:
  struct SlotEntry {
    int layer = -1;
    int expert = -1;
    uint64_t last_step = 0;
    uint32_t hits = 0;
  };

  size_t compute_anchor_total(size_t capacity) const noexcept;
  int find_slot(int layer, int expert) const noexcept;
  uint32_t& freq_at(int layer, int expert) noexcept {
    return freq_[static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) + static_cast<size_t>(expert)];
  }
  uint32_t freq_at(int layer, int expert) const noexcept {
    return freq_[static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) + static_cast<size_t>(expert)];
  }

  int num_layers_ = 0;
  int num_experts_ = 0;
  int anchor_slots_per_layer_ = 0;
  size_t min_dynamic_slots_ = 1;
  size_t anchor_total_ = 0;
  uint64_t step_ = 0;
  std::vector<SlotEntry> slots_;
  std::vector<uint32_t> freq_;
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
