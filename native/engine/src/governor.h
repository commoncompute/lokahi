// Byte reservations for native resources whose leases can outlive the decoder.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "common.h"

namespace lokahi {

class ByteBudgetExceeded : public Error {
 public:
  using Error::Error;
};

class ByteBudget {
 public:
  explicit ByteBudget(size_t limit, const char* resource, std::shared_ptr<ByteBudget> parent = {})
      : limit_(limit), resource_(resource), parent_(std::move(parent)) {}
  ByteBudget(const ByteBudget&) = delete;
  ByteBudget& operator=(const ByteBudget&) = delete;

  // Refuse a reduction that would invalidate a live lease.
  bool set_limit(size_t bytes);
  bool limited() const;
  size_t live() const;
  size_t peak() const;
  void reserve(size_t bytes);
  void release(size_t bytes) noexcept;

  class Lease {
   public:
    Lease() = default;
    Lease(std::shared_ptr<ByteBudget> budget, size_t bytes);
    Lease(Lease&& other) noexcept = default;
    Lease& operator=(Lease&& other) noexcept;
    Lease(const Lease&) = delete;
    ~Lease();
    explicit operator bool() const noexcept { return static_cast<bool>(budget_); }
    void reset();

   private:
    std::shared_ptr<ByteBudget> budget_;
    size_t bytes_ = 0;
  };

 private:
  mutable std::mutex mutex_;
  size_t limit_;
  size_t live_ = 0;
  size_t peak_ = 0;
  std::string resource_;
  const std::shared_ptr<ByteBudget> parent_;
};

// Allocators constructed within this scope keep the account for the lifetime
// of their allocations. CPU pool workers inherit the current decoder account.
const std::shared_ptr<ByteBudget>& inference_budget();
class InferenceBudgetScope {
 public:
  explicit InferenceBudgetScope(std::shared_ptr<ByteBudget> account);
  ~InferenceBudgetScope();
  InferenceBudgetScope(const InferenceBudgetScope&) = delete;
  InferenceBudgetScope& operator=(const InferenceBudgetScope&) = delete;

 private:
  std::shared_ptr<ByteBudget> prior_;
};

size_t page_aligned_bytes(size_t bytes);

template <class T>
class InferenceAllocator {
 public:
  using value_type = T;
  using propagate_on_container_move_assignment = std::true_type;
  using propagate_on_container_swap = std::true_type;

  InferenceAllocator() = default;
  template <class U>
  InferenceAllocator(const InferenceAllocator<U>& other) noexcept : budget_(other.budget_) {}

  T* allocate(size_t count) {
    std::allocator<T> allocator;
    if (!budget_) return allocator.allocate(count);
    if (count > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
    const size_t bytes = count * sizeof(T);
    budget_->reserve(bytes);
    try {
      return allocator.allocate(count);
    } catch (...) {
      budget_->release(bytes);
      throw;
    }
  }
  void deallocate(T* memory, size_t count) noexcept {
    std::allocator<T>{}.deallocate(memory, count);
    if (budget_) budget_->release(count * sizeof(T));
  }

  template <class U>
  bool operator==(const InferenceAllocator<U>& other) const noexcept { return budget_ == other.budget_; }

 private:
  template <class U> friend class InferenceAllocator;
  std::shared_ptr<ByteBudget> budget_ = inference_budget();
};

template <class T>
using InferenceVector = std::vector<T, InferenceAllocator<T>>;

enum class PolicyObjective : uint8_t {
  max_speed = 0,
  balanced = 1,
  min_ram = 2,
  min_storage = 3,
  custom = 4,
};

enum class MemoryPressure : uint8_t {
  normal = 0,
  warn = 1,
  critical = 2,
};

enum class ThermalState : uint8_t {
  nominal = 0,
  fair = 1,
  serious = 2,
  critical = 3,
};

enum class KvTier : uint8_t {
  fp16 = 0,
  tq3_5 = 1,
  tq2_5 = 2,
};

enum class DraftMode : uint8_t {
  none = 0,
  prompt_lookup = 1,
  mtp = 2,
  ane_draft = 3,
};

struct LokahiPolicy {
  uint64_t ram_budget_bytes = std::numeric_limits<uint64_t>::max();
  uint64_t ssd_budget_bytes = std::numeric_limits<uint64_t>::max();
  PolicyObjective objective = PolicyObjective::balanced;
  float w_ram = 0.34f;
  float w_ssd = 0.33f;
  float w_speed = 0.33f;

  static LokahiPolicy from_objective(
      PolicyObjective objective,
      uint64_t ram_budget_bytes = std::numeric_limits<uint64_t>::max(),
      uint64_t ssd_budget_bytes = std::numeric_limits<uint64_t>::max());

  // Validates weights and normalizes non-custom presets.
  LokahiPolicy normalized() const;
};

struct SystemTelemetry {
  uint64_t proc_available_memory_bytes = 0;
  uint64_t process_rss_bytes = 0;
  uint64_t live_ram_bytes = 0;
  uint64_t live_ssd_bytes = 0;
  MemoryPressure memory_pressure = MemoryPressure::normal;
  ThermalState thermal_state = ThermalState::nominal;
  double nvme_read_gb_s = 0.0;
  bool has_live_os_telemetry = false;
};

struct GovernorDecision {
  KvTier kv_tier = KvTier::fp16;
  uint32_t fp16_tail_tokens = 64;
  uint32_t max_video_frames = 256;
  uint32_t max_video_pixels = 0;  // 0 means model default.
  bool spill_cold_kv = false;
  bool drop_cold_kv = false;
  bool allow_ane_cache = true;
  DraftMode draft_mode = DraftMode::prompt_lookup;
  bool admit_new_request = true;
  uint64_t effective_ram_budget_bytes = std::numeric_limits<uint64_t>::max();
};

// Live per-Mac model & multi-chat snapshot fed into RuntimeGovernor::plan_capacity().
struct CapacitySnapshot {
  uint64_t weight_bytes = 0;
  uint64_t kv_bytes_per_token = 0;
  uint64_t recurrent_state_bytes = 0;
  uint32_t max_slots = 1;
  uint32_t active_chats = 0;
  uint64_t active_kv_bytes = 0;
  uint64_t warm_kv_bytes = 0;
  uint64_t cold_ssd_bytes = 0;
  uint64_t avg_active_context_tokens = 0;
  double measured_step_ms = 0.0;
  double min_decode_tok_s = 0.0;
  uint64_t incoming_new_tokens = 0;
  uint64_t incoming_max_output_tokens = 0;
  uint64_t internal_ssd_free_bytes = std::numeric_limits<uint64_t>::max();
  uint64_t internal_ssd_reserve_bytes = 40ull * 1024ull * 1024ull * 1024ull;
  // Elastic MoE weight streaming fields (all 0 when full-resident or dense).
  uint64_t pinned_backbone_bytes = 0;
  uint64_t total_expert_bytes = 0;
  uint64_t expert_row_bytes = 0;
  uint32_t current_expert_slots = 0;
  uint32_t min_expert_slots = 0;
  uint32_t max_expert_slots = 0;
  double expert_hit_rate = 1.0;
  double avg_io_stall_ms = 0.0;
  bool is_prefill_phase = false;
  bool supports_mtp = false;
};

// Dynamic 3-tier capacity plan (N_active / Warm RAM / Cold NVMe / Elastic Experts) computed between steps.
struct CapacityPlan {
  uint32_t max_active_chats = 1;
  bool admit_now = true;
  bool unload_required = false;
  uint64_t warm_budget_bytes = 0;
  uint64_t evict_warm_to_ssd_bytes = 0;
  uint64_t drop_warm_bytes = 0;
  uint64_t evict_cold_ssd_bytes = 0;
  KvTier target_kv_tier = KvTier::fp16;
  uint32_t fp16_tail_tokens = 64;
  uint32_t target_expert_slots = 0;
  bool enable_mtp = false;
};

// Samples live OS memory availability, footprint, memory pressure, and thermal state.
SystemTelemetry sample_system_telemetry();

// Thread-safe dynamic 3-axis governor (Memory <-> Storage <-> Speed).
// Policy updates and evaluations happen between steps and never invalidate live leases.
class RuntimeGovernor {
 public:
  explicit RuntimeGovernor(LokahiPolicy policy = {},
                           std::shared_ptr<ByteBudget> ram_budget = {},
                           std::shared_ptr<ByteBudget> ssd_budget = {});

  LokahiPolicy policy() const;
  // Updates policy and attempts to apply new RAM/SSD limits to attached ByteBudgets.
  // Returns false (preserving the prior policy and all live leases) if a budget
  // reduction would fall below live reservations.
  bool set_policy(const LokahiPolicy& policy);

  // Updates policy target immediately (e.g. live user RAM slider) even when live
  // reservations temporarily exceed the new limit; attached budgets are tightened
  // as soon as active/warm leases drain.
  void set_target_policy(const LokahiPolicy& policy);

  // Updates rolling EWMA of NVMe pread throughput (GB/s).
  void record_nvme_read(uint64_t bytes, double seconds);
  double nvme_read_gb_s() const;

  // Deterministic evaluation for a given telemetry snapshot (ideal for testing & simulation).
  static GovernorDecision evaluate(const LokahiPolicy& policy, const SystemTelemetry& telemetry);
  GovernorDecision evaluate(const SystemTelemetry& telemetry) const;

  // Samples live OS telemetry + attached ByteBudget counters and evaluates safe between-step actions.
  GovernorDecision evaluate_live() const;

  // Deterministic dynamic N-chats-per-Mac capacity planner (Active / Warm RAM / Cold SSD).
  static CapacityPlan plan_capacity(const LokahiPolicy& policy, const CapacitySnapshot& snap,
                                    const SystemTelemetry& telemetry);
  CapacityPlan plan_capacity(const CapacitySnapshot& snap, const SystemTelemetry& telemetry) const;
  CapacityPlan plan_capacity_live(const CapacitySnapshot& snap) const;

 private:
  mutable std::mutex mutex_;
  LokahiPolicy policy_;
  std::shared_ptr<ByteBudget> ram_budget_;
  std::shared_ptr<ByteBudget> ssd_budget_;
  double nvme_read_gb_s_ = 0.0;
};

namespace detail {
ThermalState sample_darwin_thermal_state();
}  // namespace detail

}  // namespace lokahi
