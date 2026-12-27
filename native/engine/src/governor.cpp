#include "governor.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <sys/resource.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#if !TARGET_OS_OSX
#include <os/proc.h>
#endif
#endif

namespace lokahi {

bool ByteBudget::set_limit(size_t bytes) {
  std::lock_guard lock(mutex_);
  if (bytes < live_) return false;
  limit_ = bytes;
  return true;
}

bool ByteBudget::limited() const {
  std::lock_guard lock(mutex_);
  return limit_ != std::numeric_limits<size_t>::max();
}

size_t ByteBudget::live() const {
  std::lock_guard lock(mutex_);
  return live_;
}

size_t ByteBudget::peak() const {
  std::lock_guard lock(mutex_);
  return peak_;
}

void ByteBudget::reserve(size_t bytes) {
  std::lock_guard lock(mutex_);
  if (bytes > limit_ - live_)
    throw ByteBudgetExceeded("lokahi: " + resource_ + " byte budget exceeded (" +
                             std::to_string(live_) + " live, " + std::to_string(bytes) + " requested, " +
                             std::to_string(limit_) + " limit)");
  if (parent_) parent_->reserve(bytes);
  live_ += bytes;
  peak_ = std::max(peak_, live_);
}

void ByteBudget::release(size_t bytes) noexcept {
  {
    std::lock_guard lock(mutex_);
    live_ -= bytes;
  }
  if (parent_) parent_->release(bytes);
}

ByteBudget::Lease::Lease(std::shared_ptr<ByteBudget> budget, size_t bytes)
    : budget_(std::move(budget)), bytes_(bytes) {
  if (budget_) budget_->reserve(bytes_);
}

ByteBudget::Lease& ByteBudget::Lease::operator=(Lease&& other) noexcept {
  if (this != &other) {
    reset();
    budget_ = std::move(other.budget_);
    bytes_ = other.bytes_;
  }
  return *this;
}

ByteBudget::Lease::~Lease() { reset(); }

void ByteBudget::Lease::reset() {
  if (auto budget = std::move(budget_)) budget->release(bytes_);
}

namespace {
thread_local std::shared_ptr<ByteBudget> current_inference_budget;
}

const std::shared_ptr<ByteBudget>& inference_budget() { return current_inference_budget; }

InferenceBudgetScope::InferenceBudgetScope(std::shared_ptr<ByteBudget> account)
    : prior_(std::exchange(current_inference_budget, std::move(account))) {}

InferenceBudgetScope::~InferenceBudgetScope() { current_inference_budget = std::move(prior_); }

size_t page_aligned_bytes(size_t bytes) {
  static const size_t page = static_cast<size_t>(::getpagesize());
  LK_CHECK(bytes <= std::numeric_limits<size_t>::max() - (page - 1), "inference allocation size overflow");
  return (bytes + page - 1) / page * page;
}

#if !defined(LOKAHI_WITH_METAL)
namespace detail {
ThermalState sample_darwin_thermal_state() { return ThermalState::nominal; }
}  // namespace detail
#endif

LokahiPolicy LokahiPolicy::from_objective(PolicyObjective objective, uint64_t ram_budget_bytes,
                                          uint64_t ssd_budget_bytes) {
  LokahiPolicy p;
  p.ram_budget_bytes = ram_budget_bytes;
  p.ssd_budget_bytes = ssd_budget_bytes;
  p.objective = objective;
  switch (objective) {
    case PolicyObjective::max_speed:
      p.w_ram = 0.10f;
      p.w_ssd = 0.10f;
      p.w_speed = 0.80f;
      break;
    case PolicyObjective::balanced:
      p.w_ram = 0.34f;
      p.w_ssd = 0.33f;
      p.w_speed = 0.33f;
      break;
    case PolicyObjective::min_ram:
      p.w_ram = 0.80f;
      p.w_ssd = 0.10f;
      p.w_speed = 0.10f;
      break;
    case PolicyObjective::min_storage:
      p.w_ram = 0.15f;
      p.w_ssd = 0.75f;
      p.w_speed = 0.10f;
      break;
    case PolicyObjective::custom:
      break;
  }
  return p;
}

LokahiPolicy LokahiPolicy::normalized() const {
  if (objective != PolicyObjective::custom) {
    return from_objective(objective, ram_budget_bytes, ssd_budget_bytes);
  }
  LK_CHECK(std::isfinite(w_ram) && std::isfinite(w_ssd) && std::isfinite(w_speed),
           "governor policy weights must be finite");
  LK_CHECK(w_ram >= 0.0f && w_ssd >= 0.0f && w_speed >= 0.0f,
           "governor policy weights must be non-negative");
  const float sum = w_ram + w_ssd + w_speed;
  LK_CHECK(sum > 0.0f, "governor custom policy weights must have a positive sum");
  LokahiPolicy out = *this;
  out.w_ram = w_ram / sum;
  out.w_ssd = w_ssd / sum;
  out.w_speed = w_speed / sum;
  return out;
}

namespace {

#if defined(__APPLE__)
class DarwinPressureMonitor {
 public:
  static DarwinPressureMonitor& instance() {
    static DarwinPressureMonitor monitor;
    return monitor;
  }

  MemoryPressure pressure() const noexcept {
    return static_cast<MemoryPressure>(pressure_.load(std::memory_order_relaxed));
  }

 private:
  DarwinPressureMonitor() {
    queue_ = dispatch_queue_create("com.commoncompute.lokahi.governor.memory", DISPATCH_QUEUE_SERIAL);
    if (!queue_) return;
    source_ = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
        queue_);
    if (!source_) return;
    dispatch_source_set_event_handler(source_, ^{
      const unsigned long flags = dispatch_source_get_data(source_);
      if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) {
        pressure_.store(static_cast<uint8_t>(MemoryPressure::critical), std::memory_order_relaxed);
      } else if (flags & DISPATCH_MEMORYPRESSURE_WARN) {
        pressure_.store(static_cast<uint8_t>(MemoryPressure::warn), std::memory_order_relaxed);
      } else if (flags & DISPATCH_MEMORYPRESSURE_NORMAL) {
        pressure_.store(static_cast<uint8_t>(MemoryPressure::normal), std::memory_order_relaxed);
      }
    });
    dispatch_resume(source_);
  }

  ~DarwinPressureMonitor() {
    if (source_) {
      dispatch_source_cancel(source_);
      dispatch_release(source_);
    }
    if (queue_) dispatch_release(queue_);
  }

  dispatch_queue_t queue_ = nullptr;
  dispatch_source_t source_ = nullptr;
  std::atomic<uint8_t> pressure_{static_cast<uint8_t>(MemoryPressure::normal)};
};
#endif

uint64_t sample_process_footprint_bytes() {
#if defined(__APPLE__)
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return static_cast<uint64_t>(info.phys_footprint);
  }
#endif
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
    return static_cast<uint64_t>(usage.ru_maxrss);
#else
    return static_cast<uint64_t>(usage.ru_maxrss) * 1024ull;
#endif
  }
  return 0;
}

#if defined(__APPLE__)
uint64_t sample_darwin_available_memory_bytes() {
#if !TARGET_OS_OSX
  return static_cast<uint64_t>(os_proc_available_memory());
#else
  vm_size_t page_size = 0;
  if (host_page_size(mach_host_self(), &page_size) != KERN_SUCCESS || page_size == 0) {
    page_size = static_cast<vm_size_t>(::getpagesize());
  }
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) ==
      KERN_SUCCESS) {
    const uint64_t avail_pages =
        static_cast<uint64_t>(vm.free_count) + static_cast<uint64_t>(vm.inactive_count) +
        static_cast<uint64_t>(vm.speculative_count);
    return avail_pages * static_cast<uint64_t>(page_size);
  }
  return 0;
#endif
}
#endif

}  // namespace

SystemTelemetry sample_system_telemetry() {
  SystemTelemetry t;
  t.process_rss_bytes = sample_process_footprint_bytes();
#if defined(__APPLE__)
  t.proc_available_memory_bytes = sample_darwin_available_memory_bytes();
  t.memory_pressure = DarwinPressureMonitor::instance().pressure();
  t.thermal_state = detail::sample_darwin_thermal_state();
  t.has_live_os_telemetry = true;
#endif
  return t;
}

RuntimeGovernor::RuntimeGovernor(LokahiPolicy policy, std::shared_ptr<ByteBudget> ram_budget,
                                 std::shared_ptr<ByteBudget> ssd_budget)
    : policy_(policy.normalized()), ram_budget_(std::move(ram_budget)), ssd_budget_(std::move(ssd_budget)) {}

LokahiPolicy RuntimeGovernor::policy() const {
  std::lock_guard lock(mutex_);
  return policy_;
}

bool RuntimeGovernor::set_policy(const LokahiPolicy& policy) {
  const LokahiPolicy next = policy.normalized();
  std::lock_guard lock(mutex_);
  const size_t ram_limit = next.ram_budget_bytes > std::numeric_limits<size_t>::max()
                               ? std::numeric_limits<size_t>::max()
                               : static_cast<size_t>(next.ram_budget_bytes);
  const size_t ssd_limit = next.ssd_budget_bytes > std::numeric_limits<size_t>::max()
                               ? std::numeric_limits<size_t>::max()
                               : static_cast<size_t>(next.ssd_budget_bytes);
  const size_t prev_ram = policy_.ram_budget_bytes > std::numeric_limits<size_t>::max()
                              ? std::numeric_limits<size_t>::max()
                              : static_cast<size_t>(policy_.ram_budget_bytes);
  if (ram_budget_ && !ram_budget_->set_limit(ram_limit)) return false;
  if (ssd_budget_ && !ssd_budget_->set_limit(ssd_limit)) {
    if (ram_budget_) (void)ram_budget_->set_limit(prev_ram);
    return false;
  }
  policy_ = next;
  return true;
}

void RuntimeGovernor::set_target_policy(const LokahiPolicy& policy) {
  const LokahiPolicy next = policy.normalized();
  std::lock_guard lock(mutex_);
  policy_ = next;
  const size_t ram_limit = next.ram_budget_bytes > std::numeric_limits<size_t>::max()
                               ? std::numeric_limits<size_t>::max()
                               : static_cast<size_t>(next.ram_budget_bytes);
  const size_t ssd_limit = next.ssd_budget_bytes > std::numeric_limits<size_t>::max()
                               ? std::numeric_limits<size_t>::max()
                               : static_cast<size_t>(next.ssd_budget_bytes);
  // Best-effort immediate tighten; if live leases exceed the new slider value,
  // ByteBudget preserves live leases and Service drains Warm/Active until it fits.
  if (ram_budget_) (void)ram_budget_->set_limit(ram_limit);
  if (ssd_budget_) (void)ssd_budget_->set_limit(ssd_limit);
}

void RuntimeGovernor::record_nvme_read(uint64_t bytes, double seconds) {
  if (bytes == 0 || !(seconds > 0.0) || !std::isfinite(seconds)) return;
  const double sample_gb_s = (static_cast<double>(bytes) / 1e9) / seconds;
  std::lock_guard lock(mutex_);
  nvme_read_gb_s_ = nvme_read_gb_s_ == 0.0 ? sample_gb_s : (0.7 * nvme_read_gb_s_ + 0.3 * sample_gb_s);
}

double RuntimeGovernor::nvme_read_gb_s() const {
  std::lock_guard lock(mutex_);
  return nvme_read_gb_s_;
}

GovernorDecision RuntimeGovernor::evaluate(const LokahiPolicy& raw_policy, const SystemTelemetry& t) {
  const LokahiPolicy p = raw_policy.normalized();
  GovernorDecision d;

  // Compute effective RAM ceiling: never exceed the explicit budget, and when live OS
  // headroom is known, also respect live_ram + proc_available_memory.
  uint64_t effective_ram = p.ram_budget_bytes;
  if (t.has_live_os_telemetry && t.proc_available_memory_bytes > 0) {
    const uint64_t os_ceiling = (t.live_ram_bytes > std::numeric_limits<uint64_t>::max() - t.proc_available_memory_bytes)
                                    ? std::numeric_limits<uint64_t>::max()
                                    : (t.live_ram_bytes + t.proc_available_memory_bytes);
    effective_ram = std::min(effective_ram, os_ceiling);
  }
  d.effective_ram_budget_bytes = effective_ram;

  const bool ram_limited = effective_ram != std::numeric_limits<uint64_t>::max();
  const double ram_ratio =
      (ram_limited && effective_ram > 0) ? (static_cast<double>(t.live_ram_bytes) / static_cast<double>(effective_ram))
                                         : 0.0;
  const bool ssd_forbidden = p.ssd_budget_bytes == 0;
  const bool ssd_has_headroom = !ssd_forbidden && t.live_ssd_bytes < p.ssd_budget_bytes;
  const bool ram_critical = (t.memory_pressure == MemoryPressure::critical) || (ram_limited && ram_ratio >= 0.90);
  const bool ram_high = ram_critical || (t.memory_pressure == MemoryPressure::warn) || (ram_limited && ram_ratio >= 0.72);
  const bool ram_moderate = ram_high || (ram_limited && ram_ratio >= 0.50);

  // Storage policy: zero SSD budget or strong min_storage forbids persistent ANE caches.
  d.allow_ane_cache = !ssd_forbidden && p.objective != PolicyObjective::min_storage && p.w_ssd < 0.65f;

  // KV precision & FP16 tail length.
  if (ram_critical || p.objective == PolicyObjective::min_ram || p.w_ram >= 0.65f) {
    d.kv_tier = KvTier::tq2_5;
    d.fp16_tail_tokens = ram_critical ? 16u : 32u;
  } else if (ram_high || (p.w_ram >= 0.30f && ram_moderate)) {
    d.kv_tier = KvTier::tq3_5;
    d.fp16_tail_tokens = 32u;
  } else if (p.objective == PolicyObjective::max_speed || p.w_speed >= 0.65f) {
    d.kv_tier = KvTier::fp16;
    d.fp16_tail_tokens = 128u;
  } else {
    d.kv_tier = ram_moderate ? KvTier::tq3_5 : KvTier::fp16;
    d.fp16_tail_tokens = 64u;
  }

  // Cold KV spill vs drop between steps.
  if (ram_critical) {
    d.spill_cold_kv = ssd_has_headroom;
    d.drop_cold_kv = !ssd_has_headroom;
  } else if (ram_high && ssd_has_headroom && p.w_ssd < 0.65f) {
    d.spill_cold_kv = true;
    d.drop_cold_kv = false;
  } else {
    d.spill_cold_kv = false;
    d.drop_cold_kv = false;
  }

  // Bounded video frame-batch chunk size and spatial pixel cap inside workspace budget.
  if (ram_critical) {
    d.max_video_frames = 32u;
    d.max_video_pixels = 256u * 256u;
  } else if (ram_high || p.w_ram >= 0.65f) {
    d.max_video_frames = 64u;
    d.max_video_pixels = 384u * 384u;
  } else if (ram_moderate) {
    d.max_video_frames = 128u;
    d.max_video_pixels = 0u;
  } else {
    d.max_video_frames = 256u;
    d.max_video_pixels = 0u;
  }

  // Speculative drafting policy under memory & thermal pressure.
  if (t.thermal_state == ThermalState::critical || ram_critical) {
    d.draft_mode = DraftMode::none;
  } else if (t.thermal_state == ThermalState::serious) {
    d.draft_mode = d.allow_ane_cache ? DraftMode::ane_draft : DraftMode::none;
  } else if (ram_high || p.w_ram >= 0.65f) {
    d.draft_mode = DraftMode::prompt_lookup;
  } else if (p.objective == PolicyObjective::max_speed || p.w_speed >= 0.65f) {
    d.draft_mode = DraftMode::mtp;
  } else {
    d.draft_mode = DraftMode::prompt_lookup;
  }

  // New request admission: refuse when at/over effective RAM budget or critical OS pressure
  // with < 256 MiB available.
  constexpr uint64_t kMinAdmissionHeadroom = 256ull * 1024ull * 1024ull;
  if (ram_limited && t.live_ram_bytes >= effective_ram) {
    d.admit_new_request = false;
  } else if (t.memory_pressure == MemoryPressure::critical &&
             (!t.has_live_os_telemetry || t.proc_available_memory_bytes < kMinAdmissionHeadroom)) {
    d.admit_new_request = false;
  } else {
    d.admit_new_request = true;
  }

  return d;
}

GovernorDecision RuntimeGovernor::evaluate(const SystemTelemetry& telemetry) const {
  LokahiPolicy p;
  double nvme = 0.0;
  {
    std::lock_guard lock(mutex_);
    p = policy_;
    nvme = nvme_read_gb_s_;
  }
  SystemTelemetry merged = telemetry;
  if (merged.nvme_read_gb_s == 0.0) merged.nvme_read_gb_s = nvme;
  return evaluate(p, merged);
}

GovernorDecision RuntimeGovernor::evaluate_live() const {
  SystemTelemetry t = sample_system_telemetry();
  if (ram_budget_) t.live_ram_bytes = ram_budget_->live();
  if (ssd_budget_) t.live_ssd_bytes = ssd_budget_->live();
  return evaluate(t);
}

CapacityPlan RuntimeGovernor::plan_capacity(const LokahiPolicy& raw_policy, const CapacitySnapshot& snap,
                                            const SystemTelemetry& telemetry) {
  const uint64_t min_ssd_reserve = snap.internal_ssd_reserve_bytes;
  const LokahiPolicy p = raw_policy.normalized();
  const GovernorDecision d = evaluate(p, telemetry);

  CapacityPlan plan;
  plan.target_kv_tier = d.kv_tier;
  plan.fp16_tail_tokens = d.fp16_tail_tokens;
  const uint32_t slot_cap = std::max<uint32_t>(1, snap.max_slots);

  // Enforce both explicit ssd_budget_bytes and the internal-SSD free-space reserve (default 40 GiB).
  uint64_t usable_ssd_cap = p.ssd_budget_bytes;
  if (snap.internal_ssd_free_bytes != std::numeric_limits<uint64_t>::max()) {
    const uint64_t free_above_reserve =
        snap.internal_ssd_free_bytes > min_ssd_reserve
            ? (snap.internal_ssd_free_bytes - min_ssd_reserve)
            : 0ull;
    const uint64_t reserve_cap =
        (snap.cold_ssd_bytes > std::numeric_limits<uint64_t>::max() - free_above_reserve)
            ? std::numeric_limits<uint64_t>::max()
            : (snap.cold_ssd_bytes + free_above_reserve);
    usable_ssd_cap = std::min(usable_ssd_cap, reserve_cap);
  }
  if (snap.cold_ssd_bytes > usable_ssd_cap) {
    plan.evict_cold_ssd_bytes = snap.cold_ssd_bytes - usable_ssd_cap;
  }
  const uint64_t ssd_headroom =
      usable_ssd_cap > snap.cold_ssd_bytes ? (usable_ssd_cap - snap.cold_ssd_bytes) : 0ull;

  const uint64_t effective_ram = d.effective_ram_budget_bytes;
  const bool ram_limited = effective_ram != std::numeric_limits<uint64_t>::max();

  const bool moe_elastic = snap.expert_row_bytes > 0 && snap.min_expert_slots > 0 &&
                           snap.max_expert_slots >= snap.min_expert_slots;
  const uint64_t min_expert_bytes =
      moe_elastic ? (static_cast<uint64_t>(snap.min_expert_slots) * snap.expert_row_bytes) : 0ull;
  const uint64_t min_required_weights =
      moe_elastic
          ? ((snap.pinned_backbone_bytes > std::numeric_limits<uint64_t>::max() - min_expert_bytes)
                 ? std::numeric_limits<uint64_t>::max()
                 : (snap.pinned_backbone_bytes + min_expert_bytes))
          : snap.weight_bytes;

  // If the user's RAM slider drops below the minimum un-shrinkable weights
  // (full weights for dense models, or pinned backbone + minimum expert working
  // set for elastic MoE models), signal unload_required and reclaim Warm KV.
  if (ram_limited && effective_ram < min_required_weights) {
    plan.max_active_chats = 0;
    plan.admit_now = false;
    plan.unload_required = true;
    plan.warm_budget_bytes = 0;
    plan.evict_warm_to_ssd_bytes = std::min(snap.warm_kv_bytes, ssd_headroom);
    plan.drop_warm_bytes = snap.warm_kv_bytes - plan.evict_warm_to_ssd_bytes;
    if (moe_elastic) plan.target_expert_slots = snap.min_expert_slots;
    return plan;
  }

  const double stall_ratio =
      (snap.measured_step_ms > 0.0 && snap.avg_io_stall_ms > 0.0)
          ? std::clamp(snap.avg_io_stall_ms / snap.measured_step_ms, 0.0, 1.0)
          : 0.0;

  // Dynamic elastic MoE ExpertCache sizing across (w_ram, w_ssd, w_speed),
  // phase-aware prefill workspace reservation, pressure response, and stall feedback.
  uint64_t planned_weight_bytes = snap.weight_bytes;
  if (moe_elastic) {
    if (telemetry.memory_pressure == MemoryPressure::critical) {
      plan.target_expert_slots = snap.min_expert_slots;
    } else if (!ram_limited) {
      if (p.objective == PolicyObjective::min_ram || p.w_ram >= 0.65f) {
        const uint64_t span = snap.max_expert_slots - snap.min_expert_slots;
        plan.target_expert_slots = static_cast<uint32_t>(snap.min_expert_slots + span / 5ull);
      } else if (telemetry.memory_pressure == MemoryPressure::warn) {
        const uint64_t span = snap.max_expert_slots - snap.min_expert_slots;
        plan.target_expert_slots = static_cast<uint32_t>(snap.min_expert_slots + (span * 2ull) / 5ull);
      } else {
        plan.target_expert_slots = snap.max_expert_slots;
      }
    } else {
      const uint64_t soft_total =
          (effective_ram / 100ull) * 85ull + ((effective_ram % 100ull) * 85ull) / 100ull;
      const uint64_t ram_pool =
          soft_total > snap.pinned_backbone_bytes ? (soft_total - snap.pinned_backbone_bytes) : 0ull;
      const uint64_t hard_pool =
          effective_ram > snap.pinned_backbone_bytes ? (effective_ram - snap.pinned_backbone_bytes) : 0ull;
      const uint64_t prefill_workspace =
          snap.is_prefill_phase
              ? ((effective_ram / 100ull) * 12ull + ((effective_ram % 100ull) * 12ull) / 100ull)
              : 0ull;
      const uint64_t reserved_active = snap.active_kv_bytes + prefill_workspace;
      const uint64_t pool_after_active =
          ram_pool > reserved_active ? (ram_pool - reserved_active) : 0ull;
      const uint64_t hard_after_active =
          hard_pool > snap.active_kv_bytes ? (hard_pool - snap.active_kv_bytes) : 0ull;
      const uint64_t max_affordable_bytes = std::max(min_expert_bytes, hard_after_active);

      double expert_share = std::clamp(
          0.15 + 0.80 * static_cast<double>(p.w_speed) + 0.65 * static_cast<double>(p.w_ssd) -
              0.10 * static_cast<double>(p.w_ram),
          0.15, 0.92);
      if (telemetry.memory_pressure == MemoryPressure::warn) {
        expert_share *= 0.65;
      } else if (stall_ratio > 0.30 && p.objective != PolicyObjective::min_ram && p.w_ram < 0.65f) {
        // SSD expert-miss stalls dominate step time: prioritize ExpertCache ahead of Warm KV.
        expert_share = std::min(0.95, expert_share + 0.25);
      }

      const uint64_t desired_expert_bytes =
          static_cast<uint64_t>(static_cast<double>(pool_after_active) * expert_share);
      const uint64_t clamped_bytes = std::clamp(desired_expert_bytes, min_expert_bytes, max_affordable_bytes);
      const uint64_t raw_slots = clamped_bytes / snap.expert_row_bytes;
      plan.target_expert_slots = static_cast<uint32_t>(
          std::clamp<uint64_t>(raw_slots, snap.min_expert_slots, snap.max_expert_slots));
    }
    const uint64_t target_expert_bytes =
        static_cast<uint64_t>(plan.target_expert_slots) * snap.expert_row_bytes;
    planned_weight_bytes =
        (snap.pinned_backbone_bytes > std::numeric_limits<uint64_t>::max() - target_expert_bytes)
            ? std::numeric_limits<uint64_t>::max()
            : (snap.pinned_backbone_bytes + target_expert_bytes);
  }

  // Enable MTP drafting when supported, cool/normal pressure, and either MAX_SPEED
  // or SSD-bound MoE decode where drafting amortizes cold expert fetches.
  if (snap.supports_mtp && telemetry.memory_pressure == MemoryPressure::normal &&
      (telemetry.thermal_state == ThermalState::nominal || telemetry.thermal_state == ThermalState::fair)) {
    plan.enable_mtp = (d.draft_mode == DraftMode::mtp) ||
                      (moe_elastic && stall_ratio > 0.30 && p.w_speed >= 0.30f);
  }

  // Compute usable KV RAM ceiling (85% of effective RAM minus planned resident weights when bounded).
  uint64_t usable_kv_ram = std::numeric_limits<uint64_t>::max();
  if (ram_limited) {
    const uint64_t soft_cap = (effective_ram / 100ull) * 85ull + ((effective_ram % 100ull) * 85ull) / 100ull;
    const uint64_t hard_kv_ram =
        effective_ram > planned_weight_bytes ? (effective_ram - planned_weight_bytes) : 0ull;
    usable_kv_ram =
        soft_cap > planned_weight_bytes ? (soft_cap - planned_weight_bytes) : (hard_kv_ram / 2ull);
  }

  // Estimate incoming request KV footprint.
  const uint64_t incoming_tokens = snap.incoming_new_tokens + snap.incoming_max_output_tokens;
  const uint64_t req_kv = (snap.kv_bytes_per_token > 0 &&
                           incoming_tokens > std::numeric_limits<uint64_t>::max() / snap.kv_bytes_per_token)
                              ? std::numeric_limits<uint64_t>::max()
                              : (incoming_tokens * snap.kv_bytes_per_token + snap.recurrent_state_bytes);

  // 1. Memory bound on active concurrency.
  uint32_t n_mem = slot_cap;
  if (ram_limited) {
    const uint64_t per_chat_kv = std::max<uint64_t>(
        req_kv, snap.avg_active_context_tokens * snap.kv_bytes_per_token + snap.recurrent_state_bytes);
    if (per_chat_kv > 0) {
      n_mem = static_cast<uint32_t>(std::clamp<uint64_t>(usable_kv_ram / per_chat_kv, 1ull, slot_cap));
    }
  }

  // 2. Pressure & thermal bound on active concurrency.
  uint32_t n_pressure = slot_cap;
  if (telemetry.memory_pressure == MemoryPressure::critical || telemetry.thermal_state == ThermalState::critical) {
    n_pressure = 0;
  } else if (telemetry.memory_pressure == MemoryPressure::warn || telemetry.thermal_state == ThermalState::serious) {
    n_pressure = std::max<uint32_t>(1, slot_cap / 2);
  }

  // 3. SLA / memory-bandwidth roofline bound on active concurrency.
  uint32_t n_sla = slot_cap;
  if (snap.min_decode_tok_s > 0.0 && snap.measured_step_ms > 0.0 && snap.active_chats >= 1) {
    const double kv_per_chat =
        static_cast<double>(snap.avg_active_context_tokens) * static_cast<double>(snap.kv_bytes_per_token);
    const double cur_bytes = std::max(1.0, static_cast<double>(planned_weight_bytes) +
                                               static_cast<double>(snap.active_chats) * kv_per_chat);
    const double next_bytes = static_cast<double>(planned_weight_bytes) +
                              static_cast<double>(snap.active_chats + 1) * kv_per_chat;
    const double est_next_ms = snap.measured_step_ms * (next_bytes / cur_bytes);
    if (est_next_ms > 0.0 && (1000.0 / est_next_ms) < snap.min_decode_tok_s) {
      n_sla = snap.active_chats;
    }
  }

  const uint32_t target_active = std::min({n_mem, n_sla, n_pressure, slot_cap});
  plan.max_active_chats = target_active;

  // Admission decision for the next queued chat.
  const bool under_slot_limit = snap.active_chats < target_active;
  const uint64_t hard_kv_headroom =
      (ram_limited && effective_ram > planned_weight_bytes) ? (effective_ram - planned_weight_bytes) : 0ull;
  const bool fits_kv = !ram_limited ||
                       (snap.active_kv_bytes <= usable_kv_ram && req_kv <= usable_kv_ram - snap.active_kv_bytes) ||
                       (snap.active_chats == 0 && req_kv <= hard_kv_headroom);
  plan.admit_now = d.admit_new_request && under_slot_limit && fits_kv;

  // Warm pool budget = remaining usable KV RAM after active + admitted request.
  const uint64_t reserved_active = snap.active_kv_bytes + (plan.admit_now ? req_kv : 0ull);
  if (!ram_limited) {
    plan.warm_budget_bytes = std::numeric_limits<uint64_t>::max();
  } else {
    plan.warm_budget_bytes = usable_kv_ram > reserved_active ? (usable_kv_ram - reserved_active) : 0ull;
  }

  if (snap.warm_kv_bytes > plan.warm_budget_bytes) {
    const uint64_t excess = snap.warm_kv_bytes - plan.warm_budget_bytes;
    plan.evict_warm_to_ssd_bytes = std::min(excess, ssd_headroom);
    plan.drop_warm_bytes = excess - plan.evict_warm_to_ssd_bytes;
  }

  return plan;
}

CapacityPlan RuntimeGovernor::plan_capacity(const CapacitySnapshot& snap, const SystemTelemetry& telemetry) const {
  LokahiPolicy p;
  {
    std::lock_guard lock(mutex_);
    p = policy_;
  }
  return plan_capacity(p, snap, telemetry);
}

CapacityPlan RuntimeGovernor::plan_capacity_live(const CapacitySnapshot& snap) const {
  SystemTelemetry t = sample_system_telemetry();
  if (ram_budget_) t.live_ram_bytes = ram_budget_->live();
  if (ssd_budget_) t.live_ssd_bytes = ssd_budget_->live();
  return plan_capacity(snap, t);
}

}  // namespace lokahi
