#include "governor.h"

#include <algorithm>
#include <limits>
#include <unistd.h>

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

}  // namespace lokahi
