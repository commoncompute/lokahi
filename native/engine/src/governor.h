// Byte reservations for native resources whose leases can outlive the decoder.
#pragma once

#include <cstddef>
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

}  // namespace lokahi
