#pragma once

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace lokahi {

// Stores immutable packed KV bytes in an existing private SSD directory.
// A digest identifies only bytes. The radix cache owns token and layout identity.
class ByteBudget;
class KvSpillStore {
 public:
  struct PackedStorage {
    size_t payload_bytes;
    size_t limit_bytes;
  };
  explicit KvSpillStore(const std::filesystem::path& directory,
                        size_t mapped_budget_bytes = std::numeric_limits<size_t>::max(),
                        std::shared_ptr<ByteBudget> shared_mapped_budget = {});
  ~KvSpillStore();
  bool set_mapped_budget(size_t bytes) const;
  // Durable logical payload bytes in this directory, shared by cooperating
  // stores and processes. A rejected reduction preserves the prior ceiling.
  PackedStorage packed_storage() const;
  bool set_packed_budget(size_t bytes) const;
  KvSpillStore(const KvSpillStore&) = delete;
  KvSpillStore& operator=(const KvSpillStore&) = delete;

  // Return an aligned lease on immutable, unlinked scratch data. Its last owner unmaps it.
  std::shared_ptr<const std::byte[]> map_page(std::span<const std::byte> padded, size_t alignment) const;
  // Write the rows in order and zero-pad the file to allocation bytes.
  std::shared_ptr<const std::byte[]> map_rows(std::span<const std::span<const std::byte>> rows,
                                              size_t allocation, size_t alignment) const;
  // Bytes actually returned by pread, including verification and partial reads.
  size_t bytes_read() const { return bytes_read_.load(std::memory_order_relaxed); }
  std::string write(std::span<const std::byte> packed) const;
  static std::string content_digest(std::span<const std::byte> payload);
  std::vector<std::string> write_pages(std::span<const std::span<const std::byte>> pages) const;
  void read(std::string_view digest, std::span<std::byte> packed) const;
  // For small content-addressed descriptors whose size is learned from disk.
  std::vector<std::byte> read_bounded(std::string_view digest, size_t max_bytes) const;
  // Return false for a different resident encoding. A matching lease still
  // requires a readable, byte-identical file before it can be restored.
  bool verify_resident(std::string_view digest, std::span<const std::byte> resident) const;

 private:
  mutable std::atomic<size_t> bytes_read_{0};
  int directory_ = -1;
  std::shared_ptr<ByteBudget> mapped_budget_;
};

}  // namespace lokahi
