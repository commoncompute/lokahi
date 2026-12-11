// Tenant-isolated 2-tier parked conversation cache (Warm RAM + Encrypted Cold SSD).
//
// Security model:
//  - Every entry is strictly scoped by an opaque `namespace_id` (never shared across tenants).
//  - Requests without a namespace_id (or sealed jobs) are never cached.
//  - Cold SSD entries are encrypted with a per-entry RAM-only 256-bit key (AES-256-CTR +
//    HMAC-SHA256 Encrypt-then-MAC on Apple platforms). Keys never touch disk or Keychain.
//  - Eviction, TTL expiry, explicit session close, or shutdown wipes the RAM key
//    (cryptographic erasure), overwrites the file with zeros, truncates to 0, and unlinks it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace lokahi {

// Wipes memory in a way the compiler cannot optimize away.
void secure_wipe(void* ptr, size_t bytes) noexcept;

// Per-session ephemeral 256-bit encryption + 256-bit MAC key living strictly in RAM.
class EphemeralSpillCipher {
 public:
  EphemeralSpillCipher();
  ~EphemeralSpillCipher();
  EphemeralSpillCipher(const EphemeralSpillCipher&) = delete;
  EphemeralSpillCipher& operator=(const EphemeralSpillCipher&) = delete;

  // Returns [16-byte random IV | ciphertext | 32-byte HMAC-SHA256(IV || ciphertext)].
  std::vector<std::byte> seal(std::span<const std::byte> plaintext) const;
  // Verifies HMAC in constant time before decrypting; throws Error on tamper or wiped key.
  std::vector<std::byte> open(std::span<const std::byte> sealed) const;

  void wipe() noexcept;
  bool wiped() const noexcept { return wiped_; }

 private:
  std::array<uint8_t, 32> enc_key_{};
  std::array<uint8_t, 32> mac_key_{};
  bool wiped_ = false;
};

// Private SSD directory for ephemeral encrypted KV spill blobs.
// Sets F_NOCACHE on file descriptors, excludes the directory from macOS Time Machine,
// sweeps crash leftovers on startup, and zero-overwrites + truncates + unlinks on erase.
class EncryptedSpillDir {
 public:
  explicit EncryptedSpillDir(const std::filesystem::path& directory);
  ~EncryptedSpillDir();
  EncryptedSpillDir(const EncryptedSpillDir&) = delete;
  EncryptedSpillDir& operator=(const EncryptedSpillDir&) = delete;

  std::string write_encrypted(const EphemeralSpillCipher& cipher, std::span<const std::byte> plaintext) const;
  std::vector<std::byte> read_encrypted(const EphemeralSpillCipher& cipher, std::string_view filename) const;
  void secure_erase(std::string_view filename) const noexcept;
  const std::filesystem::path& path() const noexcept { return directory_; }

 private:
  std::filesystem::path directory_;
  int dir_fd_ = -1;
};

struct ConversationCacheStats {
  size_t warm_chats = 0;
  size_t cold_chats = 0;
  size_t warm_bytes = 0;
  size_t cold_bytes = 0;
};

struct ConversationLookup {
  size_t matched_tokens = 0;
  bool was_cold = false;
  std::vector<std::byte> payload;
};

class ConversationCache {
 public:
  // If `spill_directory` is empty, the cache runs in RAM-only Warm mode (no disk writes).
  explicit ConversationCache(const std::filesystem::path& spill_directory = {});
  ~ConversationCache();
  ConversationCache(const ConversationCache&) = delete;
  ConversationCache& operator=(const ConversationCache&) = delete;

  bool has_cold_store() const noexcept { return spill_ != nullptr; }

  // Parks a completed conversation turn in Tier 1 Warm RAM.
  // Empty `namespace_id` or empty `tokens` is a no-op (fail-closed privacy).
  // When `conversation_id` is non-empty, supersedes any earlier parked turn for
  // `(namespace_id, conversation_id)` while leaving sibling conversations intact.
  void park_warm(std::string_view namespace_id, std::span<const int32_t> tokens,
                 std::vector<std::byte> payload, std::string_view conversation_id = {});

  // Finds the longest prefix match strictly inside `namespace_id`.
  // When `allow_partial_prefix` is false (e.g. hybrid recurrent models), only full
  // entry prefixes (`matched == entry.tokens.size()`) are eligible; when true (pure
  // attention models), any shared prefix (`matched >= 1`) can be restored and truncated.
  // If the match is Cold on SSD, decrypts and verifies it into RAM before returning.
  std::optional<ConversationLookup> lookup_longest_prefix(std::string_view namespace_id,
                                                          std::span<const int32_t> prompt_tokens,
                                                          bool allow_partial_prefix = false,
                                                          std::string_view conversation_id = {});

  // Demotes LRU Warm entries to encrypted Cold SSD until at least `target_bytes` of RAM
  // are freed (or no Warm entries remain / no spill dir is configured). Returns bytes freed.
  size_t demote_lru_warm_to_cold(size_t target_bytes);

  // Wipes and drops LRU Warm entries from RAM (used when ssd_budget_bytes == 0).
  size_t drop_lru_warm(size_t target_bytes);

  // Cryptographically erases, zero-overwrites, and unlinks LRU Cold entries on SSD.
  size_t evict_lru_cold(size_t target_bytes);

  // Expires and securely erases all Warm and Cold entries idle longer than `ttl_seconds`.
  size_t expire_idle(double ttl_seconds);

  // Immediately wipes and securely erases every Warm and Cold entry for `namespace_id`.
  size_t erase_namespace(std::string_view namespace_id);

  // Securely wipes and erases all entries (called on shutdown / drain).
  void clear();

  ConversationCacheStats stats() const;

 private:
  enum class Tier : uint8_t { Warm = 0, Cold = 1 };

  struct Entry {
    std::string namespace_id;
    std::string conversation_id;
    std::vector<int32_t> tokens;
    Tier tier = Tier::Warm;
    std::vector<std::byte> warm_payload;
    std::unique_ptr<EphemeralSpillCipher> cold_cipher;
    std::string cold_file;
    size_t cold_bytes = 0;
    double last_used_seconds = 0.0;
  };

  void erase_entry_locked(std::list<Entry>::iterator it) noexcept;

  mutable std::mutex mutex_;
  std::unique_ptr<EncryptedSpillDir> spill_;
  // Front = most recently used, back = least recently used.
  std::list<Entry> entries_;
  size_t warm_chats_ = 0;
  size_t cold_chats_ = 0;
  size_t warm_bytes_ = 0;
  size_t cold_bytes_ = 0;
};

}  // namespace lokahi
