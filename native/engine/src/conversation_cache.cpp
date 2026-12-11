#define __STDC_WANT_LIB_EXT1__ 1

#include "conversation_cache.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <random>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <CommonCrypto/CommonCryptor.h>
#include <CommonCrypto/CommonHMAC.h>
#include <stdlib.h>
#include <sys/xattr.h>
#endif

#include "common.h"

namespace lokahi {

void secure_wipe(void* ptr, size_t bytes) noexcept {
  if (!ptr || bytes == 0) return;
#if defined(__APPLE__)
  (void)memset_s(ptr, bytes, 0, bytes);
#else
  volatile unsigned char* p = static_cast<volatile unsigned char*>(ptr);
  while (bytes--) *p++ = 0;
#endif
}

namespace {

constexpr size_t kIvBytes = 16;
constexpr size_t kMacBytes = 32;
constexpr char kSpillSuffix[] = ".lokahi.enc";

void fill_random(uint8_t* dst, size_t n) {
#if defined(__APPLE__)
  arc4random_buf(dst, n);
#else
  std::random_device rd;
  for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint8_t>(rd() & 0xffu);
#endif
}

std::string random_hex_filename() {
  uint8_t raw[16]{};
  fill_random(raw, sizeof(raw));
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(32 + sizeof(kSpillSuffix) - 1);
  for (uint8_t b : raw) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 0x0fu]);
  }
  out.append(kSpillSuffix);
  return out;
}

bool constant_time_equal(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
  uint8_t diff = 0;
  for (size_t i = 0; i < n; ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
  return diff == 0;
}

void write_all_fd(int fd, const uint8_t* data, size_t size) {
  size_t off = 0;
  while (off < size) {
    const ssize_t n = ::pwrite(fd, data + off, size - off, static_cast<off_t>(off));
    if (n < 0) {
      if (errno == EINTR) continue;
      throw Error("conversation_cache: pwrite failed: " + std::string(std::strerror(errno)));
    }
    off += static_cast<size_t>(n);
  }
}

void read_all_fd(int fd, uint8_t* data, size_t size) {
  size_t off = 0;
  while (off < size) {
    const ssize_t n = ::pread(fd, data + off, size - off, static_cast<off_t>(off));
    if (n < 0) {
      if (errno == EINTR) continue;
      throw Error("conversation_cache: pread failed: " + std::string(std::strerror(errno)));
    }
    if (n == 0) throw Error("conversation_cache: unexpected EOF reading encrypted spill");
    off += static_cast<size_t>(n);
  }
}

void overwrite_and_unlink(int dir_fd, const char* name) noexcept {
  if (dir_fd < 0 || !name || !*name) return;
  const int fd = ::openat(dir_fd, name, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
  if (fd >= 0) {
#if defined(F_NOCACHE)
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
    struct stat st{};
    if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
      static constexpr uint8_t kZeros[65536]{};
      size_t remaining = static_cast<size_t>(st.st_size);
      off_t off = 0;
      while (remaining > 0) {
        const size_t chunk = std::min(remaining, sizeof(kZeros));
        const ssize_t wrote = ::pwrite(fd, kZeros, chunk, off);
        if (wrote <= 0) {
          if (wrote < 0 && errno == EINTR) continue;
          break;
        }
        off += wrote;
        remaining -= static_cast<size_t>(wrote);
      }
    }
    (void)::ftruncate(fd, 0);
    ::close(fd);
  }
  (void)::unlinkat(dir_fd, name, 0);
}

#if !defined(__APPLE__)
// Portable non-Apple fallback stream cipher + keyed tag for Linux CI builds.
uint64_t splitmix64(uint64_t& x) noexcept {
  uint64_t z = (x += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

void fallback_xor_stream(const std::array<uint8_t, 32>& key, const uint8_t* iv,
                         const uint8_t* in, uint8_t* out, size_t n) noexcept {
  uint64_t s = 0;
  for (size_t i = 0; i < 32; i += 8) {
    uint64_t w = 0;
    std::memcpy(&w, key.data() + i, 8);
    s ^= splitmix64(w);
  }
  for (size_t i = 0; i < 16; i += 8) {
    uint64_t w = 0;
    std::memcpy(&w, iv + i, 8);
    s ^= splitmix64(w);
  }
  for (size_t i = 0; i < n;) {
    const uint64_t block = splitmix64(s);
    for (size_t b = 0; b < 8 && i < n; ++b, ++i) {
      out[i] = static_cast<uint8_t>(in[i] ^ static_cast<uint8_t>((block >> (8 * b)) & 0xffu));
    }
  }
}

void fallback_mac(const std::array<uint8_t, 32>& key, const uint8_t* data, size_t n, uint8_t out[32]) noexcept {
  uint64_t h[4]{0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull, 0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull};
  for (size_t i = 0; i < 4; ++i) {
    uint64_t kw = 0;
    std::memcpy(&kw, key.data() + i * 8, 8);
    h[i] ^= splitmix64(kw);
  }
  for (size_t i = 0; i < n; ++i) {
    h[i & 3] ^= static_cast<uint64_t>(data[i]) + 0x9e3779b97f4a7c15ull * (i + 1);
    h[i & 3] = splitmix64(h[i & 3]);
  }
  for (size_t i = 0; i < 4; ++i) std::memcpy(out + i * 8, &h[i], 8);
}
#endif

}  // namespace

EphemeralSpillCipher::EphemeralSpillCipher() {
  fill_random(enc_key_.data(), enc_key_.size());
  fill_random(mac_key_.data(), mac_key_.size());
}

EphemeralSpillCipher::~EphemeralSpillCipher() { wipe(); }

void EphemeralSpillCipher::wipe() noexcept {
  secure_wipe(enc_key_.data(), enc_key_.size());
  secure_wipe(mac_key_.data(), mac_key_.size());
  wiped_ = true;
}

std::vector<std::byte> EphemeralSpillCipher::seal(std::span<const std::byte> plaintext) const {
  LK_CHECK(!wiped_, "conversation_cache: cannot encrypt with a wiped ephemeral key");
  std::vector<std::byte> out(kIvBytes + plaintext.size() + kMacBytes);
  auto* raw = reinterpret_cast<uint8_t*>(out.data());
  fill_random(raw, kIvBytes);
  const auto* pt = reinterpret_cast<const uint8_t*>(plaintext.data());
  uint8_t* ct = raw + kIvBytes;

#if defined(__APPLE__)
  if (!plaintext.empty()) {
    CCCryptorRef cryptor = nullptr;
    const CCCryptorStatus st = CCCryptorCreateWithMode(
        kCCEncrypt, kCCModeCTR, kCCAlgorithmAES, ccNoPadding, raw, enc_key_.data(), enc_key_.size(),
        nullptr, 0, 0, kCCModeOptionCTR_BE, &cryptor);
    LK_CHECK(st == kCCSuccess && cryptor != nullptr, "conversation_cache: AES-256-CTR init failed");
    size_t moved = 0;
    const CCCryptorStatus up = CCCryptorUpdate(cryptor, pt, plaintext.size(), ct, plaintext.size(), &moved);
    CCCryptorRelease(cryptor);
    LK_CHECK(up == kCCSuccess && moved == plaintext.size(), "conversation_cache: AES-256-CTR encrypt failed");
  }
  CCHmac(kCCHmacAlgSHA256, mac_key_.data(), mac_key_.size(), raw, kIvBytes + plaintext.size(),
         raw + kIvBytes + plaintext.size());
#else
  fallback_xor_stream(enc_key_, raw, pt, ct, plaintext.size());
  fallback_mac(mac_key_, raw, kIvBytes + plaintext.size(), raw + kIvBytes + plaintext.size());
#endif
  return out;
}

std::vector<std::byte> EphemeralSpillCipher::open(std::span<const std::byte> sealed) const {
  LK_CHECK(!wiped_, "conversation_cache: ephemeral key has been wiped");
  LK_CHECK(sealed.size() >= kIvBytes + kMacBytes, "conversation_cache: truncated encrypted spill blob");
  const auto* raw = reinterpret_cast<const uint8_t*>(sealed.data());
  const size_t body_len = sealed.size() - kMacBytes;
  const size_t ct_len = body_len - kIvBytes;
  uint8_t expected_mac[kMacBytes]{};
#if defined(__APPLE__)
  CCHmac(kCCHmacAlgSHA256, mac_key_.data(), mac_key_.size(), raw, body_len, expected_mac);
#else
  fallback_mac(mac_key_, raw, body_len, expected_mac);
#endif
  const bool mac_ok = constant_time_equal(expected_mac, raw + body_len, kMacBytes);
  secure_wipe(expected_mac, sizeof(expected_mac));
  LK_CHECK(mac_ok, "conversation_cache: encrypted spill authentication failed");

  std::vector<std::byte> plaintext(ct_len);
  auto* pt = reinterpret_cast<uint8_t*>(plaintext.data());
#if defined(__APPLE__)
  if (ct_len > 0) {
    CCCryptorRef cryptor = nullptr;
    const CCCryptorStatus st = CCCryptorCreateWithMode(
        kCCDecrypt, kCCModeCTR, kCCAlgorithmAES, ccNoPadding, raw, enc_key_.data(), enc_key_.size(),
        nullptr, 0, 0, kCCModeOptionCTR_BE, &cryptor);
    LK_CHECK(st == kCCSuccess && cryptor != nullptr, "conversation_cache: AES-256-CTR decrypt init failed");
    size_t moved = 0;
    const CCCryptorStatus up = CCCryptorUpdate(cryptor, raw + kIvBytes, ct_len, pt, ct_len, &moved);
    CCCryptorRelease(cryptor);
    LK_CHECK(up == kCCSuccess && moved == ct_len, "conversation_cache: AES-256-CTR decrypt failed");
  }
#else
  fallback_xor_stream(enc_key_, raw, raw + kIvBytes, pt, ct_len);
#endif
  return plaintext;
}

EncryptedSpillDir::EncryptedSpillDir(const std::filesystem::path& directory) : directory_(directory) {
  LK_CHECK(!directory_.empty(), "conversation_cache: empty spill directory");
  struct stat st{};
  LK_CHECK(::lstat(directory_.c_str(), &st) == 0 && S_ISDIR(st.st_mode),
           "conversation_cache: spill directory must exist and not be a symlink");
  dir_fd_ = ::open(directory_.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  LK_CHECK(dir_fd_ >= 0, "conversation_cache: cannot open spill directory");
#if defined(__APPLE__)
  // Exclude the private spill directory from macOS Time Machine backups.
  static constexpr char kExclude[] = "com.apple.backupd";
  (void)::fsetxattr(dir_fd_, "com.apple.metadata:com_apple_backup_excludeItem", kExclude, sizeof(kExclude), 0, 0);
#endif
  // Startup sweep: securely erase any orphaned encrypted spill files left from a prior crash.
  const int dup_fd = ::dup(dir_fd_);
  if (dup_fd >= 0) {
    if (DIR* dir = ::fdopendir(dup_fd)) {
      while (const dirent* ent = ::readdir(dir)) {
        const std::string_view name(ent->d_name);
        if (name.size() > sizeof(kSpillSuffix) - 1 &&
            name.ends_with(kSpillSuffix)) {
          overwrite_and_unlink(dir_fd_, ent->d_name);
        }
      }
      ::closedir(dir);
    } else {
      ::close(dup_fd);
    }
  }
}

EncryptedSpillDir::~EncryptedSpillDir() {
  if (dir_fd_ >= 0) {
    const int dup_fd = ::dup(dir_fd_);
    if (dup_fd >= 0) {
      if (DIR* dir = ::fdopendir(dup_fd)) {
        while (const dirent* ent = ::readdir(dir)) {
          const std::string_view name(ent->d_name);
          if (name.size() > sizeof(kSpillSuffix) - 1 && name.ends_with(kSpillSuffix)) {
            overwrite_and_unlink(dir_fd_, ent->d_name);
          }
        }
        ::closedir(dir);
      } else {
        ::close(dup_fd);
      }
    }
    ::close(dir_fd_);
    dir_fd_ = -1;
  }
}

std::string EncryptedSpillDir::write_encrypted(const EphemeralSpillCipher& cipher,
                                               std::span<const std::byte> plaintext) const {
  const std::vector<std::byte> sealed = cipher.seal(plaintext);
  const std::string name = random_hex_filename();
  const int fd = ::openat(dir_fd_, name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
  LK_CHECK(fd >= 0, "conversation_cache: cannot create encrypted spill file");
#if defined(F_NOCACHE)
  (void)::fcntl(fd, F_NOCACHE, 1);
#endif
  try {
    write_all_fd(fd, reinterpret_cast<const uint8_t*>(sealed.data()), sealed.size());
  } catch (...) {
    ::close(fd);
    overwrite_and_unlink(dir_fd_, name.c_str());
    throw;
  }
  ::close(fd);
  return name;
}

std::vector<std::byte> EncryptedSpillDir::read_encrypted(const EphemeralSpillCipher& cipher,
                                                         std::string_view filename) const {
  LK_CHECK(!filename.empty() && filename.find('/') == std::string_view::npos,
           "conversation_cache: invalid spill filename");
  const std::string name(filename);
  const int fd = ::openat(dir_fd_, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  LK_CHECK(fd >= 0, "conversation_cache: cannot open encrypted spill file");
#if defined(F_NOCACHE)
  (void)::fcntl(fd, F_NOCACHE, 1);
#endif
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kIvBytes + kMacBytes)) {
    ::close(fd);
    throw Error("conversation_cache: invalid encrypted spill file");
  }
  std::vector<std::byte> sealed(static_cast<size_t>(st.st_size));
  try {
    read_all_fd(fd, reinterpret_cast<uint8_t*>(sealed.data()), sealed.size());
  } catch (...) {
    ::close(fd);
    throw;
  }
  ::close(fd);
  return cipher.open(sealed);
}

void EncryptedSpillDir::secure_erase(std::string_view filename) const noexcept {
  if (filename.empty() || filename.find('/') != std::string_view::npos) return;
  const std::string name(filename);
  overwrite_and_unlink(dir_fd_, name.c_str());
}

ConversationCache::ConversationCache(const std::filesystem::path& spill_directory) {
  if (!spill_directory.empty()) {
    spill_ = std::make_unique<EncryptedSpillDir>(spill_directory);
  }
}

ConversationCache::~ConversationCache() { clear(); }

void ConversationCache::erase_entry_locked(std::list<Entry>::iterator it) noexcept {
  if (it->tier == Tier::Warm) {
    --warm_chats_;
    warm_bytes_ -= it->warm_payload.size();
    secure_wipe(it->warm_payload.data(), it->warm_payload.size());
    it->warm_payload.clear();
  } else {
    --cold_chats_;
    cold_bytes_ -= it->cold_bytes;
    if (it->cold_cipher) it->cold_cipher->wipe();
    if (spill_ && !it->cold_file.empty()) spill_->secure_erase(it->cold_file);
    it->cold_file.clear();
  }
  secure_wipe(it->tokens.data(), it->tokens.size() * sizeof(int32_t));
  it->tokens.clear();
  entries_.erase(it);
}

void ConversationCache::park_warm(std::string_view namespace_id, std::span<const int32_t> tokens,
                                  std::vector<std::byte> payload, std::string_view conversation_id) {
  if (namespace_id.empty() || tokens.empty() || payload.empty()) return;
  std::lock_guard lock(mutex_);
  // Replace any existing entry for the same conversation_id (when given) or identical token prefix.
  for (auto it = entries_.begin(); it != entries_.end(); ++it) {
    if (it->namespace_id != namespace_id) continue;
    const bool same_conv = !conversation_id.empty() && it->conversation_id == conversation_id;
    const bool same_tokens = it->tokens.size() == tokens.size() &&
                             std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin());
    if (same_conv || same_tokens) {
      erase_entry_locked(it);
      break;
    }
  }
  Entry e;
  e.namespace_id = std::string(namespace_id);
  e.conversation_id = std::string(conversation_id);
  e.tokens.assign(tokens.begin(), tokens.end());
  e.tier = Tier::Warm;
  warm_bytes_ += payload.size();
  ++warm_chats_;
  e.warm_payload = std::move(payload);
  e.last_used_seconds = now_seconds();
  entries_.push_front(std::move(e));
}

std::optional<ConversationLookup> ConversationCache::lookup_longest_prefix(
    std::string_view namespace_id, std::span<const int32_t> prompt_tokens, bool allow_partial_prefix,
    std::string_view conversation_id) {
  if (namespace_id.empty() || prompt_tokens.empty()) return std::nullopt;
  std::lock_guard lock(mutex_);
  auto best = entries_.end();
  size_t best_len = 0;
  bool best_same_conv = false;
  for (auto it = entries_.begin(); it != entries_.end(); ++it) {
    // Strict tenant isolation: never cross-match across different namespaces.
    if (it->namespace_id != namespace_id) continue;
    const size_t limit = std::min(it->tokens.size(), prompt_tokens.size());
    size_t matched = 0;
    while (matched < limit && it->tokens[matched] == prompt_tokens[matched]) ++matched;
    const bool eligible = allow_partial_prefix ? (matched > 0) : (matched == it->tokens.size() && matched > 0);
    if (!eligible) continue;
    const bool same_conv = !conversation_id.empty() && it->conversation_id == conversation_id;
    if (matched > best_len || (matched == best_len && same_conv && !best_same_conv)) {
      best_len = matched;
      best_same_conv = same_conv;
      best = it;
    }
  }
  if (best == entries_.end()) return std::nullopt;

  ConversationLookup out;
  out.matched_tokens = best_len;
  best->last_used_seconds = now_seconds();
  if (best->tier == Tier::Warm) {
    out.was_cold = false;
    out.payload = best->warm_payload;
    entries_.splice(entries_.begin(), entries_, best);
    return out;
  }

  // Cold hit: decrypt & authenticate from SSD, promote back to Warm RAM, and secure-erase the SSD blob.
  LK_CHECK(spill_ != nullptr && best->cold_cipher != nullptr, "conversation_cache: cold entry missing cipher");
  std::vector<std::byte> plaintext = spill_->read_encrypted(*best->cold_cipher, best->cold_file);
  best->cold_cipher->wipe();
  best->cold_cipher.reset();
  spill_->secure_erase(best->cold_file);
  best->cold_file.clear();
  --cold_chats_;
  cold_bytes_ -= best->cold_bytes;
  best->cold_bytes = 0;

  best->tier = Tier::Warm;
  best->warm_payload = plaintext;
  ++warm_chats_;
  warm_bytes_ += best->warm_payload.size();
  entries_.splice(entries_.begin(), entries_, best);

  out.was_cold = true;
  out.payload = std::move(plaintext);
  return out;
}

size_t ConversationCache::demote_lru_warm_to_cold(size_t target_bytes) {
  if (target_bytes == 0 || !spill_) return 0;
  std::lock_guard lock(mutex_);
  size_t freed = 0;
  for (auto it = entries_.rbegin(); it != entries_.rend() && freed < target_bytes; ++it) {
    if (it->tier != Tier::Warm) continue;
    auto cipher = std::make_unique<EphemeralSpillCipher>();
    const size_t sz = it->warm_payload.size();
    std::string filename = spill_->write_encrypted(*cipher, it->warm_payload);
    secure_wipe(it->warm_payload.data(), it->warm_payload.size());
    it->warm_payload.clear();
    it->warm_payload.shrink_to_fit();
    --warm_chats_;
    warm_bytes_ -= sz;

    it->tier = Tier::Cold;
    it->cold_cipher = std::move(cipher);
    it->cold_file = std::move(filename);
    it->cold_bytes = sz + kIvBytes + kMacBytes;
    ++cold_chats_;
    cold_bytes_ += it->cold_bytes;
    freed += sz;
  }
  return freed;
}

size_t ConversationCache::drop_lru_warm(size_t target_bytes) {
  if (target_bytes == 0) return 0;
  std::lock_guard lock(mutex_);
  size_t freed = 0;
  for (auto it = entries_.end(); it != entries_.begin() && freed < target_bytes;) {
    --it;
    if (it->tier != Tier::Warm) continue;
    const size_t sz = it->warm_payload.size();
    auto erase_it = it++;
    erase_entry_locked(erase_it);
    freed += sz;
  }
  return freed;
}

size_t ConversationCache::evict_lru_cold(size_t target_bytes) {
  if (target_bytes == 0) return 0;
  std::lock_guard lock(mutex_);
  size_t freed = 0;
  for (auto it = entries_.end(); it != entries_.begin() && freed < target_bytes;) {
    --it;
    if (it->tier != Tier::Cold) continue;
    const size_t sz = it->cold_bytes;
    auto erase_it = it++;
    erase_entry_locked(erase_it);
    freed += sz;
  }
  return freed;
}

size_t ConversationCache::expire_idle(double ttl_seconds) {
  if (ttl_seconds <= 0.0) return 0;
  std::lock_guard lock(mutex_);
  const double cutoff = now_seconds() - ttl_seconds;
  size_t erased = 0;
  for (auto it = entries_.begin(); it != entries_.end();) {
    if (it->last_used_seconds < cutoff) {
      auto next = std::next(it);
      erase_entry_locked(it);
      it = next;
      ++erased;
    } else {
      ++it;
    }
  }
  return erased;
}

size_t ConversationCache::erase_namespace(std::string_view namespace_id) {
  if (namespace_id.empty()) return 0;
  std::lock_guard lock(mutex_);
  size_t erased = 0;
  for (auto it = entries_.begin(); it != entries_.end();) {
    if (it->namespace_id == namespace_id) {
      auto next = std::next(it);
      erase_entry_locked(it);
      it = next;
      ++erased;
    } else {
      ++it;
    }
  }
  return erased;
}

void ConversationCache::clear() {
  std::lock_guard lock(mutex_);
  while (!entries_.empty()) erase_entry_locked(entries_.begin());
}

ConversationCacheStats ConversationCache::stats() const {
  std::lock_guard lock(mutex_);
  return {warm_chats_, cold_chats_, warm_bytes_, cold_bytes_};
}

}  // namespace lokahi
