#include "weight_streamer.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

#include "common.h"
#include "governor.h"
#include "json.h"

namespace lokahi {

namespace {

constexpr size_t kPackHeaderBytes = 128;
constexpr size_t kPackFixedFieldsBytes = 8 + 4 + 4 + 8 + 8 + 8 + 32;  // 72 bytes
constexpr uint64_t kMaxManifestBytes = 64ull * 1024ull * 1024ull;

bool is_forbidden_hdd_path(std::string_view p) noexcept {
  // Never touch the failed /Volumes/Tyler HDD or use the cold-archive /Volumes/Tyler HDD 6TB
  // for SSD weight streaming or benchmarks (AGENTS.md).
  constexpr std::string_view kPrefix = "/Volumes/Tyler HDD";
  if (!p.starts_with(kPrefix)) return false;
  return p.size() == kPrefix.size() || p[kPrefix.size()] == '/' || p[kPrefix.size()] == ' ';
}

uint64_t read_le64(const uint8_t* p) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}

uint32_t read_le32(const uint8_t* p) noexcept {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
  return v;
}

void write_le64(uint8_t* p, uint64_t v) noexcept {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}

void write_le32(uint8_t* p, uint32_t v) noexcept {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}

void pwrite_exact(int fd, const void* src, size_t len, uint64_t offset, const std::string& label) {
  const auto* in = static_cast<const uint8_t*>(src);
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pwrite(fd, in + done, len - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      throw Error("weight_pack: pwrite failed on " + label + ": " + std::string(std::strerror(errno)));
    }
    done += static_cast<size_t>(n);
  }
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(c);
    } else {
      out.push_back(c);
    }
  }
  return out;
}

void pread_exact(int fd, void* dst, size_t len, uint64_t offset, const std::string& label) {
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pread(fd, out + done, len - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      throw Error("weight_streamer: pread failed on " + label + ": " + std::string(std::strerror(errno)));
    }
    if (n == 0) {
      throw Error("weight_streamer: unexpected EOF reading " + label);
    }
    done += static_cast<size_t>(n);
  }
}

bool valid_hex_sha256(std::string_view s) noexcept {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool valid_pack_alignment(uint64_t a) noexcept {
  return a >= 64 && a <= 1048576 && (a & (a - 1)) == 0;
}

uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
  const uint64_t rem = value % alignment;
  return rem == 0 ? value : (value + (alignment - rem));
}

#if !defined(__APPLE__)
// Portable FIPS 180-4 SHA-256 implementation for non-Apple builds.
void portable_sha256(const uint8_t* data, size_t len, uint8_t out[32]) noexcept {
  static constexpr uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  auto block_fn = [&](const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(b[4 * i]) << 24) | (uint32_t(b[4 * i + 1]) << 16) |
             (uint32_t(b[4 * i + 2]) << 8) | uint32_t(b[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
      const uint32_t temp2 = S0 + maj;
      hh = g; g = f; f = e; e = d + temp1;
      d = c; c = bb; bb = a; a = temp1 + temp2;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  };
  size_t off = 0;
  while (len - off >= 64) {
    block_fn(data + off);
    off += 64;
  }
  uint8_t tail[128]{};
  const size_t rem = len - off;
  if (rem > 0) std::memcpy(tail, data + off, rem);
  tail[rem] = 0x80u;
  const size_t pad_blocks = (rem < 56) ? 1 : 2;
  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
  for (int i = 0; i < 8; ++i) {
    tail[pad_blocks * 64 - 1 - i] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xffu);
  }
  block_fn(tail);
  if (pad_blocks == 2) block_fn(tail + 64);
  for (int i = 0; i < 8; ++i) {
    out[4 * i] = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
    out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
    out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
    out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xffu);
  }
}
#endif

}  // namespace

void validate_ssd_weight_path(const std::filesystem::path& path) {
  const std::string raw = path.string();
  LK_CHECK(!raw.empty(), "weight_streamer: empty weight path");
  LK_CHECK(!is_forbidden_hdd_path(raw),
           "weight_streamer: refusing forbidden/HDD volume path '" + raw + "'");
  // Check symlink target without traversing into /Volumes/Tyler HDD if unmounted/failed.
  std::error_code ec;
  if (std::filesystem::is_symlink(path, ec)) {
    const auto target = std::filesystem::read_symlink(path, ec);
    LK_CHECK(!ec && !is_forbidden_hdd_path(target.string()),
             "weight_streamer: refusing symlink targeting forbidden/HDD volume");
  }
  struct stat st{};
  LK_CHECK(::stat(raw.c_str(), &st) == 0 && S_ISREG(st.st_mode),
           "weight_streamer: weight file does not exist or is not a regular file: " + raw);
  const auto canonical = std::filesystem::weakly_canonical(path, ec);
  if (!ec) {
    LK_CHECK(!is_forbidden_hdd_path(canonical.string()),
             "weight_streamer: refusing canonical path on forbidden/HDD volume: " + canonical.string());
  }
}

size_t compute_weight_residency_budget(std::optional<size_t> user_cap, size_t runtime_budget,
                                       size_t kv_bytes, size_t activation_bytes,
                                       size_t temporary_bytes) noexcept {
  size_t non_weight = kv_bytes;
  if (activation_bytes > std::numeric_limits<size_t>::max() - non_weight) {
    non_weight = std::numeric_limits<size_t>::max();
  } else {
    non_weight += activation_bytes;
  }
  if (temporary_bytes > std::numeric_limits<size_t>::max() - non_weight) {
    non_weight = std::numeric_limits<size_t>::max();
  } else {
    non_weight += temporary_bytes;
  }
  const size_t available = runtime_budget > non_weight ? (runtime_budget - non_weight) : 0;
  return user_cap.has_value() ? std::min(*user_cap, available) : available;
}

std::array<uint8_t, 32> sha256_digest(std::span<const std::byte> data) noexcept {
  std::array<uint8_t, 32> out{};
#if defined(__APPLE__)
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  const auto* ptr = reinterpret_cast<const uint8_t*>(data.data());
  size_t rem = data.size();
  while (rem > 0) {
    const auto chunk = static_cast<CC_LONG>(std::min<size_t>(rem, 1u << 30));
    CC_SHA256_Update(&ctx, ptr, chunk);
    ptr += chunk;
    rem -= chunk;
  }
  CC_SHA256_Final(out.data(), &ctx);
#else
  portable_sha256(reinterpret_cast<const uint8_t*>(data.data()), data.size(), out.data());
#endif
  return out;
}

std::string sha256_hex(std::span<const std::byte> data) {
  const auto digest = sha256_digest(data);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (uint8_t b : digest) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 0x0fu]);
  }
  return out;
}

NativeWeightPack::NativeWeightPack(const std::filesystem::path& path) : path_(path) {
  validate_ssd_weight_path(path_);
  fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
  LK_CHECK(fd_ >= 0, "weight_pack: cannot open " + path_.string());
#if defined(F_NOCACHE)
  (void)::fcntl(fd_, F_NOCACHE, 1);
#endif
  try {
    struct stat st{};
    LK_CHECK(::fstat(fd_, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= static_cast<off_t>(kPackHeaderBytes),
             "weight_pack: truncated pack file");
    const uint64_t actual_size = static_cast<uint64_t>(st.st_size);

    std::array<uint8_t, kPackHeaderBytes> hdr{};
    pread_exact(fd_, hdr.data(), hdr.size(), 0, path_.string());
    LK_CHECK(std::memcmp(hdr.data(), "LOKAHIPK", 8) == 0, "weight_pack: invalid magic");
    const uint32_t version = read_le32(hdr.data() + 8);
    const uint32_t header_size = read_le32(hdr.data() + 12);
    const uint64_t manifest_len = read_le64(hdr.data() + 16);
    data_offset_ = read_le64(hdr.data() + 24);
    file_size_ = read_le64(hdr.data() + 32);
    std::array<uint8_t, 32> expected_digest{};
    std::memcpy(expected_digest.data(), hdr.data() + 40, 32);

    LK_CHECK(version == 1u && header_size == kPackHeaderBytes, "weight_pack: unsupported header version/size");
    for (size_t i = kPackFixedFieldsBytes; i < kPackHeaderBytes; ++i) {
      LK_CHECK(hdr[i] == 0, "weight_pack: nonzero reserved header bytes");
    }
    LK_CHECK(manifest_len > 0 && manifest_len <= kMaxManifestBytes, "weight_pack: invalid manifest length");
    LK_CHECK(kPackHeaderBytes + manifest_len <= data_offset_, "weight_pack: manifest overlaps payload");
    LK_CHECK(file_size_ == actual_size && file_size_ > data_offset_, "weight_pack: physical file size mismatch");

    std::vector<std::byte> manifest_bytes(static_cast<size_t>(manifest_len));
    pread_exact(fd_, manifest_bytes.data(), manifest_bytes.size(), kPackHeaderBytes, path_.string());
    const auto actual_digest = sha256_digest(manifest_bytes);
    LK_CHECK(actual_digest == expected_digest, "weight_pack: manifest SHA-256 mismatch");

    const std::string_view json_sv(reinterpret_cast<const char*>(manifest_bytes.data()), manifest_bytes.size());
    const Json root = Json::parse(json_sv);
    LK_CHECK(root.is_object(), "weight_pack: manifest root must be a JSON object");
    LK_CHECK(root.at("format").as_string() == "lokahi-weight-pack" && root.at("version").as_int() == 1,
             "weight_pack: unsupported manifest format/version");
    const int64_t align_i = root.at("alignment").as_int();
    LK_CHECK(align_i > 0 && valid_pack_alignment(static_cast<uint64_t>(align_i)), "weight_pack: invalid alignment");
    alignment_ = static_cast<size_t>(align_i);
    LK_CHECK(static_cast<uint64_t>(root.at("data_offset").as_int()) == data_offset_ &&
                 static_cast<uint64_t>(root.at("file_size").as_int()) == file_size_ &&
                 (data_offset_ % alignment_) == 0,
             "weight_pack: manifest layout disagrees with header");

    const auto& arr = root.at("tensors").as_array();
    LK_CHECK(!arr.empty(), "weight_pack: manifest contains no tensors");
    ordered_.reserve(arr.size());
    uint64_t prev_end = data_offset_;
    for (const Json& item : arr) {
      LK_CHECK(item.is_object(), "weight_pack: tensor entry must be an object");
      TensorEntry e;
      e.name = item.at("name").as_string();
      const int64_t off_i = item.at("offset").as_int();
      const int64_t len_i = item.at("length").as_int();
      e.sha256 = item.at("sha256").as_string();
      LK_CHECK(!e.name.empty() && off_i >= 0 && len_i > 0 && valid_hex_sha256(e.sha256),
               "weight_pack: invalid tensor record");
      e.offset = static_cast<uint64_t>(off_i);
      e.length = static_cast<size_t>(len_i);
      const uint64_t expected_off = align_up_u64(prev_end, alignment_);
      LK_CHECK(e.offset == expected_off && e.offset + e.length <= file_size_,
               "weight_pack: non-canonical tensor offset or out-of-bounds range");
      LK_CHECK(by_name_.emplace(e.name, ordered_.size()).second, "weight_pack: duplicate tensor name " + e.name);
      prev_end = e.offset + e.length;
      ordered_.push_back(std::move(e));
    }
    LK_CHECK(prev_end == file_size_, "weight_pack: declared file_size does not match end of final tensor");
  } catch (...) {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    throw;
  }
}

NativeWeightPack::~NativeWeightPack() {
  if (fd_ >= 0) ::close(fd_);
}

const NativeWeightPack::TensorEntry* NativeWeightPack::find(std::string_view name) const {
  auto it = by_name_.find(name);
  return it == by_name_.end() ? nullptr : &ordered_[it->second];
}

const NativeWeightPack::TensorEntry& NativeWeightPack::tensor(std::string_view name) const {
  const TensorEntry* e = find(name);
  LK_CHECK(e != nullptr, "weight_pack: missing tensor '" + std::string(name) + "'");
  return *e;
}

FileSlice NativeWeightPack::tensor_slice(std::string_view name, size_t dst_offset) const {
  const TensorEntry& e = tensor(name);
  return FileSlice{path_.string(), e.offset, e.length, dst_offset};
}

std::vector<std::byte> NativeWeightPack::read_tensor(std::string_view name, bool verify_checksum) const {
  const TensorEntry& e = tensor(name);
  std::vector<std::byte> buf(e.length);
  pread_exact(fd_, buf.data(), buf.size(), e.offset, path_.string());
  if (verify_checksum) {
    LK_CHECK(sha256_hex(buf) == e.sha256, "weight_pack: tensor SHA-256 mismatch for '" + e.name + "'");
  }
  return buf;
}

PreadRangeLoader::PreadRangeLoader() : worker_([this] { worker_loop(); }) {}

PreadRangeLoader::~PreadRangeLoader() {
  {
    std::lock_guard lock(queue_mutex_);
    stop_ = true;
  }
  queue_cv_.notify_all();
  if (worker_.joinable()) worker_.join();
  std::lock_guard lock(fd_mutex_);
  for (auto& [_, fd] : fds_) {
    if (fd >= 0) ::close(fd);
  }
  fds_.clear();
}

void PreadRangeLoader::worker_loop() {
  for (;;) {
    std::function<void()> task;
    {
      std::unique_lock lock(queue_mutex_);
      queue_cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
      if (stop_ && tasks_.empty()) return;
      task = std::move(tasks_.front());
      tasks_.pop_front();
    }
    task();
  }
}

int PreadRangeLoader::open_cached_fd(const std::string& path) {
  std::lock_guard lock(fd_mutex_);
  auto it = fds_.find(path);
  if (it != fds_.end()) return it->second;
  validate_ssd_weight_path(path);
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  LK_CHECK(fd >= 0, "weight_streamer: cannot open " + path + ": " + std::string(std::strerror(errno)));
#if defined(F_NOCACHE)
  (void)::fcntl(fd, F_NOCACHE, 1);
#endif
  fds_.emplace(path, fd);
  return fd;
}

void PreadRangeLoader::warm_file(const std::string& path) {
  if (!path.empty()) (void)open_cached_fd(path);
}

double PreadRangeLoader::read_slices_sync(std::span<const FileSlice> slices, void* dst_base, size_t dst_capacity) {
  const double t0 = now_seconds();
  auto* base = static_cast<uint8_t*>(dst_base);
  for (const FileSlice& s : slices) {
    if (s.length == 0) continue;
    LK_CHECK(base != nullptr && s.dst_offset <= dst_capacity && s.length <= dst_capacity - s.dst_offset,
             "weight_streamer: destination buffer overflow");
    const int fd = open_cached_fd(s.path);
    pread_exact(fd, base + s.dst_offset, s.length, s.file_offset, s.path);
  }
  return now_seconds() - t0;
}

std::future<double> PreadRangeLoader::submit_async(std::vector<FileSlice> slices, void* dst_base,
                                                   size_t dst_capacity) {
  auto promise = std::make_shared<std::promise<double>>();
  std::future<double> fut = promise->get_future();
  {
    std::lock_guard lock(queue_mutex_);
    tasks_.emplace_back([this, slices = std::move(slices), dst_base, dst_capacity, promise]() {
      try {
        promise->set_value(read_slices_sync(slices, dst_base, dst_capacity));
      } catch (...) {
        promise->set_exception(std::current_exception());
      }
    });
  }
  queue_cv_.notify_one();
  return fut;
}

void write_native_weight_pack(const std::filesystem::path& path,
                              std::span<const WeightPackWriteEntry> entries,
                              size_t alignment,
                              uint64_t min_free_reserve_bytes) {
  const std::string raw = path.string();
  LK_CHECK(!raw.empty(), "weight_pack: empty output path");
  LK_CHECK(!is_forbidden_hdd_path(raw), "weight_pack: refusing forbidden/HDD output path '" + raw + "'");
  LK_CHECK(valid_pack_alignment(alignment), "weight_pack: invalid alignment");
  LK_CHECK(!entries.empty(), "weight_pack: cannot write an empty pack");

  const std::filesystem::path parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  std::error_code ec;
  if (!std::filesystem::exists(parent, ec)) {
    std::filesystem::create_directories(parent, ec);
    LK_CHECK(!ec, "weight_pack: failed to create parent directory " + parent.string());
  }
  const auto canonical_parent = std::filesystem::weakly_canonical(parent, ec);
  if (!ec) {
    LK_CHECK(!is_forbidden_hdd_path(canonical_parent.string()),
             "weight_pack: refusing canonical output directory on forbidden/HDD volume");
  }

  // Compute payload size and SHA-256 digests first so we can verify free-space reserve
  // and build the canonical manifest before writing payload bytes.
  struct PlannedEntry {
    std::string name;
    uint64_t offset = 0;
    size_t length = 0;
    std::string sha256;
    std::span<const std::byte> data;
  };
  std::vector<PlannedEntry> planned;
  planned.reserve(entries.size());
  uint64_t approx_payload = 0;
  for (const auto& e : entries) {
    LK_CHECK(!e.name.empty() && !e.data.empty(), "weight_pack: empty entry name or payload");
    approx_payload += align_up_u64(e.data.size(), alignment);
  }
  struct statvfs vfs{};
  if (::statvfs(parent.c_str(), &vfs) == 0) {
    const uint64_t free_bytes = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
    const uint64_t needed = approx_payload + 16ull * 1024ull * 1024ull;
    LK_CHECK(free_bytes > min_free_reserve_bytes && (free_bytes - min_free_reserve_bytes) >= needed,
             "weight_pack: insufficient SSD free space above reserve (" + std::to_string(free_bytes) +
                 " free, " + std::to_string(min_free_reserve_bytes) + " reserve, " + std::to_string(needed) +
                 " needed)");
  }

  // Two-pass manifest sizing so data_offset and file_size inside the manifest match exact bytes.
  std::vector<std::string> digests;
  digests.reserve(entries.size());
  for (const auto& e : entries) digests.push_back(sha256_hex(e.data));

  auto build_manifest = [&](uint64_t data_offset, uint64_t& out_file_size) -> std::string {
    planned.clear();
    uint64_t cursor = data_offset;
    for (size_t i = 0; i < entries.size(); ++i) {
      const uint64_t off = align_up_u64(cursor, alignment);
      planned.push_back(PlannedEntry{entries[i].name, off, entries[i].data.size(), digests[i], entries[i].data});
      cursor = off + entries[i].data.size();
    }
    out_file_size = cursor;
    std::ostringstream oss;
    oss << "{\"format\":\"lokahi-weight-pack\",\"version\":1,\"alignment\":" << alignment
        << ",\"data_offset\":" << data_offset << ",\"file_size\":" << out_file_size << ",\"tensors\":[";
    for (size_t i = 0; i < planned.size(); ++i) {
      if (i > 0) oss << ',';
      oss << "{\"name\":\"" << json_escape(planned[i].name) << "\",\"offset\":" << planned[i].offset
          << ",\"length\":" << planned[i].length << ",\"sha256\":\"" << planned[i].sha256 << "\"}";
    }
    oss << "]}";
    return oss.str();
  };

  uint64_t data_offset = align_up_u64(kPackHeaderBytes + entries.size() * 160 + 512, alignment);
  uint64_t file_size = 0;
  std::string manifest_str;
  for (int iter = 0; iter < 4; ++iter) {
    manifest_str = build_manifest(data_offset, file_size);
    const uint64_t needed_offset = align_up_u64(kPackHeaderBytes + manifest_str.size(), alignment);
    if (needed_offset == data_offset) break;
    data_offset = needed_offset;
  }
  LK_CHECK(kPackHeaderBytes + manifest_str.size() <= data_offset, "weight_pack: manifest sizing failed");

  const std::filesystem::path tmp_path = path.string() + ".tmp." + std::to_string(static_cast<long>(::getpid()));
  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  LK_CHECK(fd >= 0, "weight_pack: cannot create temp file " + tmp_path.string());
#if defined(F_NOCACHE)
  (void)::fcntl(fd, F_NOCACHE, 1);
#endif
  try {
    const std::span<const std::byte> manifest_span(
        reinterpret_cast<const std::byte*>(manifest_str.data()), manifest_str.size());
    const auto manifest_digest = sha256_digest(manifest_span);

    std::array<uint8_t, kPackHeaderBytes> hdr{};
    std::memcpy(hdr.data(), "LOKAHIPK", 8);
    write_le32(hdr.data() + 8, 1u);
    write_le32(hdr.data() + 12, static_cast<uint32_t>(kPackHeaderBytes));
    write_le64(hdr.data() + 16, static_cast<uint64_t>(manifest_str.size()));
    write_le64(hdr.data() + 24, data_offset);
    write_le64(hdr.data() + 32, file_size);
    std::memcpy(hdr.data() + 40, manifest_digest.data(), 32);

    pwrite_exact(fd, hdr.data(), hdr.size(), 0, tmp_path.string());
    pwrite_exact(fd, manifest_str.data(), manifest_str.size(), kPackHeaderBytes, tmp_path.string());
    const uint64_t pad_after_manifest = data_offset - (kPackHeaderBytes + manifest_str.size());
    if (pad_after_manifest > 0) {
      std::vector<uint8_t> zeros(static_cast<size_t>(pad_after_manifest), 0);
      pwrite_exact(fd, zeros.data(), zeros.size(), kPackHeaderBytes + manifest_str.size(), tmp_path.string());
    }
    uint64_t prev_end = data_offset;
    std::vector<uint8_t> pad_buf;
    for (const auto& pe : planned) {
      if (pe.offset > prev_end) {
        pad_buf.assign(static_cast<size_t>(pe.offset - prev_end), 0);
        pwrite_exact(fd, pad_buf.data(), pad_buf.size(), prev_end, tmp_path.string());
      }
      pwrite_exact(fd, pe.data.data(), pe.data.size(), pe.offset, tmp_path.string());
      prev_end = pe.offset + pe.data.size();
    }
    LK_CHECK(prev_end == file_size, "weight_pack: final write size mismatch");
    (void)::fsync(fd);
    ::close(fd);
    LK_CHECK(::rename(tmp_path.c_str(), path.c_str()) == 0,
             "weight_pack: failed to atomically publish " + path.string());
  } catch (...) {
    ::close(fd);
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    throw;
  }
}

ExpertCache::ExpertCache(int num_layers, int num_experts, size_t capacity_slots,
                         int anchor_slots_per_layer, size_t min_dynamic_slots)
    : num_layers_(num_layers),
      num_experts_(num_experts),
      anchor_slots_per_layer_(std::max(0, anchor_slots_per_layer)),
      min_dynamic_slots_(std::max<size_t>(1, min_dynamic_slots)),
      slots_(capacity_slots),
      freq_(static_cast<size_t>(std::max(0, num_layers)) * static_cast<size_t>(std::max(0, num_experts)), 0u) {
  LK_CHECK(num_layers_ > 0 && num_experts_ > 0 && capacity_slots > 0,
           "expert_cache: invalid dimensions or zero slot capacity");
  anchor_total_ = compute_anchor_total(capacity_slots);
}

size_t ExpertCache::compute_anchor_total(size_t capacity) const noexcept {
  if (anchor_slots_per_layer_ <= 0 || num_layers_ <= 0) return 0;
  const size_t desired = static_cast<size_t>(num_layers_) * static_cast<size_t>(anchor_slots_per_layer_);
  if (capacity >= desired + min_dynamic_slots_) return desired;
  return 0;
}

int ExpertCache::find_slot(int layer, int expert) const noexcept {
  if (anchor_total_ > 0) {
    const size_t a0 = static_cast<size_t>(layer) * static_cast<size_t>(anchor_slots_per_layer_);
    const size_t a1 = a0 + static_cast<size_t>(anchor_slots_per_layer_);
    for (size_t s = a0; s < a1; ++s) {
      if (slots_[s].layer == layer && slots_[s].expert == expert) return static_cast<int>(s);
    }
  }
  for (size_t s = anchor_total_; s < slots_.size(); ++s) {
    if (slots_[s].layer == layer && slots_[s].expert == expert) return static_cast<int>(s);
  }
  return -1;
}

void ExpertCache::clear() noexcept {
  step_ = 0;
  for (auto& s : slots_) s = SlotEntry{};
  std::fill(freq_.begin(), freq_.end(), 0u);
}

ExpertCache::BatchPlan ExpertCache::plan_batch(int layer, std::span<const int32_t> chosen_experts) {
  LK_CHECK(layer >= 0 && layer < num_layers_, "expert_cache: layer out of range");
  ++step_;
  BatchPlan plan;
  plan.remapped_slots.resize(chosen_experts.size(), 0);
  plan.warm_remapped_slots.resize(chosen_experts.size(), -1);
  plan.miss_remapped_slots.resize(chosen_experts.size(), -1);

  // Deduplicate unique valid experts in this batch.
  std::vector<int32_t> unique;
  unique.reserve(chosen_experts.size());
  for (int32_t e : chosen_experts) {
    LK_CHECK(e >= 0 && e < num_experts_, "expert_cache: routed expert id out of range");
    if (std::find(unique.begin(), unique.end(), e) == unique.end()) unique.push_back(e);
  }
  LK_CHECK(unique.size() <= slots_.size(),
           "expert_cache: batch unique routed experts exceed warm cache slot capacity");

  std::vector<int> expert_to_slot(static_cast<size_t>(num_experts_), -1);
  std::vector<uint8_t> expert_is_miss(static_cast<size_t>(num_experts_), 0u);

  // Pass 1: pin all warm hits for `step_` so none can be evicted by misses in Pass 2.
  for (int32_t e : unique) {
    uint32_t& f = freq_at(layer, e);
    if (f < std::numeric_limits<uint32_t>::max()) ++f;
    const int s = find_slot(layer, e);
    if (s >= 0) {
      slots_[static_cast<size_t>(s)].last_step = step_;
      if (slots_[static_cast<size_t>(s)].hits < 1000000u) ++slots_[static_cast<size_t>(s)].hits;
      expert_to_slot[static_cast<size_t>(e)] = s;
      ++plan.unique_hits;
    }
  }

  // Pass 2: assign cold misses to this layer's anchor slot when empty or strictly hotter
  // than the current anchor, otherwise to the shared LRU pool (empty slots first, pure LRU).
  // Matches ESPA Appendix H: per-layer anchor + simple LRU avoids LFU's +78% slowdown.
  const size_t a0 = anchor_total_ > 0 ? static_cast<size_t>(layer) * static_cast<size_t>(anchor_slots_per_layer_) : 0;
  const size_t a1 = a0 + (anchor_total_ > 0 ? static_cast<size_t>(anchor_slots_per_layer_) : 0);

  for (int32_t e : unique) {
    if (expert_to_slot[static_cast<size_t>(e)] >= 0) continue;
    int victim = -1;
    const uint32_t e_freq = freq_at(layer, e);

    // Try this layer's anchor slot(s) first if empty or strictly less frequent and unpinned.
    if (anchor_total_ > 0) {
      uint32_t worst_anchor_freq = std::numeric_limits<uint32_t>::max();
      for (size_t s = a0; s < a1; ++s) {
        const SlotEntry& entry = slots_[s];
        if (entry.last_step == step_) continue;
        if (entry.layer < 0) {
          victim = static_cast<int>(s);
          break;
        }
        const uint32_t cur_freq = freq_at(entry.layer, entry.expert);
        if (e_freq > cur_freq && cur_freq < worst_anchor_freq) {
          worst_anchor_freq = cur_freq;
          victim = static_cast<int>(s);
        }
      }
    }

    // Otherwise select pure LRU victim from the shared dynamic pool.
    if (victim < 0) {
      uint64_t best_step = std::numeric_limits<uint64_t>::max();
      for (size_t s = anchor_total_; s < slots_.size(); ++s) {
        const SlotEntry& entry = slots_[s];
        if (entry.last_step == step_) continue;
        if (entry.layer < 0) {
          victim = static_cast<int>(s);
          break;
        }
        if (entry.last_step < best_step) {
          best_step = entry.last_step;
          victim = static_cast<int>(s);
        }
      }
    }

    // Fallback when a giant batch has more unique misses than shared dynamic slots:
    // allow borrowing unpinned anchor slots from other layers rather than crashing.
    if (victim < 0 && anchor_total_ > 0) {
      uint64_t best_step = std::numeric_limits<uint64_t>::max();
      for (size_t s = 0; s < anchor_total_; ++s) {
        const SlotEntry& entry = slots_[s];
        if (entry.last_step == step_) continue;
        if (entry.layer < 0) {
          victim = static_cast<int>(s);
          break;
        }
        if (entry.last_step < best_step) {
          best_step = entry.last_step;
          victim = static_cast<int>(s);
        }
      }
    }

    LK_CHECK(victim >= 0, "expert_cache: no evictable slot available");
    slots_[static_cast<size_t>(victim)] = SlotEntry{layer, e, step_, 1u};
    expert_to_slot[static_cast<size_t>(e)] = victim;
    expert_is_miss[static_cast<size_t>(e)] = 1u;
    plan.misses.push_back(Miss{e, victim});
    ++plan.unique_misses;
  }

  for (size_t i = 0; i < chosen_experts.size(); ++i) {
    const int32_t e = chosen_experts[i];
    const int slot = expert_to_slot[static_cast<size_t>(e)];
    plan.remapped_slots[i] = slot;
    if (expert_is_miss[static_cast<size_t>(e)]) {
      plan.miss_remapped_slots[i] = slot;
    } else {
      plan.warm_remapped_slots[i] = slot;
    }
  }
  return plan;
}

ExpertCache::WavePlan ExpertCache::plan_waves(int layer, std::span<const int32_t> chosen_experts) {
  LK_CHECK(layer >= 0 && layer < num_layers_, "expert_cache: layer out of range");
  ++step_;
  WavePlan wp;
  wp.warm_wave.pool_id = -1;

  // Group pair indices by expert in first-seen order.
  std::vector<int32_t> unique;
  std::vector<std::vector<int32_t>> pairs_by_expert(static_cast<size_t>(num_experts_));
  for (size_t i = 0; i < chosen_experts.size(); ++i) {
    const int32_t e = chosen_experts[i];
    LK_CHECK(e >= 0 && e < num_experts_, "expert_cache: routed expert id out of range");
    if (pairs_by_expert[static_cast<size_t>(e)].empty()) unique.push_back(e);
    pairs_by_expert[static_cast<size_t>(e)].push_back(static_cast<int32_t>(i));
  }

  // Separate warm hits from cold misses and update frequency counters.
  std::vector<int32_t> cold;
  std::vector<uint8_t> warm_slot_used(slots_.size(), 0u);
  for (int32_t e : unique) {
    uint32_t& f = freq_at(layer, e);
    if (f < std::numeric_limits<uint32_t>::max()) ++f;
    const int s = find_slot(layer, e);
    if (s >= 0) {
      slots_[static_cast<size_t>(s)].last_step = step_;
      if (slots_[static_cast<size_t>(s)].hits < 1000000u) ++slots_[static_cast<size_t>(s)].hits;
      warm_slot_used[static_cast<size_t>(s)] = 1u;
      wp.warm_wave.experts.push_back(WaveExpert{e, s, std::move(pairs_by_expert[static_cast<size_t>(e)])});
      ++wp.unique_hits;
    } else {
      cold.push_back(e);
      ++wp.unique_misses;
    }
  }
  if (cold.empty()) return wp;

  // Partition dynamic slots into alternating Pool A (0) and Pool B (1) so Wave k+1
  // can stream via MTLIOCommandQueue concurrently while GPU executes Wave k.
  const size_t dyn_begin = anchor_total_;
  const size_t dyn_count = slots_.size() - dyn_begin;
  std::vector<int> pool_a, pool_b;
  if (dyn_count >= 2) {
    const size_t mid = dyn_begin + dyn_count / 2;
    for (size_t s = dyn_begin; s < mid; ++s) pool_a.push_back(static_cast<int>(s));
    for (size_t s = mid; s < slots_.size(); ++s) pool_b.push_back(static_cast<int>(s));
  } else if (slots_.size() >= 2) {
    const size_t mid = slots_.size() / 2;
    for (size_t s = 0; s < mid; ++s) pool_a.push_back(static_cast<int>(s));
    for (size_t s = mid; s < slots_.size(); ++s) pool_b.push_back(static_cast<int>(s));
  } else {
    pool_a.push_back(0);
  }

  // Order slots within each pool so empty / oldest / non-warm slots are used first.
  auto sort_pool = [&](std::vector<int>& pool) {
    std::stable_sort(pool.begin(), pool.end(), [&](int sa, int sb) {
      const bool wa = warm_slot_used[static_cast<size_t>(sa)] != 0;
      const bool wb = warm_slot_used[static_cast<size_t>(sb)] != 0;
      if (wa != wb) return !wa;  // prefer slots not touched by Wave 0
      const auto& ea = slots_[static_cast<size_t>(sa)];
      const auto& eb = slots_[static_cast<size_t>(sb)];
      if ((ea.layer < 0) != (eb.layer < 0)) return ea.layer < 0;
      return ea.last_step < eb.last_step;
    });
  };
  sort_pool(pool_a);
  sort_pool(pool_b);

  // Pick the emptier / older pool to start Wave 1 so consecutive layers don't
  // repeatedly collide on Pool A while Pool B still has unused or older slots.
  auto pool_freshness = [&](const std::vector<int>& pool) -> std::pair<size_t, uint64_t> {
    size_t empty_free = 0;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (int s : pool) {
      if (warm_slot_used[static_cast<size_t>(s)]) continue;
      if (slots_[static_cast<size_t>(s)].layer < 0) ++empty_free;
      oldest = std::min(oldest, slots_[static_cast<size_t>(s)].last_step);
    }
    return {empty_free, oldest};
  };
  size_t start_pool = 0;
  if (!pool_b.empty()) {
    const auto fa = pool_freshness(pool_a);
    const auto fb = pool_freshness(pool_b);
    if (fb.first > fa.first || (fb.first == fa.first && fb.second < fa.second)) start_pool = 1;
  }

  size_t cold_idx = 0;
  size_t wave_num = 0;
  while (cold_idx < cold.size()) {
    const bool use_b = !pool_b.empty() && (((wave_num + start_pool) & 1u) == 1u);
    const auto& pool = use_b ? pool_b : pool_a;
    Wave w;
    w.pool_id = use_b ? 1 : 0;

    // For Wave 1 (wave_num == 0), if some slots in pool_a are free of warm hits and some are not,
    // use only the warm-free slots for Wave 1 so Wave 1 I/O overlaps Wave 0 GPU compute!
    size_t wave_limit = pool.size();
    if (wave_num == 0 && !wp.warm_wave.experts.empty()) {
      size_t free_in_a = 0;
      for (int s : pool) {
        if (!warm_slot_used[static_cast<size_t>(s)]) ++free_in_a;
      }
      if (free_in_a > 0) wave_limit = free_in_a;
    }

    const size_t take = std::min(wave_limit, cold.size() - cold_idx);
    ++step_;
    bool touches_warm = false;
    for (size_t j = 0; j < take; ++j) {
      const int32_t e = cold[cold_idx++];
      const int slot = pool[j];
      if (warm_slot_used[static_cast<size_t>(slot)]) touches_warm = true;
      slots_[static_cast<size_t>(slot)] = SlotEntry{layer, e, step_, 1u};
      w.misses.push_back(Miss{e, slot});
      w.experts.push_back(WaveExpert{e, slot, std::move(pairs_by_expert[static_cast<size_t>(e)])});
    }
    if (wave_num == 0) wp.wave1_overlaps_warm = !touches_warm;
    wp.miss_waves.push_back(std::move(w));
    ++wave_num;
  }
  return wp;
}

std::optional<ExpertCache::ResizePlan> ExpertCache::resize(size_t new_capacity_slots, size_t min_slots) {
  if (new_capacity_slots < std::max<size_t>(1, min_slots)) return std::nullopt;
  ResizePlan rp;
  rp.old_slots = slots_.size();
  rp.new_slots = new_capacity_slots;
  if (new_capacity_slots == slots_.size()) {
    rp.new_anchor_slots = anchor_total_;
    return rp;
  }

  const size_t new_anchor_total = compute_anchor_total(new_capacity_slots);
  rp.new_anchor_slots = new_anchor_total;
  std::vector<SlotEntry> next_slots(new_capacity_slots);
  std::vector<uint8_t> old_taken(slots_.size(), 0u);

  // 1. Preserve per-layer anchor slots whenever the resized cache still supports anchors.
  if (new_anchor_total > 0) {
    for (int l = 0; l < num_layers_; ++l) {
      // Collect all currently resident experts belonging to layer `l`, ranked by frequency then recency.
      std::vector<size_t> layer_old;
      for (size_t s = 0; s < slots_.size(); ++s) {
        if (slots_[s].layer == l && slots_[s].expert >= 0) layer_old.push_back(s);
      }
      std::sort(layer_old.begin(), layer_old.end(), [&](size_t a, size_t b) {
        const uint32_t fa = freq_at(slots_[a].layer, slots_[a].expert);
        const uint32_t fb = freq_at(slots_[b].layer, slots_[b].expert);
        if (fa != fb) return fa > fb;
        return slots_[a].last_step > slots_[b].last_step;
      });
      const size_t dst_a0 = static_cast<size_t>(l) * static_cast<size_t>(anchor_slots_per_layer_);
      const size_t keep = std::min(layer_old.size(), static_cast<size_t>(anchor_slots_per_layer_));
      for (size_t k = 0; k < keep; ++k) {
        const size_t old_s = layer_old[k];
        next_slots[dst_a0 + k] = slots_[old_s];
        old_taken[old_s] = 1u;
        rp.copies.push_back(ResizeCopy{static_cast<int>(old_s), static_cast<int>(dst_a0 + k)});
      }
    }
  }

  // 2. Fill the shared dynamic pool with the most recently used remaining live entries.
  std::vector<size_t> remaining;
  remaining.reserve(slots_.size());
  for (size_t s = 0; s < slots_.size(); ++s) {
    if (!old_taken[s] && slots_[s].layer >= 0 && slots_[s].expert >= 0) remaining.push_back(s);
  }
  std::sort(remaining.begin(), remaining.end(), [&](size_t a, size_t b) {
    return slots_[a].last_step > slots_[b].last_step;
  });
  const size_t dyn_cap = new_capacity_slots - new_anchor_total;
  const size_t keep_dyn = std::min(remaining.size(), dyn_cap);
  for (size_t i = 0; i < keep_dyn; ++i) {
    const size_t old_s = remaining[i];
    const size_t new_s = new_anchor_total + i;
    next_slots[new_s] = slots_[old_s];
    rp.copies.push_back(ResizeCopy{static_cast<int>(old_s), static_cast<int>(new_s)});
  }

  slots_ = std::move(next_slots);
  anchor_total_ = new_anchor_total;
  return rp;
}

RollingLayerPlan plan_rolling_layers(size_t pinned_backbone_bytes,
                                     std::span<const size_t> layer_matrix_bytes,
                                     size_t max_resident_weight_bytes,
                                     int prefetch_distance) {
  const size_t num_layers = layer_matrix_bytes.size();
  std::vector<size_t> prefix_sum(num_layers + 1, 0);
  for (size_t i = 0; i < num_layers; ++i) {
    prefix_sum[i + 1] = prefix_sum[i] + layer_matrix_bytes[i];
  }
  const size_t total = pinned_backbone_bytes + prefix_sum[num_layers];
  if (total <= max_resident_weight_bytes) {
    return RollingLayerPlan{num_layers, 0, 0, total, total};
  }

  // Pass 1: honor requested prefetch_distance (2 rolling slots when prefetch_distance > 0
  // and >= 2 layers remain unpinned) while pinning the maximum prefix of layers that fits.
  for (size_t pinned = num_layers; pinned-- > 0;) {
    size_t max_unpinned = 0;
    for (size_t l = pinned; l < num_layers; ++l) {
      max_unpinned = std::max(max_unpinned, layer_matrix_bytes[l]);
    }
    const size_t unpinned_count = num_layers - pinned;
    const size_t slots = (prefetch_distance > 0 && unpinned_count >= 2) ? 2 : 1;
    const size_t needed = pinned_backbone_bytes + prefix_sum[pinned] + slots * max_unpinned;
    if (needed <= max_resident_weight_bytes) {
      return RollingLayerPlan{pinned, slots, max_unpinned, needed, total};
    }
  }

  // Pass 2: extreme capacity fallback (0 pinned layers + 1 rolling slot, no prefetch overlap).
  size_t max_layer = 0;
  for (size_t b : layer_matrix_bytes) max_layer = std::max(max_layer, b);
  const size_t min_needed = pinned_backbone_bytes + max_layer;
  if (min_needed <= max_resident_weight_bytes) {
    return RollingLayerPlan{0, 1, max_layer, min_needed, total};
  }
  throw ByteBudgetExceeded("weight_streamer: max_resident_weight_bytes (" +
                           std::to_string(max_resident_weight_bytes) +
                           ") is below minimum rolling residency (" + std::to_string(min_needed) + " bytes)");
}

}  // namespace lokahi
