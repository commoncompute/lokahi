#include "kv_spill.h"

#include "common.h"
#include "governor.h"

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <limits>
#include <system_error>
#include <unordered_set>
#include <vector>
#endif

namespace lokahi {

#ifdef __APPLE__
namespace {

constexpr uint64_t kSsdReserve = 40ull * 1024 * 1024 * 1024;
constexpr char kPackedLimit[] = ".lokahi-packed-limit-v1";
constexpr char kPackedStage[] = ".lokahi-packed-stage-v1";
constexpr char kPackedPending[] = ".lokahi-packed-batch-v1";
constexpr char kPackedCommitted[] = ".lokahi-packed-committed-v1";

struct File {
  int fd;
  ~File() { if (fd >= 0) close(fd); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  explicit File(int value) : fd(value) {}
};

struct TempFile {
  int directory;
  std::string name;
  ~TempFile() { unlinkat(directory, name.c_str(), 0); }
};

std::string io_error(const char* operation) {
  const std::error_code error(errno, std::generic_category());
  return std::string("KV spill: ") + operation + ": " + error.message();
}

// Separate open file descriptions make this lock work across threads using
// the same store as well as across independently opened stores and processes.
struct DirectoryLock {
  File file;
  DirectoryLock(int directory, int operation)
      : file(openat(directory, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)) {
    LK_CHECK(file.fd >= 0, io_error("open directory lock"));
    int result;
    do { result = flock(file.fd, operation); } while (result != 0 && errno == EINTR);
    LK_CHECK(result == 0, io_error("lock spill directory"));
  }
};

bool is_digest(std::string_view name) {
  return name.size() == 2 * CC_SHA256_DIGEST_LENGTH &&
         std::all_of(name.begin(), name.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

size_t packed_limit(int directory) {
  const File file(openat(directory, kPackedLimit, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  if (file.fd < 0 && errno == ENOENT) return std::numeric_limits<size_t>::max();
  LK_CHECK(file.fd >= 0, io_error("open packed limit"));
  struct stat st {};
  std::array<char, 32> encoded{};
  LK_CHECK(fstat(file.fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 2 &&
               static_cast<size_t>(st.st_size) <= encoded.size(), "invalid packed limit file");
  ssize_t count;
  do { count = pread(file.fd, encoded.data(), st.st_size, 0); } while (count < 0 && errno == EINTR);
  LK_CHECK(count == st.st_size && encoded[count - 1] == '\n', "invalid packed limit length");
  size_t limit;
  const char* end = encoded.data() + count - 1;
  const auto parsed = std::from_chars(encoded.data(), end, limit);
  LK_CHECK(parsed.ec == std::errc{} && parsed.ptr == end, "invalid packed byte limit");
  return limit;
}

// All v1 publishers hold the same directory lock for the entire transaction.
// If a process dies, its one uncommitted staging name can be removed by the
// next writer; published content-addressed names remain valid.
void clear_interrupted_stage(int directory) {
  struct stat st {};
  if (fstatat(directory, kPackedStage, &st, AT_SYMLINK_NOFOLLOW) != 0) {
    LK_CHECK(errno == ENOENT, io_error("inspect interrupted packed write"));
    return;
  }
  LK_CHECK(S_ISREG(st.st_mode) && st.st_uid == geteuid() && !(st.st_mode & 0077),
           "unexpected owner or type for packed staging file");
  LK_CHECK(unlinkat(directory, kPackedStage, 0) == 0, io_error("release interrupted packed write"));
}

// Every new payload keeps a hard link inside the private transaction until
// publication is durable. After a process exit the inode comparison limits
// rollback to links this transaction created. The directory rename commits
// the entire batch; cleanup of a committed batch only removes its extra links.
void finish_batch(int directory, const char* name, bool rollback) {
  const File batch(openat(directory, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (batch.fd < 0 && errno == ENOENT) return;
  LK_CHECK(batch.fd >= 0, io_error("open packed batch"));
  struct stat st {};
  LK_CHECK(fstat(batch.fd, &st) == 0 && st.st_uid == geteuid() && !(st.st_mode & 0077),
           "unexpected packed batch owner or permissions");
  const int stream_fd = dup(batch.fd);
  LK_CHECK(stream_fd >= 0, io_error("open packed batch stream"));
  std::unique_ptr<DIR, decltype(&closedir)> entries(fdopendir(stream_fd), closedir);
  if (!entries) {
    close(stream_fd);
    fail("cannot enumerate packed batch");
  }
  std::vector<std::string> names;
  while (true) {
    errno = 0;
    const auto* entry = readdir(entries.get());
    if (!entry) {
      LK_CHECK(errno == 0, io_error("enumerate packed batch"));
      break;
    }
    const std::string_view digest(entry->d_name);
    if (digest == "." || digest == "..") continue;
    LK_CHECK(is_digest(digest), "unexpected file in packed batch");
    names.emplace_back(digest);
  }
  if (rollback) {
    for (const auto& digest : names) {
      struct stat staged {}, published {};
      LK_CHECK(fstatat(batch.fd, digest.c_str(), &staged, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(staged.st_mode),
               "unexpected staged packed payload");
      if (fstatat(directory, digest.c_str(), &published, AT_SYMLINK_NOFOLLOW) == 0) {
        if (staged.st_dev == published.st_dev && staged.st_ino == published.st_ino)
          LK_CHECK(unlinkat(directory, digest.c_str(), 0) == 0, io_error("roll back packed payload"));
      } else {
        LK_CHECK(errno == ENOENT, io_error("inspect published packed payload"));
      }
    }
    LK_CHECK(fsync(directory) == 0, io_error("sync packed rollback"));
  }
  for (const auto& digest : names) {
    LK_CHECK(unlinkat(batch.fd, digest.c_str(), 0) == 0, io_error("release staged packed payload"));
  }
  LK_CHECK(unlinkat(directory, name, AT_REMOVEDIR) == 0, io_error("release packed batch"));
  LK_CHECK(fsync(directory) == 0, io_error("sync packed batch cleanup"));
}

void recover_batches(int directory) {
  finish_batch(directory, kPackedPending, true);
  finish_batch(directory, kPackedCommitted, false);
}

size_t stored_payload(int directory) {
  const int stream_fd = openat(directory, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  LK_CHECK(stream_fd >= 0, io_error("open page inventory"));
  std::unique_ptr<DIR, decltype(&closedir)> entries(fdopendir(stream_fd), closedir);
  if (!entries) {
    const auto message = io_error("open page inventory stream");
    close(stream_fd);
    fail(message);
  }
  size_t bytes = 0;
  std::unordered_set<ino_t> seen;
  while (true) {
    errno = 0;
    const auto* entry = readdir(entries.get());
    if (!entry) {
      LK_CHECK(errno == 0, io_error("read page inventory"));
      return bytes;
    }
    const std::string_view name(entry->d_name);
    // A process can exit between creating its staging file, publishing a
    // hard link and removing the staging name. Count that inode exactly once.
    if (!is_digest(name) && !name.starts_with(".pending-") && name != kPackedStage) continue;
    struct stat st {};
    LK_CHECK(fstatat(directory, entry->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0, io_error("inspect stored page"));
    LK_CHECK(S_ISREG(st.st_mode) && st.st_size >= 0, "invalid stored page type");
    if (!seen.insert(st.st_ino).second) continue;
    LK_CHECK(static_cast<uint64_t>(st.st_size) <= std::numeric_limits<size_t>::max() - bytes,
             "stored payload size overflow");
    bytes += static_cast<size_t>(st.st_size);
  }
}

std::string sha256(std::span<const std::byte> bytes) {
  LK_CHECK(!bytes.empty() && bytes.size() <= std::numeric_limits<CC_LONG>::max(), "invalid KV spill page size");
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
  constexpr char hex[] = "0123456789abcdef";
  std::string result;
  result.reserve(2 * sizeof(digest));
  for (unsigned char value : digest) {
    result.push_back(hex[value >> 4]);
    result.push_back(hex[value & 15]);
  }
  return result;
}

void no_cache(int fd) {
  LK_CHECK(fcntl(fd, F_NOCACHE, 1) == 0, io_error("enable F_NOCACHE"));
}

void check_reserve(int directory, size_t bytes) {
  struct statvfs disk {};
  LK_CHECK(fstatvfs(directory, &disk) == 0, io_error("read SSD capacity"));
  LK_CHECK(bytes <= std::numeric_limits<uint64_t>::max() - kSsdReserve, "KV spill reservation overflow");
  const uint64_t required = kSsdReserve + bytes;
  const uint64_t block = disk.f_frsize;
  LK_CHECK(block != 0 && disk.f_bavail >= required / block + (required % block != 0),
           "KV spill would exceed the 40 GiB SSD reserve");
}

void write_all(int fd, std::span<const std::byte> data) {
  for (size_t offset = 0; offset < data.size();) {
    const ssize_t count = pwrite(fd, data.data() + offset, data.size() - offset, static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    LK_CHECK(count >= 0, io_error("write page"));
    LK_CHECK(count != 0, "KV spill write made no progress");
    offset += static_cast<size_t>(count);
  }
}

void check_page(int fd, size_t size) {
  struct stat st {};
  LK_CHECK(fstat(fd, &st) == 0, io_error("inspect page"));
  LK_CHECK(S_ISREG(st.st_mode) && st.st_size >= 0 && static_cast<uint64_t>(st.st_size) == size,
           "KV spill page has an unexpected size or type");
  no_cache(fd);
}

void read_range(int fd, size_t start, std::span<std::byte> payload, std::atomic<size_t>& bytes_read) {
  for (size_t offset = 0; offset < payload.size();) {
    const ssize_t count = pread(fd, payload.data() + offset, payload.size() - offset, static_cast<off_t>(start + offset));
    if (count < 0 && errno == EINTR) continue;
    LK_CHECK(count >= 0, io_error("read page"));
    LK_CHECK(count != 0, "KV spill page ended early");
    bytes_read.fetch_add(static_cast<size_t>(count), std::memory_order_relaxed);
    offset += static_cast<size_t>(count);
  }
}

// The caller has already hashed expected. Comparing in chunks verifies the
// file without allocating a second copy of a potentially multi-MiB page.
void verify_bytes(int fd, std::span<const std::byte> expected, std::atomic<size_t>& bytes_read) {
  check_page(fd, expected.size());
  std::array<std::byte, 64 * 1024> buffer;
  for (size_t start = 0; start < expected.size();) {
    auto chunk = std::span(buffer).first(std::min(buffer.size(), expected.size() - start));
    read_range(fd, start, chunk, bytes_read);
    LK_CHECK(std::equal(chunk.begin(), chunk.end(), expected.begin() + start), "KV spill page digest mismatch");
    start += chunk.size();
  }
}

int open_digest(int directory, std::string_view digest) {
  LK_CHECK(is_digest(digest), "invalid KV spill digest");
  const std::string name(digest);
  const int fd = openat(directory, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  LK_CHECK(fd >= 0, io_error("open page"));
  return fd;
}

}  // namespace
#endif

KvSpillStore::KvSpillStore(const std::filesystem::path& directory, size_t mapped_budget_bytes,
                           std::shared_ptr<ByteBudget> shared_mapped_budget)
    : mapped_budget_(std::make_shared<ByteBudget>(mapped_budget_bytes, "KV backing", std::move(shared_mapped_budget))) {
#ifdef __APPLE__
  const File dir(open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
  LK_CHECK(dir.fd >= 0, io_error("open spill directory"));
  struct stat st {};
  LK_CHECK(fstat(dir.fd, &st) == 0, io_error("inspect spill directory"));
  LK_CHECK(st.st_uid == geteuid() && (st.st_mode & 0077) == 0,
           "KV spill directory must be private to the current user");
  directory_ = fcntl(dir.fd, F_DUPFD_CLOEXEC, 0);
  LK_CHECK(directory_ >= 0, io_error("retain spill directory"));
#else
  (void)directory;
  LK_CHECK(false, "KV spill requires macOS F_NOCACHE");
#endif
}

bool KvSpillStore::set_mapped_budget(size_t bytes) const { return mapped_budget_->set_limit(bytes); }

KvSpillStore::~KvSpillStore() {
#ifdef __APPLE__
  if (directory_ >= 0) close(directory_);
#endif
}

std::shared_ptr<const std::byte[]> KvSpillStore::map_page(std::span<const std::byte> padded,
                                                        size_t alignment) const {
  return map_rows(std::span(&padded, 1), padded.size(), alignment);
}

std::shared_ptr<const std::byte[]> KvSpillStore::map_rows(std::span<const std::span<const std::byte>> rows,
                                                        size_t size, size_t alignment) const {
#ifdef __APPLE__
  const long vm_page = sysconf(_SC_PAGESIZE);
  LK_CHECK(vm_page > 0 && size && alignment && alignment % static_cast<size_t>(vm_page) == 0 &&
               (alignment & (alignment - 1)) == 0 && size % alignment == 0 &&
               size <= static_cast<size_t>(std::numeric_limits<ssize_t>::max()) &&
               size <= std::numeric_limits<size_t>::max() - alignment, "invalid mapped KV page size");
  LK_CHECK(!rows.empty() && rows.size() <= IOV_MAX, "invalid mapped KV row count");
  std::vector<iovec> buffers;
  buffers.reserve(rows.size());
  size_t payload = 0;
  for (auto row : rows) {
    LK_CHECK(!row.empty() && row.size() <= size - payload, "invalid mapped KV row size");
    buffers.push_back({const_cast<std::byte*>(row.data()), row.size()});
    payload += row.size();
  }
  ByteBudget::Lease reservation(mapped_budget_, size);
  check_reserve(directory_, size);
  static std::atomic<uint64_t> ticket{0};
  const std::string name = ".fp16-" + std::to_string(getpid()) + "-" + std::to_string(ticket++);
  const File file(openat(directory_, name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
  LK_CHECK(file.fd >= 0, io_error("create mapped page"));
  LK_CHECK(unlinkat(directory_, name.c_str(), 0) == 0, io_error("unlink mapped page"));
  no_cache(file.fd);
  size_t first = 0;
  while (first < buffers.size()) {
    const ssize_t count = writev(file.fd, buffers.data() + first, static_cast<int>(buffers.size() - first));
    if (count < 0 && errno == EINTR) continue;
    LK_CHECK(count >= 0, io_error("write mapped KV rows"));
    LK_CHECK(count > 0, "mapped KV write made no progress");
    size_t consumed = static_cast<size_t>(count);
    while (first < buffers.size() && consumed >= buffers[first].iov_len) {
      consumed -= buffers[first++].iov_len;
    }
    if (consumed) {
      auto& partial = buffers[first];
      partial.iov_base = static_cast<std::byte*>(partial.iov_base) + consumed;
      partial.iov_len -= consumed;
    }
  }
  if (payload < size)
    LK_CHECK(ftruncate(file.fd, static_cast<off_t>(size)) == 0, io_error("pad mapped KV page"));

  // Reserve our own address range so MAP_FIXED cannot replace another allocation.
  // On Intel macOS a VM page can be smaller than the requested Metal alignment.
  const size_t total = size + alignment;
  void* base = mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
  LK_CHECK(base != MAP_FAILED, io_error("reserve aligned address"));
  const size_t prefix = -reinterpret_cast<uintptr_t>(base) & (alignment - 1);
  auto* address = static_cast<std::byte*>(base) + prefix;
  void* mapped = mmap(address, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, file.fd, 0);
  if (mapped == MAP_FAILED) {
    const int failure = errno;
    munmap(base, total);
    errno = failure;
    LK_CHECK(false, io_error("map FP16 page"));
  }
  if (prefix) munmap(base, prefix);
  if (alignment > prefix) munmap(address + size, alignment - prefix);
  return {address, [size, lease = std::move(reservation)](const std::byte* p) mutable {
    munmap(const_cast<std::byte*>(p), size);
    lease.reset();
  }};
#else
  (void)rows;
  (void)size;
  (void)alignment;
  LK_CHECK(false, "mapped KV backing requires macOS");
#endif
}

KvSpillStore::PackedStorage KvSpillStore::packed_storage() const {
#ifdef __APPLE__
  const DirectoryLock lock(directory_, LOCK_EX);
  recover_batches(directory_);
  return {stored_payload(directory_), packed_limit(directory_)};
#else
  LK_CHECK(false, "KV spill requires macOS F_NOCACHE");
#endif
}

bool KvSpillStore::set_packed_budget(size_t bytes) const {
#ifdef __APPLE__
  const DirectoryLock lock(directory_, LOCK_EX);
  recover_batches(directory_);
  clear_interrupted_stage(directory_);
  if (bytes < stored_payload(directory_)) return false;
  const auto old = packed_limit(directory_);
  if (bytes == old) return true;
  if (bytes == std::numeric_limits<size_t>::max()) {
    LK_CHECK(unlinkat(directory_, kPackedLimit, 0) == 0, io_error("remove packed limit"));
  } else {
    const File file(openat(directory_, kPackedStage, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
    LK_CHECK(file.fd >= 0, io_error("create packed limit"));
    const TempFile temp{directory_, kPackedStage};
    const auto text = std::to_string(bytes) + "\n";
    write_all(file.fd, std::as_bytes(std::span(text)));
    LK_CHECK(fsync(file.fd) == 0, io_error("sync packed limit"));
    LK_CHECK(renameat(directory_, kPackedStage, directory_, kPackedLimit) == 0, io_error("publish packed limit"));
  }
  LK_CHECK(fsync(directory_) == 0, io_error("sync packed limit directory"));
  return true;
#else
  (void)bytes;
  LK_CHECK(false, "KV spill requires macOS F_NOCACHE");
#endif
}

std::string KvSpillStore::write(std::span<const std::byte> packed) const {
  return write_pages(std::span(&packed, 1)).front();
}

std::string KvSpillStore::content_digest(std::span<const std::byte> payload) {
#ifdef __APPLE__
  return sha256(payload);
#else
  (void)payload;
  LK_CHECK(false, "KV spill requires macOS F_NOCACHE");
#endif
}

std::vector<std::string> KvSpillStore::write_pages(std::span<const std::span<const std::byte>> pages) const {
#ifdef __APPLE__
  std::vector<std::string> digests;
  digests.reserve(pages.size());
  for (const auto page : pages) digests.push_back(sha256(page));

  const DirectoryLock lock(directory_, LOCK_EX);
  recover_batches(directory_);
  clear_interrupted_stage(directory_);
  std::unordered_set<std::string_view> unique;
  std::vector<size_t> missing;
  size_t additional = 0;
  for (size_t i = 0; i < pages.size(); ++i) {
    if (!unique.insert(digests[i]).second) continue;
    const File existing(openat(directory_, digests[i].c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    if (existing.fd >= 0) {
      verify_bytes(existing.fd, pages[i], bytes_read_);
      continue;
    }
    LK_CHECK(errno == ENOENT, io_error("check content address"));
    LK_CHECK(pages[i].size() <= std::numeric_limits<size_t>::max() - additional, "packed batch size overflow");
    additional += pages[i].size();
    missing.push_back(i);
  }
  if (missing.empty()) return digests;
  const size_t limit = packed_limit(directory_);
  if (limit != std::numeric_limits<size_t>::max() &&
      (additional > limit || stored_payload(directory_) > limit - additional)) {
    throw ByteBudgetExceeded("lokahi: packed spill byte budget exceeded");
  }
  check_reserve(directory_, additional);
  LK_CHECK(mkdirat(directory_, kPackedPending, 0700) == 0, io_error("start packed batch"));
  const File batch(openat(directory_, kPackedPending, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  LK_CHECK(batch.fd >= 0, io_error("open new packed batch"));
  try {
    for (const auto i : missing) {
      const File file(openat(batch.fd, digests[i].c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
      LK_CHECK(file.fd >= 0, io_error("create pending page"));
      no_cache(file.fd);
      write_all(file.fd, pages[i]);
      LK_CHECK(fsync(file.fd) == 0, io_error("sync page"));
    }
    LK_CHECK(fsync(batch.fd) == 0 && fsync(directory_) == 0, io_error("sync staged packed batch"));
    for (const auto i : missing) {
      if (linkat(batch.fd, digests[i].c_str(), directory_, digests[i].c_str(), 0) != 0) {
        LK_CHECK(errno == EEXIST, io_error("publish page"));
        const File existing(open_digest(directory_, digests[i]));
        verify_bytes(existing.fd, pages[i], bytes_read_);
      }
    }
    LK_CHECK(fsync(directory_) == 0, io_error("sync packed page directory"));
    LK_CHECK(renameat(directory_, kPackedPending, directory_, kPackedCommitted) == 0, io_error("commit packed batch"));
    LK_CHECK(fsync(directory_) == 0, io_error("sync packed commit"));
  } catch (...) {
    recover_batches(directory_);
    throw;
  }
  finish_batch(directory_, kPackedCommitted, false);
  return digests;
#else
  (void)pages;
  LK_CHECK(false, "KV spill requires macOS F_NOCACHE");
#endif
}

void KvSpillStore::read(std::string_view digest, std::span<std::byte> packed) const {
#ifdef __APPLE__
  const File file(open_digest(directory_, digest));
  check_page(file.fd, packed.size());
  read_range(file.fd, 0, packed, bytes_read_);
  LK_CHECK(sha256(packed) == digest, "KV spill page digest mismatch");
#else
  (void)digest;
  (void)packed;
  LK_CHECK(false, "KV spill requires macOS F_NOCACHE");
#endif
}

bool KvSpillStore::verify_resident(std::string_view digest, std::span<const std::byte> resident) const {
#ifdef __APPLE__
  const File file(open_digest(directory_, digest));
  if (sha256(resident) != digest) return false;
  verify_bytes(file.fd, resident, bytes_read_);
  return true;
#else
  (void)digest;
  (void)resident;
  LK_CHECK(false, "KV spill requires macOS F_NOCACHE");
#endif
}

std::vector<std::byte> KvSpillStore::read_bounded(std::string_view digest, size_t max_bytes) const {
#ifdef __APPLE__
  const File file(open_digest(directory_, digest));
  struct stat st {};
  LK_CHECK(fstat(file.fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
               static_cast<uint64_t>(st.st_size) <= max_bytes, "invalid checkpoint descriptor size");
  std::vector<std::byte> bytes(static_cast<size_t>(st.st_size));
  no_cache(file.fd);
  read_range(file.fd, 0, bytes, bytes_read_);
  LK_CHECK(sha256(bytes) == digest, "checkpoint descriptor digest mismatch");
  return bytes;
#else
  (void)digest;
  (void)max_bytes;
  LK_CHECK(false, "KV spill requires macOS F_NOCACHE");
#endif
}

}  // namespace lokahi
