#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unistd.h>

#include "governor.h"
#include "half.h"
#include "kv_paged.h"
#include "kv_spill.h"

using namespace lokahi;

namespace {

void expect(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Operation>
void expect_error(Operation operation, std::string_view message) {
  try {
    operation();
  } catch (const std::exception& error) {
    if (std::string_view(error.what()).find(message) != std::string_view::npos) return;
    throw;
  }
  throw std::runtime_error("expected a KV spill error");
}

struct TempDirectory {
  std::filesystem::path path;
  ~TempDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

void packed_budget(const std::filesystem::path& directory) {
  const auto path = directory / "quota";
  std::filesystem::create_directory(path);
  std::filesystem::permissions(path, std::filesystem::perms::owner_all);
  KvSpillStore writer(path), other(path);
  const std::vector<std::byte> a(96, std::byte{1}), b(64, std::byte{2}), c(64, std::byte{3});
  const auto old = writer.write(a);
  expect(!other.set_packed_budget(95), "accepted a ceiling below pre-existing content");
  expect(other.set_packed_budget(160), "refused a valid ceiling");
  const std::array<std::span<const std::byte>, 3> batch{a, b, c};
  expect_error([&] { writer.write_pages(batch); }, "packed spill byte budget exceeded");
  expect(writer.packed_storage().payload_bytes == 96, "refused batch left partial pages");
  const std::array<std::span<const std::byte>, 3> repeated{b, b, a};
  const auto hashes = other.write_pages(repeated);
  expect(hashes.size() == 3 && hashes[0] == hashes[1] && hashes[2] == old, "batch lost content identity");
  KvSpillStore reopened(path);
  const auto full = reopened.packed_storage();
  expect(full.payload_bytes == 160 && full.limit_bytes == 160, "reopen reset durable accounting");
  expect(reopened.write(b) == hashes[0], "repeated write at the ceiling failed");
  expect_error([&] { reopened.write(c); }, "packed spill byte budget exceeded");
  std::filesystem::create_hard_link(path / old, path / ".pending-crash");
  expect(reopened.packed_storage().payload_bytes == 160, "staging alias double-counted its payload");
  {
    std::ofstream orphan(path / ".pending-unpublished");
    orphan << "1234";
  }
  expect(reopened.packed_storage().payload_bytes == 164, "orphaned staging bytes escaped accounting");
  expect(!reopened.set_packed_budget(160), "admitted a reduction below staged and published data");
  std::filesystem::remove(path / ".pending-unpublished");
  const auto stage = path / ".lokahi-packed-stage-v1";
  std::ofstream(stage) << "interrupted";
  std::filesystem::permissions(stage, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write);
  expect(reopened.packed_storage().payload_bytes == 171, "interrupted write was not accounted");
  expect(reopened.set_packed_budget(224), "could not raise ceiling");
  expect(!std::filesystem::exists(stage), "next writer failed to recover interrupted staging");
  expect(writer.write(c) != hashes[0] && writer.packed_storage().payload_bytes == 224, "admitted retry failed");
  expect(writer.set_packed_budget(std::numeric_limits<size_t>::max()), "could not remove packed ceiling");
  expect(other.packed_storage().limit_bytes == std::numeric_limits<size_t>::max(), "unlimited policy did not propagate");

  std::promise<void> start;
  const auto ready = start.get_future().share();
  expect(writer.set_packed_budget(288), "could not configure racing writers");
  auto race = [&](KvSpillStore& store, std::byte fill) {
    const std::vector<std::byte> page(64, fill);
    ready.wait();
    try {
      store.write(page);
      return true;
    } catch (const ByteBudgetExceeded&) {
      return false;
    }
  };
  auto first = std::async(std::launch::async, race, std::ref(writer), std::byte{4});
  auto second = std::async(std::launch::async, race, std::ref(other), std::byte{5});
  start.set_value();
  expect(first.get() != second.get() && writer.packed_storage().payload_bytes == 288,
         "independent writers exceeded shared directory budget");
  std::ofstream(path / ".lokahi-packed-limit-v1", std::ios::trunc) << "broken\n";
  expect_error([&] { writer.write(std::array{std::byte{9}}); }, "invalid packed byte limit");
}

void content_addressing(const std::filesystem::path& directory, const KvSpillStore& store) {
  const std::array input{std::byte{'a'}, std::byte{'b'}, std::byte{'c'}};
  constexpr std::string_view sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
  auto first = std::async(std::launch::async, [&] { return store.write(input); });
  expect(store.write(input) == sha && first.get() == sha, "same contents have different addresses");
  expect(std::distance(std::filesystem::directory_iterator(directory), std::filesystem::directory_iterator{}) == 1,
         "duplicate writes left more than one spill file");
  std::array<std::byte, input.size()> output{};
  store.read(sha, output);
  expect(output == input, "restored content differs from the original");
  expect_error([&] { store.read("../unexpected", output); }, "invalid KV spill digest");
  expect_error([&] { store.read(sha, std::span(output).first(1)); }, "unexpected size");
  // Exercise a partial final verification chunk on both deduplication and restore.
  std::vector<std::byte> large(2 * 64 * 1024 + 31, std::byte{0x54});
  const auto id = store.write(large);
  expect(store.write(large) == id, "multi-chunk write did not deduplicate");
  expect(store.verify_resident(id, large), "could not verify the original resident page");
  large.back() ^= std::byte{1};
  expect(!store.verify_resident(id, large), "accepted a different resident encoding");
  {
    std::fstream file(directory / id, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(-1, std::ios::end);
    file.put(static_cast<char>(std::to_integer<unsigned char>(large.back())));
    expect(static_cast<bool>(file), "could not change last verification chunk");
  }
  large.back() ^= std::byte{1};
  expect_error([&] { store.verify_resident(id, large); }, "KV spill page digest mismatch");
  expect_error([&] { store.write(large); }, "KV spill page digest mismatch");
}

void interrupted_batch(const std::filesystem::path& directory) {
  const auto root = directory / "crash";
  std::filesystem::create_directory(root);
  std::filesystem::permissions(root, std::filesystem::perms::owner_all);
  KvSpillStore store(root);
  const std::array a{std::byte{1}}, b{std::byte{2}}, c{std::byte{3}};
  const auto original = store.write(a);
  const auto second = KvSpillStore::content_digest(b), third = KvSpillStore::content_digest(c);
  auto setup = [&](const char* name) {
    auto stage = root / name;
    std::filesystem::create_directory(stage);
    std::filesystem::permissions(stage, std::filesystem::perms::owner_all);
    // An independently published object has the same bytes, a different inode.
    std::filesystem::copy_file(root / original, stage / original);
    std::ofstream(stage / second, std::ios::binary).put('\2');
    std::ofstream(stage / third, std::ios::binary).put('\3');
    std::filesystem::create_hard_link(stage / second, root / second);
    return stage;
  };
  auto pending = setup(".lokahi-packed-batch-v1");
  expect(store.packed_storage().payload_bytes == 1, "interrupted publishing consumed a durable reservation");
  expect(!std::filesystem::exists(pending) && !std::filesystem::exists(root / second) &&
             std::filesystem::exists(root / original), "rollback failed to isolate new links");
  auto committed = setup(".lokahi-packed-committed-v1");
  std::filesystem::create_hard_link(committed / third, root / third);
  expect(store.packed_storage().payload_bytes == 3 && !std::filesystem::exists(committed),
         "cleanup of a committed batch lost published objects");
  std::array<std::byte, 1> value;
  store.read(second, value);
  expect(value == b, "committed payload changed after restart");
}

void mapped_fp16(const std::filesystem::path& directory, const std::shared_ptr<KvSpillStore>& store) {
  constexpr size_t width = 3, count = 137;
  const std::array layers{PagedKvLayer{1, width}};
  PagedKvCache backed(layers, {.fp16_backing = store});
  PagedKvCache ordinary(layers);
  auto mapped = backed.lookup({});
  auto reference = ordinary.lookup({});
  std::array<int32_t, count> tokens{};
  std::iota(tokens.begin(), tokens.end(), 0);
  for (int token : tokens) {
    std::array<uint16_t, 2 * width> row;
    for (size_t i = 0; i < row.size(); ++i)
      row[i] = f32_to_f16((static_cast<int>((token + 1) * (i + 3) % 113) - 56) / 32.f);
    mapped.stage(token, row);
    reference.stage(token, row);
  }
  mapped.accept(count);
  reference.accept(count);
  const auto expected = reference.memory();
  const auto memory = mapped.memory();
  expect(memory.mapped_fp16_page_bytes == 2 * PagedKvCache::page_alignment &&
             expected.mapped_fp16_page_bytes == 0 && memory.cache_live_page_bytes == expected.cache_live_page_bytes,
         "expected two mapped blocks, one heap sink and a partial tail");
  expect(std::filesystem::is_empty(directory), "mapped scratch files must be unlinked while live");
  for (size_t i = 0; i < mapped.pages(); ++i) {
    const auto a = mapped.page(i), b = reference.page(i);
    expect(a.allocation_bytes == b.allocation_bytes && reinterpret_cast<uintptr_t>(a.bytes.get()) % 16384 == 0 &&
               std::equal(a.bytes.get(), a.bytes.get() + a.allocation_bytes, b.bytes.get()),
           "mapped page data, padding or alignment differ");
  }
  const std::array<float, width> q{1.f, -0.5f, 0.125f};
  expect(mapped.attend(0, 0, q, 0, count) == reference.attend(0, 0, q, 0, count),
         "attention over active mapped pages differs");
  const auto lease = mapped.page(2);
  auto fork = backed.lookup(tokens);
  expect(fork.page(2).bytes == lease.bytes, "prefix lookup copied the mapped block");
  mapped = backed.lookup({});
  fork = backed.lookup({});
  expect(mapped.memory().cache_live_page_bytes == lease.allocation_bytes, "last external lease lost its mapping");
  const auto last = reference.page(2);
  expect(std::equal(last.bytes.get(), last.bytes.get() + last.payload_bytes, lease.bytes.get()),
         "mapped bytes expired before their external lease");
  expect_error([&] { PagedKvCache invalid(layers, {.scalar_bits = 3, .fp16_backing = store}); },
               "invalid paged KV configuration");
}

void mapped_rows(const KvSpillStore& store) {
  constexpr size_t block = PagedKvCache::page_alignment;
  std::vector<std::byte> original(block * 2);
  for (size_t i = 0; i < original.size(); ++i) original[i] = std::byte(i % 251);
  const std::span<const std::byte> data(original);
  const std::array rows{data.subspan(block + 3, 13), data.first(block), data.subspan(block, 3)};
  std::vector<std::byte> expected;
  for (auto row : rows) expected.insert(expected.end(), row.begin(), row.end());
  expected.resize(original.size());
  const auto mapped = store.map_rows(rows, expected.size(), block);
  const auto single = store.map_page(expected, block);
  expect(std::equal(expected.begin(), expected.end(), mapped.get()) &&
         std::equal(expected.begin(), expected.end(), single.get()), "mapped rows or final padding differ");
  expect_error([&] { store.map_rows(rows, block, block); }, "invalid mapped KV row size");
  expect_error([&] { store.map_rows({}, block, block); }, "invalid mapped KV row count");
}

void prefix_roundtrip(const std::filesystem::path& directory, std::shared_ptr<const KvSpillStore> store, bool centered) {
  constexpr size_t width = 64, total = 199;
  const std::array layers{PagedKvLayer{1, width}};
  PagedKvCache cache(layers, {.fp16_tail = 32, .max_staged = total, .scalar_bits = 3, .seed = 19, .center_keys = centered});
  auto seq = cache.lookup({});
  std::array<int32_t, total> tokens{};
  std::iota(tokens.begin(), tokens.end(), 0);
  std::array<uint16_t, 2 * width> row{};
  for (const auto token : tokens) {
    for (size_t d = 0; d < row.size(); ++d) {
      row[d] = f32_to_f16((static_cast<int>((token + 3) * (d + 7) % 131) - 65) / 32.0f);
    }
    seq.stage(token, row);
  }
  seq.accept(total);
  seq.stage(total, row);
  expect_error([&] { seq.spill_cold_prefix(store); }, "idle resident prefix");
  expect(seq.staged() == 1, "spill changed a staged draft");
  seq.accept(0);

  const auto sink = seq.page(0).bytes;
  const auto tail = seq.page(3).bytes;
  const std::weak_ptr<const std::byte[]> old_cold = seq.page(1).bytes;
  std::array<float, width> query{};
  query[0] = 1.0f;
  query[5] = -0.5f;
  const auto expected = seq.attend(0, 0, query, 1, total);
  const auto second = [&] {
    const KvPageView page = seq.page(2);
    return std::vector<std::byte>(page.bytes.get(), page.bytes.get() + page.payload_bytes);
  }();
  const auto path = directory / store->write(second);
  const auto before = seq.memory();
  const auto cold_allocation = seq.page(1).allocation_bytes + seq.page(2).allocation_bytes;
  const auto cold_payload = seq.page(1).payload_bytes + seq.page(2).payload_bytes;

  {
    auto active = cache.lookup(tokens);
    expect(active.committed() == 196, "warm prefix not reusable");
    expect(seq.spill_cold_prefix(store) == 2, "wrong number of cold pages parked");
    const auto parked = seq.memory();
    expect(parked.resident_code_bytes == 0 && parked.resident_norm_bytes == 0 &&
               parked.resident_key_center_bytes == 0 &&
               parked.resident_fp16_row_bytes == parked.resident_page_payload_bytes,
           "spilled packed fields still count toward resident payload");
    expect(parked.spilled_payload_bytes == cold_payload && parked.fp16_equivalent_bytes == before.fp16_equivalent_bytes &&
               parked.resident_page_allocation_bytes + cold_allocation == before.resident_page_allocation_bytes &&
               parked.cache_live_page_bytes == before.cache_live_page_bytes,
           "parked sequence miscounted resident leases held by another sequence");
    expect(active.page(1).bytes == old_cold.lock(), "spill changed another sequence's lease");
    expect(seq.page(0).bytes == sink && seq.page(3).bytes == tail, "spill moved the FP16 sink or tail");
  }
  expect(old_cold.expired(), "parked prefix still holds a resident lease");
  expect_error([&] { seq.stage(total, row); }, "restore the spilled KV prefix");
  expect_error([&] { seq.attend(0, 0, query, 1, total); }, "restore the spilled KV prefix");

  {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.put(static_cast<char>(std::to_integer<unsigned char>(second.front()) ^ 1));
    expect(static_cast<bool>(file), "could not corrupt the generated fixture");
  }
  if (centered) {
    expect(seq.try_prefetch_spilled_prefix(), "could not submit corrupt prefix");
    expect(!seq.try_prefetch_spilled_prefix(), "submitted the same prefix twice");
  }
  expect_error([&] { seq.restore_spilled_prefix(); }, "digest mismatch");
  expect_error([&] { seq.page(1); }, "restore the spilled KV prefix");
  expect(cache.lookup(tokens).committed() == 4, "failed restore published a partial prefix");
  expect(seq.memory().cache_live_page_bytes + cold_allocation == before.cache_live_page_bytes,
         "failed restore retained an allocation");

  {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(second.data()), static_cast<std::streamsize>(second.size()));
    expect(static_cast<bool>(file), "could not repair the generated fixture");
  }
  if (centered) {
    // Allow one cold allocation but not the second: the failed read must
    // discard the first allocation and leave the whole prefix parked.
    const auto live = seq.memory().cache_live_page_bytes;
    cache.set_budget(KvBudgetResource::pages, live + cold_allocation / 2);
    expect(seq.try_prefetch_spilled_prefix(), "retry after corrupt prefetch failed");
    expect_error([&] { seq.restore_spilled_prefix(); }, "byte budget exceeded");
    expect(seq.memory().cache_live_page_bytes == live, "failed prefetch leaked page leases");
    expect(cache.lookup(tokens).committed() == 4, "allocation failure published a partial prefix");
    cache.set_budget(KvBudgetResource::pages, live + cold_allocation);
    expect(seq.try_prefetch_spilled_prefix(), "retry after budget refusal failed");
    expect_error([&] { seq.page(1); }, "restore the spilled KV prefix");
  }
  seq.restore_spilled_prefix();
  expect(!seq.try_prefetch_spilled_prefix(), "background reader accepted resident prefix");
  expect(seq.committed() == total && seq.attend(0, 0, query, 1, total) == expected, "restored attention differs");
  const auto after = seq.memory();
  expect(after.cache_live_page_bytes == before.cache_live_page_bytes && after.spilled_payload_bytes == 0 &&
             after.resident_page_payload_bytes == before.resident_page_payload_bytes,
         "restored page allocation counts differ");
  const auto restored = seq.page(2);
  expect(std::equal(second.begin(), second.end(), restored.bytes.get()), "restore changed packed page bytes");
  expect(after.resident_code_bytes == before.resident_code_bytes &&
             after.resident_norm_bytes == before.resident_norm_bytes &&
             after.resident_key_center_bytes == before.resident_key_center_bytes,
         "restore changed the packed payload breakdown");
  expect(reinterpret_cast<uintptr_t>(restored.bytes.get()) % PagedKvCache::page_alignment == 0 &&
             restored.allocation_bytes % PagedKvCache::page_alignment == 0,
         "restored page cannot be mapped by Metal");
  auto reused = cache.lookup(tokens);
  expect(reused.committed() == 196 && reused.page(2).bytes == restored.bytes, "restored prefix was not shared");
  seq.stage(total, row);
  seq.accept(1);
  expect(seq.committed() == total + 1, "restored prefix could not continue decoding");
}

void shared_prefix_restore(const std::filesystem::path& directory, std::shared_ptr<const KvSpillStore> store) {
  constexpr size_t width = 64, total = 4 + 16 * 64;
  const std::array layers{PagedKvLayer{1, width}};
  PagedKvCache cache(layers, {.fp16_tail = 64, .scalar_bits = 2, .center_keys = true});
  auto sequence = cache.lookup({});
  std::vector<int32_t> tokens(total);
  std::iota(tokens.begin(), tokens.end(), 0);
  std::array<uint16_t, width * 2> row{};
  for (const auto token : tokens) {
    for (size_t d = 0; d < row.size(); ++d)
      row[d] = f32_to_f16(static_cast<float>((token + d) % 19));
    sequence.stage(token, row);
    if (token == 3 || (token > 3 && (token - 3) % 64 == 0)) sequence.accept(sequence.staged());
  }
  auto active = cache.lookup(tokens);
  expect(active.committed() == total, "fixture did not share the full prefix");
  const auto before = active.memory();
  auto cold = active.page(active.pages() - 2);
  const std::span original(cold.bytes.get(), cold.payload_bytes);
  const auto path = directory / store->write(original);
  expect(sequence.spill_cold_prefix(store) == active.pages() - 2, "fixture parked the wrong pages");
  {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(-1, std::ios::end);
    file.put(static_cast<char>(std::to_integer<unsigned char>(original.back()) ^ 1));
    expect(static_cast<bool>(file), "could not corrupt shared spill fixture");
  }
  expect_error([&] { sequence.restore_spilled_prefix(); }, "digest mismatch");
  expect_error([&] { sequence.page(1); }, "restore the spilled KV prefix");
  expect(active.page(active.pages() - 2).bytes == cold.bytes, "failed restore disturbed live leases");
  {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(original.data()), static_cast<std::streamsize>(original.size()));
    expect(static_cast<bool>(file), "could not repair shared spill fixture");
  }
  sequence.restore_spilled_prefix();
  for (size_t i = 0; i < active.pages(); ++i)
    expect(sequence.page(i).bytes == active.page(i).bytes, "restore duplicated a shared lease");
  expect(active.memory().cache_peak_page_bytes == before.cache_peak_page_bytes,
         "restore of a fully resident prefix allocated duplicate pages");

  sequence.spill_cold_prefix(store);
  active.spill_cold_prefix(store);
  {
    auto abandoned = cache.lookup({});
    expect(sequence.try_prefetch_spilled_prefix(), "could not submit first parked prefix");
    expect(!active.try_prefetch_spilled_prefix(), "accepted competing background restore");
    abandoned = std::move(sequence);
    expect_error([&] { abandoned.page(1); }, "restore the spilled KV prefix");
  }
  expect(active.try_prefetch_spilled_prefix(), "abandoning a reader retained its permit");
  active.restore_spilled_prefix();
  sequence = cache.lookup(tokens);
  expect(sequence.committed() == total, "returning sequence did not publish its prefix");
  sequence.spill_cold_prefix(store);
  active.spill_cold_prefix(store);
  std::promise<void> start;
  const auto ready = start.get_future().share();
  auto first = std::async(std::launch::async, [&] { ready.wait(); sequence.restore_spilled_prefix(); });
  start.set_value();
  active.restore_spilled_prefix();
  first.get();
  for (size_t i = 0; i < active.pages(); ++i)
    expect(sequence.page(i).bytes == active.page(i).bytes, "concurrent restores kept duplicate page leases");
  expect(active.page(active.pages() - 2).bytes == cold.bytes, "restore copied an externally leased allocation");
  cold.bytes.reset();
  expect(active.memory().cache_live_page_bytes == before.cache_live_page_bytes,
         "concurrent restores retained extra cache allocations");
}

void repacked_prefix_restore(std::shared_ptr<const KvSpillStore> store) {
  constexpr size_t width = 64;
  const std::array layers{PagedKvLayer{1, width}};
  PagedKvCache cache(layers, {.fp16_tail = 64, .scalar_bits = 2, .center_keys = true});
  std::array<int32_t, 132> ids{};
  std::iota(ids.begin(), ids.end(), 0);
  std::array<uint16_t, 2 * width> row;
  auto extend = [&](PagedKvCache::Sequence& seq, std::span<const int32_t> tokens, const KvPagePacker& packer = {}) {
    for (int32_t id : tokens) {
      row.fill(f32_to_f16(static_cast<float>(1 + id % 23)));
      seq.stage(id, row);
    }
    seq.accept(tokens.size(), packer);
  };
  auto parked = cache.lookup({});
  extend(parked, std::span(ids).first(68));
  auto other = cache.lookup(std::span(ids).first(68));  // Keeps the first cold page's original FP16 lease.
  extend(parked, std::span(ids).subspan(68));
  const auto original = [&] {
    const auto view = parked.page(1);
    return std::vector<std::byte>(view.bytes.get(), view.bytes.get() + view.payload_bytes);
  }();
  expect(parked.spill_cold_prefix(store) == 1, "repack fixture did not park one page");
  ids.back() += 1;
  extend(other, std::span(ids).subspan(68), [&](const KvPageView&, std::span<std::byte> dst) {
    std::copy(original.begin(), original.end(), dst.begin());
    dst[4] ^= std::byte{1};  // A different, valid scalar index at the same radix node.
  });
  const auto repacked = other.page(1).bytes;
  parked.restore_spilled_prefix();
  expect(!parked.shareable() && parked.page(1).bytes != repacked, "restore reused a different packed encoding");
  expect(std::equal(original.begin(), original.end(), parked.page(1).bytes.get()), "lost the parked page contents");
  expect(cache.lookup(ids).page(1).bytes == repacked, "restore replaced the other branch's live encoding");
  std::array<int32_t, 64> continuation{};
  extend(parked, continuation);
  expect(parked.committed() == 196, "restored private prefix could not continue");
}

}  // namespace

int main() {
  const char* root = std::getenv("LOKAHI_KV_SPILL_TEST_DIR");
  if (root == nullptr) return 77;
  try {
    std::string name = (std::filesystem::path(root) / "kv-fixture-XXXXXX").string();
    const char* directory = mkdtemp(name.data());
    expect(directory != nullptr, "could not create the generated fixture directory");
    const TempDirectory temporary{directory};
    auto store = std::make_shared<KvSpillStore>(temporary.path);
    {
      constexpr size_t page = PagedKvCache::page_alignment;
      KvSpillStore limited(temporary.path, page);
      const std::vector<std::byte> data(page, std::byte{42});
      auto lease = limited.map_page(data, page);
      auto held = lease;
      lease.reset();
      expect_error([&] { limited.map_page(data, page); }, "KV backing byte budget exceeded");
      expect(held[0] == std::byte{42}, "refusal damaged a live mapped page");
      held.reset();
      expect(limited.map_page(data, page)[0] == std::byte{42}, "unmapped scratch did not release budget");
      KvSpillStore zero(temporary.path, 0);
      expect_error([&] { zero.map_page(data, page); }, "KV backing byte budget exceeded");

      const auto shared = std::make_shared<ByteBudget>(page, "runtime SSD scratch");
      KvSpillStore first_model(temporary.path, page, shared);
      KvSpillStore second_model(temporary.path, page, shared);
      auto first_page = first_model.map_page(data, page);
      expect_error([&] { second_model.map_page(data, page); }, "runtime SSD scratch byte budget exceeded");
      expect(shared->live() == page && first_page[0] == std::byte{42}, "scratch refusal disturbed the first model");
      first_page.reset();
      expect(second_model.map_page(data, page)[0] == std::byte{42}, "released disk budget did not admit another model");
      expect(shared->live() == 0 && shared->peak() == page, "scratch reservations did not return to zero");
    }
    mapped_rows(*store);
    mapped_fp16(temporary.path, store);
    content_addressing(temporary.path, *store);
    prefix_roundtrip(temporary.path, store, false);
    prefix_roundtrip(temporary.path, store, true);
    shared_prefix_restore(temporary.path, store);
    repacked_prefix_restore(store);
    packed_budget(temporary.path);
    interrupted_batch(temporary.path);
    std::cout << "KV spill and restore fixtures passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
