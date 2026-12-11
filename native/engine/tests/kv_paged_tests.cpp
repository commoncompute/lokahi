#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <future>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string_view>

#include "channel_rounding_fixture.h"
#include "governor.h"
#include "half.h"
#include "kv_paged.h"
#include "kv_spill.h"
#include "model.h"
#include "thread_pool.h"
#include "turboquant.h"
#include "vision.h"

using namespace lokahi;

namespace {

void expect(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename F>
void expect_error(F&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("expected failure");
}

std::vector<int32_t> ids(size_t size) {
  std::vector<int32_t> tokens;
  for (size_t i = 0; i < size; ++i) tokens.push_back(static_cast<int32_t>(i));
  return tokens;
}

// Two parked requests race for the single reader while a third request
// continues decoding. Reproduce every logit of the three resident lanes.
void test_competing_restores(const char* directory, const char* scratch) {
  LoadOptions options;
  options.backend = "metal";
  options.max_sequences = 3;
  options.max_context = 256;
  options.kv_cache = "tq2_5";
  options.kv_fp16_tail = 32;
  options.kv_page_layout = "channel-keys-corrected-values";
  options.prefill_f32_inputs = true;
  auto store = std::make_shared<KvSpillStore>(scratch);
  auto run = [&](bool park) {
    auto model = load_model(directory, options);
    const int vocab = model->vocab_size();
    std::vector<float> outputs;
    std::array<int32_t, 3> next{};
    size_t parked_bytes = 0;
    auto record = [&](int lane, const float* logits) {
      expect(std::all_of(logits, logits + vocab, [](float x) { return std::isfinite(x); }), "non-finite lane logits");
      next[lane] = static_cast<int32_t>(std::max_element(logits, logits + vocab) - logits);
      outputs.insert(outputs.end(), logits, logits + vocab);
    };
    for (int lane = 0; lane < 3; ++lane) {
      auto prompt = ids(lane == 2 ? 32 : 199);
      for (auto& token : prompt) token = (token + 31 * lane) % vocab;
      model->select_sequence(lane);
      record(lane, model->prefill(prompt.data(), static_cast<int>(prompt.size())));
      if (park && lane < 2) {
        expect(model->spill_cold_prefix(store) > 0, "returning lane did not spill");
        parked_bytes += model->paged_kv_memory().value().spilled_payload_bytes;
      }
    }
    if (park) {
      model->select_sequence(0);
      expect(model->try_prefetch_spilled_prefix(), "first return was refused");
      model->select_sequence(1);
      expect(!model->try_prefetch_spilled_prefix(), "second return exceeded the reader limit");
    }
    auto step = [&](int lane) {
      model->select_sequence(lane);
      record(lane, model->decode(next[lane]));
    };
    step(2);
    if (park) {
      model->select_sequence(0);
      model->restore_spilled_prefix();
      model->select_sequence(1);
      expect(model->try_prefetch_spilled_prefix(), "second return could not retry after the first finished");
    }
    step(0);
    step(2);
    if (park) {
      model->select_sequence(1);
      model->restore_spilled_prefix();
    }
    step(1);
    expect(store->bytes_read() == parked_bytes, "unexpected read volume for the two distinct prefixes");
    return outputs;
  };
  const auto resident = run(false);
  const auto restored = run(true);
  expect(resident.size() == restored.size() &&
             std::memcmp(resident.data(), restored.data(), resident.size() * sizeof(float)) == 0,
         "contended restore changed resident logits");
  std::cout << "{\"matched_logits\":" << resident.size() << ",\"restored_bytes\":" << store->bytes_read() << "}\n";
}

void test_metal_codec_table() {
  constexpr size_t width = 128;
  for (bool orthogonal : {false, true}) {
    TurboQuant codec(width, 3, 19, orthogonal);
    std::vector<float> table(codec.metal_table_floats());
    expect_error([&] { codec.write_metal_table(std::span(table).first(table.size() - 1)); });
    codec.write_metal_table(table);
    size_t offset = 0;
    for (auto values : {codec.centroids(), codec.rotation_signs()}) {
      for (double value : values) expect(table[offset++] == static_cast<float>(value), "invalid Metal table prefix");
    }
    // Multiple CPU users can first request their projection after a Metal upload.
    auto other = std::async(std::launch::async, [codec] { return codec.residual_projection().data(); });
    const auto projection = codec.residual_projection();
    expect(other.get() == projection.data(), "codec copies should share their CPU projection");
    for (size_t input = 0; input < width; ++input) {
      for (size_t output = 0; output < width; ++output) {
        expect(table[offset++] == static_cast<float>(projection[output * width + input]), "invalid Metal projection");
      }
    }
    expect(offset == table.size(), "wrong Metal table length");
  }
}

std::vector<float> fixture(size_t width, size_t position, size_t salt) {
  std::vector<float> result;
  for (size_t i = 0; i < width; ++i) {
    const size_t code = (17 * (position + 1) * (i + 3) + 29 * i * i + 31 * salt + 7 * (position + 3) * salt) % 211;
    result.push_back((static_cast<int>(code) - 105) / 64.0f);
  }
  return result;
}

std::vector<uint16_t> to_half(std::span<const float> row) {
  std::vector<uint16_t> result;
  for (float value : row) result.push_back(f32_to_f16(value));
  return result;
}

std::vector<uint16_t> kv_fixture(size_t width, size_t position) {
  auto row = to_half(fixture(width, position, 1));
  auto values = to_half(fixture(width, position, 2));
  row.insert(row.end(), values.begin(), values.end());
  return row;
}

void test_layer_major_cold_page() {
  const std::array layers = {PagedKvLayer{1, 64}, PagedKvLayer{2, 128}, PagedKvLayer{1, 64, 0}};
  PagedKvOptions options{.fp16_tail = 32, .scalar_bits = 2, .center_keys = true,
                         .channel_keys = true, .correct_page_values = true};
  PagedKvCache original(layers, options);
  options.layer_major = true;
  PagedKvCache reordered(layers, options);
  auto control = original.lookup({});
  auto candidate = reordered.lookup({});
  for (int32_t token : ids(101)) {
    const auto row = to_half(fixture(original.row_half_elements(), token, 3));
    control.stage(token, row);
    candidate.stage(token, row);
  }
  control.accept(101);
  candidate.accept(101);
  const auto a = control.page(1), b = candidate.page(1);
  expect(a.compressed && b.compressed && a.payload_bytes == b.payload_bytes, "expected equal-size cold pages");
  const size_t total = original.row_packed_bytes();
  const size_t second = original.layer_packed_offset(1);
  for (size_t layer : {0u, 1u}) {
    const size_t offset = layer == 0 ? 0 : second;
    const size_t stride = layer == 0 ? second : total - second;
    for (size_t t = 0; t < a.tokens; ++t) {
      const auto* record = a.bytes.get() + t * total + offset;
      const auto* moved = b.bytes.get() + a.tokens * offset + t * stride;
      expect(std::equal(record, record + stride, moved), "layer-major record differs");
    }
  }
  const size_t metadata = a.tokens * total;
  expect(std::equal(a.bytes.get() + metadata, a.bytes.get() + a.payload_bytes, b.bytes.get() + metadata),
         "page metadata moved");
  expect(reordered.layer_packed_offset(2) == reordered.layer_packed_offset(0) &&
         reordered.layer_packed_token_stride(2) == reordered.layer_packed_token_stride(0), "KV alias lost its owner");
}

void test_page_budget() {
  constexpr size_t page = PagedKvCache::page_alignment;
  auto budget = std::make_shared<ByteBudget>(page, "test");
  {
    ByteBudget::Lease pinned(budget, page);
    auto competing = std::async(std::launch::async, [&] {
      expect_error([&] { ByteBudget::Lease denied(budget, 1); });
    });
    competing.get();
    expect(!budget->set_limit(0) && budget->live() == page, "pressure invalidated live lease");
  }
  expect(budget->set_limit(0) && budget->live() == 0 && budget->peak() == page, "reservation leaked");
  expect_error([&] { ByteBudget::Lease denied(budget, 1); });
  expect(budget->set_limit(page), "could not grow limit");
  PagedKvCache cache(std::array{PagedKvLayer{1, 2}}, {.page_budget_bytes = page});
  auto a = cache.lookup({});
  const auto tokens = ids(68);
  const std::vector<uint16_t> rows(68 * 4, 0);
  a.append(std::span(tokens).first(4), std::span(rows).first(16));
  auto other = cache.lookup(tokens);
  expect(other.committed() == 4 && other.memory().cache_live_page_bytes == page, "shared page charged twice");
  expect_error([&] { a.append(std::span(tokens).subspan(4), std::span(rows).subspan(16)); });
  expect(a.committed() == 4 && a.staged() == 0 && other.committed() == 4 &&
         a.memory().cache_peak_page_bytes == page, "over-budget append changed committed cache");
  a = cache.lookup({});
  other = cache.lookup({});
  expect(a.memory().cache_live_page_bytes == 0, "last lease did not return budget");
  a.append(std::span(tokens).first(4), std::span(rows).first(16));
}

void test_runtime_budget() {
  constexpr size_t cap = 2 * PagedKvCache::page_alignment;
  const auto runtime = std::make_shared<ByteBudget>(cap, "test inference");
  const auto kv = std::make_shared<ByteBudget>(cap, "test KV", runtime);
  {
    const InferenceBudgetScope budget(runtime);
    InferenceVector<std::byte> weights(cap / 2);
    ByteBudget::Lease state(runtime, cap / 4);
    ByteBudget::Lease pages(kv, cap / 4);
    expect(runtime->live() == cap && kv->live() == cap / 4, "root missed a resource or double-counted it");
    expect_error([&] { ByteBudget::Lease denied(kv, 1); });
    ThreadPool pool(2);
    pool.parallel_for(2, [&](size_t, size_t) {
      expect(inference_budget() == runtime, "worker lost the inference budget");
      expect_error([&] { InferenceVector<std::byte> scratch(1); });
    });
    expect(kv->live() == cap / 4 && !runtime->set_limit(cap - 1), "refusal changed live reservations");
    pages.reset();
    InferenceVector<std::byte> scratch(cap / 4);
    expect(runtime->peak() == cap && runtime->live() == cap, "released resources did not make room for scratch");
  }
  expect(runtime->live() == 0 && kv->live() == 0, "inference leases were not released");
}

void test_private_row_budget() {
  constexpr size_t row_bytes = 4 * sizeof(uint16_t);
  PagedKvCache cache(std::array{PagedKvLayer{1, 2}}, {.private_row_budget_bytes = 2 * row_bytes});
  auto seq = cache.lookup({});
  const std::array<uint16_t, 4> row = {1, 2, 3, 4};
  seq.stage(0, row);
  seq.accept(1);
  auto fork = seq.fork_committed();
  expect(fork.memory().cache_live_private_row_bytes == row_bytes, "fork charged an immutable row twice");
  expect_error([&] { cache.set_budget(KvBudgetResource::private_rows, 0); });
  expect_error([&] { seq.stage_tokens(std::array<int32_t, 2>{1, 2}); });
  expect(seq.staged() == 0 && seq.committed() == 1 && seq.memory().cache_live_private_row_bytes == row_bytes,
         "denied staging changed the sequence or leaked a reservation");
  fork.stage(7, row);
  fork.accept(1);
  expect_error([&] { seq.stage(9, row); });
  fork = cache.lookup({});
  seq.stage(9, row);
  seq.accept(0);
  std::array<uint16_t, 4> restored{};
  expect(seq.copy_partial(restored) == 1 && restored == row, "fork or rejected draft damaged the prefix");
  // The next three input rows go straight into the sealed sink. They are
  // borrowed for this append and must fit even with no new private-row quota.
  cache.set_budget(KvBudgetResource::private_rows, row_bytes);
  seq.append(std::array<int32_t, 3>{1, 2, 3}, std::array<uint16_t, 12>{});
  expect(seq.committed() == 4 && seq.memory().cache_live_private_row_bytes == 0 &&
         seq.memory().cache_peak_private_row_bytes == 2 * row_bytes, "sealing did not release private rows");
  cache.set_budget(KvBudgetResource::private_rows, 0);
  expect_error([&] { seq.append(std::array<int32_t, 1>{4}, row); });
  expect(seq.committed() == 4 && seq.staged() == 0, "failed append changed the sealed prefix");
}

void test_radix_and_rollback() {
  const std::array layers = {PagedKvLayer{1, 2}, PagedKvLayer{1, 2, 0}, PagedKvLayer{1, 2, -1, true}};
  PagedKvCache cache(layers, {.max_context = 160, .max_staged = 160});
  expect(cache.row_half_elements() == 6, "layer and value aliases must not allocate duplicate rows");
  const auto tokens = ids(160);
  auto a = cache.lookup({});
  const std::array query = {0.0f, 0.0f};
  const auto row = to_half(std::array{1.f, 0.f, 2.f, 4.f, 8.f, 16.f});
  const auto rejected = to_half(std::array{1.f, 0.f, 200.f, 200.f, 8.f, 16.f});
  for (int i = 0; i < 3; ++i) a.stage(i, row);
  a.accept(3);
  expect(a.committed() == 3 && a.pages() == 0, "short accepted draft must stay in the private sink");
  for (int i = 3; i < 67; ++i) a.stage(i, row);
  a.accept(64);
  a.stage(67, row);
  a.stage(68, rejected);
  const auto draft = a.memory();
  expect(draft.fp16_equivalent_bytes == 69 * 12 && draft.private_row_allocation_bytes == 65 * 12 &&
             draft.resident_page_payload_bytes == 4 * 12 && draft.cache_live_page_bytes == PagedKvCache::page_alignment,
         "memory accounting lost staged rows or double-counted an alias");
  expect(cache.lookup(tokens).committed() == 4, "staged or partial pages must not enter the radix index");
  expect(a.attend(0, 0, query, 67, 69) == std::vector<float>({101, 102}), "verify cannot see staged KV");
  a.accept(1);
  expect(a.committed() == 68 && a.staged() == 0 && a.pages() == 2, "accept did not discard rejected KV");
  expect_error([&] { a.attend(0, 0, query, 68, 69); });
  expect(a.attend(1, 0, query, 3, 68) == std::vector<float>({2, 4}), "KV layer alias mismatch");
  expect(a.attend(2, 0, query, 3, 68) == std::vector<float>({8, 16}), "KV value alias mismatch");

  auto b = cache.lookup(tokens);
  expect(b.committed() == 68, "full committed prefix should be reusable");
  expect(b.page(1).bytes == a.page(1).bytes, "radix lookup copied a shared page");
  const auto shared = b.memory();
  expect(shared.resident_page_allocation_bytes == 2 * PagedKvCache::page_alignment &&
             shared.cache_live_page_bytes == shared.resident_page_allocation_bytes &&
             shared.private_row_allocation_bytes == 0 && shared.cache_peak_page_bytes >= shared.cache_live_page_bytes,
         "shared page allocations must be counted once across branches");
  expect(a.page(0).tokens == 4 && a.page(1).tokens == 64, "incorrect page lengths");
  const auto lease = a.page(1);
  expect(reinterpret_cast<uintptr_t>(lease.bytes.get()) % 16384 == 0 && lease.allocation_bytes % 16384 == 0,
         "page address and allocation length must be 16 KiB aligned");
  expect(lease.payload_bytes == 64 * 6 * sizeof(uint16_t), "FP16 page payload length mismatch");

  auto different = tokens;
  different[6] = 321;
  expect(cache.lookup(different).committed() == 4, "radix lookup reused a mismatched block");
  expect(cache.lookup(std::span(tokens).first(67)).committed() == 4, "partially matched radix block should miss");

  auto from_same_sink = cache.lookup(std::span(tokens).first(4));
  for (int i = 4; i < 68; ++i) from_same_sink.stage(i, rejected);
  expect_error([&] { from_same_sink.accept(64); });
  expect(from_same_sink.committed() == 4 && from_same_sink.staged() == 64 && cache.lookup(tokens).committed() == 68,
         "failed accept changed live state or the radix index");
  from_same_sink.accept(0);

  auto fork = [&](int offset) {
    auto seq = cache.lookup(std::span(tokens).first(68));
    for (int i = 68; i < 132; ++i) seq.stage(i + offset, row);
    seq.accept(64);
    expect(seq.page(1).bytes == lease.bytes, "concurrent branches lost their common page");
    return seq;
  };
  auto future = std::async(std::launch::async, [&] { return fork(1000); });
  auto left = fork(0);
  auto right = future.get();
  expect(left.page(2).bytes != right.page(2).bytes, "different tokens were merged into the same branch");
  expect(cache.lookup(tokens).committed() == 132, "radix lookup lost a concurrent branch");
  expect_error([&] { a.stage(0, std::array<uint16_t, 6>{0x7e00}); });
  expect_error([&] { a.accept(1); });
  expect_error([&] { cache.lookup(ids(161)); });
}

void test_append(int bits) {
  constexpr size_t width = 64, words = 2 * width;
  const std::array layers{PagedKvLayer{1, width}};
  const PagedKvOptions options{.max_context = 400, .fp16_tail = 32, .scalar_bits = bits, .center_keys = bits != 0};
  PagedKvCache cache(layers, options), control(layers, options);
  auto seq = cache.lookup({}), ref = control.lookup({});
  const auto tokens = ids(350);
  for (size_t count : {3, 1, 63, 1, 135, 1, 64, 3}) {
    const size_t begin = seq.committed();
    auto batch = std::span(tokens).subspan(begin, count);
    std::vector<uint16_t> rows;
    for (int32_t id : batch) {
      const auto row = kv_fixture(width, id);
      rows.insert(rows.end(), row.begin(), row.end());
      ref.stage(id, row);
    }
    if (begin == 68 && bits) {
      unsigned calls = 0;
      expect_error([&] {
        seq.append(batch, rows, [&](const KvPageView&, std::span<std::byte>) {
          if (++calls == 2) throw std::runtime_error("injected pack failure");
        });
      });
      expect(calls == 2 && seq.committed() == begin && seq.staged() == 0 &&
             cache.lookup(tokens).committed() == begin, "failed append published pages or retained input");
    }
    seq.append(batch, rows);
    std::fill(rows.begin(), rows.end(), uint16_t{0x7e00});  // Reuse the caller's scratch immediately.
    ref.accept(count);
    expect(seq.committed() == ref.committed() && seq.pages() == ref.pages(), "append sealed the wrong positions");
    for (size_t i = 0; i < ref.pages(); ++i) {
      auto a = seq.page(i), b = ref.page(i);
      expect(a.compressed == b.compressed && a.allocation_bytes == b.allocation_bytes &&
             std::equal(a.bytes.get(), a.bytes.get() + a.allocation_bytes, b.bytes.get()), "append page differs");
    }
    std::vector<uint16_t> a(seq.partial_tokens() * words), b(ref.partial_tokens() * words);
    expect(seq.copy_partial(a) == ref.copy_partial(b) && a == b, "append left its partial rows in caller scratch");
  }
  std::array<uint16_t, words> row{};
  const auto next = std::span(tokens).subspan(seq.committed(), 1);
  seq.stage(next[0], row);
  expect_error([&] { seq.append(next, row); });
  expect(seq.staged() == 1, "append discarded a pending draft");
  seq.accept(0);
  const size_t committed = seq.committed();
  row.back() = 0x7e00;
  expect_error([&] { seq.append(next, row); });
  expect_error([&] { seq.append(next, std::span(row).first(words - 1)); });
  expect(seq.committed() == committed && !seq.staged(), "invalid append changed the sequence");
}

void test_decoder_reset(const char* directory) {
  const auto tokens = ids(260);
  for (const char* mode : {"paged-f16", "tq2_5", "tq3_5"}) {
    LoadOptions options;
    options.backend = "cpu";
    options.cpu_threads = 1;
    options.max_context = 260;
    options.prefill_chunk = 96;
    options.kv_cache = mode;
    options.kv_center_keys = options.kv_cache != "paged-f16";
    const size_t packed_after_first_boundary = options.kv_cache == "paged-f16" ? 0 : 1;
    auto cold = load_model(directory, options);
    options.reuse_paged_prefix = true;
    auto warm = load_model(directory, options);
    cold->prefill(tokens.data(), 196);
    expect(cold->last_prefill_packed_pages() == 0, "last query ran before the first page graduated");
    cold->decode(tokens[196]);
    expect(cold->last_prefill_packed_pages() == 0, "answer decode changed the prompt's page range");
    cold->prefill(tokens.data() + 197, 1);
    expect(cold->last_prefill_packed_pages() == packed_after_first_boundary,
           "appended prompt did not see the first eligible cold page");
    for (bool verify_first : {false, true}) {
      cold->reset();
      warm->reset();
      warm->prefill(tokens.data(), 240);
      expect(warm->last_prefill_packed_pages() == packed_after_first_boundary,
             "wrong cold page count during the prompt");
      warm->reset();
      expect(warm->last_prefill_packed_pages() == 0, "reset retained the previous prompt's page range");
      const size_t retained = warm->paged_kv_memory()->cache_live_page_bytes;
      expect(retained > 0, "fixture requires a retained FP16 sink and complete pages");
      auto invalid = tokens;
      invalid[239] = warm->vocab_size();
      expect_error([&] { warm->prefill(invalid.data(), 240); });
      expect_error([&] { warm->decode(warm->vocab_size()); });
      expect(warm->position() == 0 && warm->reused_prefix_tokens() == 0 &&
                 warm->paged_kv_memory()->cache_live_page_bytes == retained,
             "invalid input consumed the reusable prefix");
      for (size_t i = 0; i < tokens.size(); ++i) {
        if (i == 0 && verify_first) {
          const float* expected = cold->verify(tokens.data(), 3);
          const float* actual = warm->verify(tokens.data(), 3);
          expect(std::equal(expected, expected + 3 * cold->vocab_size(), actual), "first draft changed logits");
          expect_error([&] { warm->prefill(invalid.data() + 239, 1); });
          cold->accept(1);
          warm->accept(1);
        } else {
          const float* expected = cold->decode(tokens[i]);
          const float* actual = warm->decode(tokens[i]);
          expect(std::equal(expected, expected + cold->vocab_size(), actual), "cold replay changed logits");
        }
        if (i == 0) expect(warm->paged_kv_memory()->cache_live_page_bytes == 0,
                           "first recomputed token kept the previous request's pages");
      }
    }
  }
}

void test_injected_retry(const char* directory, const char* backend) {
  const auto tokens = ids(224);
  PromptInjection image;
  image.positions = {210, 211};
  image.blocks = {{210, 212}};
  image.grids = {{1, 2}};
  for (int i = 0; i < 2 * 128; ++i) image.rows.push_back(static_cast<float>((i % 11) - 5));

  for (const char* mode : {"f16", "paged-f16", "tq2_5", "tq3_5"}) {
    LoadOptions options;
    options.backend = backend;
    options.cpu_threads = 1;
    options.max_context = static_cast<int>(tokens.size());
    options.prefill_chunk = 64;
    options.kv_cache = mode;
    options.kv_center_keys = options.kv_cache.starts_with("tq");
    auto model = load_model(directory, options);
    auto replay = [&](bool inject, bool retry) {
      model->reset();
      model->prefill(tokens.data(), 200);
      model->verify(tokens.data() + 200, 3);
      if (retry) {
        const int32_t bad = model->vocab_size();
        expect_error([&] { model->decode(bad); });
        expect_error([&] { model->verify(&bad, 1); });
        expect_error([&] { model->prefill(&bad, 1); });
        expect_error([&] { model->prefill(tokens.data(), 22); });  // Only 21 positions remain.
      }
      if (inject) model->inject(image);
      if (retry) {
        expect_error([&] { model->verify(tokens.data() + 203, 1); });
        expect_error([&] { model->prefill(tokens.data() + 203, 4); });  // Ends before either image row.
        expect_error([&] { model->generate_greedy({tokens[203]}, 1, false, nullptr); });
        expect(model->position() == 203, "failed prefill moved the decoder position");
      }
      model->accept(1);
      const float* logits = model->prefill(tokens.data() + 201, 12);
      std::vector<float> result(logits, logits + model->vocab_size());
      logits = model->decode(tokens[213]);
      result.insert(result.end(), logits, logits + model->vocab_size());
      expect(model->position() == 214, "retry committed a different sequence length");
      return result;
    };
    const auto text = replay(false, false);
    const auto reference = replay(true, false);
    expect(reference != text, "fixture does not distinguish image features from text");
    expect(replay(true, true) == reference, "retry lost image features or accepted rejected draft rows");
    if (options.backend == "metal" && options.kv_cache == "f16") {
      options.tuning.prefill_passes_per_buffer = 1;
      model = load_model(directory, options);
      expect(replay(true, false) == reference, "command-buffer boundary changed hybrid prefill or continuation logits");
    }
  }
}

void test_hybrid_prefix(const char* directory, const char* backend) {
  for (const char* mode : {"paged-f16", "tq2_5", "tq3_5"}) {
    LoadOptions options;
    options.backend = backend;
    options.cpu_threads = 1;
    options.max_context = 320;
    options.prefill_chunk = 31;
    options.kv_cache = mode;
    options.kv_center_keys = options.kv_cache.starts_with("tq");
    if (options.kv_center_keys) options.kv_fp16_tail = 65;
    auto cold = load_model(directory, options);
    options.reuse_paged_prefix = true;
    auto warm = load_model(directory, options);
    expect(options.backend == warm->backend() && options.backend == cold->backend(), "hybrid test backend mismatch");
    auto prompt = ids(244);
    for (auto& id : prompt) id %= warm->vocab_size();
    auto compare = [&](const float* a, const float* b) {
      expect(std::equal(a, a + warm->vocab_size(), b), "recurrent prefix changed logits");
    };
    auto replay = [&](bool hit) {
      cold->reset();
      warm->reset();
      const int32_t invalid = warm->vocab_size();
      expect_error([&] { warm->prefill(&invalid, 1); });
      compare(cold->prefill(prompt.data(), static_cast<int>(prompt.size())),
              warm->prefill(prompt.data(), static_cast<int>(prompt.size())));
      const int reused = warm->reused_prefix_tokens();
      expect(hit ? reused >= 196 && reused < static_cast<int>(prompt.size()) : reused == 0,
             "wrong hybrid checkpoint match");
      // Advance far enough to change the active recurrent state and move
      // former hot pages past the compression boundary.
      for (int i = 0; i < 64; ++i) compare(cold->decode(i), warm->decode(i));
      cold->verify(prompt.data(), 3);
      warm->verify(prompt.data(), 3);
      cold->accept(1);
      warm->accept(1);
      compare(cold->decode(2), warm->decode(2));
    };
    replay(false);
    prompt.back() ^= 1;
    replay(true);
    prompt.insert(prompt.end(), {7, 8, 9});
    replay(true);
    prompt[100] ^= 1;
    replay(false);
    replay(true);
    // Starting with decode or verification after reset must release the old
    // snapshot, even if the caller then resets without a new prefill.
    for (bool verify_first : {false, true}) {
      warm->reset();
      cold->reset();
      if (verify_first) {
        compare(cold->verify(prompt.data(), 2), warm->verify(prompt.data(), 2));
        warm->accept(1);
        cold->accept(1);
      } else {
        compare(cold->decode(prompt[0]), warm->decode(prompt[0]));
      }
      expect(warm->paged_kv_memory()->checkpoint_recurrent_bytes == 0, "new request kept stale recurrent state");
      replay(false);
    }
    prompt.resize(69);
    replay(false);
    if (std::string_view(warm->architecture()) == "qwen3_5") {
      PromptInjection image;
      image.positions = {4, 5};
      image.blocks = {{4, 6}};
      image.grids = {{1, 2}};
      image.rows.resize(2 * 128, 0.5f);
      cold->reset();
      warm->reset();
      cold->inject(image);
      warm->inject(image);
      compare(cold->prefill(prompt.data(), 69), warm->prefill(prompt.data(), 69));
      expect(warm->reused_prefix_tokens() == 0, "image prompt reused a text checkpoint");
      replay(false);
    }
  }
}

void test_video_prefix_retry(const char* directory, const char* backend) {
  auto encoder = VisionEncoder::load(directory, backend, 1);
  expect(encoder && encoder->video_token_id() >= 0, "expected a video fixture");
  std::array<Image, 3> frames;
  for (size_t t = 0; t < frames.size(); ++t) {
    frames[t] = {32, 32, std::vector<uint8_t>(32 * 32 * 3)};
    for (size_t i = 0; i < frames[t].rgb.size(); ++i)
      frames[t].rgb[i] = static_cast<uint8_t>(13 * i + (t + 1) * (i / 5 + 37));
  }
  const std::vector<ImageFeatures> features = {encoder->encode_frame_pair(frames[0], frames[1]),
                                                encoder->encode_frame_pair(frames[2], frames[2])};
  const auto grid = encoder->video_token_grid(32, 32, 4);
  expect(grid == std::pair{2, 2} && features[0].deepstack.size() == 2, "expected two deepstack layers on a 2x2 grid");
  auto tokens = ids(224);
  for (int start : {4, 14})
    std::fill_n(tokens.begin() + start, grid.first * grid.second, encoder->video_token_id());
  const auto video = place_images(tokens, 0, encoder->video_token_id(), encoder->text_hidden_size(),
                                  features, {grid, grid});
  for (const char* mode : {"f16", "paged-f16", "tq2_5", "tq3_5"}) {
    LoadOptions options;
    options.backend = backend;
    options.cpu_threads = 1;
    options.reuse_paged_prefix = true;
    options.max_context = static_cast<int>(tokens.size());
    options.prefill_chunk = 64;
    options.kv_cache = mode;
    options.kv_center_keys = options.kv_cache.starts_with("tq");
    auto model = load_model(directory, options);
    auto prefill = [&] {
      const float* logits = model->prefill(tokens.data(), 208);
      return std::vector<float>(logits, logits + model->vocab_size());
    };
    const auto text = prefill();
    model->reset();
    prefill();
    if (options.kv_cache != "f16") expect(model->reused_prefix_tokens() > 0, "expected a text prefix hit");
    model->reset();
    model->inject(video);
    expect_error([&] { model->prefill(tokens.data(), 14); });  // The second pair is missing.
    const auto retry = prefill();
    expect(model->reused_prefix_tokens() == 0, "text prefix reused for video retry");
    model->reset();
    model->inject(video);
    const auto clean = prefill();
    expect(retry == clean, "video retry changed logits");
    expect(!std::equal(clean.begin(), clean.end(), text.begin(), [](float a, float b) {
      return std::abs(a - b) < 0.01f;
    }), "video fixture did not exercise a material change from text-only logits");
  }
}

// Slot zero advances first. Slot one's next token seals a page that the
// fixed budget cannot fit. Retry slot zero and compare all logits with a
// separate model to check both its page cache and its recurrent bank.
void test_failed_paged_batch(const char* directory) {
  LoadOptions opts;
  opts.backend = "metal";
  opts.kv_cache = "paged-f16";
  opts.max_context = 160;
  opts.prefill_chunk = 32;
  opts.max_sequences = 2;
  opts.kv_page_budget_bytes = 2 * PagedKvCache::page_alignment;
  auto model = load_model(directory, opts);
  const auto tokens = ids(80);
  for (int first : {3, 6}) {
    for (int lane : {0, 1}) {
      model->select_sequence(lane);
      model->reset();
    }
    model->select_sequence(0);
    model->prefill(tokens.data(), first);
    model->select_sequence(1);
    model->prefill(tokens.data(), 67);
    try {
      model->decode_batch({{0, 42, {}, 0}, {1, 43, {}, 0}});
      throw std::runtime_error("expected a refused KV allocation");
    } catch (const ByteBudgetExceeded&) {
      // The second lane needs a page that cannot fit alongside the first.
    }
    expect(model->sequence() == 1 && model->position() == 67, "rejected batch changed selected lane");
    model->select_sequence(0);
    expect(model->position() == first, "rejected batch advanced an earlier lane");
    // Release the competing lease before retrying the page-boundary case.
    model->select_sequence(1);
    model->reset();
    model->select_sequence(0);
    const auto* next = model->decode(39);
    const std::vector<float> retried(next, next + model->vocab_size());
    model->reset();
    model->prefill(tokens.data(), first);
    const auto* control = model->decode(39);
    expect(std::equal(retried.begin(), retried.end(), control), "failed batch changed retry logits");
  }
}

void test_backing_retry(const char* directory, const char* backend, const char* scratch) {
  LoadOptions options;
  options.backend = backend;
  options.cpu_threads = 1;
  options.max_context = 256;
  options.prefill_chunk = 128;
  options.kv_cache = "paged-f16";
  options.kv_backing_dir = scratch;
  auto model = load_model(directory, options);
  const auto tokens = ids(200);
  // The caller owns this temporary directory. Existing mappings survive
  // the permission change, while creating a new backing file must fail.
  auto deny_one_write = [&](auto operation) {
    using namespace std::filesystem;
    permissions(scratch, perms::owner_read | perms::owner_exec);
    std::string error;
    try {
      operation();
    } catch (const std::exception& e) {
      error = e.what();
    }
    permissions(scratch, perms::owner_all);
    expect(error.find("create mapped page") != std::string::npos, "expected a mapped page creation failure");
  };
  for (int start : {0, 64, 65, 67, 128}) {
    const int count = start < 68 ? 68 - start : 132 - start;
    auto replay = [&](bool retry) {
      model->reset();
      if (start) model->prefill(tokens.data(), start);
      if (retry) {
        // Fail with different inputs to expose stale state on a clean retry.
        deny_one_write([&] {
          if (count == 1) model->decode(tokens[start + 1]);
          else model->prefill(tokens.data() + start + 1, count);
        });
        expect(model->position() == start, "failed page publication advanced the sequence");
      }
      const float* y = model->prefill(tokens.data() + start, count);
      std::vector<float> result(y, y + model->vocab_size());
      for (int i = 0; i < 4; ++i) {
        y = model->decode(tokens[start + count + i]);
        result.insert(result.end(), y, y + model->vocab_size());
      }
      return result;
    };
    const auto clean = replay(false);
    expect(clean == replay(true), "page-write retry changed hybrid decoder logits");
  }
  // A failed speculative publication must leave the original draft available
  // for a shorter accept. Subsequent tokens can seal the page normally.
  auto accept_prefix = [&](bool retry) {
    model->reset();
    model->prefill(tokens.data(), 64);
    model->verify(tokens.data() + 64, 4);
    if (retry) deny_one_write([&] { model->accept(4); });
    model->accept(2);
    expect(model->position() == 66, "shorter draft acceptance lost the committed prefix");
    const float* y = model->prefill(tokens.data() + 67, 5);
    return std::vector<float>(y, y + model->vocab_size());
  };
  const auto accepted = accept_prefix(false);
  expect(accepted == accept_prefix(true), "page-write failure changed subsequent draft acceptance");

  if (std::string_view(model->architecture()) != "qwen3_5") return;
  options.prefill_chunk = 4;
  model = load_model(directory, options);
  // The second pass seals at token 68. A clip may have completed,
  // straddled the commit boundary, or not started when that write fails.
  for (auto [start, clip_start] : {std::pair{64, 65}, {60, 61}, {60, 63}, {60, 65}}) {
    auto continuation = [&](bool fail) {
      model->reset();
      model->prefill(tokens.data(), start);
      const int end = fail ? 68 : 64;
      const int frames = std::clamp(end - clip_start, 0, 2);
      if (frames) {
        PromptInjection clip;
        clip.blocks = {{clip_start, clip_start + frames}};
        clip.grids = {{1, 1}};
        for (int i = 0; i < frames; ++i) {
          clip.positions.push_back(clip_start + i);
          clip.video_time.push_back(65520 * i);
          const auto feature = fixture(128, clip_start + i, 3);
          clip.rows.insert(clip.rows.end(), feature.begin(), feature.end());
        }
        model->inject(std::move(clip));
      }
      if (fail) deny_one_write([&] { model->prefill(tokens.data() + start, end - start); });
      else if (end > start) model->prefill(tokens.data() + start, end - start);
      expect(model->position() == 64, "video retry lost the committed position");
      std::vector<float> result;
      for (int i = 0; i < 5; ++i) {
        const float* y = model->decode(tokens[100 + i]);
        result.insert(result.end(), y, y + model->vocab_size());
      }
      return result;
    };
    const auto clean = continuation(false);
    expect(continuation(true) == clean, "failed video prefill changed subsequent text logits");
  }
}

void test_layer_major_staging() {
  const std::array layers = {PagedKvLayer{1, 2}, PagedKvLayer{1, 2, 0}, PagedKvLayer{1, 2}};
  PagedKvCache cache(layers);
  auto seq = cache.lookup({});
  seq.stage_tokens(std::array<int32_t, 2>{1, 2});
  const std::array key = {1.f, 2.f};
  const std::array value = {3.f, 4.f};
  std::array<float, 1> scores;
  expect_error([&] { seq.dot_products(0, 0, key, 0, scores); });
  expect_error([&] { seq.write_layer(1, 0, key, value); });
  seq.write_layer(0, 0, key, value);
  seq.dot_products(1, 0, key, 0, scores);
  expect(scores[0] == 5.f, "layer alias cannot read a completed staged row");
  expect_error([&] { seq.accept(1); });
  expect(seq.committed() == 0 && seq.staged() == 2, "incomplete stage was committed");
  seq.write_layer(2, 0, key, value);
  seq.accept(1);
  std::array<float, 2> out;
  seq.weighted_values(2, 0, 0, std::array{1.f}, out);
  expect(out == value && seq.committed() == 1 && seq.staged() == 0, "layer-major accept lost its kept KV");
}

void test_input_namespace_isolation() {
  const std::array layers = {PagedKvLayer{1, 2}};
  PagedKvCache cache(layers);
  const auto tokens = ids(68);
  auto text = cache.lookup({});
  for (const auto id : tokens) text.stage(id, to_half(std::array{1.f, 2.f, 3.f, 4.f}));
  text.accept(tokens.size());

  auto media = cache.lookup(std::span(tokens).first(4));
  media.isolate();
  for (const auto id : std::span(tokens).subspan(4)) media.stage(id, to_half(std::array{1.f, 2.f, 5.f, 6.f}));
  media.accept(64);
  expect(media.page(0).bytes == text.page(0).bytes && media.page(1).bytes != text.page(1).bytes,
         "namespace isolation changed the shared prefix or aliased the new input");
  expect(cache.lookup(tokens).page(1).bytes == text.page(1).bytes,
         "private input replaced the token-indexed prefix");
  expect(media.attend(0, 0, std::array{0.f, 0.f}, 4, 68) == std::vector<float>({5.f, 6.f}),
         "private input is not visible to its own sequence");
}

PagedKvCache::Sequence mixed_sequence(PagedKvCache& cache, size_t width = 64) {
  auto seq = cache.lookup({});
  for (int32_t i = 0; i < 150; ++i) seq.stage(i, kv_fixture(width, i));
  seq.accept(150);
  seq.stage(150, kv_fixture(width, 150));
  return seq;
}

void test_tiers() {
  const std::array layers = {PagedKvLayer{1, 64}};
  PagedKvCache cache(layers, {.fp16_tail = 32, .max_staged = 160, .scalar_bits = 3, .seed = 19});
  auto owner = mixed_sequence(cache);
  expect(owner.pages() == 3 && owner.packed_pages() == 1 &&
             !owner.page(0).compressed && owner.page(1).compressed && !owner.page(2).compressed,
         "unexpected sink, compressed page or FP16 tail");
  expect(owner.page(1).payload_bytes == 64 * (3 * 64 / 8 * 2 + 64 / 8 + 12), "incorrect packed record size");
  const auto tokens = ids(151);
  auto existing = cache.lookup(tokens);
  expect(existing.committed() == 132 && existing.page(1).bytes == owner.page(1).bytes,
         "last complete warm page should make the older packed prefix reusable");
  expect(cache.lookup(std::span(tokens).first(80)).committed() == 4,
         "lookup must not expose a compressed page as the hot tail");

  // An earlier cached consumer must keep its original FP16 page when a
  // longer branch graduates the page to the compressed tier.
  const std::array alias_layers = {PagedKvLayer{1, 64, -1, true}};
  PagedKvCache alias_cache(alias_layers, {.fp16_tail = 32, .max_staged = 160, .scalar_bits = 2});
  auto short_seq = alias_cache.lookup({});
  for (int32_t i = 0; i < 68; ++i) short_seq.stage(i, to_half(fixture(64, i, 1)));
  short_seq.accept(68);
  auto long_seq = alias_cache.lookup(tokens);
  for (int32_t i = 68; i < 100; ++i) long_seq.stage(i, to_half(fixture(64, i, 1)));
  long_seq.accept(32);
  expect(long_seq.pages() == 2 && long_seq.committed() == 100, "tail graduation must work before a page seals");
  expect(short_seq.packed_pages() == 0 && long_seq.packed_pages() == 1 &&
             !short_seq.page(1).compressed && long_seq.page(1).compressed, "incorrect tiers across branches");
  expect(long_seq.page(1).payload_bytes == 64 * (2 * 64 / 8 + 64 / 8 + 8), "packed value alias was duplicated");

  for (int32_t i = 100; i < 132; ++i) long_seq.stage(i, to_half(fixture(64, i, 1)));
  long_seq.accept(32);
  auto hot = alias_cache.lookup(std::span(tokens).first(68));
  auto cold = alias_cache.lookup(std::span(tokens).first(132));
  expect(hot.committed() == 68 && hot.packed_pages() == 0 && hot.page(1).bytes == short_seq.page(1).bytes,
         "short resumed prefix lost its original FP16 page");
  expect(cold.committed() == 132 && cold.packed_pages() == 1 && cold.page(1).bytes == long_seq.page(1).bytes &&
             cold.page(2).bytes == long_seq.page(2).bytes,
         "long resumed prefix selected the wrong precision with both page versions live");

  // Replay a compacted block as newest FP16 tokens. The replay's radix
  // subtree must not reuse descendants from the older trajectory.
  const auto old_descendant = owner.page(2).bytes;
  auto replay = cache.lookup(std::span(tokens).first(68));
  for (int32_t i = 4; i < 68; ++i) replay.stage(i, kv_fixture(64, i + 200));
  replay.accept(64);
  expect(cache.lookup(tokens).committed() == 68, "replayed prefix incorrectly inherited old KV descendants");
  expect(owner.page(2).bytes == old_descendant, "replay invalidated an active branch");
}

void test_retained_partial(size_t tail) {
  const std::array layers = {PagedKvLayer{1, 64}};
  PagedKvCache cache(layers, {.fp16_tail = tail, .max_staged = 256, .scalar_bits = 2});
  auto owner = cache.lookup({});
  const auto tokens = ids(261);
  for (int i = 0; i < 256; ++i) owner.stage(i, kv_fixture(64, i));
  owner.accept(256);
  const auto input = std::span(tokens).first(255);
  expect(cache.lookup(input).committed() == 4, "fixture needs a missing FP16 page at the sealed boundary");
  auto verify = [&] {
    auto resumed = cache.lookup(input, &owner);
    expect(resumed.committed() == 255 && resumed.partial_tokens() == 59, "lost a valid retained partial prefix");
    for (size_t i = 0; i < resumed.pages(); ++i)
      expect(resumed.page(i).bytes == owner.page(i).bytes, "retained lookup copied a sealed page");
    std::vector<uint16_t> rows(59 * cache.row_half_elements());
    expect(resumed.copy_partial(rows) == 59, "missing private FP16 rows");
    for (int i = 0; i < 59; ++i) {
      auto expected = kv_fixture(64, 196 + i);
      expect(std::equal(expected.begin(), expected.end(), rows.begin() + i * expected.size()), "wrong private row");
    }
    auto different = std::vector<int32_t>(input.begin(), input.end());
    different[249] = 999;
    expect(cache.lookup(different, &owner).committed() == 249, "reused past the first changed token");
    // Neither tail can serve a query at 140 from the packed-only prefix
    // using the tiers available at that earlier position.
    expect(cache.lookup(input.first(140), &owner).committed() < 140, "reused an unavailable hot representation");
  };
  verify();
  for (int i = 256; i < 260; ++i) owner.stage(i, kv_fixture(64, i));
  expect(cache.lookup(tokens, &owner).committed() == 256, "retained lookup used unaccepted draft rows");
  owner.accept(4);
  verify();  // The same rows now live in a sealed FP16 page.
  owner.isolate();
  expect(cache.lookup(input, &owner).partial_tokens() == 0, "retained lookup copied isolated input");
  PagedKvCache foreign(layers);
  expect_error([&] { foreign.lookup(input, &owner); });
}

void test_packer_failure_rolls_back(int prefix) {
  const std::array layers = {PagedKvLayer{1, 64}};
  PagedKvCache cache(layers, {.fp16_tail = 32, .max_staged = 160, .scalar_bits = 3});
  auto seq = cache.lookup({});
  const auto tokens = ids(164);
  for (int32_t i = 0; i < prefix; ++i) seq.stage(i, kv_fixture(64, i));
  seq.accept(prefix);  // Either just the sink or a sink and FP16 page, plus seven private rows.
  auto shared = cache.lookup(std::span(tokens).first(prefix));
  const size_t sealed = shared.pages();
  const auto last_page = shared.page(sealed - 1).bytes;
  std::vector<uint16_t> partial(7 * cache.row_half_elements());
  expect(seq.copy_partial(partial) == 7, "unexpected private page length");
  for (int32_t i = prefix; i < 164; ++i) seq.stage(i, kv_fixture(64, i));
  const size_t count = tokens.size() - prefix;

  int packs = 0;
  expect_error([&] {
    seq.accept(count, [&](const KvPageView& source, std::span<std::byte> destination) {
      expect(!source.compressed && source.tokens == 64, "packer must receive a sealed FP16 block");
      expect(seq.pages() == sealed && seq.page(sealed - 1).bytes == last_page,
             "packer observed a partially published acceptance");
      if (++packs == 2) throw std::runtime_error("simulated GPU failure");
      std::fill(destination.begin(), destination.end(), std::byte{});
    });
  });
  expect(packs == 2 && seq.committed() == static_cast<size_t>(prefix) && seq.staged() == count &&
             seq.packed_pages() == 0 && seq.page(sealed - 1).bytes == last_page,
         "failed pack changed the owning sequence");
  std::vector<uint16_t> after(partial.size());
  expect(seq.copy_partial(after) == 7 && after == partial, "failed pack changed private rows");
  expect(cache.lookup(tokens).committed() == shared.committed(), "failed pack exposed new radix pages");
  seq.accept(count);
  expect(seq.committed() == 164 && seq.staged() == 0 && seq.packed_pages() == 2 &&
             seq.page(1).compressed && seq.page(2).compressed,
         "failed pack could not be retried");
  expect(shared.page(sealed - 1).bytes == last_page && !shared.page(sealed - 1).compressed,
         "retry replaced another branch's FP16 lease");
  after.resize(32 * cache.row_half_elements());
  expect(seq.copy_partial(after) == 32, "retry changed private page length");
  for (size_t i = 0; i < 32; ++i) {
    const auto expected = kv_fixture(64, 132 + i);
    expect(std::equal(expected.begin(), expected.end(), after.begin() + i * expected.size()), "retry lost staged KV");
  }
}

void test_fp16_layer_in_cold_page() {
  constexpr size_t width = 64;
  const std::array layers = {PagedKvLayer{1, width}, PagedKvLayer{1, width, -1, true, true},
                             PagedKvLayer{1, width, 1, true}};
  const PagedKvOptions options{.fp16_tail = 32, .max_staged = 100};
  PagedKvCache fp16(layers, options);
  PagedKvOptions packed_options = options;
  packed_options.scalar_bits = 3;
  PagedKvCache packed(layers, packed_options);
  auto reference = fp16.lookup({});
  auto mixed = packed.lookup({});
  for (int32_t i = 0; i < 100; ++i) {
    auto row = kv_fixture(width, i);
    const auto shared = to_half(fixture(width, i, 3));
    row.insert(row.end(), shared.begin(), shared.end());
    reference.stage(i, row);
    mixed.stage(i, row);
  }
  reference.accept(100);
  mixed.accept(100);
  const auto page = mixed.page(1);
  expect(page.compressed && packed.layer_codec(0) && !packed.layer_codec(1) && !packed.layer_codec(2),
         "cold page did not keep the owning layer and its alias in FP16");
  const auto memory = mixed.memory();
  expect(memory.quantized_kv_layers == 1 && memory.fp16_kv_layers == 1 && mixed.quantized_pages() == 1 &&
             reference.memory().fp16_kv_layers == 2 && reference.quantized_pages() == 0,
         "cold coverage must count physical KV owners");
  expect(memory.resident_fp16_row_bytes == (4 * 3 + 64) * width * sizeof(uint16_t) &&
             memory.resident_norm_bytes == 64 * 12 && memory.resident_code_bytes == 64 * width * 7 / 8,
         "resident payload counted a protected layer or its alias incorrectly");
  const auto query = fixture(width, 0, 4);
  expect(mixed.attend(2, 0, query, 4, 100) == reference.attend(1, 0, query, 4, 100),
         "mixed page changed protected KV or its alias offset");
  expect(mixed.attend(0, 0, query, 4, 100) != reference.attend(0, 0, query, 4, 100),
         "mixed page failed to compress the remaining KV");
}

void test_weighted_packed_values() {
  constexpr size_t width = 128, total = 231;
  const auto query = fixture(width, 7, 3);
  for (bool centered : {false, true}) {
    for (bool alias : {false, true}) {
      const std::array layers{PagedKvLayer{1, width, -1, alias}};
      PagedKvCache cache(layers, {.fp16_tail = 32, .max_staged = total, .scalar_bits = 3, .center_keys = centered});
      auto seq = cache.lookup({});
      for (int t = 0; t < static_cast<int>(total - 1); ++t)
        seq.stage(t, alias ? to_half(fixture(width, t, 1)) : kv_fixture(width, t));
      seq.accept(total - 1);
      seq.stage(total - 1, alias ? to_half(fixture(width, total - 1, 1)) : kv_fixture(width, total - 1));
      const auto memory = seq.memory();
      const size_t vectors = alias && !centered ? 1 : 2;
      expect(seq.packed_pages() == 3 &&
                 memory.resident_code_bytes == 3 * 64 * width * (vectors * 3 + 1) / 8 &&
                 memory.resident_norm_bytes == 3 * 64 * (vectors + 1) * sizeof(float) &&
                 memory.resident_key_center_bytes == (centered ? 3 * width * sizeof(uint16_t) : 0),
             "incorrect packed payload for centered or shared values");
      for (const auto& [begin, end] : {std::pair<size_t, size_t>{1, total}, {11, 77}, {200, total}}) {
        const auto reference = seq.attend(0, 0, query, begin, end);
        std::vector<float> scores(end - begin), output(width);
        seq.dot_products(0, 0, query, begin, scores);
        const float peak = *std::max_element(scores.begin(), scores.end());
        float denom = 0;
        for (float& v : scores) {
          v = std::exp((v - peak) / std::sqrt(static_cast<float>(width)));
          denom += v;
        }
        for (float& v : scores) v /= denom;
        seq.weighted_values(0, 0, begin, scores, output);
        std::vector<float> grouped_weights(scores);
        grouped_weights.insert(grouped_weights.end(), scores.rbegin(), scores.rend());
        std::vector<float> grouped(2 * width), reversed(width);
        seq.weighted_values(0, 0, begin, grouped_weights, grouped, 2);
        seq.weighted_values(0, 0, begin, std::span(grouped_weights).last(scores.size()), reversed);
        expect(std::equal(output.begin(), output.end(), grouped.begin()) &&
                   std::equal(reversed.begin(), reversed.end(), grouped.begin() + width),
               "sharing decoded values changed a query's reduction");
        for (size_t d = 0; d < width; ++d)
          expect(std::abs(output[d] - reference[d]) < 2e-6f, "packed value sum differs from per-row reconstruction");
      }
    }
  }
}

void emit_values(std::span<const float> values) {
  std::cout << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << values[i];
  }
  std::cout << ']';
}

void emit_hex(std::span<const std::byte> bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::cout << '"';
  for (std::byte byte : bytes) {
    const unsigned value = std::to_integer<unsigned>(byte);
    std::cout << digits[value >> 4] << digits[value & 15];
  }
  std::cout << '"';
}

void emit_four_lane_fixture() {
  constexpr size_t width = 64, prefix = 201;
  const std::array layers{PagedKvLayer{1, width}};
  const std::array<size_t, 4> lengths{3, 62, 66, 132};
  const auto tokens = ids(prefix);
  std::cout << std::setprecision(17) << '[';
  for (int bits : {0, 2, 3}) {
    PagedKvCache cache(layers, {.fp16_tail = 64, .scalar_bits = bits,
                               .center_keys = bits != 0});
    auto parent = cache.lookup({});
    for (size_t i = 0; i < prefix; ++i) parent.stage(tokens[i], kv_fixture(width, i));
    parent.accept(prefix);
    std::vector<PagedKvCache::Sequence> lanes;
    for (size_t lane = 0; lane < lengths.size(); ++lane) {
      lanes.push_back(cache.lookup(tokens, &parent));
      auto& seq = lanes.back();
      expect(seq.committed() == prefix, "four-lane lookup lost a shared prompt row");
      for (size_t i = 0; i < parent.pages(); ++i)
        expect(seq.page(i).bytes == parent.page(i).bytes, "four-lane lookup duplicated a sealed prefix");
    }
    for (size_t step = 0; step < lengths.back(); ++step) {
      for (size_t lane : {2u, 0u, 3u, 1u}) {
        if (step >= lengths[lane]) continue;
        auto& seq = lanes[lane];
        if (step == 2) {
          seq.stage(9999, kv_fixture(width, 9999));
          seq.accept(0);
        }
        const int32_t id = static_cast<int32_t>(600 + lane * 311 + step);
        seq.stage(id, kv_fixture(width, static_cast<size_t>(id)));
        seq.accept(1);
      }
    }
    size_t summed = 0, unique = 0;
    std::set<const std::byte*> pages;
    const auto account = [&](const PagedKvCache::Sequence& seq) {
      for (size_t i = 0; i < seq.pages(); ++i) {
        const auto page = seq.page(i);
        summed += page.allocation_bytes;
        if (pages.insert(page.bytes.get()).second) unique += page.allocation_bytes;
      }
    };
    account(parent);
    for (const auto& lane : lanes) account(lane);
    expect(unique == parent.memory().cache_live_page_bytes && unique < summed,
           "simultaneous branches did not share the measured allocations");
    expect(parent.committed() == prefix, "a child modified the retained prompt");
    if (bits) std::cout << ',';
    std::cout << "{\"bits\":" << bits << ",\"sum_sealed_bytes\":" << summed
              << ",\"unique_sealed_bytes\":" << unique << ",\"lanes\":[";
    for (size_t i = 0; i < lanes.size(); ++i) {
      const auto& seq = lanes[i];
      expect(seq.committed() == prefix + lengths[i], "a divergent lane advanced the wrong number of rows");
      if (i) std::cout << ',';
      std::cout << "{\"length\":" << seq.committed() << ",\"attention\":";
      emit_values(seq.attend(0, 0, fixture(width, 17 + i, 3), 0, seq.committed()));
      std::cout << '}';
    }
    std::cout << "]}";
  }
  std::cout << "]\n";
}

void emit_key_dot_trials() {
  constexpr size_t width = 64;
  const std::array layers = {PagedKvLayer{1, width, -1, true}};
  const auto query = fixture(width, 5, 3);
  std::cout << std::setprecision(17) << '[';
  for (int bits : {2, 3}) {
    for (bool centered : {false, true}) {
      // The centered case has a large shared component along the query.
      // The native page must put its contribution back into the estimate.
      std::vector<std::vector<uint16_t>> rows;
      for (int pos = 0; pos < 100; ++pos) {
        auto key = fixture(width, pos, 1);
        if (centered)
          for (size_t d = 0; d < width; ++d) key[d] += 4 * query[d];
        rows.push_back(to_half(key));
      }
      std::array<float, 512> scores;
      for (size_t seed = 0; seed < scores.size(); ++seed) {
        PagedKvCache cache(layers, {.fp16_tail = 32, .max_staged = rows.size(), .scalar_bits = bits,
                                   .seed = seed, .center_keys = centered});
        auto seq = cache.lookup({});
        for (size_t pos = 0; pos < rows.size(); ++pos) seq.stage(static_cast<int32_t>(pos), rows[pos]);
        seq.accept(rows.size());
        expect(seq.page(1).compressed, "key-dot trial did not exercise a cold page");
        seq.dot_products(0, 0, query, 7, std::span(scores).subspan(seed, 1));
      }
      if (bits != 2 || centered) std::cout << ',';
      std::cout << "{\"bits\":" << bits << ",\"centered\":" << (centered ? "true" : "false") << ",\"scores\":";
      emit_values(scores);
      std::cout << '}';
    }
  }
  std::cout << "]\n";
}

void test_channel_rounding_boundary() {
  constexpr size_t width = 64;
  for (const auto& fixture : test::channel_rounding_cases) {
    const std::array layers = {PagedKvLayer{1, width}};
    PagedKvCache cache(layers, fixture.options());
    auto seq = cache.lookup({});
    std::array<uint16_t, width * 2> row{};
    for (int i = 0; i < 101; ++i) {
      row[0] = fixture.first_key(i);
      seq.stage(i, row);
    }
    seq.accept(101);
    expect(fixture.matches(seq.page(1)), "wrong code at the stochastic rounding threshold");
  }
}

void test_snapshot_serialize_and_truncate() {
  constexpr size_t width = 64;
  const std::array layers = {PagedKvLayer{2, width}};
  const auto query = fixture(width, 13, 3);
  const auto tokens = ids(160);

  // 1. FP16 paged KV: full restore (sealed pages + partial tail) and mid-page truncation.
  {
    PagedKvCache src_cache(layers, {.max_staged = 160, .scalar_bits = 0});
    auto src = src_cache.lookup({});
    for (size_t i = 0; i < 150; ++i) src.stage(tokens[i], kv_fixture(width * 2, i));
    src.accept(150);
    expect(src.committed() == 150 && src.pages() == 3 && src.partial_tokens() == 18, "unexpected fp16 page layout");
    const auto blob = src.serialize_snapshot();

    PagedKvCache dst_cache(layers, {.max_staged = 160, .scalar_bits = 0});
    auto full = dst_cache.deserialize_snapshot(blob, std::span(tokens).first(150));
    expect(full.committed() == 150 && full.pages() == 3 && full.partial_tokens() == 18 && !full.shareable(),
           "fp16 full snapshot restore mismatch");
    expect(full.attend(0, 1, query, 0, 150) == src.attend(0, 1, query, 0, 150),
           "fp16 full snapshot attention mismatch");

    // Mid-page truncation at 40 tokens (4 sink + 36 partial rows from page 1) + continuation to 75 tokens.
    auto trunc = dst_cache.deserialize_snapshot(blob, std::span(tokens).first(40));
    expect(trunc.committed() == 40 && trunc.pages() == 1 && trunc.partial_tokens() == 36,
           "fp16 mid-page truncation layout mismatch");
    expect(trunc.attend(0, 0, query, 0, 40) == src.attend(0, 0, query, 0, 40),
           "fp16 truncated snapshot attention mismatch");
    for (size_t i = 40; i < 75; ++i) trunc.stage(tokens[i], kv_fixture(width * 2, i));
    trunc.accept(35);
    expect(trunc.committed() == 75 && trunc.attend(0, 1, query, 0, 75) == src.attend(0, 1, query, 0, 75),
           "fp16 post-restore continuation mismatch");
  }

  // 2. TurboQuant tq3_5: compressed cold pages + FP16 tail + partial rows, plus hot-tail truncation guard.
  {
    const PagedKvOptions tq_opts{.fp16_tail = 32, .max_staged = 160, .scalar_bits = 3, .seed = 19, .center_keys = true};
    PagedKvCache src_cache(layers, tq_opts);
    auto src = src_cache.lookup({});
    for (size_t i = 0; i < 150; ++i) src.stage(tokens[i], kv_fixture(width * 2, i));
    src.accept(150);
    expect(src.packed_pages() > 0 && src.partial_tokens() == 18, "tq3_5 source did not pack cold pages");
    const auto blob = src.serialize_snapshot();

    PagedKvCache dst_cache(layers, tq_opts);
    auto full = dst_cache.deserialize_snapshot(blob, std::span(tokens).first(150));
    expect(full.committed() == 150 && full.packed_pages() == src.packed_pages(), "tq3_5 full restore mismatch");
    expect(full.attend(0, 0, query, 0, 150) == src.attend(0, 0, query, 0, 150), "tq3_5 full attention mismatch");

    // Truncating inside the FP16 tail (140 >= last_compressed_end(68) + fp16_tail(32)) preserves 140 tokens.
    auto hot_trunc = dst_cache.deserialize_snapshot(blob, std::span(tokens).first(140));
    expect(hot_trunc.committed() == 140, "tq3_5 hot-tail truncation should preserve 140 tokens");

    // Truncating into the already-compressed region (50 < 68 + 32) safely clamps to sink_tokens (4).
    auto cold_clamp = dst_cache.deserialize_snapshot(blob, std::span(tokens).first(50));
    expect(cold_clamp.committed() == PagedKvCache::sink_tokens && cold_clamp.packed_pages() == 0,
           "tq3_5 cold-region truncation did not clamp to sink");
  }
}

void emit_fixture(bool centered, bool orthogonal = false) {
  std::cout << std::setprecision(17) << "{\"rows\":[";
  bool first = true;
  for (const size_t width : {64, 128, 256, 512}) {
    for (const int bits : {2, 3, 4}) {
      TurboQuant codec(width, bits, 19, orthogonal);
      const auto q = fixture(width, 5, 3);
      const auto k = to_half(fixture(width, 7, 1));
      const auto v = to_half(fixture(width, 9, 2));
      std::vector<std::byte> key(codec.key_bytes()), value(codec.value_bytes());
      std::vector<float> decoded(width);
      codec.pack(k, true, key);
      codec.pack(v, false, value);
      codec.decode_value(value, decoded);
      if (!first) std::cout << ',';
      first = false;
      std::cout << "{\"width\":" << width << ",\"bits\":" << bits
                << ",\"dot\":" << codec.key_dot(codec.prepare_query(q), key) << ",\"key\":";
      emit_hex(key);
      std::cout << ",\"value\":";
      emit_hex(value);
      std::cout << ",\"decoded\":";
      emit_values(decoded);
      std::cout << '}';
    }
  }
  const std::array layers = {PagedKvLayer{1, 64}};
  const auto query = fixture(64, 5, 3);
  PagedKvCache cache(layers, {.fp16_tail = 32, .max_staged = 160, .scalar_bits = 3, .seed = 19, .orthogonal_sketch = orthogonal});
  auto seq = mixed_sequence(cache);
  std::cout << "],\"mixed\":";
  emit_values(seq.attend(0, 0, query, 1, 151));
  PagedKvCache fp16(layers, {.max_staged = 160});
  auto exact = mixed_sequence(fp16);
  std::cout << ",\"fp16\":";
  emit_values(exact.attend(0, 0, query, 1, 151));
  const std::array alias_layers = {PagedKvLayer{1, 64, -1, true}};
  PagedKvCache aliased(alias_layers, {.fp16_tail = 32, .max_staged = 160, .scalar_bits = 3, .seed = 19, .center_keys = centered, .orthogonal_sketch = orthogonal});
  auto same_kv = aliased.lookup({});
  for (int32_t i = 0; i < 150; ++i) same_kv.stage(i, to_half(fixture(64, i, 1)));
  same_kv.accept(150);
  same_kv.stage(150, to_half(fixture(64, 150, 1)));
  std::cout << ",\"aliased\":";
  emit_values(same_kv.attend(0, 0, query, 1, 151));
  std::cout << ",\"mixed_cases\":[";
  first = true;
  for (size_t width : {64, 128, 256, 512}) {
    const std::array geometry = {PagedKvLayer{1, width}};
    for (int bits : {2, 3, 4}) {
      if (bits == 4 && !centered) continue;
      PagedKvCache packed(geometry, {.fp16_tail = 32, .max_staged = 160, .scalar_bits = bits, .seed = 19, .center_keys = centered, .orthogonal_sketch = orthogonal});
      auto seq = mixed_sequence(packed, width);
      if (!first) std::cout << ',';
      first = false;
      std::cout << "{\"width\":" << width << ",\"bits\":" << bits << ",\"attention\":";
      emit_values(seq.attend(0, 0, fixture(width, 5, 3), 1, 151));
      if (centered) {
        const auto page = seq.page(1);
        const auto* codec = packed.layer_codec(0);
        const auto offset = packed.layer_center_offset(0);
        expect(page.payload_bytes == offset + width * sizeof(uint16_t), "wrong centered page payload");
        std::cout << ",\"mean\":";
        emit_hex({page.bytes.get() + offset, width * sizeof(uint16_t)});
        std::cout << ",\"key\":";
        emit_hex({page.bytes.get() + 3 * packed.row_packed_bytes(), codec->key_bytes()});
      }
      std::cout << '}';
    }
  }
  std::cout << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && (std::string_view(argv[1]) == "--fixture" || std::string_view(argv[1]) == "--centered-fixture")) {
      emit_fixture(std::string_view(argv[1]) == "--centered-fixture");
    } else if (argc == 2 && std::string_view(argv[1]) == "--orthogonal-fixture") {
      emit_fixture(true, true);
    } else if (argc == 2 && std::string_view(argv[1]) == "--key-dot-trials") {
      emit_key_dot_trials();
    } else if (argc == 2 && std::string_view(argv[1]) == "--four-lane-fixture") {
      emit_four_lane_fixture();
    } else if (argc == 3 && std::string_view(argv[1]) == "--decoder-reset") {
      test_decoder_reset(argv[2]);
    } else if ((argc == 3 || argc == 4) && std::string_view(argv[1]) == "--hybrid-prefix") {
      test_hybrid_prefix(argv[2], argc == 4 ? argv[3] : "cpu");
    } else if (argc == 4 && std::string_view(argv[1]) == "--injected-retry") {
      test_injected_retry(argv[2], argv[3]);
    } else if (argc == 3 && std::string_view(argv[1]) == "--paged-batch-retry") {
      test_failed_paged_batch(argv[2]);
    } else if (argc == 5 && std::string_view(argv[1]) == "--backing-retry") {
      test_backing_retry(argv[2], argv[3], argv[4]);
    } else if (argc == 4 && std::string_view(argv[1]) == "--competing-restores") {
      test_competing_restores(argv[2], argv[3]);
    } else if (argc == 4 && std::string_view(argv[1]) == "--video-prefix-retry") {
      test_video_prefix_retry(argv[2], argv[3]);
    } else {
      test_metal_codec_table();
      test_channel_rounding_boundary();
      test_page_budget();
      test_runtime_budget();
      test_private_row_budget();
      test_radix_and_rollback();
      for (int bits : {0, 2, 3}) test_append(bits);
      test_layer_major_staging();
      test_layer_major_cold_page();
      test_input_namespace_isolation();
      test_tiers();
      test_weighted_packed_values();
      test_packer_failure_rolls_back(11);
      test_packer_failure_rolls_back(75);
      test_retained_partial(32);
      test_retained_partial(65);
      test_fp16_layer_in_cold_page();
      test_snapshot_serialize_and_truncate();
      std::cout << "lokahi_kv_paged_tests: all passed\n";
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
