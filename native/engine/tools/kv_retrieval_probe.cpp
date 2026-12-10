// Synthetic long-context attention check using the production CPU pager.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <vector>

#include "half.h"
#include "kv_paged.h"

namespace {

constexpr size_t length = 131072;
constexpr size_t width = 64;
constexpr std::array<size_t, 3> planted{length / 10, length / 2, 9 * length / 10};
// The fourth pattern is absent from the planted keys.
constexpr uint64_t original_data_seed = 711;
constexpr std::array<unsigned, 4> original_patterns{7, 13, 29, 42};

float hadamard_sign(unsigned pattern, size_t column) {
  return std::popcount(pattern & static_cast<unsigned>(column)) % 2 ? -1.0f : 1.0f;
}

uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

float random_sign(uint64_t word, size_t column) {
  return ((word >> column) & 1) ? 1.0f : -1.0f;
}

std::array<unsigned, 4> query_patterns(uint64_t data_seed) {
  if (data_seed == original_data_seed) return original_patterns;
  std::array<unsigned, width - 1> candidates{};
  for (unsigned i = 0; i < candidates.size(); ++i) candidates[i] = i + 1;
  std::sort(candidates.begin(), candidates.end(), [data_seed](unsigned a, unsigned b) {
    return mix(data_seed + 2 * a) < mix(data_seed + 2 * b);
  });
  std::array<unsigned, 4> selected{};
  std::copy_n(candidates.begin(), selected.size(), selected.begin());
  return selected;
}

void fill(lokahi::PagedKvCache::Sequence& seq, uint64_t data_seed, const std::array<unsigned, 4>& patterns) {
  std::array<uint16_t, width * 2> row;
  for (size_t t = 0; t < length; ++t) {
    const uint64_t key = mix(data_seed + t), value = mix(data_seed + length + t);
    const size_t match = std::find(planted.begin(), planted.end(), t) - planted.begin();
    // Abrupt changes in the shared offset need not align to a KV page.
    const float bias = (static_cast<int>((t / 64) % 9) - 4) * 0.5f;
    for (size_t d = 0; d < width; ++d) {
      const float k = match < planted.size() ? hadamard_sign(patterns[match], d) : random_sign(key, d);
      const float v = d < planted.size() ? static_cast<float>(match == d) : 0.125f * random_sign(value, d);
      row[d] = lokahi::f32_to_f16(k + bias);
      row[width + d] = lokahi::f32_to_f16(v);
    }
    seq.stage(static_cast<int32_t>(t), row);
    if (seq.staged() == lokahi::PagedKvCache::page_tokens) seq.accept(seq.staged());
  }
}

bool query(const lokahi::PagedKvCache::Sequence& seq, size_t probe, unsigned pattern, int bits,
           uint64_t seed, uint64_t data_seed, bool orthogonal) {
  std::array<float, width> q, output;
  for (size_t d = 0; d < width; ++d) q[d] = 3 * hadamard_sign(pattern, d);
  std::vector<float> scores(length);
  seq.dot_products(0, 0, q, 0, scores);
  const auto best = std::max_element(scores.begin(), scores.end());
  const size_t position = best - scores.begin();
  const float peak = *best;
  double denominator = 0;
  for (auto& score : scores) {
    score = std::exp((score - peak) / std::sqrt(static_cast<float>(width)));
    denominator += score;
  }
  for (auto& score : scores) score = static_cast<float>(score / denominator);
  seq.weighted_values(0, 0, 0, scores, output);
  const auto channel = std::max_element(output.begin(), output.begin() + planted.size());
  const bool finite = std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); });
  const bool matched = probe < planted.size()
      ? position == planted[probe] && channel == output.begin() + probe && *channel > 0.5f
      : *channel < 0.1f;
  const bool passed = finite && matched;
  std::printf("{\"orthogonal_sketch\":%s,\"bits\":%d,\"seed\":%llu,\"data_seed\":%llu,\"probe\":%zu,\"top_position\":%zu,"
              "\"weights_at_planted\":[%.9g,%.9g,%.9g],\"output_channels\":[%.9g,%.9g,%.9g],\"pass\":%s}\n",
              orthogonal ? "true" : "false", bits, static_cast<unsigned long long>(seed), static_cast<unsigned long long>(data_seed), probe, position,
              scores[planted[0]], scores[planted[1]], scores[planted[2]],
              output[0], output[1], output[2], passed ? "true" : "false");
  return passed;
}

bool parse_seed(std::string_view text, uint64_t& seed) {
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), seed);
  return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view mode = argc >= 2 ? argv[1] : "";
  uint64_t seed = 0, data_seed = original_data_seed;
  const bool orthogonal = argc >= 4 && std::string_view(argv[argc - 1]) == "--orthogonal-sketch";
  if (orthogonal) --argc;
  if ((orthogonal && mode == "paged-f16") || (argc != 3 && argc != 4) || (mode != "paged-f16" && mode != "tq2_5" && mode != "tq3_5") ||
      !parse_seed(argv[2], seed) || (argc == 4 && !parse_seed(argv[3], data_seed))) {
    std::fprintf(stderr, "usage: lokahi_kv_retrieval_probe {paged-f16|tq2_5|tq3_5} CODEC_SEED [DATA_SEED] [--orthogonal-sketch]\n");
    return 2;
  }
  const int bits = mode == "tq2_5" ? 2 : mode == "tq3_5" ? 3 : 0;
  const std::array layers{lokahi::PagedKvLayer{1, width}};
  lokahi::PagedKvCache cache(layers, {.max_context = length, .fp16_tail = 128, .max_staged = 64,
                                       .scalar_bits = bits, .seed = seed, .center_keys = bits != 0, .orthogonal_sketch = orthogonal});
  auto seq = cache.lookup({});
  const auto patterns = query_patterns(data_seed);
  fill(seq, data_seed, patterns);
  if (seq.committed() != length) return 2;
  for (size_t pos : planted) {
    const size_t page = 1 + (pos - lokahi::PagedKvCache::sink_tokens) / lokahi::PagedKvCache::page_tokens;
    if (seq.page(page).compressed != (bits != 0)) return 2;
  }
  bool passed = true;
  for (size_t i = 0; i < patterns.size(); ++i) {
    if (!query(seq, i, patterns[i], bits, seed, data_seed, orthogonal)) passed = false;
  }
  return passed ? 0 : 1;
}
