#include "kv_paged.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <utility>

#include "common.h"
#include "governor.h"
#include "half.h"
#include "kv_spill.h"
#include "turboquant.h"

namespace lokahi {
namespace {

using BlockKey = std::array<int32_t, PagedKvCache::page_tokens>;

size_t checked_add(size_t left, size_t right) {
  LK_CHECK(right <= std::numeric_limits<size_t>::max() - left, "paged KV size overflow");
  return left + right;
}

size_t checked_mul(size_t left, size_t right) {
  LK_CHECK(right == 0 || left <= std::numeric_limits<size_t>::max() / right, "paged KV size overflow");
  return left * right;
}

struct Binding {
  PagedKvLayer spec;
  size_t owner_layer;
  size_t half_offset;
  size_t packed_offset;
  std::unique_ptr<TurboQuant> codec;

  size_t packed_token_stride = 0;
  bool centered = false;
  int channel_bits = 0;
  uint64_t channel_seed = 0;

  size_t key_bytes() const {
    return channel_bits ? spec.width * channel_bits / 8 : codec->key_bytes();
  }
  size_t center_offset = 0;
  size_t correction_offset = 0;

  bool packed_value_alias() const { return spec.value_alias && !centered; }
  size_t half_stride() const { return spec.width * (spec.value_alias ? 1 : 2); }
  size_t packed_stride() const {
    return codec ? key_bytes() + (packed_value_alias() ? 0 : codec->value_bytes())
                 : checked_mul(half_stride(), sizeof(uint16_t));
  }
};

struct DiskPage {
  std::string digest;
  bool indexed;
  std::weak_ptr<const std::byte[]> original_bytes;
};

struct Page {
  KvPageView view;
  std::unique_ptr<const DiskPage> disk;
};

struct Node {
  std::map<BlockKey, std::weak_ptr<Node>, std::less<BlockKey>,
           InferenceAllocator<std::pair<const BlockKey, std::weak_ptr<Node>>>> children;
  std::weak_ptr<const Page> half;
  std::weak_ptr<const Page> compressed;
};

struct RadixChange {
  std::weak_ptr<Node>* edge;
  std::weak_ptr<Node> previous;
};

struct Slot {
  std::shared_ptr<Node> node;
  std::shared_ptr<const Page> page;
  size_t end;
};

struct Token {
  int32_t id;
  // Writable only while staged. Forks and prefix snapshots can share a
  // committed row until their last reference releases its reservation.
  std::shared_ptr<uint16_t[]> row;
  // Empty for a complete, preassembled FP16 row.
  InferenceVector<bool> written;
  // Non-null only inside append(), for input guaranteed to seal before return.
  const uint16_t* borrowed = nullptr;
  const uint16_t* data() const { return borrowed ? borrowed : row.get(); }
};

bool finite_fp16(std::span<const uint16_t> words) {
  return std::none_of(words.begin(), words.end(), [](uint16_t bits) { return (bits & 0x7c00u) == 0x7c00u; });
}

uint64_t mix_word(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

void pack_channel_row(std::span<const uint16_t> input, const uint16_t* bounds, const Binding& layer,
                      size_t head, size_t position, std::byte* dest) {
  const size_t width = input.size();
  const int bits = layer.channel_bits;
  const unsigned levels = (1u << bits) - 1;
  const auto stream = mix_word(layer.channel_seed ^ mix_word(head + 0x517cc1b727220a95ULL));
  // Every finite FP16 value is an exact multiple of 2^-24.
  const auto units = [](uint16_t word) { return static_cast<int64_t>(f16_to_f32(word) * 0x1p24f); };
  std::fill_n(dest, layer.key_bytes(), std::byte{});
  for (size_t d = 0; d < width; ++d) {
    const int64_t low = units(bounds[d]);
    const uint64_t range = static_cast<uint64_t>(units(bounds[width + d]) - low);
    if (range == 0) continue;  // The code for a constant coordinate is zero.
    const uint64_t numerator = static_cast<uint64_t>(units(input[d]) - low) * levels;
    const uint64_t draw = mix_word(position * width + d + stream + 0x9e3779b97f4a7c15ULL) >> 11;
    const uint64_t remainder = numerator % range;
    const bool round_up = static_cast<__uint128_t>(draw) * range < (static_cast<__uint128_t>(remainder) << 53);
    const unsigned code = static_cast<unsigned>(numerator / range) + round_up;
    const size_t bit = d * bits;
    dest[bit / 8] |= static_cast<std::byte>((code << (bit % 8)) & 255u);
    if (bit % 8 + bits > 8) dest[bit / 8 + 1] |= static_cast<std::byte>(code >> (8 - bit % 8));
  }
}

double channel_dot(const uint16_t* bounds, const std::byte* codes, int bits, std::span<const float> q) {
  const unsigned levels = (1u << bits) - 1;
  double sum = 0;
  for (size_t d = 0; d < q.size(); ++d) {
    const size_t bit = d * bits;
    unsigned word = std::to_integer<unsigned>(codes[bit / 8]);
    if (bit % 8 + bits > 8) word |= std::to_integer<unsigned>(codes[bit / 8 + 1]) << 8;
    const unsigned code = (word >> (bit % 8)) & levels;
    const double lo = f16_to_f32(bounds[d]), hi = f16_to_f32(bounds[q.size() + d]);
    sum += static_cast<double>(q[d]) * (lo + (hi - lo) / levels * code);
  }
  return sum;
}

bool has_value_norm(const std::byte* value) {
  float norm;
  std::memcpy(&norm, value, sizeof(norm));
  return norm != 0.0f;
}

struct HeadRow {
  const uint16_t* half = nullptr;
  const std::byte* packed = nullptr;
  const uint16_t* center = nullptr;
  const uint16_t* correction = nullptr;

  void correct_values(std::span<float> values, const std::byte* encoded) const {
    if (!correction || !has_value_norm(encoded)) return;
    for (size_t d = 0; d < values.size(); ++d) values[d] += f16_to_f32(correction[d]);
  }

  double bias(std::span<const float> query) const {
    double dot = 0;
    if (center) {
      for (size_t d = 0; d < query.size(); ++d) dot += static_cast<double>(query[d]) * f16_to_f32(center[d]);
    }
    return dot;
  }
};

struct Branch {
  InferenceVector<Slot> pages;
  InferenceVector<Token> partial;
  size_t committed = 0;
};

std::shared_ptr<std::byte[]> allocate_page(size_t payload, size_t& allocation,
                                           const std::shared_ptr<ByteBudget>& account) {
  constexpr size_t alignment = PagedKvCache::page_alignment;
  allocation = checked_add(payload, alignment - 1) / alignment * alignment;
  ByteBudget::Lease reservation(account, allocation);
  void* memory = nullptr;
  LK_CHECK(posix_memalign(&memory, alignment, allocation) == 0, "cannot allocate a paged KV block");
  auto* bytes = static_cast<std::byte*>(memory);
  std::memset(bytes + payload, 0, allocation - payload);
  return {bytes, [lease = std::move(reservation)](std::byte* address) mutable {
    std::free(address);
    lease.reset();
  }};
}

std::span<const uint16_t> halves(const std::byte* row, size_t count) {
  return {reinterpret_cast<const uint16_t*>(row), count};
}

uint32_t snapshot_flags(const PagedKvOptions& o) {
  return (o.channel_keys ? 1u : 0u) | (o.center_keys ? 2u : 0u) | (o.correct_page_values ? 4u : 0u) |
         (o.orthogonal_sketch ? 8u : 0u) | (o.layer_major ? 16u : 0u);
}

template <typename T>
void append_pod(std::vector<std::byte>& out, const T& value) {
  const size_t at = out.size();
  out.resize(at + sizeof(T));
  std::memcpy(out.data() + at, &value, sizeof(T));
}

template <typename T>
T read_pod(std::span<const std::byte> blob, size_t& offset) {
  LK_CHECK(offset <= blob.size() && blob.size() - offset >= sizeof(T), "truncated paged KV snapshot");
  T value{};
  std::memcpy(&value, blob.data() + offset, sizeof(T));
  offset += sizeof(T);
  return value;
}

}  // namespace

struct PagedKvCache::Index {
  explicit Index(PagedKvOptions config) : options(std::move(config)),
      allocations(std::make_shared<ByteBudget>(options.page_budget_bytes, "KV page", inference_budget())),
      row_allocations(std::make_shared<ByteBudget>(options.private_row_budget_bytes, "private KV row", inference_budget())) {}

  std::shared_ptr<uint16_t[]> allocate_row(const uint16_t* source = nullptr) const {
    ByteBudget::Lease lease(row_allocations, checked_mul(half_words, sizeof(uint16_t)));
    std::shared_ptr<uint16_t[]> row(new uint16_t[half_words], [lease = std::move(lease)](uint16_t* data) mutable {
      delete[] data;
      lease.reset();
    });
    if (source) std::copy_n(source, half_words, row.get());
    else std::fill_n(row.get(), half_words, uint16_t{0});
    return row;
  }

  Slot seal(std::span<Token* const> tokens, const std::shared_ptr<Node>& parent, size_t end,
            InferenceVector<RadixChange>& changes) const {
    const size_t row_bytes = half_words * sizeof(uint16_t);
    std::weak_ptr<Node>* edge = nullptr;
    if (parent) {
      BlockKey label{};
      for (size_t i = 0; i < tokens.size(); ++i) label[i] = tokens[i]->id;
      std::erase_if(parent->children, [](const auto& entry) { return entry.second.expired(); });
      edge = &parent->children[label];
      if (auto child = edge->lock()) {
        if (auto existing = child->half.lock()) {
          for (size_t i = 0; i < tokens.size(); ++i) {
            LK_CHECK(std::memcmp(existing->view.bytes.get() + i * row_bytes, tokens[i]->data(), row_bytes) == 0,
                     "same radix prefix has different KV in this cache namespace");
          }
          return {std::move(child), std::move(existing), end};
        }
      }
    }

    const size_t payload = tokens.size() * row_bytes;
    size_t allocation;
    std::shared_ptr<const std::byte[]> storage;
    if (options.fp16_backing && tokens.size() == page_tokens) {
      allocation = checked_add(payload, page_alignment - 1) / page_alignment * page_alignment;
      std::array<std::span<const std::byte>, page_tokens> rows;
      for (size_t i = 0; i < rows.size(); ++i) rows[i] = std::as_bytes(std::span(tokens[i]->data(), half_words));
      ByteBudget::Lease reservation(allocations, allocation);
      auto mapped = options.fp16_backing->map_rows(rows, allocation, page_alignment);
      const auto* address = mapped.get();
      storage = {address, [lease = std::move(mapped), reservation = std::move(reservation)](const std::byte*) mutable {
        lease.reset();
        reservation.reset();
      }};
    } else {
      auto heap = allocate_page(payload, allocation, allocations);
      for (size_t i = 0; i < tokens.size(); ++i)
        std::memcpy(heap.get() + i * row_bytes, tokens[i]->data(), row_bytes);
      storage = std::move(heap);
    }
    auto page = std::make_shared<Page>(Page{{storage, payload, allocation, tokens.size(), false, end - tokens.size()}, nullptr});
    // A replay can rebuild a hot page whose FP16 copy expired. Give that
    // branch its own descendants so no old KV is read after a different
    // numerical prefill of this token prefix.
    auto child = std::make_shared<Node>();
    child->half = page;
    if (edge) {
      changes.push_back({edge, *edge});
      *edge = child;
    }
    return {std::move(child), std::move(page), end};
  }

  std::shared_ptr<const Page> compress(const Slot& slot, const KvPagePacker& packer) const {
    // Pack only the current canonical half page into the index. A lookup
    // that already held an older version may still compress its own copy.
    const bool canonical = slot.node->half.lock() == slot.page;
    if (canonical) {
      if (auto existing = slot.node->compressed.lock()) return existing;
    }

    const size_t tokens = slot.page->view.tokens;
    const size_t payload = packed_page_bytes;
    LK_CHECK(tokens == page_tokens, "only full cold KV pages can be packed");
    size_t allocation;
    auto storage = allocate_page(payload, allocation, allocations);
    if (packer) {
      packer(slot.page->view, {storage.get(), allocation});
    } else {
      pack_on_cpu(slot.page->view, storage.get(), slot.end - tokens);
    }
    auto packed = std::make_shared<Page>(Page{{storage, payload, allocation, tokens, true, slot.end - tokens}, nullptr});
    if (canonical) slot.node->compressed = packed;
    return packed;
  }

  void write_value_corrections(const KvPageView& page, std::byte* packed) const {
    const auto* raw = reinterpret_cast<const uint16_t*>(page.bytes.get());
    for (const Binding& layer : physical) {
      if (!layer.correction_offset) continue;
      const size_t width = layer.spec.width;
      InferenceVector<float> decoded(width);
      InferenceVector<double> full_precision(width), sums(width);
      auto* dst = reinterpret_cast<uint16_t*>(packed + layer.correction_offset);
      for (size_t head = 0; head < layer.spec.heads; ++head) {
        std::fill(sums.begin(), sums.end(), 0.0);
        const size_t input = layer.half_offset + head * layer.half_stride() + (layer.spec.value_alias ? 0 : width);
        const size_t code = layer.packed_offset + head * layer.packed_stride() + layer.key_bytes();
        size_t nonzero = 0;
        for (size_t t = 0; t < page.tokens; ++t) {
          const auto* value = packed + t * layer.packed_token_stride + code;
          if (!has_value_norm(value)) continue;
          ++nonzero;
          layer.codec->decode_value({value, layer.codec->value_bytes()},
                                    decoded, full_precision);
          for (size_t d = 0; d < width; ++d)
            sums[d] += f16_to_f32(raw[t * half_words + input + d]) - full_precision[d];
        }
        for (size_t d = 0; d < width; ++d) {
          const double mean = nonzero ? std::clamp(sums[d] / nonzero, -65504.0, 65504.0) : 0.0;
          // Round the original double directly to the FP16 grid, including subnormals.
          const int shift = mean == 0 ? 24 : 10 - std::max(-14, std::ilogb(std::abs(mean)));
          const auto rounded = std::ldexp(std::nearbyint(std::ldexp(mean, shift)), -shift);
          dst[head * width + d] = f32_to_f16(static_cast<float>(rounded));
        }
      }
    }
  }

  void pack_on_cpu(const KvPageView& page, std::byte* packed, size_t start) const {
    const auto* raw = reinterpret_cast<const uint16_t*>(page.bytes.get());
    for (const Binding& layer : physical) {
      if (!layer.centered) continue;
      auto* means = reinterpret_cast<uint16_t*>(packed + layer.center_offset);
      for (size_t head = 0; head < layer.spec.heads; ++head) {
        for (size_t d = 0; d < layer.spec.width; ++d) {
          if (layer.channel_bits) {
            const size_t offset = layer.half_offset + head * layer.half_stride() + d;
            uint16_t low = raw[offset], high = raw[offset];
            for (size_t t = 1; t < page.tokens; ++t) {
              const uint16_t next = raw[t * half_words + offset];
              if (f16_to_f32(next) < f16_to_f32(low)) low = next;
              if (f16_to_f32(next) > f16_to_f32(high)) high = next;
            }
            means[(2 * head) * layer.spec.width + d] = low;
            means[(2 * head + 1) * layer.spec.width + d] = high;
            continue;
          }
          float sum = 0;
          for (size_t t = 0; t < page.tokens; ++t)
            sum += f16_to_f32(raw[t * half_words + layer.half_offset + head * layer.half_stride() + d]);
          means[head * layer.spec.width + d] = f32_to_f16(sum / static_cast<float>(page.tokens));
        }
      }
    }
    for (size_t i = 0; i < page.tokens; ++i) {
      const auto* source = page.bytes.get() + i * half_words * sizeof(uint16_t);
      for (const Binding& layer : physical) {
        auto* output = packed + layer.packed_offset + i * layer.packed_token_stride;
        if (!layer.codec) {
          std::memcpy(output, source + layer.half_offset * sizeof(uint16_t),
                      layer.half_stride() * layer.spec.heads * sizeof(uint16_t));
          continue;
        }
        for (size_t head = 0; head < layer.spec.heads; ++head) {
          const size_t width = layer.spec.width;
          const auto* half = source + sizeof(uint16_t) * (layer.half_offset + head * layer.half_stride());
          auto* encoded = output + head * layer.packed_stride();
          std::span<const uint16_t> mean;
          if (layer.centered) {
            const auto* means = reinterpret_cast<const uint16_t*>(packed + layer.center_offset);
            mean = {means + head * width * (layer.channel_bits ? 2 : 1), width};
          }
          if (layer.channel_bits) pack_channel_row(halves(half, width), mean.data(), layer, head, start + i, encoded);
          else layer.codec->pack(halves(half, width), true, {encoded, layer.key_bytes()}, mean);
          if (!layer.packed_value_alias()) {
            const auto* value = layer.spec.value_alias ? half : half + width * sizeof(uint16_t);
            layer.codec->pack(halves(value, width), false,
                              {encoded + layer.key_bytes(), layer.codec->value_bytes()});
          }
        }
      }
    }
    if (options.correct_page_values) write_value_corrections(page, packed);
  }

  PagedKvOptions options;
  std::shared_ptr<ByteBudget> allocations;
  std::shared_ptr<ByteBudget> row_allocations;
  InferenceVector<Binding> physical;
  std::vector<size_t> logical;
  size_t quantized_layers = 0;
  size_t half_words = 0;
  size_t packed_bytes = 0;
  size_t packed_page_bytes = 0;
  std::shared_ptr<Node> root = std::make_shared<Node>();
  mutable std::mutex mutex;
  std::atomic<bool> prefetch_busy{false};
  InferenceVector<Slot> read_spilled_pages(InferenceVector<Slot> replacement, const KvSpillStore& store) const;
};

struct PagedKvCache::Sequence::PendingRestore {
  std::shared_ptr<Index> index;
  std::future<InferenceVector<Slot>> pages;

  ~PendingRestore() {
    // Dropping an unconsumed future waits for the reader and releases its
    // page leases before making another background restore eligible.
    pages = {};
    if (index) index->prefetch_busy.store(false);
  }
};

struct PagedKvCache::Sequence::State {
  std::shared_ptr<Index> index;
  Branch branch;
  InferenceVector<Token> staged;
  std::shared_ptr<const KvSpillStore> spill_store;
  size_t next_uncompressed = 1;  // The sink is always FP16.
  bool shareable = true;

  bool appends_private_rows(size_t count) const {
    const size_t length = branch.pages.empty() ? sink_tokens : page_tokens;
    const size_t end = branch.committed + count;
    const size_t tail = index->options.fp16_tail;
    const bool graduate = index->options.scalar_bits && next_uncompressed < branch.pages.size() &&
                          end >= tail && branch.pages[next_uncompressed].end <= end - tail;
    return count < length - branch.partial.size() && !graduate;
  }

  // Called under the index lock, with fewer than one block of input. Only
  // rows on this exact radix path may supply a request's private continuation.
  InferenceVector<Token> matching_rows(const std::shared_ptr<Node>& parent, size_t page_index,
                                   std::span<const int32_t> input) const {
    InferenceVector<Token> rows;
    if (!shareable || spill_store || page_index > branch.pages.size() ||
        (page_index && branch.pages[page_index - 1].node != parent)) return rows;
    if (page_index == branch.pages.size()) {
      for (const auto& token : branch.partial) {
        if (rows.size() == input.size() || input[rows.size()] != token.id) break;
        rows.push_back(token);
      }
    } else {
      const auto& child = branch.pages[page_index].node;
      auto half = child->half.lock();
      if (!half) return rows;
      const auto edge = std::find_if(parent->children.begin(), parent->children.end(),
                                     [&](const auto& entry) { return entry.second.lock() == child; });
      if (edge == parent->children.end()) return rows;
      const auto* data = reinterpret_cast<const uint16_t*>(half->view.bytes.get());
      for (size_t i = 0; i < input.size() && input[i] == edge->first[i]; ++i) {
        const auto* row = data + i * index->half_words;
        rows.push_back({input[i], index->allocate_row(row), {}});
      }
    }
    return rows;
  }

  HeadRow head_row(size_t physical, size_t head, size_t pos) const {
    const Binding& layer = index->physical[physical];
    const size_t half_offset = layer.half_offset + head * layer.half_stride();
    const size_t sealed_end = branch.pages.empty() ? 0 : branch.pages.back().end;
    if (pos < sealed_end) {
      const size_t page_index = pos < sink_tokens ? 0 : 1 + (pos - sink_tokens) / page_tokens;
      const size_t relative = pos < sink_tokens ? pos : (pos - sink_tokens) % page_tokens;
      const auto& page = branch.pages[page_index].page->view;
      const auto* bytes = page.bytes.get();
      if (page.compressed) {
        const auto* row = bytes + relative * layer.packed_token_stride + layer.packed_offset + head * layer.packed_stride();
        const uint16_t* mean = layer.centered ? reinterpret_cast<const uint16_t*>(bytes + layer.center_offset) +
                                                head * layer.spec.width * (layer.channel_bits ? 2 : 1) : nullptr;
        const uint16_t* correction = layer.correction_offset ?
            reinterpret_cast<const uint16_t*>(bytes + layer.correction_offset) + head * layer.spec.width : nullptr;
        return layer.codec ? HeadRow{nullptr, row, mean, correction} : HeadRow{reinterpret_cast<const uint16_t*>(row), nullptr};
      }
      return {reinterpret_cast<const uint16_t*>(bytes) + relative * index->half_words + half_offset, nullptr};
    }
    if (pos < branch.committed) return {branch.partial[pos - sealed_end].row.get() + half_offset, nullptr};
    const Token& token = staged[pos - branch.committed];
    LK_CHECK(token.written.empty() || token.written[physical], "paged KV attention read an unwritten layer");
    return {token.data() + half_offset, nullptr};
  }
};

PagedKvCache::PagedKvCache(std::span<const PagedKvLayer> layers, PagedKvOptions options)
    : index_(std::make_shared<Index>(options)) {
  LK_CHECK(!layers.empty() && options.max_context > 0 && options.max_staged > 0 &&
               (!(options.center_keys || options.orthogonal_sketch) || options.scalar_bits > 0) &&
               (!options.fp16_backing || options.scalar_bits == 0) &&
               (!options.correct_page_values || (options.channel_keys && options.center_keys && options.scalar_bits)) &&
               (options.scalar_bits == 0 || (options.scalar_bits >= 2 && options.scalar_bits <= 4)),
           "invalid paged KV configuration");
  for (size_t i = 0; i < layers.size(); ++i) {
    const PagedKvLayer layer = layers[i];
    LK_CHECK(layer.heads > 0 && layer.width > 0 && layer.source >= -1, "invalid paged KV layer shape");
    if (layer.source >= 0) {
      LK_CHECK(static_cast<size_t>(layer.source) < i, "paged KV source must precede its alias");
      const size_t physical = index_->logical[static_cast<size_t>(layer.source)];
      const PagedKvLayer source = index_->physical[physical].spec;
      LK_CHECK(layer.width == source.width && layer.heads == source.heads && layer.value_alias == source.value_alias,
               "paged KV alias layout does not match its source");
      index_->logical.push_back(physical);
      continue;
    }

    Binding binding{layer, i, index_->half_words, index_->packed_bytes, nullptr};
    const size_t half_stride = checked_mul(layer.width, layer.value_alias ? 1 : 2);
    index_->half_words = checked_add(index_->half_words, checked_mul(layer.heads, half_stride));
    if (options.scalar_bits) {
      if (!layer.keep_fp16) {
        const uint64_t seed = options.seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(i));
        binding.centered = options.center_keys;
        if (options.channel_keys) {
          LK_CHECK(options.center_keys && options.scalar_bits <= 3 && !options.orthogonal_sketch, "invalid channel-key prototype configuration");
          binding.channel_bits = options.scalar_bits + 1;
          binding.channel_seed = seed;
        }
        binding.codec = std::make_unique<TurboQuant>(layer.width, options.scalar_bits, seed, options.orthogonal_sketch);
        ++index_->quantized_layers;
      }
      index_->packed_bytes = checked_add(index_->packed_bytes, checked_mul(layer.heads, binding.packed_stride()));
    }
    index_->logical.push_back(index_->physical.size());
    index_->physical.push_back(std::move(binding));
  }
  (void)checked_mul(index_->half_words, page_tokens * sizeof(uint16_t));
  index_->packed_page_bytes = checked_mul(index_->packed_bytes, page_tokens);
  for (Binding& layer : index_->physical) {
    layer.packed_token_stride = index_->packed_bytes;
    if (options.layer_major && options.scalar_bits) {
      // Full cold pages hold exactly 64 tokens. Each physical layer occupies
      // one contiguous slab; the shared bounds and corrections still follow all rows.
      layer.packed_offset = checked_mul(layer.packed_offset, page_tokens);
      layer.packed_token_stride = checked_mul(layer.spec.heads, layer.packed_stride());
    }
    if (layer.centered) {
      layer.center_offset = index_->packed_page_bytes;
      const size_t words = checked_mul(layer.spec.heads, checked_mul(layer.spec.width, layer.channel_bits ? 2 : 1));
      index_->packed_page_bytes = checked_add(index_->packed_page_bytes, checked_mul(words, sizeof(uint16_t)));
      if (options.correct_page_values) {
        layer.correction_offset = index_->packed_page_bytes;
        const size_t bytes = checked_mul(layer.spec.width, checked_mul(layer.spec.heads, sizeof(uint16_t)));
        index_->packed_page_bytes = checked_add(index_->packed_page_bytes, bytes);
      }
    }
  }
}

void PagedKvCache::set_budget(KvBudgetResource resource, size_t bytes) {
  if (resource == KvBudgetResource::pages) {
    LK_CHECK(index_->allocations->set_limit(bytes), "KV page budget is below live reservations");
  } else if (resource == KvBudgetResource::private_rows) {
    LK_CHECK(index_->row_allocations->set_limit(bytes), "private KV row budget is below live reservations");
  } else {
    LK_CHECK(index_->options.fp16_backing, "KV cache has no backing directory");
    LK_CHECK(index_->options.fp16_backing->set_mapped_budget(bytes), "KV backing budget is below live mappings");
  }
}

size_t PagedKvCache::row_half_elements() const { return index_->half_words; }

size_t PagedKvCache::layer_half_offset(size_t layer) const {
  return index_->physical[index_->logical.at(layer)].half_offset;
}

size_t PagedKvCache::row_packed_bytes() const { return index_->packed_bytes; }

size_t PagedKvCache::layer_packed_offset(size_t layer) const {
  return index_->physical[index_->logical.at(layer)].packed_offset;
}

size_t PagedKvCache::layer_packed_token_stride(size_t layer) const {
  return index_->physical[index_->logical.at(layer)].packed_token_stride;
}

size_t PagedKvCache::layer_center_offset(size_t layer) const {
  return index_->physical[index_->logical.at(layer)].center_offset;
}

size_t PagedKvCache::layer_value_correction_offset(size_t layer) const {
  return index_->physical[index_->logical.at(layer)].correction_offset;
}

const TurboQuant* PagedKvCache::layer_codec(size_t layer) const {
  return index_->physical[index_->logical.at(layer)].codec.get();
}

size_t PagedKvCache::prefill_limit(size_t position, size_t limit) const {
  const auto& options = index_->options;
  if (!options.scalar_bits || options.fp16_tail >= options.max_context ||
      options.max_context - options.fp16_tail < sink_tokens + page_tokens) return limit;
  const size_t first = sink_tokens + page_tokens + options.fp16_tail;
  const size_t remaining = position < first ? first - position : page_tokens - (position - first) % page_tokens;
  return std::min(limit, remaining);
}

PagedKvCache::Sequence PagedKvCache::lookup(std::span<const int32_t> input, const Sequence* retained) const {
  LK_CHECK(input.size() <= index_->options.max_context, "paged KV input exceeds the configured context");
  LK_CHECK(!retained || (retained->state_ && retained->state_->index == index_),
           "retained KV belongs to a different cache");
  auto state = std::make_unique<Sequence::State>();
  state->index = index_;
  std::lock_guard lock(index_->mutex);
  auto node = index_->root;
  size_t eligible = 0, pos = 0;
  size_t last_needs_cold = 0, first_needs_hot = 0;
  const auto cold_boundary = [&](size_t end) { return end - std::min(end, index_->options.fp16_tail); };
  InferenceVector<std::shared_ptr<const Page>> packed_pages;
  for (size_t length = sink_tokens; length <= input.size() - pos; length = page_tokens) {
    BlockKey key{};
    std::copy_n(input.begin() + pos, length, key.begin());
    const auto it = node->children.find(key);
    if (it == node->children.end()) break;
    auto child = it->second.lock();
    if (!child) {
      node->children.erase(it);
      break;
    }
    auto page = child->half.lock();
    const size_t end = pos + length;
    const size_t cold_end = cold_boundary(end);
    if (index_->options.scalar_bits) {
      auto packed = child->compressed.lock();
      if (!page && !packed) break;
      const size_t needs_hot = !first_needs_hot && end > sink_tokens && !packed ? end : first_needs_hot;
      if (needs_hot && needs_hot <= cold_end) break;
      first_needs_hot = needs_hot;
      if (!page) {
        page = packed;
        last_needs_cold = end;
      }
      packed_pages.push_back(std::move(packed));
    }
    if (!page) break;
    pos = end;
    state->branch.pages.push_back({child, std::move(page), pos});
    if (last_needs_cold <= cold_end) {
      eligible = state->branch.pages.size();
      state->branch.committed = pos;
    }
    node = std::move(child);
  }
  if (retained && pos < input.size()) {
    size_t count = std::min(input.size() - pos, (pos == 0 ? sink_tokens : page_tokens) - 1);
    // Stop before a page would need an unavailable packed representation.
    while (count && first_needs_hot && first_needs_hot <= cold_boundary(pos + count)) --count;
    if (count && last_needs_cold <= cold_boundary(pos + count)) {
      auto rows = retained->state_->matching_rows(node, state->branch.pages.size(), input.subspan(pos, count));
      if (!rows.empty() && last_needs_cold <= cold_boundary(pos + rows.size())) {
        eligible = state->branch.pages.size();
        state->branch.committed = pos + rows.size();
        state->branch.partial = std::move(rows);
      }
    }
  }
  state->branch.pages.resize(eligible);
  // Select tiers at the actual resume position. A shorter active branch
  // can hold an FP16 lease on a page already packed by a longer one.
  const size_t end = state->branch.committed;
  const size_t cold_end = cold_boundary(end);
  if (index_->options.scalar_bits) {
    while (state->next_uncompressed < eligible && state->branch.pages[state->next_uncompressed].end <= cold_end) {
      const size_t i = state->next_uncompressed++;
      state->branch.pages[i].page = std::move(packed_pages[i]);
    }
  }
  return Sequence(std::move(state));
}

PagedKvCache::Sequence::Sequence(std::unique_ptr<State> state) : state_(std::move(state)) {}
PagedKvCache::Sequence::Sequence(Sequence&&) noexcept = default;
PagedKvCache::Sequence& PagedKvCache::Sequence::operator=(Sequence&&) noexcept = default;
PagedKvCache::Sequence::~Sequence() = default;

PagedKvCache::Sequence PagedKvCache::Sequence::fork_committed() const {
  LK_CHECK(staged() == 0 && shareable() && !state_->spill_store,
           "fork requires an idle resident text prefix");
  return Sequence(std::make_unique<State>(*state_));
}

std::unique_ptr<PagedKvCache::Sequence> PagedKvCache::Sequence::checkpoint_next_append() const {
  LK_CHECK(staged() == 0 && !state_->spill_store, "cannot checkpoint an uncommitted or spilled sequence");
  if (state_->appends_private_rows(1)) return nullptr;
  return std::unique_ptr<Sequence>(new Sequence(std::make_unique<State>(*state_)));
}

void PagedKvCache::Sequence::rollback_append(size_t position, std::unique_ptr<Sequence> boundary) {
  if (committed() == position) return;
  LK_CHECK(committed() == position + 1 && staged() == 0, "invalid single-token KV rollback");
  if (boundary) {
    *this = std::move(*boundary);
  } else {
    LK_CHECK(!state_->branch.partial.empty(), "no private token to rewind");
    state_->branch.partial.pop_back();
    state_->branch.committed = position;
  }
}

size_t PagedKvCache::Sequence::committed() const { return state_->branch.committed; }
size_t PagedKvCache::Sequence::partial_tokens() const { return state_->branch.partial.size(); }
size_t PagedKvCache::Sequence::staged() const { return state_->staged.size(); }
size_t PagedKvCache::Sequence::pages() const { return state_->branch.pages.size(); }
bool PagedKvCache::Sequence::may_refuse_publication(size_t appended_tokens) const {
  // Private rows were admitted before the recurrent forward. Sealing a page
  // or replacing a cold page during publication can still exceed its budget.
  if (!state_->appends_private_rows(appended_tokens) && state_->index->allocations->limited()) return true;
  // The sink is always heap-backed. Only a complete subsequent page writes to disk.
  const size_t next = (pages() == 0 ? sink_tokens : 0) + page_tokens - partial_tokens();
  return state_->index->options.fp16_backing && appended_tokens >= next;
}
size_t PagedKvCache::Sequence::packed_pages() const { return state_->next_uncompressed - 1; }
size_t PagedKvCache::Sequence::quantized_pages() const { return state_->index->quantized_layers ? packed_pages() : 0; }

KvPageMemory PagedKvCache::Sequence::memory() const {
  KvPageMemory result;
  result.channel_keys = state_->index->options.channel_keys;
  result.layer_major = state_->index->options.layer_major;
  result.correct_page_values = state_->index->options.correct_page_values;
  result.orthogonal_sketch = state_->index->options.orthogonal_sketch;
  result.quantized_kv_layers = state_->index->quantized_layers;
  result.fp16_kv_layers = state_->index->physical.size() - result.quantized_kv_layers;
  result.fp16_equivalent_bytes = checked_mul(checked_add(committed(), staged()),
                                             checked_mul(state_->index->half_words, sizeof(uint16_t)));
  size_t resident_cold_pages = 0;
  for (const Slot& slot : state_->branch.pages) {
    const auto& page = slot.page->view;
    if (page.bytes) {
      result.resident_page_payload_bytes += page.payload_bytes;
      result.resident_page_allocation_bytes += page.allocation_bytes;
      if (state_->index->options.fp16_backing && page.tokens == page_tokens)
        result.mapped_fp16_page_bytes += page.allocation_bytes;
      resident_cold_pages += page.compressed;
    } else {
      result.spilled_payload_bytes += page.payload_bytes;
    }
  }
  if (resident_cold_pages) {
    const auto& index = *state_->index;
    const size_t cold_rows = resident_cold_pages * page_tokens;
    const size_t centers_per_page = index.packed_page_bytes - page_tokens * index.packed_bytes;
    result.resident_key_center_bytes = resident_cold_pages * centers_per_page;
    for (const Binding& layer : index.physical) {
      if (!layer.codec) continue;
      // Each key stores a scalar norm and a residual norm. A separate value stores one norm.
      const size_t norms = (layer.channel_bits ? 1 : layer.packed_value_alias() ? 2 : 3) * sizeof(float);
      const size_t vectors = cold_rows * layer.spec.heads;
      if (layer.correction_offset)
        result.resident_value_correction_bytes += resident_cold_pages * layer.spec.width * layer.spec.heads * sizeof(uint16_t);
      result.resident_norm_bytes += vectors * norms;
      result.resident_code_bytes += vectors * (layer.packed_stride() - norms);
    }
  }
  result.resident_key_center_bytes -= result.resident_value_correction_bytes;
  result.resident_fp16_row_bytes = result.resident_page_payload_bytes - result.resident_code_bytes -
                                   result.resident_norm_bytes - result.resident_key_center_bytes - result.resident_value_correction_bytes;
  result.private_row_allocation_bytes = private_row_allocation_bytes();
  result.cache_live_private_row_bytes = state_->index->row_allocations->live();
  result.cache_peak_private_row_bytes = state_->index->row_allocations->peak();
  result.cache_live_page_bytes = state_->index->allocations->live();
  result.cache_peak_page_bytes = state_->index->allocations->peak();
  return result;
}

size_t PagedKvCache::Sequence::private_row_allocation_bytes() const {
  size_t bytes = 0;
  for (const auto* rows : {&state_->branch.partial, &state_->staged}) {
    for (const Token& token : *rows) {
      if (token.row) bytes += state_->index->half_words * sizeof(uint16_t);
    }
  }
  return bytes;
}

void PagedKvCache::Sequence::isolate() { state_->shareable = false; }

std::vector<KvPageView> PagedKvCache::Sequence::sealed_text_pages() const {
  LK_CHECK(state_->index->options.scalar_bits && shareable() && !state_->spill_store && staged() == 0 &&
               pages() && partial_tokens() == 0, "checkpoint requires a sealed resident packed text prefix");
  std::vector<KvPageView> views;
  views.reserve(pages());
  for (const Slot& slot : state_->branch.pages) views.push_back(slot.page->view);
  return views;
}

PagedKvCache::Sequence PagedKvCache::load_sealed_pages(size_t tokens, std::span<const std::string> digests,
                                                       const KvSpillStore& store) const {
  LK_CHECK(index_->options.scalar_bits && !index_->options.fp16_backing &&
               tokens >= sink_tokens && tokens <= index_->options.max_context &&
               (tokens - sink_tokens) % page_tokens == 0 && digests.size() == 1 + (tokens - sink_tokens) / page_tokens,
           "invalid sealed packed prefix size");
  // Build away from the live sequence and shared radix tree. Failed reads
  // release every acquired lease without publishing an incomplete prefix.
  auto result = lookup({});
  auto& state = *result.state_;
  state.branch.pages.reserve(digests.size());
  const size_t cold_end = tokens - std::min(tokens, index_->options.fp16_tail);
  size_t begin = 0;
  for (size_t i = 0; i < digests.size(); ++i) {
    const size_t count = i == 0 ? sink_tokens : page_tokens;
    const bool packed = i != 0 && begin + count <= cold_end;
    const size_t bytes = packed ? index_->packed_page_bytes : checked_mul(count, index_->half_words * sizeof(uint16_t));
    size_t allocation;
    auto memory = allocate_page(bytes, allocation, index_->allocations);
    store.read(digests[i], {memory.get(), bytes});
    auto page = std::make_shared<Page>(Page{{std::move(memory), bytes, allocation, count, packed, begin}, nullptr});
    auto node = std::make_shared<Node>();
    if (packed) {
      node->compressed = page;
      ++state.next_uncompressed;
    } else {
      node->half = page;
    }
    begin += count;
    state.branch.pages.push_back({std::move(node), std::move(page), begin});
  }
  state.branch.committed = tokens;
  return result;
}

std::vector<std::byte> PagedKvCache::Sequence::serialize_snapshot() const {
  LK_CHECK(staged() == 0 && !state_->spill_store, "paged KV snapshot requires an idle resident sequence");
  const Index& index = *state_->index;
  const size_t row_bytes = checked_mul(index.half_words, sizeof(uint16_t));
  size_t total_bytes = 4 + sizeof(uint32_t) + 3 * sizeof(uint64_t) + sizeof(int32_t) + sizeof(uint32_t) +
                       2 * sizeof(uint64_t);
  for (const Slot& slot : state_->branch.pages) {
    const auto& view = slot.page->view;
    LK_CHECK(view.bytes != nullptr, "paged KV snapshot encountered an unresident page");
    total_bytes = checked_add(total_bytes, checked_add(sizeof(uint32_t) + 4 + sizeof(uint64_t), view.payload_bytes));
  }
  total_bytes = checked_add(total_bytes,
                            checked_mul(state_->branch.partial.size(), checked_add(sizeof(int32_t), row_bytes)));

  std::vector<std::byte> out;
  out.reserve(total_bytes);
  const std::array<char, 4> magic{'L', 'K', 'K', 'V'};
  append_pod(out, magic);
  append_pod<uint32_t>(out, 1u);
  append_pod<uint64_t>(out, static_cast<uint64_t>(state_->branch.committed));
  append_pod<uint64_t>(out, static_cast<uint64_t>(index.half_words));
  append_pod<uint64_t>(out, static_cast<uint64_t>(index.packed_page_bytes));
  append_pod<int32_t>(out, static_cast<int32_t>(index.options.scalar_bits));
  append_pod<uint32_t>(out, snapshot_flags(index.options));
  append_pod<uint64_t>(out, static_cast<uint64_t>(state_->branch.pages.size()));
  append_pod<uint64_t>(out, static_cast<uint64_t>(state_->branch.partial.size()));
  for (const Slot& slot : state_->branch.pages) {
    const auto& view = slot.page->view;
    append_pod<uint32_t>(out, static_cast<uint32_t>(view.tokens));
    const std::array<uint8_t, 4> meta{static_cast<uint8_t>(view.compressed ? 1u : 0u), 0u, 0u, 0u};
    append_pod(out, meta);
    append_pod<uint64_t>(out, static_cast<uint64_t>(view.payload_bytes));
    const size_t at = out.size();
    out.resize(at + view.payload_bytes);
    std::memcpy(out.data() + at, view.bytes.get(), view.payload_bytes);
  }
  for (const Token& token : state_->branch.partial) {
    append_pod<int32_t>(out, token.id);
    const size_t at = out.size();
    out.resize(at + row_bytes);
    std::memcpy(out.data() + at, token.data(), row_bytes);
  }
  return out;
}

PagedKvCache::Sequence PagedKvCache::deserialize_snapshot(std::span<const std::byte> blob,
                                                          std::span<const int32_t> prefix_tokens) const {
  size_t offset = 0;
  const auto magic = read_pod<std::array<char, 4>>(blob, offset);
  LK_CHECK((magic == std::array<char, 4>{'L', 'K', 'K', 'V'}), "invalid paged KV snapshot magic");
  const uint32_t version = read_pod<uint32_t>(blob, offset);
  LK_CHECK(version == 1u, "unsupported paged KV snapshot version");
  const auto saved_committed = static_cast<size_t>(read_pod<uint64_t>(blob, offset));
  const auto saved_half_words = static_cast<size_t>(read_pod<uint64_t>(blob, offset));
  const auto saved_packed_bytes = static_cast<size_t>(read_pod<uint64_t>(blob, offset));
  const int32_t saved_bits = read_pod<int32_t>(blob, offset);
  const uint32_t saved_flags = read_pod<uint32_t>(blob, offset);
  const auto num_pages = static_cast<size_t>(read_pod<uint64_t>(blob, offset));
  const auto num_partial = static_cast<size_t>(read_pod<uint64_t>(blob, offset));

  LK_CHECK(saved_half_words == index_->half_words && saved_packed_bytes == index_->packed_page_bytes &&
               saved_bits == index_->options.scalar_bits && saved_flags == snapshot_flags(index_->options) &&
               saved_committed <= index_->options.max_context,
           "paged KV snapshot configuration mismatch");

  struct ParsedPage {
    size_t tokens;
    bool compressed;
    size_t payload_bytes;
    const std::byte* data;
  };
  const size_t row_bytes = checked_mul(index_->half_words, sizeof(uint16_t));
  std::vector<ParsedPage> parsed_pages;
  parsed_pages.reserve(num_pages);
  size_t sum_tokens = 0;
  size_t last_compressed_end = 0;
  bool saw_uncompressed_after_sink = false;
  for (size_t i = 0; i < num_pages; ++i) {
    const size_t tokens = read_pod<uint32_t>(blob, offset);
    const auto meta = read_pod<std::array<uint8_t, 4>>(blob, offset);
    const bool compressed = meta[0] != 0;
    const auto payload_bytes = static_cast<size_t>(read_pod<uint64_t>(blob, offset));
    const size_t expected_tokens = i == 0 ? sink_tokens : page_tokens;
    LK_CHECK(tokens == expected_tokens, "invalid page length in paged KV snapshot");
    LK_CHECK(!(i == 0 && compressed), "sink page cannot be compressed in paged KV snapshot");
    LK_CHECK(!compressed || (index_->options.scalar_bits > 0 && !saw_uncompressed_after_sink),
             "invalid compressed page ordering in paged KV snapshot");
    if (i > 0 && !compressed) saw_uncompressed_after_sink = true;
    const size_t expected_bytes = compressed ? index_->packed_page_bytes : checked_mul(tokens, row_bytes);
    LK_CHECK(payload_bytes == expected_bytes && blob.size() - offset >= payload_bytes,
             "invalid page payload size in paged KV snapshot");
    parsed_pages.push_back({tokens, compressed, payload_bytes, blob.data() + offset});
    offset += payload_bytes;
    sum_tokens = checked_add(sum_tokens, tokens);
    if (compressed) last_compressed_end = sum_tokens;
  }
  const size_t partial_limit = num_pages == 0 ? sink_tokens : page_tokens;
  LK_CHECK(num_partial < partial_limit && checked_add(sum_tokens, num_partial) == saved_committed,
           "paged KV snapshot token count mismatch");
  const size_t partial_record_bytes = checked_add(sizeof(int32_t), row_bytes);
  LK_CHECK(blob.size() - offset == checked_mul(num_partial, partial_record_bytes),
           "paged KV snapshot trailing size mismatch");
  const std::byte* partial_base = blob.data() + offset;

  size_t target = std::min<size_t>(saved_committed, prefix_tokens.size());
  if (index_->options.scalar_bits > 0 && last_compressed_end > 0 &&
      target < checked_add(last_compressed_end, index_->options.fp16_tail)) {
    target = std::min<size_t>(target, sink_tokens);
  }

  auto result = lookup({});
  result.isolate();
  if (target == 0) return result;

  auto& state = *result.state_;
  size_t pos = 0;
  for (const ParsedPage& p : parsed_pages) {
    if (pos >= target) break;
    if (pos + p.tokens <= target) {
      size_t allocation = 0;
      auto memory = allocate_page(p.payload_bytes, allocation, index_->allocations);
      std::memcpy(memory.get(), p.data, p.payload_bytes);
      auto page = std::make_shared<Page>(
          Page{{std::move(memory), p.payload_bytes, allocation, p.tokens, p.compressed, pos}, nullptr});
      auto node = std::make_shared<Node>();
      if (p.compressed) {
        node->compressed = page;
        ++state.next_uncompressed;
      } else {
        node->half = page;
      }
      pos += p.tokens;
      state.branch.pages.push_back({std::move(node), std::move(page), pos});
    } else {
      LK_CHECK(!p.compressed, "cannot split a compressed TurboQuant page mid-block");
      const size_t rem = target - pos;
      state.branch.partial.reserve(rem);
      std::vector<uint16_t> row_buf(index_->half_words);
      for (size_t r = 0; r < rem; ++r) {
        std::memcpy(row_buf.data(), p.data + r * row_bytes, row_bytes);
        LK_CHECK(finite_fp16(row_buf) && prefix_tokens[pos + r] >= 0, "invalid truncated row in paged KV snapshot");
        state.branch.partial.push_back({prefix_tokens[pos + r], index_->allocate_row(row_buf.data()), {}});
      }
      pos += rem;
      break;
    }
  }
  if (pos < target) {
    const size_t rem = target - pos;
    LK_CHECK(rem <= num_partial, "paged KV snapshot partial tail underrun");
    state.branch.partial.reserve(rem);
    std::vector<uint16_t> row_buf(index_->half_words);
    for (size_t r = 0; r < rem; ++r) {
      const std::byte* rec = partial_base + r * partial_record_bytes;
      std::memcpy(row_buf.data(), rec + sizeof(int32_t), row_bytes);
      LK_CHECK(finite_fp16(row_buf) && prefix_tokens[pos + r] >= 0, "invalid partial row in paged KV snapshot");
      state.branch.partial.push_back({prefix_tokens[pos + r], index_->allocate_row(row_buf.data()), {}});
    }
    pos += rem;
  }
  state.branch.committed = pos;
  return result;
}

bool PagedKvCache::Sequence::shareable() const { return state_->shareable; }

KvPageView PagedKvCache::Sequence::page(size_t index) const {
  const auto& page = state_->branch.pages.at(index).page->view;
  LK_CHECK(page.bytes != nullptr, "restore the spilled KV prefix before reading its pages");
  return page;
}

size_t PagedKvCache::Sequence::spill_cold_prefix(std::shared_ptr<const KvSpillStore> store) {
  LK_CHECK(store != nullptr && staged() == 0 && !state_->spill_store, "KV spill requires an idle resident prefix and a store");
  auto replacement = state_->branch.pages;
  // Disk I/O is outside the index lock. The replacement retains all active
  // pages until every write succeeds.
  std::vector<size_t> cold;
  std::vector<std::span<const std::byte>> payloads;
  for (size_t i = 0; i < replacement.size(); ++i) {
    const auto& view = replacement[i].page->view;
    if (view.compressed) {
      cold.push_back(i);
      payloads.emplace_back(view.bytes.get(), view.payload_bytes);
    }
  }
  if (cold.empty()) return 0;
  auto digests = store->write_pages(payloads);
  {
    std::lock_guard lock(state_->index->mutex);
    for (size_t i = 0; i < cold.size(); ++i) {
      auto& slot = replacement[cold[i]];
      const bool indexed = slot.node->compressed.lock() == slot.page;
      KvPageView view = slot.page->view;
      auto disk = std::make_unique<DiskPage>(DiskPage{std::move(digests[i]), indexed, view.bytes});
      view.bytes.reset();
      slot.page = std::make_shared<Page>(Page{std::move(view), std::move(disk)});
    }
    state_->branch.pages.swap(replacement);
    state_->spill_store = std::move(store);
  }
  return cold.size();
}

InferenceVector<Slot> PagedKvCache::Index::read_spilled_pages(
    InferenceVector<Slot> replacement, const KvSpillStore& store) const {
  for (auto& slot : replacement) {
    if (!slot.page->disk) continue;
    if (slot.page->disk->indexed) {
      std::shared_ptr<const Page> resident;
      {
        std::lock_guard lock(mutex);
        resident = slot.node->compressed.lock();
      }
      if (resident) {
        const auto& view = resident->view;
        if (store.verify_resident(slot.page->disk->digest, {view.bytes.get(), view.payload_bytes})) {
          slot.page = std::move(resident);
          continue;
        }
      }
    }
    KvPageView view = slot.page->view;
    // A Metal buffer can still own the bytes after the radix Page expires.
    view.bytes = slot.page->disk->original_bytes.lock();
    if (view.bytes) {
      LK_CHECK(store.verify_resident(slot.page->disk->digest, {view.bytes.get(), view.payload_bytes}),
               "original KV spill lease changed");
    } else {
      auto storage = allocate_page(view.payload_bytes, view.allocation_bytes, allocations);
      store.read(slot.page->disk->digest, {storage.get(), view.payload_bytes});
      view.bytes = std::move(storage);
    }
    slot.page = std::make_shared<Page>(Page{std::move(view), nullptr});
  }
  return replacement;
}

bool PagedKvCache::Sequence::has_spilled_prefix() const { return state_->spill_store != nullptr; }

bool PagedKvCache::Sequence::try_prefetch_spilled_prefix() {
  if (!state_->spill_store || pending_restore_) return false;
  auto pending = std::make_unique<PendingRestore>();
  if (state_->index->prefetch_busy.exchange(true)) return false;
  pending->index = state_->index;
  pending->pages = std::async(std::launch::async,
      [index = state_->index, pages = state_->branch.pages, store = state_->spill_store]() mutable {
        return index->read_spilled_pages(std::move(pages), *store);
      });
  pending_restore_ = std::move(pending);
  return true;
}

void PagedKvCache::Sequence::restore_spilled_prefix() {
  if (!state_->spill_store) return;
  auto pending = std::move(pending_restore_);
  auto replacement = pending ? pending->pages.get()
                             : state_->index->read_spilled_pages(state_->branch.pages, *state_->spill_store);
  // Publish the full resident prefix only after every digest was checked.
  std::lock_guard lock(state_->index->mutex);
  for (size_t i = 0; i < replacement.size(); ++i) {
    const auto& disk = state_->branch.pages[i].page->disk;
    if (!disk || !disk->indexed) continue;
    auto& slot = replacement[i];
    // A branch holding the FP16 lease could repack while this copy was
    // parked. Share only an identical encoding, including after a race
    // with another restore. Keep a different trajectory private.
    if (auto resident = slot.node->compressed.lock()) {
      if (resident != slot.page &&
          (resident->view.payload_bytes != slot.page->view.payload_bytes ||
           std::memcmp(resident->view.bytes.get(), slot.page->view.bytes.get(), slot.page->view.payload_bytes) != 0)) {
        state_->shareable = false;
        break;
      }
      slot.page = std::move(resident);
    } else {
      slot.node->compressed = slot.page;
    }
  }
  state_->branch.pages.swap(replacement);
  state_->spill_store.reset();
}

size_t PagedKvCache::Sequence::copy_partial(std::span<uint16_t> destination) const {
  const auto& rows = state_->branch.partial;
  const size_t width = state_->index->half_words;
  LK_CHECK(destination.size() / width >= rows.size(), "paged KV partial destination is too small");
  for (size_t i = 0; i < rows.size(); ++i) {
    std::copy_n(rows[i].row.get(), width, destination.begin() + i * width);
  }
  return rows.size();
}

void PagedKvCache::Sequence::stage(int32_t token, std::span<const uint16_t> row) {
  LK_CHECK(!state_->spill_store, "restore the spilled KV prefix before staging");
  const Index& index = *state_->index;
  LK_CHECK(token >= 0 && row.size() == index.half_words, "invalid paged KV token or FP16 row");
  LK_CHECK(staged() < index.options.max_staged && staged() < index.options.max_context - committed(),
           "paged KV staging or context limit reached");
  LK_CHECK(finite_fp16(row), "paged KV requires finite FP16 inputs");
  state_->staged.push_back({token, index.allocate_row(row.data()), {}});
}

void PagedKvCache::Sequence::append(std::span<const int32_t> tokens, std::span<const uint16_t> rows,
                                    const KvPagePacker& packer) {
  const Index& index = *state_->index;
  LK_CHECK(!state_->spill_store, "restore the spilled KV prefix before staging");
  LK_CHECK(staged() == 0 && tokens.size() <= index.options.max_staged &&
               tokens.size() <= index.options.max_context - committed(), "paged KV staging or context limit reached");
  LK_CHECK(rows.size() == checked_mul(tokens.size(), index.half_words) &&
               std::all_of(tokens.begin(), tokens.end(), [](int32_t id) { return id >= 0; }),
           "invalid paged KV token or FP16 row");
  LK_CHECK(finite_fp16(rows), "paged KV requires finite FP16 inputs");
  const size_t end = committed() + tokens.size();
  const size_t sealed_end = end < sink_tokens ? 0 : end - (end - sink_tokens) % page_tokens;
  try {
    state_->staged.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
      const auto row = rows.subspan(i * index.half_words, index.half_words);
      if (committed() + i < sealed_end)
        state_->staged.push_back({tokens[i], {}, {}, row.data()});
      else
        state_->staged.push_back({tokens[i], index.allocate_row(row.data()), {}});
    }
    accept(tokens.size(), packer);
  } catch (...) {
    state_->staged.clear();
    throw;
  }
}

void PagedKvCache::Sequence::stage_tokens(std::span<const int32_t> tokens) {
  LK_CHECK(!state_->spill_store, "restore the spilled KV prefix before staging");
  const Index& index = *state_->index;
  LK_CHECK(staged() == 0 && tokens.size() <= index.options.max_staged &&
               tokens.size() <= index.options.max_context - committed(),
           "paged KV staging or context limit reached");
  InferenceVector<Token> batch;
  batch.reserve(tokens.size());
  for (int32_t token : tokens) {
    LK_CHECK(token >= 0, "invalid paged KV token");
    batch.push_back({token, index.allocate_row(), InferenceVector<bool>(index.physical.size(), false)});
  }
  state_->staged = std::move(batch);
}

void PagedKvCache::Sequence::write_layer(size_t layer, size_t pos, std::span<const float> keys,
                                          std::span<const float> values) {
  const Index& index = *state_->index;
  const size_t physical = index.logical.at(layer);
  const Binding& binding = index.physical[physical];
  const size_t width = binding.spec.width, heads = binding.spec.heads;
  LK_CHECK(layer == binding.owner_layer && pos >= committed() && pos - committed() < staged() &&
               keys.size() == heads * width && values.size() == (binding.spec.value_alias ? 0 : keys.size()),
           "invalid paged KV layer write");
  Token& token = state_->staged[pos - committed()];
  LK_CHECK(!token.written.empty() && !token.written[physical], "paged KV layer is already written");
  auto encode = [](float value) {
    const uint16_t bits = f32_to_f16(value);
    LK_CHECK((bits & 0x7c00u) != 0x7c00u, "paged KV requires finite FP16 inputs");
    return bits;
  };
  for (size_t head = 0; head < heads; ++head) {
    uint16_t* row = token.row.get() + binding.half_offset + head * binding.half_stride();
    std::transform(keys.data() + head * width, keys.data() + (head + 1) * width, row, encode);
    if (!binding.spec.value_alias) {
      std::transform(values.data() + head * width, values.data() + (head + 1) * width, row + width, encode);
    }
  }
  token.written[physical] = true;
}

void PagedKvCache::Sequence::accept(size_t count, const KvPagePacker& packer) {
  LK_CHECK(count <= staged(), "cannot accept more KV than was staged");
  if (count == 0) {
    state_->staged.clear();
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    const auto& written = state_->staged[i].written;
    LK_CHECK(std::find(written.begin(), written.end(), false) == written.end(), "cannot accept an unwritten KV layer");
  }

  Index& index = *state_->index;
  Branch& current = state_->branch;
  const size_t length = current.pages.empty() ? sink_tokens : page_tokens;
  const size_t end = current.committed + count;
  const size_t oldest_hot = state_->next_uncompressed;
  if (state_->appends_private_rows(count)) {
    // Reserve the whole append before moving any staged rows. Grow
    // geometrically so single-token decode doesn't move the partial block
    // on every step. No partial block can exceed its page length.
    const size_t needed = current.partial.size() + count;
    if (needed > current.partial.capacity()) {
      current.partial.reserve(std::clamp(2 * current.partial.capacity(), needed, length));
    }
    for (size_t i = 0; i < count; ++i) current.partial.push_back(std::move(state_->staged[i]));
    current.committed = end;
    state_->staged.clear();
    return;
  }

  // Prepare only new pages and tier changes. Existing slots stay in place
  // until every pack succeeds and the new slots fit in the branch.
  InferenceVector<Token*> pending;
  pending.reserve(std::min(page_tokens, current.partial.size() + count));
  for (auto& token : current.partial) pending.push_back(&token);
  InferenceVector<Token> partial;
  std::lock_guard lock(index.mutex);
  InferenceVector<RadixChange> changes;
  InferenceVector<Slot> sealed;
  InferenceVector<std::shared_ptr<const Page>> packed;
  try {
    std::shared_ptr<Node> parent;
    if (state_->shareable) parent = current.pages.empty() ? index.root : current.pages.back().node;
    size_t block_length = length;
    for (size_t i = 0; i < count; ++i) {
      pending.push_back(&state_->staged[i]);
      if (pending.size() != block_length) continue;
      sealed.push_back(index.seal(pending, parent, current.committed + i + 1, changes));
      if (parent) parent = sealed.back().node;
      block_length = page_tokens;
      pending.clear();
    }
    if (index.options.scalar_bits && end >= index.options.fp16_tail) {
      const size_t cold_end = end - index.options.fp16_tail;
      for (size_t i = oldest_hot; i < current.pages.size() + sealed.size(); ++i) {
        const Slot& slot = i < current.pages.size() ? current.pages[i] : sealed[i - current.pages.size()];
        if (slot.end > cold_end) break;
        packed.push_back(slot.page->view.compressed ? slot.page : index.compress(slot, packer));
      }
    }
    partial.reserve(pending.size());
    current.pages.insert(current.pages.end(), std::make_move_iterator(sealed.begin()),
                         std::make_move_iterator(sealed.end()));
  } catch (...) {
    for (auto change = changes.rbegin(); change != changes.rend(); ++change) *change->edge = change->previous;
    throw;
  }
  for (size_t i = 0; i < packed.size(); ++i) current.pages[oldest_hot + i].page = std::move(packed[i]);
  for (auto* token : pending) partial.push_back(std::move(*token));
  current.partial = std::move(partial);
  current.committed = end;
  state_->next_uncompressed = oldest_hot + packed.size();
  state_->staged.clear();
}

void PagedKvCache::Sequence::dot_products(size_t layer, size_t head, std::span<const float> query,
                                          size_t begin, std::span<float> scores) const {
  LK_CHECK(!state_->spill_store, "restore the spilled KV prefix before attention");
  const size_t physical = state_->index->logical.at(layer);
  const Binding& binding = state_->index->physical[physical];
  const size_t width = binding.spec.width, total = committed() + staged();
  LK_CHECK(head < binding.spec.heads && query.size() == width && begin <= total && scores.size() <= total - begin,
           "invalid paged KV dot product shape");
  TurboQuant::Query prepared;
  const uint16_t* last_center = nullptr;
  double bias = 0;
  // The contiguous CPU path rounds to FP16 and materializes float32
  // rows before reducing. Keep the same arithmetic for live FP16 pages.
  InferenceVector<float> decoded(width);
  for (size_t i = 0; i < scores.size(); ++i) {
    const HeadRow row = state_->head_row(physical, head, begin + i);
    float dot = 0;
    if (row.half) {
      std::transform(row.half, row.half + width, decoded.begin(), f16_to_f32);
      for (size_t d = 0; d < width; ++d) dot += query[d] * decoded[d];
    } else if (binding.channel_bits) {
      dot = static_cast<float>(channel_dot(row.center, row.packed, binding.channel_bits, query));
    } else {
      if (prepared.rotated.empty()) prepared = binding.codec->prepare_query(query);
      if (row.center != last_center) {
        bias = row.bias(query);
        last_center = row.center;
      }
      dot = static_cast<float>(bias + binding.codec->key_dot(prepared, {row.packed, binding.codec->key_bytes()}));
    }
    scores[i] = dot;
  }
}

void PagedKvCache::Sequence::weighted_values(size_t layer, size_t head, size_t begin, std::span<const float> weights,
                                            std::span<float> out, size_t queries) const {
  LK_CHECK(!state_->spill_store, "restore the spilled KV prefix before attention");
  const size_t physical = state_->index->logical.at(layer);
  const Binding& binding = state_->index->physical[physical];
  const size_t width = binding.spec.width, total = committed() + staged();
  LK_CHECK(head < binding.spec.heads && queries > 0 && out.size() / width == queries && out.size() % width == 0 &&
               weights.size() % queries == 0 && begin <= total && weights.size() / queries <= total - begin,
           "invalid paged KV value shape");
  const size_t count = weights.size() / queries;
  std::fill(out.begin(), out.end(), 0.0f);
  InferenceVector<float> decoded(width);
  InferenceVector<double> rotated;
  for (size_t i = 0; i < count; ++i) {
    const HeadRow row = state_->head_row(physical, head, begin + i);
    if (row.half) {
      const uint16_t* value = binding.spec.value_alias ? row.half : row.half + width;
      std::transform(value, value + width, decoded.begin(), f16_to_f32);
    } else {
      const auto* value = binding.packed_value_alias() ? row.packed : row.packed + binding.key_bytes();
      rotated.resize(width);
      binding.codec->decode_value({value, binding.codec->value_bytes()}, decoded, rotated);
      row.correct_values(decoded, value);
    }
    for (size_t q = 0; q < queries; ++q) {
      const float weight = weights[q * count + i];
      float* dest = out.data() + q * width;
      for (size_t d = 0; d < width; ++d) dest[d] += weight * decoded[d];
    }
  }
}

std::vector<float> PagedKvCache::Sequence::attend(size_t layer, size_t head, std::span<const float> query,
                                                  size_t begin, size_t end) const {
  LK_CHECK(!state_->spill_store, "restore the spilled KV prefix before attention");
  const size_t physical = state_->index->logical.at(layer);
  const Binding& binding = state_->index->physical[physical];
  const size_t width = binding.spec.width;
  LK_CHECK(head < binding.spec.heads && query.size() == width && begin < end && end <= committed() + staged() &&
               std::all_of(query.begin(), query.end(), [](float value) { return std::isfinite(value); }),
           "invalid paged KV attention head, query or range");
  TurboQuant::Query prepared;
  std::vector<float> value(width);
  InferenceVector<double> rotated;
  InferenceVector<double> acc(width);
  const double scale = 1 / std::sqrt(static_cast<double>(width));
  double highest = -std::numeric_limits<double>::infinity(), total = 0;
  for (size_t pos = begin; pos < end; ++pos) {
    const HeadRow row = state_->head_row(physical, head, pos);
    double score = 0;
    if (row.half) {
      const uint16_t* values = binding.spec.value_alias ? row.half : row.half + width;
      for (size_t i = 0; i < width; ++i) {
        score += static_cast<double>(query[i]) * f16_to_f32(row.half[i]);
        value[i] = f16_to_f32(values[i]);
      }
    } else {
      if (binding.channel_bits) score = channel_dot(row.center, row.packed, binding.channel_bits, query);
      else {
        if (prepared.rotated.empty()) prepared = binding.codec->prepare_query(query);
        score = row.bias(query) + binding.codec->key_dot(prepared, {row.packed, binding.key_bytes()});
      }
      const auto* values = binding.packed_value_alias() ? row.packed : row.packed + binding.key_bytes();
      rotated.resize(width);
      binding.codec->decode_value({values, binding.codec->value_bytes()}, value, rotated);
      row.correct_values(value, values);
    }
    score *= scale;
    const double next_max = std::max(highest, score);
    const double previous = std::exp(highest - next_max), weight = std::exp(score - next_max);
    total = total * previous + weight;
    for (size_t i = 0; i < width; ++i) acc[i] = acc[i] * previous + value[i] * weight;
    highest = next_max;
  }
  for (size_t i = 0; i < width; ++i) value[i] = static_cast<float>(acc[i] / total);
  return value;
}

}  // namespace lokahi
