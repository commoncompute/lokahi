#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace lokahi {

class TurboQuant;
class KvSpillStore;

struct PagedKvLayer {
  size_t heads;
  size_t width;
  int source = -1;           // Alias an earlier layer's already projected KV.
  bool value_alias = false;  // Stored K and V are identical, not just their projections.
  bool keep_fp16 = false;    // The physical layer stays FP16 in cold pages.
};

enum class KvBudgetResource { pages, backing, private_rows };

struct PagedKvOptions {
  size_t max_context = 131072;
  size_t fp16_tail = 128;
  size_t max_staged = 256;
  int scalar_bits = 0;       // 0 keeps FP16; 2, 3 and 4 enable TurboQuant.
  uint64_t seed = 0;
  bool center_keys = false;
  bool orthogonal_sketch = false;
  bool channel_keys = false;
  bool correct_page_values = false;
  bool layer_major = false;  // Group cold rows by physical KV layer within each page.
  std::shared_ptr<const KvSpillStore> fp16_backing = {};
  size_t page_budget_bytes = std::numeric_limits<size_t>::max();
  size_t private_row_budget_bytes = std::numeric_limits<size_t>::max();
};

// Sequence fields describe its own leases. Cache fields count unique aligned
// allocations across all branches, including leases held by a GPU buffer.
struct KvPageMemory {
  bool layer_major = false;
  bool channel_keys = false;
  bool correct_page_values = false;
  bool orthogonal_sketch = false;  // Codec used by this cache instance.
  // Counts KV owners once. Shared layers and recurrent layers add no storage.
  size_t quantized_kv_layers = 0;
  size_t fp16_kv_layers = 0;
  size_t fp16_equivalent_bytes = 0;
  size_t resident_page_payload_bytes = 0;
  size_t resident_page_allocation_bytes = 0;
  // Subset of aligned page bytes backed by scratch files. OS residency is measured separately.
  size_t mapped_fp16_page_bytes = 0;
  // Rows reachable from this sequence; immutable committed tails may be shared.
  size_t private_row_allocation_bytes = 0;
  size_t cache_live_private_row_bytes = 0;
  size_t cache_peak_private_row_bytes = 0;
  size_t spilled_payload_bytes = 0;
  size_t cache_live_page_bytes = 0;
  size_t cache_peak_page_bytes = 0;
  // Disjoint parts of resident_page_payload_bytes. Codes include QJL signs.
  size_t resident_code_bytes = 0;
  size_t resident_norm_bytes = 0;
  size_t resident_key_center_bytes = 0;
  size_t resident_value_correction_bytes = 0;
  size_t resident_fp16_row_bytes = 0;
  // Private buffers held by a hybrid prompt checkpoint. Its shared pages
  // already count toward cache_live_page_bytes.
  size_t checkpoint_recurrent_bytes = 0;
  size_t checkpoint_token_bytes = 0;
  size_t checkpoint_private_row_bytes = 0;
};

struct KvPageView {
  std::shared_ptr<const std::byte[]> bytes;
  size_t payload_bytes;
  size_t allocation_bytes;
  size_t tokens;
  bool compressed;
  size_t first_token = 0;
};

// Fill a fresh, aligned packed allocation before the page is published.
// A packer must finish all writes and report failures before it returns.
using KvPagePacker = std::function<void(const KvPageView&, std::span<std::byte>)>;

// One radix index per model, positional policy and input namespace. Distinct
// sequences can share immutable pages. A sequence has one owner; mutations to
// the same sequence must be serialized by that owner.
class PagedKvCache {
  struct Index;

 public:
  static constexpr size_t page_tokens = 64;
  static constexpr size_t sink_tokens = 4;
  static constexpr size_t page_alignment = 16384;

  class Sequence {
   public:
    Sequence(Sequence&&) noexcept;
    Sequence& operator=(Sequence&&) noexcept;
    ~Sequence();

    size_t committed() const;
    size_t partial_tokens() const;  // Committed rows after the last sealed page.
    size_t staged() const;
    size_t pages() const;
    bool may_refuse_publication(size_t appended_tokens) const;
    size_t packed_pages() const;  // Contiguous cold pages immediately after the FP16 sink.
    size_t quantized_pages() const;  // Cold pages containing codes for at least one physical layer.
    KvPageMemory memory() const;
    size_t private_row_allocation_bytes() const;
    // Preserve the exact page versions and private tail at this committed position.
    Sequence fork_committed() const;
    // One-token transactions for a serial Metal batch. A private-tail append
    // needs only its old position. A page transition also needs the old leases.
    std::unique_ptr<Sequence> checkpoint_next_append() const;
    void rollback_append(size_t position, std::unique_ptr<Sequence> boundary);
    KvPageView page(size_t index) const;
    // Leave existing pages intact but stop publishing new pages to the token
    // index when the sequence starts consuming input beyond token IDs.
    void isolate();
    bool shareable() const;
    // Copy the private committed rows after the last sealed block.
    size_t copy_partial(std::span<uint16_t> destination) const;
    // Park the sealed packed pages of an idle prefix and release this
    // sequence's resident leases. The FP16 sink and tail stay in memory.
    // Restore the sequence before staging, attending or reusing its full
    // prefix through the radix index. Returns the number of pages parked.
    size_t spill_cold_prefix(std::shared_ptr<const KvSpillStore> store);
    // Submit a parked prefix for verified background reading. At most one
    // submitted restore per cache can await publication. Returns false when
    // resident, already submitted, or busy. Finish on the sequence owner.
    bool try_prefetch_spilled_prefix();
    bool has_spilled_prefix() const;
    void restore_spilled_prefix();
    // Benchmark checkpoints cover sealed text pages. The caller binds the
    // ordered digests to the exact model, options, runtime and prompt prefix.
    std::vector<KvPageView> sealed_text_pages() const;
    // Arbitrary-position conversation snapshot covering all sealed pages
    // (FP16 or packed TurboQuant) plus any private partial tail rows.
    std::vector<std::byte> serialize_snapshot() const;

    // Flat FP16 row in layer/head order, K then V per head. Layer aliases
    // contribute no rows and value aliases contribute only K.
    void stage(int32_t token, std::span<const uint16_t> row);
    // A layer-major decoder reserves the pass's positions, then fills each
    // physical layer before its queries can read the staged rows.
    void stage_tokens(std::span<const int32_t> tokens);
    void write_layer(size_t layer, size_t pos, std::span<const float> keys, std::span<const float> values);
    // Publish the accepted draft prefix and discard the rest, including when
    // count is zero. Staged positions can be read during verification.
    void accept(size_t count, const KvPagePacker& packer = {});
    // Publish a complete FP16 pass synchronously. Rows that seal in this
    // call can be read from the caller's buffer; the partial tail is owned.
    void append(std::span<const int32_t> tokens, std::span<const uint16_t> rows,
                const KvPagePacker& packer = {});

    // Raw dot products and a weighted value sum let the decoder retain its
    // own attention scale, soft cap, masking and softmax.
    void dot_products(size_t layer, size_t head, std::span<const float> query,
                      size_t begin, std::span<float> scores) const;
    // Query-major weights and outputs. Queries sharing a KV head decode each value once.
    void weighted_values(size_t layer, size_t head, size_t begin, std::span<const float> weights,
                         std::span<float> out, size_t queries = 1) const;

    // Attend over [begin, end), using exact FP16 or the packed key estimator
    // as appropriate. The caller selects the visible positions (e.g. causal).
    std::vector<float> attend(size_t layer, size_t head, std::span<const float> query,
                              size_t begin, size_t end) const;

   private:
    friend class PagedKvCache;
    struct State;
    struct PendingRestore;
    explicit Sequence(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
    std::unique_ptr<PendingRestore> pending_restore_;
  };

  PagedKvCache(std::span<const PagedKvLayer> layers, PagedKvOptions options = {});
  void set_budget(KvBudgetResource resource, size_t bytes);
  size_t row_half_elements() const;
  size_t layer_half_offset(size_t layer) const;
  size_t row_packed_bytes() const;
  size_t layer_packed_offset(size_t layer) const;
  size_t layer_packed_token_stride(size_t layer) const;
  // Byte offset of this layer's FP16 head means in a packed page (zero when disabled).
  size_t layer_center_offset(size_t layer) const;
  size_t layer_value_correction_offset(size_t layer) const;
  const TurboQuant* layer_codec(size_t layer) const;
  // Prefill commits at a page's graduation boundary so the next query
  // sees the same tiers as it would during token-at-a-time decoding.
  size_t prefill_limit(size_t position, size_t limit) const;
  // Reuse the longest complete resident prefix whose hot tail is available
  // in FP16. A single caller may also supply an idle retained sequence
  // from this cache to copy matching FP16 rows into a private partial block.
  Sequence lookup(std::span<const int32_t> input, const Sequence* retained = nullptr) const;
  Sequence load_sealed_pages(size_t tokens, std::span<const std::string> digests, const KvSpillStore& store) const;
  Sequence deserialize_snapshot(std::span<const std::byte> blob, std::span<const int32_t> prefix_tokens) const;

 private:
  std::shared_ptr<Index> index_;
};

}  // namespace lokahi
