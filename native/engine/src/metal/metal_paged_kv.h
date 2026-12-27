#pragma once

#import <Metal/Metal.h>

#include <array>
#include <optional>
#include <span>

#include "governor.h"
#include "kv_paged.h"

namespace lokahi {

// Serial Metal attention over selectable decoder sequences. Sealed pages are mapped into shared
// MTLBuffers. Only the private partial block and the current pass use scratch.
class MetalPagedKv {
 public:
  MetalPagedKv(id<MTLDevice> device, id<MTLCommandQueue> queue, std::span<const PagedKvLayer> layers,
               PagedKvOptions options, bool retain_prefix, bool matrix_attention = false, bool channel_words = false,
               bool paired_heads = false, bool paired_prefill = false, size_t sequences = 1, bool isolate_lanes = false);

  void select_sequence(size_t sequence);
  void reset();
  size_t spill_cold_prefix(std::shared_ptr<const KvSpillStore> store);
  bool try_prefetch_spilled_prefix() { return seq_.try_prefetch_spilled_prefix(); }
  void restore_spilled_prefix() { seq_.restore_spilled_prefix(); }
  void isolate();
  size_t reuse_prefix(std::span<const int32_t> tokens);
  PagedKvCache::Sequence fork_committed() const { return seq_.fork_committed(); }
  void restore_checkpoint(PagedKvCache::Sequence sequence);
  auto dense_prefix_pages() const { return seq_.sealed_text_pages(); }
  void load_dense_prefix(size_t tokens, std::span<const std::string> pages, const KvSpillStore& store) {
    restore_checkpoint(cache_.load_sealed_pages(tokens, pages, store));
  }
  std::vector<std::byte> serialize_snapshot() const { return seq_.serialize_snapshot(); }
  size_t restore_snapshot(std::span<const std::byte> blob, std::span<const int32_t> prefix_tokens) {
    restore_checkpoint(cache_.deserialize_snapshot(blob, prefix_tokens));
    return seq_.committed();
  }
  auto checkpoint_next_append() const { return seq_.checkpoint_next_append(); }
  void rollback_append(size_t position, std::unique_ptr<PagedKvCache::Sequence> boundary);
  void prepare(size_t position, size_t rows);
  void stage(std::span<const int32_t> tokens);
  void accept(size_t count);
  void publish(std::span<const int32_t> tokens);
  void publish_prefix(std::span<const int32_t> tokens);
  size_t page_remaining(size_t position) const {
    if (position < PagedKvCache::sink_tokens) return PagedKvCache::sink_tokens - position;
    return PagedKvCache::page_tokens - seq_.partial_tokens();
  }

  id<MTLBuffer> scratch() const { return scratch_; }
  size_t scratch_base() const { return partial_; }
  size_t row_half_elements() const { return cache_.row_half_elements(); }
  size_t layer_half_offset(size_t layer) const { return cache_.layer_half_offset(layer); }
  size_t prefill_limit(size_t position, size_t limit) const { return cache_.prefill_limit(position, limit); }
  void set_budget(KvBudgetResource resource, size_t bytes) { cache_.set_budget(resource, bytes); }
  KvPageMemory memory() const { return seq_.memory(); }
  std::pair<size_t, size_t> matrix_dispatches() const { return {matrix_single_, matrix_multi_}; }
  size_t quantized_pages() const { return seq_.quantized_pages(); }
  size_t channel_word_dispatches() const { return channel_word_dispatches_; }
  size_t paired_head_dispatches() const { return paired_head_dispatches_; }
  size_t corrected_attention_calls() const { return corrected_attention_calls_; }
  KvPageView page(size_t index) const { return seq_.page(index); }
  bool bind_fp16_flash(id<MTLComputeCommandEncoder> enc, size_t layer, size_t first_key);

  // While profiling, finish the named section and continue on its successor
  // encoder. The return value names the final section for the caller to close.
  using NextEncoder = id<MTLComputeCommandEncoder> (^)(const char* section);
  const char* attend(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> query, id<MTLBuffer> out,
                     size_t layer, int heads, int rows, int start, int window, float scale, float soft_cap,
                     id<MTLBuffer> sinks, size_t sink_offset, bool has_sinks,
                     id<MTLBuffer> last_key = nil, size_t last_key_offset = 0, NextEncoder next = nil,
                     size_t query_offset = 0, size_t out_offset = 0);

 private:
  struct MappedPage {
    KvPageView page;
    id<MTLBuffer> buffer;
  };

  // Each inactive lane owns its page-table mappings and hot tail scratch buffer
  // so multi-sequence batched decode can bind every active lane inside a single
  // command buffer while sharing one weight read across all active chats.
  struct ParkedSequence {
    PagedKvCache::Sequence sequence;
    InferenceVector<MappedPage> pages;
    InferenceVector<id<MTLResource>> resources;
    std::optional<size_t> packed_pages;
    id<MTLBuffer> table = nil;
    id<MTLBuffer> scratch = nil;
    std::optional<size_t> scratch_start;
    size_t partial = 0;
    size_t rows = 0;
  };
  InferenceVector<std::optional<ParkedSequence>> parked_;
  size_t current_ = 0;
  id<MTLBuffer> reserve(id<MTLBuffer> buffer, size_t length, MTLResourceOptions options) const;
  id<MTLComputePipelineState> pipeline(NSString* name, id<MTLLibrary> library = nil,
                                       const std::string& lib_tag = "") const;
  void map_sealed_pages(size_t first_changed);
  size_t first_visible_page(size_t position) const;
  void declare_pages(id<MTLComputeCommandEncoder> enc, size_t first_page);
  std::span<const uint16_t> completed_rows(size_t count);
  KvPagePacker packer();
  void pack_page(const KvPageView& source, std::span<std::byte> destination);

  id<MTLDevice> device_;
  id<MTLCommandQueue> queue_;
  id<MTLLibrary> library_;
  std::string lib_tag_;
  id<MTLComputePipelineState> raw_, finish_;
  id<MTLComputePipelineState> packed_ = nil, prepare_query_ = nil, finish_mixed_ = nil;
  id<MTLComputePipelineState> pack_ = nil, page_mean_ = nil, page_value_mean_ = nil;
  id<MTLComputePipelineState> split_ = nil, combine_ = nil;
  id<MTLComputePipelineState> channel_word_split_ = nil;
  id<MTLComputePipelineState> fp16_split_ = nil, fp16_combine_ = nil;
  std::array<id<MTLComputePipelineState>, 4> fp16_fast_{};              // width 64, 128, 256, 512.
  std::array<id<MTLComputePipelineState>, 3> packed_splits_{}, matrix_splits_{};
  std::array<id<MTLComputePipelineState>, 5> paired_splits_{};          // Indexed by width / 128, up to 512.
  std::array<id<MTLComputePipelineState>, 5> paired_prefill_splits_{};  // Safe-math paired prefill matching scalar split_.
  std::array<id<MTLComputePipelineState>, 3> quad_splits_{};            // 4-head GQA sharing for channel keys, up to 256.
  PagedKvCache cache_;
  PagedKvCache::Sequence seq_;
  std::optional<PagedKvCache::Sequence> retained_;
  bool retain_prefix_;
  bool isolate_lanes_;
  std::vector<PagedKvLayer> layers_;
  int scalar_bits_;
  bool channel_keys_;
  bool paired_decode_, paired_prefill_;
  uint64_t cache_seed_;
  size_t matrix_single_ = 0, matrix_multi_ = 0;
  size_t channel_word_dispatches_ = 0;
  size_t paired_head_dispatches_ = 0;
  size_t corrected_attention_calls_ = 0;
  InferenceVector<id<MTLBuffer>> codec_tables_;
  InferenceVector<MappedPage> pages_;
  std::optional<size_t> mapped_packed_pages_;
  InferenceVector<id<MTLResource>> attention_resources_;
  // During one prepared pass, this encoder already knows the suffix of
  // indirect resources starting at declared_first_page_.
  id<MTLComputeCommandEncoder> resource_encoder_ = nil;
  size_t declared_first_page_ = 0;
  id<MTLBuffer> page_table_ = nil;
  id<MTLBuffer> scratch_ = nil, sums_ = nil, moments_ = nil;
  id<MTLBuffer> rotated_sums_ = nil, prepared_query_ = nil;
  id<MTLBuffer> pack_error_ = nil;
  std::optional<size_t> scratch_start_;  // Absolute token at row zero of the current scratch buffer.
  size_t partial_ = 0, rows_ = 0;
};

}  // namespace lokahi
