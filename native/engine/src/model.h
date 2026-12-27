// Backend-neutral model interface used by the C ABI and the CLI.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "governor.h"
#include "kv_paged.h"
#include "sampling.h"
#include "speculation.h"
#include "weight_streamer.h"

namespace lokahi {

class Json;

// The views remain valid until the next model step. Recurrent banks are
// ordered by layer, with convolution history followed by DeltaNet state.
struct SealedTextPrefix {
  std::vector<KvPageView> pages;
  std::vector<std::span<const std::byte>> recurrent;
};

// The Metal backend's dispatch thresholds: which kernel a pass takes and how
// attention splits over the GPU. The defaults were measured on an M1; other
// chips may run faster with others, which `lokahi.lab tune` searches. Every
// value in range computes the same results up to float rounding order (the
// parity suites run the range's ends), so tuning changes speed, not output.
struct Tuning {
  // From this many tokens (2-9; 9: never) a 4-bit short pass of at most 8
  // tokens runs qmv_mma (simdgroup matrices) instead of qmv_n. At 2 tokens
  // qmv_n is as fast on an M1.
  int qmv_mma_min_rows = 3;
  // From this many tokens a pass's experts run grouped by expert (moe_sort,
  // moe_qmm) instead of one matrix-vector product per (token, slot) pair.
  int moe_grouped_min_tokens = 16;
  // From this many tokens Gated DeltaNet's rule runs in chunks of 8.
  int gdn_chunk_min_rows = 16;
  // From this many tokens attention runs on simdgroup matrices (attn_flash).
  int attn_mm_min_rows = 16;
  // Threadgroups per GPU core a decode step's attention aims at, and the
  // most key blocks it splits into. On an M1, 8 kv heads in 8 key blocks
  // attended 13-45% faster than in up to 64 blocks of at least 32 keys
  // (fewer threadgroups spend less on merging partials); 1-2 blocks starved
  // the GPU.
  int decode_groups_per_core = 8;
  int decode_max_blocks = 64;
  // The most key blocks a longer pass's per-row attention splits into.
  int prefill_max_blocks = 8;
  // Fewest keys per block of a latent-attention decode step (attn_flash with
  // head_rows; each block stages them 8 at a time for a tile's 32 heads).
  int latent_min_block_keys = 64;
  // Decode steps encoded ahead of the one being waited on.
  int inflight_steps = 2;
  // Maximum K-dimension splits for narrow decode GEMVs on high-core-count GPUs (1 disables Split-K).
  int qmv_split_k_max = 8;
  // Contiguous Metal prefill passes to submit together. Zero submits the whole prompt.
  int prefill_passes_per_buffer = 0;
  // Opt in to 8x8 Metal matrix attention for splits containing only packed pages.
  int paged_matrix_attention = 0;
  // Read packed channel codes a SIMD word at a time during single-row Metal decode.
  int paged_channel_words = 0;
  int paged_paired_heads = 0;
  // Reuse packed KV reads across two query heads in each causal prefill row.
  int paged_paired_prefill = 0;
  int paged_layer_major = 0;
  // Use tiled Metal prefill when every visible KV page still has its FP16 layout.
  int paged_flash_prefill = 1;
};

// Overrides the fields `json` (an object) names; refuses unknown fields and
// values out of range.
Tuning tuning_from_json(const Json& json, Tuning base = {});
std::string tuning_to_json(const Tuning& tuning);

struct LoadOptions {
  std::string backend = "auto";  // auto | cpu | metal
  int max_context = 4096;
  int prefill_chunk = 512;
  unsigned cpu_threads = 0;  // 0: hardware concurrency
  // auto (f16 on Metal, f32 on CPU), f16, f32, or the paging opt-ins
  // paged-f16, tq2_5 and tq3_5. Latent attention keeps f32.
  std::string kv_cache = "auto";
  std::string kv_backing_dir;  // Optional private scratch directory for full paged-f16 blocks.
  std::optional<size_t> kv_page_budget_bytes;
  std::optional<size_t> kv_private_row_budget_bytes;
  std::optional<size_t> kv_backing_budget_bytes;
  std::shared_ptr<ByteBudget> kv_backing_account;  // Optional service-wide scratch ceiling.
  std::string kv_page_layout = "standard";
  bool kv_center_keys = false;
  bool kv_orthogonal_sketch = false;
  bool kv_pack_512 = false;  // Experimental packed codec for 512-wide attention heads.
  std::optional<bool> prefill_f32_inputs;  // Explicit precision for dense Metal prefill projections.
  std::optional<int> kv_fp16_tail;  // Recent accepted tokens to keep in FP16 with TurboQuant.
  int kv_fp16_layers = 0;  // Keep KV owned by the first N decoder layers in FP16 in cold pages.
  // Only enable retention when all resets belong to the same local caller.
  bool reuse_paged_prefix = false;
  // A qwen3_5_mtp drafter directory: a multi-token prediction head split
  // from the checkpoint (DecoderWeights::mtp).
  std::string draft_model;
  // Independent sequences (each its own KV cache of max_context positions)
  // the model holds at once over one copy of the weights (Model::
  // select_sequence, Model::decode_batch). Backends that hold one refuse more.
  int max_sequences = 1;
  // Optional Plane B warm weight residency cap (enables MoE ExpertCache or dense rolling-layer SSD streaming).
  std::optional<size_t> max_resident_weight_bytes;
  int weight_prefetch_distance = 1;
  // Optional contiguous 4 KiB-aligned `LOKAHIPK` MoE expert-row pack path.
  // When empty, auto-detects `<model_dir>/lokahi_experts.pack` if present.
  std::string expert_pack_path;
  bool build_expert_pack = false;
  uint64_t ssd_reserve_bytes = 40ull * 1024ull * 1024ull * 1024ull;
  // Optional directory for persistent Metal binary archive caching across cold processes.
  std::string metal_cache_dir;
  // Skip scanning tokenizer.json for EOS when the caller loads Tokenizer directly.
  bool skip_tokenizer_eos_lookup = false;
  // Dispatch thresholds (Metal); the CPU reference backend ignores them.
  Tuning tuning;
};

struct ModelLoadStats {
  double total_seconds = 0.0;
  double checkpoint_open_seconds = 0.0;
  double metal_compile_seconds = 0.0;
  double weight_upload_seconds = 0.0;
  double kv_alloc_seconds = 0.0;
  double pso_warm_seconds = 0.0;
  size_t zero_copy_weight_bytes = 0;
  size_t copied_weight_bytes = 0;
  bool metal_binary_archive_hit = false;
  bool metal_metallib_hit = false;
};

// One sequence's step of a batched decode: feed `token` at that sequence's
// position and draw its next token with `sampling` as generation step `step`
// (the step that keys seeded sampling).
struct BatchStep {
  int sequence = 0;
  int32_t token = 0;
  SamplingParams sampling;
  int step = 0;
};

struct GenerationTiming {
  double prefill_seconds = 0.0;      // admitted prompt to first token available
  double decode_seconds = 0.0;       // first token available to last token available
  InferenceVector<double> token_times;   // host time each generated token became available
};

// Time and memory traffic per section of the forward pass (embedding, norms,
// projections, attention, ...), for attributing where a step's time goes.
// Bytes are the minimum traffic the section must move: weights it reads plus
// activations and KV it reads and writes.
struct ProfileSection {
  std::string name;
  double seconds = 0.0;
  int64_t calls = 0;
  double bytes = 0.0;
  bool bytes_complete = true;
};

class Profiler {
 public:
  // Give hybrid decoders separate KV attention and recurrent-state timings.
  bool separate_recurrence = false;
  bool separate_paged_attention = false;
  void add(const std::string& name, double seconds, std::optional<double> bytes);
  // Sections in the order they were first seen.
  const std::vector<ProfileSection>& sections() const { return sections_; }
  void clear() { sections_.clear(); }

 private:
  std::vector<ProfileSection> sections_;
};

// Rows that replace the scaled token embeddings at some prompt positions
// (image features, hidden_size wide) and [begin, end) position ranges, one
// per image. In models whose image blocks are bidirectional (Gemma 3's) a
// block's tokens also attend to each other's later positions during prefill.
// Positions are absolute.
//
// `grids` gives each block's (rows, columns), for models whose RoPE follows
// an image's layout (Qwen3.5's and Qwen3-VL's M-RoPE): the block's tokens
// fill the grid row by row. It is empty for every other model.
//
// `layer_rows[l]` (Qwen3-VL's deepstack), laid out like `rows`, is added to
// the hidden states at `positions` after decoder layer l.
struct PromptInjection {
  std::vector<int> positions;
  std::vector<float> rows;  // [positions.size(), hidden_size]
  std::vector<std::pair<int, int>> blocks;
  std::vector<std::pair<int, int>> grids;
  std::vector<std::vector<float>> layer_rows;
  // For a single Qwen2.5-VL video block, elapsed M-RoPE ticks per temporal patch.
  // The grid describes one patch's spatial extent.
  std::vector<int> video_time;
  bool empty() const { return positions.empty() && blocks.empty(); }
};

// How a decoder reads an injection.
struct InjectionRules {
  bool bidirectional_blocks = false;  // a block's tokens see each other, so no pass may split one
  bool mrope = false;                 // blocks carry grids, and RoPE positions follow them
  // M-RoPE: how far RoPE positions run ahead of the KV positions before this
  // prefill (images so far have moved them).
  int rope_offset = 0;
  int deepstack_layers = 0;  // the most layers that may take layer_rows (Qwen3-VL)
};

// A PromptInjection checked against a prefill of `n` tokens whose first sits
// at position `base`, indexed by offset into the prefill.
struct InjectionPlan {
  int base = 0;
  InferenceVector<int> row;       // [n] index into the injection's rows, or -1
  InferenceVector<int> last_key;  // [n] the last position each token attends to
  int reach = 0;              // the most any token looks ahead: max(last_key[t] - base - t)
  InferenceVector<std::pair<int, int>> blocks;  // bidirectional blocks only
  // M-RoPE: [n, 3] each token's (temporal, row, column) RoPE positions, and
  // the offset of the tokens after the prefill (text positions continue
  // past an image at its start plus max(rows, columns)).
  InferenceVector<int32_t> rope;
  int rope_offset = 0;

  bool empty() const { return row.empty(); }
  // Adjust a proposed pass to keep image blocks whole. At a block start
  // this may extend a soft cache-tier limit up to the validated chunk size.
  int pass_length(int start, int count) const;
};

// Release the consumed features and carry RoPE forward only as far as
// the prefill actually committed, including when a paged write throws.
struct PrefillInjectionScope {
  PromptInjection& active;
  InjectionPlan& plan;
  const int& position;
  int& rope_offset;
  ~PrefillInjectionScope();
};

// Fails closed unless every row and block lies inside the prefill, rows are
// `width` wide, blocks do not overlap, each bidirectional block fits a pass
// of `chunk` tokens, grids are given exactly when the rules use them, one
// per block, each covering its block, and layer rows match the rows, for no
// more layers than the rules allow.
InjectionPlan plan_injection(const PromptInjection& injection, int base, int n, int width, int chunk,
                             const InjectionRules& rules);

class Model {
 public:
  virtual ~Model() = default;

  virtual const char* backend() const = 0;
  virtual const char* architecture() const = 0;
  virtual int vocab_size() const = 0;
  virtual int max_context() const = 0;
  virtual int position() const = 0;
  // Tokens restored at the start of this sequence after its last reset.
  int reused_prefix_tokens() const { return reused_prefix_tokens_; }
  // Pages with quantized keys when the last prompt query ran, before
  // committing that pass or decoding any answer tokens.
  size_t last_prefill_packed_pages() const { return last_prefill_packed_pages_; }
  virtual size_t weight_bytes() const = 0;
  virtual size_t resident_weight_bytes() const { return weight_bytes(); }
  virtual ModelLoadStats load_stats() const { return load_stats_; }
  void set_load_timing(double checkpoint_open_seconds, double total_seconds) {
    load_stats_.checkpoint_open_seconds = checkpoint_open_seconds;
    load_stats_.total_seconds = total_seconds;
  }
  virtual std::optional<WeightStreamStats> weight_stream_stats() const { return std::nullopt; }
  // Dynamic between-step MoE ExpertCache resizing (returns true if resized cleanly).
  virtual bool resize_expert_cache(size_t /*target_slots*/) { return false; }
  virtual size_t expert_cache_slots() const { return 0; }
  virtual size_t pinned_backbone_weight_bytes() const { return resident_weight_bytes(); }
  virtual size_t expert_row_weight_bytes() const { return 0; }
  virtual size_t min_expert_cache_slots() const { return 0; }
  virtual size_t max_expert_cache_slots() const { return 0; }
  // The KV cache's storage mode.
  virtual const char* kv_cache() const { return "f32"; }
  // Single-row and multi-row packed matrix dispatches over this model instance.
  virtual std::pair<size_t, size_t> paged_matrix_dispatches() const { return {}; }
  virtual size_t paged_flash_dispatches() const { return 0; }
  virtual size_t paged_channel_word_dispatches() const { return 0; }
  virtual size_t paged_paired_head_dispatches() const { return 0; }
  // Number of attention calls encoded for visible, value-corrected Metal pages.
  // Monotonic across sequences; compare around a single serialized prefill.
  virtual size_t corrected_metal_attention_calls() const { return 0; }
  virtual void set_kv_budget(KvBudgetResource resource, size_t bytes);
  virtual std::optional<KvPageMemory> paged_kv_memory() const { return std::nullopt; }
  // What runs the model ("cpu", or the GPU such as "Apple M1, 8-core GPU"),
  // so results from different Macs carry their hardware.
  virtual std::string device() const { return "cpu"; }
  virtual const std::vector<int32_t>& eos_token_ids() const = 0;
  virtual void add_eos_token_id(int32_t) {}

  virtual void reset() = 0;

  // Sequences. A backend may hold several independent contexts (KV caches,
  // positions) over one copy of the weights; select_sequence makes every
  // single-sequence call (reset, prefill, decode, verify, generate, ...) act
  // on that one. decode_batch then advances several sequences by one token
  // and returns each next token. Contiguous Metal fuses the forward pass.
  // Paged Metal forwards one lane at a time. batch_logits holds one row per step in
  // order, until the next call.
  virtual int max_sequences() const { return 1; }
  virtual void select_sequence(int sequence);
  // Explicit operations on the selected request. A parked request must finish
  // restoring before its next model step. Other request slots can keep running.
  virtual size_t spill_cold_prefix(std::shared_ptr<const KvSpillStore> store);
  virtual bool try_prefetch_spilled_prefix();
  virtual void restore_spilled_prefix();
  // Internal sealed-page benchmark hooks. The checkpoint driver verifies
  // artifact, execution options and prompt identity before calling load.
  virtual SealedTextPrefix sealed_text_prefix() const;
  virtual void load_text_prefix(size_t tokens, std::span<const std::string> pages,
                                std::span<const std::string> recurrent, const KvSpillStore& store);
  // Multi-turn conversation state export/restore (paged KV + optional Gated DeltaNet banks).
  virtual bool supports_conversation_snapshot() const { return false; }
  virtual bool is_hybrid_recurrent() const { return false; }
  virtual std::vector<std::byte> export_conversation_state() const;
  virtual int restore_conversation_state(std::span<const int32_t> max_prefix, std::span<const std::byte> blob);
  virtual int sequence() const { return 0; }
  virtual std::vector<int32_t> decode_batch(const std::vector<BatchStep>& steps);
  virtual const float* batch_logits() const { return nullptr; }

  // While set, the backend times every section of each forward pass into
  // `profiler` (nullptr turns it off). Profiling serializes GPU work per
  // section, so it measures attribution, not the fast path's wall time.
  void set_profiler(Profiler* profiler) { profiler_ = profiler; }
  // Absolute token position after each finished prefill pass or Metal command buffer.
  void set_prefill_observer(std::function<void(int)> observer) { prefill_observer_ = std::move(observer); }

  // Append `n` tokens at the current position. Returns the logits of the last
  // token; the pointer stays valid until the next call. Input validation
  // precedes accepting a pending draft or consuming a pending image.
  virtual const float* prefill(const int32_t* tokens, int n) = 0;

  // Applies `injection` to the next prefill (also the one generate starts
  // with), whose tokens must cover all of it; reset drops it. Backends that
  // cannot take one fail closed here.
  void inject(PromptInjection injection);
  virtual const float* decode(int32_t token) = 0;

  // Speculative decoding. verify appends n tokens at the current position, as
  // prefill does, and returns every row's logits ([n, vocab_size]); accept
  // then keeps the first `kept` (1 to n) of them and rolls the rest back,
  // recurrent states included. Backends that cannot roll back say so here,
  // and generate decodes one token at a time instead.
  virtual bool can_verify() const { return false; }
  // Largest verify pass up to requested rows at the current position. A
  // packed page must change precision at the same position as greedy decode.
  virtual int verify_limit(int requested) const { return requested; }
  virtual const float* verify(const int32_t* tokens, int n);
  virtual void accept(int kept);
  // About what one more verified token adds to a pass, in decode steps; the
  // adaptive draft policy weighs drafts against it (DraftBudget).
  virtual double verify_token_cost() const { return 0.25; }

  // Multi-token prediction (Qwen3.5's MTP head). While the head follows the
  // model, which must start from an empty context, every pass also writes
  // the head's rows; mtp_draft then drafts up to `count` greedy tokens after
  // `token`, the last token generated (not yet fed), and appends each
  // draft's [vocab] logits to `logits` when given. Greedy generation with an
  // MTP drafter arranges the following itself.
  virtual bool has_mtp() const { return false; }
  virtual void follow_mtp(bool on);
  virtual std::vector<int32_t> mtp_draft(int32_t token, int count, std::vector<float>* logits = nullptr);

  // Greedy generation drafts up to options.max_draft tokens per verify pass,
  // fewer under the adaptive policy (speculation.h); other sampling decodes
  // one token at a time.
  void set_speculation(SpeculationOptions options) { speculation_ = std::move(options); }
  const SpeculationStats& speculation_stats() const { return speculation_stats_; }

  // Called with each generated token as it becomes available on the host;
  // returning false stops generation after that token.
  using TokenCallback = std::function<bool(int32_t)>;

  // Generates up to max_new tokens with `sampling` (sampling.h); generated
  // token i is drawn with step i. Backends may keep tokens on the device and
  // pipeline steps; the default runs prefill + decode and samples on the host.
  // first_logits optionally receives the unfiltered vocabulary scores used
  // for the first draw, before a decode step can reuse the output buffer.
  virtual std::vector<int32_t> generate(const std::vector<int32_t>& prompt, int max_new,
                                        const SamplingParams& sampling, bool stop_at_eos,
                                        GenerationTiming* timing, const TokenCallback& on_token = {},
                                        std::vector<float>* first_logits = nullptr);

  std::vector<int32_t> generate_greedy(const std::vector<int32_t>& prompt, int max_new, bool stop_at_eos,
                                       GenerationTiming* timing, const TokenCallback& on_token = {}) {
    return generate(prompt, max_new, SamplingParams{}, stop_at_eos, timing, on_token);
  }

 protected:
  virtual bool accepts_injection() const { return false; }
  void validate_tokens(const int32_t* tokens, int n) const;

  // The speculative loop behind generate, for greedy sampling.
  std::vector<int32_t> generate_speculative(const std::vector<int32_t>& prompt, int max_new,
                                            const SamplingParams& sampling, bool stop_at_eos,
                                            GenerationTiming* timing, const TokenCallback& on_token,
                                            std::vector<float>* first_logits);

  Profiler* profiler_ = nullptr;
  std::function<void(int)> prefill_observer_;
  int reused_prefix_tokens_ = 0;
  size_t last_prefill_packed_pages_ = 0;
  PromptInjection injection_;  // pending for the next prefill
  SpeculationOptions speculation_;
  SpeculationStats speculation_stats_;
  ModelLoadStats load_stats_;
};

int32_t argmax(const float* values, int count);

std::unique_ptr<Model> load_model(const std::string& directory, const LoadOptions& options);

}  // namespace lokahi
