#include "model.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "common.h"
#include "decoder.h"
#include "json.h"

#if defined(LOKAHI_WITH_METAL)
#include "metal/metal_decoder.h"
#endif

namespace lokahi {

namespace {

// Each tunable field with its name and inclusive range.
struct TuningField {
  const char* name;
  int Tuning::*field;
  int lo, hi;
};

constexpr TuningField kTuningFields[] = {
    {"qmv_mma_min_rows", &Tuning::qmv_mma_min_rows, 2, 9},
    {"moe_grouped_min_tokens", &Tuning::moe_grouped_min_tokens, 2, 1 << 16},
    {"gdn_chunk_min_rows", &Tuning::gdn_chunk_min_rows, 2, 1 << 16},
    {"attn_mm_min_rows", &Tuning::attn_mm_min_rows, 2, 1 << 16},
    {"decode_groups_per_core", &Tuning::decode_groups_per_core, 1, 64},
    {"decode_max_blocks", &Tuning::decode_max_blocks, 1, 256},
    {"prefill_max_blocks", &Tuning::prefill_max_blocks, 1, 64},
    {"latent_min_block_keys", &Tuning::latent_min_block_keys, 8, 4096},
    {"inflight_steps", &Tuning::inflight_steps, 1, 8},
    {"qmv_split_k_max", &Tuning::qmv_split_k_max, 1, 8},
    {"paged_matrix_attention", &Tuning::paged_matrix_attention, 0, 1},
    {"paged_channel_words", &Tuning::paged_channel_words, 0, 1},
    {"paged_paired_heads", &Tuning::paged_paired_heads, 0, 1},
    {"paged_paired_prefill", &Tuning::paged_paired_prefill, 0, 1},
    {"paged_layer_major", &Tuning::paged_layer_major, 0, 1},
    {"paged_flash_prefill", &Tuning::paged_flash_prefill, 0, 1},
    {"prefill_passes_per_buffer", &Tuning::prefill_passes_per_buffer, 0, std::numeric_limits<int>::max()},
};

}  // namespace

Tuning tuning_from_json(const Json& json, Tuning base) {
  LK_CHECK(json.is_object(), "tuning must be an object");
  for (const auto& [key, value] : json.as_object()) {
    const TuningField* found = nullptr;
    for (const TuningField& f : kTuningFields) {
      if (key == f.name) found = &f;
    }
    LK_CHECK(found != nullptr, "tuning: unknown field " + key);
    LK_CHECK(value.is_number() && std::floor(value.as_number()) == value.as_number(),
             "tuning: " + key + " must be an integer");
    const double v = value.as_number();
    LK_CHECK(v >= found->lo && v <= found->hi, "tuning: " + key + " must be in [" + std::to_string(found->lo) + ", " +
                                                    std::to_string(found->hi) + "]");
    base.*(found->field) = static_cast<int>(v);
  }
  return base;
}

std::string tuning_to_json(const Tuning& tuning) {
  std::string out = "{";
  for (const TuningField& f : kTuningFields) {
    out += (out.size() > 1 ? ",\"" : "\"") + std::string(f.name) + "\":" + std::to_string(tuning.*(f.field));
  }
  return out + "}";
}

void Profiler::add(const std::string& name, double seconds, std::optional<double> bytes) {
  for (ProfileSection& section : sections_) {
    if (section.name == name) {
      section.seconds += seconds;
      section.calls += 1;
      section.bytes += bytes.value_or(0.0);
      section.bytes_complete &= bytes.has_value();
      return;
    }
  }
  sections_.push_back({name, seconds, 1, bytes.value_or(0.0), bytes.has_value()});
}

int InjectionPlan::pass_length(int start, int count) const {
  for (const auto& [begin, end] : blocks) {
    const int b = begin - base;
    if (b >= start && b < start + count && end - base > start + count) {
      // Each block fits the configured chunk. When a cache tier transition
      // would split this block, publish the newly cold pages after the block.
      if (b == start) return end - base - start;
      count = b - start;
    }
  }
  return count;
}

PrefillInjectionScope::~PrefillInjectionScope() {
  if (position > plan.base && !plan.rope.empty()) {
    const size_t tokens = static_cast<size_t>(position - plan.base);
    if (tokens == plan.rope.size() / 3) {
      rope_offset = plan.rope_offset;
    } else {
      // A failed pass can leave earlier passes published, even mid-clip.
      // The next text token follows the greatest committed axis position.
      const auto end = plan.rope.begin() + 3 * tokens;
      rope_offset = *std::max_element(plan.rope.begin(), end) - position + 1;
    }
  }
  active = {};
  plan = {};
}

InjectionPlan plan_injection(const PromptInjection& injection, int base, int n, int width, int chunk,
                             const InjectionRules& rules) {
  InjectionPlan plan;
  plan.base = base;
  plan.rope_offset = rules.rope_offset;
  const bool timed_clip = !injection.video_time.empty();
  if (timed_clip) {
    LK_CHECK(rules.mrope && !rules.bidirectional_blocks && injection.blocks.size() == 1,
             "a timed video needs one causal M-RoPE block");
    LK_CHECK(injection.video_time.front() == 0 &&
                 std::is_sorted(injection.video_time.begin(), injection.video_time.end()),
             "video positions must begin at zero and follow time order");
  }
  LK_CHECK(injection.rows.size() == injection.positions.size() * static_cast<size_t>(width),
           "injected rows must be hidden_size wide");
  LK_CHECK(rules.mrope || injection.grids.empty(), "this model's positions do not follow image grids");
  LK_CHECK(static_cast<int>(injection.layer_rows.size()) <= rules.deepstack_layers,
           "this model takes deepstack rows for at most " + std::to_string(rules.deepstack_layers) + " layers, not " +
               std::to_string(injection.layer_rows.size()));
  for (const std::vector<float>& layer : injection.layer_rows) {
    LK_CHECK(layer.size() == injection.rows.size(), "each layer's deepstack rows must match the injected rows");
  }
  LK_CHECK(!rules.mrope || injection.grids.size() == injection.blocks.size(),
           "this model's positions follow each image's grid: give one grid per image block");
  if (injection.empty()) return plan;
  plan.row.assign(static_cast<size_t>(n), -1);
  plan.last_key.resize(static_cast<size_t>(n));
  for (int t = 0; t < n; ++t) plan.last_key[static_cast<size_t>(t)] = base + t;
  for (size_t i = 0; i < injection.positions.size(); ++i) {
    const int pos = injection.positions[i];
    LK_CHECK(pos >= base && pos < base + n, "image features must fall inside the prefill");
    const int rel = pos - base;
    LK_CHECK(plan.row[static_cast<size_t>(rel)] < 0, "an image position is given twice");
    plan.row[static_cast<size_t>(rel)] = static_cast<int>(i);
  }
  InferenceVector<int> block_of(static_cast<size_t>(n), -1);
  for (size_t b = 0; b < injection.blocks.size(); ++b) {
    const auto [begin, end] = injection.blocks[b];
    LK_CHECK(begin >= base && begin < end && end <= base + n, "image blocks must fall inside the prefill");
    for (int pos = begin; pos < end; ++pos) {
      LK_CHECK(block_of[static_cast<size_t>(pos - base)] < 0, "image blocks overlap");
      block_of[static_cast<size_t>(pos - base)] = static_cast<int>(b);
    }
    if (rules.mrope) {
      const auto [rows, cols] = injection.grids[b];
      const auto tubes = timed_clip ? injection.video_time.size() : 1;
      LK_CHECK(rows > 0 && cols > 0 && (end - begin) % tubes == 0 &&
                   static_cast<uint64_t>(rows) * cols == (end - begin) / tubes,
               "an image's grid must cover its block's " + std::to_string(end - begin) + " tokens");
    }
    if (!rules.bidirectional_blocks) continue;
    LK_CHECK(end - begin <= chunk, "an image's " + std::to_string(end - begin) +
                                       " tokens do not fit one prefill chunk of " + std::to_string(chunk));
    for (int pos = begin; pos < end; ++pos) plan.last_key[static_cast<size_t>(pos - base)] = end - 1;
    plan.reach = std::max(plan.reach, end - 1 - begin);
    plan.blocks.emplace_back(begin, end);
  }
  if (rules.mrope) {
    plan.rope.resize(static_cast<size_t>(n) * 3);
    int offset = rules.rope_offset;
    int last_temporal = 0;
    for (int t = 0; t < n;) {
      int32_t* out = plan.rope.data() + static_cast<size_t>(t) * 3;
      const int b = block_of[static_cast<size_t>(t)];
      if (b < 0) {
        LK_CHECK(plan.row[static_cast<size_t>(t)] < 0, "this model's image features must lie in image blocks");
        out[0] = out[1] = out[2] = base + t + offset;
        ++t;
        continue;
      }
      // An image starting at s takes (s, s + row, s + column) over its grid.
      const auto [rows, cols] = injection.grids[static_cast<size_t>(b)];
      const int start = base + t + offset;
      const int spatial = rows * cols;
      const int count = injection.blocks[b].second - injection.blocks[b].first;
      if (timed_clip) {
        LK_CHECK(int64_t{start} + injection.video_time.back() < std::numeric_limits<int>::max(),
                 "video temporal position exceeds integer range");
        last_temporal = start + injection.video_time.back();
      }
      for (int j = 0; j < count; ++j, ++t) {
        int32_t* at = plan.rope.data() + static_cast<size_t>(t) * 3;
        at[0] = timed_clip ? start + injection.video_time[j / spatial] : start;
        at[1] = start + (j % spatial) / cols;
        at[2] = start + j % cols;
      }
      offset += std::max(rows, cols) - count;
    }
    // Transformers' Qwen2.5-VL prompt text advances by the spatial extent.
    // The first generated token follows the maximum of all three axes.
    plan.rope_offset = timed_clip ? std::max(offset, last_temporal + 1 - (base + n)) : offset;
  }
  return plan;
}

void Model::validate_tokens(const int32_t* tokens, int n) const {
  LK_CHECK(n > 0 && tokens, "expected a nonempty token sequence");
  LK_CHECK(n <= max_context() - position(), "context length exceeded");
  const int vocab = vocab_size();
  for (int i = 0; i < n; ++i) LK_CHECK(tokens[i] >= 0 && tokens[i] < vocab, "token id out of range");
}

void Model::set_kv_budget(KvBudgetResource, size_t) { fail("KV budgets require a paged cache"); }

void Model::inject(PromptInjection injection) {
  LK_CHECK(accepts_injection(), std::string(architecture()) + " with " + kv_cache() +
                                    " on " + backend() + " does not take image features");
  injection_ = std::move(injection);
}

int32_t argmax(const float* values, int count) {
  int32_t best = 0;
  for (int i = 1; i < count; ++i) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}

const float* Model::verify(const int32_t*, int) {
  throw Error(std::string(backend()) + ": speculative decoding is not supported on this backend");
}

void Model::accept(int) {
  throw Error(std::string(backend()) + ": speculative decoding is not supported on this backend");
}

void Model::follow_mtp(bool on) {
  LK_CHECK(!on, std::string(backend()) + ": multi-token prediction is not supported on this backend");
}

void Model::select_sequence(int sequence) {
  LK_CHECK(sequence == 0, std::string(backend()) + ": this backend holds one sequence");
}

size_t Model::spill_cold_prefix(std::shared_ptr<const KvSpillStore>) {
  throw Error(std::string(backend()) + ": prefix spill is unavailable");
}

bool Model::try_prefetch_spilled_prefix() {
  return false;
}

void Model::restore_spilled_prefix() {
  throw Error(std::string(backend()) + ": prefix restore is unavailable");
}

SealedTextPrefix Model::sealed_text_prefix() const {
  throw Error(std::string(backend()) + ": text KV checkpoints are unavailable");
}

void Model::load_text_prefix(size_t, std::span<const std::string>, std::span<const std::string>, const KvSpillStore&) {
  throw Error(std::string(backend()) + ": text KV checkpoints are unavailable");
}

std::vector<std::byte> Model::export_conversation_state() const {
  throw Error(std::string(backend()) + ": conversation snapshots are unavailable");
}

int Model::restore_conversation_state(std::span<const int32_t>, std::span<const std::byte>) {
  throw Error(std::string(backend()) + ": conversation snapshots are unavailable");
}

std::vector<int32_t> Model::decode_batch(const std::vector<BatchStep>&) {
  throw Error(std::string(backend()) + ": batched decoding is not supported on this backend");
}

std::vector<int32_t> Model::mtp_draft(int32_t, int, std::vector<float>*) {
  throw Error(std::string(backend()) + ": multi-token prediction is not supported on this backend");
}

std::vector<int32_t> Model::generate(const std::vector<int32_t>& prompt, int max_new,
                                     const SamplingParams& sampling, bool stop_at_eos, GenerationTiming* timing,
                                     const TokenCallback& on_token, std::vector<float>* first_logits) {
  std::vector<int32_t> out;
  if (first_logits) first_logits->clear();
  if (max_new <= 0) return out;
  validate_sampling(sampling);
  speculation_stats_ = {};
  if (speculation_.max_draft > 0 && sampling.greedy() && can_verify()) {
    return generate_speculative(prompt, max_new, sampling, stop_at_eos, timing, on_token, first_logits);
  }
  if (inference_budget()) out.reserve(static_cast<size_t>(max_new));
  const auto& eos = eos_token_ids();
  auto pick = [&](const float* logits) {
    return sample_token(logits, vocab_size(), sampling, static_cast<int>(out.size()));
  };
  const double start = now_seconds();
  const float* prompt_logits = prefill(prompt.data(), static_cast<int>(prompt.size()));
  if (first_logits) first_logits->assign(prompt_logits, prompt_logits + vocab_size());
  int32_t token = pick(prompt_logits);
  const double first = now_seconds();
  out.push_back(token);
  if (timing) {
    timing->prefill_seconds = first - start;
    timing->token_times = {first};
  }
  bool keep_going = !on_token || on_token(token);
  while (keep_going && static_cast<int>(out.size()) < max_new) {
    if (stop_at_eos && std::find(eos.begin(), eos.end(), token) != eos.end()) break;
    token = pick(decode(token));
    out.push_back(token);
    if (timing) timing->token_times.push_back(now_seconds());
    keep_going = !on_token || on_token(token);
  }
  if (timing) timing->decode_seconds = timing->token_times.back() - first;
  return out;
}

std::vector<int32_t> Model::generate_speculative(const std::vector<int32_t>& prompt, int max_new,
                                                 const SamplingParams& sampling, bool stop_at_eos,
                                                 GenerationTiming* timing, const TokenCallback& on_token, std::vector<float>* first_logits) {
  std::vector<int32_t> out;
  const auto& eos = eos_token_ids();
  const int vocab = vocab_size();
  auto pick = [&](const float* logits) { return sample_token(logits, vocab, sampling, static_cast<int>(out.size())); };
  PromptLookupDrafter drafter(speculation_.reference);
  const bool lookup = speculation_.drafter != Drafter::Mtp;
  const bool mtp = speculation_.drafter != Drafter::Lookup;
  const bool adaptive = speculation_.policy == DraftPolicy::Adaptive;
  DraftBudget budget(verify_token_cost());
  if (mtp) follow_mtp(true);
  std::vector<int32_t> context = prompt;
  bool keep_going = true;
  // Emits one generated token; false once generation must stop after it.
  auto emit = [&](int32_t token) {
    out.push_back(token);
    context.push_back(token);
    if (timing) timing->token_times.push_back(now_seconds());
    keep_going = !on_token || on_token(token);
    const bool stop = stop_at_eos && std::find(eos.begin(), eos.end(), token) != eos.end();
    return keep_going && !stop && static_cast<int>(out.size()) < max_new;
  };
  const double start = now_seconds();
  if (timing) timing->token_times.clear();
  const float* prompt_logits = prefill(prompt.data(), static_cast<int>(prompt.size()));
  if (first_logits) first_logits->assign(prompt_logits, prompt_logits + vocab_size());
  int32_t token = pick(prompt_logits);
  const double first = now_seconds();
  bool more = emit(token);
  if (timing) {
    timing->prefill_seconds = first - start;
    timing->token_times = {first};
  }
  while (more) {
    // A pass yields up to one token beyond its drafts, so it drafts at most
    // the tokens still wanted minus one.
    const int requested = std::min(speculation_.max_draft, max_new - static_cast<int>(out.size()) - 1);
    const int room = verify_limit(requested + 1) - 1;
    // Lookup's draft when it finds one, else the MTP head's; the adaptive
    // policy shortens either to what its acceptance makes worthwhile.
    int matched = 0;
    std::vector<int32_t> draft = lookup ? drafter.propose(context, room, &matched) : std::vector<int32_t>{};
    DraftBudget::Source source = DraftBudget::lookup_source(matched);
    if (adaptive && !draft.empty()) {
      const int keep = budget.length(source, static_cast<int>(draft.size()));
      drafter.shorten(static_cast<int>(draft.size()) - keep);
      draft.resize(static_cast<size_t>(keep));
    }
    if (draft.empty() && mtp && room > 0) {
      const int count = adaptive ? budget.length(DraftBudget::kMtp, room) : room;
      if (count > 0) draft = mtp_draft(token, count);
      source = DraftBudget::kMtp;
    }
    if (draft.empty()) {
      token = pick(decode(token));
      more = emit(token);
      continue;
    }
    std::vector<int32_t> inputs = {token};
    inputs.insert(inputs.end(), draft.begin(), draft.end());
    const float* logits = verify(inputs.data(), static_cast<int>(inputs.size()));
    ++speculation_stats_.passes;
    speculation_stats_.drafted += static_cast<int>(draft.size());
    // Row i's greedy choice follows inputs[i]; while it equals the next
    // draft, that draft's keys and values (and states) stand.
    int kept = 1;
    for (size_t i = 0; i < inputs.size(); ++i) {
      token = pick(logits + i * static_cast<size_t>(vocab));
      more = emit(token);
      if (!more || i == draft.size() || token != draft[i]) break;
      ++kept;
      ++speculation_stats_.accepted;
    }
    accept(kept);
    if (adaptive) budget.update(source, static_cast<int>(draft.size()), kept - 1);
  }
  if (timing) timing->decode_seconds = timing->token_times.back() - first;
  return out;
}

std::unique_ptr<Model> load_model(const std::string& directory, const LoadOptions& options) {
  const double t0 = now_seconds();
  std::shared_ptr<DecoderWeights> weights;
  if (options.max_resident_weight_bytes.has_value()) {
    // Demand-paged checkpoint inspection only; the backend pins <= max_resident_weight_bytes
    // against inference_budget() and unmaps the file mappings immediately after setup.
    const InferenceBudgetScope uncharged(nullptr);
    weights = DecoderWeights::load(directory, options.draft_model, options.skip_tokenizer_eos_lookup);
  } else {
    weights = DecoderWeights::load(directory, options.draft_model, options.skip_tokenizer_eos_lookup);
  }
  const double t_ckpt = now_seconds();
  std::string backend = options.backend;
  if (backend == "auto" && uses_paged_kv(options.kv_cache)) backend = "cpu";
  std::unique_ptr<Model> out;
#if defined(LOKAHI_WITH_METAL)
  // Metal reads MXFP4 only for experts so far.
  if (backend == "auto") {
    const bool metal = !weights->dense_mxfp4();
    backend = metal && metal_available() ? "metal" : "cpu";
  }
  if (backend == "metal") out = make_decoder_metal(std::move(weights), options);
#else
  if (backend == "auto") backend = "cpu";
  LK_CHECK(backend != "metal", "this build has no Metal backend");
#endif
  if (!out) {
    LK_CHECK(backend == "cpu", "unknown backend '" + backend + "'");
    out = make_decoder_cpu(std::move(weights), options);
  }
  const double t_done = now_seconds();
  out->set_load_timing(t_ckpt - t0, t_done - t0);
  return out;
}

}  // namespace lokahi
