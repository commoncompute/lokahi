// Matched KV decode after a fixed prefill. Each mode consumes the same continuation.
#import <Foundation/Foundation.h>
#import <os/signpost.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <vector>

#include "common.h"
#include "decoder.h"
#include "model.h"
#if defined(LOKAHI_WITH_METAL)
#include "metal/metal_decoder.h"
#endif
#include "paged_memory_report.h"
#include "profile_report.h"

namespace {

constexpr int kWarmups = 3;
constexpr int kWarmupSteps = 4;
constexpr int kPairs = 10;
constexpr int kDecodeSteps = 8;
constexpr int kContinuation = kWarmups * kWarmupSteps + kPairs * kDecodeSteps;
constexpr int kPrefillBatch = 2048;
constexpr int kPrefillChunk = 512;
constexpr uintmax_t kReserve = 40ull * 1024 * 1024 * 1024;
constexpr size_t kModeCount = 2;

using lokahi::now_seconds;

void guard() {
  if (std::filesystem::space(std::filesystem::current_path()).available < kReserve)
    throw std::runtime_error("below the 40 GiB SSD reserve");
  if ([[NSProcessInfo processInfo] thermalState] >= NSProcessInfoThermalStateSerious)
    throw std::runtime_error("Mac thermal state reached serious");
}

int integer(std::string_view value) {
  int parsed = 0;
  const auto end = value.data() + value.size();
  const auto result = std::from_chars(value.data(), end, parsed);
  if (result.ec != std::errc{} || result.ptr != end) throw std::runtime_error("invalid integer argument");
  return parsed;
}

std::vector<int32_t> workload(const std::string& path, int total) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open token file");
  std::vector<int32_t> ids;
  for (int32_t id; static_cast<int>(ids.size()) < total;) {
    if (!(input >> id) || id < 0) throw std::runtime_error("missing or invalid workload token");
    ids.push_back(id);
  }
  return ids;
}

size_t selected(const float* logits, size_t vocab) {
  return static_cast<size_t>(std::max_element(logits, logits + vocab) - logits);
}

struct Top1Disagreement {
  int input_position;
  size_t f16_id, packed_id;
  double f16_gap, packed_gap;
};

void measure(const std::string& model_dir, const std::string& tokens, int prefill, int replica,
             const std::string& backend, const std::string& packed, bool profile_next, bool prefill_f32_inputs,
             bool paged_matrix, bool orthogonal_sketch, bool packed_stages, const std::string& layout,
             bool channel_words, bool layer_major, bool paired_heads, bool share_weights) {
  guard();
  if (prefill < 1 || prefill > std::numeric_limits<int>::max() - kContinuation - profile_next ||
      (replica != 0 && replica != 1))
    throw std::runtime_error("expected a positive prefill and replica 0 or 1");
  if (backend != "metal" && backend != "cpu") throw std::runtime_error("expected metal or cpu");
  if (share_weights && backend != "metal") throw std::runtime_error("--share-weights requires Metal");
  if (packed_stages && (!profile_next || backend != "metal"))
    throw std::runtime_error("--packed-stages requires --profile-next and the Metal backend");
  if (paged_matrix && backend != "metal") throw std::runtime_error("paged matrix attention requires Metal");
  if (paired_heads && backend != "metal")
    throw std::runtime_error("paired heads require Metal");
  if (prefill_f32_inputs && backend != "metal") throw std::runtime_error("FP32 prefill inputs require Metal");
  if (prefill_f32_inputs &&
      lokahi::DecoderConfig::from_json(lokahi::Json::parse(lokahi::read_text_file(model_dir + "/config.json"))).num_experts)
    throw std::runtime_error("FP32 prefill inputs require a dense checkpoint");
  if (packed != "tq2_5" && packed != "tq3_5") throw std::runtime_error("expected tq2_5 or tq3_5");
  const bool channel_keys = layout != "standard";
  if (channel_words && (backend != "metal" || !channel_keys))
    throw std::runtime_error("--channel-words requires Metal and a channel-key page layout");
  if (channel_keys && layout != "channel-keys" && layout != "channel-keys-corrected-values")
    throw std::runtime_error("unknown packed page layout: " + layout);
  if (channel_keys && (paged_matrix || orthogonal_sketch))
    throw std::runtime_error("channel keys require scalar attention and per-channel bounds");
  const std::array<std::string, kModeCount> modes{"f16", packed};
  const int capacity = prefill + kContinuation + profile_next;
  const auto ids = workload(tokens, capacity);
  std::cout << "{\"type\":\"protocol\",\"backend\":\"" << backend << "\",\"replica\":" << replica
            << ",\"packed_mode\":\"" << packed << "\",\"prefill_tokens\":" << prefill << ",\"warmup_blocks\":" << kWarmups << ",\"blocks\":" << kPairs
            << ",\"steps_per_block\":" << kDecodeSteps << ",\"center_packed_keys\":" << (channel_keys ? "false" : "true")
            << (channel_keys ? ",\"kv_page_layout\":\"" + layout + "\"" : "")
            << (paged_matrix ? ",\"paged_matrix_attention\":true" : "")
            << (layer_major ? R"(,"paged_layer_major":true)" : "")
            << (share_weights ? R"(,"shared_metal_weights":true)" : "")
            << (paired_heads ? R"(,"paged_paired_heads":true)" : "")
            << (channel_words ? ",\"paged_channel_words\":true" : "")
            << (orthogonal_sketch ? ",\"kv_orthogonal_sketch\":true" : "")
            << (profile_next ? ",\"profile_next\":true" : "")
            << (prefill_f32_inputs ? ",\"prefill_f32_inputs\":true" : "") << "}\n" << std::flush;
  std::array<std::unique_ptr<lokahi::Model>, kModeCount> models;
  std::array<size_t, kModeCount> order{0, 1};
  if (replica % 2) std::reverse(order.begin(), order.end());
  auto options_for = [&](size_t m) {
    lokahi::LoadOptions options;
    options.backend = backend;
    if (backend == "cpu") options.cpu_threads = 1;
    options.kv_cache = modes[m];
    options.kv_center_keys = m != 0 && !channel_keys;
    if (m != 0) options.kv_page_layout = layout;
    options.kv_orthogonal_sketch = m != 0 && orthogonal_sketch;
    options.tuning.paged_matrix_attention = m != 0 && paged_matrix;
    options.tuning.paged_layer_major = m != 0 && layer_major;
    options.tuning.paged_paired_heads = m != 0 && paired_heads;
    options.tuning.paged_channel_words = m != 0 && channel_words;
    options.max_context = capacity;
    options.prefill_chunk = kPrefillChunk;
    options.prefill_f32_inputs = prefill_f32_inputs;
    return options;
  };
  size_t shared_weight_bytes = 0;
#if defined(LOKAHI_WITH_METAL)
  if (share_weights) {
    auto weights = lokahi::DecoderWeights::load(model_dir);
    auto pair = lokahi::make_matched_metal_decoders(weights, {options_for(order[0]), options_for(order[1])},
                                                    shared_weight_bytes);
    for (size_t i = 0; i < order.size(); ++i) models[order[i]] = std::move(pair[i]);
  }
#endif
  for (size_t m : order) {
    guard();
    if (!models[m]) models[m] = lokahi::load_model(model_dir, options_for(m));
    auto& model = *models[m];
    if (std::string(model.backend()) != backend || std::string(model.kv_cache()) != modes[m])
      throw std::runtime_error("requested backend or cache was not selected");
    double seconds = 0.0;
    for (int pos = 0; pos < prefill;) {
      guard();
      const int count = std::min(prefill - pos, kPrefillBatch);
      const double start = now_seconds();
      (void)model.prefill(ids.data() + pos, count);
      seconds += now_seconds() - start;
      pos += count;
      std::cerr << modes[m] << " prefill " << pos << '/' << prefill << " in " << seconds << " s\n";
    }
    std::cout << "{\"type\":\"prefill\",\"mode\":\"" << modes[m] << "\",\"tokens\":" << prefill
              << ",\"seconds\":" << seconds << ",\"weight_bytes\":" << model.weight_bytes()
              << ",\"vocab\":" << model.vocab_size() << lokahi::paged_memory_field(model) << "}\n" << std::flush;
  }

  const int vocab = models[0]->vocab_size();
  const os_log_t intervals = os_log_create("com.commoncompute.lokahi", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
  int pos = prefill;
  size_t matrix_before_timing = 0;
  size_t words_before_timing = 0;
  size_t pairs_before_timing = 0;
  for (int pair = -kWarmups; pair < kPairs; ++pair) {
    guard();
    if (pair == 0) {
      matrix_before_timing = models[1]->paged_matrix_dispatches().first;
      words_before_timing = models[1]->paged_channel_word_dispatches();
      pairs_before_timing = models[1]->paged_paired_head_dispatches();
    }
    const int steps = pair < 0 ? kWarmupSteps : kDecodeSteps;
    std::array<std::vector<double>, kModeCount> durations;
    std::array<std::vector<float>, kModeCount> trace;
    for (size_t m : order) {
      auto& model = *models[m];
      if (model.position() != pos) throw std::runtime_error("decoder position mismatch");
      if (pair >= 0) trace[m].resize(static_cast<size_t>(steps) * vocab);
      const bool record_interval = pair >= 0 && os_signpost_enabled(intervals);
      os_signpost_id_t interval = OS_SIGNPOST_ID_INVALID;
      if (record_interval) {
        interval = os_signpost_id_generate(intervals);
        os_signpost_interval_begin(intervals, interval, "KV decode block", "mode=%{public}s pair=%d",
                                   modes[m].c_str(), pair);
      }
      for (int t = 0; t < steps; ++t) {
        const double start = now_seconds();
        const auto* logits = model.decode(ids[pos + t]);
        durations[m].push_back(now_seconds() - start);
        if (pair >= 0) std::copy_n(logits, vocab, trace[m].data() + static_cast<size_t>(t) * vocab);
      }
      if (record_interval) os_signpost_interval_end(intervals, interval, "KV decode block");
    }
    for (size_t m = 0; m < kModeCount; ++m) {
      double diff2 = 0.0, base2 = 0.0, max_abs = 0.0;
      int top1_matches = 0;
      std::array<size_t, kDecodeSteps> top_ids{};
      std::vector<Top1Disagreement> disagreements;
      if (pair >= 0) {
        for (int t = 0; t < steps; ++t) {
          const auto* reference = trace[0].data() + static_cast<size_t>(t) * vocab;
          const auto* actual = trace[m].data() + static_cast<size_t>(t) * vocab;
          const size_t f16_id = selected(reference, vocab), packed_id = selected(actual, vocab);
          top_ids[t] = packed_id;
          if (f16_id == packed_id) ++top1_matches;
          else disagreements.push_back({pos + t, f16_id, packed_id,
                double(reference[f16_id]) - reference[packed_id], double(actual[packed_id]) - actual[f16_id]});
        }
        for (size_t i = 0; i < trace[0].size(); ++i) {
          const double baseline = trace[0][i], actual = trace[m][i];
          if (!std::isfinite(baseline) || !std::isfinite(actual)) throw std::runtime_error("nonfinite logits");
          const double diff = actual - baseline;
          diff2 += diff * diff;
          base2 += baseline * baseline;
          max_abs = std::max(max_abs, std::abs(diff));
        }
      }
      std::cout << "{\"type\":\"" << (pair < 0 ? "warmup" : "decode") << "\",\"pair\":" << pair
                << ",\"mode\":\"" << modes[m] << "\",\"start\":" << pos << ",\"steps\":" << steps
                << ",\"order\":" << (std::find(order.begin(), order.end(), m) - order.begin())
                << ",\"token_seconds\":[";
      for (int t = 0; t < steps; ++t) std::cout << (t ? "," : "") << durations[m][t];
      std::cout << "]";
      if (pair >= 0) {
        std::cout << ",\"top1_matches\":" << top1_matches << ",\"normalized_rmse\":" << std::sqrt(diff2 / std::max(base2, 1e-30))
                  << ",\"max_abs_logit_error\":" << max_abs << ",\"top1_ids\":[";
        for (int t = 0; t < steps; ++t) std::cout << (t ? "," : "") << top_ids[t];
        std::cout << ']';
      }
      if (pair >= 0 && m != 0) {
        std::cout << ",\"top1_disagreements\":[";
        for (size_t i = 0; i < disagreements.size(); ++i) {
          const auto& entry = disagreements[i];
          std::cout << (i ? "," : "") << "{\"input_position\":" << entry.input_position
                    << ",\"f16_id\":" << entry.f16_id << ",\"packed_id\":" << entry.packed_id
                    << ",\"f16_gap\":" << entry.f16_gap << ",\"packed_gap\":" << entry.packed_gap << '}';
        }
        std::cout << ']';
      }
      std::cout << "}\n" << std::flush;
    }
    std::rotate(order.begin(), order.begin() + 1, order.end());
    pos += steps;
  }
  guard();
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
  const size_t timed_matrix = models[1]->paged_matrix_dispatches().first - matrix_before_timing;
  const size_t timed_words = models[1]->paged_channel_word_dispatches() - words_before_timing;
  const size_t timed_pairs = models[1]->paged_paired_head_dispatches() - pairs_before_timing;
  if (paired_heads && !timed_pairs) throw std::runtime_error("paired heads did not dispatch during timed decode");
  if (profile_next) {
    for (size_t m : order) {
      auto& model = *models[m];
      if (model.position() != pos) throw std::runtime_error("profile position mismatch");
      lokahi::Profiler profiler;
      profiler.separate_recurrence = true;
      profiler.separate_paged_attention = packed_stages && m != 0;
      model.set_profiler(&profiler);
      const double start = now_seconds();
      const float* logits = model.decode(ids[pos]);
      const double wall = now_seconds() - start;
      model.set_profiler(nullptr);
      if (!std::all_of(logits, logits + vocab, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("nonfinite profile logits");
      std::cout << "{\"type\":\"profile\",\"mode\":\"" << modes[m] << "\",\"input_position\":" << pos
                << ",\"input_id\":" << ids[pos] << ",\"top_id\":" << selected(logits, vocab)
                << (profiler.separate_paged_attention ? ",\"packed_stages\":true" : "")
                << ",\"wall_seconds\":" << wall << ",\"sections\":" << lokahi::json_sections(profiler) << "}\n";
    }
    ++pos;
  }
  std::cout << "{\"type\":\"complete\",\"peak_process_rss_bytes\":" << usage.ru_maxrss;
  if (share_weights) std::cout << R"(,"shared_device_weight_bytes":)" << shared_weight_bytes;
  if (paged_matrix) std::cout << ",\"timed_matrix_dispatches\":" << timed_matrix;
  if (channel_words) std::cout << ",\"timed_channel_word_dispatches\":" << timed_words;
  if (paired_heads) std::cout << ",\"timed_paired_head_dispatches\":" << timed_pairs;
  std::cout << ",\"end\":" << pos << "}\n" << std::flush;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      if (argc < 7)
        throw std::runtime_error("usage: lokahi_kv_decode_bench MODEL TOKENS_FILE PREFILL REPLICA BACKEND PACKED_MODE [--profile-next [--packed-stages]] [--prefill-f32-inputs] [--paged-matrix] [--kv-orthogonal-sketch] [--kv-page-layout LAYOUT [--channel-words]] [--layer-major] [--paired-heads] [--share-weights]");
      bool profile_next = false, packed_stages = false, prefill_f32_inputs = false, paged_matrix = false, orthogonal_sketch = false;
      bool channel_words = false, layer_major = false, paired_heads = false, share_weights = false;
      std::optional<std::string> layout;
      for (int i = 7; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--profile-next" && !profile_next) profile_next = true;
        else if (flag == "--packed-stages" && !packed_stages) packed_stages = true;
        else if (flag == "--prefill-f32-inputs" && !prefill_f32_inputs) prefill_f32_inputs = true;
        else if (flag == "--paged-matrix" && !paged_matrix) paged_matrix = true;
        else if (flag == "--layer-major" && !layer_major) layer_major = true;
        else if (flag == "--share-weights" && !share_weights) share_weights = true;
        else if (flag == "--paired-heads" && !paired_heads) paired_heads = true;
        else if (flag == "--channel-words" && !channel_words) channel_words = true;
        else if (flag == "--kv-orthogonal-sketch" && !orthogonal_sketch) orthogonal_sketch = true;
        else if (flag == "--kv-page-layout" && !layout && i + 1 < argc) layout = argv[++i];
        else throw std::runtime_error("unknown or repeated worker option: " + std::string(flag));
      }
      std::cout << std::setprecision(12);
      measure(argv[1], argv[2], integer(argv[3]), integer(argv[4]), argv[5], argv[6], profile_next,
              prefill_f32_inputs, paged_matrix, orthogonal_sketch, packed_stages, layout.value_or("standard"),
              channel_words, layer_major, paired_heads, share_weights);
    } catch (const std::exception& error) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
}
