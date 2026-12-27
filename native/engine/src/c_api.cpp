#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.h"
#include "governor.h"
#include "kv_spill.h"
#include "lokahi/lokahi.h"
#include "model.h"
#include "service.h"
#include "tokenizer.h"

struct lokahi_model {
  std::unique_ptr<lokahi::Model> model;
};

struct lokahi_tokenizer {
  lokahi::Tokenizer tokenizer;
};

struct lokahi_service {
  std::unique_ptr<lokahi::Service> service;
};

namespace {

thread_local std::string g_last_error;

lokahi::SamplingParams sampling_params(const lokahi_sampling* sampling) {
  lokahi::SamplingParams params;
  if (sampling != nullptr) {
    params.temperature = sampling->temperature;
    params.top_p = sampling->top_p;
    params.top_k = sampling->top_k;
    params.min_p = sampling->min_p;
    params.seed = sampling->seed;
  }
  lokahi::validate_sampling(params);
  return params;
}

template <typename Fn>
int guarded(Fn&& fn) {
  try {
    fn();
    g_last_error.clear();
    return 0;
  } catch (const std::exception& error) {
    g_last_error = error.what();
  } catch (...) {
    g_last_error = "lokahi: unknown error";
  }
  return 1;
}

int load_model_impl(const char* directory, const lokahi_load_options* options, const lokahi_kv_policy_v1* policy,
                    lokahi_model** out_model) {
  return guarded([&] {
    if (directory == nullptr || out_model == nullptr) throw std::invalid_argument("null argument");
    lokahi::LoadOptions opts;
    if (options != nullptr) {
      if (options->backend != nullptr) opts.backend = options->backend;
      if (options->max_context > 0) opts.max_context = options->max_context;
      if (options->prefill_chunk > 0) opts.prefill_chunk = options->prefill_chunk;
      if (options->cpu_threads > 0) opts.cpu_threads = static_cast<unsigned>(options->cpu_threads);
    }
    if (policy) {
      if (!policy->mode) throw std::invalid_argument("missing KV mode");
      opts.kv_cache = policy->mode;
      opts.kv_page_budget_bytes = policy->page_budget_bytes;
      if (policy->backing_directory && *policy->backing_directory) {
        opts.kv_backing_dir = policy->backing_directory;
        opts.kv_backing_budget_bytes = policy->backing_budget_bytes;
      }
    }
    auto handle = std::make_unique<lokahi_model>();
    handle->model = lokahi::load_model(directory, opts);
    *out_model = handle.release();
  });
}

}  // namespace

extern "C" {

int32_t lokahi_abi_version(void) { return LOKAHI_ABI_VERSION; }

const char* lokahi_last_error(void) { return g_last_error.c_str(); }

int lokahi_model_load(const char* directory, const lokahi_load_options* options, lokahi_model** out_model) {
  return load_model_impl(directory, options, nullptr, out_model);
}

int lokahi_model_load_paged_v1(const char* directory, const lokahi_load_options* options,
                               const lokahi_kv_policy_v1* policy, lokahi_model** out_model) {
  if (!policy) return guarded([] { throw std::invalid_argument("missing paged KV policy"); });
  return load_model_impl(directory, options, policy, out_model);
}

int lokahi_model_set_kv_budget_v1(lokahi_model* model, lokahi_kv_resource_v1 resource, uint64_t bytes) {
  return guarded([&] {
    if (!model) throw std::invalid_argument("invalid KV budget argument");
    lokahi::KvBudgetResource kind;
    switch (resource) {
      case LOKAHI_KV_SEALED_PAGES: kind = lokahi::KvBudgetResource::pages; break;
      case LOKAHI_KV_BACKING_FILES: kind = lokahi::KvBudgetResource::backing; break;
      case LOKAHI_KV_PRIVATE_ROWS: kind = lokahi::KvBudgetResource::private_rows; break;
      default: throw std::invalid_argument("invalid KV budget argument");
    }
    model->model->set_kv_budget(kind, bytes);
  });
}

void lokahi_model_free(lokahi_model* model) { delete model; }

int lokahi_kv_set_spill_budget_v1(const char* directory, uint64_t bytes) {
  return guarded([&] {
    if (!directory || bytes > SIZE_MAX) throw std::invalid_argument("invalid packed spill budget");
    if (!lokahi::KvSpillStore(directory).set_packed_budget(static_cast<size_t>(bytes)))
      throw std::invalid_argument("packed spill budget below stored payload");
  });
}

int lokahi_kv_get_spill_budget_v1(const char* directory, uint64_t* stored_bytes, uint64_t* limit_bytes) {
  return guarded([&] {
    if (!directory || !stored_bytes || !limit_bytes) throw std::invalid_argument("missing packed spill argument");
    auto usage = lokahi::KvSpillStore(directory).packed_storage();
    *stored_bytes = usage.payload_bytes;
    *limit_bytes = usage.limit_bytes;
  });
}

int lokahi_model_spill_prefix_v1(lokahi_model* model, const char* directory, uint64_t* parked_pages) {
  return guarded([&] {
    if (!model || !directory || !parked_pages) throw std::invalid_argument("missing prefix spill argument");
    *parked_pages = model->model->spill_cold_prefix(std::make_shared<lokahi::KvSpillStore>(directory));
  });
}

int lokahi_model_try_prefetch_prefix_v1(lokahi_model* model, int32_t* submitted) {
  return guarded([&] {
    if (!model || !submitted) throw std::invalid_argument("missing prefix prefetch argument");
    *submitted = model->model->try_prefetch_spilled_prefix() ? 1 : 0;
  });
}

int lokahi_model_restore_prefix_v1(lokahi_model* model) {
  return guarded([&] {
    if (!model) throw std::invalid_argument("missing prefix restore model");
    model->model->restore_spilled_prefix();
  });
}

int lokahi_telemetry_sample_v1(lokahi_telemetry_v1* out_telemetry) {
  return guarded([&] {
    if (!out_telemetry) throw std::invalid_argument("null telemetry output");
    const lokahi::SystemTelemetry t = lokahi::sample_system_telemetry();
    out_telemetry->proc_available_memory_bytes = t.proc_available_memory_bytes;
    out_telemetry->process_rss_bytes = t.process_rss_bytes;
    out_telemetry->live_ram_bytes = t.live_ram_bytes;
    out_telemetry->live_ssd_bytes = t.live_ssd_bytes;
    out_telemetry->memory_pressure = static_cast<lokahi_memory_pressure_v1>(t.memory_pressure);
    out_telemetry->thermal_state = static_cast<lokahi_thermal_state_v1>(t.thermal_state);
    out_telemetry->nvme_read_gb_s = t.nvme_read_gb_s;
    out_telemetry->has_live_os_telemetry = t.has_live_os_telemetry ? 1 : 0;
  });
}

int lokahi_governor_evaluate_v1(const lokahi_policy_v1* policy, const lokahi_telemetry_v1* telemetry,
                                lokahi_governor_decision_v1* out_decision) {
  return guarded([&] {
    if (!policy || !out_decision) throw std::invalid_argument("null governor argument");
    if (policy->objective < LOKAHI_OBJECTIVE_MAX_SPEED || policy->objective > LOKAHI_OBJECTIVE_CUSTOM) {
      throw std::invalid_argument("unknown governor policy objective");
    }
    lokahi::LokahiPolicy p;
    p.ram_budget_bytes = policy->ram_budget_bytes;
    p.ssd_budget_bytes = policy->ssd_budget_bytes;
    p.objective = static_cast<lokahi::PolicyObjective>(policy->objective);
    p.w_ram = policy->w_ram;
    p.w_ssd = policy->w_ssd;
    p.w_speed = policy->w_speed;

    lokahi::SystemTelemetry t;
    if (telemetry) {
      if (telemetry->memory_pressure < LOKAHI_MEMORY_PRESSURE_NORMAL ||
          telemetry->memory_pressure > LOKAHI_MEMORY_PRESSURE_CRITICAL) {
        throw std::invalid_argument("unknown memory pressure state");
      }
      if (telemetry->thermal_state < LOKAHI_THERMAL_NOMINAL ||
          telemetry->thermal_state > LOKAHI_THERMAL_CRITICAL) {
        throw std::invalid_argument("unknown thermal state");
      }
      t.proc_available_memory_bytes = telemetry->proc_available_memory_bytes;
      t.process_rss_bytes = telemetry->process_rss_bytes;
      t.live_ram_bytes = telemetry->live_ram_bytes;
      t.live_ssd_bytes = telemetry->live_ssd_bytes;
      t.memory_pressure = static_cast<lokahi::MemoryPressure>(telemetry->memory_pressure);
      t.thermal_state = static_cast<lokahi::ThermalState>(telemetry->thermal_state);
      t.nvme_read_gb_s = telemetry->nvme_read_gb_s;
      t.has_live_os_telemetry = telemetry->has_live_os_telemetry != 0;
    } else {
      t = lokahi::sample_system_telemetry();
    }

    const lokahi::GovernorDecision d = lokahi::RuntimeGovernor::evaluate(p, t);
    out_decision->kv_tier = static_cast<lokahi_kv_tier_v1>(d.kv_tier);
    out_decision->fp16_tail_tokens = d.fp16_tail_tokens;
    out_decision->max_video_frames = d.max_video_frames;
    out_decision->max_video_pixels = d.max_video_pixels;
    out_decision->spill_cold_kv = d.spill_cold_kv ? 1 : 0;
    out_decision->drop_cold_kv = d.drop_cold_kv ? 1 : 0;
    out_decision->allow_ane_cache = d.allow_ane_cache ? 1 : 0;
    out_decision->draft_mode = static_cast<lokahi_draft_mode_v1>(d.draft_mode);
    out_decision->admit_new_request = d.admit_new_request ? 1 : 0;
    out_decision->effective_ram_budget_bytes = d.effective_ram_budget_bytes;
  });
}

const char* lokahi_model_backend(const lokahi_model* model) {
  return model ? model->model->backend() : "";
}

int32_t lokahi_model_vocab_size(const lokahi_model* model) {
  return model ? model->model->vocab_size() : 0;
}

int32_t lokahi_model_position(const lokahi_model* model) {
  return model ? model->model->position() : 0;
}

void lokahi_model_reset(lokahi_model* model) {
  if (model) model->model->reset();
}

int lokahi_prefill(lokahi_model* model, const int32_t* tokens, int32_t count, float* logits_out) {
  return guarded([&] {
    if (model == nullptr || tokens == nullptr || count <= 0) throw std::invalid_argument("bad arguments");
    const float* logits = model->model->prefill(tokens, count);
    if (logits_out) std::memcpy(logits_out, logits, sizeof(float) * model->model->vocab_size());
  });
}

int lokahi_decode(lokahi_model* model, int32_t token, float* logits_out) {
  return guarded([&] {
    if (model == nullptr) throw std::invalid_argument("null model");
    const float* logits = model->model->decode(token);
    if (logits_out) std::memcpy(logits_out, logits, sizeof(float) * model->model->vocab_size());
  });
}

int lokahi_generate_greedy(lokahi_model* model, const int32_t* prompt, int32_t prompt_count,
                           int32_t max_new, int32_t stop_at_eos, int32_t* out_tokens,
                           int32_t* out_count, lokahi_timing* timing) {
  return lokahi_generate(model, prompt, prompt_count, max_new, nullptr, stop_at_eos, out_tokens, out_count,
                         timing);
}

int lokahi_generate(lokahi_model* model, const int32_t* prompt, int32_t prompt_count, int32_t max_new,
                    const lokahi_sampling* sampling, int32_t stop_at_eos, int32_t* out_tokens,
                    int32_t* out_count, lokahi_timing* timing) {
  return guarded([&] {
    if (model == nullptr || prompt == nullptr || prompt_count <= 0 || out_tokens == nullptr ||
        out_count == nullptr) {
      throw std::invalid_argument("bad arguments");
    }
    const lokahi::SamplingParams params = sampling_params(sampling);
    lokahi::GenerationTiming t;
    std::vector<int32_t> input(prompt, prompt + prompt_count);
    auto tokens = model->model->generate(input, max_new, params, stop_at_eos != 0, &t);
    std::copy(tokens.begin(), tokens.end(), out_tokens);
    *out_count = static_cast<int32_t>(tokens.size());
    if (timing) {
      timing->prefill_seconds = t.prefill_seconds;
      timing->decode_seconds = t.decode_seconds;
      timing->generated_tokens = static_cast<int32_t>(tokens.size());
    }
  });
}

int lokahi_sample(const float* logits, int32_t vocab, const lokahi_sampling* sampling, int32_t step,
                  int32_t* out_token) {
  return guarded([&] {
    if (logits == nullptr || vocab <= 0 || step < 0 || out_token == nullptr) {
      throw std::invalid_argument("bad arguments");
    }
    *out_token = lokahi::sample_token(logits, vocab, sampling_params(sampling), step);
  });
}

int lokahi_tokenizer_load(const char* directory, lokahi_tokenizer** out_tokenizer) {
  return guarded([&] {
    if (directory == nullptr || out_tokenizer == nullptr) throw std::invalid_argument("null argument");
    *out_tokenizer = new lokahi_tokenizer{lokahi::Tokenizer::load(std::string(directory) + "/tokenizer.json")};
  });
}

void lokahi_tokenizer_free(lokahi_tokenizer* tokenizer) { delete tokenizer; }

int lokahi_tokenize(const lokahi_tokenizer* tokenizer, const char* text, size_t length,
                    int32_t add_special_tokens, int32_t* out_ids, int32_t capacity, int32_t* out_count) {
  return guarded([&] {
    if (tokenizer == nullptr || (text == nullptr && length > 0) || out_count == nullptr) {
      throw std::invalid_argument("bad arguments");
    }
    auto ids = tokenizer->tokenizer.encode(std::string_view(text ? text : "", length), add_special_tokens != 0);
    *out_count = static_cast<int32_t>(ids.size());
    if (static_cast<int32_t>(ids.size()) > capacity || (out_ids == nullptr && !ids.empty())) {
      throw std::length_error("lokahi_tokenize: output capacity too small");
    }
    std::copy(ids.begin(), ids.end(), out_ids);
  });
}

int lokahi_detokenize(const lokahi_tokenizer* tokenizer, const int32_t* ids, int32_t count,
                      int32_t skip_special_tokens, char* out_text, size_t capacity, size_t* out_length) {
  return guarded([&] {
    if (tokenizer == nullptr || (ids == nullptr && count > 0) || count < 0 || out_length == nullptr) {
      throw std::invalid_argument("bad arguments");
    }
    std::string text = tokenizer->tokenizer.decode(std::vector<int32_t>(ids, ids + count), skip_special_tokens != 0);
    *out_length = text.size();
    if (out_text == nullptr || text.size() + 1 > capacity) {
      throw std::length_error("lokahi_detokenize: output capacity too small");
    }
    std::memcpy(out_text, text.c_str(), text.size() + 1);
  });
}

int32_t lokahi_service_mlx_policy_version(void) { return 1; }

int lokahi_service_create(const char* config_json, size_t length, lokahi_service** out_service) {
  return guarded([&] {
    if (config_json == nullptr || out_service == nullptr) throw std::invalid_argument("null argument");
    const lokahi::Json config = lokahi::Json::parse(std::string_view(config_json, length));
    auto handle = std::make_unique<lokahi_service>();
    handle->service = std::make_unique<lokahi::Service>(lokahi::ServiceOptions::from_json(config));
    *out_service = handle.release();
  });
}

int lokahi_service_start(lokahi_service* service, const char* request, size_t length, lokahi_envelope_fn sink,
                         void* context) {
  return lokahi_service_start_rgb(service, request, length, nullptr, 0, sink, context);
}

int lokahi_service_image_geometry(const lokahi_service* service, const char* model_id, const char* revision,
                                  const char* artifact_digest, const char* adapter_id, int32_t width, int32_t height,
                                  int32_t* out_width, int32_t* out_height, int32_t* out_image_tokens) {
  return guarded([&] {
    if (!service || !model_id || !revision || !artifact_digest || !out_width || !out_height || !out_image_tokens) {
      throw std::invalid_argument("null argument");
    }
    const auto geometry = service->service->image_geometry(model_id, revision, artifact_digest,
                                                           adapter_id ? adapter_id : "", width, height);
    *out_width = geometry.width;
    *out_height = geometry.height;
    *out_image_tokens = geometry.tokens;
  });
}

int lokahi_service_start_rgb(lokahi_service* service, const char* request, size_t length,
                             const uint8_t* pixels, size_t pixel_bytes, lokahi_envelope_fn sink, void* context) {
  return guarded([&] {
    if (service == nullptr || request == nullptr || sink == nullptr || (pixels == nullptr && pixel_bytes > 0)) {
      throw std::invalid_argument("null argument");
    }
    service->service->start(std::string_view(request, length), [sink, context](const std::string& envelope) {
      sink(context, envelope.data(), envelope.size());
    }, std::span<const uint8_t>(pixels, pixel_bytes));
  });
}

int lokahi_service_control(lokahi_service* service, const char* control, size_t length) {
  return guarded([&] {
    if (service == nullptr || control == nullptr) throw std::invalid_argument("null argument");
    service->service->control(std::string_view(control, length));
  });
}

int lokahi_service_set_policy_v1(lokahi_service* service, const lokahi_policy_v1* policy,
                                 int32_t* out_unload_required) {
  return guarded([&] {
    if (service == nullptr || policy == nullptr) throw std::invalid_argument("null argument");
    if (policy->objective < LOKAHI_OBJECTIVE_MAX_SPEED || policy->objective > LOKAHI_OBJECTIVE_CUSTOM) {
      throw std::invalid_argument("unknown governor policy objective");
    }
    lokahi::LokahiPolicy p;
    p.ram_budget_bytes = policy->ram_budget_bytes;
    p.ssd_budget_bytes = policy->ssd_budget_bytes;
    p.objective = static_cast<lokahi::PolicyObjective>(policy->objective);
    p.w_ram = policy->w_ram;
    p.w_ssd = policy->w_ssd;
    p.w_speed = policy->w_speed;
    const bool unload = service->service->set_policy(p);
    if (out_unload_required) *out_unload_required = unload ? 1 : 0;
  });
}

int lokahi_service_erase_namespace_v1(lokahi_service* service, const char* namespace_id, uint64_t* out_erased) {
  return guarded([&] {
    if (service == nullptr || namespace_id == nullptr) throw std::invalid_argument("null argument");
    const size_t n = service->service->erase_namespace(namespace_id);
    if (out_erased) *out_erased = static_cast<uint64_t>(n);
  });
}

int lokahi_service_get_load_stats_v1(const lokahi_service* service, lokahi_service_load_stats_v1* out_stats) {
  return guarded([&] {
    if (service == nullptr || out_stats == nullptr) throw std::invalid_argument("null argument");
    const lokahi::ServiceLoadStats s = service->service->load_stats();
    out_stats->total_seconds = s.total_seconds;
    out_stats->checkpoint_open_seconds = s.checkpoint_open_seconds;
    out_stats->metal_compile_seconds = s.metal_compile_seconds;
    out_stats->weight_upload_seconds = s.weight_upload_seconds;
    out_stats->kv_alloc_seconds = s.kv_alloc_seconds;
    out_stats->pso_warm_seconds = s.pso_warm_seconds;
    out_stats->tokenizer_seconds = s.tokenizer_seconds;
    out_stats->zero_copy_weight_bytes = static_cast<uint64_t>(s.zero_copy_weight_bytes);
    out_stats->copied_weight_bytes = static_cast<uint64_t>(s.copied_weight_bytes);
    out_stats->metal_binary_archive_hit = s.metal_binary_archive_hit ? 1 : 0;
    out_stats->metal_metallib_hit = s.metal_metallib_hit ? 1 : 0;
  });
}

int lokahi_service_get_stream_stats_v1(const lokahi_service* service, lokahi_service_stream_stats_v1* out_stats) {
  return guarded([&] {
    if (service == nullptr || out_stats == nullptr) throw std::invalid_argument("null argument");
    const lokahi::ServiceStreamStats s = service->service->stream_stats();
    out_stats->active = s.active ? 1 : 0;
    out_stats->using_metal_io_queue = s.using_metal_io_queue ? 1 : 0;
    out_stats->expert_row_pack_active = s.expert_row_pack_active ? 1 : 0;
    out_stats->_reserved = 0;
    out_stats->budget_bytes = static_cast<uint64_t>(s.budget_bytes);
    out_stats->resident_weight_bytes = static_cast<uint64_t>(s.resident_weight_bytes);
    out_stats->total_weight_bytes = static_cast<uint64_t>(s.total_weight_bytes);
    out_stats->expert_cache_slots = static_cast<uint64_t>(s.expert_cache_slots);
    out_stats->expert_anchor_slots = static_cast<uint64_t>(s.expert_anchor_slots);
    out_stats->bytes_loaded = s.bytes_loaded;
    out_stats->expert_hits = s.expert_hits;
    out_stats->expert_misses = s.expert_misses;
    out_stats->wave_prefill_waves = s.wave_prefill_waves;
    out_stats->io_seconds = s.io_seconds;
    out_stats->stall_seconds = s.stall_seconds;
    out_stats->overlap_saved_seconds = s.overlap_saved_seconds;
  });
}

void lokahi_service_free(lokahi_service* service) { delete service; }

}  // extern "C"
