#include "service.h"

#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <filesystem>
#include <thread>
#include <utility>

#include "chat_template.h"
#include "common.h"
#include "conversation_cache.h"
#include "decoder.h"
#include "governor.h"
#include "json.h"
#include "model.h"
#include "text_stream.h"
#include "tokenizer.h"
#include "vision.h"
#include "wire.h"

namespace lokahi {

namespace {

constexpr size_t kMaxDeltaBytes = 16384;  // well under the 65536 code points an event may carry
constexpr size_t kMaxMessageChars = 1000;

int64_t unix_ms() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

int64_t peak_rss_bytes() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
  return static_cast<int64_t>(usage.ru_maxrss);  // bytes
#else
  return static_cast<int64_t>(usage.ru_maxrss) * 1024;  // kilobytes
#endif
}

// Failure messages are bounded by the contract; keep whole UTF-8 characters.
std::string bounded(std::string message) {
  if (message.empty()) message = "unspecified error";
  if (message.size() <= kMaxMessageChars) return message;
  size_t cut = kMaxMessageChars;
  while (cut > 0 && (static_cast<unsigned char>(message[cut]) & 0xC0) == 0x80) --cut;
  return message.substr(0, cut);
}

struct LoadedTextAssets {
  Tokenizer tokenizer;
  ChatTemplateContext context;
  ChatTemplate chat_template;
  double seconds = 0.0;

  static LoadedTextAssets load(std::string directory, std::shared_ptr<ByteBudget> budget) {
    const InferenceBudgetScope scope(std::move(budget));
    const double t0 = now_seconds();
    Tokenizer tok = Tokenizer::load(directory + "/tokenizer.json");
    ChatTemplateContext ctx;
    ChatTemplate tmpl = load_chat_template(directory, &ctx);
    return LoadedTextAssets{std::move(tok), std::move(ctx), std::move(tmpl), now_seconds() - t0};
  }
};

struct LoadedModel {
  LoadedModel(const ServiceModel& id, const LoadOptions& options, LoadedTextAssets* preloaded = nullptr)
      : identity(id),
        model(nullptr),
        tokenizer(),
        chat_template(ChatTemplate::parse("")) {
    const double t0 = now_seconds();
    std::future<LoadedTextAssets> text_future;
    if (preloaded == nullptr) {
      text_future = std::async(std::launch::async, LoadedTextAssets::load, id.directory, inference_budget());
    }
    LoadOptions model_opts = options;
    model_opts.skip_tokenizer_eos_lookup = true;
    model = load_model(id.directory, model_opts);
    LoadedTextAssets assets = preloaded ? std::move(*preloaded) : text_future.get();
    tokenizer = std::move(assets.tokenizer);
    context = std::move(assets.context);
    chat_template = std::move(assets.chat_template);
    tokenizer_seconds = assets.seconds;
    if (!context.eos_token.empty()) {
      const int32_t eos_id = tokenizer.token_to_id(context.eos_token);
      if (eos_id >= 0) model->add_eos_token_id(eos_id);
      if (id.match_mlx_eos) tokenizer_eos_id = eos_id;
    }
    if (id.enable_thinking.has_value()) context.flags.emplace("enable_thinking", *id.enable_thinking);
    if (id.accepts_rgb_images) {
      vision = VisionEncoder::load(id.directory, "auto", options.cpu_threads);
      LK_CHECK(vision != nullptr, "service: the configured image model has no vision encoder");
    }
    total_load_seconds = now_seconds() - t0;
  }

  bool is_eos(int32_t token) const {
    const auto& model_eos = model->eos_token_ids();
    return token == tokenizer_eos_id || std::find(model_eos.begin(), model_eos.end(), token) != model_eos.end();
  }

  ServiceModel identity;
  std::unique_ptr<Model> model;
  Tokenizer tokenizer;
  ChatTemplateContext context;
  ChatTemplate chat_template;
  std::unique_ptr<VisionEncoder> vision;
  int32_t tokenizer_eos_id = -1;
  double tokenizer_seconds = 0.0;
  double total_load_seconds = 0.0;
  std::vector<bool> busy;  // the batched worker's sequences in use (worker thread only)
};

struct Request {
  Request(wire::Start s, EnvelopeSink k) : start(std::move(s)), sink(std::move(k)), stream(start.request_id) {}

  wire::Start start;
  EnvelopeSink sink;
  wire::StreamValidator stream;
  LoadedModel* model = nullptr;
  std::vector<int32_t> prompt;
  std::optional<Image> image;
  ByteBudget::Lease prompt_memory, output_memory;
  int64_t next_sequence = 0;
  double admitted = 0.0;  // now_seconds()
  std::atomic<bool> cancelled{false};
  std::string sent_text;  // text delivered in events
};

struct Outcome {
  std::string status, finish_reason;
  std::optional<wire::Failure> failure;
  std::optional<std::string> output_text;
  int64_t completion_tokens = 0;
  wire::Metrics metrics;
  std::string backend, plan_id;
};

wire::Failure failure(std::string code, std::string stage, bool retryable, std::string message) {
  return wire::Failure{std::move(code), std::move(stage), retryable, bounded(std::move(message))};
}

wire::Failure execution_error(const std::exception& error, const char* stage) {
  return failure(dynamic_cast<const ByteBudgetExceeded*>(&error) ? "memory-limit" : "engine-error",
                 stage, false, error.what());
}

}  // namespace

ServiceOptions ServiceOptions::from_json(const Json& config) {
  ServiceOptions options;
  LK_CHECK(config.is_object(), "service config must be an object");
  for (const Json& entry : config.at("models").as_array()) {
    ServiceModel model;
    model.id = entry.at("id").as_string();
    model.revision = entry.at("revision").as_string();
    model.artifact_digest = entry.at("artifact_digest").as_string();
    model.adapter_id = entry.string_or("adapter_id", "");
    model.directory = entry.at("directory").as_string();
    if (const Json* thinking = entry.find("enable_thinking")) model.enable_thinking = thinking->as_bool();
    if (const Json* match_eos = entry.find("match_mlx_eos")) model.match_mlx_eos = match_eos->as_bool();
    if (const Json* image = entry.find("accepts_rgb_images")) model.accepts_rgb_images = image->as_bool();
    options.models.push_back(std::move(model));
  }
  LK_CHECK(!options.models.empty(), "service config lists no models");
  options.backend = config.string_or("backend", options.backend);
  options.max_context = static_cast<int>(config.int_or("max_context", options.max_context));
  options.kv_cache = config.string_or("kv_cache", options.kv_cache);
  auto byte_limit = [&](const char* key) -> std::optional<size_t> {
    const auto* value = config.find(key);
    if (!value) return std::nullopt;
    // JSON numbers use doubles. Accept byte counts only in the exact integer range.
    LK_CHECK(value->as_number() >= 0 && value->as_number() <= 9007199254740991.0,
             std::string(key) + " must be a nonnegative exact byte count");
    return static_cast<size_t>(value->as_int());
  };
  options.ram_budget_bytes = byte_limit("ram_budget_bytes");
  options.ssd_budget_bytes = byte_limit("ssd_budget_bytes");
  options.ssd_reserve_bytes = byte_limit("ssd_reserve_bytes");
  options.max_resident_weight_bytes = byte_limit("max_resident_weight_bytes");
  options.weight_prefetch_distance =
      static_cast<int>(config.int_or("weight_prefetch_distance", options.weight_prefetch_distance));
  LK_CHECK(options.weight_prefetch_distance >= 0, "weight_prefetch_distance must be non-negative");
  options.expert_pack_path = config.string_or("expert_pack_path", "");
  if (const Json* build_pack = config.find("build_expert_pack")) options.build_expert_pack = build_pack->as_bool();
  options.kv_page_budget_bytes = byte_limit("kv_page_budget_bytes");
  options.kv_private_row_budget_bytes = byte_limit("kv_private_row_budget_bytes");
  options.kv_backing_budget_bytes = byte_limit("kv_backing_budget_bytes");
  if (const auto* directory = config.find("kv_backing_dir")) options.kv_backing_dir = directory->as_string();
  if (const auto* spill_dir = config.find("kv_spill_dir")) options.kv_spill_dir = spill_dir->as_string();
  if (const Json* cc = config.find("conversation_cache")) options.conversation_cache = cc->as_bool();
  if (const Json* ttl = config.find("conversation_ttl_seconds")) {
    options.conversation_ttl_seconds = ttl->as_number();
    LK_CHECK(options.conversation_ttl_seconds >= 0.0, "conversation_ttl_seconds must be non-negative");
  }
  options.kv_page_layout = config.string_or("kv_page_layout", options.kv_page_layout);
  if (const Json* sketch = config.find("kv_orthogonal_sketch")) options.kv_orthogonal_sketch = sketch->as_bool();
  if (const Json* wide = config.find("kv_pack_512")) options.kv_pack_512 = wide->as_bool();
  if (const Json* center = config.find("kv_center_keys")) options.kv_center_keys = center->as_bool();
  if (const Json* precise = config.find("prefill_f32_inputs")) options.prefill_f32_inputs = precise->as_bool();
  if (const Json* tail = config.find("kv_fp16_tail")) {
    const double count = tail->as_number();
    LK_CHECK(count >= 32 && count <= 256, "kv_fp16_tail must be between 32 and 256");
    options.kv_fp16_tail = static_cast<int>(tail->as_int());
  }
  if (const Json* layers = config.find("kv_fp16_layers")) {
    const double count = layers->as_number();
    LK_CHECK(count >= 0 && count <= std::numeric_limits<int>::max(), "kv_fp16_layers out of range");
    options.kv_fp16_layers = static_cast<int>(layers->as_int());
  }
  options.queue_limit = static_cast<int>(config.int_or("queue_limit", options.queue_limit));
  options.max_sequences = static_cast<int>(config.int_or("max_sequences", options.max_sequences));
  if (const Json* tuning = config.find("tuning")) options.tuning = tuning_from_json(*tuning);
  options.text_flush_ms = config.number_or("text_flush_ms", options.text_flush_ms);
  options.runtime_revision = config.string_or("runtime_revision", "");
  options.metal_cache_dir = config.string_or("metal_cache_dir", "");
  LK_CHECK(options.queue_limit >= 0 && options.text_flush_ms >= 0.0, "service config has a negative limit");
  LK_CHECK(options.max_sequences >= 0 && options.max_sequences <= 16,
           "service config max_sequences must be between 0 (auto) and 16");
  return options;
}

struct Service::Impl {
  static int resolve_auto_sequences(const ServiceOptions& o) {
    if (o.max_sequences > 0) return o.max_sequences;
    // The CPU backend only holds a single active sequence slot.
    if (o.backend == "cpu") return 1;
    // Auto-size slot ceiling from configured RAM budget (or live host memory),
    // matching Common Compute's router cap (MAX_SLOTS = 16).
    const SystemTelemetry live = sample_system_telemetry();
    const uint64_t budget = o.ram_budget_bytes.has_value()
                                ? static_cast<uint64_t>(*o.ram_budget_bytes)
                                : (live.proc_available_memory_bytes > 0 ? live.proc_available_memory_bytes
                                                                        : 8ull * 1024ull * 1024ull * 1024ull);
    const uint64_t gib = budget / (1024ull * 1024ull * 1024ull);
    if (gib < 8) return 2;
    if (gib < 16) return 4;
    if (gib < 32) return 8;
    return 16;
  }

  explicit Impl(ServiceOptions o) : options(std::move(o)),
      service_limit(options.ram_budget_bytes.value_or(std::numeric_limits<size_t>::max())),
      ram(std::make_shared<ByteBudget>(service_limit.load(), "runtime inference memory")),
      ssd(std::make_shared<ByteBudget>(options.ssd_budget_bytes.value_or(std::numeric_limits<size_t>::max()),
                                      "runtime SSD scratch")),
      governor(LokahiPolicy::from_objective(
                   PolicyObjective::balanced,
                   options.ram_budget_bytes.has_value() ? static_cast<uint64_t>(*options.ram_budget_bytes)
                                                        : std::numeric_limits<uint64_t>::max(),
                   options.ssd_budget_bytes.has_value() ? static_cast<uint64_t>(*options.ssd_budget_bytes)
                                                        : std::numeric_limits<uint64_t>::max()),
               ram, ssd),
      conversations(options.kv_spill_dir) {
    options.max_sequences = resolve_auto_sequences(options);
    options.conversation_cache = options.conversation_cache || !options.kv_spill_dir.empty();
    const InferenceBudgetScope memory(ram);
    LoadOptions load;
    load.backend = options.backend;
    load.max_context = options.max_context;
    load.kv_cache = options.kv_cache;
    load.kv_orthogonal_sketch = options.kv_orthogonal_sketch;
    load.kv_pack_512 = options.kv_pack_512;
    load.kv_page_budget_bytes = options.kv_page_budget_bytes;
    load.kv_private_row_budget_bytes = options.kv_private_row_budget_bytes;
    load.kv_backing_budget_bytes = options.kv_backing_budget_bytes;
    load.kv_backing_dir = options.kv_backing_dir;
    load.kv_backing_account = ssd;
    load.kv_page_layout = options.kv_page_layout;
    load.kv_center_keys = options.kv_center_keys;
    load.prefill_f32_inputs = options.prefill_f32_inputs;
    load.kv_fp16_tail = options.kv_fp16_tail;
    load.kv_fp16_layers = options.kv_fp16_layers;
    load.max_sequences = options.max_sequences;
    load.max_resident_weight_bytes = options.max_resident_weight_bytes;
    load.weight_prefetch_distance = options.weight_prefetch_distance;
    load.expert_pack_path = options.expert_pack_path;
    load.build_expert_pack = options.build_expert_pack;
    if (options.ssd_reserve_bytes.has_value()) {
      load.ssd_reserve_bytes = static_cast<uint64_t>(*options.ssd_reserve_bytes);
    }
    load.metal_cache_dir = options.metal_cache_dir;
    load.tuning = options.tuning;
    std::vector<std::string> auto_kv_candidates;
    if (options.conversation_cache && options.kv_cache == "auto" && options.kv_backing_dir.empty()) {
      const GovernorDecision dec = governor.evaluate_live();
      if (dec.kv_tier == KvTier::tq2_5) auto_kv_candidates.push_back("tq2_5");
      else if (dec.kv_tier == KvTier::tq3_5) auto_kv_candidates.push_back("tq3_5");
      auto_kv_candidates.push_back("paged-f16");
      auto_kv_candidates.push_back("auto");
    }
    const double t_service0 = now_seconds();
    for (const ServiceModel& m : options.models) {
      if (auto_kv_candidates.empty()) {
        models.push_back(std::make_unique<LoadedModel>(m, load));
      } else {
        std::unique_ptr<LoadedModel> loaded;
        for (size_t idx = 0; idx < auto_kv_candidates.size(); ++idx) {
          LoadOptions trial = load;
          trial.kv_cache = auto_kv_candidates[idx];
          try {
            loaded = std::make_unique<LoadedModel>(m, trial);
            break;
          } catch (const ByteBudgetExceeded&) {
            throw;
          } catch (const Error&) {
            if (idx + 1 == auto_kv_candidates.size()) throw;
          }
        }
        models.push_back(std::move(loaded));
      }
      models.back()->busy.assign(static_cast<size_t>(options.max_sequences), false);
    }
    service_load_stats.total_seconds = now_seconds() - t_service0;
    for (const auto& m : models) {
      const ModelLoadStats ms = m->model->load_stats();
      service_load_stats.checkpoint_open_seconds += ms.checkpoint_open_seconds;
      service_load_stats.metal_compile_seconds += ms.metal_compile_seconds;
      service_load_stats.weight_upload_seconds += ms.weight_upload_seconds;
      service_load_stats.kv_alloc_seconds += ms.kv_alloc_seconds;
      service_load_stats.pso_warm_seconds += ms.pso_warm_seconds;
      service_load_stats.tokenizer_seconds += m->tokenizer_seconds;
      service_load_stats.zero_copy_weight_bytes += ms.zero_copy_weight_bytes;
      service_load_stats.copied_weight_bytes += ms.copied_weight_bytes;
      service_load_stats.metal_binary_archive_hit |= ms.metal_binary_archive_hit;
      service_load_stats.metal_metallib_hit |= ms.metal_metallib_hit;
    }
    live_max_active_chats.store(static_cast<uint32_t>(options.max_sequences), std::memory_order_relaxed);
    refresh_stream_stats_locked_on_worker();
    worker = std::thread([this] {
      const InferenceBudgetScope memory(ram);
      options.max_sequences > 1 ? work_batched() : work();
    });
  }

  ~Impl() {
    std::deque<std::shared_ptr<Request>> queued;
    {
      std::lock_guard<std::mutex> lock(mutex);
      stopping = true;
      for (auto& r : running) r->cancelled = true;
      queued.swap(queue);
    }
    cv.notify_all();
    for (auto& r : queued) {
      finish(*r, cancelled_outcome(*r, "not_started", "the service is shutting down"));
      forget(*r);
    }
    worker.join();
  }

  LoadedModel* find_model(std::string_view id, std::string_view revision, std::string_view artifact_digest,
                          std::string_view adapter_id) const {
    for (const auto& model : models) {
      const ServiceModel& identity = model->identity;
      if (identity.id == id && identity.revision == revision && identity.artifact_digest == artifact_digest &&
          (identity.adapter_id.empty() || identity.adapter_id == adapter_id)) {
        return model.get();
      }
    }
    return nullptr;
  }

  ServiceImageGeometry image_geometry(std::string_view id, std::string_view revision, std::string_view artifact_digest,
                                      std::string_view adapter_id, int width, int height) const {
    LK_CHECK(width > 0 && height > 0, "service: image dimensions must be positive");
    const auto* model = find_model(id, revision, artifact_digest, adapter_id);
    LK_CHECK(model != nullptr, "service: the requested model identity is not installed");
    LK_CHECK(model->vision != nullptr, "service: this model has no enabled image encoder");
    const VisionEncoder& vision = *model->vision;
    const auto [w, h] = vision.target_size(width, height);
    LK_CHECK(w > 0 && h > 0 && int64_t{w} * h <= wire::kMaxImageBytes / 3,
             "service: resized image exceeds the RGB attachment limit");
    const int tokens = vision.tokens_for(w, h);
    LK_CHECK(tokens > 0, "the image encoder returned no prompt tokens");
    return {w, h, tokens};
  }

  // ---- admission ------------------------------------------------------------

  void start(std::string_view document, EnvelopeSink sink, std::span<const uint8_t> rgb) {
    LK_CHECK(sink != nullptr, "service: start needs an event sink");
    auto r = std::make_shared<Request>(wire::decode_start(document), std::move(sink));
    if (const auto& image = r->start.image) {
      if (rgb.size() != static_cast<size_t>(image->byte_length)) {
        throw wire::ContractError("RGB attachment length does not match its descriptor");
      }
      r->image = Image{image->width, image->height, {rgb.begin(), rgb.end()}};
    } else if (!rgb.empty()) {
      throw wire::ContractError("start does not describe an RGB attachment");
    }
    r->admitted = now_seconds();
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (!active.emplace(r->start.request_id, r).second) {
        throw wire::ContractError("lokahi: request_id " + r->start.request_id + " is already in flight");
      }
    }
    if (std::optional<wire::Failure> refusal = admit(*r)) {
      finish(*r, rejected_outcome(std::move(*refusal)));
      forget(*r);
      return;
    }
    // Events go out before the request is queued: once the worker can see
    // it, only the worker writes to its stream.
    wire::Event accepted;
    accepted.kind = "accepted";
    send(*r, std::move(accepted));
    int64_t ahead = 0;
    {
      // Requests ahead of this one for a sequence: none while one is free.
      std::lock_guard<std::mutex> lock(mutex);
      const int64_t waiting = static_cast<int64_t>(queue.size());
      ahead = waiting >= free_sequences() ? waiting - free_sequences() + 1 : 0;
    }
    if (ahead > 0) {
      wire::Event state;
      state.kind = "queue_state";
      state.queue_position = ahead;
      state.queue_depth = ahead + 1;
      send(*r, std::move(state));
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      queue.push_back(r);
    }
    cv.notify_all();
  }

  // Returns why the request cannot run, or nothing when it is admitted.
  std::optional<wire::Failure> admit(Request& r) {
    const wire::Start& s = r.start;
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (draining || stopping) {
        return failure("service-draining", "not_started", true, "the runtime is draining and admits no new requests");
      }
      if (static_cast<int64_t>(queue.size()) >= options.queue_limit + free_sequences()) {
        return failure("overloaded", "not_started", true, "the request queue is full");
      }
    }
    if (!options.runtime_revision.empty() && s.runtime_revision != options.runtime_revision) {
      return failure("runtime-revision-mismatch", "not_started", true,
                     "this runtime is revision " + options.runtime_revision);
    }
    r.model = find_model(s.model.id, s.model.revision, s.model.artifact_digest, s.model.adapter_id);
    if (r.model == nullptr) {
      return failure("unsupported-model-revision", "not_started", true,
                     "model " + s.model.id + " at revision " + s.model.revision + " is not installed in this runtime");
    }
    if (unix_ms() >= s.deadline_unix_ms) {
      return failure("deadline-exceeded", "not_started", false, "the deadline passed before admission");
    }
    if (r.image && !r.model->vision) {
      return failure("unsupported-image-input", "not_started", true, "this model has no enabled image encoder");
    }
    const size_t min_weights = min_model_weight_bytes(*r.model->model);
    const size_t active_service_limit = service_limit.load(std::memory_order_relaxed);
    if (budget_draining.load(std::memory_order_relaxed) || min_weights > active_service_limit) {
      return failure("memory-limit", "not_started", true,
                     "the model's " + std::to_string(min_weights) + " minimum weight bytes exceed the service's live RAM budget");
    }
    const int64_t ceiling = std::min(s.memory.max_runtime_memory_bytes,
                                   s.memory.max_resident_weight_bytes.value_or(s.memory.max_runtime_memory_bytes));
    if (min_weights > static_cast<size_t>(ceiling)) {
      return failure("memory-limit", "not_started", true,
                     "the model's " + std::to_string(min_weights) + " minimum weight bytes exceed the request's memory ceiling");
    }
    std::vector<ChatMessage> messages;
    for (const wire::Message& m : s.messages) messages.push_back({m.role, m.content});
    if (r.image) messages.front().image_first = true;
    try {
      const std::string prompt = r.model->chat_template.render(messages, r.model->context);
      // The template already carries the BOS token, as apply_chat_template assumes.
      r.prompt = r.model->tokenizer.encode(prompt, false);
    } catch (const std::exception& error) {
      return failure("template-error", "not_started", false, error.what());
    }
    const int64_t limit = std::min<int64_t>(s.objective.context_tokens, r.model->model->max_context());
    int64_t image_tokens_added = 0;
    if (r.image) {
      auto& vision = *r.model->vision;
      const int32_t placeholder = vision.image_token_id();
      if (std::count(r.prompt.begin(), r.prompt.end(), placeholder) != 1) {
        return failure("image-placeholder-count", "not_started", false, "the prompt must contain one image placeholder");
      }
      try {
        const int image_tokens = vision.tokens_for(r.image->width, r.image->height);
        LK_CHECK(image_tokens > 0, "the image encoder returned no prompt tokens");
        image_tokens_added = image_tokens - 1;
      } catch (const std::exception& error) {
        return failure("image-geometry", "not_started", true, error.what());
      }
    }
    const int64_t prompt_tokens = static_cast<int64_t>(r.prompt.size()) + image_tokens_added;
    const int64_t needed = prompt_tokens + s.objective.max_output_tokens;
    if (r.prompt.empty() || needed > limit) {
      return failure("context-exceeded", "not_started", false,
                     std::to_string(prompt_tokens) + " prompt tokens plus " +
                         std::to_string(s.objective.max_output_tokens) + " output tokens exceed the " +
                         std::to_string(limit) + "-token context");
    }
    if (image_tokens_added > 0) {
      const int32_t placeholder = r.model->vision->image_token_id();
      try {
        r.prompt.insert(std::find(r.prompt.begin(), r.prompt.end(), placeholder),
                        static_cast<size_t>(image_tokens_added), placeholder);
      } catch (const std::exception& error) {
        return failure("overloaded", "not_started", true, error.what());
      }
    }
    return std::nullopt;
  }

  void control(std::string_view document) {
    const wire::Control c = wire::decode_control(document);
    if (c.action == "drain") {
      std::lock_guard<std::mutex> lock(mutex);
      draining = true;
      return;
    }
    std::shared_ptr<Request> queued;
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = active.find(*c.target_request_id);
      if (it == active.end()) return;
      std::shared_ptr<Request> r = it->second;
      r->cancelled = true;
      auto at = std::find(queue.begin(), queue.end(), r);
      if (at != queue.end()) {
        queued = r;
        queue.erase(at);
      }
    }
    if (queued) {
      finish(*queued, cancelled_outcome(*queued, "not_started", "cancelled before it started"));
      forget(*queued);
    }
  }

  void wait_idle() {
    std::unique_lock<std::mutex> lock(mutex);
    idle_cv.wait(lock, [&] { return queue.empty() && running.empty() && active.empty(); });
  }

  // Sequences no running request holds (with mutex held): requests beyond
  // them wait in the queue.
  int64_t free_sequences() const {
    return std::max<int64_t>(0, options.max_sequences - static_cast<int64_t>(running.size()));
  }

  // ---- execution ------------------------------------------------------------

  void work() {
    for (;;) {
      std::shared_ptr<Request> r;
      {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] {
          return stopping || !queue.empty() || policy_dirty.load(std::memory_order_acquire);
        });
        if (queue.empty()) {
          if (policy_dirty.exchange(false, std::memory_order_acq_rel)) {
            lock.unlock();
            apply_live_capacity_plan(/*active_chats=*/0, /*is_prefill_phase=*/false, 0.0, /*force_resize=*/true);
            (void)ram->set_limit(service_limit.load(std::memory_order_relaxed));
            continue;
          }
          if (stopping) return;
          continue;
        }
        r = queue.front();
        queue.pop_front();
        running.push_back(r);
      }
      auto outcome = run(*r);
      if (r->output_memory && uses_paged_kv(r->model->model->kv_cache())) r->model->model->reset();
      const bool dirty = policy_dirty.exchange(false, std::memory_order_acq_rel);
      apply_live_capacity_plan(/*active_chats=*/0, /*is_prefill_phase=*/false, 0.0, dirty);
      finish(*r, std::move(outcome));
      release(r);
      (void)ram->set_limit(service_limit.load(std::memory_order_relaxed));
    }
  }

  // Leaves the running set and the requests in flight.
  void release(const std::shared_ptr<Request>& r) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      running.erase(std::remove(running.begin(), running.end(), r), running.end());
    }
    forget(*r);
  }

  // One request's generation as its tokens arrive: text through its stop
  // strings into coalesced text_delta events, cancellation and the deadline,
  // and its outcome at the end. Model::generate feeds it (one request at a
  // time) or the batched worker does.
  struct Generation {
    Generation(Impl& service, Request& request, double started)
        : self(service),
          r(request),
          corrected_calls_before_prefill(request.model->model->corrected_metal_attention_calls()),
          queue_ms((started - request.admitted) * 1000.0),
          text(request.model->tokenizer, request.start.sampling.stop),
          last_flush(started) {
      const wire::Start& s = r.start;
      sampling.temperature = static_cast<float>(s.sampling.temperature);
      sampling.top_p = static_cast<float>(s.sampling.top_p);
      sampling.seed = s.sampling.seed ? static_cast<uint64_t>(*s.sampling.seed)
                                      : (uint64_t{std::random_device{}()} << 32) ^ std::random_device{}();
    }

    // Capture this before another sequence starts prefill or decode. Both
    // workers have synchronized the first token's GPU work at this point.
    void finish_prefill() {
      used_corrected_prefill = r.model->model->corrected_metal_attention_calls() != corrected_calls_before_prefill;
    }

    void flush() {
      if (pending.empty()) return;
      wire::Event delta;
      delta.kind = "text_delta";
      delta.text_delta = pending;
      delta.generated_tokens_delta = pending_tokens;
      self.send(r, std::move(delta));
      r.sent_text += pending;
      pending.clear();
      pending_tokens = 0;
      last_flush = now_seconds();
    }

    // Takes a generated token; false once generation must stop after it.
    bool on_token(int32_t token) {
      const bool terminal_eos = r.model->identity.match_mlx_eos && r.model->is_eos(token);
      if (!terminal_eos) {
        pending += text.push(token);
        ++pending_tokens;
      }
      if (r.cancelled) return false;
      if (unix_ms() >= r.start.deadline_unix_ms) {
        deadline_hit = true;
        return false;
      }
      if (terminal_eos || text.stopped()) return false;
      if ((now_seconds() - last_flush) * 1000.0 >= self.options.text_flush_ms || pending.size() >= kMaxDeltaBytes) {
        flush();
      }
      return true;
    }

    // The outcome once generation has ended with `tokens`.
    Outcome complete(const std::vector<int32_t>& tokens, const GenerationTiming& timing) {
      const int64_t generated = static_cast<int64_t>(tokens.size());
      if (r.cancelled) {
        Outcome out = self.cancelled_outcome(r, r.sent_text.empty() ? "running" : "partial_output",
                                             "cancelled while running", queue_ms);
        out.completion_tokens = generated;
        out.metrics = self.metrics(r, queue_ms, timing);
        return out;
      }
      if (deadline_hit) {
        const char* stage = r.sent_text.empty() ? "running" : "partial_output";
        return self.failed_outcome(r, failure("deadline-exceeded", stage, false, "the deadline passed while generating"),
                                   queue_ms, generated, timing);
      }
      pending += text.finish();
      flush();
      const bool at_eos = !tokens.empty() && r.model->is_eos(tokens.back());
      Outcome out = self.base_outcome(r);
      out.status = "completed";
      if (used_corrected_prefill) {
        out.plan_id += std::string(":") + r.model->model->kv_cache() + ":channel-keys-corrected-values:prefill";
      }
      out.finish_reason =
          text.stopped() || at_eos || generated < r.start.objective.max_output_tokens ? "stop" : "length";
      out.output_text = text.text();
      out.completion_tokens = generated - (r.model->identity.match_mlx_eos && at_eos ? 1 : 0);
      out.metrics = self.metrics(r, queue_ms, timing);
      return out;
    }

    Impl& self;
    Request& r;
    size_t corrected_calls_before_prefill;
    bool used_corrected_prefill = false;
    double queue_ms;
    SamplingParams sampling;
    TextStream text;
    std::string pending;
    int64_t pending_tokens = 0;
    double last_flush;
    bool deadline_hit = false;
  };

  size_t request_limit(const Request& r) const {
    return std::min(service_limit.load(std::memory_order_relaxed),
                    static_cast<size_t>(r.start.memory.max_runtime_memory_bytes));
  }

  static size_t min_model_weight_bytes(const Model& model) {
    const size_t row_bytes = model.expert_row_weight_bytes();
    const size_t min_slots = model.min_expert_cache_slots();
    if (row_bytes > 0 && min_slots > 0) {
      const size_t pinned = model.pinned_backbone_weight_bytes();
      const size_t min_cache = min_slots * row_bytes;
      return pinned > std::numeric_limits<size_t>::max() - min_cache
                 ? std::numeric_limits<size_t>::max()
                 : (pinned + min_cache);
    }
    return model.resident_weight_bytes();
  }

  void refresh_stream_stats_locked_on_worker() {
    ServiceStreamStats agg;
    for (const auto& m : models) {
      const auto ws = m->model->weight_stream_stats();
      if (!ws.has_value()) continue;
      agg.active = true;
      agg.using_metal_io_queue |= ws->using_metal_io_queue;
      agg.expert_row_pack_active |= ws->expert_row_pack_active;
      agg.budget_bytes += ws->budget_bytes;
      agg.resident_weight_bytes += ws->resident_weight_bytes;
      agg.total_weight_bytes += ws->total_weight_bytes;
      agg.expert_cache_slots += ws->expert_cache_slots;
      agg.expert_anchor_slots += ws->expert_anchor_slots;
      agg.bytes_loaded += ws->bytes_loaded;
      agg.expert_hits += ws->expert_hits;
      agg.expert_misses += ws->expert_misses;
      agg.wave_prefill_waves += ws->wave_prefill_waves;
      agg.io_seconds += ws->io_seconds;
      agg.stall_seconds += ws->stall_seconds;
      agg.overlap_saved_seconds += ws->overlap_saved_seconds;
    }
    std::lock_guard<std::mutex> lock(stats_mutex);
    cached_stream_stats = agg;
  }

  ServiceStreamStats stream_stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex);
    return cached_stream_stats;
  }

  bool set_policy(const LokahiPolicy& policy) {
    const LokahiPolicy normalized = policy.normalized();
    governor.set_target_policy(normalized);
    const size_t new_limit = normalized.ram_budget_bytes > std::numeric_limits<size_t>::max()
                                 ? std::numeric_limits<size_t>::max()
                                 : static_cast<size_t>(normalized.ram_budget_bytes);
    service_limit.store(new_limit, std::memory_order_relaxed);

    size_t total_min_weights = 0;
    for (const auto& m : models) {
      const size_t mw = min_model_weight_bytes(*m->model);
      total_min_weights = total_min_weights > std::numeric_limits<size_t>::max() - mw
                              ? std::numeric_limits<size_t>::max()
                              : (total_min_weights + mw);
    }
    const bool unload_required = new_limit < total_min_weights;
    budget_draining.store(unload_required, std::memory_order_relaxed);
    policy_dirty.store(true, std::memory_order_release);

    // Immediately reclaim Warm/Cold cached conversations on caller thread (ConversationCache
    // is mutex-protected), while delegating ExpertCache Metal buffer resizing to the worker.
    if (options.conversation_ttl_seconds > 0.0) {
      (void)conversations.expire_idle(options.conversation_ttl_seconds);
    }
    const ConversationCacheStats cs = conversations.stats();
    if (cs.warm_bytes > 0 || cs.cold_bytes > 0) {
      CapacitySnapshot snap;
      snap.weight_bytes = total_min_weights;
      snap.max_slots = static_cast<uint32_t>(options.max_sequences);
      snap.warm_kv_bytes = cs.warm_bytes;
      snap.cold_ssd_bytes = cs.cold_bytes;
      if (!options.kv_spill_dir.empty()) {
        std::error_code ec;
        const auto sp = std::filesystem::space(options.kv_spill_dir, ec);
        if (!ec) snap.internal_ssd_free_bytes = sp.available;
      }
      if (options.ssd_reserve_bytes.has_value()) {
        snap.internal_ssd_reserve_bytes = static_cast<uint64_t>(*options.ssd_reserve_bytes);
      }
      const CapacityPlan plan = governor.plan_capacity_live(snap);
      if (plan.evict_warm_to_ssd_bytes > 0) (void)conversations.demote_lru_warm_to_cold(plan.evict_warm_to_ssd_bytes);
      if (plan.drop_warm_bytes > 0) (void)conversations.drop_lru_warm(plan.drop_warm_bytes);
      if (plan.evict_cold_ssd_bytes > 0) (void)conversations.evict_lru_cold(plan.evict_cold_ssd_bytes);
    }
    cv.notify_all();
    return unload_required;
  }

  void apply_live_capacity_plan(size_t active_chats, bool is_prefill_phase = false,
                                double measured_step_ms = 0.0, bool force_resize = false,
                                std::optional<size_t> ram_override = std::nullopt,
                                std::optional<size_t> weight_cap_override = std::nullopt,
                                uint64_t steps_since_last = 0) {
    if (options.conversation_ttl_seconds > 0.0) {
      (void)conversations.expire_idle(options.conversation_ttl_seconds);
    }

    // Refresh weight streaming stats and feed NVMe throughput delta into RuntimeGovernor.
    refresh_stream_stats_locked_on_worker();
    ServiceStreamStats ss;
    {
      std::lock_guard<std::mutex> lock(stats_mutex);
      ss = cached_stream_stats;
    }
    const uint64_t delta_bytes = ss.bytes_loaded >= prev_stream_bytes_loaded
                                     ? (ss.bytes_loaded - prev_stream_bytes_loaded)
                                     : 0ull;
    const double delta_io_s = std::max(0.0, ss.io_seconds - prev_stream_io_seconds);
    const double delta_stall_s = std::max(0.0, ss.stall_seconds - prev_stream_stall_seconds);
    prev_stream_bytes_loaded = ss.bytes_loaded;
    prev_stream_io_seconds = ss.io_seconds;
    prev_stream_stall_seconds = ss.stall_seconds;
    if (delta_bytes > 0 && delta_io_s > 0.0) {
      governor.record_nvme_read(delta_bytes, delta_io_s);
    }

    const ConversationCacheStats cs = conversations.stats();
    bool any_elastic_moe = false;
    size_t total_weights = 0;
    size_t total_non_elastic_weights = 0;
    LoadedModel* primary_elastic = nullptr;
    for (const auto& m : models) {
      const size_t w = m->model->resident_weight_bytes();
      total_weights += w;
      if (m->model->expert_row_weight_bytes() > 0 && m->model->min_expert_cache_slots() > 0) {
        any_elastic_moe = true;
        if (!primary_elastic) primary_elastic = m.get();
      } else {
        total_non_elastic_weights += w;
      }
    }
    if (cs.warm_bytes == 0 && cs.cold_bytes == 0 && !any_elastic_moe && !force_resize) {
      return;
    }

    CapacitySnapshot snap;
    snap.weight_bytes = total_weights;
    snap.max_slots = static_cast<uint32_t>(options.max_sequences);
    snap.active_chats = static_cast<uint32_t>(active_chats);
    snap.warm_kv_bytes = cs.warm_bytes;
    snap.cold_ssd_bytes = cs.cold_bytes;
    snap.measured_step_ms = measured_step_ms;
    snap.is_prefill_phase = is_prefill_phase;
    if (!options.kv_spill_dir.empty()) {
      std::error_code ec;
      const auto sp = std::filesystem::space(options.kv_spill_dir, ec);
      if (!ec) snap.internal_ssd_free_bytes = sp.available;
    }
    if (options.ssd_reserve_bytes.has_value()) {
      snap.internal_ssd_reserve_bytes = static_cast<uint64_t>(*options.ssd_reserve_bytes);
    }
    if (primary_elastic) {
      const Model& pm = *primary_elastic->model;
      snap.pinned_backbone_bytes = total_non_elastic_weights + pm.pinned_backbone_weight_bytes();
      snap.total_expert_bytes = pm.weight_bytes() > pm.pinned_backbone_weight_bytes()
                                    ? (pm.weight_bytes() - pm.pinned_backbone_weight_bytes())
                                    : 0ull;
      snap.expert_row_bytes = pm.expert_row_weight_bytes();
      snap.current_expert_slots = static_cast<uint32_t>(pm.expert_cache_slots());
      snap.min_expert_slots = static_cast<uint32_t>(pm.min_expert_cache_slots());
      snap.max_expert_slots = static_cast<uint32_t>(pm.max_expert_cache_slots());
      const uint64_t total_ops = ss.expert_hits + ss.expert_misses;
      snap.expert_hit_rate = total_ops > 0 ? static_cast<double>(ss.expert_hits) / static_cast<double>(total_ops) : 1.0;
      if (steps_since_last > 0 && delta_stall_s > 0.0) {
        snap.avg_io_stall_ms = (delta_stall_s * 1000.0) / static_cast<double>(steps_since_last);
      }
      snap.supports_mtp = pm.has_mtp() && pm.can_verify();
    } else if (!models.empty()) {
      snap.supports_mtp = models.front()->model->has_mtp() && models.front()->model->can_verify();
    }

    CapacityPlan plan;
    if (ram_override.has_value()) {
      LokahiPolicy eff = governor.policy();
      eff.ram_budget_bytes = std::min<uint64_t>(eff.ram_budget_bytes, static_cast<uint64_t>(*ram_override));
      SystemTelemetry t = sample_system_telemetry();
      if (ram) t.live_ram_bytes = ram->live();
      if (ssd) t.live_ssd_bytes = ssd->live();
      t.nvme_read_gb_s = governor.nvme_read_gb_s();
      plan = RuntimeGovernor::plan_capacity(eff, snap, t);
    } else {
      plan = governor.plan_capacity_live(snap);
    }

    if (plan.evict_warm_to_ssd_bytes > 0) (void)conversations.demote_lru_warm_to_cold(plan.evict_warm_to_ssd_bytes);
    if (plan.drop_warm_bytes > 0) (void)conversations.drop_lru_warm(plan.drop_warm_bytes);
    if (plan.evict_cold_ssd_bytes > 0) (void)conversations.evict_lru_cold(plan.evict_cold_ssd_bytes);

    live_max_active_chats.store(plan.unload_required ? 0u : std::max<uint32_t>(1u, plan.max_active_chats),
                                std::memory_order_relaxed);
    last_enable_mtp = plan.enable_mtp;

    if (primary_elastic && plan.target_expert_slots > 0) {
      Model& pm = *primary_elastic->model;
      size_t target = plan.target_expert_slots;
      if (weight_cap_override.has_value()) {
        const size_t pinned = pm.pinned_backbone_weight_bytes();
        const size_t row_bytes = pm.expert_row_weight_bytes();
        const size_t cap = *weight_cap_override;
        const size_t cap_slots =
            (row_bytes > 0 && cap > pinned) ? ((cap - pinned) / row_bytes) : pm.min_expert_cache_slots();
        target = std::min(target, std::clamp(cap_slots, pm.min_expert_cache_slots(), pm.max_expert_cache_slots()));
      }
      const size_t current = pm.expert_cache_slots();
      const size_t diff = target > current ? (target - current) : (current - target);
      const size_t eff_limit = ram_override.value_or(service_limit.load(std::memory_order_relaxed));
      const bool must_shrink = (target < current) && (pm.resident_weight_bytes() > eff_limit ||
                                                      (weight_cap_override.has_value() &&
                                                       pm.resident_weight_bytes() > *weight_cap_override));
      // Hysteresis deadband (±15%) avoids thrashing Metal allocations between steps.
      const bool over_deadband = (diff * 100ull) >= (std::max<size_t>(1, current) * 15ull);
      if (target != current && (force_resize || must_shrink || over_deadband)) {
        if (pm.resize_expert_cache(target)) {
          refresh_stream_stats_locked_on_worker();
        }
      }
    }
  }

  bool can_cache_request(const Request& r, const Model& model) const {
    return options.conversation_cache && r.start.deployment_mode != "sealed" &&
           r.start.cache_namespace.has_value() && !r.start.cache_namespace->empty() &&
           model.supports_conversation_snapshot();
  }

  int restore_cached_prefix(const Request& r, Model& model) {
    if (!can_cache_request(r, model) || r.prompt.size() <= 1) return 0;
    if (options.conversation_ttl_seconds > 0.0) {
      (void)conversations.expire_idle(options.conversation_ttl_seconds);
    }
    const std::string_view ns = *r.start.cache_namespace;
    const std::string_view cid = r.start.conversation_id ? std::string_view(*r.start.conversation_id)
                                                         : std::string_view{};
    const auto max_prefix = std::span<const int32_t>(r.prompt.data(), r.prompt.size() - 1);
    int restored = 0;
    if (auto hit = conversations.lookup_longest_prefix(ns, max_prefix, !model.is_hybrid_recurrent(), cid)) {
      restored = model.restore_conversation_state(max_prefix, hit->payload);
    }
    if (!model.is_hybrid_recurrent()) return restored;

    // Hybrid recurrent models (Gated DeltaNet) cannot roll recurrent state backward when a
    // reasoning chat template strips `<think>...</think>` on subsequent turns. Checkpoint:
    //  1) the shared system prompt (`#sys`) once per namespace when starting from 0, and
    //  2) the generation-prompt-free dialogue prefix (`<cid>#prompt`), which remains an exact
    //     prefix of every subsequent turn even when `<think>` tags are stripped.
    if (restored == 0 && r.start.messages.size() >= 2 && r.start.messages.front().role == "system") {
      try {
        ChatTemplateContext sys_ctx = r.model->context;
        sys_ctx.add_generation_prompt = false;
        const std::string sa = r.model->chat_template.render(
            {{r.start.messages.front().role, r.start.messages.front().content}, {"user", "A_LOKAHI_PROBE"}}, sys_ctx);
        const std::string sb = r.model->chat_template.render(
            {{r.start.messages.front().role, r.start.messages.front().content}, {"user", "B_LOKAHI_PROBE"}}, sys_ctx);
        size_t common = 0;
        const size_t limit = std::min(sa.size(), sb.size());
        while (common < limit && sa[common] == sb[common]) ++common;
        while (common > 0 && (static_cast<unsigned char>(sa[common]) & 0xC0) == 0x80) --common;
        std::vector<int32_t> sys_tokens = r.model->tokenizer.encode(sa.substr(0, common), false);
        while (!sys_tokens.empty() &&
               (sys_tokens.size() >= r.prompt.size() ||
                !std::equal(sys_tokens.begin(), sys_tokens.end(), r.prompt.begin()))) {
          sys_tokens.pop_back();
        }
        if (sys_tokens.size() >= 16) {
          (void)model.prefill(r.prompt.data(), static_cast<int>(sys_tokens.size()));
          conversations.park_warm(ns, sys_tokens, model.export_conversation_state(), "#sys");
          restored = static_cast<int>(sys_tokens.size());
        }
      } catch (...) {
      }
    }
    if (!cid.empty()) {
      try {
        ChatTemplateContext nogen_ctx = r.model->context;
        nogen_ctx.add_generation_prompt = false;
        std::vector<ChatMessage> msgs;
        msgs.reserve(r.start.messages.size());
        for (const wire::Message& m : r.start.messages) msgs.push_back({m.role, m.content});
        const std::string nogen_text = r.model->chat_template.render(msgs, nogen_ctx);
        const std::vector<int32_t> nogen_tokens = r.model->tokenizer.encode(nogen_text, false);
        if (nogen_tokens.size() > static_cast<size_t>(restored) &&
            nogen_tokens.size() < r.prompt.size() &&
            std::equal(nogen_tokens.begin(), nogen_tokens.end(), r.prompt.begin())) {
          const int step_n = static_cast<int>(nogen_tokens.size()) - restored;
          (void)model.prefill(r.prompt.data() + restored, step_n);
          const std::string prompt_key = std::string(cid) + "#prompt";
          conversations.park_warm(ns, nogen_tokens, model.export_conversation_state(), prompt_key);
          restored = static_cast<int>(nogen_tokens.size());
        }
      } catch (...) {
      }
    }
    return restored;
  }

  void park_completed_turn(const Request& r, const Model& model, const std::vector<int32_t>& generated_tokens) {
    if (!can_cache_request(r, model)) return;
    const size_t pos = static_cast<size_t>(std::max(0, model.position()));
    if (pos < r.prompt.size() || pos == 0) return;
    const size_t extra = std::min(pos - r.prompt.size(), generated_tokens.size());
    if (r.prompt.size() + extra != pos) return;
    std::vector<int32_t> committed;
    committed.reserve(pos);
    committed.insert(committed.end(), r.prompt.begin(), r.prompt.end());
    committed.insert(committed.end(), generated_tokens.begin(),
                     generated_tokens.begin() + static_cast<std::ptrdiff_t>(extra));
    const std::string_view cid = r.start.conversation_id ? std::string_view(*r.start.conversation_id)
                                                         : std::string_view{};
    conversations.park_warm(*r.start.cache_namespace, committed, model.export_conversation_state(), cid);
  }

  size_t erase_namespace(std::string_view namespace_id) {
    return conversations.erase_namespace(namespace_id);
  }

  // Admit the worker's already resident state and the output token IDs before
  // running the prompt. The same limit holds through every decode pass.
  std::optional<Outcome> refused_at_start(Request& r, double started) {
    const double queue_ms = (started - r.admitted) * 1000.0;
    if (r.cancelled) return cancelled_outcome(r, "not_started", "cancelled before it started", queue_ms);
    if (unix_ms() >= r.start.deadline_unix_ms) {
      return failed_outcome(r, failure("deadline-exceeded", "not_started", false, "the deadline passed in the queue"),
                            queue_ms, 0, {});
    }
    const size_t limit = request_limit(r);
    std::optional<size_t> weight_cap;
    if (r.start.memory.max_resident_weight_bytes.has_value()) {
      weight_cap = static_cast<size_t>(*r.start.memory.max_resident_weight_bytes);
    }
    // Widen ByteBudget first if limit increased so elastic ExpertCache growth can allocate;
    // then run live capacity planning (which shrinks ExpertCache if needed) before enforcing limit.
    (void)ram->set_limit(limit);
    const bool dirty = policy_dirty.exchange(false, std::memory_order_acq_rel);
    if (dirty || (r.model && r.model->model->expert_row_weight_bytes() > 0 &&
                  (r.model->model->resident_weight_bytes() > limit ||
                   (weight_cap.has_value() && r.model->model->resident_weight_bytes() > *weight_cap)))) {
      apply_live_capacity_plan(/*active_chats=*/1, /*is_prefill_phase=*/true, 0.0, /*force_resize=*/true,
                               limit, weight_cap);
    }
    if (!ram->set_limit(limit)) {
      return failed_outcome(r, failure("memory-limit", "not_started", true,
                            "resident inference allocations exceed the request's runtime memory ceiling"),
                            queue_ms, 0, {});
    }
    try {
      r.prompt_memory = {};
      r.output_memory = {};
      r.prompt_memory = ByteBudget::Lease(ram, r.prompt.capacity() * sizeof(int32_t));
      r.output_memory = ByteBudget::Lease(ram, static_cast<size_t>(r.start.objective.max_output_tokens) * sizeof(int32_t));
    } catch (const ByteBudgetExceeded& error) {
      return failed_outcome(r, failure("memory-limit", "not_started", true, error.what()), queue_ms, 0, {});
    }
    return std::nullopt;
  }

  void prepare_image(Request& r) {
    if (!r.image) return;
    auto& vision = *r.model->vision;
    const auto grid = vision.token_grid(r.image->width, r.image->height);
    std::vector<ImageFeatures> features;
    features.push_back(vision.encode_features(*r.image));
    r.image.reset();
    const auto grids = grid.first > 0 ? std::vector{grid} : std::vector<std::pair<int, int>>{};
    r.model->model->inject(place_images(r.prompt, r.model->model->position(), vision.image_token_id(),
                                        vision.text_hidden_size(), features, grids));
  }

  Outcome run(Request& r) {
    const double started = now_seconds();
    if (std::optional<Outcome> refused = refused_at_start(r, started)) return std::move(*refused);
    Model& model = *r.model->model;
    Generation g(*this, r, started);
    GenerationTiming timing;
    std::vector<int32_t> tokens;
    int64_t generated = 0;
    try {
      model.reset();
      int restored = 0;
      if (r.image) {
        prepare_image(r);
        if (std::optional<Outcome> refused = refused_at_start(r, started)) return std::move(*refused);
      } else {
        restored = restore_cached_prefix(r, model);
      }
      const std::vector<int32_t> delta(r.prompt.begin() + restored, r.prompt.end());
      // Phase-aware prefill sizing before prefill begins, plus dynamic MTP selection.
      apply_live_capacity_plan(/*active_chats=*/1, /*is_prefill_phase=*/true, 0.0, /*force_resize=*/false,
                               request_limit(r),
                               r.start.memory.max_resident_weight_bytes.has_value()
                                   ? std::optional<size_t>(static_cast<size_t>(*r.start.memory.max_resident_weight_bytes))
                                   : std::nullopt);
      SpeculationOptions spec;
      if (last_enable_mtp && model.has_mtp() && model.can_verify() && g.sampling.temperature == 0.0f) {
        spec.max_draft = 2;
        spec.drafter = Drafter::Mtp;
        spec.policy = DraftPolicy::Adaptive;
      }
      model.set_speculation(std::move(spec));
      double last_eval_time = now_seconds();
      int64_t last_eval_tokens = 0;
      const std::optional<size_t> req_weight_cap =
          r.start.memory.max_resident_weight_bytes.has_value()
              ? std::optional<size_t>(static_cast<size_t>(*r.start.memory.max_resident_weight_bytes))
              : std::nullopt;
      tokens = model.generate(delta, static_cast<int>(r.start.objective.max_output_tokens), g.sampling, true,
                              &timing, [&](int32_t token) {
                                ++generated;
                                if (generated == 1) {
                                  g.finish_prefill();
                                  // Hand prefill workspace reserve back to ExpertCache for decode.
                                  apply_live_capacity_plan(/*active_chats=*/1, /*is_prefill_phase=*/false, 0.0,
                                                           /*force_resize=*/false, request_limit(r), req_weight_cap);
                                  last_eval_time = now_seconds();
                                  last_eval_tokens = generated;
                                } else {
                                  const bool dirty = policy_dirty.exchange(false, std::memory_order_acq_rel);
                                  if (dirty || (generated - last_eval_tokens) >= 16) {
                                    const double now = now_seconds();
                                    const uint64_t step_count = static_cast<uint64_t>(std::max<int64_t>(1, generated - last_eval_tokens));
                                    const double step_ms = ((now - last_eval_time) * 1000.0) / static_cast<double>(step_count);
                                    apply_live_capacity_plan(/*active_chats=*/1, /*is_prefill_phase=*/false, step_ms,
                                                             dirty, request_limit(r), req_weight_cap, step_count);
                                    last_eval_time = now;
                                    last_eval_tokens = generated;
                                  }
                                }
                                return g.on_token(token);
                              });
    } catch (const std::exception& error) {
      const char* stage = r.sent_text.empty() ? "running" : "partial_output";
      return failed_outcome(r, execution_error(error, stage), g.queue_ms, generated, timing);
    }
    Outcome out = g.complete(tokens, timing);
    if (out.status == "completed" && !r.start.image) {
      try {
        park_completed_turn(r, model, tokens);
      } catch (...) {
        // Caching is an optimization; never fail an already completed user response.
      }
    }
    return out;
  }

  // ---- batched execution --------------------------------------------------------

  // A running request of the batched worker: its model's sequence, the tokens
  // so far and when each arrived.
  struct Slot {
    std::shared_ptr<Request> r;
    std::unique_ptr<Generation> g;
    int sequence = -1;
    std::vector<int32_t> tokens;
    GenerationTiming timing;
    int64_t largest_batch = 1;  // the most requests a pass of it decoded at once
  };

  // Continuous batching: queued requests start in their model's free
  // sequences (prefilled one after another), then every step decodes each
  // model's running requests in one batched pass; a request that ends frees
  // its sequence for the next.
  void work_batched() {
    std::vector<std::unique_ptr<Slot>> slots;
    uint64_t decode_steps_since_eval = 0;
    double last_step_eval_time = now_seconds();
    for (;;) {
      std::vector<std::shared_ptr<Request>> starting;
      {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] {
          return stopping || !queue.empty() || !slots.empty() || policy_dirty.load(std::memory_order_acquire);
        });
        if (stopping && queue.empty() && slots.empty()) return;
        if (slots.empty() && queue.empty() && policy_dirty.exchange(false, std::memory_order_acq_rel)) {
          lock.unlock();
          apply_live_capacity_plan(/*active_chats=*/0, /*is_prefill_phase=*/false, 0.0, /*force_resize=*/true);
          (void)ram->set_limit(service_limit.load(std::memory_order_relaxed));
          continue;
        }
        // In admission order, while the front request's model has a free
        // sequence (a full model holds back the queue behind it).
        const int64_t active_cap = std::min<int64_t>(
            options.max_sequences,
            std::max<int64_t>(1, static_cast<int64_t>(live_max_active_chats.load(std::memory_order_relaxed))));
        while (!queue.empty()) {
          const auto& next = queue.front();
          // A lower ceiling must not change the limits of requests already
          // computing. Batch only requests with the same effective ceiling.
          if ((!slots.empty() && request_limit(*slots.front()->r) != request_limit(*next)) ||
              (!starting.empty() && request_limit(*starting.front()) != request_limit(*next))) break;
          LoadedModel* m = next->model;
          const auto holding = [&](const std::shared_ptr<Request>& other) { return other->model == m; };
          const int64_t held = std::count_if(running.begin(), running.end(), holding);
          if (held >= active_cap) break;
          running.push_back(queue.front());
          starting.push_back(queue.front());
          queue.pop_front();
        }
      }
      if (!starting.empty()) {
        apply_live_capacity_plan(slots.size() + starting.size(), /*is_prefill_phase=*/true);
        for (const auto& r : starting) begin(slots, r);
        apply_live_capacity_plan(slots.size(), /*is_prefill_phase=*/false);
        decode_steps_since_eval = 0;
        last_step_eval_time = now_seconds();
      }
      if (!slots.empty()) {
        step(slots);
        ++decode_steps_since_eval;
        const bool dirty = policy_dirty.exchange(false, std::memory_order_acq_rel);
        if (dirty || decode_steps_since_eval >= 16) {
          const double now = now_seconds();
          const double step_ms =
              ((now - last_step_eval_time) * 1000.0) / static_cast<double>(std::max<uint64_t>(1, decode_steps_since_eval));
          apply_live_capacity_plan(slots.size(), /*is_prefill_phase=*/false, step_ms, dirty,
                                   std::nullopt, std::nullopt, decode_steps_since_eval);
          decode_steps_since_eval = 0;
          last_step_eval_time = now;
        }
      }
      if (slots.empty()) (void)ram->set_limit(service_limit.load(std::memory_order_relaxed));
    }
  }

  // Prefills a starting request into a free sequence and takes its first
  // token; it joins `slots` unless it already ended.
  void begin(std::vector<std::unique_ptr<Slot>>& slots, const std::shared_ptr<Request>& r) {
    const double started = now_seconds();
    if (std::optional<Outcome> refused = refused_at_start(*r, started)) {
      finish(*r, std::move(*refused));
      release(r);
      return;
    }
    LoadedModel& m = *r->model;
    auto slot = std::make_unique<Slot>();
    slot->r = r;
    slot->g = std::make_unique<Generation>(*this, *r, started);
    slot->sequence = static_cast<int>(std::find(m.busy.begin(), m.busy.end(), false) - m.busy.begin());
    LK_CHECK(slot->sequence < options.max_sequences, "service: no free sequence for a starting request");
    m.busy[static_cast<size_t>(slot->sequence)] = true;
    int32_t token = 0;
    try {
      m.model->select_sequence(slot->sequence);
      m.model->reset();
      int restored = 0;
      if (r->image) {
        prepare_image(*r);
        if (std::optional<Outcome> refused = refused_at_start(*r, started)) {
          end(*slot, std::move(*refused));
          return;
        }
      } else {
        restored = restore_cached_prefix(*r, *m.model);
      }
      const auto output_limit = static_cast<size_t>(r->start.objective.max_output_tokens);
      slot->tokens.reserve(output_limit);
      slot->timing.token_times.reserve(output_limit);
      const float* logits = m.model->prefill(r->prompt.data() + restored,
                                             static_cast<int>(r->prompt.size()) - restored);
      slot->g->finish_prefill();
      token = sample_token(logits, m.model->vocab_size(), slot->g->sampling, 0);
    } catch (const std::exception& error) {
      end(*slot, failed_outcome(*r, execution_error(error, "running"), slot->g->queue_ms, 0,
                                slot->timing));
      return;
    }
    const double first = now_seconds();
    slot->timing.prefill_seconds = first - started;
    slot->timing.token_times = {first};
    if (take(*slot, token)) {
      slots.push_back(std::move(slot));
    } else {
      end(*slot, slot->g->complete(slot->tokens, slot->timing));
    }
  }

  // One batched pass per model over its running requests; those that end
  // leave `slots`.
  void step(std::vector<std::unique_ptr<Slot>>& slots) {
    std::vector<LoadedModel*> stepped;
    for (const auto& slot : slots) {
      LoadedModel* m = slot->r->model;
      if (std::find(stepped.begin(), stepped.end(), m) != stepped.end()) continue;
      stepped.push_back(m);
      std::vector<Slot*> rows;
      std::vector<BatchStep> steps;
      for (const auto& other : slots) {
        if (other->r->model != m) continue;
        rows.push_back(other.get());
        steps.push_back(BatchStep{other->sequence, other->tokens.back(), other->g->sampling,
                                  static_cast<int>(other->tokens.size())});
      }
      std::vector<int32_t> next;
      try {
        next = m->model->decode_batch(steps);
      } catch (const ByteBudgetExceeded& error) {
        // Paged decode rolls all lanes back on a refused allocation. Replay
        // independently so a lane at a page boundary cannot fail its peers.
        if (rows.size() == 1) {
          fail_step(*rows.front(), error);
          continue;
        }
        for (size_t i = 0; i < rows.size(); ++i) {
          Slot& row = *rows[i];
          int32_t token;
          try {
            token = m->model->decode_batch({steps[i]}).front();
          } catch (const std::exception& individual_error) {
            fail_step(row, individual_error);
            continue;
          }
          row.timing.token_times.push_back(now_seconds());
          if (!take(row, token)) end(row, row.g->complete(row.tokens, row.timing));
        }
        continue;
      } catch (const std::exception& error) {
        for (Slot* row : rows) fail_step(*row, error);
        continue;
      }
      const double now = now_seconds();
      for (size_t i = 0; i < rows.size(); ++i) {
        Slot& row = *rows[i];
        row.largest_batch = std::max(row.largest_batch, static_cast<int64_t>(rows.size()));
        row.timing.token_times.push_back(now);
        if (!take(row, next[i])) end(row, row.g->complete(row.tokens, row.timing));
      }
    }
    slots.erase(std::remove_if(slots.begin(), slots.end(), [](const auto& slot) { return slot->sequence < 0; }),
                slots.end());
  }

  // Records a generated token; false once the request must stop after it
  // (its callback, an EOS token, or its output limit), as Model::generate
  // stops.
  static bool take(Slot& slot, int32_t token) {
    slot.tokens.push_back(token);
    const auto& times = slot.timing.token_times;
    slot.timing.decode_seconds = times.back() - times.front();
    const bool more = slot.g->on_token(token);
    const bool at_eos = slot.r->model->is_eos(token);
    return more && !at_eos && static_cast<int64_t>(slot.tokens.size()) < slot.r->start.objective.max_output_tokens;
  }

  // Delivers a slot's receipt and frees its sequence.
  void fail_step(Slot& row, const std::exception& error) {
    const char* stage = row.r->sent_text.empty() ? "running" : "partial_output";
    end(row, failed_outcome(*row.r, execution_error(error, stage), row.g->queue_ms,
                            static_cast<int64_t>(row.tokens.size()), row.timing));
  }

  void end(Slot& slot, Outcome out) {
    slot.r->model->model->select_sequence(slot.sequence);
    if (out.status == "completed" && !slot.r->start.image) {
      try {
        park_completed_turn(*slot.r, *slot.r->model->model, slot.tokens);
      } catch (...) {
      }
    }
    if (uses_paged_kv(slot.r->model->model->kv_cache())) {
      slot.r->model->model->reset();
    }
    size_t active_remaining = 0;
    for (bool b : slot.r->model->busy) {
      if (b) ++active_remaining;
    }
    if (active_remaining > 0) --active_remaining;
    apply_live_capacity_plan(active_remaining);
    out.metrics.maximum_batch_size = slot.largest_batch;
    finish(*slot.r, std::move(out));
    slot.r->model->busy[static_cast<size_t>(slot.sequence)] = false;
    slot.sequence = -1;
    release(slot.r);
  }

  // ---- receipts ---------------------------------------------------------------

  std::string backend_name() const { return models.front()->model->backend(); }

  Outcome base_outcome(const Request& r) const {
    Outcome out;
    out.backend = r.model ? r.model->model->backend() : backend_name();
    out.plan_id = r.model ? std::string("lokahi-native-") + r.model->model->architecture() + "-v1"
                          : std::string("lokahi-admission-v1");
    out.metrics.peak_memory_bytes = peak_rss_bytes();
    return out;
  }

  wire::Metrics metrics(const Request& r, double queue_ms, const GenerationTiming& timing) const {
    wire::Metrics m;
    m.queue_ms = queue_ms;
    m.peak_memory_bytes = peak_rss_bytes();
    const size_t n = timing.token_times.size();
    if (n > 0) m.ttft_ms = std::max(0.0, (timing.token_times.front() - r.admitted) * 1000.0);
    if (n > 1 && timing.decode_seconds > 0.0) {
      m.inter_token_latency_ms = timing.decode_seconds * 1000.0 / static_cast<double>(n - 1);
      m.decode_tokens_per_second = static_cast<double>(n - 1) / timing.decode_seconds;
    }
    return m;
  }

  Outcome rejected_outcome(wire::Failure why) const {
    Outcome out;
    out.backend = backend_name();
    out.plan_id = "lokahi-admission-v1";
    out.status = "rejected";
    out.finish_reason = "rejected";
    out.failure = std::move(why);
    return out;
  }

  Outcome cancelled_outcome(const Request& r, const char* stage, const std::string& message,
                            double queue_ms = 0.0) const {
    Outcome out = base_outcome(r);
    out.status = "cancelled";
    out.finish_reason = "cancelled";
    out.failure = failure("cancelled", stage, false, message);
    out.metrics.queue_ms = queue_ms;
    if (!r.sent_text.empty()) out.output_text = r.sent_text;
    return out;
  }

  Outcome failed_outcome(const Request& r, wire::Failure why, double queue_ms, int64_t generated,
                         const GenerationTiming& timing) const {
    Outcome out = base_outcome(r);
    out.status = "failed";
    out.finish_reason = "error";
    out.failure = std::move(why);
    out.completion_tokens = generated;
    out.metrics = metrics(r, queue_ms, timing);
    if (!r.sent_text.empty()) out.output_text = r.sent_text;
    return out;
  }

  // ---- delivery ---------------------------------------------------------------

  void deliver(Request& r, const std::string& document) {
    try {
      r.sink(document);
    } catch (...) {
      // A failing sink must not take the service down; the host owns its end.
    }
  }

  void send(Request& r, wire::Event event) {
    event.request_id = r.start.request_id;
    event.sequence = r.next_sequence++;
    event.emitted_at_unix_ms = unix_ms();
    std::string document = wire::encode(event);
    r.stream.accept(event);
    deliver(r, document);
  }

  // Exactly one receipt per request. If the planned receipt cannot be
  // encoded (a bug), a minimal failure receipt is sent instead.
  void finish(Request& r, Outcome out) {
    wire::Receipt receipt;
    receipt.request_id = r.start.request_id;
    receipt.terminal_sequence = r.next_sequence++;
    receipt.completed_at_unix_ms = unix_ms();
    receipt.status = out.status;
    receipt.finish_reason = out.finish_reason;
    receipt.output_text = out.output_text;
    const int64_t prompt = static_cast<int64_t>(r.prompt.size());
    receipt.usage = wire::Usage{prompt, out.completion_tokens, prompt + out.completion_tokens};
    receipt.metrics = out.metrics;
    const char* route = options.max_sequences > 1 ? "batch_generator" : "direct_single_sequence";
    receipt.execution = wire::Execution{out.backend, route, out.plan_id, {}, false, std::nullopt};
    receipt.failure = out.failure;
    std::string document;
    try {
      document = wire::encode(receipt);
    } catch (const std::exception& error) {
      receipt.status = "failed";
      receipt.finish_reason = "error";
      receipt.output_text.reset();
      receipt.metrics = wire::Metrics{};
      receipt.failure = failure("receipt-error", r.sent_text.empty() ? "running" : "partial_output", false,
                                std::string("could not encode the receipt: ") + error.what());
      document = wire::encode(receipt);
    }
    r.stream.accept(receipt);
    deliver(r, document);
  }

  void forget(const Request& r) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = active.find(r.start.request_id);
      if (it != active.end() && it->second.get() == &r) active.erase(it);
    }
    idle_cv.notify_all();
  }

  ServiceOptions options;
  std::atomic<size_t> service_limit;
  std::atomic<bool> budget_draining{false};
  std::atomic<bool> policy_dirty{false};
  std::atomic<uint32_t> live_max_active_chats{1};
  const std::shared_ptr<ByteBudget> ram, ssd;
  RuntimeGovernor governor;
  ConversationCache conversations;
  ServiceLoadStats service_load_stats;
  mutable std::mutex stats_mutex;
  ServiceStreamStats cached_stream_stats;
  uint64_t prev_stream_bytes_loaded = 0;
  double prev_stream_io_seconds = 0.0;
  double prev_stream_stall_seconds = 0.0;
  bool last_enable_mtp = false;
  std::vector<std::unique_ptr<LoadedModel>> models;
  std::mutex mutex;
  std::condition_variable cv, idle_cv;
  std::deque<std::shared_ptr<Request>> queue;
  std::vector<std::shared_ptr<Request>> running;  // started and not yet terminal
  std::map<std::string, std::shared_ptr<Request>> active;  // admitted and not yet terminal, by request_id
  bool draining = false;
  bool stopping = false;
  std::thread worker;
};

Service::Service(ServiceOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}
Service::~Service() = default;
ServiceImageGeometry Service::image_geometry(std::string_view id, std::string_view revision,
                                             std::string_view artifact_digest, std::string_view adapter_id,
                                             int width, int height) const {
  return impl_->image_geometry(id, revision, artifact_digest, adapter_id, width, height);
}
void Service::start(std::string_view document, EnvelopeSink sink, std::span<const uint8_t> rgb) {
  impl_->start(document, std::move(sink), rgb);
}
void Service::control(std::string_view document) { impl_->control(document); }
void Service::wait_idle() { impl_->wait_idle(); }
bool Service::set_policy(const LokahiPolicy& policy) { return impl_->set_policy(policy); }
size_t Service::erase_namespace(std::string_view namespace_id) { return impl_->erase_namespace(namespace_id); }

ConversationCacheStats Service::conversation_cache_stats() const {
  return impl_->conversations.stats();
}

ServiceMemoryPeaks Service::memory_peaks() const {
  return {impl_->ram->peak(), impl_->ssd->peak(), peak_rss_bytes()};
}

ServiceLoadStats Service::load_stats() const { return impl_->service_load_stats; }

ServiceStreamStats Service::stream_stats() const { return impl_->stream_stats(); }

}  // namespace lokahi
