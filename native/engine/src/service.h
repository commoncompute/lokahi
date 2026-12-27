// The engine side of the Common Compute boundary (Lōkahi wire v1).
//
// The host hands over encoded `start` and `control` documents and receives
// encoded `event` and `receipt` documents through a sink. Every document
// sent back has passed the codec's own validation and the per-request stream
// rules, so a bug here fails closed instead of reaching the host. The rules
// are: accepted first at sequence 0, sequences increasing, and exactly one
// terminal receipt.
//
// Requests run on a worker thread, in admission order, behind a bounded
// queue: one at a time (max_sequences 1, v1's batch size 1), or up to
// max_sequences at once per model, each in its own sequence of the model's
// KV caches, prefilled as it starts and then decoded with the others in one
// batched pass per step (continuous batching). Prompts are rendered with the
// model's chat template and tokenized at admission, so oversized requests are
// rejected before they are accepted. Text is streamed through TextStream
// (stop strings, no rewrites) and coalesced into one event per
// `text_flush_ms` rather than one per token.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "conversation_cache.h"
#include "governor.h"
#include "model.h"

namespace lokahi {

class Json;

// A model the service may run, and the identity a request must name exactly.
struct ServiceModel {
  std::string id;
  std::string revision;
  std::string artifact_digest;
  std::string adapter_id;  // empty accepts any
  std::string directory;   // Hugging Face snapshot (config, safetensors, tokenizer, chat template)
  std::optional<bool> enable_thinking;  // omitted leaves the snapshot's template default
  bool match_mlx_eos = false;           // honor tokenizer EOS and omit terminal EOS from completion usage
  bool accepts_rgb_images = false;      // load the snapshot's image encoder
};

struct ServiceOptions {
  std::vector<ServiceModel> models;
  std::string backend = "auto";
  int max_context = 4096;
  std::string kv_cache = "auto";  // LoadOptions::kv_cache
  std::optional<size_t> kv_page_budget_bytes, kv_backing_budget_bytes, kv_private_row_budget_bytes;
  std::string kv_backing_dir;
  std::string kv_spill_dir;      // Private local SSD directory for encrypted Cold conversation spill.
  bool conversation_cache = false;  // Enable multi-turn Warm RAM (+ Cold SSD when kv_spill_dir is set) caching.
  double conversation_ttl_seconds = 600.0;  // Idle TTL before cached Warm/Cold chats are securely erased.
  std::optional<size_t> ram_budget_bytes;  // Inference allocation ceiling across the service.
  std::optional<size_t> ssd_budget_bytes;  // Live SSD ceiling across the service.
  std::optional<size_t> ssd_reserve_bytes;  // Minimum SSD free-space reserve (defaults to 40 GiB).
  std::optional<size_t> max_resident_weight_bytes;  // Optional Plane B warm weight residency cap.
  int weight_prefetch_distance = 1;
  std::string expert_pack_path;  // Optional contiguous 4 KiB-aligned MoE expert-row pack path.
  bool build_expert_pack = false;
  std::string kv_page_layout = "standard";
  bool kv_center_keys = false;
  bool kv_orthogonal_sketch = false;
  bool kv_pack_512 = false;
  std::optional<bool> prefill_f32_inputs;
  std::optional<int> kv_fp16_tail;  // Recent accepted tokens to keep in FP16 with TurboQuant.
  int kv_fp16_layers = 0;        // See LoadOptions::kv_fp16_layers.
  int queue_limit = 8;           // requests that may wait behind the running ones
  int max_sequences = 1;         // requests each model runs at once (0 = auto-size from RAM budget, capped at 16)
  double text_flush_ms = 50.0;   // coalescing interval for text_delta events
  std::string runtime_revision;  // 64 hex; when set, requests for another revision are rejected
  std::string metal_cache_dir;   // Optional persistent Metal binary archive directory.
  Tuning tuning;                 // LoadOptions::tuning

  // {"models": [{"id", "revision", "artifact_digest", "adapter_id"?, "directory",
  //              "enable_thinking"?, "match_mlx_eos"?, "accepts_rgb_images"?}],
  //  "backend"?, "max_context"?, "kv_cache"?, "kv_page_layout"?, "kv_center_keys"?, "kv_orthogonal_sketch"?, "kv_fp16_tail"?,
  //  "kv_fp16_layers"?, "prefill_f32_inputs"?, "queue_limit"?, "max_sequences"?, "text_flush_ms"?,
  //  "runtime_revision"?, "tuning"? (an object of Tuning's fields)}
  static ServiceOptions from_json(const Json& config);
};

// Receives each encoded event or receipt. Called from service threads, one
// call at a time per request; it must not call back into the service.
using EnvelopeSink = std::function<void(const std::string& envelope)>;

struct ServiceMemoryPeaks {
  size_t inference_bytes;
  size_t ssd_scratch_bytes;
  int64_t process_rss_bytes;
};

struct ServiceLoadStats {
  double total_seconds = 0.0;
  double checkpoint_open_seconds = 0.0;
  double metal_compile_seconds = 0.0;
  double weight_upload_seconds = 0.0;
  double kv_alloc_seconds = 0.0;
  double pso_warm_seconds = 0.0;
  double tokenizer_seconds = 0.0;
  size_t zero_copy_weight_bytes = 0;
  size_t copied_weight_bytes = 0;
  bool metal_binary_archive_hit = false;
  bool metal_metallib_hit = false;
};

struct ServiceStreamStats {
  bool active = false;
  bool using_metal_io_queue = false;
  bool expert_row_pack_active = false;
  size_t budget_bytes = 0;
  size_t resident_weight_bytes = 0;
  size_t total_weight_bytes = 0;
  size_t expert_cache_slots = 0;
  size_t expert_anchor_slots = 0;
  uint64_t bytes_loaded = 0;
  uint64_t expert_hits = 0;
  uint64_t expert_misses = 0;
  uint64_t wave_prefill_waves = 0;
  double io_seconds = 0.0;
  double stall_seconds = 0.0;
  double overlap_saved_seconds = 0.0;
};

struct ServiceImageGeometry {
  int width, height, tokens;
};

class Service {
 public:
  explicit Service(ServiceOptions options);  // loads every model, tokenizer and chat template
  ~Service();                                // cancels outstanding requests and delivers their receipts
  Service(const Service&) = delete;
  Service& operator=(const Service&) = delete;

  // Returns the model's RGB size and token count before the caller resizes an image.
  ServiceImageGeometry image_geometry(std::string_view id, std::string_view revision,
                                      std::string_view artifact_digest, std::string_view adapter_id,
                                      int width, int height) const;

  // Admits a start document. Throws wire::ContractError when the document is
  // invalid or its request_id is already in flight: no receipt can be
  // addressed then. Every other outcome, rejection included, reaches `sink`.
  void start(std::string_view document, EnvelopeSink sink, std::span<const uint8_t> rgb = {});

  // Applies a cancel or drain control; throws wire::ContractError when the
  // document is invalid. Cancelling an unknown or finished request does
  // nothing, so cancellation is idempotent. Drain refuses new requests and
  // lets admitted ones finish.
  void control(std::string_view document);

  // Blocks until nothing is queued or running.
  void wait_idle();

  // Updates the live RAM/SSD allocation policy between steps without dropping active chats.
  // Returns true if the new RAM budget is below loaded model weights (unload required).
  bool set_policy(const LokahiPolicy& policy);

  // Securely wipes and erases all cached Warm/Cold KV state for `namespace_id`.
  size_t erase_namespace(std::string_view namespace_id);

  // Live Warm RAM and Encrypted Cold SSD conversation cache counters.
  ConversationCacheStats conversation_cache_stats() const;

  // Diagnostic only. The process RSS is measured separately from reservations.
  ServiceMemoryPeaks memory_peaks() const;

  // Sub-phase startup timings and zero-copy weight metrics from service creation.
  ServiceLoadStats load_stats() const;

  // Live tiered weight streaming and MoE ExpertCache telemetry.
  ServiceStreamStats stream_stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace lokahi
