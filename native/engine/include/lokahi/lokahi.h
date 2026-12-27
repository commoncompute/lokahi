/*
 * Lokahi C ABI.
 *
 * Copyright (c) 2025-2026 Common Compute LLC.
 * Licensed under the PolyForm Noncommercial License 1.0.0; see LICENSE.
 *
 * All functions return 0 on success and a nonzero code on failure; call
 * lokahi_last_error() on the same thread for a description. A model handle
 * is not thread-safe; serialize calls per handle.
 */
#ifndef LOKAHI_H
#define LOKAHI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOKAHI_ABI_VERSION 2

typedef struct lokahi_model lokahi_model;

typedef struct {
  const char* backend; /* "auto", "cpu", or "metal"; NULL means "auto" */
  int32_t max_context; /* tokens; <= 0 means 4096 */
  int32_t prefill_chunk; /* tokens per prefill submission; <= 0 means 512 */
  int32_t cpu_threads; /* <= 0 means hardware concurrency */
} lokahi_load_options;

typedef struct {
  double prefill_seconds; /* admitted prompt to first token available */
  double decode_seconds;  /* first token to last token available */
  int32_t generated_tokens;
} lokahi_timing;

/* Optional paged KV policy. Limits apply per model. Zero denies allocation,
 * UINT64_MAX leaves the resource unlimited. File backing requires paged-f16
 * and an existing private directory on local SSD. */
typedef struct {
  const char* mode; /* paged-f16, tq2_5, tq3_5 */
  const char* backing_directory;
  uint64_t page_budget_bytes;
  uint64_t backing_budget_bytes;
} lokahi_kv_policy_v1;

typedef enum {
  LOKAHI_KV_SEALED_PAGES = 0,
  LOKAHI_KV_BACKING_FILES = 1,
  LOKAHI_KV_PRIVATE_ROWS = 2
} lokahi_kv_resource_v1;

int lokahi_model_load_paged_v1(const char* directory, const lokahi_load_options* options,
                               const lokahi_kv_policy_v1* policy, lokahi_model** out_model);
/* Call between model steps. A rejected reduction preserves the previous limit and all live leases. */
int lokahi_model_set_kv_budget_v1(lokahi_model* model, lokahi_kv_resource_v1 resource, uint64_t bytes);

/* Packed prefix spill uses an existing private SSD directory. Its byte ceiling
 * applies to unique packed payloads across cooperating writers and persists
 * across reopen. UINT64_MAX removes the ceiling. FP16 scratch leases have a
 * separate budget. A reduction below stored bytes leaves the ceiling intact. */
int lokahi_kv_set_spill_budget_v1(const char* directory, uint64_t bytes);
int lokahi_kv_get_spill_budget_v1(const char* directory, uint64_t* stored_bytes, uint64_t* limit_bytes);
/* Park committed cold pages between model steps. The model retains its store
 * until restored. A successful submission reports 1; an unavailable reader
 * or a resident sequence reports 0. Restore also works without prefetch. */
int lokahi_model_spill_prefix_v1(lokahi_model* model, const char* directory, uint64_t* parked_pages);
int lokahi_model_try_prefetch_prefix_v1(lokahi_model* model, int32_t* submitted);
int lokahi_model_restore_prefix_v1(lokahi_model* model);

/* Dynamic 3-axis governor policy (Memory <-> Storage <-> Speed) and live OS
 * telemetry. Decisions are pure functions of (policy, telemetry) and apply
 * safely between model steps without invalidating live leases. */
typedef enum {
  LOKAHI_OBJECTIVE_MAX_SPEED = 0,
  LOKAHI_OBJECTIVE_BALANCED = 1,
  LOKAHI_OBJECTIVE_MIN_RAM = 2,
  LOKAHI_OBJECTIVE_MIN_STORAGE = 3,
  LOKAHI_OBJECTIVE_CUSTOM = 4
} lokahi_policy_objective_v1;

typedef enum {
  LOKAHI_MEMORY_PRESSURE_NORMAL = 0,
  LOKAHI_MEMORY_PRESSURE_WARN = 1,
  LOKAHI_MEMORY_PRESSURE_CRITICAL = 2
} lokahi_memory_pressure_v1;

typedef enum {
  LOKAHI_THERMAL_NOMINAL = 0,
  LOKAHI_THERMAL_FAIR = 1,
  LOKAHI_THERMAL_SERIOUS = 2,
  LOKAHI_THERMAL_CRITICAL = 3
} lokahi_thermal_state_v1;

typedef enum {
  LOKAHI_KV_TIER_FP16 = 0,
  LOKAHI_KV_TIER_TQ3_5 = 1,
  LOKAHI_KV_TIER_TQ2_5 = 2
} lokahi_kv_tier_v1;

typedef enum {
  LOKAHI_DRAFT_NONE = 0,
  LOKAHI_DRAFT_PROMPT_LOOKUP = 1,
  LOKAHI_DRAFT_MTP = 2,
  LOKAHI_DRAFT_ANE = 3
} lokahi_draft_mode_v1;

typedef struct {
  uint64_t ram_budget_bytes; /* UINT64_MAX = unlimited */
  uint64_t ssd_budget_bytes; /* 0 = forbid NVMe spill and persistent ANE caches; UINT64_MAX = unlimited */
  lokahi_policy_objective_v1 objective;
  float w_ram;
  float w_ssd;
  float w_speed;
} lokahi_policy_v1;

typedef struct {
  uint64_t proc_available_memory_bytes;
  uint64_t process_rss_bytes;
  uint64_t live_ram_bytes;
  uint64_t live_ssd_bytes;
  lokahi_memory_pressure_v1 memory_pressure;
  lokahi_thermal_state_v1 thermal_state;
  double nvme_read_gb_s;
  int32_t has_live_os_telemetry;
} lokahi_telemetry_v1;

typedef struct {
  lokahi_kv_tier_v1 kv_tier;
  uint32_t fp16_tail_tokens;
  uint32_t max_video_frames;
  uint32_t max_video_pixels; /* 0 = model default */
  int32_t spill_cold_kv;
  int32_t drop_cold_kv;
  int32_t allow_ane_cache;
  lokahi_draft_mode_v1 draft_mode;
  int32_t admit_new_request;
  uint64_t effective_ram_budget_bytes;
} lokahi_governor_decision_v1;

/* Samples live OS memory availability, footprint, memory pressure, and thermal state. */
int lokahi_telemetry_sample_v1(lokahi_telemetry_v1* out_telemetry);

/* Evaluates safe between-step governor actions. If `telemetry` is NULL, live OS
 * telemetry is sampled automatically. */
int lokahi_governor_evaluate_v1(const lokahi_policy_v1* policy, const lokahi_telemetry_v1* telemetry,
                                lokahi_governor_decision_v1* out_decision);

int32_t lokahi_abi_version(void);
const char* lokahi_last_error(void);

int lokahi_model_load(const char* directory, const lokahi_load_options* options,
                      lokahi_model** out_model);
void lokahi_model_free(lokahi_model* model);

const char* lokahi_model_backend(const lokahi_model* model);
int32_t lokahi_model_vocab_size(const lokahi_model* model);
int32_t lokahi_model_position(const lokahi_model* model);
void lokahi_model_reset(lokahi_model* model);

/* Append tokens; copies the last token's logits into logits_out when it is
 * not NULL (vocab_size floats). */
int lokahi_prefill(lokahi_model* model, const int32_t* tokens, int32_t count, float* logits_out);
int lokahi_decode(lokahi_model* model, int32_t token, float* logits_out);

/* Greedy generation from the current position. Writes up to max_new tokens
 * and stores the count in *out_count. */
int lokahi_generate_greedy(lokahi_model* model, const int32_t* prompt, int32_t prompt_count,
                           int32_t max_new, int32_t stop_at_eos, int32_t* out_tokens,
                           int32_t* out_count, lokahi_timing* timing);

/* Seeded sampling with mlx_lm semantics: top-p, min-p and top-k filter the
 * untempered distribution, then a token is drawn with probability
 * proportional to exp(logit / temperature). */
typedef struct {
  float temperature; /* >= 0; 0 is greedy */
  float top_p;       /* (0, 1]; 1 disables */
  int32_t top_k;     /* >= 0; 0 disables */
  float min_p;       /* [0, 1]; 0 disables */
  uint64_t seed;
} lokahi_sampling;

/* Generation from the current position; `sampling` NULL is greedy. Generated
 * token i is drawn with noise keyed by (seed, i, token id), so a seed gives
 * the same tokens on every backend. Writes up to max_new tokens. */
int lokahi_generate(lokahi_model* model, const int32_t* prompt, int32_t prompt_count, int32_t max_new,
                    const lokahi_sampling* sampling, int32_t stop_at_eos, int32_t* out_tokens,
                    int32_t* out_count, lokahi_timing* timing);

/* The host reference sampler: one token from `vocab` logits at noise step `step`. */
int lokahi_sample(const float* logits, int32_t vocab, const lokahi_sampling* sampling, int32_t step,
                  int32_t* out_token);

/* Tokenizer for <directory>/tokenizer.json (Hugging Face format). */
typedef struct lokahi_tokenizer lokahi_tokenizer;

int lokahi_tokenizer_load(const char* directory, lokahi_tokenizer** out_tokenizer);
void lokahi_tokenizer_free(lokahi_tokenizer* tokenizer);

/* Encodes `length` bytes of UTF-8 text. Always stores the full token count in
 * *out_count; fails without writing ids when it exceeds `capacity`. */
int lokahi_tokenize(const lokahi_tokenizer* tokenizer, const char* text, size_t length,
                    int32_t add_special_tokens, int32_t* out_ids, int32_t capacity,
                    int32_t* out_count);

/* Decodes ids to UTF-8. Always stores the byte length (excluding the NUL) in
 * *out_length; fails without writing when length + 1 exceeds `capacity`. */
int lokahi_detokenize(const lokahi_tokenizer* tokenizer, const int32_t* ids, int32_t count,
                      int32_t skip_special_tokens, char* out_text, size_t capacity,
                      size_t* out_length);

/* The Lōkahi wire v1 service: the Common Compute boundary. Requests are
 * encoded `start` and `control` documents; the service answers with encoded
 * `event` and `receipt` documents (integrations/commoncompute/lokahi-wire-v1),
 * each validated before it is delivered, and exactly one receipt per request.
 *
 * config_json is a UTF-8 JSON object:
 *   {"models": [{"id", "revision", "artifact_digest", "adapter_id"?, "directory"}],
 *    "backend"?, "max_context"?, "kv_cache"?, "kv_page_layout"?, "kv_center_keys"?, "kv_orthogonal_sketch"?, "kv_fp16_tail"?,
 *    "kv_fp16_layers"?, "prefill_f32_inputs"?, "queue_limit"?, "max_sequences"?, "text_flush_ms"?,
 *    "ram_budget_bytes"?, "ssd_budget_bytes"?, "kv_page_budget_bytes"?, "kv_private_row_budget_bytes"?,
 *    "kv_backing_dir"?, "kv_backing_budget_bytes"?, "runtime_revision"?, "tuning"?}
 * max_sequences (default 1) is how many requests each model runs at once:
 * contiguous Metal reserves a context per slot and batches the forward pass.
 * Paged Metal allocates sealed pages as sequences grow and forwards each lane serially.
 * The service's RAM budget applies when loading and running models. The
 * request's max_runtime_memory_bytes can lower it during inference. The
 * accounting covers engine-owned inference allocations, including mapped
 * weights and Metal buffers. Requests with different limits run separately.
 * Each model's page budget covers its aligned sealed KV pages. The backing budget
 * covers its live file-backed FP16 page mappings in the configured directory.
 * ssd_budget_bytes caps these scratch files across the service. Durable packed
 * prefix stores use their separate persistent directory limits.
 * tuning is an object of Metal dispatch thresholds (`lokahi.lab tune`'s
 * output for this chip); unknown fields and values out of range fail the
 * create. Any tuning in range computes the same results up to rounding. */
typedef struct lokahi_service lokahi_service;

/* Receives one encoded event or receipt: `length` bytes of UTF-8 JSON, not
 * NUL-terminated. Called on a service thread, one call at a time per request;
 * it must not call back into the service. */
typedef void (*lokahi_envelope_fn)(void* context, const char* envelope, size_t length);

/* Version 1 supports the per-model enable_thinking and match_mlx_eos settings. */
int32_t lokahi_service_mlx_policy_version(void);

int lokahi_service_create(const char* config_json, size_t length, lokahi_service** out_service);

/* Admits a start document. Fails when the document is invalid or its
 * request_id is still in flight (no receipt can be addressed then); every
 * other outcome, rejection included, arrives on `sink`. */
int lokahi_service_start(lokahi_service* service, const char* request, size_t length, lokahi_envelope_fn sink,
                         void* context);

/* Queries the enabled model's RGB8 attachment size and image token count.
 * adapter_id may be NULL for an unadapted model. Output is written on success. */
int lokahi_service_image_geometry(const lokahi_service* service, const char* model_id, const char* revision,
                                  const char* artifact_digest, const char* adapter_id, int32_t width, int32_t height,
                                  int32_t* out_width, int32_t* out_height, int32_t* out_image_tokens);

/* Starts an image request with a packed RGB8 attachment. JSON describes the
 * already resized image. The service copies the bytes before returning. */
int lokahi_service_start_rgb(lokahi_service* service, const char* request, size_t length,
                             const uint8_t* pixels, size_t pixel_bytes, lokahi_envelope_fn sink, void* context);

/* Applies a cancel or drain control document. Cancelling an unknown or
 * finished request does nothing. */
int lokahi_service_control(lokahi_service* service, const char* control, size_t length);

/* Updates the running service's live RAM/SSD allocation policy (e.g. when the
 * Mac owner adjusts their Common Compute RAM slider) without restarting the
 * service or dropping active requests. Sets *out_unload_required to 1 if the
 * new RAM budget falls below the loaded models' resident weights. */
int lokahi_service_set_policy_v1(lokahi_service* service, const lokahi_policy_v1* policy,
                                 int32_t* out_unload_required);

/* Immediately wipes RAM keys, zero-overwrites, and unlinks all cached Warm and
 * Cold conversation KV state belonging to `namespace_id`. */
int lokahi_service_erase_namespace_v1(lokahi_service* service, const char* namespace_id, uint64_t* out_erased);

/* Sub-phase startup timings and weight residency breakdown recorded during
 * lokahi_service_create(). */
typedef struct lokahi_service_load_stats_v1 {
  double total_seconds;
  double checkpoint_open_seconds;
  double metal_compile_seconds;
  double weight_upload_seconds;
  double kv_alloc_seconds;
  double pso_warm_seconds;
  double tokenizer_seconds;
  uint64_t zero_copy_weight_bytes;
  uint64_t copied_weight_bytes;
  int32_t metal_binary_archive_hit;
  int32_t metal_metallib_hit;
} lokahi_service_load_stats_v1;

/* Reads the service's startup load breakdown. */
int lokahi_service_get_load_stats_v1(const lokahi_service* service, lokahi_service_load_stats_v1* out_stats);

/* Live tiered weight streaming and MoE ExpertCache telemetry. */
typedef struct lokahi_service_stream_stats_v1 {
  int32_t active;
  int32_t using_metal_io_queue;
  int32_t expert_row_pack_active;
  int32_t _reserved;
  uint64_t budget_bytes;
  uint64_t resident_weight_bytes;
  uint64_t total_weight_bytes;
  uint64_t expert_cache_slots;
  uint64_t expert_anchor_slots;
  uint64_t bytes_loaded;
  uint64_t expert_hits;
  uint64_t expert_misses;
  uint64_t wave_prefill_waves;
  double io_seconds;
  double stall_seconds;
  double overlap_saved_seconds;
} lokahi_service_stream_stats_v1;

/* Reads the service's live tiered weight streaming telemetry. */
int lokahi_service_get_stream_stats_v1(const lokahi_service* service, lokahi_service_stream_stats_v1* out_stats);

/* Cancels outstanding requests, delivers their receipts, and frees the service. */
void lokahi_service_free(lokahi_service* service);

#ifdef __cplusplus
}
#endif

#endif /* LOKAHI_H */
