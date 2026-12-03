# Lōkahi v2 Build Plan — All-Silicon Code, VLM & Video Inference Engine

Lōkahi is the primary Apple Silicon LLM/VLM/video inference engine for Common
Compute, with `mlx-swift-lm` serving as the automatic fail-closed backup in the
provider app. Every phase in this plan follows [`AGENTS.md`](../AGENTS.md),
[`PERFORMANCE_CONTRACT.md`](PERFORMANCE_CONTRACT.md), and the empirical
promotion rules in [`IMPROVEMENT_LOOP.md`](IMPROVEMENT_LOOP.md).

---

## 1. Core Architectural Objectives

1. **Dynamic 3-Axis Runtime Control (`Memory ↔ Storage ↔ Speed`):**
   Move memory/storage governance from the Python MLX layer into the C++20
   engine (`native/engine`) so a single live policy (`ram_budget_bytes`,
   `ssd_budget_bytes`, `objective: max_speed | balanced | min_ram | min_storage`
   or continuous weights `(w_ram, w_ssd, w_speed)`) steers KV precision, RAM vs
   NVMe residency, video frame budget, speculative depth, and compute-unit
   placement at every step boundary without dropping active requests.
2. **Paged Radix KV Cache + Native TurboQuant Compression:**
   Replace contiguous per-slot FP16 `k_cache`/`v_cache` (`metal_decoder.mm:160`)
   with 64-token zero-copy pages (`MTLStorageModeShared`), combining a small
   FP16 sink + rolling local tail with **data-oblivious 3.5-bit and 2.5-bit
   TurboQuant** (randomized Walsh-Hadamard + Beta Lloyd-Max centroids + 1-bit
   QJL inner-product residual) and NVMe prefix snapshotting. Essential for both
   64k–128k repository contexts and 15–30 minute multi-frame video sessions.
3. **True All-Silicon Execution — All 6 Hardware Blocks (M1 through M6 Ultra):**
   Assign each Apple Silicon block to concurrent work that respects the shared
   unified-memory bandwidth roofline:
   - **Metal GPU (`simdgroup_matrix` on M1–M4; Metal 4 Neural Accelerators on M5/M6):**
     Main decode, TurboQuant Flash Attention, batched speculative verification,
     3D temporal vision patch tubes (`Conv3d`), and long-context/video prefill.
   - **CPU P-Cores + AMX / ARM SME/SME2 (M4–M6):**
     Overlapped tokenization, radix KV lookup, n-gram prompt-lookup drafting,
     JSON/AST grammar bitmasks, and parallel execution of cold streamed MoE
     experts via Accelerate/SME without inflating Metal's working set.
   - **Apple Neural Engine (16-core & M6/Ultra 32-core):**
     Isolated static-shape sidecar for a small speculative draft model
     (0.5B–1B), embeddings/reranking, or thermal-throttled fixed-tile prefill.
     Disabled on disk when `min_storage` forbids persistent ANE compile caches.
   - **Hardware Media Engine (`VideoToolbox` H.264 / HEVC / ProRes / AV1 ASICs — dual on Max, quad on Ultra):**
     Hardware-decodes bounded `.mp4`/`.mov` video streams at 1,000+ fps directly
     into Unified Memory `CVPixelBuffer` (`IOSurface`) backed by zero-copy
     `MTLTexture`s—feeding Metal's 3D temporal vision patch projection without
     touching CPU cores or GPU shaders during decode.
   - **NVMe SSD (`fcntl(fd, F_NOCACHE, 1)` Direct I/O):**
     Deterministic, UBC-bypassing async `pread`/`pwrite` for spilled Radix KV
     prefix/video blocks and double-buffered cold MoE expert/layer streaming.
   - **Thunderbolt 5 RDMA (macOS 26.2+ Scale-Out):**
     Optional tensor-parallel all-reduce across 2–4 Macs for 400B+ models.
4. **Archetype-Parameterized Kernels (`[[function_constant]]`), Not Per-Model Copy-Paste:**
   Specialize the 5 block archetypes (Dense GQA, Hybrid Gated DeltaNet, Sparse
   MoE, Latent/Sparse MLA+DSA, Vision/Video Patch+Window) at
   `MTLComputePipelineState` load time via Metal `[[function_constant]]`s,
   reserving bespoke mega-fusions for the 4 highest-bandwidth seams.

---

## 2. Target Commercial Model Matrix (What Lōkahi Optimizes For)

Prioritize models with real B2B API revenue on Common Compute's Mac fleet over
tiny hobbyist chat benchmarks:

| Fleet Tier | Priority LLMs (Coding & Reasoning) | Priority VLMs (OCR, UI & Video Analysis) | Key Block Archetypes Required |
|---|---|---|---|
| **8–24 GB** *(M1–M6 Base, Unlocked by TurboQuant)* | `qwen3.5-9b`, `qwen2.5-coder-7b`, `gemma-4-12b`, `qwen3-embed-0.6b`, `qwen3-reranker-0.6b` | `glm-ocr` (1.25 GB), `olmocr-2-7b` (5.6 GB), `qwen3-vl-4b/8b` *(short-clip video + UI)* | Dense GQA, `qwen3_5` GDN, `qwen2_5_vl` / `qwen3_vl` 3D M-RoPE, `glm_ocr`, `gemma4_unified_vision` |
| **32–48 GB** *(Pro / Max)* | `qwen3-coder-30b` (A3B), `glm-4.7-flash`, `gemma-4-26b-a4b`, `qwen3.8-27b`, `devstral-small-2-24b`, `gpt-oss-20b` | `fara1.5-9b` (UI agent), **`qwen3-vl-30b-a3b`** *(Lōkahi exclusive fast long-video MoE)* | `qwen3_moe`, `glm4_moe_lite` (MLA), `gemma4` MoE, `gpt_oss` MXFP4, `qwen3_vl_moe` + temporal tubes |
| **64–128 GB** *(Max / Studio)* | `qwen3-coder-next` (80B-A3B), `qwen3.6-35b-a3b`, `gpt-oss-120b` | **`qwen3.8-27b-vision-8bit`** *(flagship long-video GDN)*, `gemma-4-31b-vision`, `mistral-small-4-119b` | `qwen3_next` GDN+MoE, `qwen3_5_moe`, `gpt_oss`, `mistral3` VLM |
| **192–512 GB** *(M3 / M5 Ultra & TB5 Cluster)* | `deepseek-v4-flash-0731`, `deepseek-v3.1`, `qwen3-coder-480b`, `qwen3-235b-a22b` | `glm-5.3-flash` (`glm5_next`), `deepseek-v4-flash-vision` *(+ optional `InternVL3.5` MIT)* | `deepseek_v4` + `glm5_next` / `glm_moe_dsa` (Indexed Sparse Attention + MLA) |

---

## 3. Loop + Graph Engineering Workflow for Development

Build every phase below using an **outer deterministic graph** wrapping **inner
empirical loops**:

- **Outer Graph (Deterministic Gates):**
  1. **Contract & Oracle Freeze:** Define C++ header, wire schema, and
     independent NumPy/MLX reference oracle (`src/lokahi/oracles/`) first.
  2. **Isolated Feature Worktrees:** Parallel lanes get exclusive writable file
     globs (`turboquant.*`, `kv_paged.*`, `governor.*`, `metal4_mpp.*`,
     `video_ingest.*`, etc.) so `decoder.cpp` and `metal_decoder.mm` stay clean.
  3. **Hard Correctness Gate:** `cmake` Release build -> `lokahi_engine_tests` ->
     `LOKAHI_TEST_BACKENDS=cpu,metal pytest` (2e-4 relative tolerance + exact
     greedy token parity + NaN-poisoned unused buffer checks) -> `compileall` ->
     `git diff --check`.
  4. **Hardware Roofline Attribution:** `lokahi profile` + `benchmarks/attribution.py`
     ranks sections by `recoverable_seconds = actual_time - min_bytes / peak_bw`.
- **Inner Loop (`python -m lokahi.lab`):**
  - Fresh context per iteration fed only: (a) top bottleneck section, (b) candidate
    source file, and (c) append-only history of prior wins & rejected diffs.
  - Interleaved warm A/B runs (3 warmups, >=10 pairs, fresh-process replication)
    judging Pareto improvements across `(decode_tok_s, prefill_tok_s, peak_ram_bytes, ssd_bytes)`
    with zero accuracy regression.

---

## 4. Phased Implementation Plan

### Phase 1: Workspace Hygiene & Commercial Coding/VLM/Video Scoreboard
**Goal:** Align repository layout and benchmarks around real Common Compute
workloads before touching hot-path memory management.

- **Deliverables:**
  - Organize `docs/` into clear subdirectories (`docs/architecture/`,
    `docs/design/`, `docs/experiments/`, `docs/evidence/`, `docs/release/`) and
    move legacy MLX-only Python experiments cleanly under `src/lokahi/legacy_mlx/`
    or `src/lokahi/backends/` while keeping all `2,583+` tests green.
  - Extend `benchmarks/scoreboard.py` and `benchmarks/commoncompute_model_ladder.py`
    with a **Code, OCR & Video Matrix**:
    1. **Shared-Prefix Repo Edit:** 16k–64k shared prefix + 512-token diff turn
       (measures TTFT cache reuse + speculative code acceptance).
    2. **Parallel Best-of-4 Shared Prefix:** 4 sequences over 1 shared prefix.
    3. **Structured Tool-Call / JSON Generation:** Grammar-constrained output.
    4. **VLM Document OCR:** High-res page image + Markdown table extraction.
    5. **Multi-Frame Video Timestamp Grounding:** 64–256 sampled frames (`temporal_patch_size = 2`) + multi-turn timestamp QA.
- **Exit Gate:** All existing C++/Metal/Python suites pass; scoreboard produces
  baseline JSON for M-series host against `mlx-lm` `0.32.2` / `mlx-vlm`.

---

### Phase 2: Block-Paged Radix KV Cache & Native TurboQuant
**Goal:** 4.5x–6.5x KV RAM & bandwidth reduction with lossless/near-lossless
retrieval for 128k code contexts and 15–30 minute video transcripts/frames.

- **New Modules (keep `metal_decoder.mm` modular):**
  - `src/lokahi/oracles/turboquant.py` — Exact Python/NumPy reference for
    seeded sign-flip + Walsh-Hadamard ($R = H D$), Beta-distribution Lloyd-Max
    codebooks (`2-bit`, `3-bit`, `4-bit`), and 1-bit QJL residual projection.
  - `native/engine/src/turboquant.{h,cpp}` — CPU reference + codebook tables +
    deterministic per-layer orthogonal seeds.
  - `native/engine/src/kv_paged.{h,cpp}` — `64-token` block-paged Radix KV tree
    in `16 KiB`-aligned `MTLStorageModeShared` memory, with:
    - Sink tokens (`4`) + configurable rolling FP16 tail (`32–256` tokens) so
      speculative draft/rollback never quantizes unaccepted tokens.
    - Automatic page sharing across sequences (Radix prefix tree — crucial when
      asking multiple questions about the same repo or same decoded video!) and
      across Gemma 4 `layer_kv_source` layers; single-buffer storage for `layer_k_eq_v`.
    - Content-addressed `F_NOCACHE` NVMe spill/restore for cold prefixes.
  - `native/engine/src/metal/turboquant_attention.metal` —
    - In-register 32-lane `simd_shuffle_xor` fast Walsh-Hadamard (`head_dim`
      `64/128/256`, zero threadgroup barriers) when packing graduated tail blocks.
    - **Query-rotated Flash Decode:** Rotate `q` once per head ($\tilde{q} = H D q$),
      score compressed `K` blocks via register LUT + `popcount` QJL residual,
      accumulate rotated `V` centroids, and inverse-rotate output once per head
      ($D H^T \text{out}$).
- **Exit Gate:**
  - Unbiased inner-product variance & attention output error match
    `oracles/turboquant.py` on generated fixtures.
  - Long-context needle-in-a-haystack, real-code edit, and multi-frame video
    timestamp parity at `3.5b` (quality neutral) and `2.5b` (`min_ram` mode).
  - Measured decode tok/s speedup at 32k+ context vs FP16 KV on Apple Silicon.

---

### Phase 3: Native C++ Dynamic Governor (`Memory ↔ Storage ↔ Speed`)
**Goal:** Unify weight residency, KV tiering, video frame admission, and
speculation under one real-time C++ controller.

- **New Modules:**
  - `native/engine/src/residency.{h,cpp}` — Zero-copy page-aligned weight capsule
    loader (`newBufferWithBytesNoCopy`) + fixed-size `F_NOCACHE` async `pread`
    double-buffered ring for cold layers and cold MoE experts.
  - `native/engine/src/governor.{h,cpp}` — Exposes `LokahiPolicy` in
    `include/lokahi/lokahi.h` and `lokahi-wire-v1`:
    - Hard budgets: `ram_budget_bytes`, `ssd_budget_bytes`.
    - Objective preset or continuous weights: `(w_ram, w_ssd, w_speed)`.
    - Live macOS telemetry: `os_proc_available_memory()`,
      `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`, `NSProcessInfo.thermalState`, and
      rolling NVMe `pread` bandwidth.
    - Safe between-step actions: shrink/grow FP16 tail, switch new KV pages
      between `tq3_5` and `tq2_5`, bound video spatial resolution / frame-batch
      chunk size to stay inside workspace budget, spill cold Radix KV pages to
      NVMe (or drop if `ssd_budget_bytes == 0`), adjust warm expert cache, and
      toggle draft policy (`ane_draft | mtp | prompt_lookup | none`).
  - `native/engine/src/grammar.{h,cpp}` — CPU-overlapped JSON schema / tool-call
    / FIM token-mask state machine writing into shared memory while GPU runs
    decoder layers.
- **Exit Gate:**
  - Deterministic tests proving `ram_budget_bytes` and `ssd_budget_bytes` are
    never exceeded under synthetic memory-pressure injection, with zero mid-pass
    invalidations or crashes.
  - `qwen3.5-9b`, `olmocr-2-7b`, and `qwen3-vl-8b` run 64k+ context cleanly
    inside a simulated 16 GB Mac budget (`ram_budget_bytes = 11 GiB`).

---

### Phase 4: All-Silicon Compute Lanes (Metal 4, SME, ANE, VideoToolbox, TB5)
**Goal:** Exploit all 6 Apple Silicon hardware blocks from M1 to M6 Ultra.

- **4A — Metal 4 / M5 & M6 GPU Neural Accelerators (`native/engine/src/metal/metal4_mpp.mm`):**
  - Runtime chip-capability detection (`Apple10` / M5+ GPU family + Metal 4 SDK).
  - Add `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d` / `MTLTensor`)
    kernels for prefill GEMM, vision/video patch & tower GEMMs, MoE grouped
    projections, and batched speculative verify, including native **FP8 (`E4M3`)
    and `INT4`** scale-factor paths, while keeping M1–M4 on `simdgroup_matrix`.
  - Include regression shapes guarding against the M5/M6 split-K bf16 edge case
    (`K = 12288`, unaligned M/N).
- **4B — CPU ARM SME / AMX Cold-Expert Lane (`native/engine/src/cpu_experts.{h,cpp}`):**
  - When MoE total weights exceed `ram_budget_bytes` (or GPU working-set limit),
    keep attention + shared/hot experts wired on Metal GPU and dispatch cold
    streamed experts concurrently on CPU AMX/SME (`Accelerate` / SME2 kernels),
    summing outputs in shared memory via `MTLSharedEvent`.
- **4C — Resident ANE Sidecar (`native/engine/src/ane_sidecar.{h,mm}`):**
  - Upgrade `native/ane` probes into an optional isolated worker process with
    launch self-test (compile -> dispatch -> readback -> numerical check;
    automatic fallback on failure).
  - Workloads: static-shape `0.6B` speculative drafter and `qwen3-embed-0.6b`
    running concurrently with GPU decode, plus thermal-throttled
    (`thermalState >= .serious`) chunked FFN prefill.
- **4D — Zero-Copy Hardware Media Engine Video Ingest (`native/engine/src/metal/video_ingest.mm`):**
  - Hardware-decode bounded `MP4/MOV/M4V` (H.264 / HEVC / ProRes / AV1) via
    `AVAssetReader` + `VideoToolbox` directly into `IOSurface`-backed
    `CVPixelBuffer`s at target `fps` / `max_frames`.
  - Bind `CVMetalTextureCache` zero-copy `MTLTexture`s directly into a fused
    Metal **YCbCr->RGB + bicubic smart-resize + normalize + temporal frame-pair
    (`temporal_patch_size = 2`) `Conv3d` patchify** kernel, streaming encoded
    video tokens in bounded frame chunks so 300-frame videos never allocate a
    giant uncompressed RGB tensor in RAM.
- **4E — Optional Thunderbolt 5 RDMA Tensor Parallelism (`native/engine/src/rdma_cluster.{h,mm}`):**
  - macOS 26.2+ TB5 RDMA all-reduce ring/mesh for splitting 200B–671B models
    across 2–4 Ultra/Max Macs with single-digit-microsecond latency.
- **Exit Gate:** Per-chip hardware evidence (`L2`–`L4` in `PERFORMANCE_CONTRACT.md`)
  showing positive end-to-end gain for each enabled accelerator path; any path
  that loses on a chip fingerprint stays off in that chip's dispatch table.

---

### Phase 5: Commercial Frontier LLM, VLM & Video Completeness
**Goal:** Full coverage of Common Compute's highest-revenue LLMs and VLMs,
especially models `mlx-swift-lm` cannot load.

- **New / Completed Model Capabilities:**
  1. **Video Temporal Grounding (`Qwen3-VL` / `Qwen3-VL-MoE` / `Qwen3.5` / `Qwen3.8-Vision`):**
     - Complete temporal tube packing (`temporal_patch_size = 2`), 3D
       Interleaved M-RoPE with real frame timestamps (`t` stride scaled by FPS),
       and `MM:SS` text-timestamp token alignment for `qwen3-vl-8b`,
       `qwen3-vl-30b-a3b`, and `qwen3.8-27b-vision-8bit` (cross-checked against
       Transformers' `Qwen3VLVideoProcessor` + `mlx-vlm`).
  2. **Indexed / DeepSeek Sparse Attention (`DSA`) + `glm5_next` & `deepseek_v4`:**
     - Add oracle (`oracles/deepseek_v4.py`, `oracles/glm5.py`), `2.4-bit` mixed
       quantization loader, and CPU + Metal kernels for `deepseek-v4-flash-0731`,
       `deepseek-v4-flash-vision`, `glm-5.3-flash`, and `qwen3.8-flash-next`.
  3. **Remaining VLM & OCR Backbones:**
     - Wire image & video inputs end-to-end through `service.cpp` and
       `lokahi-wire-v1`.
     - Add `glm_ocr` (`glm-ocr`), `gemma4_unified_vision` (`gemma-4-12b`), and
       validate `mistral3` VLM (`mistral-small-4-119b`).
     - Fuse flash-style tiled attention across Qwen2.5/3/3.5-VL and Gemma 4
       vision towers.
  4. **Chunked WY Prefill for Gated DeltaNet:**
     - Upgrade `qwen3_5` / `qwen3_next` long-context prefill (huge win for both
       `qwen3-coder-next` 64k repos and `qwen3.8-27b-vision` long videos).
- **Exit Gate:** Oracle parity (`<= 2e-4` rel) + real-checkpoint smoke & golden
  token/OCR/video-timestamp verification on pinned Common Compute revisions.

---

### Phase 6: Common Compute Swift XPC Primary + MLX Fallback Integration
**Goal:** Ship Lōkahi inside the signed Common Compute Mac provider app with
zero-downtime fallback to MLX.

- **Deliverables (`integrations/commoncompute/`):**
  - Extend `lokahi-wire-v1` and `lokahi-xpc` (`CLokahi`) with:
    - `LokahiPolicy` (`ram_budget_bytes`, `ssd_budget_bytes`, `mode`).
    - Multimodal image descriptors + bounded read-only video file descriptors
      (`fps`, `max_frames`, `max_pixels`), OpenAI `tools`/`tool_choice`, and
      streaming token + metering frames (`prompt_tokens`, `completion_tokens`,
      `cached_tokens`, `video_seconds`, `kv_compression_ratio`, `engine_used`).
    - `capabilities` handshake reporting exact `(model_type, modality, chip_fingerprint)`
      qualification status so the Swift runner immediately falls back to
      `MLXLLM` / `MLXVLM` on unsupported or unverified combinations, or on any
      pre-first-token error.
  - Ship `lokahi_bench` fleet canary mode so Common Compute can qualify new
    chip families (M1–M6) on real provider Macs before flipping Lōkahi to
    primary for that `(model_id, chip)` pair.
