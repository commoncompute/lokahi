# Lōkahi v2 Build Plan — All-Silicon Code, VLM & Video Inference Engine

The goal is to ship Lōkahi as Common Compute’s primary Apple Silicon inference
engine for text, images and video, with automatic fallback to `mlx-swift-lm` in
the signed provider app. Every phase in this plan follows [`AGENTS.md`](../AGENTS.md),
[`PERFORMANCE_CONTRACT.md`](PERFORMANCE_CONTRACT.md), and the empirical
promotion rules in [`IMPROVEMENT_LOOP.md`](IMPROVEMENT_LOOP.md).

## Progress on December 9, 2026

The [M1 experiment record](evidence/apple_m1_local_build_plan_20261207.json) includes
checkpoint revisions, worker and result hashes, fixture comparisons, and incomplete runs.
The current M1 build passed all four native suites and 3,036 CPU and Metal
Python tests, with 123 skips and 29 passing subtests. Skips include unsupported
formats and tests requiring separately staged artifacts. All six local Swift
XPC tests passed against the new library with both inference and private-row
caps enabled. The CPU-only build passed three native suites and 46 Python
tests, with 10 Metal fixtures skipped.

| Phase | Where it stands |
| --- | --- |
| 1 · Scoreboard | Complete for the Phase 1 exit gate. The M1 MLX baseline covers all five workloads. The rerun resolved the 16K code token divergence and preserved the failed edit scores. [Baseline results](evidence/apple_m1_phase1_mlx_baseline_20261203.json) |
| 2 · Paged KV and TurboQuant | Four live Metal sequences share sealed prefixes in the opt-in cache on generated dense and hybrid models. Both corrected precisions reproduced the 399-token historical edit. At 32K, corrected 2.5-bit returned the planted code when the depot was present and `UNKNOWN` when it was absent. Both matched every MLX FP16 output token through EOS. [Completed absent control](evidence/apple_m1_qwen3_4b_32k_checkpointed_absent_20261209.json) A checkpointed 536-token Qwen3.5 0.8B pair matched native and MLX FP16 on both answers with corrected 2.5-bit. Both packed precisions passed the four long-video timestamp questions. On one 32K Qwen3.5 4B run, corrected 2.5-bit used 5.20× less KV memory and decoded at 8.56 tokens/s versus 14.31 for contiguous FP16. The 128K packed code and retrieval checks, replicated speedup, and physical bandwidth comparison remain open. |
| 3 · Governor | The native allocator has separate byte limits for sealed pages and private FP16 rows. FP16 scratch mappings and the durable packed-prefix store have their own limits. The CPU hybrid decoder restores its recurrent state when page publication is refused. [Private-row limit and retry checks](evidence/apple_m1_private_kv_row_budget_20261209.json) Independent CPU workers contending for the last snapshot's worth of space admitted exactly one. Background prefix restore reproduced resident logits through 4K on the M1 and reduced returning latency in replicated 1K and 2K tests with four peer steps. The standalone service enforced RAM and SSD allocation limits on a generated 64K fixture on CPU and Metal. The cached Qwen3 4B 1K replies matched MLX text and usage with a 6 GiB cap. Whole-process policy, the three named 64K workloads, weight and expert residency, and fleet storage qualification remain open. [Standalone governor checks](evidence/apple_m1_standalone_runtime_governor_20261209.json) [Storage budget and restart checks](evidence/cpu_sealed_prefix_checkpoint_and_spill_budget_20261207.json) · [Restore measurements](evidence/apple_m1_background_prefix_restore_20261207.json) |
| 4 · Apple hardware | The M1 decoded generated H.264 and HEVC clips through VideoToolbox and read the selected IOSurfaces through Metal. End-to-end throughput and the remaining accelerator and multi-Mac lanes are open. |
| 5 · Model coverage | The Gemma 4 Unified CPU image projector matches the installed MLX-VLM implementation on generated weights. The local Qwen3-VL 2B checkpoint returned byte-identical movie and predecoded-frame features. Real Gemma 4 12B and the rest of the fleet matrix still need qualification. |
| 6 · Provider integration | The local Swift XPC fixture completed 100 streamed requests across five connections. A generated XPC test identified corrected Metal prefill per request. On four local 1K Qwen3 4B requests, the native service reported the expected plan, text and token counts. [Service results](evidence/apple_m1_corrected_metal_service_canary_20261209.json) Two archived signed staging GLM-OCR requests passed the hosted scorer and reference token counts. The supported page used Lōkahi and the out-of-range page used MLX. [Signed receipts rechecked December 9](evidence/signed_glm_ocr_canary_recheck_20261209.json) The governor candidate passed M1 CPU and Metal fixtures and its local Swift OCR check. [Candidate results](evidence/apple_m1_provider_runtime_governor_20261209.json) The exact governor candidate passed both local signed GLM-OCR routes. [Signed governor results](evidence/apple_m1_signed_provider_governor_20261209.json) Hosted qualification for the governor, other workloads, cancellation after visible output and the 24-hour fault soak remain open. [Swift bridge](../integrations/commoncompute/lokahi-xpc/README.md) |

### Qualification on a larger Mac

Use a reserved Apple Silicon Mac with the pinned snapshots on its internal SSD.
Keep the native artifacts and prerequisites local and verify their hashes before
the first measured run. Qualify each workload and chip independently.

1. Run the paired 128K target-present and target-absent retrieval cases against
   contiguous native FP16 and MLX FP16. Use the matching frozen prompt hashes
   and both corrected packed precisions. Score the planted code and `UNKNOWN`
   independently before comparing output tokens. Score both packed arms on the
   frozen 128K edit by applying the patch and comparing the resulting file.
   [Retrieval replay](IMPROVEMENT_LOOP.md#phase-2-needle-retrieval) ·
   [Edit replay](IMPROVEMENT_LOOP.md#phase-2-historical-code-edit)
2. Run the matched interleaved decode comparison at 32K and 128K on the
   verified checkpoint. Save both fresh-process replicas, errors, dispatch
   counts and peak memory. Promote only configurations that meet the
   performance contract. [Decode protocol](IMPROVEMENT_LOOP.md#phase-2-decode-at-32k-and-above)
3. Qualify the 64K memory-governor workloads separately. Measure whole-process
   memory and the storage budget under pressure with the limits configured
   explicitly. Extra physical memory on the test Mac does not verify the
   simulated 11 GiB limit.
4. Treat signed provider qualification as a separate run. Build and pin the
   tested candidate, exercise fallback, cancellation and usage receipts on an
   allowlisted provider, and complete the 24-hour fault soak before wider
   rollout. The current signed text pilot caps context at 2,048 tokens.
   [Provider acceptance](PERFORMANCE_CONTRACT.md#common-compute-canary)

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

The [Phase 1 baseline runbook](IMPROVEMENT_LOOP.md#phase-1-code-ocr-and-video-baseline)
documents the local MLX controls and workload scores. The architecture
specifications and four waves of hardware evidence now live in
[`docs/architecture/`](architecture/) and [`docs/evidence/`](evidence/).
The custom Python MLX adapters and disk-cache helpers live in
[`src/lokahi/legacy_mlx/`](../src/lokahi/legacy_mlx/). The previous Python
module paths resolve to the same implementations and share their loader state.

On the M1, the corrected 16K Gemma 3 1B code baseline produced identical
tokens from cold and reused prefixes in all five measured pairs. Both
paths scored 0/5 exact edits. The Qwen3 4B tool-call baseline produced
5/5 exact calls. Qwen3-VL 2B scored 120/120 OCR cells and 5/10 timestamps
on the short video baseline. On the four-lane 4K code baseline, all
five cold/reused pairs matched token for token. None of the four lanes
produced the reference edit in any repetition. The saved generations,
including the original 16K divergence at output token 23, were rescored
against the fixture specification.
[M1 MLX baseline for all five workloads](evidence/apple_m1_phase1_mlx_baseline_20261203.json)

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

**Status on December 9, 2026.** Phase 2 is open.

| Exit requirement | Evidence so far | Remaining check |
| --- | --- | --- |
| Packing and attention correctness | The repaired Metal packer passed page readback. All four generated absent-target cases agreed with CPU and NumPy, including the cases that previously returned a wrong answer. [M1 readback and answer margins](evidence/apple_m1_sparse_value_correction_20261206.json) · [CPU and NumPy checks](evidence/cpu_nonzero_value_correction_20261206.json) | Qualify task answers on real checkpoints at the target lengths. |
| Long-context answer quality | Corrected 2.5-bit Qwen3 4B matched MLX FP16 on both 32K retrieval answers. [Absent control and reference tokens](evidence/apple_m1_qwen3_4b_32k_checkpointed_absent_20261209.json) On the two long Gemma 4 E2B timelines, FP16 and both repaired packed modes each scored 4/4 within one second. Each packed mode matched FP16 tokens on 3/4 answers. Paged FP16 reproduced the 128K reference edit. [32K retrieval](evidence/apple_m1_corrected_32k_retrieval_2_5_20261206.json) · [Video answers and packed frame coverage](evidence/apple_m1_corrected_gemma4_video_20261206.json) · [128K controls](evidence/apple_m1_128k_edit_retrieval_and_32k_matrix_20261206.json) | Score both packed precisions on the 128K edit and the 4B target-present and target-absent retrieval pair. |
| Faster decode at 32K or longer | Sharing the immutable weights allowed ten matched pairs to finish on the M1. Contiguous Metal FP16 decoded at a median 14.31 tokens/s and corrected 2.5-bit at 8.56. The paired ratio was 0.596 (95% bootstrap interval 0.575–0.618). The packed arm matched 74/80 top tokens and used 206,438,400 bytes of KV against a 1,073,741,824-byte FP16 equivalent. The reversed replica stopped before measurement at the session time limit. [December 7 timings and counts](evidence/apple_m1_local_build_plan_20261207.json) · [December 6 memory guard](evidence/apple_m1_corrected_paired_decode_32k_partial_20261206.json) | Demonstrate a replicated full-decoder speedup over contiguous FP16 on the same inputs. |

The corrected layout projects 5.02–5.20× smaller KV allocations at 2.5-bit
and 3.93× at 3.5-bit across seven local model configurations at 32K. The
3.5-bit projection falls short of the 4.5× storage objective. The bandwidth
objective still requires a hardware measurement.
[Allocation calculations and native checks](evidence/cpu_channel_value_correction_20261206.json)

Xcode Instruments returned physical GPU read and write bandwidth samples on
this M1 during a generated Metal fixture. They are device-wide counters. The
32K comparison above did not collect them. On the separate centered-key
fixture, using FP32 projection inputs reduced maximum logit error relative to
peak from 4.25% to 1.02% for two query heads per KV head, and from 2.13% to
0.58% for three. The same inputs produced the same greedy tokens throughout.

On the 32,768-token Qwen3 4B retrieval prompt, the corrected 2.5-bit layout
returned `1883`, matching all five archived contiguous FP16 output tokens.
Two fresh FP16 attempts with the same executable stopped during prefill when
system-wide free memory dropped below the 20% guard.
The earlier centered 2.5-bit layout missed the code. All 18 tokens of the
named record were on packed pages. The decoder's end-of-generation
sequence KV allocation was 5.24× smaller than its logical FP16 equivalent.
The retrieval run used the corrected-value build that preceded the separate
zero-norm repair. The long-video replay tested the build with that repair.
[32K answer, packed range and native byte counters](evidence/apple_m1_corrected_32k_retrieval_2_5_20261206.json) ·
[FP16 stop records](evidence/apple_m1_contiguous_32k_retrieval_admission_20261206.json)

On the matching 32K target-absent prompt, the contiguous FP16 control
stopped at 18% system memory free. Grouping the work into 128-token
command buffers exposed 1,280 completed tokens before the guard stopped
the retry. File-backed paged FP16 reached 29,952 tokens in 327 seconds
before free memory fell to 19%. All three attempts ended during prefill.
[32K memory guards, progress traces and generated grouping control](evidence/apple_m1_qwen3_4b_32k_fp16_retrieval_controls_20261207.json)

An independent layerwise MLX FP16 reference completed both 32K prompts
on the 16 GiB M1. The register pair differs at a single depot-name token.
It returned `1883` when the named depot was present and `UNKNOWN` when
absent, including the expected end tokens. The first-token log odds for the
code versus `UNKNOWN` changed from +33.79 to −12.44. Each arm finished in
about 332–333 seconds with peak MLX allocations of 2.53 GiB. On generated
weights and the matched 1K real inputs, layerwise and ordinary MLX agreed
on the tokens and first-token scores. The 32K corrected 2.5-bit native
positive matches all five MLX tokens. The matching corrected 2.5-bit Metal run stopped after 18,500 of 32,768
prompt tokens, when system memory free fell to 19% against the 20% guard.
The checkpoint-capable worker subsequently resumed from token 2,052 and saved
27,652 of the 32,768 prompt tokens. The internal SSD reserve stopped the next
interval before generation. All 433 page payloads in the latest checkpoint
and the hashes for every saved interval were verified. On December 9 the same
worker resumed from that checkpoint and returned `UNKNOWN` followed by EOS
(token IDs 51378 and 151645), exactly matching MLX FP16. All 18 tokens of the
renamed depot record were in the packed range at the first answer. Together
with the earlier `1883` result, this completes the 32K corrected 2.5-bit
present/absent comparison on this M1. The two native arms used different
binaries. This comparison measures answer quality.
[Completed 32K absent control](evidence/apple_m1_qwen3_4b_32k_checkpointed_absent_20261209.json) ·
[December 8 checkpoint and SSD stop](evidence/apple_m1_qwen3_4b_32k_absent_checkpoint_guard_20261208.json) ·
[Captured native progress](evidence/apple_m1_qwen3_4b_32k_corrected_absent_window_20261207.json) ·
[32K MLX controls, draft verification and matched short runs](evidence/apple_m1_qwen3_4b_32k_layerwise_mlx_retrieval_20261207.json)

The matched 1,024-token prompts also have ordinary MLX-LM timings. On Qwen3 4B,
MLX FP16 took 4.44 seconds with the depot present and 4.21 seconds with it
absent. Native Metal FP16 took 4.84 and 4.59 seconds. Corrected 2.5-bit Metal
took 15.27 and 14.97 seconds. All three returned identical tokens through EOS.
Each time covers one generation after model load. MLX used 128-token prefill
chunks and native Metal used 512.
[Archived timings and prompt hashes](evidence/apple_m1_qwen3_4b_1k_native_and_ordinary_mlx_timings_20261208.json)

Retrieval can now save a sealed KV prefix and resume it in a fresh process.
On generated Qwen3, Llama, Gemma 3 text, Qwen3.5, Qwen3.5 MoE and Qwen3-Next
weights, the bounded CPU runner reproduced all 512 first-token logits and
all 16 greedy tokens from uninterrupted decoding at both corrected
precisions. Hybrid checkpoints also restore each layer's convolution history
and DeltaNet state. Two equal-length variants can share a verified prefix
and keep independent result records. On the frozen 32K Qwen3
prompt pair, a first-layer checkpoint at token 16,324 preceded the changed
depot at index 16,369. Resuming each suffix reproduced the uninterrupted
final attention across all 32 query heads bit for bit. Maximum absolute
error against independent NumPy attention was below 1.5e-8. The 128K
register pairs at depths 10%, 50% and 90% also reproduced uninterrupted
first-layer attention at both precisions. Each frozen contrast changed
coordinates in the final attention, and all 12 comparisons stayed below
1.5e-8 against NumPy. On the local Qwen3.5 0.8B model, a 256-token
request resumed from 36 saved recurrent payloads and returned `UNKNOWN`
and the end token. Its full first-token logit vector matched uninterrupted
CPU execution. On a separate 536-token present/absent pair, corrected
2.5-bit Qwen3.5 0.8B reused one 196-token checkpoint for both suffixes.
It returned `5193` and `UNKNOWN`, matching the native and MLX FP16
reference tokens through EOS. All 19 depot-record tokens occupied packed
pages at the first answer. On generated Qwen3, both corrected precisions also matched every
first-token logit and every output token across two Metal checkpoint branches. On a separate 256-token Qwen3 4B CPU control,
corrected 2.5-bit generated 16 tokens explaining that the depot was absent.
The scorer required exactly `UNKNOWN`. On that same input, native Metal FP16
and ordinary MLX FP16 emitted the identical 16-token explanation and both
also missed exact match. The record at tokens 105–122 lay outside the packed
prefix. The full-model 32K target-absent row returned exactly `UNKNOWN`.
[Matched 256-token FP16 controls](evidence/apple_m1_qwen3_4b_256_absent_fp16_controls_20261209.json) ·
[Checkpoint and first-layer results](evidence/cpu_sealed_prefix_checkpoint_and_spill_budget_20261207.json)

The native CPU radix cache also passed a four-sequence prefix-sharing check.
Four live sequences shared the sealed pages of a 201-token prefix, appended
different suffixes and rejected draft tokens independently. Across paged FP16 and
both centered precisions, the largest absolute difference across all 12 attention
outputs was `1.49e-8` against NumPy. [Four-sequence CPU results and page counts](evidence/cpu_four_live_radix_sequences_20261206.json)

The Metal decoder also supports multiple sequence slots on a single loaded
model. The two-request M1 run exercised a returning Qwen3.5 4B sequence
while a peer decoded four tokens with the same weights.
[Metal restore and peer results](evidence/apple_m1_background_prefix_restore_20261207.json)

A layout with three-bit values and an average of 2.75 key bits projects
4.55–4.70× smaller KV allocations at 32K across the seven configurations.
With subtractive dithering, the median attention error on the 32K
first-layer retrieval trace was 1.02× the corrected 3.5-bit control. On
the short retrieval trace spanning all 36 layers, it was 1.21×. The edit
and video traces gave 1.56× and 1.11×. The experiment required at most
1.10× on each trace. The candidate stays outside the decoder.
[Allocation and fixed-input accuracy checks](evidence/cpu_adaptive_key_budget_20261206.json)

With the earlier centered layout on the M1, both
precisions passed the 8K retrieval case and the example-assisted 16K code
edit. At 32K, 3.5-bit passed retrieval and 2.5-bit missed. The 2.5-bit
answer named the correct depot but reached the 16-token cap before giving
any digits. Replaying the same prompt with FP32 prefill inputs produced
`UNKNOWN` and a stop token at 2.5-bit. FP16 and 3.5-bit again returned the
correct code. [8K and 32K retrieval answers](evidence/apple_m1_qwen3_4b_retrieval_centering_20261205.json)
In the scored 32K prompt, the named record falls between `207` and `6`
in a neighboring depot's code. The retrieval runner now accepts
`--align-needle` for a matched comparison. On this prompt it moves the
identical 18-token record from position 16,361 to 16,363 and preserves
every other token. The reported 32K scores use the original placement.
Across the final 16 queries of that full prompt, the median first-layer
attention error relative to FP16 changed from 0.9038 to 0.9037 at
2.5-bit and from 0.31226 to 0.31227 at 3.5-bit. Moving the record
preserved the large first-layer error at 2.5-bit. Its effect on the
full decoder's 32K answer still needs a generation run.
[32K attention results for both placements](evidence/cpu_qwen3_4b_32k_record_boundary_attention_20261205.json)

On 383-token crops of both placements, native CPU FP16 and both centered
precisions returned `1883` with identical five-token output, including
the end token. All 18 tokens of the target record were on compressed
pages in each packed run. Splitting the neighboring code by itself did
not reproduce the 32K miss on the shorter input.
[Matched CPU generations for both placements](evidence/cpu_qwen3_4b_retrieval_record_boundary_20261205.json)

The 64-frame long-video control scored 0/4 even in contiguous FP16. At 128 and 256
sampled frames, contiguous FP16 and both centered precisions each scored
0/4 at each frame count. MLX-VLM reproduced the native FP16 output tokens
on all eight of the 128- and 256-frame questions.
The Qwen3.5 4B replay at 64 frames also scored 0/4 in MLX,
contiguous Metal FP16 and both centered packed modes.
On Qwen2.5-VL 3B at 64 frames, all three native modes answered
`0` on all four questions and scored 0/4. An independent MLX CPU
FP16 run reproduced the answer and end token on all four questions.
On the same 64 sampled frames per clip, the Gemma 4 E2B MLX FP16 reference
scored 4/4. Native Metal FP16 reproduced all four answers token for token.
With experimental 512-wide packing enabled, 2.5-bit scored 3/4 without key
centering and 4/4 with centering. The first 15-minute answer improved from
`04:13` to the correct `03:45`. At 3.5-bit both settings scored 4/4.
Both centered modes returned `09:22` for an onset at 9 minutes 22.5 seconds,
where FP16 returned `09:23`. Every packed answer had all 64 tokens of the
onset frame on compressed pages. [Matched M1 video results](evidence/apple_m1_gemma4_video_centering_20261205.json)

On the M1, the native build used for these video rows passed all four
CTest suites, including paged Metal attention and SSD spill. The repository
Python run with CPU and Metal enabled finished with 2,849 tests passed,
123 skipped and 29 subtests passed.

Remaining checks include correct packed 128K retrieval and editing and a
measured 32K+ decode speedup over contiguous FP16.
An offline rescore verified the planted record and question in 17 saved
prompts, then decoded 48 M1 generations across four checkpoints.
[Prompt hashes, decoded answers and cache coverage](evidence/apple_m1_retrieval_register_rescore_20261206.json)
The two 128K prompts differed at just token 65,520. The renamed depot
retained its four-digit code and all 19 record tokens were packed in
both precisions. On the 256-token 4B pair, FP16 and both packed modes
answered both questions correctly.
[Matched present and absent controls](evidence/apple_m1_matched_retrieval_controls_20261206.json)

At 1,024 tokens on Qwen3 4B, contiguous FP16 and both corrected packed
precisions returned `1883` when the queried depot was present and `UNKNOWN`
when it was absent. Both packed modes matched every FP16 output token on
both prompts. All 18 record tokens were on cold pages at the final prompt
query. An independent rescore checked the stored prompt, generated token
IDs and cache coverage. The 32K MLX FP16 pair now scores 2/2. The native
32K packed pair and 128K 4B retrieval checks remain open.
[1K corrected retrieval pair](evidence/apple_m1_qwen3_4b_corrected_retrieval_pair_1k_20261207.json)

The smaller Qwen3.5 0.8B contiguous Metal FP16 control scored 1/2 on the
original 131,072-token midpoint pair. It returned `5193` on both prompts.
Changing the depot name on the record should have changed the second answer
to `UNKNOWN`. [Matched M1 retrieval results](evidence/apple_m1_qwen35_08b_128k_fp16_retrieval_20261205.json)
Shortening those same two registers to 248 and 536 tokens kept the
question, the code and the one-token depot rename fixed. On CPU, native
FP16, both centered precisions and independent MLX-LM FP16 returned
`5193` and `UNKNOWN` at each length. Every output token matched. At
248 tokens the named record was still in FP16. At 536 tokens all 19 of
its tokens were on compressed pages in both packed modes.
[Matched register crops and first-token scores](evidence/cpu_qwen35_08b_matched_128k_crops_20261205.json)

On the full 131,072-token target-present prompt, centered 3.5-bit also returned `5193`
and matched all five FP16 tokens, including the terminator. All 19
record tokens were on compressed pages. At the end of generation, 385.17
MiB of aligned KV page allocations gave a 3.99× reduction from logical
FP16. The single prefill took 6,278 seconds at 3.5-bit and 484 seconds
at FP16. [128K centered 3.5-bit answer](evidence/apple_m1_qwen35_08b_128k_centered_3_5_present_20261205.json)

On the identical target-present input, centered 2.5-bit returned `5559`.
It diverged on the second output token. Two other depots in the register,
`00944` and `03499`, had that code. All 19 tokens of the requested depot's
record were packed. The aligned page allocation was 289.27 MiB, a 5.31×
reduction from logical FP16. The single prefill took 6,161 seconds.
[128K centered 2.5-bit answer and decoded register](evidence/apple_m1_qwen35_08b_128k_centered_2_5_present_20261205.json)

On the 128K absent-target prompt, centered 3.5-bit reproduced all five FP16
output tokens. Both returned `5193` when the expected answer was `UNKNOWN`.
Across the present and absent prompts, each scored 1/2. All 19 tokens of the
renamed record were on compressed pages in the packed run. Centered
2.5-bit returned `5435` on the absent prompt and scored 0/2 across the pair.
It used 289.27 MiB of aligned resident pages on the absent case.
[Completed 2.5-bit retrieval result](evidence/apple_m1_128k_edit_retrieval_and_32k_matrix_20261206.json)
[128K absent-target outputs](evidence/apple_m1_qwen35_08b_128k_centered_3_5_absent_20261206.json)

On a 536-token CPU control, the same two numbered depots carried `5559`
and the requested depot carried `5193`. A second prompt exchanged the
codes at all three depots. Native FP16, both centered precisions and
MLX-LM FP16 returned the requested code in both cases, including the
same end token. The repeated code alone did not reproduce the 128K miss
on these shorter inputs.
[Reciprocal depot assignments and digit scores](evidence/cpu_qwen35_08b_repeated_distractor_codes_20261205.json)

The 128K Qwen3.5 4B paged-FP16 retrieval control also reached the M1
memory guard before it emitted an answer.
The tiled file-backed retry stopped at the same guard after 1,310 seconds
on the target-present prompt. Before the stop, the process held 1,405
distinct mapped pages of 64 tokens each, covering 89,920 prompt tokens.
Staging another local checkpoint overlapped the end of the retry. The
absent row did not start.
The last reported system-wide free-memory reading was 32%, eight seconds
before the stop. The guard used one error for a low reading and a failed
measurement, so the final percentage is unknown. The guard now reports
those conditions separately. The retrieval and edit runners can also
record completed prefill chunks. In six CPU checks with generated weights,
enabling this trace preserved all 512 output tokens per check at 399 and
131,072 input tokens. The 4B checkpoint subsequently completed the
131,072-token historical edit on the M1 with file-backed paged FP16 and
tiled prefill. Its patch applied and recreated the target file byte for
byte. Prefill took 1,758 seconds, with 4,299,161,600 mapped FP16 KV
bytes reported after generation. The packed edit comparisons remain open.
[128K edit score and trace identity](evidence/apple_m1_128k_edit_retrieval_and_32k_matrix_20261206.json)
[M1 pressure trace and generated-fixture results](evidence/apple_m1_qwen35_4b_128k_pressure_trace_20261205.json)

On the 399-token M1 control, both corrected packed precisions reproduced
all 164 output tokens of the archived paged FP16 run and recreated the
historical file. All 90 tokens covering the six unchanged source lines
around the edit were already on packed pages. The FP16 and packed runs
used different native builds. On a generated one-layer CPU fixture at
128K, all three modes produced 512 tokens and failed the patch score.
NumPy independently reproduced the first difference from FP16 at output
indices 8 and 23 (zero-based) for 2.5-bit and 3.5-bit, respectively.
[Edit rescoring and generated-fixture results](evidence/cpu_and_m1_historical_edit_page_coverage_20261206.json)

In the full 32K Qwen3.5 4B decode comparison, both bit widths were
slower than contiguous FP16 in each of two fresh processes. Across the
four comparisons, packed decode took an extra 44–52 ms per token at the
median of the ten paired blocks. It was slower in 38 of 40 blocks.
[Matched M1 decode results](evidence/apple_m1_qwen35_4b_32k_decode_20261204.json)

The opt-in `paged_channel_words` kernel reads a 32-coordinate block of
channel-key codes or value codes using two to four shared words during
single-row decode. A host fixture exercised the Metal extraction function
against NumPy and matched all 412,544 indices, including codes crossing
word boundaries. The Metal compiler accepted both channel layouts at
maximum head widths 256 and 512. The M1 decoder checks exposed a difference
in Metal compiler math mode between the scalar and word-read paths for
corrected values. Both now select the same library. On generated weights,
both bit widths reproduced scalar logits bit for bit. On a 1,024-token
Qwen3 4B absent prompt and one decode step, each bit width issued 37
word-read dispatches and matched all 303,872 scalar logits. Both predicted
`UNKNOWN` and EOS. The 32K speed comparison remains open.
[Before and after on M1](evidence/apple_m1_channel_word_decoder_parity_20261209.json) ·
[Generated word-read checks](evidence/cpu_channel_word_decode_20261206.json)

The opt-in `paged_layer_major` setting groups a layer's 64 token records
inside each cold page. Reordering preserved every record and all page
metadata across 30 generated pages, including after spill and restore.
On three generated decoder families, both orders produced identical CPU
logits and all 384 top tokens matched NumPy. At 2.5-bit on the Qwen3.5
4B layout, the sum of 16 KiB regions touched across layers in one page
fell from 176 to 38. This counts address ranges. GPU readback and
replicated M1 decode timings are pending.
[Page ordering and CPU correctness results](evidence/cpu_layer_major_kv_20261206.json)

The compact matrix kernel was slower in both independent 32K replicas
at both precisions. Its median decode throughput was 0.52–0.60× the
packed scalar kernel, and its paired throughput ratio to contiguous
FP16 ranged from 0.306 to 0.334.
[Per-replica throughput, confidence intervals and token matches](evidence/apple_m1_128k_edit_retrieval_and_32k_matrix_20261206.json)

Sharing one packed read between two adjacent query heads improved 32K
2.5-bit decode by 30.4% and 27.4% over scalar packed attention in two M1
replicas. Throughput reached 74.4% and 77.4% of contiguous FP16 in the
paired comparisons. The scalar and paired kernels matched the FP16 top token
at the same 72 of 80 positions on the fixed continuation. The 3.5-bit
candidate missed the 8K screening criterion in one replica. The integrated
decoder exposes the same shader under `paged_paired_heads`. Its generated
CPU checks passed and its own Metal fixture run is pending. The timings
above belong to the isolated prototype.
[Hardware protocol, fixture errors and per-replica results](evidence/apple_m1_paired_head_decode_20261206.json)

The paired-head option also supports channel keys and corrected values.
Two queries share the reads of a key's channel bounds, packed codes and
value norm. Each query tracks its own attention on nonzero rows. On a CPU
replay of the shader, all 240 generated cases matched NumPy within
4.63e-7 absolute error. Giving zero rows a share of the correction raised
the error to 1.55 on the sparse fixture. On the original 32K Qwen3 4B
retrieval prompt, the largest first-layer attention error across the final
query's 32 heads was 3.13e-8. M1 readback and full-decoder timing for
these layouts are pending.
[CPU comparison and 32K timing protocol](evidence/cpu_channel_paired_heads_20261206.json)

A separate opt-in switch, `paged_paired_prefill`, shares packed reads
between adjacent query heads within each causal prefill row. A CPU replay
of the Metal shader passed 456 generated comparisons against NumPy,
including sliding windows that cut through a page. On the final three
queries of the saved 32K Qwen3 4B retrieval input, the maximum first-layer
attention error was 1.51e-8 across both corrected precisions.
[Multi-row prefill checks](evidence/cpu_paired_prefill_20261206.json)

On the M1, eight generated CPU/Metal cases passed. With the local Qwen3.5
4B checkpoint, the first packed multi-row variant agreed on the next token
at 512 and 1,024 prompt tokens. At 1,024 tokens its maximum logit difference
was 0.1214% of the scalar peak, above the 0.02% limit. Enabling paired
decode alone reproduced every scalar logit. The corrected multi-row kernel
now rounds the rescaled previous pages before adding the current page's
value correction, matching the scalar kernel. In a generated 1,024-token
regression fixture this reduced 498 differing logits to zero. All 248,320
logits on the real checkpoint matched bit for bit at 512, 1,024 and 4,096
tokens. The 4K replay issued 413 paired dispatches. With 3 warmup pairs and 10 measured pairs per replica, median
scalar versus paired prefill was 6.698 versus 6.333 seconds and 6.690
versus 6.337 seconds. Paired time ratios were 1.057 (95% interval
1.055–1.059) and 1.056 (1.054–1.058). The 32K contiguous-FP16
comparison remains open. A single synchronized 4K profile measured 21.38 s
of attention GPU time on the corrected packed path and 2.32 s on contiguous
FP16. MLP GPU time was 10.69 and 10.43 s respectively. With additional
command-buffer boundaries, 428 packed attention scans consumed 19.955 s
and their combine steps consumed 0.067 s. The next Phase 2 target is the
packed page scan across prefill queries. [M1 prefill comparison](evidence/apple_m1_paired_prefill_20261207.json)

Direct aligned 32-bit loads reproduced all 248,320 real-checkpoint logits
at 4K. In two ten-pair M1 runs on the generated 1K fixture they raised
median prefill time from 108.7 to 130.7 ms and from 108.0 to 130.0 ms.
The single 4K synchronized trace also showed more time in attention,
25.51 s versus 21.31 s on the existing paired kernel. The decoder keeps
the existing kernel. The next experiment is to share a packed key and
value across adjacent causal query rows. Test row-specific causal ends
and sliding-window boundaries against scalar results before timing it.
[Direct word-load experiment and candidate diff](evidence/apple_m1_direct_word_scan_20261207.json)

Pairing two adjacent rows at the same query head passed the generated Metal
checks, including bitwise scalar parity at both ends of a 191-token sliding
window with odd and even chunks. On the generated 1K fixture, the existing
paired-head kernel took a median 109.5 ms in both replicas. Row pairing took
111.2 and 110.7 ms. The experiment missed the speed gate, so the decoder
keeps the existing paired-head kernel.
[Adjacent-row measurements and patch](evidence/apple_m1_adjacent_prefill_rows_20261207.json)

A four-query tile shared each packed read across two rows and two heads.
It passed the generated checks, including odd and even sliding-window
boundaries. On the generated 1K prompt, paired prefill time ratios were
1.024 and 1.030. Their 95% lower bounds were 0.982 and 0.996, below the
1.02 gate for real-checkpoint timing.
[Four-query tile, raw timing pairs and candidate patch](evidence/apple_m1_four_query_tile_20261207.json)

Two versions of the Python timing runner independently reproduced all
eight archived 32K scalar and matrix summaries from their raw M1 traces.
The newer native worker also records the winning token for each arm at
all 80 timed positions. On generated fixtures, an independent CLI logits
run reproduced all 1,280 recorded predictions across both page orders,
bit widths and replica orders. The corrected-value 32K timing run is
still pending.
[Runner identities, generated checks and archived M1 scores](evidence/cpu_decode_trace_and_m1_rescore_20261206.json)

In four fresh M1 processes, a fixed decode step after the timed blocks
spent 48.92–52.59 ms longer in its eight packed KV attention calls than
in FP16. The signed difference across all other GPU sections was
−2.78 to +1.32 ms. These are synchronized section timings at one
position. The native `profile --packed-stages` option now separates
the query transform, page scan and final reduction on decode. Twelve
generated host cases checked encoder transitions and buffer bindings
on the split, matrix and serial paths. The matched benchmark worker can
also split the packed stages on its final fixed input, at position
32,860 on the 32K workload. On a generated 349-token fixture, CPU FP16
and both centered modes matched all 94 NumPy top-token predictions per
mode. Metal fixture readback and the three stage timings are queued.
[Full 32K section comparison](evidence/apple_m1_qwen35_4b_32k_decode_sections_20261205.json)

An experimental decode kernel splits each compressed page across four SIMD
groups. Its host replay passed 672 generated comparisons. On the final
query of the original 32K Qwen3 4B retrieval prompt, all 32 first-layer
heads matched the packed NumPy attention reference within 1.5e-7 absolute
error at both precisions. On the M1, all 108 single-query fixture cases
dispatched the candidate and matched NumPy within 4.18e-7 absolute
error. Both packed modes matched all nine NumPy top tokens on the
generated decoder fixture. The scalar 32K control completed, and the
memory guard stopped the candidate before it recorded a timing result.
[CPU comparisons and timing protocol](evidence/cpu_four_simd_decode_20261205.json)
[Rescored M1 attention and decoder fixtures](evidence/apple_m1_four_simd_fixtures_20261206.json)

An isolated corrected-value shader computes the two online softmax
weights with one exponential. The Metal compiler emitted one exponential
call in the packed scan loop, down from two. On the final query of the
32K Qwen3 4B retrieval prompt, the two host implementations produced
identical partial results on all 32 first-layer heads at both bit widths.
The largest absolute difference from float64 NumPy attention was
5.74e-8. M1 decoder parity and throughput for this change remain open.
[Softmax checks and M1 comparison protocol](evidence/cpu_corrected_softmax_step_20261206.json)

During ordinary CPU prefill, a terminal dense attention layer now caches
every key and value and evaluates attention only for the requested output
row. On a generated 231-token prompt spanning eight chunks, the layer
made one attention call. The previous binary made eight. On a generated
single-layer Qwen3 fixture, native CPU and NumPy agreed on all 81 top
tokens per mode after a 32K prefill in contiguous FP16 and both centered
packed modes. At a 131,072-token prefill they agreed on all ten checked
rows in those three modes and paged FP16. The two FP16 paths produced
byte-identical logits. On the real Qwen3.5 0.8B 256-token control,
the CPU returned `1883` on the present prompt and `UNKNOWN` on the
absent prompt in FP16 and both centered modes. All six token streams
matched the saved Metal outputs. [CPU correctness results](evidence/cpu_terminal_prefill_32k_128k_20261205.json)

On the same 256-token pair, switching centering off in the same native CPU
binary changed the 2.5-bit present answer to `5194`, the code for depot
`00000`. Switching it on restored the requested depot's `1883`. At
3.5-bit both settings were correct. Every mode answered `UNKNOWN` after
the target depot was renamed, and independent MLX-LM FP16 reproduced both
native FP16 token streams. All 19 record tokens occupied a packed page in
each compressed run. [Paired answers and first-token probabilities](evidence/cpu_qwen35_08b_retrieval_margins_20261205.json)

The opt-in paged FP16 decoder supports bidirectional Gemma 3 and Gemma 4
image blocks on CPU and Metal. Seven generated image cases crossed a
sealed-page boundary and compared the last prompt logit row and two
subsequent decode rows against contiguous FP16 and a full NumPy
recomputation. All 21 top tokens matched both references on each backend.
CPU paged and contiguous logits were bit-identical. On M1 Metal, the
largest absolute logit difference divided by the peak reference magnitude
was 0.000116 against contiguous FP16 and 0.000131 against NumPy.
These fixtures cover image visibility, including narrow windows and
Gemma 4's causal-image variants.

Gemma 3 also accepts bidirectional images in both packed modes. When a page
would become cold inside an image block, the decoder publishes the new
precision after the whole block. The generated 32-token-tail fixture places
an image across the second transition at position 164, with the preceding
page already compressed. At both centered bit widths, every CPU and M1
Metal top token matched the packed NumPy reference and its FP16 control
(18/18 on each backend). The largest logit differences relative to the
packed reference's peak were 0.35% on CPU and 0.13% on Metal. Narrow and
256-token prefill chunks passed on all six cases.

Gemma 4's packed bidirectional path remains experimental. Across four
generated configurations and two bit widths, the narrow-prefill predictions
matched all 24 NumPy top tokens on each backend. Peak logit error reached
9.60% on CPU and 22.72% on Metal. The wider prefill also exceeded the 2%
Metal chunk-comparison limit on several cases. Supplying each attention
layer with the native CPU decoder's projected inputs reduced the maximum
relative error across all 48 layer comparisons below 0.000005. In a separate
full NumPy replay, replacing only the inputs to the cold-page encoder with
the native CPU inputs reduced peak logit error below 0.012% on every case.
The CPU orthogonal-sketch replay changed a top token on the 2.5-bit
bidirectional fixture. These experiments used generated weights.

Repeating the eight Gemma 4 cases on M1 with FP32 prefill inputs matched
the NumPy top token on all 48 rows across narrow and wide chunks. Five
of eight cases met the 2% logit limit in both chunk sizes and between
them. All eight nine-token-chunk outputs were byte-identical to the
earlier Metal run. The worst narrow-chunk error was still 22.72%.
The six packed Gemma 3 image cases passed on the qualified Metal decoder.

The standalone native cache owns aligned, immutable committed pages and
shares complete blocks through a radix index. Active sequences keep an FP16
sink and recent tail. Draft rows stay private until accepted. A cache instance
scopes sharing to one model, position policy and input namespace. The native
reference scores packed keys and reconstructs values using the NumPy oracle's
signed Walsh–Hadamard variant of [TurboQuant](https://arxiv.org/abs/2504.19874).
Generated fixtures cover prefix sharing, rollback, packed attention, and
Metal shared-buffer readback. The CPU and Metal decoders expose the pager
through `--kv-cache paged-f16`, `tq2_5` and `tq3_5`. Metal packs cold pages
directly into aligned shared buffers at acceptance boundaries. Generated
fixtures compare GPU-produced scalar codes, QJL signs, scales and attention
with the CPU codec and NumPy oracle. The native cache can explicitly park
sealed cold pages in an SSD store and restore them before reusing the prefix.
Prompt-lookup verification on CPU and Metal finishes a pass before its next
query would see a newly compressed page. Cutoff, partial acceptance and
continuation across two page transitions match plain same-mode greedy
generation on small generated fixtures at both bit widths. A radix lookup
chooses the page precision required at the resumed position, including when
shorter and longer branches hold both FP16 and packed copies of the same page.
The pager also supports the conventional attention layers in Qwen3.5 and
Qwen3-Next. Gated DeltaNet retains its native convolution and recurrence
buffers. Resuming these models after a reset requires both the KV pages
and the recurrent state at the same token. Generated CPU and Metal fixtures cover cold-page
reads, resets and rejected drafts. With local prefix reuse enabled, the CPU
decoder retains the recurrent state at the same boundary as the KV pages.
[CPU prefix correctness checks](evidence/cpu_hybrid_paged_prefix_20261205.json)

The Metal decoder now retains that boundary by exchanging recurrent buffers
after the final prefill pass completes. A host test exercised the exchange
across three page modes and three chunk sizes. All 81 comparisons matched
cold replay. Removing the recurrent-state restore made the comparison fail.
The host test used a CPU recurrence. End-to-end Metal fixture validation is
scheduled after the remaining 128K retrieval rows.

On M1, a local Qwen3.5 4B 4-bit checkpoint
answered `compile_kernels` from 1,065 tokens of historical source. Paged FP16
and both centered TurboQuant modes reproduced every contiguous FP16 token.
This checks source lookup on one checkpoint. The real-edit gate requires a
generated diff that applies to its parent file.

The decoder reports how many physical KV owners use quantization on cold
pages. A generated five-layer Qwen3.5 hybrid has one KV owner at layer 3.
With the first four layers retained in FP16, the earlier report marked
128 prompt positions as quantized despite storing zero codes. CPU and
M1 Metal now report an empty quantized range for this case. Retaining
only the first three layers reports positions 4–131 as quantized.

Automatic tiering belongs to the Phase 3 governor. Long-context workload
and performance qualification remain open.

On a generated 64-wide key and query, the native CPU pager and NumPy
agreed to within 7.7 × 10⁻⁶ on all 2,048 key-dot estimates. The fixture
uses 512 codec seeds at each bit width, with and without centering. In
the centered case the page shares a large component along the query.
Across the four cases the mean error stayed within 0.82 standard errors
of zero, and the mean squared error was 0.914–1.111 times the predicted
Gaussian-sketch variance.

An experimental 512-wide codec for Gemma 4 exposed sensitivity to FP16
rounding before packing. On the first cold page of a generated decoder,
native and NumPy keys differed by at most 0.00196. At 2.5-bit those
differences changed two scalar indices and 41 residual-sign bits out of
32,768 coordinates. Giving NumPy the same cold keys and values as native
cut the maximum logit difference from 9.51% to 0.101% of the FP16 logit
scale. At 3.5-bit it fell from 1.88% to 0.049%. Against paged FP16
itself, the peak differences were still 43.9% and 53.9% respectively.
The 512-wide path remains experimental.

A follow-up split each 512-wide head into two 256-wide groups or four
128-wide groups, each with its own quantization scales. CPU and NumPy
produced identical scalar codes and residual signs on a generated page in
all six layout and precision combinations. The original tied-output
fixture copied the current input token on all 70 scored rows. A fixture
with independent output weights copied only 4 of 140. Reversing just the
first eligible cold page changed 60 of its 140 FP16 predictions. Paged
and contiguous CPU FP16 produced identical logits on the four prompts,
and NumPy agreed on all 140 top tokens.

| Coordinates per group | Top tokens matching FP16 at 2.5-bit | Top tokens matching FP16 at 3.5-bit |
| --- | ---: | ---: |
| 512 | 88/140 | 103/140 |
| 256 | 86/140 | 107/140 |
| 128 | 88/140 | 104/140 |

The smaller groups increased cold-page payload. The ratio of FP16 bytes
to encoded bytes fell from 5.89× to 5.33× at 2.5-bit and from 4.30× to
4.00× at 3.5-bit between the 512- and 128-wide groups, including the
page center and scales. Neither grouping qualified for the decoder.

The experimental `--kv-pack-512` option quantizes each 512-coordinate head
as one group. Generated centered CPU and M1 Metal pages matched NumPy's scalar
codes, residual signs and page means at two, three and four scalar bits.
Maximum absolute attention error against NumPy was below 0.0000003 on Metal.
On the real E2B timestamp replay, logical FP16 KV divided by aligned packed
page allocations plus private rows was 3.63–3.69× at centered 3.5-bit and
4.79–4.91× at centered 2.5-bit. The ratios cover KV allocations after
generation and exclude weights and scratch memory.

On four fresh prompts from the same generated Gemma fixture, the NumPy
decoder isolated the keys and values of the 512-wide heads. At 2.5-bit,
packing both matched 94/140 FP16 predictions. Keeping only keys in FP16
recovered 125/140, while keeping only values in FP16 gave 96/140.
At 3.5-bit the corresponding counts were 110, 130 and 111. The FP16
control reproduced all logits from the unmodified pager. Removing the
Gaussian residual from the packed keys gave 108/140 and 112/140 with
packed values. These counts cover 35 positions per prompt after the
first page became cold.

A separate experiment fitted each row's existing scale to its scalar
codes, reassigned the codes once, then fitted the final scale. It kept
the same page size and recomputed the key residual. On the saved Qwen3
4B retrieval and edit excerpts, 2.5-bit median first-layer attention
error relative to FP16 fell from 0.454 to 0.282 and from 0.608 to 0.232.
On the two Qwen3-VL 2B short-video turns it fell from 1.194 to 0.835
and from 1.164 to 0.965. On the fresh generated Gemma prompts, 2.5-bit
fell from 94 to 87 matching predictions and 3.5-bit remained at 110.
The 3.5-bit retrieval excerpt also regressed. Neither precision passed
the screen for native integration.

On CPU, grouped-query attention now decodes a packed value row once for
up to eight query heads that share it. Each head still sums values in
token order. On generated Qwen3 checkpoints with one, three and ten query
heads per KV head, 1,368 logit rows across 18 cases were bit-identical to
the previous CPU decoder. Instrumenting the 2.5-bit fixtures counted
76,800 → 25,600 packed value decodes for the three-head group and
256,000 → 51,200 for the ten-head group. These are operation counts.
On the local Gemma 3 1B checkpoint, two 262,144-element logit rows after
a 230-token prefill were bit-identical with centered 3.5-bit KV.

CPU paged attention now distributes whole groups of up to eight query
heads across its worker pool. Each worker owns its group's softmax rows
and output. A failing worker reports its exception to the calling thread
after every worker finishes. Generated Qwen3, Qwen3.5 and Gemma 4
checkpoints each ran through two cold-page transitions at paged FP16 and
both centered precisions. With one, three and four threads, every logit
was bit-identical to the preceding single-threaded decoder. All 711
distinct top-token predictions matched the corresponding NumPy cache mode.
CPU throughput on a real checkpoint remains unmeasured for this change.

The native pager now reports its aligned page allocations and private FP16
rows. Generated KV rows using the pinned Qwen3 4B and Qwen3.5 4B cache
geometries checked the allocation formula through 707 tokens, including
the sink, the hot tail, and partially filled pages. At 32,768 tokens the
formula projects centered 2.5-bit KV reductions of 5.20× and 5.42×
respectively. Centered 3.5-bit projects 3.93× and 4.05×. The denominator
includes page alignment and private rows. These are projections for KV
storage. Bandwidth and total process memory require separate measurements.

For the experimental per-channel key layout, native allocation counters
matched a separate byte calculation at 600 generated boundaries across
seven local model configurations and one tiny checkpoint. The Gemma 4
E2B calculation includes its opt-in 512-wide heads. At 32K, the
seven configurations project 5.20–5.42× for 2.5-bit and 3.93–4.08× for
3.5-bit. At 128K the ranges are 5.30–5.53× and 3.98–4.14×. These figures
include alignment, the FP16 sink and tail, and private rows. All seven
3.5-bit projections fall below the 4.5× storage target. A lossless
palette for four-bit keys reproduced all 2,359,296 indices on one
Qwen3 4B page spanning all 36 layers of a 212-token retrieval prefix.
The palette and its lookup offsets occupied more space than the raw
indices. Falling back to raw left the aligned page at 2,293,760 bytes.

The centered Metal path now writes the float32 projection directly into
its shared buffer. The native codec retains a double-precision matrix
only when a CPU caller requests it. The orthogonal sketch uses one
temporary double matrix during upload. On the M1 the old and new uploads
produced identical bytes in all 48 generated shared-buffer checks.
Against NumPy, three of 4,189,888 float32 entries differed by one
representable value. The maximum absolute difference was 1.49 × 10⁻⁸. The
change removes 4.5 MiB of retained CPU matrix data for Qwen3 4B and
12 MiB for Gemma 4 E2B with all eligible layers packed. These tables
are separate from sequence KV pages.
[Allocation ledger and buffer readbacks](evidence/cpu_channel_layout_and_metal_tables_20261205.json)

After the upload change, all 35 M1 attention fixture rows passed the existing
CPU and NumPy checks across the standard, centered and orthogonal modes.
[Metal attention readback results](evidence/apple_m1_turboquant_tables_and_channel_check_20261206.json)

Page sealing now copies borrowed FP16 rows directly into their aligned page
and moves the remaining private rows only after packing succeeds. In a
generated 36-layer Qwen3 4B cache geometry, accepting 153 tokens with seven
private rows already committed eliminated 160 temporary row allocations
(22.5 MiB). Across six generated CPU decoder cases, all 1,323 logit rows
matched the previous implementation byte for byte. A forced failure on the
second page pack preserved the private rows and the staged draft for retry.

Page acceptance also stages just the new page slots and precision changes.
On four generated 131,072-token cache fixtures, accepting the prefix copied
zero existing page slots, down from 2.10–2.15 million. Growing the private
block geometrically also cut row metadata moves from 4,259,660 to 389,123
when accepting one token at a time in paged FP16. The final page and
private-row bytes matched the previous implementation on all twelve tested
shapes. These are host bookkeeping counts.

For a single caller's retained text sequence, reset can now copy matching
FP16 rows into a private partial block. Lookup checks the hot and cold
precision required at the actual resume position. On the 131,072-token
fixtures with 32- and 65-token tails, a complete replay reused all tokens
through the cache API. The sealed-page index alone could reuse only the four
sink tokens. On two generated CPU decoder prompts, a warm replay evaluated
only the final token to obtain logits and reproduced every cold-run output
token. Across seven generated prompt and continuation pairs, nine CPU
cache configurations reproduced all 567 cold-run top tokens. The largest
absolute logit difference was 0.00000302 of the reference logit scale.
The Metal decoder uses the same lookup. Its end-to-end check is pending.

On a generated CPU checkpoint, single-token decode after reset used to
fail on the fourth token because the preceding request still held the
same radix prefix. Split prefill, decode, draft verification and partial
draft acceptance now match all 3,100 cold-run logit rows across paged FP16
and both centered precisions. CPU prefill also validates the whole prompt
before consuming cached rows. Eight malformed or overlength requests left
the decoder at position zero, and all eight corrected retries reached 220
tokens across contiguous FP16 and the three paged modes.

Restoring a parked prefix now reuses identical packed pages held by a live
branch. The store checks the content address and compares the file in 64 KiB
chunks before sharing. A different encoding of the same radix prefix restores
its saved bytes privately. On a generated 131,072-token, one-head fixture,
2,046 cold pages were parked while another branch held their leases. Peak
aligned cache-page allocation through restore fell from 63.97 MiB to 32.02
MiB. All 2,048 sealed pages shared their original allocations afterward.
The same peak held when only external buffer leases kept the original
allocations alive. The older restore copied all 2,046 cold pages in that case.

A local M1 benchmark with the existing Gemma 3 1B 4-bit checkpoint and a
generated 32K input ran ten interleaved decode blocks in each of two fresh
processes. The median FP16 rates were 52.73 and 17.99 tok/s. The 2.5-bit
rates were 1.51 and 1.44 tok/s, and the 3.5-bit rates were 1.32 and 1.26
tok/s. Each packed mode agreed with FP16 on the top token at all 160
measured steps of the shared continuation. This workload fell short of the
32K speedup gate.

After adding the parallel page-table path, the same checkpoint, 32K input,
and two-process protocol measured pooled median decode rates of 56.17 tok/s
for contiguous Metal FP16, 24.44 tok/s for 2.5-bit, and 23.34 tok/s for
3.5-bit. Both packed modes agreed with FP16's top token on all 160 measured
steps. Packed prefill took 363–393 seconds, compared with 37–44 seconds for
FP16. The 32K speedup gate is still open.

Specializing packed attention for 64-, 128-, and 256-wide heads raised the
same 32K benchmark to 37.93 tok/s at 2.5-bit and 37.73 tok/s at 3.5-bit.
Contiguous Metal FP16 measured 61.91 tok/s in the matched runs. Packed
prefill took 200–201 seconds and both modes agreed with FP16's top token on
all 160 measured steps. An 8K attribution run on the same model measured
3.5-bit decode attention at 29.25 ms across four steps, down from 76.22 ms
with the previous kernel. The 32K speedup gate is still open.

Those runs used 32,768 tokens including warmup and measurement. Their
timed blocks started at positions 32,688 through 32,760. The
[decode benchmark](IMPROVEMENT_LOOP.md#phase-2-decode-at-32k-and-above)
prefills the full requested context before warmup. With a 32,768-token
prefix, its first timed decode starts at position 32,780.
The local Gemma 3 1B checkpoint ends at 32,768 positions. The new
boundary requires a checkpoint with room for the full continuation.

On the M1, the first Qwen3.5 4B replica at that boundary measured median
decode rates of 13.08 tokens/s in contiguous FP16 and 7.82 tokens/s in
centered 2.5-bit. The packed mode matched 70 of 80 FP16 top tokens on the
fixed continuation. Across ten interleaved blocks, the paired geometric
throughput ratio was 0.64 (95% bootstrap interval 0.52–0.81). Prefilling
the same 32,768 tokens took 229.0 seconds in FP16 and 1,212.0 seconds
in 2.5-bit. These numbers cover one process on macOS build 25G83.

The independent repeat ran 2.5-bit first and measured 7.67 tokens/s
against 12.20 for FP16. Its paired throughput ratio was 0.72
(95% bootstrap interval 0.60–0.90). Prefill took 1,203.4 seconds in
2.5-bit and 209.3 seconds in FP16. The repeat matched 70/80 FP16 top
tokens, with the same mismatch counts in the same seven blocks.
Across all four comparisons, the last 2,048 prompt tokens took
137–139 seconds with packed KV and 17–23 seconds with FP16.

In the first 3.5-bit process using the same checkpoint and tokens,
median decode was 8.17 tokens/s versus 14.18 for contiguous FP16.
The paired throughput ratio was 0.58 (95% bootstrap interval 0.54–0.63).
The packed run matched 77 of 80 FP16 top tokens. Prefill took 1,213.9
seconds in 3.5-bit and 208.0 seconds in FP16. The interval covers the ten
paired blocks within that process.

The fresh process that ran 3.5-bit first measured 8.04 tokens/s versus
13.34 for FP16. Its paired ratio was 0.63 (95% bootstrap interval
0.56–0.72), with prefill times of 1,213.1 and 207.1 seconds. Both processes
matched 77 of 80 FP16 top tokens. Both recorded one disagreement in the
block starting at input position 32,812 and two in the block starting at
32,828. The frozen worker recorded counts within each eight-token block.
The current worker also records the exact positions, both top IDs and each
mode's logit gap between the two choices. Generated CPU fixtures verified
all eight disagreements across two bit widths against independent CLI logits.
The slowdown also appeared on ordinary decode steps. Excluding block
starts, the page seal and the next step left 69 matched positions in each
process. Their median latencies were 122.7 ms versus 69.9 ms at 2.5-bit,
and 121.3 ms versus 66.3 ms at 3.5-bit (packed versus contiguous FP16).
A change confined to page sealing would leave this cost in place.

An independent check used the saved 32K Qwen3 4B retrieval runs, where
each process loaded only one cache mode. FP16 and centered 3.5-bit
generated the same five tokens. The four steps after the first token
took 0.591 seconds in FP16 and 2.062 seconds in 3.5-bit. Centered
2.5-bit generated a different continuation. These are single runs.

The optional `--profile-next` diagnostic times one additional fixed
decode after the 80 measured steps. On a generated four-layer Qwen3.5
model it attributed one KV-attention call and three Gated DeltaNet
recurrences per token. Across four CPU comparisons, enabling the profile
preserved every timed disagreement and numerical-error summary. Independent
CLI logits reproduced the diagnostic predictions at both precisions.
On the Qwen3.5 4B M1 replay with FP32 prefill inputs, the first process
for each precision measured 7.80 and 7.78 decode tokens/s for 2.5-bit
and 3.5-bit, against matched FP16 medians of 13.03 and 13.28. The modes
agreed with FP16 on 72/80 and 74/80 top tokens respectively. On the
additional profiled step, attention took 75.79 and 75.88 ms, against
25.15 and 26.96 ms for FP16. The fresh process that ran centered 3.5-bit first measured 7.97 tok/s
against 12.96 for FP16. Its paired throughput ratio was 0.607 (95%
within-process bootstrap interval 0.555–0.670). All six disagreements
recurred at the same token positions with the same IDs and logit gaps.
Across eight attention calls on the diagnostic step, 3.5-bit took 76.08 ms
and FP16 took 26.02 ms. The 2.5-bit reverse-order run measured 8.10
tokens/s against 13.56 for FP16. The geometric mean of the paired
throughput ratios was 0.584 (95% within-process bootstrap interval
0.538–0.639). All eight token disagreements repeated with the same IDs
and logit gaps. The diagnostic step spent 74.91 ms in packed attention
and 22.32 ms in FP16 attention.

At 8K on the M1, a signed lookup table for the QJL projection passed the
2.5-bit screening rule in both fresh processes. Median packed throughput
increased 17.2% and 2.6%, with the same ten token disagreements in each
comparison. FP16 throughput also varied. Relative to interleaved FP16, the
packed throughput ratio fell from 0.851 to 0.821 in one process and from
0.856 to 0.808 in the other. At 3.5-bit, median packed throughput rose
14.7% and 3.1% across the two runs and the same eight token disagreements
recurred. The paired ratios to FP16 fell from 0.878 to 0.793 and from
0.816 to 0.782. Both bit widths advanced to the 32K comparison under
the original screen. The 32K speed gate remains open.

In the first 32K control run for this experiment, the lookup table was
off. Centered 2.5-bit decode measured 8.05 tokens/s versus 13.05 for
contiguous FP16, with 72/80 top tokens matching on the fixed
continuation. The throughput ratio across ten interleaved pairs was
0.621 (95% bootstrap interval 0.553–0.697). With the table enabled in
the next process, medians fell to 6.67 tokens/s for packed and 9.60
for FP16. The paired ratio was 0.803 (95% interval 0.563–1.172).
All eight disagreements repeated at the same positions with the same
token IDs. Starting a block immediately after the other cache mode ran
was expensive in this process: its median first step took 1,044 ms for
FP16 and 601 ms for packed. Subsequent steps in those blocks took 87
and 133 ms respectively. In the reverse-order replication, the table-enabled
run measured 7.54 tokens/s for centered 2.5-bit and 11.58 for FP16. Again,
72/80 packed top tokens matched FP16. The memory guard stopped the
reverse-order table-disabled comparison during prefill, after the worker
reported 16,384 of 32,768 prompt tokens. It produced no decode timing.

The fixed source continuation supplies next-token labels at all 80 timed
positions. At 3.5-bit, FP16 alone predicted the source token at four of the
six disagreements, the packed mode alone at one, and both missed at one.
In the first 2.5-bit process the counts were five, two and one. Both
precisions therefore lost three correct next-token predictions relative
to FP16 across this particular 80-token continuation.

An isolated packed-attention shader combines the scalar-code and residual
contributions in each lane before summing across lanes. Apple's offline
compiler emitted one SIMD sum in the specialized token loop at all six
width and precision combinations, down from two. Across 180 generated
attention fixtures, a NumPy implementation of the revised sum differed
from the independent NumPy calculation by at most 0.000000030 and from
native CPU by at most 0.00000074. GPU readback and matched decoder timing
are pending.

Another isolated shader precomputes the signed sums of four query
coordinates for reuse across packed keys during single-token decode.
At head widths 128 and 256, the Metal compiler emitted one and two
threadgroup table loads per lane per packed key, respectively. The same
lookup code compiled for the CPU matched NumPy exactly on 8,704 generated
signed dot products. On the saved first-layer activations from the 32K
retrieval prompt, 512 attention-head outputs per precision agreed with the
independent CPU reference to within 5.2 × 10⁻⁷ of peak magnitude at
2.5-bit and 5.5 × 10⁻⁸ at 3.5-bit. M1 readback then matched NumPy within
4.18 × 10⁻⁷ absolute error on 210 generated attention fixtures with the
lookup enabled and on the same 210 with it disabled. The 8K and partial
32K timings above are the end-to-end measurements for this candidate.

The decode worker now reports aligned packed-page allocations and private
rows immediately after prefill. A 256-token CPU fixture checks that the
logical FP16 byte count matches its layer and head dimensions at that
boundary. At the same boundary in the 32K Qwen3.5 4B M1 replay, aligned
page allocations plus private rows occupied 188.92 MiB at 2.5-bit and
252.55 MiB at 3.5-bit, with zero spilled bytes. Against 1,024 MiB of
logical FP16 KV, that gives 5.42× and 4.05×. Only the 2.5-bit result
reached the plan's 4.5× storage target on this workload. Physical DRAM
traffic remains unmeasured. On the M1 running
macOS build 25G83, the Metal device exposed only the timestamp counter set
through `MTLDevice.counterSets`.

Of the 252.55 MiB for centered 3.5-bit, packed codes and residual signs
used 222.69 MiB, per-vector norms 11.93 MiB, page centers 7.95 MiB,
page alignment 3.98 MiB, and the FP16 sink, tail and partial rows
6.00 MiB. The CLI now reports the resident payload by component for each
cache mode. The four counters matched independent byte counts at all 60
generated model/precision/length combinations. On the recorded 32K
replay the component sum reproduced the original native allocation.
Even with free norms, centers and alignment, the current fixed-width
codes and FP16 retention policy would require 228.69 MiB at this length.
That caps storage reduction at 4.48× for this geometry.

A CPU experiment stored identical packed value rows once per head and
page. The layout preserved every byte on generated repeated-value and
mixed pages and retained the original layout on random pages. On the
first layer of the Qwen3 4B 32K retrieval prompt, all 509 centered
3.5-bit pages round-tripped exactly. At 16 KiB alignment, each would
occupy 48 KiB instead of 64 KiB in a single-layer cache. If only that
layer benefited in the 36-layer cache, the projected reduction would move from 3.93× to
3.96×. On the same 452-token code prefix in Qwen3.5 0.8B and 4B,
all 64 packed value rows were distinct within each head on each of the
five cold pages. This covered six full-attention layers with two KV heads
each at 0.8B and eight with four KV heads each at 4B. Sharing value rows
saved zero bytes in either replay. A separate lossless variable-length
encoding of the scalar indices also saved zero aligned bytes on these pages.

A subsequent lossless storage experiment included all attention layers. At 32K,
the best aligned storage projections from the 4B code and retrieval samples were
4.30× and 4.38× with a symbol coder, or 4.05× and 4.07× with LZFSE. All
2,359,296 bytes of the captured retrieval page matched a fresh native replay.
Both full-depth projections fell below the 4.5× target.
[Page sizes, round trips and allocation assumptions](evidence/cpu_lossless_cold_page_storage_20261206.json)

Metal now keeps the committed portion of a partial page in its shared
scratch buffer when the next pass uses the same buffer and page origin.
On generated rows covering acceptance, rejection, buffer growth, page
sealing and prefix reuse, the host copied 19,968 bytes into scratch,
down from 1,352,448. Every retained row matched its expected FP16 bits.
These counts measure host copies. Accelerator timing remains open.

When Metal publishes a completed pass, the pager can also read rows
directly from scratch until their pages seal. It copies any partial tail
before returning. With 1,024 generated Qwen3.5 4B-shaped rows and
128-token chunks, the FP16 schedule allocated 480 private 32 KiB rows,
down from 1,024. The two packed schedules each allocated 120. Every
sealed page and partial tail matched the staging control after the input
buffer was overwritten. The packed allocation check used a deterministic
test packer to isolate row ownership.

Local CPU prefix reuse now includes Qwen3.5, Qwen3.5 MoE and Qwen3-Next.
It saves the convolution and DeltaNet state together with the exact KV
pages at one prefill boundary. On a generated 131,072-token Qwen3.5
prompt with a changed final token, paged FP16 reused 130,944 tokens.
Both centered TurboQuant modes reused 131,012. All four output rows
per mode matched a fresh CPU decoder bit for bit. Dropping the saved
DeltaNet state broke the comparison on a small fixture.
On the real 0.8B checkpoint's 256-token present and absent controls,
all three modes returned `1883` and `UNKNOWN` respectively. Cold and
reused requests matched across all 5,214,720 output logits. Retaining
the recurrent state on this checkpoint costs 19.27 MiB in addition
to the token IDs and private KV rows.
[CPU hybrid prefix checks](evidence/cpu_hybrid_paged_prefix_20261205.json)

Two generated 128K requests also shared the prefix before a single token
change at position 65,520, the position of the rename in the real
retrieval pair. Ending the first prefill call at the next natural pass
boundary let paged FP16 reuse 65,408 tokens and both corrected packed
modes reuse 65,476. Each mode matched all ten checked logit rows across
the two requests against fresh CPU evaluation.
[Midpoint reuse at 536, 32K and 128K tokens](evidence/cpu_midpoint_hybrid_prefix_20261206.json)

Single-request CLI generation now skips the reusable prompt checkpoint
by default. On a 536-token Qwen3.5 0.8B CPU retrieval prompt, this removed
20,201,472 bytes of retained recurrent state and 2,064 bytes of saved
token IDs. Centered 2.5-bit returned the same `UNKNOWN` and stop token,
with identical first-token probe scores. Repeated requests still reused
the checkpoint in all three generated hybrid model families tested.
[Single-request allocation and answer check](evidence/cpu_qwen35_08b_single_request_checkpoint_20261205.json)

The Metal decoder also reuses sealed page-table entries across decode
steps. It refreshes the affected entries when a page seals or changes
precision and updates the scratch entry on every pass. On an 8,192-token
generated sequence with a 65-token FP16 tail, rejections and a radix
resume, host writes to sealed entries fell from 529,777 to 506 at paged
FP16 and from 529,396 to 629 at each centered bit width. Every descriptor
was checked against the sequence's page address, token range and precision.
Throughput at 32K+ remains a separate hardware measurement.

Layers sharing a Metal command encoder now declare each indirectly read KV
buffer once. A wider attention window declares the additional older pages.
A new encoder starts its own declarations. On a generated 32,768-token
FP16 cache with 36 full-attention layer calls, the host passed 513 buffer
references to Metal's resource-declaration interface, down from 18,468.
Across twelve host fixtures spanning 256 to 131,072 tokens, a recording
encoder checked every visible page address before each split dispatch.
Omitting a newly visible page failed this check. GPU output and timing for
this change await the serialized hardware run.

The Metal split-attention reduction now allocates a second value vector
only when a split contains both FP16 and packed pages. With the Qwen3.5
4B head geometry at position 32,780, one generated decode row required
1,720,320 bytes of temporary value buffers, down from 3,375,104 bytes.
At 64 query rows the same buffers fell from 8,388,608 to 6,291,456 bytes.
A recording encoder captured the Metal buffer lengths with synthetic
pages. Host execution of the shader indexing and accumulation code
reproduced 1,741,824 pairs of FP32 sums exactly. A test that forced the
two boundary splits to share a slot failed. The hardware replay still
needs to establish GPU output parity and any change in decode rate.

An isolated Metal candidate puts queries sharing a KV head in the rows of
an eight-row matrix. This lets a single-token decode reuse one packed key
and value fragment across multiple heads. Generated fixtures cover partial
matrices, sliding windows, learned attention sinks and both bit widths.
The NumPy calculation for this grouping matched native CPU attention within
0.00000075 across 180 cases. On M1, GPU readback matched NumPy to within
0.00000039 on the same 180 cases. The full-decoder fixture used ten query
heads per KV head, which the Metal loader refused even for paged FP16.
The experiment stopped before timing. The loader now accepts divisible
query-to-KV head counts and the dispatcher splits each group into tiles
supported by the kernel. Generated 10:1 and 11:1 decoder fixtures passed
against NumPy on CPU. Metal decoder verification for those shapes is pending.

The grouped-query matrix shader now builds in an isolated copy of the
current decoder. A 299-token generated 10:1 fixture compares prefill
lengths of 193 and 275 so the latter reads cold pages during prefill as
well as during decode. Native CPU and NumPy agreed on every top token in
both partitions at FP16 and both centered packed precisions. Maximum
absolute logit differences, divided by the largest absolute reference
logit, were 0.00534 at 2.5-bit and 0.00116 at 3.5-bit. On the M1,
all 528 top tokens across contiguous FP16, paged FP16 and both packed
modes matched NumPy. The 275-token prefill issued five multirow packed
dispatches at each bit width. The 193-token prefill issued only single-row
packed dispatches. End-to-end timing is a separate check.

The current decoder exposes this shader through the opt-in
`paged_matrix_attention` tuning setting. It now writes rotated results
directly into the shared partial-value buffer. A generated host check
tested the dispatch and slot calculations across 213,696 layouts, including
sliding windows and both FP16 boundaries. All 29,545,608 partial reads
selected the expected slot. Substituting the old output stride caused a
collision. The updated shader compiled with Apple's Metal 3.0 toolchain.
The updated 10:1 generated decoder fixture matched NumPy on all 528 CPU
top tokens across eight runs. Metal readback for the new layout and a
32K timing comparison using the same binary for both settings are queued.

An isolated prefill candidate splits work at the FP16-to-packed page
boundaries. Replaying Qwen3.5 0.8B's 128K prompt schedule put 100% of
compressed page visits on the grouped matrix kernel, up from 75.54% with
uniform splits. The value buffers fit the original allocation. Temporary
softmax statistics grew by at most 8 KiB per layer call. Six generated
attention cases matched native CPU and NumPy within 0.000003. On the 32K
Qwen3 4B retrieval prompt, a CPU replay using the packed reference scores
matched NumPy within 0.00000125 on the final 16 positions of all 32
first-layer heads. GPU readback and prefill timing remain open.
[Routing and numerical checks](evidence/cpu_tier_aligned_prefill_20261205.json)

A separate matrix prefill candidate ran on the M1 with 16 query rows,
four query heads and two KV heads. Across 72 generated cases covering
both bit widths, three head widths, key centering, value aliases and
three causal windows, its largest absolute difference from the NumPy
attention result was 4.46 × 10⁻⁷. Full-model prefill timing remains open.

A separate M1 experiment grouped four packed attention scores before each
softmax update. It passed 25 generated NumPy comparisons, including windows
that cut into a packed page. The 8K Gemma 3 1B screen used three warmup
blocks and ten interleaved decode blocks per process with two fresh processes
for each shader. Relative to the existing packed path, 2.5-bit decode was
2.0–3.2% slower and 3.5-bit was 3.3–4.4% slower. Both modes matched the FP16
top token on all 160 measured steps. The variant remains an isolated experiment.

An isolated 8K M1 replay also tested storing consecutive tokens for each
layer together within a packed page. The storage layout preserved all 160
measured top tokens per bit width. Across two fresh processes, 2.5-bit ran at
49.8–51.4 tok/s versus 52.9–55.6 for the existing layout, and 3.5-bit ran at
50.2–52.3 versus 53.0–54.0. The candidate's contiguous FP16 control ran more
slowly too. This screen showed no absolute decode gain to carry to 32K.

The [needle retrieval runbook](IMPROVEMENT_LOOP.md#phase-2-needle-retrieval)
tracks task accuracy separately from token parity. On generated depot
registers, local Gemma 3 1B missed all three 2K FP16 controls. Local Qwen3
4B recovered all six FP16 controls across 2K and 8K and depths of 10%,
50%, and 90%. On a separate matched 8K prompt with an early needle,
contiguous and paged FP16 recovered the code with identical generation
tokens. Both packed modes missed it. The small generated Qwen-shaped
fixture still matched the CPU reference across two page graduations. On a
212-token prefix of the missed case, CPU and Metal logits first diverged
from their respective paged FP16 controls at position 196, when attention
first read a packed page. CPU packing and generic Metal attention reproduced
the original Metal result. An independent NumPy calculation from MLX-LM
activations found that first-layer attention was much more sensitive to
packed keys than to packed values at that position.

The experimental `--kv-fp16-layers 1` option kept the first layer in FP16
and reduced median relative logit error across 16 Metal queries using the
first packed page from 0.486 to 0.081 at 3.5-bit and from 0.675 to 0.197
at 2.5-bit. These are diagnostic comparisons on one checkpoint prefix.
For this 36-layer, 128-wide checkpoint, retaining that layer changes the
calculated cold-page payload reduction from 4.13× to 3.80× at 3.5-bit and
from 5.57× to 4.94× at 2.5-bit, before alignment and the FP16 sink and tail.
At 3.5-bit the one-layer setting recovered `1883` on the original 8K
prompt and matched all five contiguous FP16 output tokens. Native prefill
took 446 seconds in that replay. The same one-layer setting at 2.5-bit
returned `872` on the identical prompt. The 2.5-bit quality gate and
broader coverage of 3.5-bit retrieval remain open.

A NumPy diagnostic on that Qwen3 4B checkpoint subtracted each cold
page's FP16 mean key before packing and added its query dot product back
to the attention scores. It compared against FP16 attention on 16 queries
reading the first cold page in each of the first eight layers. At 3.5-bit,
median relative attention-output error fell from 0.128 to 0.072 on the
retrieval prefix and from 0.094 to 0.052 on a separate repository-edit
prefix. At 2.5-bit the corresponding errors fell from 0.303 to 0.163
and from 0.344 to 0.125. Each layer received the reference model's inputs.

The CPU and Metal decoders now expose this experiment with
`--kv-center-keys`. A sealed cold page stores a separate FP16 mean per
packed layer and KV head. Generated fixtures check the means, residual
codes, attention outputs, decoder logits across two page transitions, and
restoration from SSD. The following task scores measure the effect through
the full decoder.

The CPU and Metal decoder configuration now accepts a rolling FP16 tail
of 32–256 accepted tokens via `--kv-fp16-tail` or service JSON
`kv_fp16_tail`. The default is 128. On a generated CPU decoder the first
packed query occurred at positions 100, 133, 196 and 324 for tails of
32, 65, 128 and 256, respectively. The default reproduced the previous
binary's output tokens and reported KV bytes at both bit widths. On a
388-token, two-layer generated sequence, extending the tail from 128 to
256 increased sealed page payload from 95,232 to 146,944 bytes at 2.5-bit
and from 103,424 to 151,040 bytes at 3.5-bit.

On the 64-frame Qwen3-VL replay, a NumPy diagnostic held the native
FP16 first-layer inputs fixed and measured the last 16 queries before each
answer. Extending the centered tail from 128 to 256 lowered median relative
attention-output error from 1.194 to 1.181 on turn one and from 1.164 to
1.148 on turn two at 2.5-bit. At 3.5-bit the medians were 0.679 to 0.669
and 0.708 to 0.708. On the full M1 decoder, both bit widths scored 0/2
with the 256-token tail. The 3.5-bit answer moved from 21 to 22 seconds
for the 20-second event, outside the one-second tolerance. Contiguous FP16
again returned 20 seconds.

On the M1, centering recovered `1883` at both 2.5-bit and 3.5-bit on
the original 8,192-token Qwen3 4B prompt with the needle at 10% depth.
Each matched all five contiguous FP16 output tokens with zero retained
FP16 layers. Both uncentered modes previously missed on these same input
IDs and weights. Single-run prefill took 406 and 405 seconds respectively,
against 46 seconds for FP16. This replay covers one retrieval case.

A separate Qwen3 4B control at 32,768 tokens placed the needle at token
16,361 (50% depth). Contiguous Metal FP16 and centered 3.5-bit both
recovered `1883`, with all five output tokens identical. Centered 3.5-bit
used zero retained FP16 layers. Single-run prefill times were 344 seconds
for FP16 and 6,867 seconds for centered 3.5-bit. Centered 2.5-bit took
6,843 seconds to prefill, named the correct depot, and reached the
16-token answer cap before giving any code. It failed the same exact-answer
check. Whether it would have emitted the correct digits with more tokens
remains unmeasured.

On that full 32,768-token input, a first-layer diagnostic held the
checkpoint's Q, K and V projections fixed and scored the final 16 causal
queries. At 2.5-bit the median relative attention-output error versus
FP16 fell from 1.836 without centering to 0.904 with centering. Exact
keys with packed values gave 0.098, while centered packed keys with
exact values gave 0.918. At 3.5-bit the corresponding errors were
1.490, 0.312, 0.053 and 0.310. On identical rounded inputs, native CPU
paged FP16 and both centered modes matched NumPy to within 0.000000036
of the peak output magnitude at each precision. This locates most of
the error in the keys for this layer and prompt. The full decoder's
answer depends on the subsequent 35 layers as well.

Fitting the existing QJL scale to reproduce the error along each residual
exactly raised 2.5-bit median attention error from 0.904 to 0.907 on the
32K retrieval input and from 1.194 to 1.209 on the first video turn. This
candidate stopped at the CPU screen. [Residual scale experiment](evidence/cpu_key_residual_scale_20261205.json)

An alternative key layout stores FP16 minima and maxima for each coordinate
across a 64-token page. Stochastic rounding uses three or four bits per key
coordinate. Values use the existing two- or three-bit TurboQuant codec.
At the lower precision, first-layer median attention error fell from 0.904
to 0.104 on 32K retrieval and from 1.194 and 1.164 to 0.040 and 0.031 on the
two short-video turns. These comparisons hold the checkpoint's projections
fixed. On four generated Qwen3.5 prompts, the alternative matched 134/140
FP16 predictions at the lower precision and 138/140 at the higher precision.
The centered baseline matched 133/140 and 136/140.

On a separate 212-token Qwen3 4B retrieval prefix, the same layout
reduced median attention error in 35 of 36 layers at each precision.
Each layer received its original FP16 inputs. At 2.5-bit, layer 30
increased from 0.101 to 0.110. At 3.5-bit, layer 31 increased from
0.060 to 0.063.

The isolated native CPU decoder matched NumPy on all 384 checked top tokens
across Qwen3.5, Qwen3.5-MoE and Qwen3-Next fixtures. All 1,105,920 unpacked
key indices matched. On three generated video frames, the dense and MoE
Qwen3-VL CPU decoders matched all 54 NumPy predictions across paged FP16 and
both packed precisions. [CPU channel-key evidence](evidence/cpu_channel_keys_20261205.json)

The experimental per-channel layout failed its first M1 attention check.
In a CPU replay, FP32 rounding at one 512-wide value-code boundary moved four
of 192 head outputs outside the existing absolute tolerance of 0.00001.
Refining the comparison brought all 192 within tolerance in the replay.
The GPU probe stopped before identifying the failing coordinate. A fresh
GPU readback must verify the diagnosis and repair before full decoder,
536-token retrieval and 64-frame video comparisons can qualify this layout.
[GPU failure and CPU replay](evidence/apple_m1_turboquant_tables_and_channel_check_20261206.json)

With per-channel keys, value quantization accounted for more of the
first-layer attention error on the final 32K retrieval query and both video
turns. For example, at 2.5-bit the 32K relative error was 0.044 with only
the keys packed and 0.141 with only the values packed. The rounding repair
changed zero value codes on these recorded inputs in two CPU simulations.

An isolated CPU cache stores the mean value reconstruction error as one
FP16 vector per cold page and value head. At 2.5-bit, this reduced median
first-layer error from 0.1043 to 0.1000 on 32K retrieval, from 0.0404 to
0.0335 on the first video turn and from 0.0310 to 0.0269 on the second.
Error also fell at 3.5-bit on all three. On the 212-token retrieval prefix
it fell in 32/36 layers at 2.5-bit and 35/36 at 3.5-bit. Top-token
agreement on 12 additional generated prompts rose from 390/420 to 398/420
at 2.5-bit and from 412/420 to 413/420 at 3.5-bit, with regressions on
dense Qwen3.5 at 2.5-bit and Qwen3-Next at 3.5-bit.

The native CPU prototype matched NumPy on all 384 generated text predictions,
all 54 Qwen3-VL predictions and all 15 Gemma 4 video predictions across the
tested modes. With the correction, aligned KV storage projects to
5.02–5.20× at 2.5-bit and 3.93× at 3.5-bit on seven model configurations at
32K. These CPU results preceded the M1 checks below.
[CPU results, per-layer regressions and projected allocation](evidence/cpu_channel_value_correction_20261206.json)

The isolated Metal value-correction kernel compiled at both supported
width limits. Replaying its first FP32 formula on CPU disagreed with the
native reference on 77 of 17,280 stored FP16 correction entries. A
compensated sum matched all 17,280 in the same replay.
[Packing checks and fixture scope](evidence/cpu_metal_value_packing_20261206.json)

On M1, the integrated corrected layout reproduced all 1,105,920 generated
key indices, all packed value codes and all same-scale FP16 correction
entries. Ordinary and masked attention matched NumPy within 0.0000012
absolute. A video fixture initially detected 1,534 changed logits across
three query rows before the first compressed page became visible. The
decoder now uses the paged-FP16 kernels while attention reads only FP16
pages. All 6,144 hot logits matched their controls on replay. The text
decoder matched all 384 generated NumPy top tokens, and the Qwen3-VL and
Gemma 4 video checks matched all 69 across the tested modes.

On the 536-token Qwen3.5 0.8B retrieval pair, FP16, standard centered
packing and the corrected layout all returned `5193` and `UNKNOWN`.
On the two 64-frame Qwen3-VL 2B questions, both corrected precisions
reproduced every FP16 output token. All three answered `00:00` for
the eight-second event and `00:20` for the twenty-second event.
Centered 2.5-bit scored 0/2, corrected 2.5-bit scored 1/2, and both
3.5-bit layouts scored 1/2 at the one-second tolerance. The separate
channel-only layout missed one of 384 generated text predictions on
Qwen3.5 MoE. It remains experimental.
[M1 readbacks, decoder logits and matched checkpoint answers](evidence/apple_m1_channel_values_decoder_and_answers_20261206.json)

Two generated FP16 pages exposed rounding errors in the CPU and NumPy
channel-key encoders. A seeded random draw lay within one rounding step
of the exact threshold in each case. Both encoders now compare the
integer fraction exactly. CPU, NumPy and M1 GPU page readbacks all
selected code 2 for the three-bit key and code 3 for the four-bit key.
[Seeded boundary cases and readback checks](evidence/apple_m1_channel_rounding_boundaries_20261206.json)

A generated one-layer Qwen3 lookup checks whether the decoder reads the
requested record from a cold page. Swapping two payloads, changing the
query address, or removing its record changes the expected answer. The
native CPU contiguous control and both experimental channel-key modes
returned all 36 expected answers across 536, 32,768 and 131,072 tokens.
The largest absolute error in the three answer logit gaps versus NumPy
was 0.00074. This fixture uses two nonzero records and one 64-wide KV
head. At 128K the 2.5-bit page payload was 6,316,032 bytes, while the
page allocations still occupied 33,554,432 bytes because of alignment.
For the corrected layout, the first 32K Qwen3 4B replay stopped during
contiguous FP16 prefill at 17% free memory. The retry keeps the original
checkpoint, prompt, 512-token prefill chunks and 16-token answer cap,
and submits one prefill pass per command buffer. On a generated Qwen3
fixture that setting preserved all logits in FP16 and both corrected
precisions. Both corrected precisions also reproduced every FP16 output
token and the exact patched file on the 399-token Qwen3.5 4B edit.
[Short edit controls and prefill comparison](evidence/apple_m1_corrected_399_code_edit_20261206.json)
[Generated lookup results and real replay settings](evidence/cpu_qwen3_generated_lookup_20261205.json)

A denser generated lookup exposed an absent-key failure in the corrected
value layout. When three quarters of the rows carried a blue payload for
the other address, both packed precisions answered `BLUE` instead of
`UNKNOWN`. The page-wide correction had changed exactly-zero values.
The corrected decoder now fits and applies the mean only to nonzero
value rows. On CPU it recovered all ten prior misses and answered all
36 density-sweep cases correctly. In a separate absent-record test,
either 3/4 or 63/64 of the rows carried the other address. Across both
query addresses and both precisions, the original layout returned
`UNKNOWN` in 2/8 cases at each of 536, 32,768 and 131,072 tokens.
The repair returned `UNKNOWN` in 8/8 at every length. Paged FP16
passed 4/4 per length. On the 536-token Qwen3.5 0.8B checkpoint control,
paged FP16 and both repaired precisions returned `5193` with the record
present and `UNKNOWN` with it absent. All six token streams matched the
saved contiguous Metal FP16 answers, including their stop tokens.
Replaying the saved
retrieval, video, and edit attention inputs produced identical outputs
before and after the fix at each precision. Those cold pages contained
no zero value vectors. Physical Metal validation is pending.
[Sparse-value regression, decoder scores and captured attention comparisons](evidence/cpu_nonzero_value_correction_20261206.json)

The Gemma 4 video runner now accepts the corrected-value layout. On two
four-frame generated checkpoints with 128- and 512-wide global heads, CPU
FP16 and both packed precisions reproduced the MLX tokens on both turns.
Each packed run read 125 visual tokens from cold pages. A separate
three-frame 512-wide fixture matched NumPy on all 12 checked logit rows
by top token. For the real E2B checkpoint, preprocessing reproduced all
64 saved frame hashes on each long clip and all four original prompts.
The repaired layout's M1 timestamp scores are pending.
[Gemma 4 runner, fixture and timeline checks](evidence/cpu_gemma4_corrected_video_replay_20261206.json)

In the same comparison, moving one scalar bit per coordinate from values
to keys reduced median error from 0.904 to 0.353 at 2.5-bit and from
0.312 to 0.142 at 3.5-bit. The experimental CPU pager packed 509 pages
and matched NumPy within 0.000000042 of peak output at both precisions.
This allocation increased error on the generated model. Reducing the
QJL correction using the previously tested coefficient instead gave
0.925 at 2.5-bit and 0.228 at 3.5-bit in NumPy. On a generated
299-token decoder input, contiguous FP16, centered 2.5-bit and the
asymmetric 2.5-bit allocation each matched all 107 NumPy top tokens on
CPU. The two packed paths produced identical logits up to the first
cold-page read and distinct logits afterward. The asymmetric allocation's
32K end-to-end retrieval answer remains unmeasured.

The retrieval runner can pair each prompt with an absent-depot control.
Only the depot name on the planted record changes. At 131,072 tokens,
both local Qwen3 4B and Qwen3.5 4B tokenizers reproduced the matched
inputs at 10%, 50% and 90% depth. For that prompt length, contiguous FP16
K and V alone take 18 GiB across Qwen3's 36 attention layers, exceeding
the M1's 16 GiB of unified memory. Qwen3.5's eight conventional attention
layers use 4 GiB for K and V. Weights, recurrent state, scratch and answer
tokens are additional. On the 256-token pair with the record at 50% depth,
the local Qwen3.5 4B CPU FP16 control returned `1883` when the depot was
present and `UNKNOWN` when it was absent. Contiguous Metal FP16 also
answered both short controls correctly. The first 128K Metal FP16 run
stopped at the memory-pressure guard during prefill, before producing an
answer. The 4B checkpoint still needs scores for both 128K controls.

The smaller Qwen3.5 0.8B checkpoint uses the same tokenizer vocabulary.
On the M1 it answered both 256-token midpoint controls with the same tokens
as its CPU FP16 reference, including the terminator. Its 128K control uses
the original 4B prompt token files. On the present case, 484.0 seconds
of prefill produced the correct four digits from the record at position
65,512. The first absent attempt stopped at the host memory-pressure guard.
Its retry finished prefill in 480.6 seconds and reproduced all five present
output tokens, including the terminator. The prompt pair differed only at
position 65,520. Both checkpoint templates independently reproduced the
saved input bytes. For its 8-query-head, 2-KV-head,
256-wide geometry, a generated four-layer hybrid decoder matched all nine
NumPy top tokens in each of three CPU runs. Peak logit differences relative
to the reference scale were 0.00047% for FP16, 0.080% for centered 2.5-bit
and 0.018% for centered 3.5-bit. Those fixture scores cover two cold pages.

Adding a recurrent layer after that attention layer exercised grouped-query
matrix attention during both prefill and decode. All 45 Metal top-token
choices across FP16 and the two packed precisions with matrix attention on
and off matched NumPy. Each enabled run issued two multi-row and eight
single-row matrix dispatches. The four-layer decoder's final attention
layer needed only single-row dispatches. On the real 0.8B checkpoint,
all five configurations reproduced the CPU FP16 answers and terminators on
the 256-token early-record pair. All 19 record tokens were on a compressed
page in each packed run.

On the same 0.8B checkpoint, scalar and grouped-query matrix attention
selected identical next tokens at both 2,048 and 4,096 input tokens.
At 4,096 tokens the single prefill took 9.11 seconds with scalar attention
and 9.24 seconds with matrix attention at 2.5-bit. At 3.5-bit the times
were 9.17 and 9.79 seconds, respectively. The 128K packed retrieval
replay therefore uses scalar attention at both precisions. The 32K decode
gate requires a separate, replicated measurement.
[M1 fixture, retrieval and prefill results](evidence/apple_m1_qwen35_08b_centered_prefill_20261205.json)

A 287-token generated hybrid fixture exercised rotary positions through
131,078 using two timestamped feature pairs. The native CPU decoder matched
all nine NumPy top tokens with contiguous FP16, paged FP16 and both
centered modes. The packed runs read two cold pages. MLX-LM on CPU, given
the same feature rows and rotary coordinates, also matched all nine FP16
choices. Wrapping NumPy's positions at 65,536 changed the logits by 2.83%
of their peak. These checks exercise the position arithmetic with a short
cache. The full 128K retrieval comparison still needs the long prompt.

The Qwen3.5 4B snapshot names its chat terminator in the tokenizer and has
no generation config. The 0.8B snapshot has a generation config with
sampling settings and takes its stop IDs from the tokenizer and model config.
The native decoder formerly continued through the 4B chat
terminator to the end-of-text token. With the tokenizer EOS included,
all four Metal cache modes returned `1883` and `UNKNOWN` on the 256-token
pair and stopped at the chat terminator. Rescoring the saved 399- and
16,384-token edits at that boundary removed two tokens per answer. All
six patches still reproduced the historical file byte for byte.

On a second 256-token pair at 10% depth, the full target record lay inside
the first packed page. Centered 2.5-bit on Qwen3.5 4B matched every CPU FP16
output token on both the present and absent prompts. The independent
channel-scaling variant produced the same two answers and token IDs.

A synthetic CPU attention probe filled one 64-wide head with 131,072
generated KV rows. It planted three distinct key/value pairs at 10%, 50%
and 90% depth and varied the codec seed on the same data. Across 12 seeds,
centered 3.5-bit retrieved all 36 planted values and centered 2.5-bit
retrieved 35. Both passed all 12 absent-key controls. In the 2.5-bit miss,
the NumPy oracle reproduced a distractor's scaled score rising from 3.00
in FP16 to 26.98. The QJL residual correction contributed +27.91 to that
score. The target scored 23.97. These results exercise the pager and an
individual attention head. End-to-end 128K model retrieval remains open.

On a generated four-layer hybrid checkpoint with 1,030 input tokens,
NumPy and native CPU 2.5-bit KV chose token 350 after input 1,026.
Metal with 128- or 512-token prefill chunks chose token 125. The NumPy
logit margin was 0.00134. The stock and bounded-command-buffer Metal
builds produced byte-identical logits at each chunk size. Reducing the
Metal chunk to eight tokens recovered all six NumPy winners, including
350. Disabling chunked DeltaNet recurrence alone at chunk size 128 did
not recover it. FP16 and 3.5-bit matched all six NumPy winners at both
larger chunk sizes.

With `--prefill-f32-inputs`, Metal kept the 128-token chunk and recovered
token 350. Across FP16 and both packed modes it matched all 18 NumPy
predictions on this fixture. On four fresh Qwen3.5 and Qwen3-Next inputs
of 337 or 543 tokens, both settings matched all 84 NumPy predictions.
The new setting changes the dense projection path. The MoE fixtures
produced byte-identical logits with either setting.

On the disputed row, rounding only the prefill projection inputs in
NumPy reproduced the switch to token 125. Swapping only the packed keys'
residual-sign bits between the two NumPy runs also switched the answer.
Changing only the scalar indices or only the page centers kept token 350.
This isolates the failure on one generated input. The 32K retrieval
comparison uses the original prompt and the same precision flag on
contiguous FP16 and both packed modes.

With this flag, the 256-token Qwen3.5 4B controls returned `1883` for
the present record and `UNKNOWN` for the absent record. Both packed
modes matched every contiguous FP16 output token on both controls.
On the saved 32K Qwen3 4B prompt, the memory guard stopped the replay
during contiguous FP16 prefill, before any mode produced an answer.

The decoder now reserves reduction scratch for the rows that can reach
the split attention kernel. Paged attention uses its own scratch, and
FP32-input prefill skips the unused half-precision gate buffer. With a
512-token capacity and chunk, Metal's allocation after loading Qwen3 4B
fell by 72.6 MiB for contiguous FP16 and 74.5 MiB for 2.5-bit. On the
1,025-token generated prefill plus five forced tokens, all three cache
modes produced byte-identical logits before and after this change. On a
fresh 32K replay with FP32 prefill inputs, contiguous FP16 returned
`1883` in the original five tokens. Prefill took 344.7 seconds on the
M1. Centered 3.5-bit matched all five FP16 tokens after 6,087 seconds of
prefill. Centered 2.5-bit emitted `UNKNOWN` and the stop token after
6,072 seconds. That miss occurred within the 16-token answer budget.

The 131,072-token contiguous FP16 retrieval control used 128-token
prefill chunks and eight passes per command buffer. It stopped before
answering on the 16 GiB M1. The process
footprint reached 6.4 GiB, and the system-wide free-memory percentage
fell to 19%, below the lab's 20% threshold.

The 4B paged-FP16 retry passed both short Metal controls and began the
original 131,072-token midpoint case with 53% system-wide free memory.
With 128-token prefill chunks it stopped at the memory guard after
87.1 minutes. The decoder emitted no answer tokens. This leaves 128K
task accuracy unscored on both FP16 layouts. The original 4B present
and absent prompts are queued for both centered precisions with the
original 16-token answer budget. Each mode passed its short FP16
comparison first. Those 128K rows can be scored against the planted
answers independently of the outstanding long FP16 comparison.
The retrieval runner now also supports this workflow directly. On a
512-token generated present/absent pair, separate centered 2.5- and
3.5-bit runs reproduced the combined run's tokens, answers and
first-token margins on all four packed rows. The offline comparison
reproduced the original 32K Metal scores and rejected a mismatched
prompt, a different prefill chunk and a changed generation file in tests.

An opt-in file-backed layout for the FP16 control stores full committed
blocks in unlinked, aligned mappings. On a generated 1,025-token CPU
prefill and its continuation, all 3,072 output logits were byte-identical
to ordinary paged FP16. All six greedy choices matched the NumPy reference.
Generation produced the same three tokens while the decoder reported
524,288 file-backed bytes. A separate generated fixture sealed 16 MiB
across 256 full pages, then read every byte. In two fresh M1 processes
per layout, the macOS process footprint grew by 16.45–16.50 MiB on the
heap and 0.50–0.55 MiB with file backing. Resident memory after the read
grew by about 16.5 MiB in both layouts, and all four checksums matched.
On the same generated decoder fixture, mapped and heap-backed Metal
FP16 produced identical logits and generated tokens. All six Metal top
tokens matched NumPy. A separate M1 check bound eight 2 MiB pages and
their FP16 sink as shared Metal buffers and dispatched a GPU read of
every FP16 word. All 2,304 checksums matched in each of four fresh
processes. After GPU completion, process footprint had grown by 18.28 MiB
on the heap and 2.06–2.08 MiB with file backing. Metal reported 16.12 MiB
of additional buffer allocations in both layouts. Real 128K prefill
pressure and the retrieval answers remain open.

The file-backed writer now writes directly from the stored FP16 rows.
A generated 201-token fixture with the 4B model's page geometry sealed
three 2 MiB pages. It reproduced every mapped byte and eliminated all
three page-sized temporary heap allocations observed in the prior writer.
Two injected write failures preserved the committed prefix and both
retries reproduced the heap-backed result. This fixture measures page
allocation and correctness. The real 128K control still needs to finish.

A failed file creation exposed a separate decoder error. The pager kept
its committed prefix, but the hybrid decoder had already advanced its
recurrent state. On a generated Qwen3.5 retry, all 2,560 CPU logits and
all 2,560 Metal logits differed from clean runs. CPU now preserves the
recurrent state on passes that can write a backing file. Metal keeps the
previous state bank until publication succeeds. Both backends reproduced
every clean logit on the same retry. On generated Qwen3.5 and Qwen3-Next
checkpoints, both also passed retries with changed inputs at five start
positions and a shorter speculative acceptance after a failed page write.

A timed video exposed another retry issue. If a file-backed page failed
to seal, the decoder could carry a future frame's rotary position into
the next text token. CPU and Metal now advance that position through
the committed tokens and release the consumed feature rows when prefill
exits. In four generated CPU cases the repaired decoder reproduced the
clean run's logits byte for byte on all five continuation tokens. The
previous binary failed the same check. Metal readback is pending.

Contiguous Metal prefill accepts a `prefill_passes_per_buffer` tuning
setting for memory experiments. The default submits the full prompt in
one command buffer. An earlier M1 comparison of an eight-pass bound used
a 2,048-token generated prompt with eight-token chunks. In two run orders
peak process footprint fell from 13.70 to 12.58 MiB and from 13.78 to
12.63 MiB. All five output-logit rows matched byte for byte in each pair.
On the current source, a recording command queue checked token positions,
image-block boundaries and final-logit selection across 540 generated
schedules. In 14 M1 fixture runs, the current and previous builds produced
byte-identical logits for each matched prompt and cache mode. Contiguous
FP16 also reproduced those logits with one or eight passes per buffer on
both the 257-token and 2,048-token prompts.
The 128K memory and answer checks still require the decoder
to finish that workload on hardware.

On a generated fixture with the Qwen3.5 0.8B OptiQ head geometry and
mixed 4-bit and 8-bit weights, all four CPU cache modes matched the
NumPy top token on all nine scored rows. On the local checkpoint, CPU FP16
returned `1883` and `UNKNOWN` on the same 256-token inputs used for 4B.
Paged FP16 and both centered packed modes matched every contiguous FP16
output token on both questions, including the stop token.
At the last prompt query, positions 4–67 occupied a packed page and the
record at positions 104–122 was still in FP16. On the saved 128K midpoint
pair, the record begins at position 65,512 and falls entirely on cold pages
by the last prompt query under the same 128-token tail policy.
Its six full-attention layers have two KV heads each. On 15 generated
sequence lengths through 707 tokens, the allocation formula matched
the native pager in each mode tested. At 131,072 prompt tokens plus
16 answer slots it projects 1,536 MiB for paged FP16, 289 MiB for
centered 2.5-bit and 385 MiB for centered 3.5-bit, counting aligned
KV pages and private rows. The subsequent 128K target-present run measured
385.17 MiB for centered 3.5-bit and returned the same five tokens as FP16.
The matched 2.5-bit run occupied 289.27 MiB and missed the code.
[128K target-present result](evidence/apple_m1_qwen35_08b_128k_centered_3_5_present_20261205.json)

On December 5, the same 0.8B checkpoint answered a second 256-token
CPU pair with the 19-token record at positions 29–47. At the final prompt
query the decoder reported that positions 4–67 were already packed.
Contiguous FP16 and both centered precisions returned `1883` when the
record was present and `UNKNOWN` when its depot was renamed. Both packed
modes matched every FP16 output token. Sixteen generated boundary cases
checked the reported interval immediately before and after compression.

An isolated paged-FP16 prefill experiment feeds the existing tiled Metal
attention kernel directly from sealed pages and the current pass. The
shader compiled for head widths 64, 128, 256 and 512. On CPU, its address
calculation matched all generated key and value coordinates in 392 cases,
including 192 in which the partial page and current pass spanned more than
64 rows. A deliberately incorrect head offset failed the same check.
Across six generated Gemma 4 and Qwen3.5 decoder cases, the native CPU
reference matched NumPy's top token on all 63 output rows. On the M1,
both 97-token-chunk Gemma cases issued eight tiled dispatches each and
matched all 15 NumPy predictions each. The seven-token-chunk case took the
scalar path and matched all 15. The four-layer hybrid's only full-attention
layer was last, so none of its three runs issued a tiled dispatch. The
2.5-bit scalar and tiled-enabled runs both missed the same one of six
NumPy predictions. A follow-up fixture also places a recurrent layer
after full attention so intermediate attention outputs are required for
every prefill row. It uses 256-wide heads and four query heads per KV
head. Across seven four- and five-layer cases, both CPU and Metal agreed
with NumPy on all 63 top tokens. With 128-token chunks, the five-layer
model dispatched the tiled kernel three times at paged FP16 and twice
at each packed precision. Prefill speed remains open.

The native Metal decoder now exposes this prefill path through the opt-in
`paged_flash_prefill` tuning field. The retrieval and edit runners record
the actual tiled dispatch count. Across ten generated decoder cases, CPU
and M1 Metal each matched all 108 NumPy top tokens. The largest logit
difference between tiled-enabled and scalar paged Metal, divided by the
peak scalar logit magnitude, was 0.000087. File-backed and heap-backed
paged FP16 produced identical logits. Four further Gemma 4 image cases
checked tiled visibility across a sealed page against contiguous FP16 and
NumPy. The local Qwen3.5 4B then matched every contiguous FP16 output
token on both 256-token controls, answering `1883` and `UNKNOWN`.

At 4,096 tokens, the same 4B model answered `1883` and `UNKNOWN` in
contiguous, scalar paged and tiled paged FP16. Every output token matched.
Each tiled prefill issued 224 dispatches. With the same file-backed pages,
the present/absent prefills took 28.9/18.8 seconds tiled and 44.1/42.8
seconds scalar. Contiguous FP16 took 21.3/18.7 seconds. These were single
correctness runs on the 16 GiB M1 (macOS build 25G83), with zero warmups
and one prefill per case and mode. The 128K answer and 32K decode gates
remain open.

A second 128K CPU probe used 16 fresh pairs of data and codec seeds. Paged
FP16 and centered 3.5-bit retrieved 48/48 planted values. Centered 2.5-bit
retrieved 47/48. Each passed all 16 absent-key controls. Preserving four
high-residual keys per page in FP16 recovered the missed value at the cost
of four extra FP16 vectors per head and cold page. An experimental 2.5-bit
allocation instead moved one scalar bit from values to keys, keeping the
one-bit QJL correction. It passed 48/48 on the same inputs and all 16 absent
controls. Both experiments also recovered the earlier seed-31 miss.

Those 16 data seeds sampled overlapping ranges of distractors. A follow-up
froze the allocation and used 32 disjoint ranges. FP16 and centered 3.5-bit
passed all 96 planted and 32 absent queries. Centered 2.5-bit passed 94/96
planted and 32/32 absent. Moving a bit from values to keys recovered both
planted misses, but a value channel reached 0.111 on one absent query,
above the 0.1 limit (31/32 absent). The top distractor received 89.7% of
the attention weight. Holding the native weights fixed, NumPy reproduced
the 0.111 activation with one-bit values and measured a maximum of 0.0144
with three-bit values. All three exact target channels on that distractor
were zero.

On a generated two-layer decoder, the asymmetric allocation preserved the
measured page payload and peak allocation at both bit budgets. Its CPU path
matched the NumPy reference's top token on all 107 rows at each budget.
On 16 queries from the first layer of each of two real Qwen3 4B prefixes,
the 2.5-bit change reduced median relative attention-output error against
FP16 from 0.454 to 0.135 for retrieval and from 0.608 to 0.127 for edit.
On a random-weight fixture the error increased from 0.278 to 0.357.
The allocation remains experimental. The 64-frame replay below measures
whether the smaller attention errors carry through to timestamp answers.
On the 8,192-token Qwen3 4B retrieval replay with the record at 10% depth,
both experimental allocations returned `1883` and matched all five FP16
tokens. Both original centered allocations had also passed this case.
After generation the experimental pager reported 251,854,848 live aligned
page bytes at 2.5-bit and 326,172,672 at 3.5-bit, with zero private-row
bytes. Against 1,208,549,376 FP16-equivalent KV bytes, this gives 4.80×
and 3.71× respectively for the page allocations. These counters exclude
Metal scratch, codec tables and other process memory.

The Qwen3-VL video replay also provides a first-layer diagnostic. For the
last 16 prompt positions on each turn, the 2.5-bit allocation change
reduced median relative attention-output error against contiguous FP16
from 1.194 to 0.649 and from 1.164 to 0.655. At 3.5-bit the errors fell
from 0.679 to 0.301 and from 0.708 to 0.319. These comparisons use the
same Q, K and V from the native FP16 decoder on the 64-frame input.

Of the 1,728 cold positions visible at each answer, 258 contain text,
timestamps or delimiters and 1,470 contain visual features. At 2.5-bit,
restoring only the nonvisual keys to FP16 reduced median first-layer
attention error from 1.194 to 0.706 on turn one and from 1.164 to 0.772
on turn two. Restoring only the visual keys gave 1.210 and 1.171.

A separate experiment grouped the keys of each head on a cold page by
distance and stored two FP16 means plus a 64-bit assignment mask. For
128-wide heads this adds 264 bytes per head per page. At 32,768 tokens
the allocation formula for Qwen3-VL 2B projects 4.97× compression at
2.5-bit with two means, compared with 5.20× with one. Generated native
page allocations checked the formula through 707 tokens. Keeping the value
precision fixed, 2.5-bit first-layer error fell to 0.660 and 0.686 on
the video turns. It fell from 0.454 to 0.204 on retrieval and from 0.608
to 0.119 on edit. On a random-weight fixture it rose from 0.278 to 0.284.
The experimental CPU decoder matched NumPy at 2.5-bit on 107 generated
logit rows. At 3.5-bit every top token matched, but the maximum logit
difference reached 1.074% of the reference scale, above the 1% fixture
limit. All row assignments agreed on the four layer-pages. Supplying the
same native FP16 cold keys and values to NumPy reduced the peak logit
difference to 0.0024%. On Metal, the two-center packer passed the NumPy
comparison on all 12 generated pages. The 2.5-bit decoder matched all 107
top tokens, but its peak logit difference reached 3.06% against a preset
2% limit. Paged FP16 measured 0.011% against its NumPy reference on the
same inputs. The experiment stopped before the video replay.

A separate CPU experiment kept both scalar precisions at two bits and
reduced the weight of the QJL correction. It fixed the coefficient in
advance at `1 / (1 + π/2 − 1/d)`, about 0.39 at head width 64. On a
2,048-row fixture, native and NumPy agreed on all top positions and the
three output channels to within 0.000001. Across another 32 disjoint 128K
fixtures, standard centered 2.5-bit passed 95/96 planted and 31/32 absent
queries. The reduced correction matched FP16 on all 96 planted and 32
absent queries. Omitting the correction passed 94/96 and 32/32.
These are single-head synthetic results. The decoder default is unchanged.

The opt-in `--kv-orthogonal-sketch` uses orthogonal directions for the
one-bit key residual. It keeps the scalar key and value encodings and the
number of bytes per page. On a 299-token generated checkpoint, native CPU
and NumPy agreed on all 264 packed top tokens across two prefill boundaries
and both precisions. On 32 previously tested single-head 128K fixtures,
orthogonal 2.5-bit recovered 96/96 planted queries, up from 94/96 with
Gaussian directions. Both passed 32/32 absent queries. At 3.5-bit both
sketches passed all 128 queries.

On a fresh set of 32 pairs of codec and input seeds, paged FP16 and
orthogonal 2.5-bit again passed all 96 planted and 32 absent queries.
Gaussian 2.5-bit passed 94/96 and 32/32. On its two misses the planted
position received 0.315 and 0.337 of the attention weight. Orthogonal
2.5-bit assigned more than 0.999 to that position in both cases. Both
3.5-bit modes passed all 128 queries on this set.

On the final 16 first-layer queries of the original Qwen3 4B 32K retrieval
prompt, the median relative attention error fell from 0.904 to 0.473 at
2.5-bit and from 0.312 to 0.142 at 3.5-bit. On the two Qwen3-VL 2B
64-frame video turns, 2.5-bit error fell from 1.194 to 0.875 and from
1.164 to 0.825. These measurements reuse the same activations from the
FP16 decoder. The full Metal answer replays on those prompts are pending.

On the local Qwen3.5 0.8B checkpoint, CPU FP16 and both orthogonal packed
modes returned `1883` and `UNKNOWN` on the two 256-token early-record
prompts. Each packed mode reproduced every FP16 output token, including
the stop token. All 19 record tokens lay on a cold page for the final
prompt query. Standard centering also passed these cases. On generated
Qwen3-VL dense and MoE fixtures, the CPU decoder matched every NumPy top
token through the first query that read compressed frame features.

A further experiment rescaled the centered key coordinates before packing
and applied the reciprocal change of basis to each query. Fixed power-of-two
scales derived from the checkpoint's query/key RMSNorm gains made no change
to page size. On the 64-frame video, the 2.5-bit first-layer median relative
errors on the two questions fell from 1.194 and 1.164 to 0.065 and 0.070.
At 3.5-bit they fell from 0.679 and 0.708 to 0.024 and 0.020. Holding keys
exact while packing only values gave 0.038 and 0.030 at 2.5-bit.
The experimental native CPU implementation matched NumPy attention on 72
generated shapes to within 0.000001 and all 107 top tokens of a generated
two-layer decoder at each bit width. Metal shader compilation passed.
The NumPy reference exposes `key_scales_from_norm_gains` and a `key_scales`
argument on `TurboQuantOracle`. It reproduced the independent, explicitly
rescaled calculation exactly on all 72 generated shapes.
Across 50 additional positions earlier in the same video prompt, fixed
scaling lowered first-layer error at every position at both bit widths.
Median errors were 1.151 → 0.113 at 2.5-bit and 0.704 → 0.048 at 3.5-bit.
Rolling the same scales by a third of the head width gave 1.413 and 1.458.
On the two-layer random-weight fixture, scaling increased median error in
both layers at both bit widths.
On M1 the 72 isolated Metal attention cases matched NumPy within
0.00000056. The 2.5-bit generated decoder disagreed on one of 107 top
tokens and reached 31.2% peak logit error against a 2% limit. This
configuration stopped before the video replay.

To test sensitivity to absolute position, the first-layer diagnostic applied
a common RoPE shift to the same 212-token retrieval and edit prefixes. This
preserves exact query-key dot products before rounding. At a shift of 32,768,
the retrieval prefix's 3.5-bit median relative attention error was 0.139
with centering, 0.237 with independent channel scales and 0.022 when both
coordinates of a rotation pair shared a scale. The corresponding edit
errors were 0.154, 0.361 and 0.026. These are position shifts on short
prefixes. The NumPy oracle supports full and partial rotary spans.

Repeating the retrieval check through all 36 Qwen3 4B layers showed why
independent channel scaling remains opt-in in the lab. At the original
positions it increased median attention error in 26 layers at 2.5-bit and
27 at 3.5-bit. With the 32K position shift it increased error in 35 of 36
layers at both precisions. Tying RoPE pairs brought the median across layers
back to 0.120 at 2.5-bit and 0.061 at 3.5-bit, close to centering alone
(0.120 and 0.060). Each layer received the native FP16 model's inputs.

The paired-scale CPU prototype reproduced the NumPy scale tables on full
and partial RoPE fixtures. On a generated two-layer decoder, all 107 top
tokens matched at both bit widths. At 3.5-bit the full-logit difference
reached 2.41% of the reference scale, above the 1% fixture limit. On the
first cold page of layer two, the independently computed inputs produced
two different scalar indices and 18 different QJL signs. Replacing only
those indices and signs in the reference reduced peak logit error to
0.0051%. The paired-scale prototype remains experimental.

The first real-code replay used 8,192 tokens of historical Lōkahi source
and the MTP diagnostic fix in `3898e85`. The scorer applies each proposed
diff to an isolated copy of the pinned parent file and compares the result
with the historical fix. The known patch passed. The contiguous FP16
control generated an applicable diff that left the original code intact.
A second FP16 control put the target excerpt later in the input and
specified the replacement. The model emitted the requested assignment
but its diff did not apply to the pinned parent. The real-code parity
gate remains open.

A separate [16K edit replay](IMPROVEMENT_LOOP.md#phase-2-historical-code-edit)
asked Qwen3 4B to add the historical fragment-layout check from `0fd8aae`
to the vision constructor. Contiguous Metal FP16 and MLX-LM 0.32.2
generated the same 512 tokens. Both copied source code until the output
limit and produced no applicable diff. Native prompt lookup accepted 378 of
519 proposed tokens and reproduced all 512 ordinary FP16 tokens. The pinned
historical diff passed the same scorer, and an applicable wrong edit failed.
The same historical edit now has prepared 65,536- and 131,072-token inputs.
The longer input draws on 13 distinct source files from the pinned parent.
On both local Qwen3 4B and Qwen3.5 4B tokenizers, native and Transformers
produced identical IDs and the 16K inputs reproduced the original replays
byte for byte. The later 128K paged FP16 replay recreated the historical file.

A 294-token control gave Qwen3 4B the same edit request and just lines
61–76 of the parent file. With contiguous CPU FP16 it emitted 137 tokens.
It wrote the requested call before kernel compilation and split the old-file
diff header across two lines. Qwen3.5 4B received the same excerpt and
request in its answer-only template (313 prompt tokens). It emitted 311
tokens, placed the call before compilation, and repeated the hunk. Git
rejected both patches.

In a separate 315-token Qwen3.5 CPU FP16 diagnostic, the model returned
a JSON insertion with the correct new line and target statement. Its
anchor omitted the four leading spaces in the parent file. The exact-line
editor rejected it, so the file edit still failed.

With one unrelated unified-diff example and the 16-line target excerpt,
Qwen3.5 4B CPU FP16 generated a 166-token patch on a 399-token input.
Git applied it to the pinned parent and the resulting file matched
`0fd8aae` byte for byte. Centered 3.5-bit produced the identical diff
in a Markdown code fence (171 output tokens) and passed the same strict
file check. Centered 2.5-bit matched all 166 FP16 tokens and produced the
exact file. The prompt builder reproduces the 399-token control and
inserts distinct parent-revision files between the target and
the request for the 16K and 128K inputs.

With the same example and 16,384 input tokens, contiguous Metal FP16 and
both centered TurboQuant modes recreated the historical target file byte
for byte on the M1. The 3.5-bit replay matched all 171 FP16 output tokens.
The 2.5-bit replay returned the same diff without the Markdown fence
(166 tokens). Prefill took 87.7 seconds for FP16, 343.3 seconds for
3.5-bit and 336.0 seconds for 2.5-bit. At the end of generation, logical
FP16 KV bytes divided by aligned resident page bytes plus private rows
gave 4.00× at 3.5-bit and 5.32× at 2.5-bit. These figures describe KV
storage on this edit. File-backed paged FP16 also recreated the target
at 128K. The 128K packed edit comparisons remain open.
On the 399-token control, the smaller 0.8B checkpoint in native FP16
emitted a patch for `src/metal/metal_vision.mm`, omitting the required
`native/engine/` prefix. The scorer rejected the target. Correcting only
the two headers in a diagnostic still left a second hunk that Git could
not apply. The successful 16K edit above used the 4B checkpoint.
The edit runner can use file-backed FP16 pages for that control. On a
generated 129-token prompt, mapped and heap-backed paged FP16 on CPU
produced the same 512 output tokens. The mapped run reported 1,179,648
logical bytes in mappings and released its scratch files. The 128K
real-edit replay with this control subsequently recreated the target file.
Independent cache-mode runs can now score a patch against the historical
file even when the FP16 control stops. Their token-parity field stays null
until a matching FP16 row is available. A separate Git index check of the
saved 399- and 16K-token M1 outputs reproduced the expected file contents
and mode on all seven rows. The checkpoint tokenizer also reproduced every
ID in the 128K prompt, including the target excerpt at positions 115–305
and context from 13 files. [Historical edit evidence](evidence/apple_m1_qwen35_4b_historical_edit_20261205.json)

On the same 128K input with generated one-layer weights, independent CPU
runs produced 512 tokens each in mapped FP16 and both centered modes.
In both compressed runs, all 191 target-excerpt tokens occupied packed
pages at the first answer query. The three outputs failed the historical patch check. NumPy
reproduced each cache mode's first differing token on the shared history
at both 399 and 131,072 input tokens. [Generated fixture results](evidence/cpu_split_edit_128k_20261205.json)

The edit runner now rechecks host pressure during native generation on
macOS and records which prompt, cache mode and draft length stopped. Six
generated CPU replays reproduced the prior greedy and speculative token
streams and patch scores with this check enabled.

On the original 16,384-token prompt without the example, native Metal
Qwen3.5 4B FP16 emitted a 192-token patch. Git applied it successfully,
but the model inserted the check before compiling the kernel library.
The historical fix checks the library immediately after compilation.
The long-context edit gate remains open.

The paged decoder accepts causal image prefill, including chunked Qwen3-VL
M-RoPE and deepstack. It keeps image-derived pages outside the shared
token-prefix index. Generated two-image fixtures compare paged FP16 with
contiguous FP16 and exercise packed attention after image tokens move into a
cold page. The 3.5-bit fixture matched CPU and Metal top tokens. The 2.5-bit
fixture differed on one of 17 rows, where the two CPU scores were 0.091 apart
and the two Metal scores were 0.0005 apart.

A rejected multimodal prefill could discard pending frame features and
accept a speculative draft before the caller could roll it back. On a
generated Qwen3-VL clip, retrying after omitting the second frame pair
reused 207 text-only tokens on CPU and matched the text-only prediction
on all 17 rows. The corrected retry reused zero text tokens and matched
every clean-video logit in contiguous FP16, paged FP16 and both centered
packed modes. The CPU and Metal decoders now validate the input before
consuming either the features or the draft. The quantized dense and MoE
Qwen3-VL video-retry fixtures also passed on Metal in all four cache modes.

All 17 CPU predictions per mode also agreed with an independent NumPy
decoder on this clip. Feeding NumPy the exact native query, key and value
rows reproduced all three layers' attention outputs to within 0.0000012
absolute error. Computing those inputs independently changed one scalar
key code and seven residual signs on the centered 2.5-bit cold page
across the three layers and two KV heads. Substituting just the native
keys when encoding the cold page reduced the maximum logit difference
from 1.51% to 0.0038% of the peak native logit magnitude.

Qwen3-VL and Qwen3-VL-MoE now accept predecoded, model-sized RGB frame
pairs on CPU and Metal. Generated fixtures check distinct frames, odd clips,
deepstack rows and chunked decoder logits. A separate tiny dense Qwen3-VL
fixture compares pairwise NumPy features with MLX-VLM encoding the whole clip.

The [native video replay](IMPROVEMENT_LOOP.md#phase-2-video-timestamp-replay)
used the pinned Qwen3-VL-2B-Instruct-4bit on M1 with 64 frames at 2 fps
and two timestamp questions. Both native FP16 paths matched all MLX answer
tokens. All three returned 00:00 for the event at 8 seconds and correctly
returned 00:20 for the second event. Both TurboQuant modes with all cold
layers packed returned zero valid timestamps. With the first layer retained
in FP16, 2.5-bit returned empty answers on both turns and 3.5-bit returned
“2.2 seconds” on the first turn. On the second turn the 3.5-bit replay
returned 00:00 for the event at 20 seconds. Retaining the first layer
recovered neither event at either bit width. Packed video quality and
longer-clip coverage remain open.

With centering enabled and all eligible layers packed, the same 64-frame
clip scored 0/2 at 2.5-bit and 1/2 at 3.5-bit. At 3.5-bit the answers
were 00:00 and 00:21. The latter passes the one-second tolerance for the
20-second event. Contiguous FP16 reproduced 00:00 and 00:20 exactly.
With centering and the first layer retained in FP16, 3.5-bit matched every
FP16 output token on both turns, including 00:20 on the second turn. The
first event still scored a miss. At 2.5-bit the answers were `0.0` and
`00:00`, for a score of 0/2.

On the same 64-frame input, moving one scalar bit from values to keys
with centering enabled and zero retained FP16 layers reproduced both FP16
answers at 3.5-bit. The answer for the 20-second event changed from
`00:21` to `00:20`, leaving the score at 1/2. At 2.5-bit the model
returned `00:00` twice and scored 0/2. FP16 itself missed the 8-second
event. This clip leaves the longer-video quality gate open.

The native service now accepts `kv_fp16_layers` in its model-load
configuration. On a generated four-layer chat model, retaining two layers
changed the greedy answer after cold pages formed. Both service answers
matched direct CLI generation with the same layer count.

The fixture can also sample 64, 128 or 256 RGB frames from a generated
15- or 30-minute timeline. The local Qwen3-VL processor emitted every
expected source-time marker at all six shapes. The original 64-frame
control reproduced its saved pixel and prompt hashes. On M1, Qwen3-VL 2B
missed all four timestamps across the 15- and 30-minute timelines sampled
at 64 frames each. MLX and contiguous native FP16 gave the same answers.
Centered 2.5-bit and 3.5-bit also scored 0/4 with all eligible layers
packed. Only one of the eight packed answers matched the FP16 output tokens.
With no correct FP16 answers on these timelines, this replay cannot establish
whether compression preserves correct long-video answers.

Repeating the two timelines at 128 sampled frames on the M1 scored 0/4
in contiguous FP16 and at both centered precisions. Each second turn used
the first FP16 reply for that clip. FP16 returned `00:00` for both 15-minute
events and for the first 30-minute event. Its last reply, `1150.00`, missed
the 1,125-second event and the requested timestamp format. Centered 3.5-bit
matched the FP16 token sequence once and 2.5-bit never matched it. The CLI
encoded the frames and released the vision tower before loading the decoder.
This order reproduced both saved FP16 token sequences on the 64-frame,
15-minute control. The 128-frame MLX run stopped at the memory guard.

On the 64-frame, 15-minute control, loading the decoder after releasing
the vision tower reduced the native process peak memory footprint from
1.86 GiB to 1.29 GiB in both measurement orders. All four invocations
produced the same tokens.

At 256 frames, contiguous Metal FP16 answered `00:20` and `00:56`
on the 15-minute clip and `0:00` and `11:00` on the 30-minute clip.
All four missed. Each centered precision also scored 0/4, and all eight
packed answers differed from the corresponding FP16 token sequence.
Across both turns at all six duration and frame-count
combinations, the native decoder's 160,527 temporal and spatial position
coordinates agreed exactly with MLX-VLM 0.7.8. The RGB onsets, the
timestamp labels for every frame pair, and the mapping of all 43,904
video-token rows also matched the fixtures. On a separate generated
five-frame clip, native CPU FP16 matched MLX-VLM's top token on all five
output rows. Swapping the first two frame pairs changed two of those
predictions.

MLX-VLM subsequently finished both timelines at 128 and 256 sampled
frames by encoding two temporal patches per vision call. This kept the
same processor inputs, timestamps and questions. On the 64-frame
15-minute control it reproduced both stock MLX answers token for token.
Across the eight denser turns, the MLX and native FP16 prompts and output
content tokens matched exactly. MLX scored 0/4 at each density. Its
highest per-turn allocation was 3.50 GB across these dense runs.

Across all six long-video shapes, the generated RGB pixels first showed
each event at its intended source frame. The twelve corresponding prompt
time markers were within 0.3 seconds of those onsets. On the 30-minute,
64-frame blue-circle turn, the first visible pair carried the 1,125.2-second
marker. Contiguous FP16 answered “1181.2 seconds”, the marker on the next
pair, 56.2 seconds after the true onset.

The native video runner also accepts `--history native` to use each
mode's own first reply. Rebuilding all nine second-turn prompts from the
saved first-turn outputs on the 32-second, 15-minute and 30-minute clips
(64 frames each) reproduced the fixed MLX transcript's token IDs for FP16
on all three and for centered 3.5-bit on the short clip. The other five
packed conversations produced different input IDs. Their recorded
fixed-transcript scores apply only to the original prompts.

Qwen3.5 and Qwen3.5-MoE checkpoints with a video token and two-frame
patches can also consume timestamped video. On three generated frames,
the native CPU decoder matched the NumPy predictions with contiguous
FP16 and with both centered precisions after the frame tokens moved to a cold page. This
covered two checkpoint layouts for each family. On the tiny dense
checkpoint, whole-clip MLX-VLM matched the NumPy features, all position
coordinates and token predictions. The second real-checkpoint control
uses the original timeline, frames, questions and one-second tolerance
with Qwen3.5 4B and thinking disabled on both sides.

On these four 4B questions, MLX, contiguous Metal FP16 and both
centered precisions scored 0/4 within one second. The two FP16 errors
on the 15-minute clip were 3 and 12.5 seconds. On the 30-minute clip
they were 16 and 215 seconds. Centered 3.5-bit reproduced three of the
four FP16 replies token for token. Centered 2.5-bit reproduced none.
For these four prompts, the native position planner matched all 23,286
MLX-VLM position coordinates and mapped all 6,272 frame-feature rows in
order. The first visible red and blue frame pairs had timestamp labels
within 0.3 seconds of the source onsets in both clips. The recorded
answers still miss the original one-second threshold.

Qwen2.5-VL now accepts a contiguous video-token run and a sampled
frame-pair interval. In six generated cases the native planner reproduced
all 10,302 M-RoPE coordinates and all six continuation positions from
Transformers 5.20.0. For 32 pairs across 15 or 30 minutes, stock MLX-VLM
0.7.8 advanced the time axis by one per pair regardless of elapsed time.
It differed from Transformers at 1,567 coordinates on each fixture.
On the two actual 2,089-token first-turn prompts, the native planner
matched all 12,534 Transformers coordinates and both continuation
positions. Every frame pair's time coordinate tracked its source onset.
The MLX vision tower on CPU and the independent NumPy pair encoder
agreed within 0.000001 of peak feature magnitude on a five-frame clip.
On a separate generated 214-token prefill, contiguous FP16, paged FP16
and both centered precisions on native CPU each matched NumPy's top
token on all five scored rows. With the actual 3B checkpoint, the native
CPU encoder and MLX-VLM's FP32 vision tower on CPU agreed within
0.00000738 of peak feature magnitude across all eight 2,048-wide rows from
three 56×56 frames sampled from the 15-minute fixture. Swapping the two
temporal pairs produced an error of 0.741 on the same scale. The original
64-frame clips ran on the M1 with the local Qwen2.5-VL 3B checkpoint.
First, the four generated Metal cache modes matched CPU and NumPy on all
20 top tokens. On the 15- and 30-minute clips, contiguous FP16 and both
centered packed modes each returned token 15 (`0`) followed by the
checkpoint's stop token on all four questions. The expected onsets were
225, 562.5, 450 and 1,125 seconds. Each mode scored 0/4 with the original
24-token budget and shared FP16 first replies. These runs used one
generation per mode and question, with zero warmups on macOS build 25G83.
In each of the eight packed answers, all 64 feature tokens for the frame
pair containing the expected onset were already on compressed pages at the
last prompt query. Of the 2,048 visual tokens per clip, 1,909 were on those
pages on turn one and 1,973 on turn two. Both precisions stored key centers.
The [video replay CLI](IMPROVEMENT_LOOP.md#phase-2-video-timestamp-replay)
reproduced both frozen 2,089-token first-turn prompts for this checkpoint.
On a generated two-turn checkpoint fixture, each cache mode received the
contiguous FP16 first answer on turn two. Native CPU generation matched the
independent NumPy greedy choice for all 32 tokens across the eight rows.
An independent MLX-VLM CPU replay reproduced all 24 tokens for contiguous
FP16 and both centered modes on the same two turns. It used the NumPy
codec to reconstruct cold values and to compute the effective key for
each packed dot product. A real-checkpoint FP16 run reached the host
memory guard before answering. The resumed experiment loads one decoder
layer at a time. On a generated interrupted prefill it reproduced all
53,376 hidden values exactly after resuming.

Gemma 4 E2B is a candidate for an independent FP16 video control.
Its local MLX processor defaults to 32 frames and labels them by their
position in the sampled clip. A preprocessing check retained all 64 source
frames and supplied each frame's original time. After a four-frame fixture,
the two original long clips produced 4,096 visual slots each. The full
prompt tokens on both turns matched the installed Transformers timestamp
formatter, tested separately from its Torch image processor. On a tiny
E2B-shaped model with four generated RGB frames, whole-clip and frame-by-frame
MLX CPU FP16 encoding both matched NumPy's three greedy tokens. Peak logit
error relative to NumPy's peak stayed below 0.19%. A chunked MLX CPU replay
matched NumPy on 24 generated predictions across chunk sizes 1, 3, 7 and
128, including chunks ending inside a frame. The standalone replay also
matched all six NumPy tokens on a generated two-turn conversation with
256 visual slots. On the M1, the actual E2B checkpoint's first run stopped before producing
an answer. MLX requested 1,024 threads in a Metal attention kernel for
512-wide heads, exceeding that kernel's limit of 832. An opt-in grouped
matrix multiplication for those heads matched all nine NumPy token choices
across three chunk sizes on a generated CPU fixture. Across twelve generated
attention comparisons its maximum absolute error was below 0.0008 on both
CPU and Metal. With the grouped implementation and original timestamps, the
checkpoint answered `03:45`, `09:23`, `07:30` and `18:45`. The respective
absolute errors were 0, 0.5, 0 and 0 seconds. Each prompt used 4,096 visual
tokens. These are single-run answer checks on two generated clips.

The E2B checkpoint also clips the inputs and outputs of its vision
projections. On a generated four-frame model with this setting, the MLX
FP32 and NumPy visual features agreed within 0.00023% of NumPy's peak.
Omitting the clips changed the features by 79.8% on that scale. MLX FP16
features differed from NumPy FP32 by 0.391%, above the 0.3% comparison
used on the unclipped fixture. Splitting the frames changed the FP16
features by 0.062% relative to whole-clip FP16. All four chunk sizes
reproduced NumPy's three tokens with FP16 KV.

The native Gemma 4 video path encodes each sampled RGB frame separately
and places its feature rows at the checkpoint's video token IDs. A
three-frame CPU fixture checked frame order and the per-frame token budget.
After those visual blocks moved outside the FP16 tail, the final prompt
row and two decode rows matched NumPy's top token in contiguous FP16,
paged FP16 and both centered precisions. In a separate four-frame
fixture, all four CPU modes matched the complete MLX prompts and all six
NumPy answer tokens over two turns. These checks use generated weights.

On the physical M1, all 12 generated native Metal checks for clipped
vision and video passed. The real E2B encoder then processed the first
frame and the red event's onset frame from the 15-minute clip at 384×384.
Across 128 rows of width 1,536, its maximum absolute difference from the
independent MLX FP32 encoder was 0.0000214 (0.00042% of the reference
peak). Swapping the two output blocks increased the difference to 100.6%
of the peak. This comparison covers frame encoding.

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
    - Automatic page sharing across sequences through the radix index and
      across Gemma 4 `layer_kv_source` layers. A raw `layer_k_eq_v` projection
      still needs separate cache entries when key RoPE or value normalization
      produces distinct vectors.
    - `native/engine/src/kv_spill.{h,cpp}` stores immutable cold pages by
      SHA-256 using macOS `F_NOCACHE`. Generated fixtures exercise
      deduplication, corruption detection, resident lease preservation and
      atomic restore of the radix prefix.
  - `native/engine/src/metal/turboquant_attention.metal` —
    - GPU packing assigns a threadgroup to each key or value and uses SIMD
      shuffles for the first five Hadamard stages. Each group fits the scales
      and codebook indices, and key groups compute the residual projection.
    - Attention rotates each query head, scores packed keys with the QJL
      projection, accumulates packed and FP16 values under one online softmax,
      and inverse-rotates the packed contribution once per query head.
    - On Metal tier-2 argument-buffer devices, attention reads aligned pages
      from a shared GPU page table. Parallel splits compute local softmax
      states and combine them in one reduction. The serial page walk remains
      available on devices with the older binding interface.
    - The 2.5- and 3.5-bit split kernels load consecutive packed coordinates
      together, broadcast codebook values through SIMD lanes and keep query
      coordinates in registers.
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

The native allocator now reserves space before allocating each sealed page.
Staged tokens and partial pages reserve their FP16 row payload before allocation.
The model counts each committed row once across forks. FP16 backing files have
a separate byte limit. The C ABI can lower any of these three limits
between steps and refuses a reduction below live reservations. Packed spill
directories now enforce a persistent ceiling across processes. A publisher
checks the entire set of new content-addressed pages and its checkpoint
descriptor before writing. Identical content uses one reservation. Two
independent CPU workers racing to fill a one-snapshot budget admitted one
complete snapshot. The winner restored and decoded. A second test killed a
writer after three of 1,024 new objects became visible. Reopening the store
recovered the prior 29 bytes, and retrying admitted all 1,024 objects.

The text service now implements a shared `ram_budget_bytes` across loaded
models. Its request ceiling applies throughout prefill and decode, covering
mapped weights, CPU state and activations, Metal working buffers and KV.
The standalone service also enforces a shared `ssd_budget_bytes` across
the loaded models' FP16 scratch mappings. Durable packed-prefix stores
retain persistent directory ceilings.

Generated fixtures passed load and prefill refusal, wire admission below
the resident KV allocation, and recovery on the next request. A generated
one-layer sliding model evaluated 65,536 prompt tokens and eight output
tokens on CPU and Metal. Both reproduced the NumPy answer under a 48 MiB
RAM allocation ceiling and a 32 MiB scratch ceiling. The SSD peak was
32 MiB in each arm. On real local Qwen3 4B weights a 3 GiB cap refused
startup before the Metal weight upload. At 6 GiB, contiguous FP16 and both
corrected packed modes matched the same two 1K MLX answers and usage.

The separate allocation and RSS peaks identify this host's results.
The named real 64K workloads and whole-process policy remain open.
[Standalone governor evidence](evidence/apple_m1_standalone_runtime_governor_20261209.json) ·
[Replay on another host](IMPROVEMENT_LOOP.md#phase-3-standalone-governor-checks)
[Generated budget and recovery checks](evidence/cpu_sealed_prefix_checkpoint_and_spill_budget_20261207.json)

On a 117-token Gemma 3 fixture, CPU and Metal each reproduced all 2,560
logits at the measured row limit for paged FP16 and both packed precisions.
Each configuration refused a cap one byte lower. A generated hybrid CPU
decoder recovered all 512 logits after a sealed-page allocation was
refused and retried. With the local Qwen3 4B checkpoint, both corrected
precisions matched the MLX FP16 present and absent outputs through EOS at
1,024 tokens, with and without the row limit.
[Generated and real-checkpoint results](evidence/apple_m1_private_kv_row_budget_20261209.json)

**Returning conversations on the M1.** After the Phase 2 packed-prefill
comparison, test bounded background restore of an evicted prefix on the
internal SSD. Borrow the submit/finish split from
[MFlashKV's transport design](https://github.com/MiniMax-AI/MFlashKV/blob/main/DESIGN.md).
The returning conversation identifies its exact packed pages. A host worker
reads and verifies them while Metal serves another sequence. Keep the page
leases charged to the existing budget and publish the prefix only after every
digest passes. Preserve the synchronous restore as the control.

The native Metal model now exposes explicit spill, submit and finish operations
on the selected sequence. Each cache admits one background reader. Its owner
publishes the restored pages after all reads verify. The synchronous and
background paths share the same allocator, verifier and publication step.
The generated fixtures checked allocation refusal, corrupt-page retry and
reader abandonment. Dense and hybrid Metal checkpoints reproduced every
resident logit across four peer steps and the returning step.

The local worker accepts a checkpoint directory, a private internal-SSD
directory, a text file of token IDs, an arm and a binary logits output path.
Run the resident, sync and prefetch arms in separate processes with identical
inputs. Compare the output bytes before measuring. Each measured arm reports
returning-request time to first token, four peer steps, restore wait, bytes
returned by `pread`, peak page allocation and peak process RSS.
[Two-request worker](../native/engine/tools/kv_restore_bench.cpp)

On the 16 GiB M1 with the local Qwen3.5 4B checkpoint, the returning
1,024-token request restored 15 packed pages (5,775,360 bytes). All seven
full-vocabulary outputs matched the resident control bit for bit in every
run. Across two ten-pair replicas, synchronous versus background median
time to the returning token was 259.0 versus 251.7 ms and 259.7 versus
249.6 ms. The paired time ratios were 1.038 (95% interval 1.014–1.063)
and 1.044 (1.028–1.058). The peer took about 2 ms longer to complete four
steps by the medians; both paired intervals included 1. Peak page allocation
was identical at 8,257,536 bytes. Median process peak RSS rose by 2.9 and
3.5 MiB.

At 2,048 tokens, each restore read 31 pages (11,935,744 bytes). The two
replicas reduced median returning latency from 282.0 to 256.0 ms and from
283.0 to 254.3 ms. Paired time ratios were 1.109 (95% interval
1.082–1.135) and 1.111 (1.072–1.150). Median synchronous restore wait was
about 28 ms in both replicas; median wait to finish the background read was
under 0.03 ms. Both peer rate intervals included 1 and peak KV page bytes
were identical in each arm. At 4,096 tokens, each restore read 63 pages
(24,256,512 bytes) and matched all resident logits. That three-arm check
establishes correctness at 4K. Keep this opt-in pending realistic service
arrival, contention and scheduler tests.
[M1 measurements and raw pairs](evidence/apple_m1_background_prefix_restore_20261207.json)

The restore worker also accepts the number of peer tokens completed when
the returning request arrives. An arrival after three tokens leaves one
peer step to cover storage I/O. An arrival after four leaves none. The
benchmark checks all seven full-vocabulary outputs against an in-memory
run before interleaving fresh synchronous and background worker processes.
It measures the returning request from its own arrival time and records
peer decode time, submit time and restore wait separately.
[Arrival benchmark and timing protocol](../benchmarks/benchmark_prefix_restore.py)

With immediate service on the local Qwen3.5 4B checkpoint and a 1,024-token
prefix, both arms restored 5,775,360 bytes and reproduced all resident
logits. The two M1 replicas disagreed on the direction of the median
latency change. Synchronous versus background medians were 95.2 versus
103.7 ms and 82.0 versus 72.2 ms. The paired time ratios were 0.971
(95% interval 0.731–1.264) and 1.016 (0.867–1.168). This schedule gives
no evidence of a returning-latency gain.
With one peer step available, all 24 completed arms reproduced the
resident logits. The time budget ended after seven complete measured
pairs and one additional arm. The ten-pair minimum for a timing
comparison remains open for this schedule.
[Arrival positions, raw measurements and replica intervals](evidence/apple_m1_returning_prefix_arrivals_20261207.json)

In a separate three-request check, two parked sequences requested the
same background reader while a third sequence continued decoding. The
second request retried successfully after the first published its pages.
On generated dense, hybrid and Gemma 3 fixtures, all seven vocabulary
outputs matched the resident execution bit for bit. The same check passed
on local Qwen3 4B, Qwen3.5 4B, Qwen3.5 0.8B and Gemma 3 1B weights with
two distinct 199-token returning prefixes. This checks request isolation
and recovery under contention. Fleet arrival rates and tail latency remain
unmeasured.
[Three-request logits, restored bytes and checkpoint identities](evidence/apple_m1_returning_prefix_arrivals_20261207.json)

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

On generated Gemma 4 Unified weights, the native CPU projector differed from
the installed MLX-VLM projector by at most `9.54e-7` across six 128-value
image features. Image-conditioned FP32 logits passed the numerical gate.
Contiguous and paged FP16 produced identical logits. Against NumPy with the
same projected features, both reached `3.66e-4` relative to peak. A text-only
control reached `3.11e-4`. FP16 decoder parity and the real 12B checkpoint
therefore remain open.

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

The local provider candidate layers the native governor onto the GLM-OCR
release source and applies its existing 6 GiB request ceiling at service
creation. On the M1, the combined library passed four native targets and
203 CPU and Metal fixtures, including adjacent GLM rotary pairs across a
paged FP16 decode boundary. A cached GLM-OCR receipt matched in contiguous
and paged FP16. The provider's Swift adapter matched the full-page OCR
reference and both token counts. It declined the out-of-geometry page at
the MLX fallback boundary. The Common Compute candidate pins the tested
library's source and digest. A local Developer ID build of that exact
provider commit passed the sealed XPC checks and both cached GLM-OCR
fixtures. The supported page used Lōkahi and matched the reference byte
for byte. The oversized page used MLX and differed from the reference by
a line break. Both matched the reference token counts. Release
notarization and hosted fleet qualification remain open.
[Local provider correctness evidence](evidence/apple_m1_provider_runtime_governor_20261209.json) ·
[Signed provider OCR evidence](evidence/apple_m1_signed_provider_governor_20261209.json) ·
[Common Compute packaging issue](https://github.com/commoncompute/commoncomputeai/issues/965)
