# Kernel & KV Optimization Playbook

Use `lokahi profile --model <DIR> --backend metal --kv-cache paged-f16` first to identify which section dominates wall time and how close its effective `GB/s` is to the Apple Silicon memory-bandwidth ceiling (~60–65 GB/s on M1 8-core, ~100–120 GB/s on M3/M4 base, ~200–400 GB/s on Pro, ~500–800+ GB/s on Max/Ultra).

---

## 1. Bottleneck-to-Kernel Map

| Dominant Section in `lokahi profile` | Key Files & Kernels | Optimization Levers |
| :--- | :--- | :--- |
| **`qkv`, `o_proj`, `mlp`, `lm_head` during 1-token decode** | `decoder_kernels.metal` (`qmv`, `qmv_qkv`, `qmv_glu`, `qmv_split_k`), `metal_decoder.mm` (`encode_qmv`, `encode_qkv`, `encode_mlp`) | • Ensure fused `qmv_qkv` (single dispatch for Q+K+V) and fused `qmv_glu` (gate+up+SiLU/GeLU) are active (`same_format` check).<br>• For short-row / wide-column `o_proj` or `down_proj` on high-core GPUs, tune `qmv_split_k_max` (ensuring ceiling `units = (cols + step_unit - 1) / step_unit`).<br>• Fuse residual add (`add_dst=true`) when `!c_.sandwich_norms` to eliminate a separate residual pass. |
| **`qkv`, `o_proj`, `mlp` during prefill or small-batch (`2..16` tokens)** | `decoder_kernels.metal` (`qmv_n`, `qmv_mma`, `qmv_mma16`, `qmm_32x64_*`, `qmm_64x64_*`), `metal_decoder.mm` (`Tuning::qmv_mma_min_rows`) | • Tune `qmv_mma_min_rows` (`2..9`) via `python -m lokahi.lab tune --objective prefill`.<br>• On Apple9+ GPUs (`M3`–`M6`, `profile_.has_dynamic_caching`), verify `64x64` simdgroup MMA tiles and `bfloat` MMA (`has_msl_bfloat_`) are selected.<br>• Keep `prefill_input` half conversion (`h16_`) active unless `tq2_5` centered-key prefill requires F32 inputs. |
| **`attention` during long-context decode or prefill** | `metal_paged_kv.mm`, `turboquant_attention.metal`, `decoder_kernels.metal` (`attn_partial_*`, `attn_flash_d*`) | • Switch from contiguous KV to `--kv-cache paged-f16` (zero unused reservation, 32-token pages) or compressed `--kv-cache tq3_5` / `tq2_5` (`channel-keys-corrected-values`) when KV footprint or bandwidth dominates.<br>• Tune `decode_groups_per_core`, `decode_max_blocks`, `prefill_max_blocks`, and `attn_mm_min_rows`.<br>• For wide GQA groups (`num_heads / num_kv_heads >= 8`), check paired-head paged attention (`paged_paired_heads`, `paged_paired_prefill`). |
| **`router` / `experts` on MoE models** | `decoder_kernels.metal` (`moe_route`, `moe_route_grouped`, `moe_expert_glu`, `qmv_gather`, `qmm_experts`), `metal_decoder.mm` (`Tuning::moe_grouped_min_tokens`) | • Tune `moe_grouped_min_tokens` (crossover between token-parallel `moe_expert_glu` and expert-grouped `qmm_experts`).<br>• When model weights approach RAM budget, enable MoE cold-expert streaming (`max_resident_weight_bytes`) via `MetalWeightIO` (`MTLIOCommandQueue` on internal APFS SSD). |
| **`gdn_recurrence` / `rope_kv` on hybrid models (`qwen3_5` / `qwen3_8`)** | `decoder_kernels.metal` (`gdn_prep_fused`, `gdn_recurrence_k*`, `gdn_chunk_k*`), `metal_decoder.mm` (`Tuning::gdn_chunk_min_rows`) | • Verify `linear_k_dim` hits a specialized kernel (`32, 64, 128, 256`) and `gdn_prep_fused` runs for `n == 1` or batched decode.<br>• Tune `gdn_chunk_min_rows` for prefill simdgroup-matrix chunked recurrence. |
| **Host-GPU bubble between decode steps** | `metal_decoder.mm` (`Tuning::inflight_steps`), `lokahi_cli.cpp` | • Keep device-side sampling/argmax active (no per-token CPU stall) and tune `inflight_steps` (`1..4`, default `2`). |
| **Vision encoder (`VisionEncoder::encode`)** | `glm_ocr_vision.cpp`, `qwen3_5_vision.cpp`, `gemma4_vision.cpp`, `src/metal/metal_vision.mm` | • Use Metal vision encoder where supported (`gemma4_vision`, `qwen3_5_vision`) or Accelerate `cblas_sgemm` + tiled bidirectional attention (`glm_ocr_vision`, `gemma4_unified_vision`). |

---

## 2. Speculative Decoding Evaluation

When optimizing greedy / low-temperature single-stream decode latency:
- **Prompt-lookup drafting** (zero extra memory, effective on OCR, code edits, RAG):
  `./native/engine/build/lokahi bench --model <DIR> --tokens-file <F> --max-new 128 --speculate 4 --drafter lookup`
- **Native MTP head drafting** (`qwen3_5` / `qwen3_8` checkpoints with `mtp.*` or `--draft-model`):
  `./native/engine/build/lokahi bench --model <DIR> --tokens-file <F> --max-new 128 --speculate 2 --drafter mtp`
Only enable speculation by default for a workload when `ab_benchmark_native.py` proves a `> 2%` 95%-CI lower-bound win across 2 replications without regressing TTFT.

---

## 3. Common Compute Provider Promotion Checklist

1. **Model Policy Table (`commoncomputeai`):**
   - Add `ModelSpec(modelID: ..., adapterID: ..., quantization: ..., kvCache: ..., requiresMLXChatPolicy: ..., vision: ...)` in `apps/provider/CommonCompute/Execution/LokahiProviderPolicy.swift`.
   - Use `kvCache: "paged-f16"` for all non-MLA text LLMs, `"auto"` for MLA (`deepseek_v3`, `glm4_moe_lite`) and `vision: true` VLM/OCR models.
   - Confirm `GeneratedModelResourceProfiles.profiles[modelID]` exists and its 40-hex `revision` matches `MLXCatalogData.swift`.
2. **Release Binary Pin:**
   - Build `liblokahi.dylib` in `lokahi` with `-DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0`.
   - Verify `otool -l native/engine/build/liblokahi.dylib | grep -A4 LC_BUILD_VERSION` reports `minos 14.0`.
   - Update `apps/provider/scripts/lokahi-release-pin.json` with `git rev-parse HEAD` (`source_commit`) and `shasum -a 256 native/engine/build/liblokahi.dylib` (`input_sha256`).
3. **Verification Gates:**
   - Run `(cd apps/provider && xcodegen generate)`.
   - Run `bash apps/provider/scripts/test-provider-swift.sh`.
   - Verify `verify_lokahi_library` in `apps/provider/scripts/lokahi-bundle-signing.sh` passes against `liblokahi.dylib` and `lokahi-release-pin.json`.
   - Run `pnpm exec tsx tests/unit/xcodegen-drift.test.ts`.
