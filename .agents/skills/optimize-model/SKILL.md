---
name: optimize-model
description: >-
  End-to-end runbook for onboarding, verifying, profiling, and optimizing any LLM,
  VLM, or OCR model in Lōkahi (CPU + Metal kernels + paged/TurboQuant KV) and
  promoting it to the Common Compute resident XPC provider. Use whenever the user
  asks to add, speed up, tune, profile, benchmark, or qualify a model or Metal
  kernel in Lōkahi.
---

# Optimize Model in Lōkahi

Follow this 7-phase empirical workflow whenever onboarding or optimizing a model in Lōkahi. Every step obeys [AGENTS.md](../../../AGENTS.md): **correctness precedes performance**, **synthetic fixtures precede real weights**, and **all hardware speed claims require serialized, interleaved, replicated fresh-process evidence**.

---

## Phase 0 — Guardrails & Pre-Flight Inspection

1. **Storage & Download Rules (Non-Negotiable):**
   - Never access `/Volumes/Tyler HDD` (failed drive) or use `/Volumes/Tyler HDD 6TB` (cold HDD) for weights, caches, or SSD benchmarks.
   - Keep active builds/caches on internal APFS SSD (`>= 40 GiB` free reserve). Never download weights or packages until the user confirms the destination.
   - Serialize all GPU/Metal benchmarks—never run competing Metal tests or benchmarks concurrently.
2. **Inspect the Target Model & Local Environment:**
   Run [inspect_model.py](./scripts/inspect_model.py) against a Common Compute catalog ID (e.g. `ministral-3-8b`, `phi-4-mini`, `qwen3.8-27b`, `glm-ocr-8bit`), a local snapshot directory, or a `config.json`:
   ```sh
   PYTHONPATH=src ~/lokahi-ssd/venvs/mlx/bin/python .agents/skills/optimize-model/scripts/inspect_model.py <MODEL_ID_OR_PATH>
   ```
   Review the JSON report:
   - **`ssd_reserve_ok`**: Stop and report if internal SSD free space is `< 40 GiB`.
   - **`engine_probe`**: Shows whether `native/engine/build/lokahi info` already loads the architecture on `cpu` and `metal`, or reports the exact `LK_CHECK` gap.
   - **`traits` & `relevant_tuning_fields`**: Lists GQA ratio, `head_dim`, RoPE scaling, MoE/GDN/MLA/vision blocks, quantization format, and tunable Metal thresholds.

---

## Phase 1 — Classify the Work

Use the `inspect_model.py` output to pick the entry phase:

| Scenario | Entry Phase | Reference |
| :--- | :--- | :--- |
| Model loads on `cpu` + `metal` and passes parity; needs speed/memory optimization | **Phase 4** | [kernel-and-kv-optimization.md](./references/kernel-and-kv-optimization.md) |
| Variant of an existing family (new `model_type` alias, RoPE scaling, fused projection, sliding-layer map, vision resize) | **Phase 2** | [architecture-onboarding.md](./references/architecture-onboarding.md) |
| Brand-new decoder block, MoE router, attention mechanism, or vision encoder | **Phase 2** | [architecture-onboarding.md](./references/architecture-onboarding.md) |

---

## Phase 2 — Tiny Synthetic Fixture & Independent Oracle First

Before touching multi-GB weights, construct a tiny deterministic fixture (`vocab_size=128`, `hidden_size=256`, `head_dim=64` or `128`, `num_hidden_layers=2`, `group_size=64`, `bits=4`) in `tests/test_mlx_vlm_crosscheck.py` or `src/lokahi/fixtures.py`:

1. Instantiate the reference model in `mlx_lm.models.<arch>` or `mlx_vlm.models.<arch>` on `mx.cpu`.
2. Seed deterministic non-trivial weights (include `+ 1.0` offset on 1-D norm weights and positions past any RoPE scaling crossover so every norm and rotary branch is live).
3. Quantize with `nn.quantize(...)`, save `config.json` + `model.safetensors`, then cast reference parameters to `float32` to compute `expected` logits across a multi-token prompt split across `--prefill K` and decode steps.

---

## Phase 3 — Native CPU + Metal Implementation & Correctness Gates

1. Follow [architecture-onboarding.md](./references/architecture-onboarding.md) to extend `DecoderConfig`, `bind_layer`, `DecoderCpu`, `DecoderMetal`, `decoder_kernels.metal`, and `native/engine/tests/syntax_stubs/`.
2. **Fail closed** (`LK_CHECK`) on any config option, bias, activation, or head width the kernels do not implement.
3. Build targeting `macOS 14.0` and run all correctness gates:
   ```sh
   cmake -S native/engine -B native/engine/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0
   cmake --build native/engine/build -j8
   ctest --test-dir native/engine/build --output-on-failure
   sh native/engine/tests/syntax_check.sh
   python3 integrations/commoncompute/lokahi-wire-v1/tools/verify_kit.py
   LOKAHI_TEST_BACKENDS=cpu,metal PYTHONPATH=src ~/lokahi-ssd/venvs/mlx/bin/python -m pytest -q \
     tests/test_mlx_vlm_crosscheck.py tests/test_native_engine.py tests/test_paged_decoder.py
   PYTHONPATH=src python3 -m compileall -q src tests benchmarks
   git diff --check
   ```
   - Required tolerances vs float32 oracle: **`<= 2e-4`** relative on `cpu`, **`<= 2e-2`** on `metal`, **`<= 2e-3`** on `cpu` `paged-f16`, and **100% exact `argmax`** across both `auto` and `paged-f16` KV modes.
   - Label these results **correctness evidence** (never claim hardware throughput from tiny synthetic fixtures).

---

## Phase 4 — Section-Level Hardware Profiling

Once a real local snapshot exists on internal SSD (check `local_snapshots` from `inspect_model.py`, or ask the user before downloading to `~/Library/Application Support/Strata/models` or `~/lokahi-ssd`):

1. **Profile section bandwidth and wall-time breakdown:**
   ```sh
   ./native/engine/build/lokahi profile \
     --model "<SNAPSHOT_DIR>" \
     --backend metal \
     --kv-cache paged-f16 \
     --prompt "Explain how paged KV caches reduce memory fragmentation on unified memory GPUs." \
     --max-new 128 \
     --warmups 3
   ```
2. Inspect `prefill.sections` and `decode.sections` (`bytes`, `seconds`, effective `GB/s` vs chip memory-bandwidth ceiling) and select the highest-leverage lever from [kernel-and-kv-optimization.md](./references/kernel-and-kv-optimization.md).

---

## Phase 5 — Empirical Tuning & Paired A/B Verification

### 5A. Per-Chip Metal Dispatch Threshold Search (`Tuning`)
To optimize `Tuning` thresholds (`qmv_mma_min_rows`, `attn_mm_min_rows`, `decode_groups_per_core`, `decode_max_blocks`, `prefill_max_blocks`, `inflight_steps`, `moe_grouped_min_tokens`, `gdn_chunk_min_rows`, `latent_min_block_keys`) without changing kernel code:
```sh
PYTHONPATH=src ~/lokahi-ssd/venvs/mlx/bin/python -m lokahi.lab tune \
  --engine native/engine/build/lokahi \
  --model "<SNAPSHOT_DIR>" \
  --objective decode \
  --prompt-tokens 512 \
  --max-new 128 \
  --out ~/lokahi-ssd/tune-<model_id>.json
```

### 5B. Paired Fresh-Process A/B Gate for Kernel / Engine Changes
When modifying C++ or `.metal` kernels:
1. Build the **control** `lokahi` binary from the clean baseline commit (or copy `native/engine/build/lokahi` to `$TMPDIR/lokahi-control` before editing, or use a temporary `git worktree` and `git worktree remove` it immediately after).
2. Build the **candidate** `lokahi` binary and verify Phase 3 correctness tests pass first.
3. Run [ab_benchmark_native.py](./scripts/ab_benchmark_native.py) (`3` warmups, `>= 10` alternating interleaved pairs, `2` independent replications, exact greedy token parity, `95%` bootstrap CI `> +2%` on objective and no `> 2%` regression on the other phase):
   ```sh
   PYTHONPATH=src ~/lokahi-ssd/venvs/mlx/bin/python .agents/skills/optimize-model/scripts/ab_benchmark_native.py \
     --control-engine "$TMPDIR/lokahi-control" \
     --candidate-engine native/engine/build/lokahi \
     --model "<SNAPSHOT_DIR>" \
     --kv-cache paged-f16 \
     --objective decode \
     --prompt-tokens 512 \
     --max-new 128 \
     --out ~/lokahi-ssd/ab-<model_id>.json
   ```
4. Keep the candidate **only** when `"keep": true`. Preserve inconclusive or rejected reports as **hardware evidence** (`chip`, `macOS build`, `shapes`, `dtype`, `warmups`, `pairs`, `replications`, `token_parity`, `95% CI`).

---

## Phase 6 — Common Compute Provider Promotion (Optional)

When promoting the newly supported or optimized model to `/Users/tylergee/Documents/commoncomputeai` (preserving any unrelated untracked files in that repo):
1. Add or update the model's `ModelSpec` in `apps/provider/CommonCompute/Execution/LokahiProviderPolicy.swift` (matching `GeneratedModelResourceProfiles.profiles[modelID]`) and add coverage in `apps/provider/Tests/LokahiProviderPolicyTests/main.swift`.
2. Record the merged `lokahi` `main` commit SHA and `shasum -a 256 native/engine/build/liblokahi.dylib` (`minos 14.0`) in `apps/provider/scripts/lokahi-release-pin.json`.
3. Regenerate and verify:
   ```sh
   cd /Users/tylergee/Documents/commoncomputeai
   (cd apps/provider && xcodegen generate)
   bash apps/provider/scripts/test-provider-swift.sh
   pnpm exec tsx tests/unit/xcodegen-drift.test.ts
   ```
