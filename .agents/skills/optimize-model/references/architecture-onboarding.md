# Architecture Onboarding Reference

Lōkahi uses **one unified, config-driven decoder** (`DecoderConfig` + `DecoderWeights`) across CPU and Metal rather than per-model forks. Adding a model family means extending config parsing, weight binding, and any genuinely new rotary/norm/attention/MLP primitive in both backends, plus fail-closed `LK_CHECK` validation.

---

## 1. Exact File Touch Map

| Layer | Files | Responsibility |
| :--- | :--- | :--- |
| **Config & Layer Schema** | `native/engine/src/decoder.h` | `DecoderConfig`, `RopeScaling`, `DecoderLayer` fields |
| **Config Parser, Weight Binding & CPU Backend** | `native/engine/src/decoder.cpp` | `is_<family>()`, `<family>_config()` / `llama_family_config()`, `DecoderConfig::from_json()`, `DecoderConfig::rope_inv_freq()`, `bind_layer()`, `DecoderCpu::run_layer()` |
| **Metal Kernels** | `native/engine/src/metal/decoder_kernels.metal`, `native/engine/src/metal/turboquant_attention.metal` | MSL structs (`RopeParams`, `AttnParams`, `QkvParams`, `MoeRouteParams`) and compute kernels |
| **Metal Host & Validation** | `native/engine/src/metal/metal_decoder.mm` | Host-side mirror structs, `DecoderMetal::validate()`, `upload()`, `encode_*()` |
| **Vision Towers (VLM/OCR)** | `native/engine/src/vision.{h,cpp}`, `gemma4_vision.cpp`, `gemma4_unified_vision.cpp`, `glm_ocr_vision.cpp`, `qwen3_5_vision.cpp`, `siglip.cpp`, `src/metal/metal_vision.mm` | `is_<family>_vision()`, `target_size()`, `tokens_for()`, `encode()` |
| **Chat Templates & Tokenizers** | `native/engine/src/chat_template.cpp`, `tokenizer.cpp` | Jinja template rendering (`enable_thinking`, `image_first`) and BPE/Unigram EOS lookup |
| **Linux CI Syntax Stubs** | `native/engine/tests/syntax_stubs/{Foundation,Metal,objc,msl}` | Keep `sh native/engine/tests/syntax_check.sh` passing `-Wall -Wextra -Werror` |
| **Oracle Cross-Checks** | `tests/test_mlx_vlm_crosscheck.py`, `tests/test_mlx_crosscheck.py`, `tests/test_native_engine.py` | CPU + Metal + `paged-f16` parity against float32 `mlx_lm` / `mlx_vlm` + fail-closed negative tests |

---

## 2. Config & Weight-Binding Checklist

When comparing `config.json` and `mlx_lm.models.<arch>` / `mlx_vlm.models.<arch>` against `decoder.cpp`:

1. **Top-level vs `text_config` wrapping:**
   - Multimodal wrappers (`mistral3`, `gemma4`, `qwen3_5`, `qwen3_vl`, `glm_ocr`, `muse_glimmer`) nest text parameters under `text_config` and prefix weights with `language_model.` or `model.language_model.`.
   - Use `const Json& cfg = text_config(raw);` and `eos_ids(raw, cfg)`. `DecoderWeights::load` automatically detects `language_model.model.embed_tokens.weight` and `model.language_model.embed_tokens.weight`.
2. **Norms (`norm_offset`, `sandwich_norms`, `qk_norm`, `v_norm`, `plain_final_norm`):**
   - Check whether RMSNorm weights are stored around `1.0` (`norm_offset = 0.0f`) or zero-centered `(1 + w)` (`norm_offset = 1.0f`, e.g. Gemma, HuggingFace Qwen3.5).
   - Check 2-norm pre-norm vs 4-norm sandwich (`attn_post_norm`, `mlp_norm`, `mlp_post_norm`; note `glm_ocr` names its 4 norms `input_layernorm`, `post_self_attn_layernorm`, `post_attention_layernorm`, `post_mlp_layernorm`).
3. **Projections & Biases (`row_slice` for fused weights):**
   - Check whether `q/k/v` or `gate/up` are split or fused (`self_attn.qkv_proj` in `phi3`, `mlp.gate_up_proj` in `phi3`/`glm_ocr`). Slice fused `Linear` tensors zero-copy with `row_slice(fused, row0, count)`—both `DecoderWeights::matrix_bytes()` and Metal's `WeightArena` handle row-sliced views automatically.
   - Fail closed on unexpected `.bias` tensors whenever `c.qkv_bias` / `c.o_bias` is false.
4. **Rotary Position Embeddings (RoPE):**
   - Check **pairing**: rotate-half (`[0..half)` with `[half..dim)`, `rope_even_odd = false`) vs interleaved adjacent pairs (`2i, 2i+1`, `rope_even_odd = true`).
   - Check **partial rotation**: classic prefix (`rotary_dim = head_dim * partial_rotary_factor`, exponents over `rotary_dim`) vs proportional (`global_partial_rotary`, exponents over full `head_dim`).
   - Check **frequency & magnitude scaling**: `default`, `linear`, `llama3`, `yarn` (`mscale / mscale_all_dim` folded into `attn_scale`), `longrope` / `su` (`long_factor` per frequency + `rope_mscale` on rotated channels only), M-RoPE (`interleaved_mrope_axes` vs `chunked_mrope_axes`), and position-dependent query scaling (`llama_4_scaling_beta`).
   - **Struct sync rule:** Whenever adding fields to `RopeParams` (or any kernel param struct), update **both** `decoder_kernels.metal` and the mirror struct + every call site (`encode_rope` and `encode_paged_batch_row_rope`) in `metal_decoder.mm`.
5. **Attention & Layer Map:**
   - Check `head_dim` (`hidden_size / num_attention_heads` vs explicit `head_dim`; Metal supports `head_dim` in `{64, 128, 256, 512}`).
   - Check `layer_types` (`full_attention`, `sliding_attention`, `linear_attention`), `sliding_window`, `attn_logit_softcapping`, `final_logit_softcapping`, `attention_sinks`, `attn_output_gate`, and KV sharing (`layer_kv_source`).
6. **Paged KV Compatibility (`paged_kv_layers` / `kv_cache_f16`):**
   - Every non-MLA decoder should pass `logits` parity under both `--kv-cache auto` and `--kv-cache paged-f16`.
