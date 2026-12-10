# Lōkahi native engine

C++20 inference engine with a Metal GPU backend, a portable CPU backend, a C
ABI ([`include/lokahi/lokahi.h`](include/lokahi/lokahi.h)), and the `lokahi`
CLI. Python is not on the token path.

```sh
cmake -S native/engine -B build/engine -DCMAKE_BUILD_TYPE=Release   # Metal is on by default on macOS
cmake --build build/engine -j
./build/engine/lokahi_engine_tests
./build/engine/lokahi info --model /path/to/mlx-snapshot
./build/engine/lokahi run --model DIR --prompt "Explain unified memory in one paragraph."
./build/engine/lokahi generate --model DIR --prompt "Aloha" --max-new 64     # JSON: tokens + text
./build/engine/lokahi generate --model DIR --prompt "Aloha" --first-token-probes 1,2
./build/engine/lokahi generate --model DIR --prompt "Aloha" --temperature 0.7 --top-p 0.9 --seed 7
./build/engine/lokahi tokenize --model DIR --text "Aloha kākou"
./build/engine/lokahi pretokenize --model DIR --text "Aloha kākou"          # words BPE runs on
./build/engine/lokahi bench --model DIR --tokens-file prompt.txt --max-new 128
./build/engine/lokahi bench --model DIR --tokens-file prompt.txt --max-new 128 --speculate 3 --drafter mtp --draft-model DRAFTER
./build/engine/lokahi profile --model DIR --tokens-file prompt.txt --max-new 32   # JSON: time per section
./build/engine/lokahi serve --config service.json   # Lōkahi wire v1 (Common Compute) as NDJSON on stdin/stdout
./build/engine/lokahi image-geometry --model VLM --width 1024 --height 768   # the processor's resize target
./build/engine/lokahi generate --model VLM --tokens-file prompt.txt --images photo.ppm --max-new 64
```

For a long prompt, pass `--prefill-trace NEW.jsonl` to `generate`. Each
completed prefill chunk flushes its cumulative token count and elapsed seconds
to the new file. On macOS the trace includes the process footprint and resident
bytes when available. The last complete line survives an interrupted run.

## Status

| Area | State | Evidence |
|---|---|---|
| Decoders on CPU: Gemma 3, Gemma 4 (E2B/E4B, 12B (`gemma4_unified`), 31B and 26B-A4B layouts), Llama 3.x, Mistral, Qwen 2/2.5, Qwen 3, Qwen 3 MoE, GPT-OSS, GLM-4.5, GLM-4.7-Flash, DeepSeek V2 and V3 (Kimi K2, Moonlight), Qwen3.5, Qwen3.5-MoE, Qwen3-Next, the text models of Qwen3-VL, Qwen3-VL-MoE, Qwen2.5-VL and Qwen2-VL, and Muse Glimmer's | Implemented | Correctness: matches the NumPy oracles (`oracles/gemma3.py`, `oracles/gemma4.py`, `oracles/llama.py`, `oracles/deepseek.py`, `oracles/qwen3_5.py`, `oracles/muse_glimmer.py`) within 2e-4 relative; greedy tokens exact (`tests/test_native_engine.py`). Qwen 3 MoE fixtures cover stacked (MLX) and per-expert (Transformers) weights, renormalized and raw top-k, dense layers between sparse ones, and route far from ties on the router's real inputs. GPT-OSS fixtures mirror the 20B layout (MXFP4 experts behind affine overrides, sinks, alternating windows, untruncated YaRN) and are guarded so the SwiGLU clamps bind and the sinks move the logits; the published 20B config parses to the expected layer map, router and YaRN ramp. GLM-4.5 fixtures cover the Air layout and DeepSeek V3-style group-limited routing, and are guarded so the groups and the correction bias each change some token's experts. Gemma 4 fixtures cover KV sharing of both layer kinds, `attention_k_eq_v`, partial RoPE, per-layer inputs and layer scalars, and every non-equivalent mutation of those features fails the suite. The published E2B and 12B configs parse to the expected layer maps, and 12B's defaults are Transformers' `Gemma4UnifiedTextConfig`'s (`tests/engine_tests.cpp`, `tests/test_mlx_crosscheck.py`); 12B's `gemma4_unified_vision` tower is not supported yet, which `info` reports and image requests refuse. DeepSeek fixtures cover both MLA layouts (`kv_b_proj` and MLX's absorbed `embed_q`/`unembed_out`), with and without a query rank, interleaved and rotate-half RoPE, a YaRN attention factor other than 1, V3's grouped routing with negative correction biases (so excluding dropped groups differs from zeroing them) and V2's greedy and group-limited softmax routing, quantized and BF16; the oracle expands keys and values per head as Transformers does while the engine attends in the latent space. Qwen3.5 fixtures cover MLX's and Transformers' layouts (norms stored as `1 + w` or `w`, both conv layouts, `model.language_model.`, fused `gate_up_proj` experts), Qwen3-Next's grouped projections, one and two value heads per key head, prefill split across passes (the conv history and recurrent state carry over) and reset, and are guarded so the decay, `dt_bias`, the conv's earlier taps, the output gate, the shared expert's gate and the norm offset each move the logits; the published Qwen3.5-0.8B, Qwen3.5-35B-A3B and Qwen3-Next-80B-A3B configs parse to the expected layer maps. Muse Glimmer fixtures cover mlx-community's layout (`text_config`, `language_model.`, vision tensors the decoder ignores) and MLX-LM's flattened one, mixed bits, 128-wide heads over one KV head, windows crossed and NoPE full layers; the published 30B config parses to the expected layer map, and full layers with RoPE, sliding layers without, or uneven sliding thetas fail closed |
| Decoders on Metal (every family above) | Implemented; correctness verified on a virtual GPU | Hosted macOS CI runs the Metal suites against the oracles on its paravirtual device (correctness only, no performance claims); hardware runs wait for the self-hosted runner. Gemma 4 covers 512-wide heads, KV sharing, `attention_k_eq_v`, the V norm, partial RoPE, per-layer inputs and layer scalars. Mixture-of-experts layers route on the GPU (`moe_route`) and run each token's experts with gathered matrix-vector kernels over stacked expert weights, affine or MXFP4. GPT-OSS adds sinks in the attention reduction, attention and expert biases and the clamped SwiGLU; GLM-4.5 adds a dense router kernel, grouped sigmoid routing (`moe_route_grouped`), the shared expert and classic partial RoPE. Gemma 4 26B-A4B runs its experts beside the dense MLP, routing on its own normed input with per-expert weight scales (`moe_route`), and sums the two post-normed branches (`residual_norm_rows`). Qwen3.5 and Qwen3-Next run Gated DeltaNet in five kernels: Qwen3-Next's grouped projections are split (`gdn_split`); the causal conv and SiLU run one thread per channel (`gdn_conv`); q and k are L2-normalized (`gdn_qk_norm`); beta and the decay are computed (`gdn_gates`); each simdgroup runs one value column of a head's state over the pass, with its rows spread across the lanes (`gdn_recurrence`); then the gated norm (`gated_rms_norm_rows`) and `out_proj`. The conv histories and states are double-buffered by position parity, so a decode step launched past a stop token and discarded never overwrites the state the next step reads; full attention gates its output and the shared expert is gated (`mul_sigmoid`). DeepSeek's latent attention absorbs each head's query with the gathered matrix-vector kernel over MLX's `embed_q`, or straight from `kv_b_proj`'s quantized key rows (`qmv_t_heads`), writes normed, rotated latents into a 576-float cache per token (`mla_rope_store`), attends with the split-key kernel four query heads at a time over the one latent key head (`attn_partial_g4_d18`), and expands each head's output with the gathered kernel; V2's group-limited softmax routing (`moe_route`) and V3's group exclusion (`moe_route_grouped`) run on the GPU for up to 512 experts (Kimi K2 has 384). Unquantized (BF16) checkpoints run on the CPU. MXFP4 outside experts is refused (`--backend auto` picks the CPU) until the prefill matrix kernel and embedding gather read it |
| Gemma 3 images on CPU and Metal (SigLIP tower and projector, `src/vision.h`, `src/metal/metal_vision.mm`; `--images`, `lokahi image-features`) | Implemented; Metal verified for correctness on a virtual GPU | Correctness: features, logits and greedy tokens match the NumPy oracle (`oracles/siglip.py`, Transformers' semantics) on a tiny vision-language fixture in mlx-community's layout, with prefill chunks that would cut an image, a window shorter than an image, and both convolution layouts; every mutant of the masks, the injection, the chunking and the tower fails the suite (`tests/test_gemma3_vision.py`). The published 4B config parses (`tests/engine_tests.cpp`). Hosted CI's virtual GPU checks the Metal encoder and the Metal decoder's injections against the same oracle, including matrix products over several tiles (correctness only). The CPU encoder is a correctness path: 896-pixel images cost about 5 TFLOP on its scalar matmul |
| Gemma 4 images on CPU and Metal (variable-resolution tower, `src/gemma4_vision.h`) | Implemented; Metal verified for correctness on a virtual GPU | Correctness: features, logits and greedy tokens match the NumPy oracle (`oracles/gemma4_vision.py`, Transformers' semantics) on a tiny fixture in mlx-community's 31B layout (BF16 tower, quantized embedder): two aspect ratios, chunked prefills that would cut an image, a window shorter than an image, and causal images without `use_bidirectional_attention: "vision"`. Every mutant of the block rule, the 2-D RoPE, the norms, the pooling, the scaling and the patches fails the suite (`tests/test_gemma4_vision.py`); the published 31B config and processor sizes parse. Hosted CI's virtual GPU runs the same tests on the Metal encoder and decoder (correctness only). E2B/E4B (per-layer inputs) look up the pad token's per-layer embedding at image positions and project the features, as Transformers does |
| Qwen3.5 images on CPU and Metal (Qwen3-VL's tower without deepstack, `src/qwen3_5_vision.h`; interleaved M-RoPE in both decoders) | Implemented; passes on hosted CI's virtual GPU (correctness only) | Correctness: features, logits and greedy tokens match the NumPy oracle (`oracles/qwen3_5_vision.py`) for Qwen3.5 and Qwen3.5-MoE in both checkpoint layouts, with two images of opposite aspect, prefill passes that end inside an image, and decoding past them (`tests/test_qwen35_vision.py`). The fixture is guarded so that row positions, column positions, swapping them, and the offset of the text after an image each move the logits by more than the Metal tolerance, and every mutant of the positions, the planner, the config and the tower fails the suite. The oracle matches Transformers' `Qwen2VLImageProcessorPil` (resize rule and patch layout) and MLX-VLM 0.4.4 (tower, positions and single-image logits; `tests/test_mlx_vlm_crosscheck.py`). The published 0.8B vision and RoPE configs parse (`tests/engine_tests.cpp`). Hosted CI's virtual GPU runs the same tests on the Metal tower and decoder (correctness only) |
| Qwen3-VL and Qwen3-VL-MoE images on CPU and Metal (the Qwen3.5 tower with deepstack mergers; deepstack rows in both decoders) | Implemented; passes on hosted CI's virtual GPU (correctness only) | Correctness: features, both deepstack feature sets, logits and greedy tokens match the NumPy oracle (`oracles/qwen3_vl.py`) for Qwen3-VL in MLX's and Transformers' layouts and Qwen3-VL-MoE in MLX's, with two images, prefill passes that end inside an image, and text alone (`tests/test_qwen3_vl.py`). Deepstack, each M-RoPE axis, and each deepstack layer alone move the fixture's logits by 7% or more, and every mutant of the deepstack placement, the mergers, the config and the planner's checks fails the suite. The oracle matches MLX-VLM 0.4.4's pieces (`tests/test_mlx_vlm_crosscheck.py`); the published Qwen3-VL-2B config parses, in both RoPE field layouts (`tests/engine_tests.cpp`). Transformers' fused, transposed Qwen3-VL-MoE experts fail closed |
| Qwen2.5-VL images on CPU and Metal: the window-attention tower (`src/qwen3_5_vision.h`), chunked M-RoPE in both decoders | Implemented; passes on hosted CI's virtual GPU (correctness only) | Correctness: features, logits and greedy tokens match the NumPy oracle (`oracles/qwen2_5_vl.py`) in Qwen's published layout (Transformers 4: a flat config, `visual.*`), MLX's and Transformers 5's, with two images whose windows are whole and cut by the edges, prefill passes that end inside an image, and text alone (`tests/test_qwen2_5_vl.py`). Windows, the full-attention block, each M-RoPE axis and the chunked layout each move the fixture's outputs by 6% or more. The oracle matches MLX-VLM 0.4.4 (window order, tower, positions and single-image logits) and Transformers (`smart_resize` at the published factor 28, the processor, and its re-save of the flat config; `tests/test_mlx_vlm_crosscheck.py`); the published Qwen2.5-VL-3B config parses (`tests/engine_tests.cpp`) |
| Qwen2-VL images on CPU and Metal: the Qwen tower with LayerNorms and QuickGELU MLPs, Qwen2.5-VL's text model | Implemented; the Metal path awaits its first virtual-GPU run | Correctness: features, logits and greedy tokens match the NumPy oracle (`oracles/qwen2_5_vl.py`, `Qwen2VLReference`) in Qwen's published, MLX's and Transformers 5's layouts, with the Qwen2.5-VL tests' images and prompts (`tests/test_qwen2_5_vl.py`). Each M-RoPE axis moves the fixture's logits by 4% or more. The oracle matches MLX-VLM 0.4.4's `qwen2_vl` (tower on five shapes, positions and single-image logits) and Transformers' re-save of the flat config; the published Qwen2-VL-2B config parses (`tests/engine_tests.cpp`) |
| Oracles vs MLX-LM (`gemma3_text`, `gemma4`, `llama`, `qwen2`, `qwen3`, `qwen3_moe`, `gpt_oss`, `glm4_moe`, `glm4_moe_lite`, `deepseek_v2`, `deepseek_v3`, `qwen3_5`, `qwen3_5_moe`, `qwen3_next`, `muse_glimmer`) | Implemented | Correctness: hosted macOS CI runs `tests/test_mlx_crosscheck.py` against pinned MLX 0.32.3 and MLX-LM 0.32.0 in float32. MLX-LM adds the zero-centered norms' 1 to Transformers-layout BF16 weights in BF16, so those Qwen3.5 cases run on exact float32 copies of the weights |
| MLX affine 2/3/4/5/6/8-bit weights, BF16/F16 scales, per-module bit overrides | Implemented | Unit tests at every width and group size; MLX cross-check (`mx.quantize`/`mx.dequantize`, MLX-LM logits at 3, 5 and 6 bits) |
| MLX MXFP4 weights (E2M1 codes, E8M0 scale per 32; GPT-OSS's expert format), on CPU and in Metal's matrix-vector and expert kernels | Implemented | Correctness: unit tests against hand-computed rows, the OCP encodings, and oracle parity on MXFP4 MLPs and experts (`tests/test_native_engine.py`); `mx.dequantize` cross-check on Apple Silicon. Per-module overrides follow `mlx.nn.quantize`: keys an override omits take its mode's defaults. Metal reads MXFP4 experts (GPT-OSS) and refuses MXFP4 elsewhere, since its prefill matrix kernel and embedding gather are affine only |
| Tokenizer: SentencePiece-style BPE (Gemma, Llama 2, Mistral) from `tokenizer.json` | Implemented | Correctness: identical ids and text to Hugging Face `tokenizers` on trained fixtures (byte fallback, unknown fusion, added tokens, Metaspace) and a 262k-entry synthetic vocabulary (`tests/test_tokenizer.py`) |
| Tokenizer: byte-level BPE (Llama 3, Qwen, GPT-OSS, DeepSeek, GLM) | Implemented | Correctness: identical words, ids and text to Hugging Face `tokenizers` for the Qwen 3, Llama 3, GLM, GPT-OSS o200k, DeepSeek V3 and GPT-2 configurations on text from every Unicode plane (`tests/test_tokenizer_bytelevel.py`); regex engine fuzzed against the reference's Oniguruma |
| Streaming text with stop strings (`TextStream`, `lokahi run`) | Implemented | Emits only text later tokens cannot rewrite, cut at the earliest stop string, at constant cost per token. Correctness: equals Hugging Face `tokenizers`' full decode (cut at the stop) on every trained tokenizer configuration (`tests/test_text_stream.py`) |
| Common Compute service (`src/service.h`, `lokahi_service_*` C ABI, `lokahi serve`, Swift XPC package in `integrations/commoncompute`) | Implemented | Correctness (acceptance gate B, gate C's parity on a fixture). Every emitted document passes the kit's reference verifier and the stream rules. Output equals the NumPy model with the jinja2-rendered prompt, and usage counts are exact. Covers seeded sampling, stop strings, every rejection path, cancelling queued and running requests, deadlines, drain and duplicates (`tests/test_service.py`, also under ThreadSanitizer and AddressSanitizer). The XPC tests cross a real NSXPC connection on hosted macOS |
| Chat templates: native Jinja subset (`src/chat_template.h`, `lokahi chat-template`) | Implemented | Correctness: byte-identical to jinja2 set up as transformers sets it up, for the real templates of Qwen3, Llama 3.2, Gemma 3, Mistral v0.3, DeepSeek-R1 distill, Qwen2.5, SmolLM3, Phi-4-mini, GLM-4 and GPT-OSS harmony (`tests/test_chat_template.py`, fixtures in `tests/fixtures/chat_templates`). Syntax outside the subset fails at parse time, and operations Python would compute differently (Unicode case mapping, big integers, `%` formatting) fail at render time |
| Lōkahi wire v1 codec and stream rules (`src/wire.h`, `lokahi wire-check`) | Implemented | Correctness: the kit's golden fixtures, and about 22,000 seeded mutations, get the same verdict as `verify_kit.py`, except two stricter rules documented in `wire.h` (UTF-8 only, integers within int64). Encoders round-trip every valid fixture and refuse invalid structs (`tests/test_wire_native.py`) |
| Speculative greedy decoding (`src/speculation.h`, `generate --speculate N`): prompt-lookup drafts from the prompt, the output and an optional reference, verified in one batched pass | Implemented on the CPU and Metal. Metal's verify pass writes the Gated DeltaNet buffers it did not read, so the state before the pass survives without a copy, and a rejection replays the kept tokens from it on the GPU | Correctness: the output equals plain greedy decoding on every fixture, with drafts both accepted and rejected; a stop token inside an accepted run and a limit inside a pass leave the model where plain decoding would (sliding windows, Gated DeltaNet states rebuilt from the state before the pass and the accepted tokens' recorded inputs, Qwen3-Next's grouped projections, and latents); sampled generation does not speculate (`tests/test_native_engine.py`, on both backends). No speedup is claimed yet: it needs Apple Silicon hardware runs |
| Qwen3.5 multi-token prediction drafts (`DecoderWeights::mtp`, `generate --speculate N --drafter mtp|both [--draft-model DIR]`): Qwen's `mtp.*` head beside the decoder, or MLX-VLM's split `qwen3_5_mtp` drafter | Implemented on the CPU and Metal (dense, experts, Qwen3-Next). The head follows every pass with only its fc and key/value projections, so its rows always come from the decoder's hidden states (as vLLM rewrites them); each draft is one step of its layer and lm_head, and Metal encodes a whole block of drafts in one command buffer, each step embedding the previous step's on-device argmax. A head the Metal kernels cannot read leaves the decoder on Metal and refuses MTP drafting; images fail closed | Correctness: after speculative runs that reject, accept, stop and hit limits, the head's next drafts and logits equal the NumPy oracle's full recomputation (within 1e-4 relative) in MLX, Transformers, quantized-5-bit, MoE and Qwen3-Next layouts and with a split drafter beside MLX's and Transformers' decoders, and the output stays plain greedy decoding's (`tests/test_mtp.py`, on both backends; Metal within 2e-2 with its FP16 keys and values, as for its other logits); the oracle matches MLX-VLM 0.7.8's `qwen3_5_mtp` drafter loading the same checkpoints and drafter directories (`tests/test_mlx_vlm_mtp_crosscheck.py`). Acceptance and speed need real checkpoints on hardware |
| Speculative benchmarks (`bench --speculate N [--drafter D] [--draft-model DIR]`; `benchmarks/benchmark_lokahi_native.py --speculate N --prompt-file F`) | Implemented | Correctness: the bench first decodes plainly, untimed, and fails unless every repetition reproduces it; a mutant that accepts every draft repeats itself across repetitions and is caught only by that check. Each repetition reports its verify passes, drafted and accepted tokens, and the mean time per token, since a pass emits its tokens together (`tests/test_mtp.py`, `tests/test_benchmark_lokahi_native.py`). The driver takes a drafter snapshot only from the approved SSD root at a 40-hex revision. No hardware numbers yet |
| Seeded sampling: temperature, top-p, top-k, min-p (CPU and a GPU kernel) | Implemented; GPU kernel awaiting first hardware run | Correctness: draws equal an independent float64 oracle (`oracles/sampling.py`) and follow the exact distribution (chi-square); Philox matches Random123's known answers (`tests/test_sampling.py`) |

No throughput claim is made until the self-hosted runner records hardware
evidence against a fresh MLX-LM control.

## Design

**Model families.** `DecoderConfig` describes how the supported families
differ. Both backends implement every option:

| Option | Gemma 3 | Gemma 4 | Llama 3.x | Mistral | Qwen 2/2.5 | Qwen 3 / Qwen 3 MoE |
|---|---|---|---|---|---|---|
| RMSNorm scale | `1 + w` | `w` | `w` | `w` | `w` | `w` |
| Norms after each sublayer | yes | yes | no | no | no | no |
| Per-head Q/K norm | yes | yes, plus a scale-free V norm; attention scale 1 | no | no | no | yes |
| q/k/v biases | no | no | no | no | yes | no |
| Gated MLP | GELU (tanh) | GELU (tanh), twice as wide in KV-shared layers | SiLU | SiLU | SiLU | SiLU |
| RoPE | local and global bases, linear scaling | per layer kind; "proportional" partial rotation on full layers | `llama3` or linear scaling | linear scaling | default or YaRN | default or YaRN |
| Sliding window | 5 of every 6 layers | 4 of every 5 layers | no | every layer, when set | no | no |
| Per-layer geometry | no | full layers' own head size; with `attention_k_eq_v`, values are the raw keys and full layers have their own kv head count | no | no | no | no |
| KV sharing | no | the last `num_kv_shared_layers` layers attend over the last unshared layer of their kind | no | no | no | no |
| Per-layer inputs | no | a per-layer token embedding plus a projection of the embedding, gated into each layer; each layer's output times its `layer_scalar` | no | no | no | no |
| Mixture of experts | no | 26B-A4B: experts beside every dense MLP, routed on `rms(x) · scale · hidden^-0.5` by the softmax of the top-k logits times `per_expert_scale`, GELU-gated, with their own pre/post norms | no | no | no | Qwen 3 MoE: a softmax router picks the top `num_experts_per_tok` SiLU-gated experts, renormalized with `norm_topk_prob`, in the layers `decoder_sparse_step` and `mlp_only_layers` select; MLX's stacked `switch_mlp` or per-expert weights |

GPT-OSS is the Llama-family parser plus: q/k/v/o biases; a learned sink
logit per head in every softmax; alternating sliding (128) and full layers;
YaRN as Transformers computes it, honoring `truncate: false` (MLX-LM always
rounds the correction range); and in every layer a biased router whose top-4
logits are softmaxed over 32 biased experts with the clamped SwiGLU
`min(g, 7)·σ(1.702·min(g, 7))·(clip(u, −7, 7) + 1)`. YaRN's attention factor
scales q and k in the references; the engine folds its square into the
attention scale, which gives the same logits on every backend.

GLM-4.5 (`glm4_moe`, the Air and full models) is the Llama-family parser plus
q/k/v biases, optional q/k norms, RoPE on the first half of each head
(rotate-half within it), `first_k_dense_replace` dense layers, and MoE layers
whose dense sigmoid router chooses experts by score plus
`e_score_correction_bias` within the best `topk_group` of `n_group` groups
(DeepSeek V3's `noaux_tc`) but weights them by the raw scores, renormalized
and times `routed_scaling_factor`, next to an always-on shared expert.

DeepSeek V2 and V3 (`deepseek_v2`, `deepseek_v3`; Kimi K2's `kimi_k2` and
Moonlight read as V3, and GLM-4.7-Flash's `glm4_moe_lite` is V3 whose dense
and sparse layers may be listed in `mlp_layer_types`) replace attention with
multi-head latent attention.
Each token caches one latent of `kv_lora_rank + qk_rope_head_dim` floats (576
for every released model, against 40,960 for V3's 128 expanded heads): the
RMS-normed output of `kv_a_proj_with_mqa` plus one RoPE'd key every head
shares. Queries come from `q_proj`, or `q_b_proj(rms(q_a_proj(x)))` with a
query rank. The engine never expands keys or values: each head's unrotated
query is absorbed into the latent (`embed_q`, the transposed key rows of
`kv_b_proj`), attention runs over the cache as one key head whose first
`kv_lora_rank` dimensions are also the value, and each head's latent output
is expanded by its value rows (`unembed_out`) before `o_proj`. MLX's recent
conversions store `embed_q` and `unembed_out` as such; `kv_b_proj` is read in
place, its value rows as `unembed_out` and its key rows applied transposed to
absorb the query. RoPE covers only the rope dimensions, as interleaved pairs
(V2, and V3 unless `rope_interleave` is false) or halves; YaRN's attention
factor scales those dimensions alone, and `mscale_all_dim` squared scales the
softmax. The latent norms use epsilon 1e-6 whatever `rms_norm_eps` says.
Leading `first_k_dense_replace` layers are dense; the rest add
`n_shared_experts` always-on experts to the routed ones. V3 routes as GLM-4.5
does, except that experts of dropped groups are excluded (Transformers and
DeepSeek's own code; MLX-LM scores them 0, which differs only when kept
experts score below 0). V2 takes the top probabilities of a softmax
(`greedy`, or within the `topk_group` groups with the largest maxima under
`group_limited_greedy`) times `routed_scaling_factor`. The routing fields are
required, because Transformers and MLX-LM default them differently. FP8
checkpoints (DeepSeek's and Moonshot's originals) need converting first.

Qwen3.5 (`qwen3_5`, `qwen3_5_moe`: the text models of the multimodal
checkpoints) and Qwen3-Next (`qwen3_next`) put three Gated DeltaNet layers
before every full attention layer (`full_attention_interval`; `layer_types`
must agree, as MLX-LM reads only the interval). A Gated DeltaNet layer keeps
no keys or values. Instead it keeps the last `linear_conv_kernel_dim - 1`
inputs of a depthwise causal conv over its `[q | k | v]` channels, and per
value head a `[linear_key_head_dim, linear_value_head_dim]` state. Per token:
the conv, then SiLU; q and k L2-normalized per key head and q scaled by
`linear_key_head_dim^-0.5`; the state decays by `exp(g)`, with
`g = -exp(A_log) · softplus(a + dt_bias)`, takes `k (β (v − Sᵀk))ᵀ`, with
`β = sigmoid(b)`, and outputs `Sᵀq`. A gated RMSNorm `rms(o) · w · silu(z)`
then feeds `out_proj`. Each value head reads key head
`h / (linear_num_value_heads / linear_num_key_heads)`. The full attention
layers gate their output by `sigmoid` of a second half of each head's
`q_proj` rows, norm q and k per head, and rotate halves within the first
`partial_rotary_factor` (0.25) of each head. Qwen3.5's RoPE is interleaved
M-RoPE: rotary frequency i reads a token's row position when `i % 3 == 1`
and `i < 3 · mrope_section[1]`, its column position when `i % 3 == 2` and
`i < 3 · mrope_section[2]`, and its temporal one otherwise. Text tokens'
three positions coincide, so text alone sees plain RoPE. Image tokens take
grid coordinates: an injection's `grids` gives each image's (rows,
columns), and an image starting at RoPE position `s` takes
`(s, s + row, s + column)`, row by row. The text after it continues at
`s + max(rows, columns)`, and from then on RoPE positions run that far
ahead of KV positions (`rope_offset`), through decoding and later
prefills, until `reset`. A later prefill's images take the positions a full
recompute of the conversation gives them (Transformers' cached path gives
them plain positions instead). Every RMSNorm but the gated one is zero-centered,
`x · rms · (1 + w)`; MLX conversions store `1 + w` and their conv weights as
`[C, K, 1]` rather than `[C, 1, K]`, which is how the load tells them apart.
Qwen3.5-MoE has experts in every layer, always renormalized; Qwen3-Next's
follow `decoder_sparse_step` and `mlp_only_layers`, renormalized with
`norm_topk_prob` (required, as Transformers and MLX-LM default it
differently). Both add a shared expert times `sigmoid(shared_expert_gate(x))`.
Transformers saves Qwen3.5 under `model.language_model.` with fused
`experts.gate_up_proj` tensors, both of which the load reads. The states
carry across prefill passes and decode steps until `reset`.

Qwen3-VL (`qwen3_vl`, `qwen3_vl_moe`) is Qwen 3 or Qwen 3 MoE from
`text_config` with the same interleaved M-RoPE, `[24, 20, 20]` by default.
As in Transformers, the sections come from `rope_scaling`, or without it
from Transformers 5's `rope_parameters`, and `rope_theta` from inside that
object, else beside it, else 500000.
Its images add deepstack rows (`PromptInjection::layer_rows`): layer l's
rows are added to the hidden states at the image tokens after decoder layer
l. On Metal, a deepstack layer's residual runs without the fused next-layer
norm, `add_rows_at` adds the rows, then the norm runs. Transformers stores
Qwen3-VL-MoE's experts fused and transposed (`[experts, hidden, 2 · moe]`),
which the load refuses; MLX-VLM's conversions store stacks.

Qwen2.5-VL (`qwen2_5_vl`) is Qwen 2 with chunked M-RoPE: the first
`section[0]` frequencies read the temporal position, the next `section[1]`
the row and the last `section[2]` the column (`[16, 24, 24]` by default),
and the sections must cover every frequency. Qwen's published configs keep
the text fields at the top level with `rope_scaling: {"type": "mrope"}`;
Transformers 5 saves `text_config` with `rope_parameters`, read with
Qwen3-VL's precedence (default theta 1000000). Transformers splits
`hidden_size` evenly across the heads whatever `head_dim` says, so another
`head_dim` fails closed, as do sliding-window layers. Qwen2-VL (`qwen2_vl`)
has the same text model, read the same way.

A family is a config parser in `decoder.cpp`. Options outside this table
(o_proj or MLP biases outside GPT-OSS, longrope and other RoPE types,
partial rotary outside Gemma 4, other activations) fail at load.

Gemma 4's scalar constants (the embedding scale and the per-layer input
scales) are rounded to BF16, as MLX-LM applies them to BF16 activations.
Transformers rounds the embedding scales the same way but keeps the per-layer
input scales in float32; those differ by about 1e-4, and two of the three
cancel in the RMSNorm that follows.

**Images.** A `VisionEncoder` (CPU or Metal, following `--backend`) takes an
image already resized to a size the model accepts (`image-geometry` reports
the processor's choice; PPM files carry their size) and returns one feature row
per image token. Gemma 3's encoder runs the processor's rescale and
normalization on pre-resized RGB8 pixels, then the SigLIP tower (patch
convolution, learned positions, pre-LayerNorm encoder layers with
bidirectional attention, tanh GELU, a final LayerNorm), then the projector
(average-pool to `mm_tokens_per_image`, RMSNorm `1 + w`, projection into the
text width). `place_images` turns the features into a `PromptInjection` at
the prompt's runs of `image_token_index`, which `Model::inject` hands to the
next prefill: the rows replace those tokens' scaled embeddings as they are,
and each image's tokens also attend to its later tokens. The sliding window
still applies, as in Transformers' `AND(window, OR(causal, block))`. A
prefill pass never splits such an image; images longer than
`--prefill-chunk` fail closed. Models whose images stay causal (Gemma 4
without bidirectional vision, Qwen3.5) let passes split images. Both
backends share these checks (`plan_injection`). Gemma 3
applies the image blocks on every layer; Gemma 4 only on sliding layers, and
only with `use_bidirectional_attention: "vision"` (full layers stay causal, as
Transformers' `create_masks_for_vision_model` builds them). Gemma 4's tower
takes any size whose sides are multiples of `patch_size * pooling_kernel_size`
within the soft-token budget: patches mapped to `2 * (p - 0.5)`, learned x and
y positions, axial 2-D RoPE with per-head Q/K norms and scale 1, `k x k`
pooling times `sqrt(hidden)`, standardization and the embedder. The Metal
encoder runs every matrix product through one tiled kernel (`dense_mm`) that
reads the checkpoint's dense F32, F16 or BF16 weights as stored, including
attention's: per head, `Q K^T`, a row softmax, then `P V`. MLX-VLM scales the features differently and builds no image
mask, so the oracle follows Transformers, and there is no MLX cross-check for
this path.

Qwen3.5's tower takes images whose sides are multiples of
`patch_size · spatial_merge_size` (32) and whose area lies within the
processor's `shortest_edge` and `longest_edge` pixels (`image-geometry`
follows `smart_resize`, which rounds half to even). The image is rescaled
and normalized and its patches embedded by the Conv3d kernel summed over its
two frames (an image's frames are equal). Learned positions are interpolated
bilinearly from a square table. Each block applies LayerNorms, biased qkv,
2-D RoPE over the whole head (rows, then columns) with every patch seeing
every patch, and a tanh-GELU MLP; the merger concatenates each 2 × 2 square
of patches through an exact-GELU MLP into the text width. Patches run in
merge-block order, so the image's tokens fill its merged grid row by row.
The encoder reports that grid (`token_grid`), which `place_images` passes
in the injection for the decoder's M-RoPE positions. The Metal tower runs
the same steps with every product in `dense_mm`: q, k and v stay in one
`[patches, 3 · hidden]` buffer that the RoPE (`rope_half_rows`) and the
per-head attention products read with a stride, and the merger's exact GELU
(`gelu_erf_inplace`) uses Numerical Recipes' Chebyshev fit of erfc (error
below 1.2e-7), since the Metal library has no erf. Its buffers grow to the
largest image encoded so far, except one head's attention scores: each
pass covers at most `--vision-attention-rows` query rows (by default as
many as fit 128 MiB of scores), so the processor's largest images (65536
patches) no longer need a 16 GiB score matrix. MLX-VLM 0.4.4 places a second image's
positions differently from Transformers (it sums every `vision_start`
index), so multi-image prompts follow Transformers and are cross-checked
with MLX-VLM for one image only. Qwen3-VL's tower adds deepstack: after
each block in `deepstack_visual_indexes` (increasing, inside the tower), a
merger of its own that LayerNorms each concatenated square instead of each
patch gives one more set of rows, which `encode_features` returns
(`ImageFeatures::deepstack`) and `image-features` writes after the rows.

For Qwen3-VL, Qwen3.5 and their MoE variants with a video token and
two-frame temporal patches, `video-features --model DIR --video-frames
A.ppm,B.ppm,... --out FILE` takes ordered, predecoded RGB8 PPM frames at
the processor's target size. Each pair produces a spatial grid and, on
models with deepstack, the corresponding feature rows. An odd clip repeats the last frame. `generate` and
`logits` accept the same frame list alongside a tokenized prompt containing
one run of video placeholders per pair, separated by timestamp text.

Gemma 4 checkpoints with a `video_token_id` use the same three commands.
Supply ordered RGB8 PPMs at the video processor's output size. Each frame
produces its own block of pooled rows, including the final frame in an
odd-length clip. For `generate` and `logits`, put each block at a separate
run of the checkpoint's video token in the timestamped prompt. The native
encoder enforces the video processor's per-frame token budget.

Qwen2.5-VL uses one contiguous run of video placeholders for the clip.
Pass `--video-seconds-per-pair SECONDS` to `logits` or `generate` with
the elapsed time between the starts of successive sampled frame pairs.
The default is one second. The model's `vision_config.tokens_per_second`
sets the temporal RoPE scale. For 64 frames sampled as 32 adjacent pairs
across 15 minutes, use `--video-seconds-per-pair 28.125`.
The same `video-features` command exports the per-pair features.
The caller supplies sampling, timestamps and resizing.

MLX-VLM 0.4.4 drops deepstack when it chains its pieces (it keeps
`mx.eval`'s `None` as the features, and its MoE model's
`_deepstack_process` returns its input) and swaps the MoE tower's two
GELUs, so the oracle follows Transformers and is cross-checked against
MLX-VLM's pieces with deepstack passed in. Qwen2.5-VL's tower shares the
processor (CLIP's mean and std), the patch order and the 2-D RoPE, but uses
RMSNorms, `down(silu(gate) · up)` MLPs with biases, no patch bias or learned
positions, and an `ln_q` merger; outside `fullatt_block_indexes` each patch
attends only within its window, the merged grid cut into squares of
`window_size // merge // patch` tokens from the top-left corner. The
CPU encoder groups patches by window rather than permuting them as
Transformers does (attention within a window does not depend on order). The
Metal tower permutes them, so each window is a run of rows: the host writes
the patches and RoPE rows window by window with each row's window bounds,
`window_attention` attends each patch over its window in one dispatch per
block (windows of up to 1024 patches; the published ones hold 64), the
full-attention blocks keep the per-head products, and the features return to
the merged grid's order on readback. Qwen2-VL's tower is Qwen3.5's without
learned positions or a patch bias: LayerNorms, `fc2(quick_gelu(fc1))` MLPs
(QuickGELU is `x · sigmoid(1.702 x)`, `quick_gelu_inplace` on Metal),
global attention, and Qwen2.5-VL's merger with a LayerNorm `ln_q`. Its
`vision_config` calls the tower's width `embed_dim`, sizes the MLP by
`mlp_ratio` and gives the text width as `hidden_size`.

**Loading.** Checkpoints are memory-mapped safetensors (single file or
shards) in MLX layout. The Metal backend copies every matrix once into a few
large shared buffers, aligned to 256 bytes and marked hazard-untracked
because they are read-only.

**Decode step.** One command buffer per token, with roughly 9 dispatches per layer:

1. Embedding gather.
2. Fused q/k/v matrix-vector product (`qmv_qkv`).
3. Fused QK-norm, RoPE and KV-cache write.
4. Split-K online-softmax attention, plus a reduce pass.
5. Output projection.
6. Fused residual and RMSNorm.
7. Fused gate/up and gated activation (`qmv_glu`; GELU for Gemma, SiLU for the Llama family).
8. Down projection.
9. Fused residual and RMSNorm.

The step ends with the last-row vocabulary projection and an argmax on the GPU.

**Pipelined greedy generation.** Each step reads the previous token from GPU
memory, so two steps stay in flight and the host never stalls the GPU between
tokens.

**Sampling.** Greedy decoding takes the argmax (lowest id on ties).
Otherwise the step ends with a seeded draw that matches mlx_lm's semantics:

- top-p, min-p and top-k filter the untempered distribution, each as a
  threshold logit, so tokens tied at a boundary are all kept;
- the token is the Gumbel-max over what is left of `logit / T`.

The noise is Philox4x32-10 keyed by the seed and counted by
(generated-token index, token id). The CPU sampler and the GPU kernel
therefore draw the same tokens from the same logits, a seed reproduces its
output regardless of pipelining, and the GPU path keeps two steps in flight
exactly as greedy decoding does. On the GPU, the top-k and top-p thresholds
are found by bisection over the float's order-preserving key, inside the
same single threadgroup that draws the token. `lokahi sample --backend metal`
runs that kernel on arbitrary logits for testing.

**Prefill.**

- Matrix products use a tiled quantized matmul (`qmm`) built on SIMD-group
  8×8 matrices.
- Chunks of up to `--prefill-chunk` tokens all go into one command buffer.
- The vocabulary projection runs only for the final prompt token.

**KV cache.**
- Global layers hold `max_context` slots. Sliding-window layers hold
  `window + prefill_chunk` slots in a ring, so a whole chunk can be written
  before its queries read the preceding window.
- Keys and values are stored as FP16 by default (`--kv-cache auto`, or
  `"kv_cache"` in the service config), as llama.cpp stores them. Decode reads
  every visible key and value once per token, so FP16 halves that traffic and
  the cache's memory; at long contexts it rivals the weights. `--kv-cache f32`
  keeps float32 for comparison.
- Latent attention's cache stays float32.
- The CPU backend keeps float32 unless `--kv-cache f16` asks it to round keys
  and values as Metal stores them.

**Bounded movie input on macOS.** On a Metal build, `video-features`, `logits`
and `generate` accept `--video-file clip.mp4` in place of `--video-frames`.
A local H.264 or HEVC track must decode through VideoToolbox hardware. Selected
frames reach Metal as IOSurface textures and are copied to RGB for the existing
vision encoders. Inputs must already have an accepted model geometry and display
orientation. The defaults admit up to 32 frames, 2,073,600 pixels per frame and
256 MiB of retained RGB. Set `--video-max-frames` and `--video-max-pixels` for
the workload. `--video-fps N` keeps the earliest displayed frame in each occupied
1/N-second interval. A zero rate keeps every frame. `video-features` records
selected presentation times. Prompts for timestamp-text models still supply
their own timestamp labels.

**Gemma 4 Unified vision.** Its encoder-free CPU projector accepts model-sized
RGB images and individual video frames. Use `--vision-backend cpu` with a
Metal language decoder, or select `auto`. The generated CPU fixture checks
merged patches, both positional axes, projected features and image-conditioned
logits against NumPy under two checkpoint naming conventions.

**Experimental paged KV.** Select `--kv-cache paged-f16` to store FP16
pages, or `--kv-cache tq2_5` / `--kv-cache tq3_5` to compress older pages.
For example:

On Metal, `generate-batch --kv-cache paged-f16` (or either TurboQuant mode)
holds one live paged sequence per prompt. Forward passes run serially per lane.
Only enable `--reuse-paged-prefix 1` for requests in the same trusted input
namespace. The batch report counts each sequence's page leases and reports the
cache-wide physical allocations separately.

`--kv-page-budget-bytes` caps aligned sealed KV allocations per model, including
shared leases and transient replacements. `--kv-backing-budget-bytes` caps live
FP16 scratch-file mappings when `--kv-backing-dir` is set.
`--kv-private-row-budget-bytes` caps the FP16 payload of staged tokens and
partially filled pages across the model's sequences. A fork retains the
same committed rows and releases its reservations with the last reference.
The JSON report includes `cache_live_private_row_bytes` and
`cache_peak_private_row_bytes`. Weights, activations and GPU working
buffers require separate accounting.

The service accepts the same option names with underscores. All three limits
default to unlimited, and zero denies allocation for that resource. C callers
can set the page and backing limits at load through `lokahi_model_load_paged_v1`.
Call `lokahi_model_set_kv_budget_v1` with `LOKAHI_KV_PRIVATE_ROWS` before
prefill to cap private rows. The setter also accepts changes between steps
and preserves the previous limit if a reduction would fall below live usage.

On the text service, `ram_budget_bytes` caps tracked inference allocations
across its loaded models. The service takes the lower of that setting and
the wire request's `max_runtime_memory_bytes` during prefill and decode.
It batches requests with the same effective limit. Mapped weight files,
CPU state and numerical scratch, Metal buffers, prompt and generated IDs,
and paged KV all reserve against the same ceiling. The original KV resource
limits still apply. Metal buffer and weight-map reservations include
page rounding. The estimate charges the mapped checkpoint and the separate
Metal copy while both exist.

This limit covers the engine's tracked allocations. Process footprint also
includes thread stacks, library or driver allocations, heap overhead and
request parsing. Read the receipt's process-memory metric separately when
qualifying a host.

`ssd_budget_bytes` sets a service-wide limit on live FP16 scratch files
for file-backed KV. Their mappings also count toward the RAM ceiling.
The durable packed-prefix store has its own persistent directory limit.

Pass `serve --memory-report PATH` to write one JSON record after stdin
closes and all requests finish. It reports peak tracked inference bytes,
peak SSD scratch bytes and peak process RSS. The wire stream stays on
stdout and the report goes to the file.

```sh
lokahi generate --model DIR --backend metal --kv-cache tq3_5 --tokens-file prompt.txt --max-new 32
```

Both `logits` and `generate` report the selected `kv_cache`. For paged
modes their JSON also records the packed interval used by the last prompt
query and the sequence's KV allocation counters after the final token.
Channel-key layouts include their `kv_page_layout` name.

For accuracy comparisons, `--prefill-f32-inputs` keeps dense Metal
projection inputs in FP32 during prefill. Large projections still stage
dequantized weights in FP16. The service accepts `"prefill_f32_inputs": true`
in the model-load configuration. The retrieval and edit benchmarks forward
the option to every KV mode and record it in the manifest.
Dense attention-only Metal models using standard centered 2.5-bit keys and the Gaussian
sketch default to FP32 projection inputs. The original half-input comparison
can be replayed with `--prefill-f32-inputs 0`. The paired timing worker sets
the same explicit precision in both arms.

These modes use conventional attention KV and keep a four-token
FP16 sink. TurboQuant keeps at least the most recent 128 accepted tokens
in FP16 by default. Use `--kv-fp16-tail N` or the service setting
`"kv_fp16_tail": N` to choose 32–256 tokens. A sealed 64-token page becomes
eligible for compression when all its tokens lie outside that tail. The first
query that can read a packed page is at zero-based position `4 + 64 + N`.
TurboQuant supports head widths 64, 128 and 256. For experimental packing
of 512-wide heads, add `--kv-pack-512` to a packed mode or set
`kv_pack_512` in the service configuration. On Metal, those heads use
the generic attention kernel. The `auto` backend selects CPU when a paged mode is requested.
The local CLI can reuse complete pages and matching FP16 rows from its
previous text request after reset for attention-only decoders. The new
sequence owns its partial rows. The CLI enables retention by default for
`bench`, `profile` and `generate-batch`. A single `generate` call
allocates a prompt checkpoint only with `--reuse-paged-prefix 1`.
Use `--reuse-paged-prefix 0` to measure
cold prefill on every repetition. Both `bench` and `profile` report
`reused_prefix_tokens`. In `bench`, `prompt_tokens_per_second` covers
the whole prompt and `evaluated_prompt_tokens_per_second` counts only
tokens the decoder evaluated in the timed prefill. On Qwen3.5 and Qwen3-Next, pages
contain only the full-attention layers. Gated DeltaNet keeps its native
recurrent state and convolution history. With local prefix reuse enabled,
the decoder keeps both states and the matching KV pages at the
start of a long text prompt's final prefill pass. A later text prompt
that shares those tokens resumes there. A prompt that changes an earlier
token or supplies image features starts cold. Single-pass prompts do
not produce a checkpoint. The CLI reports the checkpoint's recurrent
buffers, token IDs and private KV rows separately in `paged_kv_memory`.
Shared sealed pages already count toward `cache_live_page_bytes`.
Metal retains the input buffers from the final prefill pass and restores
them with their KV pages. The generated end-to-end Metal check is pending.
Service requests use separate prefix
lifetimes. All three paged modes
support greedy prompt-lookup speculation. TurboQuant limits each verification
pass to the next cold-page transition. Accepted tokens can then trigger
packing before the next query, just as in ordinary decoding.
The paged decoder supports causal image prefill, including Qwen3-VL's
M-RoPE and deepstack rows. A sequence consuming image features stops
publishing pages to the shared token-prefix index. With `paged-f16`, Gemma 3
and Gemma 4 can also attend to later patches of the same image in the layers
specified by the model. Each bidirectional image block must fit one prefill
chunk. Gemma 3 also supports both TurboQuant modes. If a page would become
eligible for compression inside a Gemma 3 image, all queries in that image
use the page precision in effect at its start. The first query after the
image can read the newly compressed pages. Gemma 4 checkpoints that enable
bidirectional image attention currently require FP16 or a contiguous cache.
Use `--backend metal` with any of these modes for the shared-buffer path on
a unified-memory Mac. It runs one sequence at a time and synchronizes
each forward pass before publishing KV. Metal packs eligible cold pages
directly into aligned shared buffers and publishes them once the GPU completes
the pack. Attention reads the packed keys and values from those same pages,
then inverse-rotates the packed value contribution once per query head. The
CPU backend uses its own reference packer with the same page format.
Metal tier-2 argument-buffer devices read pages through a GPU page table and
combine independent softmax splits in parallel.

For TurboQuant experiments, set `--kv-fp16-layers N` on the CLI or
`"kv_fp16_layers": N` in the service config to keep keys and values
owned by the first `N` decoder layers in FP16 even in cold pages. `N` defaults
to zero and must be smaller than the model's decoder layer count. Layers that
share KV use the owning layer's precision.

`--kv-center-keys` enables per-page key centering for `tq2_5` and
`tq3_5`. The service configuration accepts the same option as
`"kv_center_keys": true`. When a 64-token page turns cold, each packed KV head stores
its mean key in FP16 and quantizes each key's deviation from that mean.
Attention adds the query–mean dot product before scaling, soft capping
and softmax. The mean costs two bytes per head coordinate per page,
or 0.25 extra bits per cold key coordinate before allocation alignment.
Values keep their original origin. A head whose input K and V alias
therefore needs separate packed value codes when centering is enabled.

For experiments with per-coordinate key ranges, select
`--kv-page-layout channel-keys` with `--kv-cache tq2_5` or `tq3_5`.
Each sealed page stores its minimum and maximum FP16 key per head coordinate
and uses three or four bits per key coordinate. The values use two or three
bits, respectively. `--kv-page-layout channel-keys-corrected-values` also
stores the mean reconstruction error of the nonzero value vectors in FP16
for each head coordinate. Attention weights that correction by the mass on
visible nonzero values in the page. Zero-norm values decode exactly to zero.
Use `"kv_page_layout"` with the same names in the
service configuration. Omitting the option selects `standard`.

These layouts use their own key encoding and require the default settings
for `--kv-center-keys`, `--kv-orthogonal-sketch` and Metal's
`paged_matrix_attention` tuning option. Paged generation reports the active
experimental layout and includes its bounds in `resident_key_center_bytes`.
The corrected layout also reports `resident_value_correction_bytes` in
`paged_kv_memory`. On the M1 the corrected layout matched the generated
CPU/NumPy references and reproduced the FP16 answers on two short retrieval
and two video questions. FP16 and the corrected layout each answered one
of the video questions correctly. Long-context quality and speed remain open.
[M1 checks and answers](../../docs/evidence/apple_m1_channel_values_decoder_and_answers_20261206.json)

With `--kv-orthogonal-sketch` (service setting `"kv_orthogonal_sketch": true`),
the codec uses orthogonal directions for the one-bit key residual. The
default uses independent Gaussian directions. Both methods use the same
packed page size. Paged `generate` reports `kv_orthogonal_sketch: true`
when the experimental projection is active.

Paged `generate` outputs and each `bench` repetition include
`paged_kv_memory` after generation. `fp16_equivalent_bytes` counts the
physical KV heads for every committed and staged token at FP16 precision.
The sequence reports its sealed resident payload, its aligned page
allocation, private FP16 row allocations, and any spilled payload.
`resident_code_bytes` includes scalar indices and QJL signs.
`resident_norm_bytes`, `resident_key_center_bytes` and
`resident_fp16_row_bytes`, together with any value correction, account for the rest of the sealed resident
payload. FP16 rows in protected layers count even inside a compressed page.
Private rows and alignment padding appear outside this breakdown.
`cache_live_page_bytes` counts each aligned allocation once across
sequences and outstanding Metal leases. `cache_peak_page_bytes` is the
lifetime high-water mark for those allocations. These byte counts cover
the pager's KV data. Process RSS, recurrent state, codec tables and
Metal scratch buffers have separate lifetimes.

The native paged cache can park an idle sequence's packed cold pages in a
private SSD store. It keeps the FP16 sink and tail resident and verifies the
digest of every restored page before republishing the prefix. Parking and
restoring are explicit cache API calls. Run the generated macOS storage
fixture by setting `LOKAHI_KV_SPILL_TEST_DIR` to an approved SSD directory
when invoking CTest.

**Numerics.** Activations, norms and attention are float32, and the KV cache is
FP16 as above. Weights stay packed (2 to 8 bits, or MXFP4) and are dequantized
inside the kernels.

**Tokenizer.** `tokenizer.json` is interpreted natively and must agree with
Hugging Face `tokenizers` id for id; components it cannot reproduce exactly
fail at load time. Byte-level models split text with their published regex,
run by a backtracking engine for the Oniguruma subset those patterns use
(Unicode property classes, lookahead, case-insensitive groups, lazy and
possessive quantifiers) with leftmost-first semantics. The reference does not
use one Unicode version: its regex classes follow Unicode 16 while its NFC
follows older data. `tools/gen_unicode_tables.py` therefore extracts the
category, combining-class and composition tables from the pinned reference
release, so new code points classify and normalize exactly as it does.
Streaming holds back tokens that end inside a UTF-8 sequence or a
byte-fallback run, so emitted text is never rewritten. It also holds back
text that could still become a stop string. Each token re-decodes only a
short window that starts at an earlier stable boundary, so the cost per
token does not grow with the output.

## Profiling

`lokahi profile` reports where a forward pass spends its time. It runs warmup
generations, then one prefill and `--max-new` decode steps. Each section is
reported with its total time, call count and estimated operand bytes.
`bytes_complete` is false if any call in the section lacks an estimate,
as happens with packed KV attention. In that case `bytes` includes only
the calls with estimates. Sections follow each backend's own fused work.

- **Metal:** embed, norm, qkv, rope_kv, attention, o_proj, residual_norm, mlp
  (or router and experts), per_layer_input (Gemma 4), lm_head and sample. Each section is its own command buffer, and its time is
  that buffer's GPU time.
- **CPU:** embed, norm, qkv, rope_kv, attention, o_proj, residual, mlp_up,
  down_proj, router and experts (mixture of experts), per_layer_input
  (Gemma 4) and lm_head. Times are host time.

The per-section synchronization makes profiled runs slower than `bench`. Use
the shares to choose work, and `bench` to measure it.

On Metal, `lokahi profile --packed-stages --kv-cache tq2_5` (also
`tq3_5`) splits decode attention into `packed_query` for the query
transform, `packed_page_scan` for attention over visible packed and FP16
pages, and `packed_combine` for the final reduction and inverse rotation.
Layers that see only FP16 pages retain the ordinary `attention` section.
Hybrid layers report their recurrent updates under `gdn_recurrence`.
Prefill keeps the usual section boundaries.

[`benchmarks/attribution.py`](../../benchmarks/attribution.py) ranks the
sections by time above their estimated bandwidth floor when all sections
have estimates, and by elapsed time otherwise
([improvement loop](../../docs/IMPROVEMENT_LOOP.md)). Tokens are unchanged by
profiling (`tests/test_native_engine.py`).

## Tuning per chip

The Metal backend's dispatch thresholds decide which kernel a pass takes and
how attention splits over the GPU: when a short pass moves to simdgroup
matrices, when experts group by expert, when Gated DeltaNet runs in chunks,
how many key blocks decode attention splits into, and how many decode steps
are encoded ahead. Their defaults were measured on an M1. `--tuning F.json`
(any command) or the service config's `"tuning"` object overrides them
(`Tuning` in `src/model.h` lists the fields and their ranges), and `bench`
reports the tuning it ran.

For long contiguous Metal prefills, `{"prefill_passes_per_buffer": 8}`
submits and waits after at most eight prefill passes. Zero (the default)
submits the whole prompt together. The prefill chunk and image blocks
still determine the tokens in each pass. Paged KV already submits at its
cache boundaries and releases temporary Metal objects after each pass.

With packed Metal KV, `{"paged_matrix_attention": 1}` lets up to eight queries
sharing a KV head reuse each unpacked key and value fragment. Complete splits
of packed pages can take this path once there are at least four queries per
KV head across the current rows. The default is zero. Native logits report
single-row and multi-row dispatch counts when this kernel runs.

For single-row TurboQuant decode, use
`{"paged_paired_heads": 1}` to let two adjacent query heads share each
packed KV read. This requires tier-2 Metal argument buffers, an even
number of query heads per KV head, and head width 64, 128 or 256.
Both channel-key layouts also support width 512. With corrected values,
each query applies the page correction in proportion to its own attention
on nonzero value rows.
Use `{"paged_paired_prefill": 1}` to select the same kernel for causal
prefill batches with two or more rows. Each pair stays within one row
and uses that row's position and sliding window. Both switches default
to zero. Only splits containing exclusively packed pages qualify.
Native logits and generation report the total `paged_paired_head_dispatches`
across the enabled paths.

For either channel-key page layout, `{"paged_channel_words": 1}` enables an
experimental single-row Metal decoder kernel. Each SIMD group reads packed
keys and values in blocks of 32 coordinates. It requires tier-2 argument
buffers and word-aligned page rows and layer offsets. The default is zero.
The native decode benchmark accepts `--channel-words` with `--kv-page-layout`
and records how many dispatches used it during timed decode.

With packed KV, `{"paged_layer_major": 1}` in the `--tuning` JSON groups the
64 token records for each physical layer together inside a sealed page.
The default is token order. Both use the same codec and page size. The
native `lokahi_kv_decode_bench` worker accepts `--layer-major` for its packed
comparison arm. Its hardware speed comparison is pending.

Every value in range computes the same results up to rounding: the parity
suite runs each range's two ends against the oracle at the long-prefill bar
(`test_tuning_range_ends_match_oracle`), and the defaults are bit-identical
to the constants they replaced. A tuning therefore changes speed, never the
answer, and `python -m lokahi.lab tune` can search it on each chip
([improvement loop](../../docs/IMPROVEMENT_LOOP.md#tuning-per-chip)).

## Checks on machines without Apple SDKs

`tests/syntax_check.sh` parses the Objective-C++ host and the Metal kernels
with clang against stub headers (`tests/syntax_stubs/`). It catches typos and
C++ type errors on Linux. It is not a Metal compiler.
