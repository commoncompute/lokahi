"""Check source times and causal video-feature placement across MLX prefill chunks."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.benchmark_mlx_gemma4_video import greedy_video, video_features, video_prompt, wide_head_attention
from benchmarks.benchmark_native_gemma4_video import gemma4_frame
from lokahi.fixtures.gemma4_vision_tiny import TEXT, TinyGemma4VisionSpec, write_tiny_gemma4_vision
from lokahi.oracles.gemma4_vision import Gemma4VisionReference, patchify


def test_native_frame_export_recovers_each_unpadded_rgb_patch():
    module = pytest.importorskip("mlx_vlm.models.gemma4.processing_gemma4")
    processor = module.Gemma4VideoProcessor(patch_size=4, pooling_kernel_size=3, max_soft_tokens=70,
                                            do_resize=False, do_normalize=False)
    rng = np.random.default_rng(20)
    for height, width in ((12, 12), (24, 36), (48, 24)):
        rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        frame, length = gemma4_frame(processor, rgb)
        np.testing.assert_array_equal(frame, rgb)
        assert length == (height // 12) * (width // 12)
    processor.do_normalize = True
    processor.image_mean = [0.5] * 3
    with pytest.raises(ValueError, match="represented as uint8"):
        gemma4_frame(processor, rgb)


def test_source_clock_survives_presampling_and_turn_history():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[1]["content"] == "03:45"
            return "X next"

        def encode(self, text, **kwargs):
            assert text == "00:00 [XX] 00:00 [XX] 03:45 [XXX] 03:45 [XXX] next"
            return [7] * text.count("X")

    processor = SimpleNamespace(tokenizer=Tokenizer(), video_token="X", video_token_id=7,
                                boi_token="[", eoi_token="]")
    assert len(video_prompt(processor, [0, 1, 450, 451], 2, [2, 2, 3, 3], "03:45")) == 10


@pytest.mark.parametrize("mask_kind", ["none", "causal", "boolean", "additive"])
def test_wide_heads_match_numpy_and_upstream_cpu(mask_kind):
    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(134)
    rows = 1 if mask_kind == "none" else 7
    q, k, v = [rng.normal(size=shape).astype(np.float16) for shape in
               ((1, 8, rows, 512), (1, 2, 41, 512), (1, 2, 41, 512))]
    scale = 512**-0.5
    scores = q.astype(np.float64) @ np.repeat(k.astype(np.float64), 4, axis=1).swapaxes(-1, -2) * scale
    visible = np.arange(41)[None, :] <= (np.arange(rows) + 41 - rows)[:, None]
    if mask_kind in ("boolean", "additive"):
        visible[:, ::5] = False
    if mask_kind != "none":
        scores = np.where(visible, scores, -np.inf)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    reference = (probs / probs.sum(axis=-1, keepdims=True)) @ np.repeat(v.astype(np.float64), 4, axis=1)
    with mx.stream(mx.cpu):
        mask = {"none": None, "causal": "causal", "boolean": mx.array(visible),
                "additive": mx.array(np.where(visible, 0.0, -np.inf).astype(np.float16))}[mask_kind]
        arrays = tuple(map(mx.array, (q, k, v)))
        actual = wide_head_attention(*arrays, scale=scale, mask=mask)
        standard = mx.fast.scaled_dot_product_attention(*arrays, scale=scale, mask=mask)
        np.testing.assert_allclose(np.array(actual), reference, atol=0.001, rtol=0)
        np.testing.assert_allclose(np.array(actual), np.array(standard), atol=0.001, rtol=0)


@pytest.mark.parametrize("clipped", [False, True])
def test_mlx_causal_video_chunks_match_numpy(tmp_path, clipped):
    mx = pytest.importorskip("mlx.core")
    utils = pytest.importorskip("mlx_vlm.utils")
    processing = pytest.importorskip("mlx_vlm.models.gemma4.processing_gemma4")
    spec = TinyGemma4VisionSpec(text=replace(TEXT, tie_word_embeddings=True, hidden_size_per_layer_input=32,
                                             num_kv_shared_layers=2, use_double_wide_mlp=True, attention_k_eq_v=False,
                                             num_global_key_value_heads=None, extra={}, seed=3), standardize=False,
                                seed=203, use_clipped_linears=clipped)
    path = write_tiny_gemma4_vision(tmp_path, spec)
    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    config.update(video_token_id=497, audio_token_id=496)
    config_path.write_text(json.dumps(config))
    oracle = Gemma4VisionReference.load(path)
    processor = SimpleNamespace(video_processor=processing.Gemma4VideoProcessor(
        patch_size=4, pooling_kernel_size=3, max_soft_tokens=70, do_resize=False, do_normalize=False))
    frames = np.random.default_rng(20261205).integers(0, 256, (4, 24, 24, 3), dtype=np.uint8)
    with mx.stream(mx.cpu):
        model = utils.load_model(path)
        model.set_dtype(mx.float16)
        features, lengths, pixels = video_features(model, processor, frames)
        gold = [oracle.encode(frame) for frame in frames]
        combined = np.concatenate(gold)
        if clipped:
            unclipped = Gemma4VisionReference(replace(oracle.config, use_clipped_linears=False), oracle.w, oracle.language)
            assert np.max(np.abs(unclipped.encode(frames[0]) - gold[0])) > 0.1 * np.max(np.abs(gold[0]))
            # Match the NumPy oracle's arithmetic for the clipping check.
            # Check FP16 frame batching separately against whole-clip FP16.
            wide = utils.load_model(path)
            wide.set_dtype(mx.float32)
            fp32_features, _, _ = video_features(wide, processor, frames)
            np.testing.assert_allclose(np.array(fp32_features)[0], combined,
                                       atol=1e-5 * np.abs(combined).max(), rtol=0)
            patches, coords = zip(*(patchify(frame, spec.patch_size) for frame in frames), strict=True)
            whole = model.embed_vision(model.vision_tower(mx.array(np.stack(patches)[None]),
                                                          mx.array(np.stack(coords)[None].astype(np.int32))))
            expected_features = np.array(whole.astype(mx.float32))[0]
        else:
            expected_features = combined
        np.testing.assert_allclose(np.array(features.astype(mx.float32))[0], expected_features,
                                   atol=0.003 * np.abs(expected_features).max(), rtol=0)
        assert lengths == [4, 4, 4, 4]
        # End the prompt on a visual token. Dropping a feature at a chunk
        # boundary can then change the first predicted token.
        ids, injected, blocks = [1], {}, []
        for index, frame in enumerate(gold):
            ids.extend([12 + index, 498])
            begin = len(ids)
            ids.extend([497] * len(frame))
            blocks.append((begin, len(ids)))
            injected.update(zip(range(begin, len(ids)), frame, strict=True))
            if index < len(gold) - 1:
                ids.append(499)
        expected = []
        for _ in range(3):
            logits = oracle.language.logits(ids + expected, injected, blocks)
            expected.append(int(np.argmax(logits[-1])))
        for chunk in (3, 7, len(ids)):
            assert greedy_video(model, ids, features, pixels, chunk, 3, set()) == expected
        assert greedy_video(model, ids, features, pixels, 3, 24, {expected[0]}) == expected[:1]
        with pytest.raises(ValueError, match="slots"):
            greedy_video(model, ids, features[:, :-1], pixels, 3, 3, set())
