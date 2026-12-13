"""Correctness evidence: the Qwen3.5, Qwen3-VL and Qwen2.5-VL oracles against Transformers and MLX-VLM.

``Qwen35VisionReference`` is pinned to two independent implementations:
Transformers' ``Qwen2VLImageProcessorPil`` (the NumPy backend) for the resize rule and the patch
layout, and MLX-VLM's ``qwen3_5`` / ``qwen3_5_moe`` models for the vision
tower, the merger, the M-RoPE positions and the full model's logits, and MLX-VLM's
``qwen3_vl`` / ``qwen3_vl_moe`` for deepstack and the Qwen 3 text models.
``Qwen25VLReference`` is pinned to MLX-VLM's ``qwen2_5_vl`` (the window order,
the tower, the positions and the logits) and to Transformers' processor and
``Qwen2_5_VLConfig``, and ``Qwen2VLReference`` to MLX-VLM's ``qwen2_vl`` and
``Qwen2VLConfig``. They need
``mlx``, ``mlx_vlm`` and ``transformers``: hosted macOS CI runs them on its
virtual GPU, and ``mlx[cpu]`` runs them on Linux.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from lokahi.fixtures import TinyQwen35VisionSpec, write_tiny_qwen35_vision
from lokahi.fixtures.qwen35_vision_tiny import VISION_TEXT
from lokahi.oracles import Qwen35VisionReference
from lokahi.oracles.qwen3_5_vision import patchify, rope_positions

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mlx", "mlx_vlm", "transformers")),
    reason="mlx, mlx_vlm and transformers are required",
)

SHAPES = [(32, 48), (48, 32), (64, 64)]
SPECS = [
    replace(VISION_TEXT, seed=0),
    replace(VISION_TEXT, model_type="qwen3_5_moe", seed=0),
    replace(VISION_TEXT, mlx=False, seed=1),
    replace(VISION_TEXT, model_type="qwen3_5_moe", mlx=False, seed=1),
]


@pytest.mark.parametrize("backend", os.environ.get("LOKAHI_TEST_BACKENDS", "cpu").split(","))
def test_native_glm_ocr_text_matches_mlx_vlm(native_cli, tmp_path, backend):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm.models.glm_ocr.config import TextConfig
    from mlx_vlm.models.glm_ocr.language import LanguageModel

    text = dict(model_type="glm_ocr_text", vocab_size=128, hidden_size=256, head_dim=128,
                intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                eos_token_id=[126, 127], pad_token_id=126, rms_norm_eps=1e-5,
                rope_parameters=dict(rope_type="default", mrope_section=[16, 24, 24],
                                     partial_rotary_factor=1.0, rope_theta=10000))
    quantization = dict(group_size=64, bits=4, mode="affine")
    config = {"model_type": "glm_ocr", "text_config": text, "quantization": quantization}
    (tmp_path / "config.json").write_text(json.dumps(config))
    tokens = [2, 5, 9, 33, 100, 7, 7, 3, 11]

    # Run both engines with the same packed weights. Unequal norm weights
    # and nonzero positions distinguish the four norms and the rotary layout.
    with mx.stream(mx.cpu):
        reference = LanguageModel(TextConfig(**text))
        rng = np.random.default_rng(913)
        weights = []
        for name, value in tree_flatten(reference.parameters()):
            values = rng.normal(0, 0.08, size=value.shape).astype(np.float32)
            if value.ndim == 1:
                values += 1
            weights.append((name, mx.array(values, dtype=mx.bfloat16)))
        reference.load_weights(weights, strict=True)
        nn.quantize(reference, **quantization)
        mx.save_safetensors(str(tmp_path / "model.safetensors"),
                            {f"language_model.{name}": value
                             for name, value in tree_flatten(reference.parameters())})
        reference.update(_float32(reference.parameters()))
        positions = mx.broadcast_to(mx.arange(len(tokens)), (3, 1, len(tokens)))
        expected = np.array(reference(mx.array([tokens]), position_ids=positions).logits[0, 3:])

    result = tmp_path / "logits.f32"
    stdout = subprocess.check_output([
        str(native_cli), "logits", "--model", str(tmp_path), "--backend", backend,
        "--tokens", ",".join(map(str, tokens)), "--prefill", "4", "--out", str(result),
    ], text=True)
    got = np.fromfile(result, np.float32).reshape(json.loads(stdout)["rows"], -1)
    tolerance = 2e-4 if backend == "cpu" else 2e-2
    np.testing.assert_allclose(got, expected, rtol=0, atol=tolerance * np.abs(expected).max())
    np.testing.assert_array_equal(got.argmax(axis=1), expected.argmax(axis=1))


@pytest.mark.parametrize("height,width", [(16, 24), (32, 40)], ids=["small-grid", "partial-attention-tile"])
def test_native_glm_ocr_image_matches_mlx_vlm(native_cli, tmp_path, height, width):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm.models.glm_ocr.config import ModelConfig, TextConfig, VisionConfig
    from mlx_vlm.models.glm_ocr.language import LanguageModel
    from mlx_vlm.models.glm_ocr.vision import VisionModel

    text = dict(model_type="glm_ocr_text", vocab_size=128, hidden_size=32, head_dim=16,
                intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                rope_parameters=dict(rope_type="default", mrope_section=[2, 3, 3]))
    tower = dict(model_type="glm_ocr_vision", hidden_size=32, out_hidden_size=32, depth=2, num_heads=4,
                 intermediate_size=160, patch_size=4, temporal_patch_size=2, spatial_merge_size=2)
    config = dict(model_type="glm_ocr", image_token_id=122, text_config=text, vision_config=tower)
    (tmp_path / "config.json").write_text(json.dumps(config))
    mean, stddev = [0.25, 0.4, 0.55], [0.2, 0.3, 0.4]
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "size": {"shortest_edge": 128, "longest_edge": 4096}, "image_std": stddev,
    }))
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": {"image_mean": mean}}))
    rng = np.random.default_rng(894)
    image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    ppm = tmp_path / "image.ppm"
    ppm.write_bytes(f"P6\n{width} {height}\n255\n".encode() + image.tobytes())
    frames = (image.astype(np.float32) / 255 - np.array(mean, np.float32)) / np.array(stddev, np.float32)
    patch_size = tower["patch_size"]
    merge = tower["spatial_merge_size"]
    grid_height, grid_width = height // patch_size, width // patch_size
    patch_count = grid_height * grid_width
    # MLX reads merged groups in row order, with the RGB channels first in each patch.
    patches = frames.reshape(
        grid_height // merge, merge, patch_size, grid_width // merge, merge, patch_size, 3,
    ).transpose(0, 3, 1, 4, 6, 2, 5).reshape(patch_count, 3, 1, patch_size, patch_size)
    patches = np.repeat(patches, tower["temporal_patch_size"], axis=2).reshape(patch_count, -1)
    image_tokens = patch_count // (merge * merge)
    tokens = [2, 5] + [122] * image_tokens + [11, 3]

    with mx.stream(mx.cpu):
        vision_config = VisionConfig(**tower)
        text_config = TextConfig(**text)
        vision = VisionModel(vision_config)
        language = LanguageModel(text_config, ModelConfig(text_config=text_config, vision_config=vision_config,
                                                          image_token_id=122))
        weights = {}
        for prefix, module in (("vision_tower", vision), ("language_model", language)):
            values = []
            for name, value in tree_flatten(module.parameters()):
                array = rng.normal(0, 0.08, size=value.shape).astype(np.float32)
                if value.ndim == 1 and name.endswith("weight"):
                    array += 1
                tensor = mx.array(array)
                values.append((name, tensor))
                weights[f"{prefix}.{name}"] = tensor
            module.load_weights(values, strict=True)
        mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
        grid = mx.array([[1, grid_height, grid_width]])
        features = vision(mx.array(patches), grid)
        expected_features = np.array(features)
        ids = mx.array([tokens])
        embeddings = language.model.embed_tokens(ids)
        embeddings = mx.concatenate((embeddings[:, :2], features[None], embeddings[:, 2 + image_tokens:]), axis=1)
        positions, _ = language.get_rope_index(ids, image_grid_thw=grid)
        expected = np.array(language(ids, inputs_embeds=embeddings, position_ids=positions).logits[0, -2:])

    flags = ["--model", str(tmp_path), "--backend", "cpu", "--images", str(ppm)]
    geometry = subprocess.check_output([str(native_cli), "image-geometry", "--model", str(tmp_path),
                                        "--width", "5", "--height", "7"], text=True)
    assert json.loads(geometry) == {"width": 8, "height": 8, "tokens": 1, "image_token_id": 122}
    image_result = tmp_path / "features.f32"
    subprocess.run([str(native_cli), "image-features", *flags, "--out", str(image_result)],
                   check=True, capture_output=True)
    got_features = np.fromfile(image_result, np.float32).reshape(expected_features.shape)
    np.testing.assert_allclose(got_features, expected_features, rtol=0, atol=3e-4 * np.abs(expected_features).max())

    result = tmp_path / "logits.f32"
    subprocess.run([str(native_cli), "logits", *flags, "--tokens", ",".join(map(str, tokens)),
                    "--prefill", str(len(tokens) - 1), "--out", str(result)], check=True, capture_output=True)
    got = np.fromfile(result, np.float32).reshape(expected.shape)
    np.testing.assert_allclose(got, expected, rtol=0, atol=3e-4 * np.abs(expected).max())
    np.testing.assert_array_equal(got.argmax(axis=1), expected.argmax(axis=1))


def _image(shape, seed):
    return np.random.default_rng(seed).integers(0, 256, shape + (3,), dtype=np.uint8)


def _float32(tree):
    import mlx.core as mx
    from mlx.utils import tree_map

    return tree_map(lambda value: value.astype(mx.float32) if value.dtype == mx.bfloat16 else value, tree)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    directory = write_tiny_qwen35_vision(tmp_path_factory.mktemp("qwen35-vlm") / "model")
    return directory, Qwen35VisionReference.load(directory)


def test_target_size_matches_transformers_smart_resize(reference):
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize

    cfg = reference[1].config
    # Sides that round half to even (16 / 32 = 0.5, 48 / 32 = 1.5), areas below
    # min_pixels and above max_pixels, and a side that shrinks below a patch.
    for height, width in [(16, 48), (48, 80), (33, 47), (7, 300), (500, 21), (128, 128), (32, 32), (90, 95),
                          (40, 48), (660, 20), (4000, 20)]:
        expected = smart_resize(height, width, factor=cfg.factor, min_pixels=cfg.min_pixels,
                                max_pixels=cfg.max_pixels)
        assert cfg.target_size(height, width) == tuple(expected), (height, width)


@pytest.mark.parametrize("shape", SHAPES)
def test_patchify_matches_transformers_processor(reference, shape):
    from transformers import Qwen2VLImageProcessorPil

    cfg = reference[1].config
    processor = Qwen2VLImageProcessorPil(
        patch_size=cfg.patch_size, temporal_patch_size=cfg.temporal_patch_size, merge_size=cfg.spatial_merge_size,
        min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels, image_mean=[0.5] * 3, image_std=[0.5] * 3,
    )
    image = _image(shape, 1)
    out = processor(images=[image], do_resize=False, return_tensors="np")
    np.testing.assert_allclose(out["pixel_values"], patchify(image, cfg), rtol=0, atol=1e-6)
    assert out["image_grid_thw"].tolist() == [[1, *cfg.grid(*shape)]]


@pytest.mark.parametrize("shape", SHAPES)
def test_vision_tower_matches_mlx_vlm(reference, shape):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import VisionConfig, VisionModel

    directory, oracle = reference
    model = VisionModel(VisionConfig.from_dict(json.loads((directory / "config.json").read_text())["vision_config"]))
    prefix = "vision_tower."
    weights = mx.load(str(directory / "model.safetensors"))
    model.load_weights([(name[len(prefix):], value) for name, value in weights.items() if name.startswith(prefix)],
                       strict=True)
    model.update(_float32(model.parameters()))
    image = _image(shape, 1)
    features, _ = model(mx.array(patchify(image, oracle.config)), mx.array([[1, *oracle.config.grid(*shape)]]))
    expected = oracle.encode(image)
    np.testing.assert_allclose(np.array(features.astype(mx.float32)), expected, rtol=0,
                               atol=1e-5 * np.abs(expected).max())


@pytest.mark.parametrize("text", SPECS, ids=lambda s: f"{s.model_type}-{'mlx' if s.mlx else 'hf'}")
def test_oracle_matches_mlx_vlm_with_an_image(tmp_path, text):
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    directory = write_tiny_qwen35_vision(tmp_path / "model", TinyQwen35VisionSpec(text=text))
    if not text.mlx:
        # As in test_mlx_crosscheck: MLX's sanitize adds the zero-centered
        # norms' 1 in BF16, so the Transformers layout runs on float32 copies.
        path = str(directory / "model.safetensors")
        weights = {name: value.astype(mx.float32) if value.dtype == mx.bfloat16 else value
                   for name, value in mx.load(path).items()}
        mx.save_safetensors(path, weights, metadata={"format": "pt"})
    oracle = Qwen35VisionReference.load(directory)
    cfg = oracle.config
    image = _image((32, 48), 2)
    rows, cols = oracle.merged_grid(image)
    prompt = [2, 5, cfg.vision_start_token_id] + [cfg.image_token_id] * (rows * cols) + [cfg.vision_end_token_id,
                                                                                        7, 9, 11, 13, 17]
    model = load_model(directory)
    model.update(_float32(model.parameters()))
    grid = mx.array([[1, *cfg.grid(*image.shape[:2])]])
    # One image only: MLX-VLM 0.4.4's get_rope_index sums the indices of
    # every vision_start token, so it places a second image's positions
    # differently from Transformers, which the oracle follows.
    out = model(mx.array([prompt]), pixel_values=mx.array(patchify(image, cfg)), image_grid_thw=grid)
    logits = np.array((out.logits if hasattr(out, "logits") else out)[0].astype(mx.float32))
    expected = oracle.logits(prompt, [image])
    np.testing.assert_allclose(logits, expected, rtol=0, atol=2e-3 * np.abs(expected).max())
    np.testing.assert_array_equal(logits.argmax(axis=1), expected.argmax(axis=1))

    positions, delta = model.language_model.get_rope_index(mx.array([prompt]), grid)
    ours, our_delta = rope_positions(prompt, [(rows, cols)], cfg.image_token_id)
    np.testing.assert_array_equal(np.array(positions)[:, 0, :], ours)
    assert int(np.array(delta).reshape(-1)[0]) == our_delta


def test_qwen35_full_video_matches_mlx_vlm(tmp_path):
    import mlx.core as mx
    from benchmarks.mlx_video_tower import BatchedVideoTower
    from mlx_vlm.utils import load_model
    from mlx_vlm.models.qwen3_vl import processing_qwen3_vl as processing

    if not hasattr(processing, "Qwen3VLVideoProcessor"):
        pytest.skip("this MLX-VLM version lacks the Qwen3-VL video processor")
    spec = TinyQwen35VisionSpec(video_token_id=501)
    directory = write_tiny_qwen35_vision(tmp_path / "model", spec)
    oracle = Qwen35VisionReference.load(directory)
    model = load_model(directory)
    model.update(_float32(model.parameters()))
    frames = np.stack([_image((32, 64), i) for i in range(3)])
    processor = processing.Qwen3VLVideoProcessor(patch_size=spec.patch_size, merge_size=spec.spatial_merge_size,
                                                 temporal_patch_size=2, min_pixels=1, max_pixels=4 * frames[0].size)
    clip = processor(videos=[frames])
    grid = mx.array(clip["video_grid_thw"])
    pixels = mx.array(clip["pixel_values_videos"])
    assert grid.tolist() == [[2, *oracle.config.grid(*frames[0].shape[:2])]]
    features = np.concatenate([oracle.encode_frame_pair(frames[0], frames[1])[0],
                               oracle.encode_frame_pair(frames[2], frames[2])[0]])
    for tower in (model.vision_tower, BatchedVideoTower(model.vision_tower, 1)):
        got, layers = tower(pixels, grid)
        assert not layers
        np.testing.assert_allclose(np.array(got), features, rtol=0, atol=1e-5 * np.max(abs(features)))

    rows, cols = oracle.merged_grid(frames[0])
    video = spec.video_token_id
    block = [spec.vision_start_token_id, *([video] * (rows * cols)), spec.vision_end_token_id]
    prompt = [2, 41, *block, 7, 42, *block, 3, 11]
    ids = mx.array([prompt])
    positions, delta = rope_positions(prompt, [(rows, cols)] * 2, video)
    mlx_pos, mlx_delta = model.language_model.get_rope_index(ids, video_grid_thw=grid)
    np.testing.assert_array_equal(np.array(mlx_pos)[:, 0, :], positions)
    assert int(mlx_delta.item()) == delta
    injected = dict(zip([i for i, token in enumerate(prompt) if token == video], features, strict=True))
    expected = oracle.language.logits(prompt, injected, positions)
    result = model(ids, pixel_values_videos=pixels, video_grid_thw=grid)
    logits = np.array(result.logits[0].astype(mx.float32))
    np.testing.assert_allclose(logits, expected, rtol=0, atol=2e-3 * np.max(abs(expected)))
    np.testing.assert_array_equal(logits.argmax(axis=1), expected.argmax(axis=1))


# ---------------------------------------------------------------------------
# Qwen3-VL: Qwen3.5's tower with deepstack, in front of Qwen 3 or Qwen 3 MoE.
#
# MLX-VLM 0.4.4 runs the pieces correctly but drops deepstack when they are
# chained: get_input_embeddings keeps the return value of mx.eval (None)
# as the deepstack features, and Qwen3-VL-MoE's _deepstack_process returns
# the unmodified hidden states. Its Qwen3-VL-MoE tower also swaps the two
# GELUs (Transformers uses tanh GELU in the blocks and exact GELU in the
# mergers, for both models). So the dense model is checked piece by piece
# with deepstack passed in, and the MoE text model on the oracle's features.
# ---------------------------------------------------------------------------

def _qwen3_vl(tmp_path, spec):
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    from lokahi.fixtures import write_tiny_qwen3_vl
    from lokahi.oracles import Qwen3VLReference

    directory = write_tiny_qwen3_vl(tmp_path / "model", spec)
    if not spec.mlx:  # float32 copies, as above
        path = str(directory / "model.safetensors")
        weights = {name: value.astype(mx.float32) if value.dtype == mx.bfloat16 else value
                   for name, value in mx.load(path).items()}
        mx.save_safetensors(path, weights, metadata={"format": "pt"})
    oracle = Qwen3VLReference.load(directory)
    model = load_model(directory)
    model.update(_float32(model.parameters()))
    image = _image((32, 64), 2)
    rows, cols = oracle.merged_grid(image)
    cfg = oracle.config
    prompt = [2, 5, cfg.vision_start_token_id] + [cfg.image_token_id] * (rows * cols) + [cfg.vision_end_token_id,
                                                                                        7, 9, 11, 13, 17]
    return oracle, model, image, prompt, mx.array([[1, *cfg.grid(*image.shape[:2])]])


def _language_logits(model, prompt, grid, features, deepstack, image_token_id):
    import mlx.core as mx

    ids = mx.array([prompt])
    language = model.language_model
    language._position_ids = language._rope_deltas = None
    embeds = language.model.embed_tokens(ids)
    embeds, mask = model.merge_input_ids_with_image_features(features, embeds, ids, image_token_id, -1)
    out = language(ids, inputs_embeds=embeds, visual_pos_masks=mask[..., 0], deepstack_visual_embeds=deepstack,
                   image_grid_thw=grid)
    return np.array((out.logits if hasattr(out, "logits") else out)[0].astype(mx.float32))


@pytest.mark.parametrize("mlx_layout", [True, False], ids=["mlx", "hf"])
def test_qwen3_vl_matches_mlx_vlm(tmp_path, mlx_layout):
    import mlx.core as mx

    from lokahi.fixtures import TinyQwen3VLSpec

    oracle, model, image, prompt, grid = _qwen3_vl(tmp_path, TinyQwen3VLSpec(mlx=mlx_layout))
    features, deepstack = model.vision_tower(mx.array(patchify(image, oracle.config)), grid)
    expected, expected_deepstack = oracle.encode_all(image)
    assert len(deepstack) == len(expected_deepstack) == 2
    for got, want in zip([features, *deepstack], [expected, *expected_deepstack]):
        np.testing.assert_allclose(np.array(got), want, rtol=0, atol=1e-5 * np.abs(want).max())

    logits = _language_logits(model, prompt, grid, features, deepstack, oracle.config.image_token_id)
    expected = oracle.logits(prompt, [image])
    np.testing.assert_allclose(logits, expected, rtol=0, atol=2e-3 * np.abs(expected).max())
    np.testing.assert_array_equal(logits.argmax(axis=1), expected.argmax(axis=1))
    positions, delta = model.language_model.get_rope_index(mx.array([prompt]), grid)
    rows, cols = oracle.merged_grid(image)
    ours, our_delta = rope_positions(prompt, [(rows, cols)], oracle.config.image_token_id)
    np.testing.assert_array_equal(np.array(positions)[:, 0, :], ours)
    assert int(np.array(delta).reshape(-1)[0]) == our_delta


def test_qwen3_vl_frame_pairs_match_full_mlx_clip(tmp_path):
    import mlx.core as mx

    from benchmarks.mlx_video_tower import BatchedVideoTower
    from lokahi.fixtures import TinyQwen3VLSpec

    processing = pytest.importorskip("mlx_vlm.models.qwen3_vl.processing_qwen3_vl")
    if not hasattr(processing, "Qwen3VLVideoProcessor"):
        pytest.skip("this MLX-VLM version lacks the Qwen3-VL video processor")
    oracle, model, image, _, _ = _qwen3_vl(tmp_path, TinyQwen3VLSpec())
    cfg = oracle.config
    frames = np.stack([image, *[_image(image.shape[:2], seed) for seed in range(3, 7)]])
    processor = processing.Qwen3VLVideoProcessor(patch_size=cfg.patch_size, merge_size=cfg.spatial_merge_size,
                                                 temporal_patch_size=2, min_pixels=1, max_pixels=4 * image.size)
    clip = processor(videos=[frames])
    assert clip["video_grid_thw"].tolist() == [[3, *cfg.grid(*image.shape[:2])]]
    pixels, grid = mx.array(clip["pixel_values_videos"]), mx.array(clip["video_grid_thw"])
    pairs = []
    for first in range(0, len(frames), 2):
        features, layers = oracle.encode_frame_pair(frames[first], frames[min(first + 1, len(frames) - 1)])
        pairs.append([features, *layers])
    expected = [np.concatenate(layer) for layer in zip(*pairs, strict=True)]
    for tower in (model.vision_tower, BatchedVideoTower(model.vision_tower, 1), BatchedVideoTower(model.vision_tower, 2)):
        features, layers = tower(pixels, grid)
        for result, reference in zip([features, *layers], expected, strict=True):
            np.testing.assert_allclose(np.array(result), reference, rtol=0, atol=1e-5 * np.abs(reference).max())


def test_qwen3_vl_moe_text_model_matches_mlx_vlm(tmp_path):
    import mlx.core as mx

    from lokahi.fixtures import TinyQwen3VLSpec
    from lokahi.fixtures.qwen3_vl_tiny import VL_MOE_TEXT

    oracle, model, image, prompt, grid = _qwen3_vl(tmp_path, TinyQwen3VLSpec(text=VL_MOE_TEXT))
    features, _ = oracle.encode_all(image)
    logits = _language_logits(model, prompt, grid, mx.array(features), None, oracle.config.image_token_id)
    injected, positions, _, _ = oracle._inputs(prompt, [image])
    expected = oracle.language.logits(prompt, injected, positions)
    np.testing.assert_allclose(logits, expected, rtol=0, atol=2e-3 * np.abs(expected).max())
    np.testing.assert_array_equal(logits.argmax(axis=1), expected.argmax(axis=1))


# ---------------------------------------------------------------------------
# Qwen2.5-VL: a window-attention tower in front of Qwen 2 with chunked M-RoPE.
# MLX-VLM 0.4.4 cannot read Transformers 5's text_config (its from_dict
# copies the top-level fields over it), so that layout is pinned to
# Transformers' own re-save of the flat config instead.
# ---------------------------------------------------------------------------

def _qwen2_5_vl(directory, layout="mlx", family="qwen2_5_vl"):
    import mlx.core as mx

    from lokahi.fixtures import write_tiny_qwen2_5_vl
    from lokahi.oracles import Qwen2VLReference, Qwen25VLReference
    from test_qwen2_5_vl import QWEN2_SPEC, SPEC

    spec = replace(QWEN2_SPEC if family == "qwen2_vl" else SPEC, layout=layout)
    directory = write_tiny_qwen2_5_vl(directory, spec)
    if layout != "mlx":  # float32 copies, as above
        path = str(directory / "model.safetensors")
        weights = {name: value.astype(mx.float32) if value.dtype == mx.bfloat16 else value
                   for name, value in mx.load(path).items()}
        mx.save_safetensors(path, weights, metadata={"format": "pt"})
    return directory, (Qwen2VLReference if family == "qwen2_vl" else Qwen25VLReference).load(directory)


def test_qwen2_5_vl_target_size_matches_transformers_smart_resize():
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize

    from lokahi.oracles import Qwen25VisionConfig
    from test_qwen2_5_vl import CONFIG_3B, PREPROCESSOR_3B

    cfg = Qwen25VisionConfig.from_dict(CONFIG_3B, PREPROCESSOR_3B)  # factor 28, published pixel bounds
    for height, width in [(14, 42), (42, 70), (33, 47), (7, 300), (500, 21), (1080, 1920), (4000, 3000),
                          (28, 28), (56, 5000), (3000, 20)]:
        expected = smart_resize(height, width, factor=cfg.factor, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels)
        assert cfg.target_size(height, width) == tuple(expected), (height, width)


@pytest.mark.parametrize("shape", [(48, 80), (64, 32)])
def test_qwen2_5_vl_patchify_matches_transformers_processor(tmp_path, shape):
    from transformers import Qwen2VLImageProcessorPil

    _, oracle = _qwen2_5_vl(tmp_path / "model")
    cfg = oracle.config
    processor = Qwen2VLImageProcessorPil(  # CLIP's mean and std, the processor's defaults
        patch_size=cfg.patch_size, temporal_patch_size=cfg.temporal_patch_size, merge_size=cfg.spatial_merge_size,
        min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels,
    )
    image = _image(shape, 1)
    out = processor(images=[image], do_resize=False, return_tensors="np")
    np.testing.assert_allclose(out["pixel_values"], patchify(image, cfg), rtol=0, atol=1e-5)


def test_qwen2_5_vl_window_index_matches_mlx_vlm(tmp_path):
    import mlx.core as mx
    from mlx_vlm.models.qwen2_5_vl import VisionConfig, VisionModel

    from lokahi.oracles.qwen2_5_vl import window_index

    directory, oracle = _qwen2_5_vl(tmp_path / "model")
    model = VisionModel(VisionConfig.from_dict(json.loads((directory / "config.json").read_text())["vision_config"]))
    for rows, cols in [(3, 5), (4, 2), (2, 2), (1, 7), (5, 5), (6, 3)]:
        grid = mx.array([[1, rows * 2, cols * 2]])
        index, cu = model.get_window_index(grid)
        order, lengths = window_index(rows, cols, oracle.config.window)
        assert np.array(index).tolist() == order.tolist(), (rows, cols)
        bounds = sorted(set(np.array(cu).tolist()))
        assert np.diff(bounds).tolist() == [length * 4 for length in lengths], (rows, cols)


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen2_vl"])
@pytest.mark.parametrize("shape", [(48, 80), (64, 32), (64, 64), (32, 96), (80, 48)])
def test_qwen2_5_vl_tower_matches_mlx_vlm(tmp_path, shape, family):
    import importlib

    import mlx.core as mx

    vision = importlib.import_module(f"mlx_vlm.models.{family}")
    VisionConfig, VisionModel = vision.VisionConfig, vision.VisionModel
    directory, oracle = _qwen2_5_vl(tmp_path / "model", family=family)
    model = VisionModel(VisionConfig.from_dict(json.loads((directory / "config.json").read_text())["vision_config"]))
    prefix = "vision_tower."
    weights = mx.load(str(directory / "model.safetensors"))
    model.load_weights([(name[len(prefix):], value) for name, value in weights.items() if name.startswith(prefix)],
                       strict=True)
    model.update(_float32(model.parameters()))
    image = _image(shape, 1)
    features = model(mx.array(patchify(image, oracle.config)), mx.array([[1, *oracle.config.grid(*shape)]]))
    expected = oracle.encode(image)
    np.testing.assert_allclose(np.array(features), expected, rtol=0, atol=1e-5 * np.abs(expected).max())


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen2_vl"])
@pytest.mark.parametrize("layout", ["mlx", "hf"])
def test_qwen2_5_vl_matches_mlx_vlm_with_an_image(tmp_path, layout, family):
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    directory, oracle = _qwen2_5_vl(tmp_path / "model", layout, family)
    cfg = oracle.config
    image = _image((48, 80), 2)
    rows, cols = oracle.merged_grid(image)
    prompt = [2, 5, cfg.vision_start_token_id] + [cfg.image_token_id] * (rows * cols) + [cfg.vision_end_token_id,
                                                                                        7, 9, 11, 13, 17]
    model = load_model(directory)
    model.update(_float32(model.parameters()))
    grid = mx.array([[1, *cfg.grid(*image.shape[:2])]])
    # One image only: MLX-VLM 0.4.4's get_rope_index sums the indices of
    # every vision_start token here too.
    out = model(mx.array([prompt]), pixel_values=mx.array(patchify(image, cfg)), image_grid_thw=grid)
    logits = np.array((out.logits if hasattr(out, "logits") else out)[0].astype(mx.float32))
    expected = oracle.logits(prompt, [image])
    np.testing.assert_allclose(logits, expected, rtol=0, atol=2e-3 * np.abs(expected).max())
    np.testing.assert_array_equal(logits.argmax(axis=1), expected.argmax(axis=1))

    positions, delta = model.language_model.get_rope_index(mx.array([prompt]), grid)
    ours, our_delta = rope_positions(prompt, [(rows, cols)], cfg.image_token_id)
    np.testing.assert_array_equal(np.array(positions)[:, 0, :], ours)
    assert int(np.array(delta).reshape(-1)[0]) == our_delta


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen2_vl"])
def test_qwen2_5_vl_transformers_5_layout_is_what_transformers_saves(tmp_path, family):
    from transformers import Qwen2_5_VLConfig, Qwen2VLConfig

    from lokahi.fixtures import write_tiny_qwen2_5_vl
    from test_qwen2_5_vl import QWEN2_SPEC, SPEC

    spec = QWEN2_SPEC if family == "qwen2_vl" else SPEC
    flat = json.loads((write_tiny_qwen2_5_vl(tmp_path / "hf", replace(spec, layout="hf")) / "config.json").read_text())
    nested = json.loads((write_tiny_qwen2_5_vl(tmp_path / "hf5", replace(spec, layout="hf5")) / "config.json")
                        .read_text())
    saved = (Qwen2VLConfig if family == "qwen2_vl" else Qwen2_5_VLConfig).from_dict(flat).to_diff_dict()
    for key in ("model_type", "image_token_id", "vision_start_token_id", "vision_end_token_id", "tie_word_embeddings"):
        assert nested[key] == saved[key], key
    for key in ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "rms_norm_eps", "vocab_size", "rope_parameters", "use_sliding_window",
                "layer_types", "hidden_act"):
        assert nested["text_config"][key] == saved["text_config"][key], key
    vision_keys = (("embed_dim", "mlp_ratio") if family == "qwen2_vl" else
                   ("intermediate_size", "window_size", "out_hidden_size", "fullatt_block_indexes"))
    for key in ("model_type", "depth", "hidden_size", "num_heads", "in_channels", "patch_size", "spatial_merge_size",
                "temporal_patch_size", "rope_parameters", "hidden_act", *vision_keys):
        assert nested["vision_config"][key] == saved["vision_config"][key], key


@pytest.mark.parametrize("backend", os.environ.get("LOKAHI_TEST_BACKENDS", "cpu").split(","))
@pytest.mark.parametrize("variant", ["ministral3", "mistral-small-3.2"])
@pytest.mark.parametrize("kv_cache", ["auto", "paged-f16"])
def test_native_mistral3_and_ministral3_match_mlx_lm(native_cli, tmp_path, backend, variant, kv_cache):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models import mistral3

    if variant == "ministral3":
        text = dict(
            model_type="ministral3",
            vocab_size=128,
            hidden_size=256,
            head_dim=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            max_position_embeddings=262144,
            tie_word_embeddings=True,
            layer_types=["full_attention", "sliding_attention"],
            sliding_window=3,
            rope_parameters=dict(
                rope_theta=100000000.0,
                rope_type="yarn",
                factor=8.0,
                original_max_position_embeddings=4,
                beta_fast=32.0,
                beta_slow=1.0,
                mscale=1.0,
                mscale_all_dim=1.0,
                llama_4_scaling_beta=0.25,
            ),
        )
    else:
        text = dict(
            model_type="mistral",
            vocab_size=128,
            hidden_size=256,
            head_dim=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            rope_theta=1000000000.0,
            tie_word_embeddings=False,
        )
    quantization = dict(group_size=64, bits=4, mode="affine")
    config = {"model_type": "mistral3", "text_config": text, "eos_token_id": 2, "quantization": quantization}
    (tmp_path / "config.json").write_text(json.dumps(config))
    tokens = [2, 5, 9, 33, 100, 7, 13, 3, 11, 19]

    with mx.stream(mx.cpu):
        reference = mistral3.Model(mistral3.ModelArgs.from_dict({"model_type": "mistral3", "text_config": dict(text)}))
        rng = np.random.default_rng(1774 if variant == "ministral3" else 1775)
        weights = []
        for name, value in tree_flatten(reference.parameters()):
            values = rng.normal(0, 0.08, size=value.shape).astype(np.float32)
            if value.ndim == 1:
                values += 1.0
            weights.append((name, mx.array(values, dtype=mx.bfloat16)))
        reference.load_weights(weights, strict=True)
        nn.quantize(reference, **quantization)
        mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(reference.parameters())))
        reference.update(_float32(reference.parameters()))
        expected = np.array(reference(mx.array([tokens]))[0, 4:].astype(mx.float32))

    result = tmp_path / "logits.f32"
    stdout = subprocess.check_output([
        str(native_cli), "logits", "--model", str(tmp_path), "--backend", backend, "--kv-cache", kv_cache,
        "--tokens", ",".join(map(str, tokens)), "--prefill", "5", "--out", str(result),
    ], text=True)
    got = np.fromfile(result, np.float32).reshape(json.loads(stdout)["rows"], -1)
    tolerance = 2e-3 if kv_cache == "paged-f16" and backend == "cpu" else (2e-4 if backend == "cpu" else 2e-2)
    np.testing.assert_allclose(got, expected, rtol=0, atol=tolerance * np.abs(expected).max())
    np.testing.assert_array_equal(got.argmax(axis=1), expected.argmax(axis=1))


@pytest.mark.parametrize("backend", os.environ.get("LOKAHI_TEST_BACKENDS", "cpu").split(","))
@pytest.mark.parametrize("kv_cache", ["auto", "paged-f16"])
def test_native_phi3_longrope_matches_mlx_lm(native_cli, tmp_path, backend, kv_cache):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models import phi3

    cfg = dict(
        model_type="phi3",
        vocab_size=128,
        hidden_size=256,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        partial_rotary_factor=0.75,
        original_max_position_embeddings=4096,
        max_position_embeddings=131072,
        tie_word_embeddings=True,
        eos_token_id=[126, 127],
        rope_scaling=dict(
            type="longrope",
            long_factor=[round(1.0 + 0.15 * i, 4) for i in range(24)],
            short_factor=[1.0] * 24,
        ),
    )
    quantization = dict(group_size=64, bits=4, mode="affine")
    (tmp_path / "config.json").write_text(json.dumps({**cfg, "quantization": quantization}))
    tokens = [2, 5, 9, 33, 100, 7, 13, 3, 11]

    with mx.stream(mx.cpu):
        reference = phi3.Model(phi3.ModelArgs.from_dict(cfg))
        rng = np.random.default_rng(4096)
        weights = []
        for name, value in tree_flatten(reference.parameters()):
            values = rng.normal(0, 0.08, size=value.shape).astype(np.float32)
            if value.ndim == 1:
                values += 1.0
            weights.append((name, mx.array(values, dtype=mx.bfloat16)))
        reference.load_weights(weights, strict=True)
        nn.quantize(reference, **quantization)
        mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(reference.parameters())))
        reference.update(_float32(reference.parameters()))
        expected = np.array(reference(mx.array([tokens]))[0, 3:].astype(mx.float32))

    result = tmp_path / "logits.f32"
    stdout = subprocess.check_output([
        str(native_cli), "logits", "--model", str(tmp_path), "--backend", backend, "--kv-cache", kv_cache,
        "--tokens", ",".join(map(str, tokens)), "--prefill", "4", "--out", str(result),
    ], text=True)
    got = np.fromfile(result, np.float32).reshape(json.loads(stdout)["rows"], -1)
    tolerance = 2e-3 if kv_cache == "paged-f16" and backend == "cpu" else (2e-4 if backend == "cpu" else 2e-2)
    np.testing.assert_allclose(got, expected, rtol=0, atol=tolerance * np.abs(expected).max())
    np.testing.assert_array_equal(got.argmax(axis=1), expected.argmax(axis=1))


@pytest.mark.parametrize("backend", os.environ.get("LOKAHI_TEST_BACKENDS", "cpu").split(","))
@pytest.mark.parametrize("alias,target", [("qwen3_8", "qwen3_5"), ("qwen3_8_moe", "qwen3_5_moe")])
def test_native_qwen3_8_alias_matches_qwen3_5(native_cli, tmp_path, backend, alias, target):
    from lokahi.fixtures import TinyQwen35Spec, write_tiny_qwen35

    spec = TinyQwen35Spec(model_type=target, hidden_size=256, head_dim=64, linear_key_head_dim=64,
                          linear_value_head_dim=64, group_size=64, seed=8)
    ref_dir = write_tiny_qwen35(tmp_path / "ref", spec)
    alias_dir = write_tiny_qwen35(tmp_path / "alias", spec)
    cfg = json.loads((alias_dir / "config.json").read_text())
    cfg["model_type"] = alias
    if "text_config" in cfg:
        cfg["text_config"]["model_type"] = f"{alias}_text"
    (alias_dir / "config.json").write_text(json.dumps(cfg))

    tokens = "2,5,9,33,100,7,3"
    out_ref, out_alias = tmp_path / "ref.f32", tmp_path / "alias.f32"
    subprocess.check_output([str(native_cli), "logits", "--model", str(ref_dir), "--backend", backend,
                             "--tokens", tokens, "--prefill", "4", "--out", str(out_ref)], text=True)
    info = json.loads(subprocess.check_output([str(native_cli), "info", "--model", str(alias_dir),
                                               "--backend", backend], text=True))
    assert info["architecture"] == target
    subprocess.check_output([str(native_cli), "logits", "--model", str(alias_dir), "--backend", backend,
                             "--tokens", tokens, "--prefill", "4", "--out", str(out_alias)], text=True)
    np.testing.assert_array_equal(np.fromfile(out_alias, np.float32), np.fromfile(out_ref, np.float32))


def test_mistral3_and_phi3_fail_closed_on_unsupported_variants(native_cli, tmp_path):
    bad_mistral = tmp_path / "mistral4"
    bad_mistral.mkdir()
    (bad_mistral / "config.json").write_text(json.dumps({
        "model_type": "mistral3",
        "text_config": {"model_type": "mistral4", "vocab_size": 128, "hidden_size": 256,
                        "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4},
    }))
    res = subprocess.run([str(native_cli), "info", "--model", str(bad_mistral)], capture_output=True, text=True)
    assert res.returncode != 0 and "unsupported architecture 'mistral4'" in res.stderr

    bad_phi = tmp_path / "bad_phi"
    bad_phi.mkdir()
    (bad_phi / "config.json").write_text(json.dumps({
        "model_type": "phi3", "vocab_size": 128, "hidden_size": 256, "intermediate_size": 128,
        "num_hidden_layers": 1, "num_attention_heads": 4, "partial_rotary_factor": 0.75,
        "rope_scaling": {"type": "longrope", "long_factor": [1.0, 2.0]},
    }))
    res2 = subprocess.run([str(native_cli), "info", "--model", str(bad_phi)], capture_output=True, text=True)
    assert res2.returncode != 0 and "long_factor must have 24 entries" in res2.stderr
