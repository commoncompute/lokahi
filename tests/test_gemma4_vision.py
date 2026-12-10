"""Gemma 4 vision: the oracle, its fixture guards, and the native engine against it.

Correctness evidence only: generated fixtures, never real weights.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lokahi.fixtures.gemma4_vision_tiny import TEXT, TinyGemma4VisionSpec, image_prompt, write_tiny_gemma4_vision
from lokahi.oracles.gemma4_vision import Gemma4VisionConfig, Gemma4VisionReference, patchify
from lokahi.oracles.turboquant import PagedKvReference

SPEC = TinyGemma4VisionSpec()
# A sliding window (5) shorter than the second image (8 tokens).
NARROW = replace(SPEC, text=replace(TEXT, sliding_window=5, seed=1), seed=201)
# use_bidirectional_attention unset: image tokens attend causally, as in E2B.
CAUSAL = replace(SPEC, text=replace(TEXT, extra={}, seed=2), seed=202)
# E2B's text model: per-layer inputs (image positions look up the pad token),
# KV-shared layers with double-wide MLPs, causal images.
E2B = replace(SPEC, text=replace(TEXT, hidden_size_per_layer_input=32, num_kv_shared_layers=2, use_double_wide_mlp=True,
                                 attention_k_eq_v=False, num_global_key_value_heads=None, extra={}, seed=3),
              standardize=False, seed=203)
# Images of 24x36 and 48x24 pixels: 2x3 and 4x2 pooled tokens.
SIZES = [(24, 36), (48, 24)]
TOKENS = [(h // 12) * (w // 12) for h, w in SIZES]
PROMPT = image_prompt(SPEC, [[2, 5, 9], [33, 100, 7], [11, 90]], TOKENS)

# The vision fields of mlx-community/gemma-4-31b-it-4bit's config.
CONFIG_31B = {
    "image_token_id": 258880, "boi_token_id": 255999, "eoi_token_id": 258882, "vision_soft_tokens_per_image": 280,
    "vision_config": {
        "default_output_length": 280, "head_dim": 72, "hidden_size": 1152, "intermediate_size": 4304,
        "model_type": "gemma4_vision", "num_attention_heads": 16, "num_hidden_layers": 27, "num_key_value_heads": 16,
        "patch_size": 16, "pooling_kernel_size": 3, "position_embedding_size": 10240,
        "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}, "rms_norm_eps": 1e-06,
        "standardize": True, "use_clipped_linears": False,
    },
}


def _images(seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in SIZES]


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    return Gemma4VisionReference.load(write_tiny_gemma4_vision(tmp_path_factory.mktemp("g4v"), SPEC))


def test_config_reads_the_published_31b_fields():
    cfg = Gemma4VisionConfig.from_dict(CONFIG_31B)
    assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.head_dim, cfg.max_patches) == (1152, 27, 72, 2520)
    assert cfg.standardize and cfg.rope_theta == 100.0 and cfg.image_token_id == 258880
    # The processor's aspect-preserving sizes: sides in multiples of 48 within 2520 patches.
    assert cfg.target_size(1000, 700) == (960, 672)
    assert cfg.target_size(768, 768) == (768, 768)
    assert cfg.target_size(10, 1000) == (48, 8016)
    assert cfg.target_size(1, 1000) == (48, 13440)  # a side rounds to zero: one row, capped
    assert cfg.tokens_for(960, 672) == 280
    with pytest.raises(ValueError):
        cfg.tokens_for(960, 670)
    with pytest.raises(ValueError):
        cfg.tokens_for(1008, 672)  # 2646 patches
    assert Gemma4VisionConfig.from_dict({**CONFIG_31B, "vision_config": {**CONFIG_31B["vision_config"],
                                                                        "use_clipped_linears": True}}).use_clipped_linears


def test_patchify_orders_patches_row_major_with_xy_positions():
    rgb = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    patches, positions = patchify(rgb, 4)
    assert patches.shape == (6, 48) and positions.tolist() == [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]]
    # Patch 4 is row 1, column 1; flattened as (row, column, channel).
    np.testing.assert_allclose(patches[4], rgb[4:8, 4:8, :].reshape(-1) / np.float32(255.0), rtol=1e-6)


def test_fixture_images_and_blocks_both_matter(reference):
    images = _images()
    injected, blocks = reference.placement(PROMPT, images)
    assert blocks == [(4, 10), (15, 23)] and [len(range(*b)) for b in blocks] == TOKENS
    with_blocks = reference.logits(PROMPT, images)
    causal = reference.language.logits(PROMPT, injected, ())
    text_only = reference.language.logits(PROMPT)
    scale = np.abs(with_blocks).max()
    assert np.abs(with_blocks - causal).max() > 0.05 * scale
    assert np.abs(with_blocks - text_only).max() > 0.5 * scale
    features = reference.encode(images[0])
    text = reference.language.w["model.embed_tokens"][PROMPT] * np.sqrt(SPEC.text.hidden_size)
    assert 0.3 < features.std() / text.std() < 3.0
    # Greedy continuations vary (an untied head), so they discriminate.
    assert len(set(reference.greedy(PROMPT, images, 10))) > 5


def test_fixture_variants_guard_the_mask_rules(tmp_path):
    narrow = Gemma4VisionReference.load(write_tiny_gemma4_vision(tmp_path / "narrow", NARROW))
    assert max(TOKENS) > NARROW.text.sliding_window  # the window cuts into an image block
    causal = Gemma4VisionReference.load(write_tiny_gemma4_vision(tmp_path / "causal", CAUSAL))
    images = _images()
    injected, blocks = causal.placement(PROMPT, images)
    # Without "vision" bidirectionality the blocks change nothing.
    np.testing.assert_array_equal(causal.language.logits(PROMPT, injected, blocks),
                                  causal.language.logits(PROMPT, injected, ()))
    assert narrow.language.config.bidirectional_vision and not causal.language.config.bidirectional_vision


def test_paged_reference_preserves_model_image_visibility(reference):
    images = _images()
    injected, blocks = reference.placement(PROMPT, images)
    full = reference.language.logits(PROMPT, injected, blocks, kv_f16=True)
    paged = reference.language.logits(PROMPT, injected, blocks, paged_kv=PagedKvReference(0))
    np.testing.assert_allclose(paged, full, atol=2e-4 * np.abs(full).max(), rtol=0)
    np.testing.assert_array_equal(paged.argmax(1), full.argmax(1))


def test_per_layer_inputs_look_up_the_pad_token_at_image_positions(tmp_path):
    # Guards the E2B variant: the pad token's per-layer embedding differs
    # from the image token's, so the substitution moves the logits.
    reference = Gemma4VisionReference.load(write_tiny_gemma4_vision(tmp_path, E2B))
    images = _images()
    injected, blocks = reference.placement(PROMPT, images)
    expected = reference.language.logits(PROMPT, injected, blocks)
    pad = reference.language.config.pad_token_id
    reference.language.config = replace(reference.language.config, pad_token_id=E2B.image_token_id)
    unchanged = reference.language.logits(PROMPT, injected, blocks)  # image tokens look themselves up
    assert pad == 0 and np.abs(expected - unchanged).max() > 0.01 * np.abs(expected).max()


def test_placement_rejects_mismatched_images(reference):
    images = _images()
    with pytest.raises(ValueError, match="image token count"):
        reference.placement(PROMPT, images[:1])
    with pytest.raises(ValueError, match="not an accepted"):
        reference.encode(np.zeros((20, 36, 3), dtype=np.uint8))


# ---------------------------------------------------------------------------
# The native engine against the oracle.
# ---------------------------------------------------------------------------

def _backends() -> list[str]:
    requested = os.environ.get("LOKAHI_TEST_BACKENDS", "cpu")
    return [name.strip() for name in requested.split(",") if name.strip()]


def _run(cli: Path, *args: str) -> dict:
    result = subprocess.run([str(cli), *args], check=True, capture_output=True, text=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


def _fails(cli: Path, *args: str) -> str:
    result = subprocess.run([str(cli), *args], capture_output=True, text=True)
    assert result.returncode != 0, result.stdout
    return result.stderr


def write_ppm(path: Path, rgb: np.ndarray) -> Path:
    height, width = rgb.shape[:2]
    path.write_bytes(f"P6\n# lokahi test image\n{width} {height}\n255\n".encode() + np.ascontiguousarray(rgb).tobytes())
    return path


def _image_files(directory: Path, images: list[np.ndarray]) -> str:
    return ",".join(str(write_ppm(directory / f"image{i}.ppm", image)) for i, image in enumerate(images))


VARIANTS = {"g4v": SPEC, "g4v-narrow-window": NARROW, "g4v-causal-images": CAUSAL, "g4v-e2b-per-layer": E2B,
            "g4v-clipped-e2b": replace(E2B, use_clipped_linears=True)}


@pytest.fixture(scope="module")
def video_clip(tmp_path_factory):
    directory = write_tiny_gemma4_vision(tmp_path_factory.mktemp("g4-video"), VARIANTS["g4v-clipped-e2b"])
    video_token = 497
    config = directory / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "video_token_id": video_token}))
    processor = directory / "processor_config.json"
    processor.write_text(json.dumps({**json.loads(processor.read_text()), "video_processor": {"max_soft_tokens": 6}}))
    oracle = Gemma4VisionReference.load(directory)
    frames = [np.ascontiguousarray(_images(seed)[0]) for seed in (11, 12, 13)]
    features = [oracle.encode(frame) for frame in frames]
    # All three visual blocks fall on the first compressible page. A text
    # suffix pushes it outside the 32-token FP16 tail before the scored rows.
    prompt = [7] * 4
    injected, blocks = {}, []
    for i, frame in enumerate(features):
        prompt += [20 + i, E2B.boi_token_id]
        start = len(prompt)
        prompt += [video_token] * len(frame)
        blocks.append((start, len(prompt)))
        injected.update(zip(range(start, len(prompt)), frame, strict=True))
        prompt.append(E2B.eoi_token_id)
    prompt += list(range(30, 110))
    return directory, _image_files(directory, frames), oracle, prompt, injected, blocks, features


@pytest.mark.parametrize("backend", _backends())
def test_video_frame_order_and_budget(native_cli, video_clip, backend, tmp_path):
    directory, files, _, _, _, _, features = video_clip
    out = tmp_path / "video.bin"
    args = ("--model", str(directory), "--backend", backend)
    report = _run(native_cli, "video-features", *args, "--video-frames", files, "--out", str(out))
    assert report["tokens"] == [len(frame) for frame in features]
    expected = np.concatenate(features)
    got = np.fromfile(out, dtype=np.float32).reshape(expected.shape)
    np.testing.assert_allclose(got, expected, atol=(1e-5 if backend == "cpu" else 1e-3) * abs(expected).max(), rtol=0)
    assert np.max(np.abs(features[0] - features[-1])) > 0.1 * abs(expected).max()
    large = _image_files(tmp_path, [_images()[1]])
    assert "token budget" in _fails(native_cli, "video-features", *args, "--video-frames", large, "--out", str(out))
    joined = [497] * sum(map(len, features))
    assert "separate placeholder run" in _fails(native_cli, "generate", *args, "--video-frames", files,
                                                "--tokens", ",".join(map(str, joined)))


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize(("cache", "bits"), [("f16", None), ("paged-f16", 0), ("tq3_5", 3), ("tq2_5", 2)])
def test_video_logits_with_cold_frame_blocks(native_cli, video_clip, backend, cache, bits, tmp_path):
    directory, files, oracle, prompt, injected, blocks, _ = video_clip
    tokens = prompt + [44, 45]
    out = tmp_path / "video-logits.bin"
    packed = ["--kv-center-keys", "1", "--kv-fp16-tail", "32"] if bits else []
    report = _run(native_cli, "logits", "--model", str(directory), "--backend", backend, "--video-frames", files,
                  "--tokens", ",".join(map(str, tokens)), "--prefill", str(len(prompt)), "--prefill-chunk", "7",
                  "--kv-cache", cache, *packed, "--out", str(out))
    reference = PagedKvReference(bits, center_keys=bool(bits), fp16_tail=32) if bits is not None else None
    expected = oracle.language.logits(tokens, injected, blocks, paged_kv=reference, kv_f16=True)[len(prompt) - 1:]
    got = np.fromfile(out, dtype=np.float32).reshape(report["rows"], -1)
    np.testing.assert_allclose(got, expected, atol=(2e-2 if bits or backend == "metal" else 2e-4) * abs(expected).max(), rtol=0)
    np.testing.assert_array_equal(got.argmax(axis=1), expected.argmax(axis=1))


@pytest.mark.parametrize("backend", _backends())
def test_wide_video_packing_requires_opt_in(native_cli, backend, tmp_path):
    spec = replace(E2B, text=replace(E2B.text, global_head_dim=512), use_clipped_linears=True)
    model = write_tiny_gemma4_vision(tmp_path / "wide", spec)
    args = ("info", "--model", str(model), "--backend", backend, "--kv-cache")
    assert "kv-pack-512" in _fails(native_cli, *args, "tq3_5")
    assert "requires TurboQuant" in _fails(native_cli, *args, "f16", "--kv-pack-512")
    assert _run(native_cli, *args, "tq3_5", "--kv-pack-512")["kv_cache"] == "tq3_5"


@pytest.fixture(scope="module", params=sorted(VARIANTS))
def vlm(request, tmp_path_factory):
    directory = write_tiny_gemma4_vision(tmp_path_factory.mktemp(request.param), VARIANTS[request.param])
    images = _images(seed=3)
    return directory, Gemma4VisionReference.load(directory), images, _image_files(directory, images)


@pytest.mark.parametrize("backend", _backends())
def test_image_features_match_oracle(native_cli, vlm, backend, tmp_path):
    directory, oracle, images, files = vlm
    out = tmp_path / "features.bin"
    report = _run(native_cli, "image-features", "--model", str(directory), "--backend", backend,
                  "--images", files, "--out", str(out))
    assert report == {"backend": backend, "tokens": TOKENS, "width": SPEC.text.hidden_size}
    got = np.fromfile(out, dtype=np.float32).reshape(sum(TOKENS), SPEC.text.hidden_size)
    expected = np.concatenate([oracle.encode(image) for image in images])
    tolerance = 1e-5 if backend == "cpu" else 1e-3
    np.testing.assert_allclose(got, expected, atol=tolerance * np.abs(expected).max(), rtol=0)


# Chunks of 9 and 8 would cut an image (positions 4-9 and 15-22); passes end
# where an image begins.
@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize(("chunk", "cache"), [
    (512, "auto"), (9, "auto"), (8, "auto"), (9, "paged-f16"), (97, "paged-f16"),
])
def test_logits_with_images_match_oracle(native_cli, vlm, backend, chunk, cache, tmp_path):
    directory, oracle, images, files = vlm
    # Cross token 68 with small chunks. In the tiled pass the first image
    # crosses token 132 while an earlier sealed page is visible.
    tiled = chunk == 97 and cache == "paged-f16"
    prefix = 126 if tiled else 62
    prompt = [7] * prefix + PROMPT if cache == "paged-f16" else PROMPT
    tokens = prompt + [44, 45]
    out = tmp_path / "logits.bin"
    args = (
        "logits", "--model", str(directory), "--backend", backend,
        "--tokens", ",".join(map(str, tokens)), "--prefill", str(len(prompt)), "--prefill-chunk", str(chunk),
        "--images", files,
    )
    flags = []
    if tiled:
        tuning = tmp_path / "tuning.json"
        tuning.write_text(json.dumps({"paged_flash_prefill": 1}))
        flags = ["--tuning", str(tuning)]
    report = _run(native_cli, *args, "--kv-cache", cache, "--out", str(out), *flags)
    assert (report.get("paged_flash_dispatches", 0) > 0) == (tiled and backend == "metal")
    vocab = SPEC.text.vocab_size
    got = np.fromfile(out, dtype=np.float32).reshape(report["rows"], vocab)
    injected, blocks = oracle.placement(prompt, images)
    expected = oracle.language.logits(tokens, injected, blocks, kv_f16=cache == "paged-f16")[len(prompt) - 1 :]
    tolerance = 2e-4 if backend == "cpu" else 2e-2
    np.testing.assert_allclose(got, expected, atol=tolerance * np.abs(expected).max(), rtol=0)
    np.testing.assert_array_equal(got.argmax(axis=1), expected.argmax(axis=1))
    if cache == "paged-f16":
        reference_out = tmp_path / "contiguous.bin"
        _run(native_cli, *args, "--kv-cache", "f16", "--out", str(reference_out))
        contiguous = np.fromfile(reference_out, dtype=np.float32).reshape(got.shape)
        np.testing.assert_allclose(got, contiguous, atol=2e-4 * np.abs(contiguous).max(), rtol=0)
        np.testing.assert_array_equal(got.argmax(axis=1), contiguous.argmax(axis=1))
        if oracle.language.config.bidirectional_vision:
            causal = oracle.language.logits(tokens, injected, (), kv_f16=True)[len(prompt) - 1 :]
            assert np.max(np.abs(got - expected)) < np.max(np.abs(got - causal))


@pytest.mark.parametrize("backend", _backends())
def test_greedy_with_images_matches_full_recompute(native_cli, vlm, backend):
    directory, oracle, images, files = vlm
    report = _run(
        native_cli, "generate", "--model", str(directory), "--backend", backend,
        "--tokens", ",".join(map(str, PROMPT)), "--images", files, "--max-new", "10", "--no-eos-stop",
    )
    assert report["tokens"] == oracle.greedy(PROMPT, images, 10)


def test_image_geometry_follows_the_processor(native_cli, tmp_path):
    directory = write_tiny_gemma4_vision(tmp_path / "model", SPEC)
    cfg = Gemma4VisionConfig.from_dict(json.loads((directory / "config.json").read_text()))
    for width, height in [(700, 1000), (1000, 10), (5, 5000), (36, 24)]:
        th, tw = cfg.target_size(height, width)
        report = _run(native_cli, "image-geometry", "--model", str(directory), "--width", str(width),
                      "--height", str(height))
        assert report == {"width": tw, "height": th, "tokens": cfg.tokens_for(th, tw),
                          "image_token_id": SPEC.image_token_id}
    info = _run(native_cli, "info", "--model", str(directory), "--backend", "cpu")
    assert info["vision"] == {"image_size": 0, "image_token_id": SPEC.image_token_id}


def test_image_inputs_fail_closed(native_cli, tmp_path):
    directory = write_tiny_gemma4_vision(tmp_path / "model", SPEC)
    model = ["--model", str(directory), "--backend", "cpu", "--out", str(tmp_path / "x.bin")]
    prompt = ["--tokens", ",".join(map(str, PROMPT))]
    files = _image_files(tmp_path, _images())
    for mode in ("tq2_5", "tq3_5"):
        assert f"gemma4 with {mode} on cpu" in _fails(native_cli, "logits", *model, *prompt, "--images", files,
                                                        "--kv-cache", mode)
    odd = write_ppm(tmp_path / "odd.ppm", np.zeros((24, 30, 3), dtype=np.uint8))
    assert "multiples of 12" in _fails(native_cli, "image-features", *model, "--images", str(odd))
    big = write_ppm(tmp_path / "big.ppm", np.zeros((36, 48, 3), dtype=np.uint8))  # 108 patches > 72
    assert "8-token budget" in _fails(native_cli, "image-features", *model, "--images", str(big))
    short_table = write_tiny_gemma4_vision(tmp_path / "short-table", replace(SPEC, position_embedding_size=8))
    wide = write_ppm(tmp_path / "wide.ppm", np.zeros((12, 96, 3), dtype=np.uint8))  # 24 columns > 8 positions
    assert "wider than the position table" in _fails(native_cli, "image-features", "--model", str(short_table),
                                                     "--out", str(tmp_path / "w.bin"), "--images", str(wide))
    raw = tmp_path / "raw.rgb"
    raw.write_bytes(b"\0" * (24 * 36 * 3))
    assert "not a PPM" in _fails(native_cli, "image-features", *model, "--images", str(raw))
    assert "image tokens for 1 image" in _fails(native_cli, "logits", *model, *prompt, "--images",
                                                files.split(",")[0])
