"""Generated fixtures for the encoder-free Gemma 4 Unified image path."""
import json
import subprocess

import numpy as np
import pytest

from lokahi.fixtures import TinyGemma4Spec, write_tiny_gemma4
from lokahi.formats.safetensors import write_safetensors
from lokahi.oracles import Gemma4Reference


@pytest.mark.parametrize("layout", ["mlx", "transformers"])
def test_unified_image_features_and_conditioned_logits(native_cli, tmp_path, layout):
    spec = TinyGemma4Spec(unified=True, num_kv_shared_layers=0, hidden_size_per_layer_input=0,
                          use_double_wide_mlp=False, seed=9)
    model = write_tiny_gemma4(tmp_path / "model", spec)
    language = Gemma4Reference.load(model)
    patch, hidden, positions = 8, 48, 8
    config = json.loads((model / "config.json").read_text())
    config.update(image_token_id=494, video_token_id=495)
    config["vision_config"].update(patch_size=4, pooling_kernel_size=2, mm_embed_dim=hidden, mm_posemb_size=positions,
                                    output_proj_dims=hidden)
    (model / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(19)
    dim = 3 * patch**2
    weights = {}
    for name, width in [("patch_ln1", dim), ("patch_ln2", hidden), ("pos_norm", hidden)]:
        weights[name + ".weight"] = rng.uniform(0.7, 1.3, width).astype(np.float32)
        weights[name + ".bias"] = rng.normal(0, 0.2, width).astype(np.float32)
    weights["patch_dense.weight"] = rng.normal(0, dim**-0.5, (hidden, dim)).astype(np.float32)
    weights["patch_dense.bias"] = rng.normal(0, 0.1, hidden).astype(np.float32)
    weights["pos_embedding"] = rng.normal(0, 1, (positions, 2, hidden)).astype(np.float32)
    projection = rng.normal(0, hidden**-0.5, (spec.hidden_size, hidden)).astype(np.float32)
    prefix = "vision_embedder." if layout == "mlx" else "model.embed_vision."
    dest = "embed_vision." if layout == "mlx" else prefix + "multimodal_embedder."
    tensors = {prefix + name: ("F32", w) for name, w in weights.items()}
    tensors[dest + "embedding_projection.weight"] = ("F32", projection)
    write_safetensors(model / "vision.safetensors", tensors)

    rgb = rng.integers(0, 256, (16, 24, 3), dtype=np.uint8)
    image = tmp_path / "image.ppm"
    image.write_bytes(b"P6\n24 16\n255\n" + rgb.tobytes())
    patches = rgb.reshape(2, patch, 3, patch, 3).transpose(0, 2, 1, 3, 4).reshape(6, dim) / 255.
    def norm(x, name):
        z = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        return z * weights[name + ".weight"] + weights[name + ".bias"]
    embedded = norm(norm(patches, "patch_ln1") @ weights["patch_dense.weight"].T + weights["patch_dense.bias"], "patch_ln2")
    y, x = np.indices((2, 3))
    positioned = norm(embedded + weights["pos_embedding"][x.ravel(), 0] + weights["pos_embedding"][y.ravel(), 1], "pos_norm")
    expected = (positioned / np.sqrt((positioned**2).mean(-1, keepdims=True) + 1e-6)) @ projection.T
    out = tmp_path / "feature.f32"
    args = ["--model", model, "--backend", "cpu", "--threads", "1", "--out", out]
    info = json.loads(subprocess.check_output([native_cli, "image-features", *args, "--images", image]))
    assert info["tokens"] == [6] and info["backend"] == "cpu"
    np.testing.assert_allclose(np.fromfile(out, np.float32).reshape(expected.shape), expected, atol=8e-6, rtol=0)
    prompt = [2, 7] + [494] * 6 + [12, 85]
    ref = language.logits(prompt, dict(enumerate(expected.astype(np.float32), 2)), [(2, 8)])[-2:]
    subprocess.run([native_cli, "logits", *args, "--images", image, "--tokens", ",".join(map(str, prompt)),
                    "--prefill", "9", "--kv-cache", "f32"], check=True, capture_output=True)
    got = np.fromfile(out, np.float32).reshape(ref.shape)
    np.testing.assert_allclose(got, ref, rtol=0, atol=2e-4 * np.abs(ref).max())
    np.testing.assert_array_equal(got.argmax(axis=1), ref.argmax(axis=1))
    # The contiguous and paged CPU paths round the same projected K and V.
    fp16 = []
    for mode in ("f16", "paged-f16"):
        subprocess.run([native_cli, "logits", *args, "--images", image, "--tokens", ",".join(map(str, prompt)),
                        "--prefill", "9", "--kv-cache", mode], check=True, capture_output=True)
        fp16.append(np.fromfile(out, np.float32).reshape(ref.shape))
    np.testing.assert_array_equal(*fp16)
    np.testing.assert_array_equal(fp16[0].argmax(axis=1), ref.argmax(axis=1))
    info = json.loads(subprocess.check_output([native_cli, "video-features", *args, "--video-frames", f"{image},{image}"]))
    assert info["tokens"] == [6, 6]
    video = np.fromfile(out, np.float32).reshape(2, *expected.shape)
    for frame in video:
        np.testing.assert_allclose(frame, expected, atol=8e-6, rtol=0)
