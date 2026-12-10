"""Opt-in CPU decoder correctness on generated checkpoints."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from lokahi.fixtures import (
    TinyDeepseekSpec,
    TinyDenseSpec,
    TinyGemma4Spec,
    TinyQwen35Spec,
    write_tiny_deepseek,
    write_tiny_dense,
    write_tiny_gemma4,
    write_tiny_qwen35,
)
from lokahi.oracles import Gemma4Reference, PagedKvReference, Qwen35Reference
from lokahi.oracles.llama import LlamaFamilyReference

METAL = pytest.mark.skipif(
    "metal" not in os.environ.get("LOKAHI_TEST_BACKENDS", "").split(","),
    reason="Metal backend required",
)


@pytest.fixture(scope="module")
def dense_model(tmp_path_factory):
    return write_tiny_dense(
        tmp_path_factory.mktemp("paged-dense"),
        TinyDenseSpec(num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=64, seed=9),
    )


def tokens_argument(tokens):
    return ",".join(map(str, tokens))


def test_cpu_decode_and_verify_after_retained_reset(native_cli, dense_model):
    subprocess.run([native_cli.with_name("lokahi_kv_paged_tests"), "--decoder-reset", dense_model],
                   check=True, capture_output=True, text=True)


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe", "qwen3_next"])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
def test_hybrid_prefix_restores_kv_and_recurrence(native_cli, tmp_path, family, backend):
    spec = TinyQwen35Spec(model_type=family, num_hidden_layers=4, full_attention_interval=2, seed=11)
    model = write_tiny_qwen35(tmp_path / "hybrid", spec)
    subprocess.run([native_cli.with_name("lokahi_kv_paged_tests"), "--hybrid-prefix", model, backend],
                   check=True, capture_output=True, text=True)
    args = cli_args(native_cli, "bench", model, "tq3_5", "--tokens", tokens_argument(range(245)),
                    "--prefill-chunk", "31", "--max-new", "2", "--warmups", "1", "--repetitions", "1",
                    "--kv-center-keys", backend=backend)
    row = invoke(args)["repetitions"][0]
    memory = row["paged_kv_memory"]
    hit = row["reused_prefix_tokens"]
    channels = 2 * spec.linear_num_key_heads * spec.linear_key_head_dim + spec.linear_num_value_heads * spec.linear_value_head_dim
    conv = (spec.linear_conv_kernel_dim - 1) * channels
    delta = spec.linear_num_value_heads * spec.linear_key_head_dim * spec.linear_value_head_dim
    row_bytes = 2 * spec.num_key_value_heads * spec.head_dim * 2
    assert memory["checkpoint_recurrent_bytes"] == 2 * (conv + delta) * 4
    assert memory["checkpoint_token_bytes"] == hit * 4
    assert memory["checkpoint_private_row_bytes"] == (hit - 4) % 64 * 2 * row_bytes


@pytest.mark.parametrize("mode", ["paged-f16", "tq2_5", "tq3_5"])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
def test_single_request_skips_unused_hybrid_checkpoint(native_cli, tmp_path, mode, backend):
    model = write_tiny_qwen35(tmp_path / "hybrid", TinyQwen35Spec(num_hidden_layers=4, full_attention_interval=2))
    flags = ["--kv-center-keys"] if mode.startswith("tq") else []
    args = cli_args(native_cli, "generate", model, mode, "--tokens", tokens_argument(range(245)),
                    "--prefill-chunk", "31", "--max-new", "4", "--first-token-probes", "5,12", *flags, backend=backend)
    normal = invoke(args)
    retained = invoke([*args, "--reuse-paged-prefix", "1"])
    assert normal["tokens"] == retained["tokens"]
    assert normal["first_token_scores"] == retained["first_token_scores"]
    for field in ("checkpoint_recurrent_bytes", "checkpoint_token_bytes", "checkpoint_private_row_bytes"):
        assert field not in normal["paged_kv_memory"]
    assert retained["paged_kv_memory"]["checkpoint_recurrent_bytes"] > 0


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
def test_rejected_prefill_preserves_image_and_draft(native_cli, tmp_path, backend):
    model = write_tiny_qwen35(tmp_path / "hybrid", TinyQwen35Spec(num_hidden_layers=4, full_attention_interval=4))
    subprocess.run([native_cli.with_name("lokahi_kv_paged_tests"), "--injected-retry", model, backend],
                   check=True, capture_output=True, text=True)


@pytest.mark.skipif(sys.platform != "darwin" or not os.environ.get("LOKAHI_KV_SPILL_TEST_DIR"),
                    reason="requires a local macOS spill-test directory")
@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_next"])
def test_hybrid_retry_after_backing_write_error(native_cli, tmp_path, backend, family):
    if os.geteuid() == 0:
        pytest.skip("requires an unprivileged directory-permission check")
    spec = TinyQwen35Spec(model_type=family, num_hidden_layers=4, full_attention_interval=4)
    model = write_tiny_qwen35(tmp_path / "hybrid", spec)
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as backing:
        subprocess.run([native_cli.with_name("lokahi_kv_paged_tests"), "--backing-retry", model, backend, backing],
                       check=True, capture_output=True, text=True)


@METAL
@pytest.mark.skipif(not os.environ.get("LOKAHI_KV_SPILL_TEST_DIR"), reason="requires a local SSD spill directory")
@pytest.mark.parametrize("family", ["dense", "hybrid"])
@pytest.mark.parametrize("arrival_after", [0, 3, 4])
def test_returning_sequence_restore_logits(native_cli, tmp_path, family, dense_model, arrival_after):
    model = dense_model if family == "dense" else write_tiny_qwen35(
        tmp_path / "hybrid", TinyQwen35Spec(num_hidden_layers=4, full_attention_interval=2, seed=11))
    prompt = tmp_path / "ids.txt"
    prompt.write_text(" ".join(map(str, np.random.default_rng(73).integers(4, 128, 199))))
    reference = None
    for arm in ("resident", "sync", "prefetch"):
        logits = tmp_path / f"{arm}.bin"
        with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as store:
            args = [native_cli.with_name("lokahi_kv_restore_bench"), model, store, prompt, arm, logits]
            row = invoke(args if arrival_after == 0 else [*args, str(arrival_after)])
        assert row["arrival_after_peer_steps"] == arrival_after
        assert 0 <= row["peer_after_arrival_seconds"] <= row["peer_seconds"]
        assert (row["peer_after_arrival_seconds"] == 0) == (arrival_after == 4)
        assert (row["submit_seconds"] > 0) == (arm == "prefetch")
        values = np.fromfile(logits, dtype=np.float32)
        assert values.size == 7 * row["vocab"] and np.isfinite(values).all()
        if arm == "resident":
            reference = values
            assert row["bytes_read"] == 0
        else:
            assert row["pages"] == 2 and row["bytes_read"] > 0
            assert row["page_bytes_parked"] < row["page_bytes_before"]
            np.testing.assert_array_equal(values.view(np.uint32), reference.view(np.uint32))


@METAL
@pytest.mark.skipif(not os.environ.get("LOKAHI_KV_SPILL_TEST_DIR"), reason="requires a local SSD spill directory")
@pytest.mark.parametrize("family", ["dense", "hybrid"])
def test_competing_returning_sequences(native_cli, tmp_path, family, dense_model):
    model = dense_model if family == "dense" else write_tiny_qwen35(
        tmp_path / "hybrid", TinyQwen35Spec(num_hidden_layers=4, full_attention_interval=2, seed=11))
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as store:
        row = invoke([native_cli.with_name("lokahi_kv_paged_tests"), "--competing-restores", model, store])
        config = json.loads((model / "config.json").read_text())
        assert row["matched_logits"] == 7 * config.get("text_config", config)["vocab_size"]
        assert row["restored_bytes"] > 0


def cli_args(native_cli, command, model, mode, *args, backend="cpu", max_context=320, threads=1):
    return [str(native_cli), command, "--model", str(model), "--backend", backend, "--threads", str(threads),
            "--max-context", str(max_context), "--kv-cache", mode, *args]


def invoke(args):
    return json.loads(subprocess.check_output(args, text=True))


def test_packed_stage_profile_requires_metal(native_cli, dense_model):
    args = cli_args(native_cli, "profile", dense_model, "tq2_5", "--tokens", "1,2", "--packed-stages")
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode and "--packed-stages requires Metal" in result.stderr


@METAL
@pytest.mark.parametrize("mode", ["tq2_5", "tq3_5"])
@pytest.mark.parametrize("length", [48, 256])
def test_metal_packed_profile_stages_preserve_decode(native_cli, dense_model, mode, length):
    prompt = np.random.default_rng(76).integers(4, 200, length).tolist()
    args = cli_args(native_cli, "profile", dense_model, mode, "--tokens", tokens_argument(prompt),
                    "--prefill-chunk", "32", "--max-new", "3", "--warmups", "0", "--kv-center-keys",
                    backend="metal")
    plain = invoke(args)
    detailed = invoke([*args, "--packed-stages"])
    assert detailed["tokens"] == plain["tokens"]
    bits = 2 if mode == "tq2_5" else 3
    oracle = LlamaFamilyReference.load(dense_model)
    inputs = prompt + detailed["tokens"][:-1]
    expected = oracle.logits(inputs, paged_kv=PagedKvReference(bits, center_keys=True))
    assert detailed["tokens"] == expected[length - 1:].argmax(axis=1).tolist()
    stages = {"packed_query", "packed_page_scan", "packed_combine"}
    by_name = {s["name"]: s for s in detailed["decode"]["sections"]}
    assert stages.isdisjoint(s["name"] for s in detailed["prefill"]["sections"])
    if length == 48:
        assert stages.isdisjoint(by_name) and by_name["attention"]["calls"] == 6
    else:
        assert "attention" not in by_name
        for name in stages:
            assert by_name[name]["calls"] == 6
            assert np.isfinite(by_name[name]["seconds"]) and by_name[name]["seconds"] >= 0
            assert by_name[name]["bytes_complete"] is False


def logits(native_cli, model, mode, tokens, prefill, chunk, path, *, backend="cpu", fp16_layers=0, centered=False,
           tail=None, orthogonal_sketch=False, threads=1, layout="standard", tuning=None, f32_inputs=None):
    info = invoke(cli_args(
        native_cli, "logits", model, mode, "--tokens", tokens_argument(tokens),
        "--prefill", str(prefill), "--prefill-chunk", str(chunk), "--out", str(path),
        "--kv-fp16-layers", str(fp16_layers), "--kv-center-keys", str(int(centered)),
        "--kv-page-layout", layout,
        *(("--prefill-f32-inputs", str(int(f32_inputs))) if f32_inputs is not None else ()),
        *(("--tuning", str(tuning)) if tuning is not None else ()),
        *(("--kv-orthogonal-sketch",) if orthogonal_sketch else ()),
        *(("--kv-fp16-tail", str(tail)) if tail is not None else ()), backend=backend, max_context=max(320, len(tokens)),
        threads=threads,
    ))
    assert info["kv_cache"] == mode
    assert info.get("kv_page_layout", "standard") == layout
    assert ("paged_kv_memory" in info) == (mode != "f16")
    return np.fromfile(path, np.float32).reshape(info["rows"], info["vocab_size"])


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize("bits", [2, 3])
def test_channel_layouts_match_numpy_after_sealing(native_cli, dense_model, tmp_path, backend, bits):
    tokens = np.random.default_rng(81).integers(4, 512, 173)
    oracle = LlamaFamilyReference.load(dense_model)
    results = []
    for corrected, layout in [(False, "channel-keys"), (True, "channel-keys-corrected-values")]:
        config = PagedKvReference(bits, fp16_tail=32, channel_keys=True, correct_page_values=corrected)
        expected = oracle.logits(tokens, paged_kv=config)[95:]
        actual = logits(native_cli, dense_model, f"tq{bits}_5", tokens, 96, 17, tmp_path / "layout.f32",
                        backend=backend, tail=32, layout=layout)
        tolerance = 0.02 if backend == "metal" else 0.01
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance * np.abs(expected).max())
        np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
        settings = tmp_path / "layer-order.json"
        settings.write_text('{"paged_layer_major":1}')
        reordered = logits(native_cli, dense_model, f"tq{bits}_5", tokens, 96, 17,
                           tmp_path / "reordered.f32", backend=backend, tail=32, layout=layout, tuning=settings)
        np.testing.assert_array_equal(reordered, actual)
        if backend == "metal":
            settings = tmp_path / "words.json"
            settings.write_text('{"paged_channel_words":1}')
            words = logits(native_cli, dense_model, f"tq{bits}_5", tokens, 96, 17, tmp_path / "words.f32",
                           backend=backend, tail=32, layout=layout, tuning=settings)
            np.testing.assert_array_equal(words, actual)
        results.append(actual)
    # Positions 95-99 still attend entirely to FP16. The first page seals at 100.
    np.testing.assert_array_equal(results[0][:5], results[1][:5])
    assert np.abs(results[0][5:] - results[1][5:]).max() > 1e-4


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize("heads_per_kv,bits,layout,layer_major", [
    (2, 2, "standard", False), (4, 3, "standard", True),
    (3, 2, "standard", False), (2, 2, "channel-keys-corrected-values", False),
    (4, 3, "channel-keys", True), (3, 3, "channel-keys-corrected-values", True),
])
def test_paired_heads_decode(native_cli, tmp_path, backend, heads_per_kv, bits, layout, layer_major):
    check_paired_heads(native_cli, tmp_path, backend, heads_per_kv, bits, layout, layer_major, "paged_paired_heads")


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize("heads_per_kv,bits,layout", [
    (2, 2, "standard"), (4, 3, "channel-keys"),
    (2, 3, "channel-keys-corrected-values"), (3, 2, "channel-keys-corrected-values"),
])
def test_paired_heads_prefill(native_cli, tmp_path, backend, heads_per_kv, bits, layout):
    check_paired_heads(native_cli, tmp_path, backend, heads_per_kv, bits, layout, False, "paged_paired_prefill")


@METAL
def test_paired_prefill_rounds_previous_page_corrections(native_cli, tmp_path):
    # Enough packed pages per split to rescale a previous page correction.
    model = write_tiny_dense(tmp_path / "model", TinyDenseSpec(
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2, head_dim=256, seed=19))
    tokens = np.random.default_rng(73).integers(4, 512, 1024)
    outputs = []
    for enabled in (0, 1):
        settings = tmp_path / f"tuning-{enabled}.json"
        settings.write_text(json.dumps({"paged_paired_prefill": enabled}))
        out = tmp_path / f"logits-{enabled}.bin"
        row = invoke(cli_args(native_cli, "logits", model, "tq2_5", "--tokens", tokens_argument(tokens),
                              "--prefill", "1024", "--prefill-chunk", "512", "--prefill-f32-inputs", "1",
                              "--kv-page-layout", "channel-keys-corrected-values", "--tuning", str(settings),
                              "--out", str(out), backend="metal", max_context=1028))
        assert bool(row.get("paged_paired_head_dispatches", 0)) == bool(enabled)
        logits = np.fromfile(out, np.float32)
        assert logits.size == 512 and np.isfinite(logits).all()
        outputs.append(logits.view(np.uint32))
    np.testing.assert_array_equal(*outputs)


def check_paired_heads(native_cli, tmp_path, backend, heads_per_kv, bits, layout, layer_major, tuning_field):
    model = write_tiny_dense(tmp_path / "model", TinyDenseSpec(
        num_hidden_layers=2, num_attention_heads=2 * heads_per_kv, num_key_value_heads=2,
        head_dim=64, seed=19,
    ))
    tokens = np.random.default_rng(73).integers(4, 512, 223)
    channel = layout != "standard"
    eligible = backend == "metal" and heads_per_kv % 2 == 0
    oracle = PagedKvReference(bits, fp16_tail=32, center_keys=not channel, channel_keys=channel,
                              correct_page_values=layout == "channel-keys-corrected-values")
    expected = LlamaFamilyReference.load(model).logits(tokens, paged_kv=oracle)[194:]
    outputs = []
    for enabled in (False, True):
        settings = tmp_path / "settings.json"
        settings.write_text(json.dumps({tuning_field: int(enabled), "paged_layer_major": int(layer_major)}))
        path = tmp_path / "logits.f32"
        info = invoke(cli_args(native_cli, "logits", model, f"tq{bits}_5", "--tokens", tokens_argument(tokens),
                               "--prefill", "195", "--prefill-chunk", "32", "--kv-fp16-tail", "32",
                               "--kv-center-keys", str(int(not channel)), "--kv-page-layout", layout,
                               "--tuning", str(settings), "--out", str(path), backend=backend))
        got = np.fromfile(path, np.float32).reshape(info["rows"], info["vocab_size"])
        assert (info.get("paged_paired_head_dispatches", 0) > 0) == (enabled and eligible)
        np.testing.assert_array_equal(got.argmax(axis=1), expected.argmax(axis=1))
        np.testing.assert_allclose(got, expected, rtol=0, atol=0.02 * np.abs(expected).max())
        outputs.append(got)
    if eligible:
        np.testing.assert_allclose(outputs[0], outputs[1], rtol=0, atol=2e-5 * np.abs(outputs[0]).max())
    else:
        np.testing.assert_array_equal(*outputs)


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
def test_orthogonal_sketch_decoder(native_cli, dense_model, tmp_path, backend):
    tokens = np.random.default_rng(281).integers(4, 512, 299)
    model = LlamaFamilyReference.load(dense_model)
    for bits, mode in ((2, "tq2_5"), (3, "tq3_5")):
        config = PagedKvReference(bits, center_keys=True, orthogonal_sketch=True)
        expected = model.logits(tokens, paged_kv=config)
        for prefill in (193, 275):
            actual = logits(native_cli, dense_model, mode, tokens, prefill, 16, tmp_path / "packed.f32",
                            backend=backend, centered=True, orthogonal_sketch=True)
            reference = expected[prefill - 1:]
            np.testing.assert_allclose(actual, reference, rtol=0,
                                       atol=np.abs(reference).max() * (0.02 if backend == "metal" else 0.01))
            np.testing.assert_array_equal(actual.argmax(axis=1), reference.argmax(axis=1))


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize("heads_per_kv", [10, 11])
def test_wide_query_groups(native_cli, tmp_path, backend, heads_per_kv):
    # The composite group can split into tiles of five. The prime group
    # needs one tile per query head. Both must select the second KV head.
    model = write_tiny_dense(tmp_path / "qwen", TinyDenseSpec(
        model_type="qwen3", hidden_size=128, num_hidden_layers=1, num_attention_heads=2 * heads_per_kv,
        num_key_value_heads=2, head_dim=64, seed=9,
    ))
    tokens = np.random.default_rng(180).integers(4, 512, 205)
    prefill = 193
    reference = LlamaFamilyReference.load(model).logits(tokens)[prefill - 1:]
    path = tmp_path / "wide.f32"
    for mode in ("f16", "paged-f16"):
        got = logits(native_cli, model, mode, tokens, prefill, 128, path, backend=backend)
        np.testing.assert_allclose(got, reference, atol=5e-3 * np.abs(reference).max(), rtol=0)
    if backend == "cpu":
        # Four workers split both KV heads during decode. Each head ends
        # with a partial tile, and the prompt crosses a cold-page seal.
        for mode in ("paged-f16", "tq2_5", "tq3_5"):
            single = logits(native_cli, model, mode, tokens, 200, 128, path, centered=mode != "paged-f16")
            parallel = logits(native_cli, model, mode, tokens, 200, 128, path, centered=mode != "paged-f16", threads=4)
            np.testing.assert_array_equal(parallel, single)
    if backend == "metal":
        for mode in ("tq2_5", "tq3_5"):
            cpu = logits(native_cli, model, mode, tokens, prefill, 128, path, centered=True)
            got = logits(native_cli, model, mode, tokens, prefill, 128, path, backend=backend, centered=True)
            np.testing.assert_allclose(got, cpu, atol=2e-2 * np.abs(cpu).max(), rtol=0)


def test_paged_modes_cross_two_compression_boundaries(native_cli, dense_model, tmp_path):
    tokens = np.random.default_rng(180).integers(4, 512, 283)
    path = tmp_path / "logits.f32"
    f16 = logits(native_cli, dense_model, "f16", tokens, 4, 16, path)
    paged = logits(native_cli, dense_model, "paged-f16", tokens, 4, 16, path)
    scale = np.abs(f16).max()
    np.testing.assert_array_equal(paged, f16)

    # First 4+64 token block ends at 68. It stays FP16 through the 128-token
    # tail, so the first query using a packed key is at zero-based position 196.
    first_packed = 196 - 3  # logits starts with position 3
    for mode, error_limit in (("tq2_5", 0.17), ("tq3_5", 0.12)):
        packed = logits(native_cli, dense_model, mode, tokens, 4, 16, path)
        np.testing.assert_array_equal(packed[:first_packed], paged[:first_packed])
        for start, end in ((first_packed, first_packed + 64), (first_packed + 64, len(packed))):
            delta = np.abs(packed[start:end] - f16[start:end])
            assert 1e-3 * scale < delta.max() < error_limit * scale
        assert np.mean(packed.argmax(1) == f16.argmax(1)) >= 0.98

        # A big prefill pass spans both graduations. It uses the same cold
        # pages at each position as token-at-a-time decoding.
        chunked = logits(native_cli, dense_model, mode, tokens, 270, 97, path)
        np.testing.assert_allclose(chunked, packed[-len(chunked):], rtol=0, atol=3e-3 * scale)


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize("tail", [32, 65, 128, 256])
@pytest.mark.parametrize("f32_inputs", [False, True])
def test_fp16_tail_first_cold_query(native_cli, dense_model, tmp_path, backend, tail, f32_inputs):
    first = 4 + 64 + tail
    prefill = first - 2
    tokens = np.random.default_rng(180).integers(4, 512, first + 9)
    path = tmp_path / "tail.f32"
    hot = logits(native_cli, dense_model, "paged-f16", tokens, prefill, 64, path, backend=backend, f32_inputs=f32_inputs)
    for mode in ("tq2_5", "tq3_5"):
        got = logits(native_cli, dense_model, mode, tokens, prefill, 64, path, backend=backend, centered=True,
                     tail=tail, f32_inputs=f32_inputs)
        # The first output row corresponds to position prefill - 1.
        np.testing.assert_array_equal(got[:3], hot[:3])
        assert np.max(np.abs(got[3] - hot[3])) > 1e-4 * np.abs(hot).max()
        if tail == 128:
            default = logits(native_cli, dense_model, mode, tokens, prefill, 64, path, backend=backend, centered=True,
                             f32_inputs=f32_inputs)
            np.testing.assert_array_equal(got, default)


def test_paged_gemma_shared_layers_and_sliding_windows(native_cli, tmp_path):
    model = write_tiny_gemma4(tmp_path / "gemma", TinyGemma4Spec())
    tokens = np.random.default_rng(32).integers(4, 128, 84)
    path = tmp_path / "logits.f32"
    original = logits(native_cli, model, "f16", tokens, 70, 9, path)
    paged = logits(native_cli, model, "paged-f16", tokens, 70, 9, path)
    np.testing.assert_array_equal(paged, original)


def test_wide_gemma_fp16_predictions_depend_on_the_cold_page(native_cli, tmp_path):
    # A tied output head copied the current input on every scored row, even
    # when different cache layouts moved the logits substantially.
    model = write_tiny_gemma4(tmp_path / "wide-gemma", TinyGemma4Spec(
        head_dim=256, global_head_dim=512, num_attention_heads=2, tie_word_embeddings=False,
    ))
    tokens = np.random.default_rng(32).integers(4, 128, 231)
    prefill = 192
    first_cold = 4 + 64 + 128
    path = tmp_path / "logits.f32"
    raw = logits(native_cli, model, "f16", tokens, prefill, 17, path)
    paged = logits(native_cli, model, "paged-f16", tokens, prefill, 17, path)
    np.testing.assert_array_equal(paged, raw)
    got = paged[first_cold - (prefill - 1):]
    oracle = Gemma4Reference.load(model)
    expected = oracle.logits(tokens, kv_f16=True)[first_cold:]
    np.testing.assert_allclose(got, expected, atol=5e-3 * np.abs(expected).max(), rtol=0)
    np.testing.assert_array_equal(got.argmax(1), expected.argmax(1))

    # Change only the order of the 64 tokens on the first eligible page.
    reordered = tokens.copy()
    reordered[4:68] = tokens[4:68][::-1]
    alternate = oracle.logits(reordered, kv_f16=True)[first_cold:]
    assert np.count_nonzero(expected.argmax(1) != alternate.argmax(1)) >= 10
    assert np.count_nonzero(expected.argmax(1) != tokens[first_cold:]) >= 10


@pytest.mark.parametrize(("mode", "length"), [("paged-f16", 133), ("tq3_5", 283)])
def test_paged_decoder_reuses_complete_local_prefix(native_cli, dense_model, mode, length):
    prompt = np.random.default_rng(180).integers(4, 512, length)
    profile = cli_args(native_cli, "profile", dense_model, mode, "--tokens", tokens_argument(prompt),
                       "--max-new", "8", "--prefill-chunk", "8")
    cold = invoke([*profile, "--warmups", "0"])
    reused = invoke([*profile, "--warmups", "1"])
    assert reused["tokens"] == cold["tokens"]
    cold_embed = next(section["bytes"] for section in cold["prefill"]["sections"] if section["name"] == "embed")
    reused_embed = next(section["bytes"] for section in reused["prefill"]["sections"] if section["name"] == "embed")
    # Reuse at least the sink and one complete block. Embed traffic is
    # proportional to the remaining prompt length.
    assert reused_embed < cold_embed * (length - 67) / length


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize(("tail", "length"), [(32, 245), (65, 252)])
def test_reuse_with_non_aligned_fp16_tail(native_cli, dense_model, backend, tail, length):
    prompt = np.random.default_rng(62).integers(4, 512, length)
    profile = cli_args(native_cli, "profile", dense_model, "tq2_5", "--tokens", tokens_argument(prompt),
                       "--max-new", "8", "--prefill-chunk", "16", "--kv-center-keys",
                       "--kv-fp16-tail", str(tail), backend=backend)
    cold, reused = [invoke([*profile, "--warmups", str(n)]) for n in (0, 1)]
    assert reused["tokens"] == cold["tokens"]
    assert cold["prefill"]["reused_prefix_tokens"] == 0
    assert reused["prefill"]["reused_prefix_tokens"] == length - 1
    embed = [next(s["bytes"] for s in run["prefill"]["sections"] if s["name"] == "embed")
             for run in (cold, reused)]
    # Only the last prompt token must be evaluated to produce fresh logits.
    assert embed[1] * length == embed[0]


def test_bench_counts_only_evaluated_prompt_tokens(native_cli, dense_model):
    length = 252
    prompt = np.random.default_rng(62).integers(4, 512, length)
    bench = cli_args(native_cli, "bench", dense_model, "tq2_5", "--tokens", tokens_argument(prompt),
                     "--kv-fp16-tail", "65", "--max-new", "3", "--warmups", "1", "--repetitions", "1")
    cold, warm = [invoke([*bench, "--reuse-paged-prefix", str(n)])["repetitions"][0] for n in (0, 1)]
    assert cold["token_ids"] == warm["token_ids"]
    for run, expected_reuse in ((cold, 0), (warm, length - 1)):
        assert run["reused_prefix_tokens"] == expected_reuse
        rate = run["prompt_tokens_per_second"] * (length - expected_reuse) / length
        assert run["evaluated_prompt_tokens_per_second"] == pytest.approx(rate, rel=2e-5)


def test_paged_fp16_rolls_back_drafts(native_cli, dense_model, tmp_path):
    prompt = np.random.default_rng(62).integers(4, 512, 65).tolist()
    generate = ("--tokens", tokens_argument(prompt), "--max-new", "16", "--no-eos-stop",
                "--prefill-chunk", "8", "--continue", "3")
    original = invoke(cli_args(native_cli, "generate", dense_model, "f16", *generate))
    reference = prompt + original["tokens"]
    for position in (len(prompt) + 3, len(prompt) + 9):
        reference[position] = (reference[position] + 1) % 512
    draft = tmp_path / "draft.txt"
    draft.write_text(tokens_argument(reference))
    paged = invoke(cli_args(native_cli, "generate", dense_model, "paged-f16", *generate,
                           "--speculate", "4", "--draft-reference", str(draft)))
    assert paged["tokens"] == original["tokens"] and paged["continued"] == original["continued"]
    assert 0 < paged["speculation"]["accepted"] < paged["speculation"]["drafted"]


@METAL
@pytest.mark.parametrize("family", ["llama", "gemma4"])
def test_metal_paged_fp16_matches_contiguous(native_cli, dense_model, family, tmp_path):
    model = dense_model if family == "llama" else write_tiny_gemma4(tmp_path / "gemma", TinyGemma4Spec())
    tokens = np.random.default_rng(180).integers(4, 128, 148)
    path = tmp_path / "logits.f32"
    info = invoke(cli_args(native_cli, "info", model, "paged-f16", backend="metal"))
    assert info["backend"] == "metal" and info["kv_cache"] == "paged-f16"
    dense = logits(native_cli, model, "f16", tokens, 117, 17, path, backend="metal")
    paged = logits(native_cli, model, "paged-f16", tokens, 117, 17, path, backend="metal")
    np.testing.assert_allclose(paged, dense, atol=5e-3 * np.abs(dense).max(), rtol=0)
    np.testing.assert_array_equal(paged.argmax(1), dense.argmax(1))


@METAL
def test_metal_paged_fp16_reuses_prefix_and_rolls_back(native_cli, dense_model, tmp_path):
    prompt = np.random.default_rng(62).integers(4, 512, 133).tolist()
    profile = cli_args(native_cli, "profile", dense_model, "paged-f16", "--tokens", tokens_argument(prompt),
                       "--max-new", "8", "--prefill-chunk", "8", backend="metal")
    cold = invoke([*profile, "--warmups", "0"])
    reused = invoke([*profile, "--warmups", "1"])
    assert cold["tokens"] == reused["tokens"]
    traffic = [next(section["bytes"] for section in rep["prefill"]["sections"] if section["name"] == "embed")
               for rep in (cold, reused)]
    assert traffic[1] < traffic[0] / 100

    # The draft starts just before a block seals and includes wrong tokens.
    prompt = prompt[:65]
    args = ("--tokens", tokens_argument(prompt), "--max-new", "16", "--no-eos-stop",
            "--prefill-chunk", "8", "--continue", "3")
    original = invoke(cli_args(native_cli, "generate", dense_model, "f16", *args, backend="metal"))
    reference = prompt + original["tokens"]
    for pos in (len(prompt) + 3, len(prompt) + 9):
        reference[pos] = (reference[pos] + 1) % 512
    draft = tmp_path / "draft.txt"
    draft.write_text(tokens_argument(reference))
    paged = invoke(cli_args(native_cli, "generate", dense_model, "paged-f16", *args,
                           "--speculate", "4", "--draft-reference", str(draft), backend="metal"))
    assert paged["tokens"] == original["tokens"] and paged["continued"] == original["continued"]
    assert 0 < paged["speculation"]["accepted"] < paged["speculation"]["drafted"]


@METAL
@pytest.mark.parametrize(("family", "fp16_layers", "centered"), [
    ("llama", 0, False), ("qwen3", 0, False), ("qwen3", 1, False),
    ("qwen3", 0, True), ("qwen3", 1, True),
])
@pytest.mark.parametrize("mode", ["tq2_5", "tq3_5"])
def test_metal_turboquant_decoder_matches_cpu_across_graduation(
    native_cli, dense_model, mode, family, fp16_layers, centered, tmp_path,
):
    # The local retrieval checkpoint has normalized 128-wide heads and
    # multiple KV heads, each shared by four query heads.
    model = dense_model if family == "llama" else write_tiny_dense(
        tmp_path / "qwen", TinyDenseSpec(model_type="qwen3", hidden_size=256, num_hidden_layers=2,
                                       num_attention_heads=8, num_key_value_heads=2, head_dim=128,
                                       rope_theta=1e6, seed=9))
    tokens = np.random.default_rng(180).integers(4, 512, 283)
    path = tmp_path / "logits.f32"
    fp16 = logits(native_cli, model, "paged-f16", tokens, 4, 17, path, backend="metal")
    got = logits(native_cli, model, mode, tokens, 4, 17, path, backend="metal", fp16_layers=fp16_layers, centered=centered)
    cpu = logits(native_cli, model, mode, tokens, 4, 17, path, fp16_layers=fp16_layers, centered=centered)
    first_packed = 196 - 3
    np.testing.assert_array_equal(got[:first_packed], fp16[:first_packed])
    scale = np.abs(cpu).max()
    for start, end in ((first_packed, first_packed + 64), (first_packed + 64, len(got))):
        assert np.max(np.abs(got[start:end] - fp16[start:end])) > 1e-3 * scale
    np.testing.assert_allclose(got, cpu, atol=2e-2 * scale, rtol=0)
    np.testing.assert_array_equal(got.argmax(1), cpu.argmax(1))
    if centered:
        previous = logits(native_cli, model, mode, tokens, 4, 17, path, backend="metal", fp16_layers=fp16_layers)
        assert np.max(np.abs(got[first_packed:] - previous[first_packed:])) > 1e-3 * scale
    if fp16_layers:
        all_packed = logits(native_cli, model, mode, tokens, 4, 17, path, backend="metal")
        assert np.max(np.abs(got[first_packed:] - all_packed[first_packed:])) > 1e-3 * scale
    chunked = logits(native_cli, model, mode, tokens, 270, 97, path, backend="metal", fp16_layers=fp16_layers, centered=centered)
    np.testing.assert_allclose(chunked, got[-len(chunked):], atol=2e-2 * scale, rtol=0)


def test_paged_modes_are_opt_in_and_fail_closed(native_cli, dense_model, tmp_path):
    info = invoke([str(native_cli), "info", "--model", str(dense_model), "--kv-cache", "tq3_5"])
    assert info["backend"] == "cpu" and info["kv_cache"] == "tq3_5"
    baseline = invoke(cli_args(native_cli, "info", dense_model, "auto"))
    assert baseline["kv_cache"] == "f32"

    for mode, count in (("f16", "1"), ("tq3_5", "-1"), ("tq3_5", "2")):
        error = subprocess.run(cli_args(native_cli, "info", dense_model, mode, "--kv-fp16-layers", count),
                               capture_output=True, text=True)
        assert error.returncode and "kv-fp16-layers requires TurboQuant" in error.stderr
    for mode in ("auto", "f16", "paged-f16"):
        error = subprocess.run(cli_args(native_cli, "info", dense_model, mode, "--kv-center-keys"),
                               capture_output=True, text=True)
        assert error.returncode and "kv-center-keys requires TurboQuant" in error.stderr
    bad_count = subprocess.run(cli_args(native_cli, "info", dense_model, "tq3_5", "--kv-fp16-layers", "1.5"),
                               capture_output=True, text=True)
    assert bad_count.returncode and "kv-fp16-layers must be an integer" in bad_count.stderr

    for mode, tail, message in (("paged-f16", "128", "requires TurboQuant"),
                                ("tq3_5", "32.5", "must be an integer"),
                                ("tq2_5", "257", "between 32 and 256")):
        error = subprocess.run(cli_args(native_cli, "info", dense_model, mode, "--kv-fp16-tail", tail),
                               capture_output=True, text=True)
        assert error.returncode and message in error.stderr

    unsupported = write_tiny_deepseek(tmp_path / "latent", TinyDeepseekSpec())
    error = subprocess.run(cli_args(native_cli, "info", unsupported, "paged-f16"), capture_output=True, text=True)
    assert error.returncode and "conventional keys and values" in error.stderr

    if "metal" in os.environ.get("LOKAHI_TEST_BACKENDS", "").split(","):
        metal = invoke(cli_args(native_cli, "info", dense_model, "tq3_5", backend="metal"))
        assert metal["backend"] == "metal" and metal["kv_cache"] == "tq3_5"


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize(("mode", "centered", "tail"), [
    ("tq2_5", False, 128), ("tq3_5", True, 128), ("tq2_5", True, 65),
])
def test_turboquant_rollback_at_page_boundaries(native_cli, dense_model, tmp_path, backend, mode, centered, tail):
    # Three rows until the first cold page, then another 64 until the second.
    prompt = np.random.default_rng(62).integers(4, 512, 4 + 64 + tail - 3).tolist()
    args = cli_args(native_cli, "generate", dense_model, mode, "--tokens", tokens_argument(prompt),
                    "--max-new", "76", "--no-eos-stop", "--continue", "3", "--prefill-chunk", "8",
                    "--kv-center-keys", str(int(centered)), "--kv-fp16-tail", str(tail), backend=backend)
    greedy = invoke(args)
    draft = tmp_path / "draft.txt"
    reference = prompt + greedy["tokens"]
    draft.write_text(tokens_argument(reference))
    perfect = invoke([*args, "--speculate", "7", "--draft-reference", str(draft)])
    assert perfect["tokens"] == greedy["tokens"] and perfect["continued"] == greedy["continued"]
    # The first pass takes 3 rows, then nine 8-row passes. The final token
    # predicted by each pass is the first input of the next one.
    assert perfect["speculation"]["passes"] == 10
    assert perfect["speculation"]["accepted"] == perfect["speculation"]["drafted"] == 65
    for index in (2, 3, 66, 67):
        reference[len(prompt) + index] = (reference[len(prompt) + index] + 1) % 512
    draft.write_text(tokens_argument(reference))
    mixed = invoke([*args, "--speculate", "7", "--draft-reference", str(draft)])
    assert mixed["tokens"] == greedy["tokens"] and mixed["continued"] == greedy["continued"]
    assert 0 < mixed["speculation"]["accepted"] < mixed["speculation"]["drafted"]


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_next"])
def test_hybrid_paged_decoder(native_cli, tmp_path, backend, family):
    spec = TinyQwen35Spec(model_type=family, num_hidden_layers=4, full_attention_interval=2, seed=11)
    model = write_tiny_qwen35(tmp_path / "hybrid", spec)
    oracle = Qwen35Reference.load(model)
    tokens = np.random.default_rng(73).integers(4, spec.vocab_size, 211).tolist()
    path = tmp_path / "hybrid.f32"
    raw = logits(native_cli, model, "f16", tokens, 192, 16, path, backend=backend)
    paged = logits(native_cli, model, "paged-f16", tokens, 192, 16, path, backend=backend)
    np.testing.assert_allclose(paged, raw, rtol=0, atol=np.max(abs(raw)) * (0.02 if backend == "metal" else 1e-5))
    for mode in ("tq2_5", "tq3_5"):
        got = logits(native_cli, model, mode, tokens, 192, 16, path, backend=backend, centered=True)
        config = PagedKvReference(2 if mode == "tq2_5" else 3, center_keys=True)
        expected = oracle.logits(tokens, paged_kv=config)[191:]
        np.testing.assert_allclose(got, expected, rtol=0, atol=np.max(abs(expected)) * 0.02)
        np.testing.assert_array_equal(got[:5], paged[:5])
        assert np.max(abs(got[5:] - paged[5:])) > 1e-3 * np.max(abs(raw))
        reference = logits(native_cli, model, mode, tokens, 192, 16, path, centered=True)
        np.testing.assert_allclose(got, reference, rtol=0, atol=np.max(abs(reference)) * 0.02)

    # With a 65-token tail, the second page becomes cold at position 197.
    # Preserve layer 1 in FP16 and compress layer 3 using its own KV slot.
    mixed = PagedKvReference(2, fp16_tail=65, fp16_layers=2)
    expected = oracle.logits(tokens, paged_kv=mixed)[191:]
    actual = logits(native_cli, model, "tq2_5", tokens, 192, 16, path, backend=backend, tail=65, fp16_layers=2)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=np.max(abs(expected)) * 0.02)

    # Reset clears recurrent state. Skipping tokens on a bare KV prefix hit
    # would resume the convolution and DeltaNet at the wrong position.
    args = cli_args(native_cli, "profile", model, "tq3_5", "--tokens", tokens_argument(tokens),
                    "--max-new", "4", "--prefill-chunk", "16", "--kv-center-keys", backend=backend)
    cold, warm = (invoke([*args, "--warmups", str(n)]) for n in (0, 1))
    assert cold["tokens"] == warm["tokens"]
    embed = [next(x["bytes"] for x in row["prefill"]["sections"] if x["name"] == "embed")
             for row in (cold, warm)]
    assert embed[0] > 0
    reused = warm["prefill"]["reused_prefix_tokens"]
    assert 0 < reused < len(tokens)
    assert embed[1] * len(tokens) == embed[0] * (len(tokens) - reused)

    prompt = tokens[:193]
    args = cli_args(native_cli, "generate", model, "tq3_5", "--tokens", tokens_argument(prompt),
                    "--max-new", "18", "--continue", "3", "--no-eos-stop", "--prefill-chunk", "8",
                    "--kv-center-keys", backend=backend)
    greedy = invoke(args)
    draft = prompt + greedy["tokens"]
    for index in (2, 7):
        draft[len(prompt) + index] = (draft[len(prompt) + index] + 1) % spec.vocab_size
    draft_file = tmp_path / "draft.txt"
    draft_file.write_text(tokens_argument(draft))
    replay = invoke([*args, "--speculate", "4", "--draft-reference", str(draft_file)])
    assert 0 < replay["speculation"]["accepted"] < replay["speculation"]["drafted"]
    assert replay["tokens"] == greedy["tokens"] and replay["continued"] == greedy["continued"]


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
def test_quantized_prompt_range_requires_a_quantized_kv_owner(native_cli, tmp_path, backend):
    # Layer 3 owns the only KV. The final layer is recurrent.
    model = write_tiny_qwen35(tmp_path / "hybrid", TinyQwen35Spec(num_hidden_layers=5, full_attention_interval=4))
    tokens = np.random.default_rng(740).integers(4, 512, 283)
    for retained in (3, 4):
        row = invoke(cli_args(native_cli, "generate", model, "tq2_5", "--tokens", tokens_argument(tokens),
                              "--max-new", "3", "--prefill-chunk", "128", "--kv-center-keys",
                              "--kv-fp16-layers", str(retained), backend=backend))
        memory = row["paged_kv_memory"]
        assert memory["quantized_kv_layers"] == int(retained == 3)
        assert memory["fp16_kv_layers"] == int(retained == 4)
        assert (memory["resident_code_bytes"] > 0) == (retained == 3)
        assert (memory["resident_key_center_bytes"] > 0) == (retained == 3)
        assert row["last_prefill_packed_token_range"] == ([4, 132] if retained == 3 else [0, 0])


@METAL
def test_fp32_prefill_inputs_recover_centered_hybrid_predictions(native_cli, tmp_path):
    model = write_tiny_qwen35(tmp_path / "hybrid", TinyQwen35Spec(num_hidden_layers=4, seed=9))
    tokens = (31 * np.arange(1030) + 17) % 500
    expected = Qwen35Reference.load(model).logits(tokens, paged_kv=PagedKvReference(2, center_keys=True))[1024:]
    path = tmp_path / "metal.f32"
    args = cli_args(native_cli, "logits", model, "tq2_5", "--tokens", tokens_argument(tokens),
                    "--prefill", "1025", "--prefill-chunk", "128", "--out", str(path),
                    "--kv-center-keys", "--prefill-f32-inputs", backend="metal", max_context=len(tokens))
    invoke(args)
    actual = np.fromfile(path, np.float32).reshape(expected.shape)
    assert expected[1].argmax() == 350
    np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=np.max(abs(expected)) * 0.002)


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
def test_page_memory_in_generate_and_bench(native_cli, dense_model, backend):
    prompt = tokens_argument(np.arange(196) % 97 + 4)
    flags = ("--tokens", prompt, "--max-new", "2", "--prefill-chunk", "16")
    generate = invoke(cli_args(native_cli, "generate", dense_model, "tq3_5", *flags, backend=backend))
    bench = invoke(cli_args(native_cli, "bench", dense_model, "tq3_5", *flags,
                            "--warmups", "0", "--repetitions", "1", backend=backend))
    for row in (generate, bench["repetitions"][0]):
        m = row["paged_kv_memory"]
        # 197 committed rows. The sink has 4, one sealed page is packed,
        # two are FP16, and one private row follows the last sealed page.
        raw_row = 2 * 64 * 2 * 2
        packed_row = 2 * (12 + 2 * 64 * 3 // 8 + 64 // 8)
        assert m["fp16_equivalent_bytes"] == 197 * raw_row
        assert m["resident_page_payload_bytes"] == 132 * raw_row + 64 * packed_row
        assert m["resident_fp16_row_bytes"] == 132 * raw_row
        assert m["resident_code_bytes"] == 64 * 2 * (2 * 3 + 1) * 64 // 8
        assert m["resident_norm_bytes"] == 64 * 2 * 12
        assert m["resident_key_center_bytes"] == 0
        assert m["resident_page_allocation_bytes"] == (1 + 1 + 2 * 2) * 16384
        assert m["private_row_allocation_bytes"] == raw_row and m["spilled_payload_bytes"] == 0
        assert m["cache_peak_page_bytes"] >= m["cache_live_page_bytes"] >= m["resident_page_allocation_bytes"]


@pytest.mark.parametrize("mode,element_bytes", [("f16", 4), ("paged-f16", 2)])
def test_terminal_cpu_prefill_reads_only_last_query(native_cli, tmp_path, mode, element_bytes):
    spec = TinyDenseSpec(model_type="qwen3", num_hidden_layers=1, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=64, seed=342)
    model = write_tiny_dense(tmp_path / "terminal", spec)
    prompt = np.random.default_rng(357).integers(4, spec.vocab_size, 231).tolist()
    run = invoke(cli_args(native_cli, "profile", model, mode, "--tokens", tokens_argument(prompt),
                          "--prefill-chunk", "32", "--max-new", "2", "--warmups", "0"))
    sections = {row["name"]: row for row in run["prefill"]["sections"]}
    assert sections["rope_kv"]["calls"] > 1
    assert sections["attention"]["calls"] == 1
    # Logical traffic for one Q and output, plus every visible K and V.
    assert sections["attention"]["bytes"] == spec.head_dim * (
        8 * spec.num_attention_heads + 2 * element_bytes * len(prompt) * spec.num_key_value_heads)
    ref = LlamaFamilyReference.load(model)
    cache = PagedKvReference(0)
    for predicted in run["tokens"]:
        assert predicted == ref.logits(prompt, paged_kv=cache)[-1].argmax()
        prompt.append(predicted)


@METAL
@pytest.mark.parametrize("mode", ["paged-f16", "tq2_5", "tq3_5"])
@pytest.mark.parametrize("family", ["dense", "hybrid"])
def test_four_live_metal_pages(native_cli, dense_model, tmp_path, mode, family):
    model = dense_model if family == "dense" else write_tiny_qwen35(
        tmp_path / "hybrid", TinyQwen35Spec(num_hidden_layers=2, full_attention_interval=2))
    rng = np.random.default_rng(35)
    prefix = rng.integers(4, 200, 219).tolist()
    prompts = [prefix + rng.integers(4, 200, n).tolist() for n in (0, 7, 66, 77)]
    path = tmp_path / "prompts"
    path.write_text("\n".join(tokens_argument(row) for row in prompts))
    out = tmp_path / "batched.f32"
    layout = "standard" if mode == "paged-f16" else "channel-keys-corrected-values"
    row = invoke(cli_args(native_cli, "generate-batch", model, mode, "--prompts-file", str(path),
                          "--prefill-chunk", "32", "--max-new", "4", "--out", str(out),
                          "--reuse-paged-prefix", "1", "--kv-page-layout", layout,
                          *(("--kv-fp16-tail", "32") if mode != "paged-f16" else ()), backend="metal"))
    assert row["paged_batch_forward"] == "serial"
    assert max(row["reused_prefix_tokens"][1:]) >= 64
    assert 0 < row["cache_live_page_bytes"] < row["sequence_page_bytes_sum"]
    batch = np.fromfile(out, np.float32).reshape(3, 4, -1)
    for i, prompt in enumerate(prompts):
        emitted = row["tokens"][i]
        single = logits(native_cli, model, mode, prompt + emitted[:-1], len(prompt), 32,
                        tmp_path / "single.f32", backend="metal", layout=layout, tail=32 if mode != "paged-f16" else None)
        assert single.argmax(axis=1).tolist() == emitted
        np.testing.assert_allclose(batch[:, i], single[1:], rtol=0, atol=2e-4 * np.abs(single).max())


@METAL
def test_paged_batch_retries_after_one_lane_exceeds_budget(native_cli, tmp_path):
    model = write_tiny_qwen35(tmp_path / "model", TinyQwen35Spec(num_hidden_layers=2, full_attention_interval=2))
    subprocess.run([native_cli.with_name("lokahi_kv_paged_tests"), "--paged-batch-retry", model], check=True)
