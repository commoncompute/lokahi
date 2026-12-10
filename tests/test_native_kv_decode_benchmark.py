import json
import os
import platform
import subprocess

import numpy as np
import pytest

from benchmarks.benchmark_native_kv_decode import summarize
from lokahi.fixtures import TinyDenseSpec, TinyQwen35Spec, write_tiny_dense, write_tiny_qwen35
from lokahi.fixtures.chat_model import write_tiny_chat_model


def timed_top_ids(rows, mode):
    return [token for row in rows if row["type"] == "decode" and row["mode"] == mode
            for token in row["top1_ids"]]


@pytest.fixture
def worker(native_cli):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        pytest.skip("Apple Silicon worker")
    build = native_cli.parent
    if not (build / "CMakeCache.txt").is_file():
        pytest.skip("requires a native build with the optional benchmark target")
    if "LOKAHI_METAL:BOOL=OFF" in (build / "CMakeCache.txt").read_text():
        pytest.skip("benchmark target requires the macOS Metal build")
    subprocess.run(["cmake", "--build", build, "--target", "lokahi_kv_decode_bench"], check=True, capture_output=True)
    return build / "lokahi_kv_decode_bench"


def test_native_kv_timed_blocks_follow_full_prefill(native_cli, worker, tmp_path):
    model = write_tiny_chat_model(tmp_path / "tiny")
    config = json.loads((model / "config.json").read_text())
    # Two FP16 vectors per KV head in each physical layer of this fixture.
    row_bytes = 2 * 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"]
    tokens = tmp_path / "tokens"
    tokens.write_text("\n".join(str(4 + i % 200) for i in range(348)))

    def timed_logits(mode):
        dest = tmp_path / f"{mode}.f32"
        args = [native_cli, "logits", "--model", model, "--backend", "cpu", "--threads", "1",
                "--max-context", "348", "--prefill", "256", "--prefill-chunk", "512",
                "--kv-cache", mode, "--tokens-file", tokens, "--out", dest]
        if mode != "f16":
            args.append("--kv-center-keys")
        info = json.loads(subprocess.check_output(args, text=True))
        # The CLI includes the prefill logit row and the twelve warmup rows.
        return np.fromfile(dest, np.float32).reshape(info["rows"], info["vocab_size"])[13:]

    reference = timed_logits("f16")
    for replica, packed in ((0, "tq2_5"), (1, "tq3_5")):
        raw = subprocess.check_output([worker, model, tokens, "256", str(replica), "cpu", packed], text=True, cwd=tmp_path)
        rows = [json.loads(line) for line in raw.splitlines()]
        result = summarize(rows, 256, replica, "cpu", packed)
        assert result["prefill_f32_inputs"] is False
        matrix_rows = [{**row} for row in rows]
        matrix_rows[0].update(backend="metal", paged_matrix_attention=True)
        for count in (None, 0):
            if count is not None:
                matrix_rows[-1]["timed_matrix_dispatches"] = count
            with pytest.raises(ValueError, match="did not dispatch"):
                summarize(matrix_rows, 256, replica, "metal", packed, paged_matrix=True)
        matrix_rows[-1]["timed_matrix_dispatches"] = 80
        assert summarize(matrix_rows, 256, replica, "metal", packed, paged_matrix=True)["timed_matrix_dispatches"] == 80
        pair_rows = [dict(row) for row in rows]
        pair_rows[0].update(backend="metal", paged_paired_heads=True)
        for count in (None, 0, True):
            pair_rows[-1]["timed_paired_head_dispatches"] = count
            with pytest.raises(ValueError, match="did not dispatch"):
                summarize(pair_rows, 256, replica, "metal", packed, paired_heads=True)
        pair_rows[-1]["timed_paired_head_dispatches"] = 80
        assert summarize(pair_rows, 256, replica, "metal", packed, paired_heads=True)["timed_paired_head_dispatches"] == 80
        with pytest.raises(ValueError, match="protocol differs"):
            summarize(rows, 256, replica, "cpu", packed, prefill_f32_inputs=True)
        assert (result["timed_start"], result["timed_end_exclusive"]) == (268, 348)
        packed_prefill = next(row for row in rows if row["type"] == "prefill" and row["mode"] == packed)
        seconds = {row["mode"]: row["seconds"] for row in rows if row["type"] == "prefill"}
        assert result["prefill_seconds"] == seconds
        assert result["prefill_tok_s"] == {mode: 256 / duration for mode, duration in seconds.items()}
        memory = result["packed_kv_at_prefill_end"]
        assert memory == packed_prefill["paged_kv_memory"]
        assert memory["fp16_equivalent_bytes"] == 256 * row_bytes
        assert memory["fp16_equivalent_bytes"] > memory["resident_page_payload_bytes"] > 0
        assert memory["cache_live_page_bytes"] >= memory["resident_page_allocation_bytes"] > 0
        assert memory["private_row_allocation_bytes"] > 0
        # An earlier worker did not emit per-page counters.
        del packed_prefill["paged_kv_memory"]
        assert "packed_kv_at_prefill_end" not in summarize(rows, 256, replica, "cpu", packed)
        assert result["top1_matches_of_80"]["f16"] == 80
        assert len(result["vs_f16"]["paired_ratios"]) == 10
        actual = timed_logits(packed)
        picks = actual.argmax(axis=1)
        winners = reference.argmax(axis=1)
        for mode, expected in (("f16", winners), (packed, picks)):
            assert timed_top_ids(rows, mode) == expected.tolist()
        assert all("top1_ids" not in row for row in rows if row["type"] != "decode")
        different, = np.nonzero(winners != picks)
        assert different.size, "fixture must exercise a changed top token"
        disagreements = result["top1_disagreements"]
        assert [d["input_position"] for d in disagreements] == (268 + different).tolist()
        first = int(268 + different[0])
        assert result["first_disagreement_input_position_bounds"] == [first, first]
        changed = next(r for r in rows if r.get("top1_disagreements"))
        prediction = changed["top1_disagreements"][0]
        offset = prediction["input_position"] - changed["start"]
        changed["top1_ids"][offset] = prediction["f16_id"]
        with pytest.raises(ValueError, match="agreement differs from timed predictions"):
            summarize(rows, 256, replica, "cpu", packed)
        changed["top1_ids"][offset] = prediction["packed_id"]
        ids = changed.pop("top1_ids")
        with pytest.raises(ValueError, match="invalid timed top-token"):
            summarize(rows, 256, replica, "cpu", packed)
        changed["top1_ids"] = ids
        for i, d in zip(different, disagreements, strict=True):
            win, pick = winners[i], picks[i]
            assert (d["f16_id"], d["packed_id"]) == (win, pick)
            assert d["f16_gap"] == pytest.approx(float(reference[i, win]) - float(reference[i, pick]))
            assert d["packed_gap"] == pytest.approx(float(actual[i, pick]) - float(actual[i, win]))
        trace_blocks = [r for r in rows if "top1_disagreements" in r]
        assert len(trace_blocks) == 10
        disagreements[0]["input_position"] = 267
        with pytest.raises(ValueError, match="invalid token disagreement trace"):
            summarize(rows, 256, replica, "cpu", packed)
        disagreements[0]["input_position"] = first
        del trace_blocks[0]["top1_disagreements"]
        with pytest.raises(ValueError, match="incomplete token disagreement trace"):
            summarize(rows, 256, replica, "cpu", packed)
        for block in trace_blocks[1:]:
            del block["top1_disagreements"]
        legacy = summarize(rows, 256, replica, "cpu", packed)
        assert "top1_disagreements" not in legacy
        assert legacy["first_disagreement_input_position_bounds"] == [first, first]
        for row in rows:
            row.pop("top1_ids", None)
        legacy = summarize(rows, 256, replica, "cpu", packed)
        bounds = legacy["first_disagreement_input_position_bounds"]
        assert bounds[0] <= first <= bounds[1]
        next(row for row in rows if row["type"] == "decode")["start"] -= 92
        with pytest.raises(ValueError, match="unmatched decode position"):
            summarize(rows, 256, replica, "cpu", packed)
        packed_prefill["seconds"] = 0
        with pytest.raises(ValueError, match="invalid prefill timing"):
            summarize(rows, 256, replica, "cpu", packed)


requires_metal = pytest.mark.skipif("metal" not in os.environ.get("LOKAHI_TEST_BACKENDS", "").split(","),
                                    reason="Metal backend required")


@pytest.mark.parametrize(("layout", "mode", "replica"), [
    ("channel-keys", "tq2_5", 0), ("channel-keys-corrected-values", "tq3_5", 1),
])
def test_worker_confirms_packed_layout(worker, tmp_path, layout, mode, replica):
    model = write_tiny_chat_model(tmp_path / "model")
    tokens = tmp_path / "tokens"
    tokens.write_text(" ".join(str(i % 200 + 4) for i in range(348)))
    argv = [worker, model, tokens, "256", str(replica), "cpu", mode, "--kv-page-layout", layout]
    rows = [json.loads(line) for line in subprocess.check_output(argv, text=True).splitlines()]
    report = summarize(rows, 256, replica, "cpu", mode, page_layout=layout)
    assert report["kv_page_layout"] == layout
    memory = report["packed_kv_at_prefill_end"]
    assert memory["resident_key_center_bytes"] > 0
    assert (memory.get("resident_value_correction_bytes", 0) > 0) == (layout == "channel-keys-corrected-values")
    reordered = [json.loads(line) for line in subprocess.check_output([*argv, "--layer-major"], text=True).splitlines()]
    packed_prefill = next(row for row in reordered if row["type"] == "prefill" and row["mode"] == mode)
    assert packed_prefill["paged_layer_major"] and packed_prefill["paged_kv_memory"] == memory
    for arm in ("f16", mode):
        original_ids = timed_top_ids(rows, arm)
        assert len(original_ids) == 80
        assert timed_top_ids(reordered, arm) == original_ids
    with pytest.raises(subprocess.CalledProcessError) as exc:
        subprocess.run([*argv, "--channel-words"], check=True, capture_output=True, text=True)
    assert "requires Metal" in exc.value.stderr
    # A requested kernel must actually dispatch inside the timed region.
    word_rows = [dict(row) for row in rows]
    word_rows[0].update(backend="metal", paged_channel_words=True)
    for count in (None, 0, True):
        word_rows[-1]["timed_channel_word_dispatches"] = count
        with pytest.raises(ValueError, match="did not dispatch"):
            summarize(word_rows, 256, replica, "metal", mode, page_layout=layout, channel_words=True)
    packed = next(row for row in rows if row["type"] == "prefill" and row["mode"] == mode)
    del packed["kv_page_layout"]
    with pytest.raises(ValueError, match="prefill cache did not confirm"):
        summarize(rows, 256, replica, "cpu", mode, page_layout=layout)


@pytest.mark.parametrize(("backend", "f32_inputs", "orthogonal"), [
    ("cpu", False, False), ("cpu", False, True), pytest.param("metal", False, False, marks=requires_metal),
    pytest.param("metal", True, False, marks=requires_metal),
])
def test_profile_next_separates_hybrid_recurrence(native_cli, worker, tmp_path, backend, f32_inputs, orthogonal):
    spec = TinyQwen35Spec(num_hidden_layers=4, full_attention_interval=4)
    model = write_tiny_qwen35(tmp_path / "hybrid", spec)
    ids = np.random.default_rng(62).integers(4, spec.vocab_size, 349)
    tokens = tmp_path / "tokens"
    tokens.write_text("\n".join(map(str, ids)))
    for replica, packed in ((0, "tq2_5"), (1, "tq3_5")):
        args = [worker, model, tokens, "256", str(replica), backend, packed]
        precision = ["--prefill-f32-inputs"] if f32_inputs else []
        sketch = ["--kv-orthogonal-sketch"] if orthogonal else []
        stages = ["--packed-stages"] if backend == "metal" and f32_inputs else []
        raw = subprocess.check_output([*args, *precision, *sketch, "--profile-next", *stages], text=True, cwd=tmp_path)
        rows = [json.loads(line) for line in raw.splitlines()]
        options = {"profile_input": int(ids[-1]), "prefill_f32_inputs": f32_inputs, "orthogonal_sketch": orthogonal}
        result = summarize(rows, 256, replica, backend, packed, **options)
        assert result["timed_end_exclusive"] == 348 and rows[-1]["end"] == 349
        assert result["prefill_f32_inputs"] == f32_inputs
        timed_logits = {}
        for mode, profile in result["post_timing_profile"].items():
            parts = {s["name"]: s for s in profile["sections"]}
            assert parts["gdn_recurrence"]["calls"] == 3 and parts["gdn_recurrence"]["bytes_complete"]
            stage_names = {"packed_query", "packed_page_scan", "packed_combine"}
            if stages and mode == packed:
                assert profile["packed_stages"] is True and "attention" not in parts
                for name in stage_names:
                    assert parts[name]["calls"] == 1 and parts[name]["bytes_complete"] is False
            else:
                assert "packed_stages" not in profile and stage_names.isdisjoint(parts)
                assert parts["attention"]["calls"] == 1 and parts["attention"]["bytes_complete"] == (mode == "f16")
            dest = tmp_path / f"{mode}.f32"
            cli = [native_cli, "logits", "--model", model, "--backend", backend, "--threads", "1",
                   "--max-context", "349", "--prefill", "256", "--prefill-chunk", "512", "--kv-cache", mode,
                   "--tokens-file", tokens, "--out", dest, "--prefill-f32-inputs", str(int(f32_inputs))]
            if mode != "f16":
                cli.extend(["--kv-center-keys", *sketch])
            info = json.loads(subprocess.check_output(cli, text=True))
            logits = np.fromfile(dest, np.float32).reshape(info["rows"], info["vocab_size"])
            assert profile["top_id"] == logits[-1].argmax()
            timed_logits[mode] = logits[13:-1]
        # Each arm must use the same precision as its standalone CLI run.
        delta = np.abs(timed_logits["f16"] - timed_logits[packed])
        blocks = [r for r in rows if r["type"] == "decode" and r["mode"] == packed]
        np.testing.assert_allclose([r["max_abs_logit_error"] for r in blocks],
                                   delta.reshape(10, 8, -1).max(axis=(1, 2)), atol=1e-6, rtol=1e-5)
        with pytest.raises(ValueError, match="incomplete post-timing profile"):
            summarize(rows[:-2] + rows[-1:], 256, replica, backend, packed, **options)
        rows[-2]["input_position"] -= 1
        with pytest.raises(ValueError, match="unmatched diagnostic"):
            summarize(rows, 256, replica, backend, packed, **options)
        if orthogonal:
            next(r for r in rows if r["type"] == "prefill" and r["mode"] == packed).pop("kv_orthogonal_sketch")
            with pytest.raises(ValueError, match="confirm the requested key sketch"):
                summarize(rows, 256, replica, backend, packed, **options)


@pytest.mark.parametrize(("backend", "flags"), [("cpu", ["--profile-next"]), ("metal", [])])
def test_worker_stage_profile_requires_post_timing_metal(worker, tmp_path, backend, flags):
    args = [worker, tmp_path / "model", tmp_path / "tokens", "256", "0", backend, "tq2_5", *flags, "--packed-stages"]
    result = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode and "--packed-stages requires --profile-next and the Metal backend" in result.stderr


@pytest.mark.parametrize("layout", ["standard", "channel-keys", "channel-keys-corrected-values"])
def test_worker_rejects_cpu_paired_heads(worker, tmp_path, layout):
    args = [worker, tmp_path / "model", tmp_path / "tokens", "256", "0", "cpu", "tq2_5",
            "--kv-page-layout", layout, "--paired-heads"]
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode and "paired heads require Metal" in result.stderr


@requires_metal
@pytest.mark.parametrize("layout", ["standard", "channel-keys-corrected-values"])
@pytest.mark.parametrize("mode", ["tq2_5", "tq3_5"])
def test_worker_confirms_paired_head_dispatch(worker, tmp_path, mode, layout):
    spec = TinyDenseSpec(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=64, seed=19)
    model = write_tiny_dense(tmp_path / "model", spec)
    tokens = tmp_path / "tokens"
    tokens.write_text(" ".join(map(str, np.random.default_rng(73).integers(4, spec.vocab_size, 348))))
    argv = [worker, model, tokens, "256", "0", "metal", mode, "--kv-page-layout", layout]
    outputs = []
    for paired in (False, True):
        raw = subprocess.check_output([*argv, *(["--paired-heads"] if paired else [])], text=True)
        rows = [json.loads(line) for line in raw.splitlines()]
        assert rows[0].get("paged_paired_heads", False) is paired
        assert rows[-1]["type"] == "complete" and rows[-1]["end"] == 348
        assert rows[-1].get("timed_paired_head_dispatches", 0) == (80 * spec.num_hidden_layers if paired else 0)
        report = summarize(rows, 256, 0, "metal", mode, page_layout=layout, paired_heads=paired)
        assert report.get("timed_paired_head_dispatches", 0) == rows[-1].get("timed_paired_head_dispatches", 0)
        outputs.append(rows)
    for arm in ("f16", mode):
        baseline = timed_top_ids(outputs[0], arm)
        assert len(baseline) == 80 and timed_top_ids(outputs[1], arm) == baseline
    errors = [[r["max_abs_logit_error"] for r in rows if r["type"] == "decode" and r["mode"] == mode]
              for rows in outputs]
    np.testing.assert_allclose(*errors, rtol=2e-5, atol=2e-5)


@requires_metal
@pytest.mark.parametrize("replica,packed", [(0, "tq2_5"), (1, "tq3_5")])
def test_shared_metal_weights_preserve_both_arms(worker, tmp_path, replica, packed):
    model = write_tiny_qwen35(tmp_path / "model", TinyQwen35Spec(num_hidden_layers=2, full_attention_interval=2))
    tokens = tmp_path / "tokens"
    tokens.write_text("\n".join(map(str, np.random.default_rng(293).integers(4, 200, 348))))
    args = [worker, model, tokens, "256", str(replica), "metal", packed]
    def run(extra):
        return [json.loads(line) for line in subprocess.check_output([*args, *extra], text=True).splitlines()]
    separate = run([])
    shared = run(["--share-weights"])
    for mode in ("f16", packed):
        assert timed_top_ids(shared, mode) == timed_top_ids(separate, mode)
    result = summarize(shared, 256, replica, "metal", packed, share_weights=True)
    assert result["shared_device_weight_bytes"] > 0
    assert result["top1_disagreements"] == summarize(separate, 256, replica, "metal", packed)["top1_disagreements"]
