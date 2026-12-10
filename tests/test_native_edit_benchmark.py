import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from benchmarks import benchmark_native_edit as edit
from benchmarks.compare_native_edit import compare, edit_hunk_range
from benchmarks.benchmark_native_edit import FIX, TARGET, prepared_prompt, score
from benchmarks.benchmark_native_retrieval import digest
from lokahi.fixtures.chat_model import write_tiny_chat_model
from lokahi.lab import system


def test_edit_scorer_requires_exact_single_file_change(tmp_path):
    parent = b"before\nold\nafter\n"
    expected = b"before\nnew\nafter\n"
    patch = f"--- a/{TARGET}\n+++ b/{TARGET}\n@@ -1,3 +1,3 @@\n before\n-old\n+new\n after\n"
    assert score(f"```diff\n{patch}```", parent, expected, tmp_path)["exact_file_match"]
    wrong = score(patch.replace("+new", "+different"), parent, expected, tmp_path)
    assert wrong["applies"] and not wrong["exact_file_match"]
    changed_mode = f"diff --git a/{TARGET} b/{TARGET}\nold mode 100644\nnew mode 100755\n" + patch
    chmod = score(changed_mode, parent, expected, tmp_path)
    assert chmod["applies"] and not chmod["exact_file_match"]
    assert not score(patch.replace(TARGET, "other.mm"), parent, expected, tmp_path)["applies"]
    assert not score("This is some prose.", parent, expected, tmp_path)["applies"]


def test_hunk_range_includes_tokens_crossing_each_boundary():
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"ab": 0, "cd": 1, "ef": 2}))
    tok.decoder = tokenizers.decoders.Fuse()
    assert edit_hunk_range(tok, [0, 1, 2], "bcde") == [0, 3]
    assert edit_hunk_range(tok, [0, 1, 2], "cd") == [1, 2]
    assert edit_hunk_range(tok, [0, 1, 2], "zz") is None
    assert edit_hunk_range(tok, [0, 1, 0, 1], "bc") is None


def test_edit_comparison_checks_layout_and_packed_hunk_coverage(native_cli, tmp_path, monkeypatch, full_vocab_chat_model):
    tokenizer = pytest.importorskip("tokenizers").Tokenizer.from_file(str(full_vocab_chat_model / "tokenizer.json"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(edit, "OUTPUT_TOKENS", 3)
    parent = edit.git("show", f"{FIX}^:{TARGET}").decode().splitlines(keepends=True)
    context = "".join(parent[65:71])
    prefix = "Source excerpt\n"
    ids = tokenizer.encode(prefix + context + "End of excerpt\n", add_special_tokens=False).ids
    start, end = len(prefix.encode()), len((prefix + context).encode())
    monkeypatch.setattr(edit, "prepared_prompt", lambda *_: (ids, False, {}))
    out = tmp_path / "rows"
    monkeypatch.setattr(sys, "argv", [
        "edit", "--native-cli", str(native_cli), "--model", str(full_vocab_chat_model), "--prepared-dir", str(tmp_path),
        "--length", str(len(ids)), "--output-dir", str(out), "--backend", "cpu", "--threads", "1",
        "--modes", "f16", "tq2_5", "--kv-page-layout", "channel-keys-corrected-values",
    ])
    edit.main()
    fp16, packed = out / "f16-draft0.json", out / "tq2_5-draft0.json"
    tok_path = full_vocab_chat_model / "tokenizer.json"
    report = compare(fp16, [packed], tok_path)
    assert report["reference_reported_kv_cache"] == "f16"
    assert report["hunk_context_token_range"] == [start, end]
    row, = report["rows"]
    assert row["kv_page_layout"] == "channel-keys-corrected-values" and row["reported_kv_cache"] == "tq2_5"
    lo, hi = row["last_prefill_packed_token_range"]
    assert lo <= start < hi < end and row["hunk_context_tokens_on_packed_pages"] == hi - start
    raw_path = packed.with_suffix(".raw.json")
    original = json.loads(raw_path.read_text())
    saved = json.loads(packed.read_text())
    for change, message in [
        ({"kv_cache": "tq3_5"}, "decoder cache mode"),
        ({"kv_page_layout": "channel-keys"}, "requested page layout"),
        ({"paged_kv_memory": {**original["paged_kv_memory"], "resident_value_correction_bytes": 0}},
         "lack the requested value corrections"),
        ({"paged_kv_memory": {**original["paged_kv_memory"], "resident_value_correction_bytes": -1}},
         "invalid native sequence KV counter"),
        ({"last_prefill_packed_token_range": [4, hi - 1]}, "complete packed pages"),
    ]:
        raw_path.write_text(json.dumps({**original, **change}))
        packed.write_text(json.dumps({**saved, "raw_sha256": digest(raw_path)}))
        with pytest.raises(ValueError, match=message):
            compare(fp16, [packed], tok_path)
    # Archived runtimes can predate both the range and the explicit cache name.
    raw_path.write_text(json.dumps({k: v for k, v in original.items() if k not in ("kv_cache", "last_prefill_packed_token_range")}))
    packed.write_text(json.dumps({**saved, "raw_sha256": digest(raw_path)}))
    legacy, = compare(fp16, [packed], tok_path)["rows"]
    assert legacy["reported_kv_cache"] is None and legacy["hunk_context_tokens_on_packed_pages"] is None


def test_prepared_prompt_replays_only_the_pinned_token_stream(tmp_path):
    model = tmp_path / "checkpoint"
    model.mkdir()
    tokenizer = model / "tokenizer.json"
    tokenizer.write_text("{}")
    control = tmp_path / "control.tokens"
    control.write_text("1\n2\n")
    long_prompt = tmp_path / "prompt-4.tokens"
    long_prompt.write_text("1\n3\n4\n2\n")
    manifest = {"fix": FIX, "parent": "parent", "target": TARGET, "model_revision": model.name,
                "tokenizer_sha256": {tokenizer.name: digest(tokenizer)}, "disable_thinking": True,
                "format_example": True, "short_control": {"tokens": 2, "prompt_sha256": digest(control)},
                "workloads": {"4": {"prompt_sha256": digest(long_prompt), "sources": [{"path": "ctx.cpp"}]}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for n, expected in ((2, [1, 2]), (4, [1, 3, 4, 2])):
        ids, thinking_disabled, info = prepared_prompt(tmp_path, n, model, "parent", False)
        assert ids == expected and thinking_disabled and info["format_example"]
    long_prompt.write_text("1\n4\n3\n2\n")
    with pytest.raises(ValueError, match="token hash mismatch"):
        prepared_prompt(tmp_path, 4, model, "parent", True)
    tokenizer.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="different tokenizer"):
        prepared_prompt(tmp_path, 2, model, "parent", True)


def test_edit_generation_records_host_pressure_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cli = tmp_path / "cli"
    cli.touch()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"max_position_embeddings": 1024}')
    out = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", [
        "edit", "--model", str(model), "--native-cli", str(cli), "--length", "2",
        "--prepared-dir", str(tmp_path), "--output-dir", str(out), "--modes", "paged-f16",
    ])
    monkeypatch.setattr(edit, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(edit, "prepared_prompt", lambda *_: ([4, 5], False, {}))
    monkeypatch.setattr(edit.shutil, "disk_usage", lambda _: SimpleNamespace(free=edit.RESERVE))
    # This check concerns the generation boundary. Supply the already-verified patch controls.
    monkeypatch.setattr(edit, "git", lambda *_: b"check_fragment_layout(device_")
    monkeypatch.setattr(edit, "score", lambda patch, *_: {"applies": True, "exact_file_match": "device_" in patch})

    monkeypatch.setattr(system, "command", lambda _: "System-wide memory free percentage: 19%")
    with pytest.raises(ValueError, match="19% free"):
        edit.main()
    assert json.loads((out / "paged-f16-draft0.failure.json").read_text()) == {
        "mode": "paged-f16", "max_draft": 0, "prompt_sha256": digest(out / "prompt.tokens"),
        "error_type": "ValueError", "error": "current memory pressure is unsafe: 19% free, below the 20% threshold",
    }
    assert not (out / "summary.json").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="native mapped KV pages require macOS")
def test_edit_runner_observes_file_backed_fp16(native_cli, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(edit, "OUTPUT_TOKENS", 3)
    ids = [4 + i % 100 for i in range(129)]
    monkeypatch.setattr(edit, "prepared_prompt", lambda *_: (ids, False, {}))
    model = write_tiny_chat_model(tmp_path / "model")
    backing = tmp_path / "backing"
    backing.mkdir(mode=0o700)
    raw = []
    for mapped in (False, True):
        out = tmp_path / f"result-{mapped}"
        args = ["edit", "--native-cli", str(native_cli), "--model", str(model), "--output-dir", str(out),
                "--backend", "cpu", "--threads", "1", "--length", "129", "--prepared-dir", str(tmp_path),
                "--modes", "paged-f16", "--prefill-chunk", "64"]
        if mapped:
            args.extend(["--kv-backing-dir", str(backing), "--trace-prefill"])
        monkeypatch.setattr(sys, "argv", args)
        edit.main()
        row, = json.loads((out / "summary.json").read_text())
        raw.append(json.loads((out / "paged-f16-draft0.raw.json").read_text()))
        assert (row["mapped_fp16_page_bytes"] > 0) == mapped
        assert row["mapped_fp16_page_bytes"] == raw[-1]["paged_kv_memory"]["mapped_fp16_page_bytes"]
        trace = out / "paged-f16-draft0.prefill.jsonl"
        if mapped:
            samples = [json.loads(line) for line in trace.read_text().splitlines()]
            assert [s["completed_prompt_tokens"] for s in samples] == [64, 128, 129]
            assert all(s["process_footprint_bytes"] > 0 for s in samples)
        else:
            assert not trace.exists()
    assert raw[0]["tokens"] == raw[1]["tokens"]
    assert not list(backing.iterdir())


def test_independent_edit_rows_match_combined_generation(native_cli, tmp_path, monkeypatch, full_vocab_chat_model):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(edit, "OUTPUT_TOKENS", 4)
    ids = [4 + i % 31 for i in range(213)]
    monkeypatch.setattr(edit, "prepared_prompt", lambda *_: (ids, False, {}))
    model = full_vocab_chat_model
    args = ["edit", "--native-cli", str(native_cli), "--model", str(model), "--length", str(len(ids)),
            "--backend", "cpu", "--threads", "1", "--prepared-dir", str(tmp_path), "--prefill-chunk", "64"]
    for name, modes in [("baseline", ["f16"]), ("packed", ["tq2_5", "tq3_5"]), ("together", ["f16", "tq2_5", "tq3_5"])]:
        flags = ["--kv-center-keys", "--speculate", "2"] if name != "baseline" else []
        monkeypatch.setattr(sys, "argv", [*args, "--output-dir", str(tmp_path / name), "--modes", *modes, *flags])
        edit.main()
    reference = tmp_path / "baseline/f16-draft0.json"
    candidates = [tmp_path / "packed" / f"{mode}-draft{draft}.json" for mode in ("tq2_5", "tq3_5") for draft in (0, 2)]
    joined = compare(reference, candidates)
    assert len(joined["rows"]) == 4
    assert joined["verified_decoded_responses"] is False
    for path, compared in zip(candidates, joined["rows"], strict=True):
        standalone, combined = [json.loads((tmp_path / name / path.name).read_text()) for name in ("packed", "together")]
        assert standalone["reference_kv_cache"] is standalone["exact_tokens_with_reference"] is None
        assert standalone["exact_tokens_with_f16"] is None
        assert standalone["response"] == combined["response"]
        raw = json.loads(path.with_suffix(".raw.json").read_text())
        assert raw["paged_kv_memory"]["resident_key_center_bytes"] > 0
        assert raw["tokens"] == json.loads((tmp_path / "together" / path.with_suffix(".raw.json").name).read_text())["tokens"]
        for key in ("mode", "max_draft", "exact_file_match", "exact_tokens_with_reference"):
            assert compared[key] == combined[key]
    with pytest.raises(ValueError, match="greedy FP16"):
        compare(candidates[0], [reference])
    manifest_path = tmp_path / "packed/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "prefill_chunk": 32}))
    with pytest.raises(ValueError, match="prefill_chunk"):
        compare(reference, candidates)
    missing_prefill = {key: value for key, value in manifest.items() if key != "prefill_chunk"}
    manifest_path.write_text(json.dumps(missing_prefill))
    with pytest.raises(ValueError, match="unmatched edit setting prefill_chunk"):
        compare(reference, candidates)
    manifest_path.write_text(json.dumps(manifest))
    same_run = tmp_path / "together"
    shared = same_run / "manifest.json"
    legacy = json.loads(shared.read_text())
    del legacy["prefill_chunk"]
    shared.write_text(json.dumps(legacy))
    assert len(compare(same_run / reference.name, [same_run / candidates[0].name])["rows"]) == 1
    saved_row = candidates[0].read_text()
    changed = json.loads(saved_row)
    changed["response"] = edit.git("diff", "--no-color", FIX + "^", FIX, "--", TARGET).decode()
    candidates[0].write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="patch score differs"):
        compare(reference, candidates)
    raw_path = candidates[0].with_suffix(".raw.json")
    saved_raw = raw_path.read_bytes()
    candidates[0].write_text(saved_row)
    raw_path.write_text("{}")
    with pytest.raises(ValueError, match="generation hash mismatch"):
        compare(reference, candidates)
    raw_path.write_bytes(saved_raw)
    pytest.importorskip("tokenizers")
    tokenizer = model / "tokenizer.json"
    changed.update(applies=True, exact_file_match=True)
    candidates[0].write_text(json.dumps(changed))
    assert compare(reference, candidates)["rows"][0]["exact_file_match"]
    with pytest.raises(ValueError, match="differs from decoded generation"):
        compare(reference, candidates, tokenizer)
    candidates[0].write_text(saved_row)
    verified = compare(reference, candidates, tokenizer)
    assert verified["verified_decoded_responses"] and verified["tokenizer_sha256"] == digest(tokenizer)
    assert verified["rows"] == joined["rows"]
    with pytest.raises(ValueError, match="tokenizer differs"):
        compare(reference, candidates, model / "config.json")
    bad_ids = json.loads(raw_path.read_text())
    bad_ids["tokens"][-1] = 2**31 - 1
    raw_path.write_text(json.dumps(bad_ids))
    candidates[0].write_text(json.dumps({**json.loads(saved_row), "raw_sha256": digest(raw_path)}))
    with pytest.raises(ValueError, match="unknown token ID"):
        compare(reference, candidates, tokenizer)
