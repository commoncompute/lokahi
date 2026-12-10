import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmarks import benchmark_native_retrieval as runner
from benchmarks.benchmark_native_retrieval import cases
from benchmarks.mlx_retrieval_reference import first_token_scores


def test_first_token_probe_scores_ties_and_low_probability_candidates():
    import math

    rows = first_token_scores([1000.0, 997.0, 1000.0], [2, 1, 0])
    assert [r["id"] for r in rows] == [0, 2, 1]
    assert [r["logit_gap_to_best"] for r in rows] == [0.0, 0.0, 3.0]
    assert sum(math.exp(r["log_probability"]) for r in rows) == pytest.approx(1.0)
    assert rows[1]["log_probability"] - rows[2]["log_probability"] == pytest.approx(3.0)
    with pytest.raises(ValueError, match="finite"):
        first_token_scores([0, float("nan")], [])


def test_packed_and_reference_pass_different_pairs():
    def scores(answers):
        return [{"pair": i, "target_present": present, "correct": correct}
                for i, pair in enumerate(answers)
                for present, correct in zip((True, False), pair, strict=True)]

    reference = scores([(True, False), (True, True)])
    packed = scores([(True, True), (False, True)])
    assert runner.score_retrieval_pairs(packed, reference) == {
        "complete_pairs": 2, "incomplete_pairs": 0, "both_correct": 1,
        "reference_both_correct": 1, "reference_correct_pairs_recovered": 0,
    }
    with pytest.raises(ValueError, match="duplicate"):
        runner.score_retrieval_pairs(packed + packed[:1], reference)


def test_absent_control_changes_only_the_queried_record():
    from benchmarks.compare_native_retrieval import verify_register_pair

    def tokenize(texts):
        return [list(text.encode()) for text in texts]

    def render(text):
        return "<user>" + text + "</user>"

    shapes = ([512, 1024], [10, 90])
    ordinary = list(cases(tokenize, render, *shapes))
    paired = list(cases(tokenize, render, *shapes, include_absent=True))
    tokenizer = SimpleNamespace(decode=lambda ids, **_: bytes(ids).decode(), id_to_token=chr)
    assert len(ordinary) == 4 and len(paired) == 8
    for original, present, absent in zip(ordinary, paired[::2], paired[1::2], strict=True):
        start = present["needle_token_start"]
        end = start + present["needle_token_count"]
        assert present["tokens"] == original["tokens"]
        assert present["tokens"][:start] == absent["tokens"][:start]
        assert present["tokens"][end:] == absent["tokens"][end:]
        assert len(present["tokens"]) == len(absent["tokens"]) == present["length"]
        assert present["target_present"] and not absent["target_present"]
        assert present["pair"] == absent["pair"] and absent["answer"] == "UNKNOWN"
        assert bytes(present["tokens"][start:end]).decode() == (
            f"\nDepot {present['query_depot']} has verification code {present['answer']}.\n"
        )
        absent_text = bytes(absent["tokens"]).decode()
        assert f"Depot {present['query_depot']} has verification code" not in absent_text
        assert f"Depot {absent['record_depot']} has verification code {present['answer']}." in absent_text
        assert f"code for depot {present['query_depot']}?" in absent_text
        changed = verify_register_pair(present["tokens"], present, absent["tokens"], absent, tokenizer)
        assert changed == [i for i in range(start, end) if present["tokens"][i] != absent["tokens"][i]]
        distractor = absent["tokens"].copy()
        distractor[0] = ord("X")
        with pytest.raises(ValueError, match="outside the planted record"):
            verify_register_pair(present["tokens"], present, distractor, absent, tokenizer)
        altered = absent["tokens"].copy()
        altered[start:end] = bytes(altered[start:end]).replace(absent["record_code"].encode(), b"0000")
        with pytest.raises(ValueError, match="changed the planted verification code"):
            verify_register_pair(present["tokens"], present, altered, {**absent, "record_code": "0000"}, tokenizer)


def test_aligned_needle_moves_only_the_named_record():
    def tokenize(texts):
        return [list(t.encode()) for t in texts]

    shape = ([512, 2048], [0, 10, 50, 100])
    legacy = cases(tokenize, str, *shape, include_absent=True)
    aligned = cases(tokenize, str, *shape, include_absent=True, align_needle=True)
    shifts = []
    for old, new in zip(legacy, aligned, strict=True):
        a, b = old["needle_token_start"], new["needle_token_start"]
        count = old["needle_token_count"]
        assert new["nominal_needle_token_start"] == a
        assert new["length"] == len(new["tokens"]) == len(old["tokens"])
        assert new["tokens"][b:b + count] == old["tokens"][a:a + count]
        old_filler = old["tokens"][:a] + old["tokens"][a + count:]
        new_filler = new["tokens"][:b] + new["tokens"][b + count:]
        assert new_filler == old_filler
        assert new["answer"] == old["answer"] and new["pair"] == old["pair"]
        assert bytes(new["tokens"][:b]).endswith(b"\n")
        shifts.append(b - a)
    assert min(shifts) < 0 < max(shifts)


def test_aligned_needle_requires_verifiable_token_boundaries():
    with pytest.raises(ValueError, match="line boundary"):
        runner.filler_boundaries(lambda lines: [[1, 2] for _ in lines], "a\nb\n", [1, 2, 3, 4])


@pytest.mark.parametrize("reference", ["paged-f16", "f16"])
@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("matrix", [False, True])
def test_retrieval_scores_the_selected_reference(tmp_path, monkeypatch, reference, tiled, matrix):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cli = tmp_path / "lokahi"
    cli.touch()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    generation_config = model / "generation_config.json"
    generation_config.write_text('{"eos_token_id": 7}')
    out = tmp_path / "result"
    depths = ["--depths", "50"]
    backing = tmp_path / "scratch"
    backing.mkdir(mode=0o700)
    backing_flag = ["--kv-backing-dir", str(backing)] if reference == "paged-f16" else []
    planted_index, absent_index, answer = 0, 1, "1883"
    if reference == "paged-f16":
        depths = ["--depths", "10", "50", "90", "--only-depths", "50"]
        planted_index, absent_index, answer = 2, 3, "5193"
    mlx = reference == "f16" and not tiled and not matrix
    grouped = tiled and reference == "f16"
    scored = not tiled and not matrix
    alternatives = [ord(answer[0]), ord("U")]

    def probe_scores(winner, probes):
        logits = [-5.] * 128
        logits[winner], logits[alternatives[0]], logits[alternatives[1]] = 3., 1., -2.
        return first_token_scores(logits, probes)

    monkeypatch.setattr(sys, "argv", [
        "retrieval", "--native-cli", str(cli), "--model", str(model), "--output-dir", str(out),
        "--lengths", "512", *depths, *backing_flag, "--modes", reference, "tq2_5", "--include-absent", "--kv-orthogonal-sketch",
        *(["--paged-flash-prefill"] if tiled else []),
        *(["--fp16-passes-per-buffer", "2"] if grouped else []),
        *(["--align-needle"] if tiled and reference == "f16" else []),
        *(["--paged-matrix"] if matrix else []),
        *(["--mlx-fp16-control"] if mlx else []),
        *(["--first-token-scores"] if scored else []),
    ])
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda name: "test")
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=runner.RESERVE))

    def native(args, **kwargs):
        command = args[1]
        if Path(command).name == "mlx_retrieval_reference.py":
            assert args[args.index("--model") + 1] == str(model)
            assert Path(args[args.index("--tokens-file") + 1]).exists()
            assert args[args.index("--probe-token") + 1] in ("1", "2")
            probes = [int(args[i + 1]) for i, flag in enumerate(args) if flag == "--probe-token"]
            assert probes[1:] == alternatives
            return json.dumps({"tokens": [1], "text": answer, "kv_dtype": "float16", "kv_layers": 1,
                               "first_token_scores": probe_scores(1, probes)})
        if command == "chat-template":
            return json.loads(Path(args[args.index("--messages-file") + 1]).read_text())[0]["content"]
        if command == "tokenize":
            texts = json.loads(Path(args[args.index("--texts-file") + 1]).read_text())
            return json.dumps({"ids": [list(text.encode()) for text in texts]})
        if command == "generate":
            path = Path(args[args.index("--tokens-file") + 1])
            # Both match on the planted record. Only the control gets the absent answer right.
            absent_control = path.stem == f"case-{absent_index:02d}" and args[args.index("--kv-cache") + 1] == reference
            tokens = [2] if absent_control else [1]
            packed = args[args.index("--kv-cache") + 1] == "tq2_5"
            assert ("--kv-orthogonal-sketch" in args) == packed
            result = {"tokens": tokens, "kv_orthogonal_sketch": packed}
            assert ("--first-token-probes" in args) == scored
            if scored:
                assert args[args.index("--first-token-probes") + 1] == ",".join(map(str, alternatives))
                result["first_token_scores"] = probe_scores(tokens[0], alternatives)
            settings = {}
            if grouped and args[args.index("--kv-cache") + 1] == "f16":
                settings["prefill_passes_per_buffer"] = 2
            if tiled and args[args.index("--kv-cache") + 1] != "f16":
                settings["paged_flash_prefill"] = 1
                result["paged_flash_dispatches"] = 3
            if matrix and packed:
                settings["paged_matrix_attention"] = 1
                result["paged_matrix_dispatches"] = {"single_row": 2, "multi_row": 5}
            assert ("--tuning" in args) == bool(settings)
            if settings:
                assert json.loads(Path(args[args.index("--tuning") + 1]).read_text()) == settings
            backed = args[args.index("--kv-cache") + 1] == "paged-f16"
            assert ("--kv-backing-dir" in args) == backed
            if backed:
                assert args[args.index("--kv-backing-dir") + 1] == str(backing)
                result["paged_kv_memory"] = {"mapped_fp16_page_bytes": 16384}
            if reference == "paged-f16":
                result["last_prefill_packed_token_range"] = [0, 0] if args[args.index("--kv-cache") + 1] == reference else [4, 196]
            return json.dumps(result)
        assert command == "detokenize"
        return json.dumps({"text": {"1": answer, "2": "UNKNOWN"}[args[-1]]})

    monkeypatch.setattr(runner.subprocess, "check_output", native)
    monkeypatch.setattr(runner, "checked_generation", lambda argv, *_: native(argv))
    runner.main()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["model_sha256"]["generation_config.json"] == runner.digest(generation_config)
    assert manifest["fp16_passes_per_buffer"] == (2 if grouped else None)
    assert manifest["paged_flash_prefill"] == tiled
    assert manifest["align_needle"] == (tiled and reference == "f16")
    assert manifest["paged_matrix_attention"] == matrix
    assert manifest["first_token_scores"] == scored
    summary = json.loads((out / "summary.json").read_text())
    if mlx:
        assert summary["mlx_fp16_control"] == {"cases": 2, "correct": 1, "exact_tokens_with_f16": 1}
        absent_mlx = json.loads((out / "case-01.mlx-fp16.json").read_text())
        assert absent_mlx["native_correct"] and not absent_mlx["correct"]
        assert absent_mlx["prompt_sha256"] == summary["cases"][1]["prompt_sha256"]
        assert absent_mlx["first_token_margin"]["log_odds_code_over_unknown"] == 3.
    else:
        assert "mlx_fp16_control" not in summary
    assert summary["case_count"] == 2
    qualified = {"complete_pairs": 1, "incomplete_pairs": 0, "both_correct": 1,
                 "reference_both_correct": 1, "reference_correct_pairs_recovered": 1}
    assert summary["paired_retrieval"][reference] == qualified
    missed_pair = {**qualified, "both_correct": 0, "reference_correct_pairs_recovered": 0}
    assert summary["paired_retrieval"]["tq2_5"] == missed_pair
    if mlx:
        assert summary["paired_retrieval"]["mlx-fp16"] == missed_pair
    assert [row["case_index"] for row in summary["cases"]] == [planted_index, absent_index]
    assert [row["answer"] for row in summary["cases"]] == [answer, "UNKNOWN"]
    if reference == "paged-f16":
        full = list(cases(lambda texts: [list(text.encode()) for text in texts], lambda text: text,
                          [512], [10, 50, 90], include_absent=True))
        for index in (planted_index, absent_index):
            assert list(map(int, (out / f"case-{index:02d}.tokens").read_text().split())) == full[index]["tokens"]
        assert len(list(out.glob("*.raw.json"))) == 4
    assert summary["reference_kv_cache"] == reference
    for mode, expected in [(reference, 2), ("tq2_5", 1)]:
        row = json.loads((out / f"case-{planted_index:02d}.{mode}.json").read_text())
        assert row["paged_flash_dispatches"] == (3 if tiled and mode != "f16" else 0)
        assert row["paged_matrix_dispatches"] == (
            {"single_row": 2, "multi_row": 5} if matrix and mode == "tq2_5" else {"single_row": 0, "multi_row": 0})
        score = summary["scores"][mode]
        assert score["correct"] == score["reference_correct_cases_recovered"] == expected
        assert score["exact_token_parity_with_reference"] == expected
        legacy = expected if reference == "f16" else None
        assert score["f16_correct_cases_recovered"] == score["exact_token_parity_with_f16"] == legacy
    missed = json.loads((out / f"case-{absent_index:02d}.tq2_5.json").read_text())
    assert ("first_token_margin" in missed) == scored
    if scored:
        assert missed["first_token_margin"] == {
            "code_first_token_id": alternatives[0], "unknown_first_token_id": alternatives[1],
            "log_odds_code_over_unknown": 3.,
        }
    expected_cold = 196 - missed["needle_token_start"] if reference == "paged-f16" else None
    assert missed["record_tokens_on_cold_pages"] == expected_cold
    assert missed["reference_kv_cache"] == reference
    assert missed["exact_token_parity_with_reference"] is False
    assert missed["exact_token_parity_with_f16"] is (False if reference == "f16" else None)

    if reference == "paged-f16" and not tiled and not matrix:
        # Retry either member after a pressure stop without changing the RNG stream.
        paired_argv = sys.argv
        for condition, index in (("present", planted_index), ("absent", absent_index)):
            fresh = tmp_path / condition
            argv = list(paired_argv)
            argv[argv.index("--output-dir") + 1] = str(fresh)
            monkeypatch.setattr(sys, "argv", [*argv, "--only-presence", condition])
            runner.main()
            summary = json.loads((fresh / "summary.json").read_text())
            assert summary["case_count"] == 1
            assert summary["cases"][0]["case_index"] == index
            assert set(summary["scores_by_presence"][reference]) == {condition}
            assert summary["paired_retrieval"][reference] == {
                "complete_pairs": 0, "incomplete_pairs": 1, "both_correct": 0,
                "reference_both_correct": 0, "reference_correct_pairs_recovered": 0,
            }
            assert [p.name for p in fresh.glob("*.tokens")] == [f"case-{index:02d}.tokens"]
            assert (fresh / f"case-{index:02d}.tokens").read_bytes() == (out / f"case-{index:02d}.tokens").read_bytes()
            retried = json.loads((fresh / f"case-{index:02d}.tq2_5.json").read_text())
            paired = json.loads((out / f"case-{index:02d}.tq2_5.json").read_text())
            assert retried["first_token_margin"] == paired["first_token_margin"]


def test_refuses_external_snapshot_link_before_creating_results(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    cli = tmp_path / "lokahi"
    cli.touch()
    model = home / "model"
    model.mkdir()
    (model / "config.json").symlink_to(tmp_path / "outside" / "config.json")
    out = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", [
        "retrieval", "--native-cli", str(cli), "--model", str(model), "--output-dir", str(out),
    ])
    with pytest.raises(ValueError, match="snapshot artifact points outside"):
        runner.main()
    assert not out.exists()


@pytest.mark.parametrize("layout", ["standard", "channel-keys-corrected-values"])
def test_independent_packed_retrieval_matches_combined_generation(native_cli, tmp_path, monkeypatch, full_vocab_chat_model, layout):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    model = full_vocab_chat_model
    common = ["retrieval", "--native-cli", str(native_cli), "--model", str(model), "--backend", "cpu",
              "--threads", "1", "--lengths", "512", "--depths", "10", "--prefill-chunk", "64",
              "--include-absent", "--first-token-scores"]
    common += ["--kv-center-keys"] if layout == "standard" else ["--kv-page-layout", layout]
    modes = ["tq2_5", "tq3_5"]

    def read(path):
        return json.loads(path.read_text())

    single = tmp_path / "packed"
    together = tmp_path / "combined"
    for dest, selected in [(single, modes), (together, ["f16", *modes])]:
        monkeypatch.setattr(sys, "argv", [*common, "--output-dir", str(dest), "--modes", *selected])
        runner.main()
    independent = read(single / "summary.json")
    combined = read(together / "summary.json")
    assert independent["reference_kv_cache"] is read(single / "manifest.json")["reference_kv_cache"] is None
    assert independent["cases"] == combined["cases"]
    assert not list(single.glob("case-*.f16*"))
    for mode in modes:
        totals = independent["scores"][mode]
        assert totals["correct"] == combined["scores"][mode]["correct"]
        assert all(totals[k] is None for k in (
            "exact_token_parity_with_reference", "reference_correct_cases_recovered",
            "exact_token_parity_with_f16", "f16_correct_cases_recovered"))
        pairs = independent["paired_retrieval"][mode]
        assert pairs["complete_pairs"] == 1 and pairs["incomplete_pairs"] == 0
        assert pairs["both_correct"] == combined["paired_retrieval"][mode]["both_correct"]
        assert pairs["reference_both_correct"] is pairs["reference_correct_pairs_recovered"] is None
        for i in (0, 1):
            name = f"case-{i:02d}.{mode}"
            row = read(single / (name + ".json"))
            other = read(together / (name + ".json"))
            assert row["kv_page_layout"] == other["kv_page_layout"] == layout
            assert row["reference_kv_cache"] is row["exact_token_parity_with_reference"] is row["exact_token_parity_with_f16"] is None
            for key in ("response", "correct", "first_token_margin", "prompt_sha256", "record_tokens_on_cold_pages"):
                assert row[key] == other[key]
            assert row["record_tokens_on_cold_pages"] == row["needle_token_count"]
            raw = single / (name + ".raw.json")
            assert row["raw_sha256"] == runner.digest(raw)
            assert read(raw)["tokens"] == read(together / raw.name)["tokens"]

    pytest.importorskip("tokenizers")
    from benchmarks.compare_native_retrieval import compare, compare_pair

    ref = together / "case-00.f16.json"
    candidate = single / "case-00.tq2_5.json"
    tokenizer = model / "tokenizer.json"
    def paths(index):
        stem = f"case-{index:02d}"
        return [together / (stem + ".f16.json"), *(single / (stem + f".{mode}.json") for mode in modes)]

    paired = compare_pair(paths(0), paths(1), tokenizer)
    assert paired["changed_prompt_token_positions"]
    for arm, name in zip(paired["arms"], ["f16", *modes], strict=True):
        assert arm["mode"] == name
        assert arm["both_correct"] == bool(combined["paired_retrieval"][name]["both_correct"])
    with pytest.raises(ValueError, match="one row per present arm"):
        compare_pair(paths(0), paths(1)[:-1], tokenizer)
    separate = tmp_path / "absent-only"
    shutil.copytree(together, separate)
    absent_paths = [separate / path.name for path in paths(1)]
    assert compare_pair(paths(0), absent_paths, tokenizer)["arms"] == paired["arms"]
    absent_settings = separate / "manifest.json"
    prior_settings = read(absent_settings)
    absent_settings.write_text(json.dumps({**prior_settings, "fp16_passes_per_buffer": 1}))
    with pytest.raises(ValueError, match="unmatched control fp16_passes_per_buffer"):
        compare_pair(paths(0), absent_paths, tokenizer)
    absent_settings.write_text(json.dumps({**prior_settings, "prefill_chunk": 32}))
    with pytest.raises(ValueError, match="unmatched control prefill_chunk"):
        compare_pair(paths(0), absent_paths, tokenizer)
    for i in (0, 1):
        files = [single / f"case-{i:02d}.{mode}.json" for mode in modes]
        result = compare(together / f"case-{i:02d}.f16.json", files, tokenizer)
        for path, actual in zip(files, result["rows"], strict=True):
            combined_row = read(together / path.name)
            assert actual["reported_kv_cache"] == combined_row["mode"]
            mem = read(path.with_suffix(".raw.json"))["paged_kv_memory"]
            assert actual["sequence_kv_allocation_ratio_after_generation"] == (
                mem["fp16_equivalent_bytes"] / (mem["resident_page_allocation_bytes"] + mem["private_row_allocation_bytes"]))
            for key in ("mode", "response", "correct", "record_tokens_on_cold_pages", "exact_token_parity_with_reference"):
                assert actual[key] == combined_row[key]
    with pytest.raises(ValueError, match="prompt_sha256"):
        compare(ref, [single / "case-01.tq2_5.json"], tokenizer)
    settings = single / "manifest.json"
    original = settings.read_text()
    settings.write_text(json.dumps({**read(settings), "prefill_chunk": 32}))
    with pytest.raises(ValueError, match="prefill_chunk"):
        compare(ref, [candidate], tokenizer)
    settings.write_text(original)
    raw_path = candidate.with_suffix(".raw.json")
    row = read(candidate)
    candidate.write_text(json.dumps({**row, "needle_token_start": row["needle_token_start"] + 1}))
    with pytest.raises(ValueError, match="specified record"):
        compare(ref, [candidate], tokenizer)
    candidate.write_text(json.dumps({**row, "answer": "UNKNOWN"}))
    with pytest.raises(ValueError, match="answer differs from the register"):
        compare(ref, [candidate], tokenizer)
    candidate.write_text(json.dumps({**row, "target_present": False}))
    with pytest.raises(ValueError, match="target_present"):
        compare(ref, [candidate], tokenizer)
    candidate.write_text(json.dumps({k: v for k, v in row.items() if k != "kv_center_keys"}))
    with pytest.raises(ValueError, match="key centering"):
        compare(ref, [candidate], tokenizer)
    candidate.write_text(json.dumps(row))
    original_raw = read(raw_path)
    if layout == "standard":
        no_centers = {**original_raw["paged_kv_memory"], "resident_key_center_bytes": 0}
        assert no_centers["resident_code_bytes"] > 0 and row["kv_center_keys"]
        raw_path.write_text(json.dumps({**original_raw, "paged_kv_memory": no_centers}))
        candidate.write_text(json.dumps({**row, "raw_sha256": runner.digest(raw_path)}))
        with pytest.raises(ValueError, match="resident packed key centers"):
            compare(ref, [candidate], tokenizer)
        raw_path.write_text(json.dumps(original_raw))
        row["raw_sha256"] = runner.digest(raw_path)
    candidate.write_text(json.dumps({**row, "record_tokens_on_cold_pages": 0}))
    with pytest.raises(ValueError, match="record coverage"):
        compare(ref, [candidate], tokenizer)
    for change, message in [({"kv_cache": "paged-f16"}, "cache mode"),
                            ({"paged_kv_memory": None}, "paged KV memory report"),
                            ({"kv_page_layout": "channel-keys"}, "requested page layout"),
                            ({"last_prefill_packed_token_range": [4, 9]}, "complete packed pages")]:
        raw_path.write_text(json.dumps({**original_raw, **change}))
        candidate.write_text(json.dumps({**row, "raw_sha256": runner.digest(raw_path)}))
        with pytest.raises(ValueError, match=message):
            compare(ref, [candidate], tokenizer)
    # A legacy raw generation may lack both a prefill range and allocation counters.
    legacy = {k: v for k, v in original_raw.items() if k not in (
        "kv_cache", "last_prefill_packed_token_range", "paged_kv_memory")}
    raw_path.write_text(json.dumps(legacy))
    candidate.write_text(json.dumps({**row, "raw_sha256": runner.digest(raw_path),
                                     "last_prefill_packed_token_range": None, "record_tokens_on_cold_pages": None}))
    historical, = compare(ref, [candidate], tokenizer)["rows"]
    assert historical["reported_kv_cache"] is historical["record_tokens_on_cold_pages"] is None
    assert historical["sequence_kv_allocation_ratio_after_generation"] is None
    spilled = {**original_raw["paged_kv_memory"], "spilled_payload_bytes": 16384}
    raw_path.write_text(json.dumps({**original_raw, "paged_kv_memory": spilled}))
    candidate.write_text(json.dumps({**row, "raw_sha256": runner.digest(raw_path)}))
    parked, = compare(ref, [candidate], tokenizer)["rows"]
    assert parked["sequence_kv_allocation_ratio_after_generation"] is None
    raw_path.write_text(json.dumps(original_raw))
    invalid_ids = read(raw_path)
    invalid_ids["tokens"][-1] = 2**31 - 1
    raw_path.write_text(json.dumps(invalid_ids))
    candidate.write_text(json.dumps({**row, "raw_sha256": runner.digest(raw_path)}))
    with pytest.raises(ValueError, match="invalid retrieval generation tokens"):
        compare(ref, [candidate], tokenizer)
    candidate.with_suffix(".raw.json").write_text("{}")
    with pytest.raises(ValueError, match="generation hash mismatch"):
        compare(ref, [candidate], tokenizer)


def test_generation_guard_stops_running_child(tmp_path):
    marker = tmp_path / "pid"
    argv = [sys.executable, "-c", "import os, pathlib, sys, time; "
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)", str(marker)]

    def check_pressure():
        if marker.is_file() and marker.read_text():
            raise ValueError("low memory")

    with pytest.raises(ValueError, match="low memory"):
        runner.checked_generation(argv, os.environ, 5, check_pressure, poll_seconds=0.02)
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


def test_generation_guard_honors_shorter_wall_timeout():
    with pytest.raises(subprocess.TimeoutExpired) as exc:
        runner.checked_generation([sys.executable, "-c", "import time; time.sleep(30)"],
                                  os.environ, 0.05, lambda: None)
    assert exc.value.timeout == 0.05


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=pytest.mark.skipif(
    "metal" not in os.environ.get("LOKAHI_TEST_BACKENDS", "").split(","), reason="Metal required"))])
@pytest.mark.parametrize("speculate", [0, 3])
def test_native_first_token_scores_match_unfiltered_prefill(native_cli, tmp_path, backend, speculate):
    import numpy as np
    from lokahi.fixtures.chat_model import write_tiny_chat_model

    model = write_tiny_chat_model(tmp_path / "tiny")
    ids = [4 + i % 19 for i in range(212)]
    tokens = ",".join(map(str, ids))
    for mode in ("f16", "tq2_5", "tq3_5"):
        common = ["--model", model, "--backend", backend, "--tokens", tokens, "--kv-cache", mode,
                  "--prefill-chunk", "64", "--max-context", "240", "--threads", "1"]
        if mode != "f16":
            common.append("--kv-center-keys")
        dest = tmp_path / "prompt.f32"
        meta = json.loads(subprocess.check_output([native_cli, "logits", *common, "--prefill", str(len(ids)),
                                                  "--out", dest]))
        logits = np.fromfile(dest, dtype=np.float32).reshape(1, meta["vocab_size"])[0]
        probes = [int(np.argmin(logits)), int(np.argmax(logits)), 2, 2]
        args = [native_cli, "generate", *common, "--max-new", "5", "--no-eos-stop", "--speculate", str(speculate)]
        plain = json.loads(subprocess.check_output(args))
        trace = tmp_path / f"{mode}.prefill.jsonl"
        scored = json.loads(subprocess.check_output([
            *args, "--first-token-probes", ",".join(map(str, probes)), "--prefill-trace", trace,
        ]))
        runner.check_prefill_trace(trace, len(ids))
        assert "first_token_scores" not in plain
        assert plain["tokens"] == scored["tokens"]
        assert plain["speculation"] == scored["speculation"]
        expected = first_token_scores(logits, probes)
        actual = scored["first_token_scores"]
        assert [s["id"] for s in actual] == [s["id"] for s in expected]
        assert actual[0]["id"] == scored["tokens"][0]
        for row, ref in zip(actual, expected, strict=True):
            for name in ("log_probability", "logit_gap_to_best"):
                assert row[name] == pytest.approx(ref[name], abs=1e-7, rel=1e-7)
    for invalid in ("-1", str(meta["vocab_size"]), "4294967296", "5x", "5,"):
        rejected = subprocess.run([*args, "--first-token-probes", invalid], capture_output=True, text=True)
        assert rejected.returncode != 0 and "token IDs" in rejected.stderr


def test_retrieval_margin_preserves_sign_for_an_absent_control():
    rows = first_token_scores([1., 2., 5.], [0, 2])
    margin = runner.answer_margin(rows, 2, 0, 2)
    assert margin["log_odds_code_over_unknown"] == -4.
    with pytest.raises(ValueError, match="generated and probed"):
        runner.answer_margin(rows, 0, 0, 2)
    rows[1]["log_probability"] += 1.
    with pytest.raises(ValueError, match="inconsistent"):
        runner.answer_margin(rows, 2, 0, 2)


@pytest.mark.parametrize("tied", [True, False])
def test_layerwise_qwen3_verifies_greedy_drafts(tmp_path, tied):
    mx = pytest.importorskip("mlx.core")
    load_model = pytest.importorskip("mlx_lm.utils").load_model
    from benchmarks.mlx_retrieval_reference import generate, generate_layerwise_qwen3
    from lokahi.fixtures import TinyDenseSpec, write_tiny_dense

    directory = write_tiny_dense(tmp_path / "qwen3", TinyDenseSpec(
        model_type="qwen3", num_hidden_layers=3, head_dim=64, num_attention_heads=4,
        num_key_value_heads=2, tie_word_embeddings=tied, seed=19))
    weights, _ = load_model(directory, strict=True)
    weights.set_dtype(mx.float16)
    ids = [4 + (i * 37) % 500 for i in range(69)]
    opts = (weights, ids, set(), 17, 5, [7, 13])
    expected = generate(*opts)
    bad = [(expected["tokens"][0] + 1) % 512] + expected["tokens"][1:]
    for draft in (expected["tokens"], bad, []):
        result = generate_layerwise_qwen3(*opts, draft_ids=draft)
        assert result["tokens"] == expected["tokens"]
        assert result["first_token_scores"] == expected["first_token_scores"]
        assert result["kv_layers"] == expected["kv_layers"]
        assert result["layerwise_passes"] == (1 if draft == expected["tokens"] else 2 if draft else 5)
    stop = expected["tokens"][0]
    result = generate_layerwise_qwen3(weights, ids, {stop}, 17, 5, draft_ids=bad)
    assert result["tokens"] == [stop] and result["layerwise_passes"] == 1
