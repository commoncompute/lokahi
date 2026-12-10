"""Correctness checks for the generated Phase 1 workload and report contracts."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import benchmark_mlx_phase1, phase1_fixtures, scoreboard
from benchmarks.commoncompute_model_ladder import PHASE1_WORKLOADS, load_model_ladder, phase1_model


def test_matrix_uses_pinned_text_and_vision_artifacts():
    ladder = load_model_ladder(scoreboard.DEFAULT_LADDER)
    models = [phase1_model(ladder, workload) for workload in PHASE1_WORKLOADS]
    assert [model["model_id"] for model in models] == ["gemma-3-1b"] * 2 + ["qwen3-4b"] + ["qwen3-vl-2b"] * 2
    assert models[3]["revision"] == "9c4f5209e57b31f4b9dfba735de3fb983739c9cc"


def test_snapshot_file_admits_local_deduplication_and_rejects_escape(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    store = home / "verified"
    store.mkdir()
    weight = store / "weights"
    weight.touch()
    blob = home / "blob"
    blob.symlink_to(weight)
    artifact = home / "artifact"
    artifact.symlink_to("blob")
    device = home.stat().st_dev
    benchmark_mlx_phase1._validate_snapshot_file(artifact, home, device)
    blob.unlink()
    blob.symlink_to(tmp_path / "absent")
    with pytest.raises(ValueError, match="outside the internal home"):
        benchmark_mlx_phase1._validate_snapshot_file(artifact, home, device)


def test_task_oracles_separate_correct_shape_and_correct_answer():
    fixtures = phase1_fixtures
    assert fixtures.edit_matches(fixtures.EDIT_EXPECTED)
    assert not fixtures.edit_matches(fixtures.EDIT_EXPECTED.replace("return 3", "return 4"))
    header, *body = fixtures.OCR_ROWS
    markdown = "\n".join("| " + " | ".join(row) + " |" for row in (header, ("---",) * 4, *body))
    assert fixtures.score_ocr(markdown) == {"matched_cells": 24, "expected_cells": 24, "exact_table": True}
    assert fixtures.score_ocr(markdown.replace("A173", "A178"))["matched_cells"] == 23
    assert fixtures.score_timestamp("00:09", 8.0)["within_one_second"]
    assert not fixtures.score_timestamp("00:08 or 00:10", 8.0)["within_one_second"]


def test_prompt_lookup_replay_counts_only_the_leading_matching_draft():
    prompt = [99, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2]
    result = phase1_fixtures.replay_prompt_lookup(prompt, [3, 4, 5, 12, 13, 14])
    assert result == {"proposed": 4, "accepted": 2}


def test_frames_show_events_at_the_ground_truth_timestamps():
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")
    frames, onset = phase1_fixtures.video_frames(64)
    assert frames.shape == (64, 224, 224, 3)
    assert onset == (8.0, 20.0)
    for seconds, color in zip(onset, [(255, 54, 54), (54, 168, 255)]):
        index = int(seconds * phase1_fixtures.VIDEO_FPS)
        assert tuple(frames[index - 1, 110, 110]) != color
        assert tuple(frames[index, 110, 110]) == color


@pytest.mark.parametrize("duration", [900, 1800])
def test_sparse_video_replays_source_timestamps(duration):
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")
    from benchmarks.benchmark_native_video import replay_frames

    count = 64
    source = int(duration * phase1_fixtures.VIDEO_FPS)
    indices = phase1_fixtures.video_sample_indices(count, source)
    frames, onsets = phase1_fixtures.video_frames(count, source_frame_count=source)
    workload = {"frames": count, "source_frame_count": source, "source_frame_indices": indices,
                "fps": 2.0, "source_duration_seconds": duration,
                "rgb_sha256": phase1_fixtures.sha256_bytes(frames.tobytes())}
    _, expected, replay_indices = replay_frames(workload)
    assert replay_indices == indices == sorted(set(indices))
    assert all(b == a + 1 for a, b in zip(indices[::2], indices[1::2]))
    assert expected == onsets == (duration / 4, 5 * duration / 8)
    for seconds, color in zip(onsets, [(255, 54, 54), (54, 168, 255)]):
        index = indices.index(int(seconds * 2))
        assert tuple(frames[index - 1, 110, 110]) != color
        assert tuple(frames[index, 110, 110]) == color
    with pytest.raises(ValueError, match="source timeline"):
        replay_frames(dict(workload, source_frame_indices=list(range(count))))


def test_mlx_batch_accepts_independent_caches_from_one_prefix():
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(912)
    model = Model(ModelArgs(model_type="qwen3", hidden_size=64, intermediate_size=96,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                            head_dim=32, vocab_size=128, rms_norm_eps=1e-6, max_position_embeddings=64,
                            tie_word_embeddings=True, rope_theta=10000.0))
    mx.eval(model.parameters())
    prefix = [1, 2, 3, 4]
    suffixes = [[10], [11, 12], [13], [14, 15]]
    shared, _ = benchmark_mlx_phase1._prefill_prefix(mx, model, prefix)
    parameters = {"mx": mx, "model": model, "batch_generator_type": BatchGenerator,
                  "sampler": make_sampler(temp=0.0), "output_tokens": 3}
    cold = benchmark_mlx_phase1._run_batch(prompts=[prefix + suffix for suffix in suffixes], **parameters)
    warm = benchmark_mlx_phase1._run_batch(prompts=suffixes, caches=[deepcopy(shared) for _ in suffixes], **parameters)
    assert shared[0].offset == len(prefix)
    assert warm["token_ids"] == cold["token_ids"]


def test_gemma_prefix_prefills_with_the_same_batched_caches_as_cold_generation():
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.models.cache import BatchKVCache, BatchRotatingKVCache
    from mlx_lm.models.gemma3_text import Model, ModelArgs
    from mlx_lm.sample_utils import make_sampler

    prefill_calls = []

    class RecordingGemma(Model):
        def __call__(self, inputs, cache=None, input_embeddings=None):
            prefill_calls.append((inputs.shape[1], tuple(type(layer) for layer in cache)))
            return super().__call__(inputs, cache=cache, input_embeddings=input_embeddings)

    mx.random.seed(718)
    model = RecordingGemma(ModelArgs(model_type="gemma3_text", hidden_size=64, intermediate_size=96,
                                    num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                    head_dim=32, vocab_size=128, max_position_embeddings=4096,
                                    sliding_window=16, sliding_window_pattern=2))
    mx.eval(model.parameters())
    prefix = [1 + (index % 127) for index in range(2050)]
    suffix = [21, 6, 4]
    cache, _ = benchmark_mlx_phase1._prefill_prefix(mx, model, prefix)
    batched_cache_types = (BatchRotatingKVCache, BatchKVCache)
    assert prefill_calls == [(2048, batched_cache_types), (2, batched_cache_types)]
    assert [layer.offset for layer in cache] == [len(prefix)] * 2

    parameters = {"mx": mx, "model": model, "batch_generator_type": BatchGenerator,
                  "sampler": make_sampler(temp=0.0), "output_tokens": 8}
    cold = benchmark_mlx_phase1._run_batch(prompts=[prefix + suffix], **parameters)
    warm = benchmark_mlx_phase1._run_batch(prompts=[suffix], caches=[cache], **parameters)
    assert cold["token_ids"] == warm["token_ids"]


def test_matrix_preserves_blocked_rows_without_dispatching(tmp_path, monkeypatch):
    def blocked():
        raise ValueError("internal SSD reserve below 40 GiB")

    def no_worker(*args, **kwargs):
        pytest.fail("a worker was launched after admission failed")

    monkeypatch.setattr(benchmark_mlx_phase1, "admit_hardware", blocked)
    monkeypatch.setattr(scoreboard.subprocess, "run", no_worker)
    monkeypatch.setattr(scoreboard.subprocess, "check_output", lambda *args, **kwargs: "a" * 40)
    args = SimpleNamespace(ladder=scoreboard.DEFAULT_LADDER, workloads=None)
    assert scoreboard.run_phase1(args, tmp_path) == 1
    report = json.loads((tmp_path / "scoreboard.json").read_text())
    assert report["evidence_kind"] == "unmeasured"
    assert {row["status"] for row in report["workloads"]} == {"blocked"}
    assert len(report["workloads"]) == 5
    assert not list(tmp_path.glob("mlx_phase1_*.json"))


def test_scoreboard_reads_measured_rows_and_keeps_raw_receipts(tmp_path, monkeypatch):
    def fake_worker(command, **kwargs):
        receipt = Path(command[command.index("--output") + 1])
        receipt.write_text(json.dumps({
            "hardware": {"chip": "Apple M1"}, "runner": "mlx-vlm",
            "workload": {"repetitions": 3},
            "admission": {"after": {}},
            "summary": {name: {"median": 42} for name in ("ttft_ms", "decode_tokens_per_second", "peak_memory_gb")},
            "correctness": {"repetition_token_invariance": True, "matched_cells": 70, "cells_scored": 72},
        }))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(benchmark_mlx_phase1, "admit_hardware", lambda: {})
    monkeypatch.setattr(scoreboard.subprocess, "run", fake_worker)
    monkeypatch.setattr(scoreboard.subprocess, "check_output", lambda *args, **kwargs: "a" * 40)
    args = SimpleNamespace(ladder=scoreboard.DEFAULT_LADDER, workloads="document-ocr", model_root=tmp_path,
                           prefix_tokens=16384, frames=64, warmups=3, repetitions=3)
    assert scoreboard.run_phase1(args, tmp_path) == 0
    report = json.loads((tmp_path / "scoreboard.json").read_text())
    assert report["evidence_kind"] == "hardware"
    assert (tmp_path / report["workloads"][0]["receipt"]).is_file()
    assert "70/72 exact cells" in (tmp_path / "scoreboard.md").read_text()
    assert not (tmp_path / "promote").exists()
