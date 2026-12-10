"""Check which conversation and control the second native video turn uses."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import benchmark_native_video as replay
from benchmarks import phase1_fixtures as fixtures


def test_video_prompt_honors_declared_checkpoint_limit(tmp_path):
    path = tmp_path / "prompt.tokens"
    with pytest.raises(ValueError, match="exceed the checkpoint context"):
        replay.write_prompt(path, [1, 2, 3], 2, 4)
    assert not path.exists()
    for limit in (5, None):
        assert replay.write_prompt(path, [1, 2, 3], 2, limit) == (path, 3, replay.digest(path))


@pytest.mark.parametrize(("history", "first_fp16", "first_packed"), [
    ("mlx", "00:02", ""),
    ("native", "00:02", ""),
    ("native", "00:03", "00:02"),
    ("native", "00:03", "00:03"),
    ("fp16", "00:03", "00:02"),
    ("fp16", "", "00:02"),
])
def test_two_turn_video_replay(tmp_path, monkeypatch, history, first_fp16, first_packed):
    pytest.importorskip("PIL")
    frames, onsets = fixtures.video_frames(16)
    model = tmp_path / "revision"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "video_token_id": 511, "vision_config": {"patch_size": 112}, "text_config": {"max_position_embeddings": 512},
    }))
    hybrid = first_fp16 == "00:03"
    if not hybrid:
        (model / "generation_config.json").write_text('{"eos_token_id": 0}')
    native = tmp_path / "lokahi"
    native.touch()

    class Processor:
        def __init__(self):
            self.tokenizer = SimpleNamespace(apply_chat_template=self.template, eos_token_id=0 if hybrid else None,
                                             decode=lambda ids, **kwargs: bytes(ids).decode())

        def template(self, messages, **kwargs):
            assert kwargs.get("enable_thinking") is (False if hybrid else None)
            assert messages[0]["content"][0] == {"type": "video"}
            if len(messages) == 1:
                return "first"
            assert [m["role"] for m in messages] == ["user", "assistant", "user"]
            return "second:" + messages[1]["content"]

        def __call__(self, *, text, videos, video_metadata, **kwargs):
            np.testing.assert_array_equal(videos[0], frames)
            assert video_metadata == [{"frames_indices": list(range(16)), "fps": fixtures.VIDEO_FPS}]
            return {"input_ids": np.array([[511] * 8 + list(text.encode())]), "video_grid_thw": np.array([[8, 2, 2]])}

    turns = []
    for prompt, reply, onset in zip(("first", "second:00:02"), ("00:02", "00:05"), onsets):
        turns.append({"timestamp_score": fixtures.score_timestamp(reply, onset), "response_text": reply,
                      "token_ids": list(reply.encode()),
                      "prompt_sha256": fixtures.sha256_bytes(json.dumps([[511] * 8 + list(prompt.encode())]).encode())})
    control = tmp_path / "mlx.json"
    control.write_text(json.dumps({
        "workload": {"frames": 16, "fps": fixtures.VIDEO_FPS, "temporal_patch_size": 2,
                     "id": "video-timestamp-grounding", "rgb_sha256": fixtures.sha256_bytes(frames.tobytes()),
                     "output_token_cap_per_turn": 24, **({"chat_template_flags": {"enable_thinking": False}} if hybrid else {})},
        "model": {"revision": model.name, "artifact": {"weights": []}},
        "repetitions": [{"turns": turns}],
    }))
    out = tmp_path / "out"
    calls = []

    def generate(args, *, stdout, **kwargs):
        mode = args[args.index("--kv-cache") + 1]
        path = Path(args[args.index("--tokens-file") + 1])
        ids = list(map(int, path.read_text().split()))
        assert ids[:8] == [511] * 8
        prompt = bytes(ids[8:]).decode()
        calls.append((mode, prompt))
        assert int(args[args.index("--max-context") + 1]) == len(ids) + 24
        # A packed EOS-only first turn still produces a real empty assistant message.
        if prompt == "first":
            reply = first_fp16 if mode == "f16" else first_packed
        else:
            reply = "00:05" if prompt == "second:00:02" else "00:00"
        stdout.write(json.dumps({"tokens": [*reply.encode(), 0]}))

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(replay, "system_info", lambda: {})
    monkeypatch.setattr(replay, "admission", lambda: {})
    monkeypatch.setattr(replay, "version", lambda name: "fixture")
    monkeypatch.setattr(replay.subprocess, "run", generate)
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(variable, "1")
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.qwen3_vl.processing_qwen3_vl", SimpleNamespace(
        Qwen3VLProcessor=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Processor())))
    monkeypatch.setattr(sys, "argv", ["replay", "--model", str(model), "--native-cli", str(native),
                                     "--mlx-control", str(control), "--output-dir", str(out), "--modes",
                                     "f16", "tq2_5", *(["--history", history] if history != "mlx" else [])])
    replay.main()
    fp16_history = first_fp16 if history != "mlx" else "00:02"
    packed_history = first_packed if history == "native" else fp16_history
    assert calls == [("f16", "first"), ("f16", "second:" + fp16_history),
                     ("tq2_5", "first"), ("tq2_5", "second:" + packed_history)]
    records = json.loads((out / "summary.json").read_text())
    packed = records[-1]
    assert packed["video_page_coverage"]["packed_video_feature_tokens"] is None
    assert records[0]["video_page_coverage"]["packed_onset_pair_feature_tokens"] == 0
    assert packed["same_prompt_as_mlx"] == (packed_history == "00:02")
    assert packed["same_prompt_as_f16"] == (packed_history == fp16_history)
    assert packed["exact_token_parity_with_f16"] == (packed["response"] == records[1]["response"])
    assert packed["content_token_parity_with_mlx"] == (packed["response"] == "00:05")
    assert packed["timestamp_score"]["within_one_second"] == (packed_history == "00:02")
    receipt = json.loads((out / "turn-2.tq2_5.invocation.json").read_text())
    args = receipt["args"]
    assert replay.digest(Path(args[args.index("--tokens-file") + 1])) == packed["prompt_sha256"]


def test_qwen25_reuses_timeline_with_target_fp16_history(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    frames, onsets = fixtures.video_frames(16, source_frame_count=1800)
    model = tmp_path / "other-revision"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "qwen2_5_vl", "video_token_id": 512, "eos_token_id": 0,
        "vision_config": {"patch_size": 14, "spatial_merge_size": 2}, "max_position_embeddings": 2048,
    }))
    (model / "chat_template.json").write_text('{"chat_template": "local template"}')
    control = tmp_path / "source.json"
    control.write_text(json.dumps({
        "model": {"revision": "source-revision", "artifact": {"weights": [{"filename": "different.safetensors"}]}},
        "workload": {"id": "video-timestamp-grounding", "temporal_patch_size": 2, "frames": 16,
                     "source_frame_count": 1800, "source_duration_seconds": 900, "fps": fixtures.VIDEO_FPS,
                     "source_frame_indices": fixtures.video_sample_indices(16, 1800),
                     "rgb_sha256": fixtures.sha256_bytes(frames.tobytes()), "output_token_cap_per_turn": 24},
        "repetitions": [{"turns": [{"timestamp_score": fixtures.score_timestamp("", x)} for x in onsets]}],
    }))
    native = tmp_path / "native"
    native.touch()
    out = tmp_path / "out"
    histories = []

    class Tokenizer:
        def convert_ids_to_tokens(self, token):
            assert token == 512
            return "<video>"

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["chat_template"] == "local template"
            history = messages[1]["content"] if len(messages) > 1 else None
            histories.append(history)
            return "<video> " + (history or "")

        def encode(self, text, **kwargs):
            pads, suffix = text.split(" ", 1)
            return [512] * pads.count("<video>") + list(suffix.encode())

        def decode(self, ids, **kwargs):
            return bytes(ids).decode()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda path, local_files_only: Tokenizer())))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(replay, "system_info", lambda: {})
    monkeypatch.setattr(replay, "admission", lambda: {})
    monkeypatch.setattr(replay, "version", lambda name: "fixture")
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(variable, "1")
    calls = []

    def generate(argv, *, stdout, **kwargs):
        mode = argv[argv.index("--kv-cache") + 1]
        assert ("--kv-center-keys" in argv) == (mode != "f16")
        assert ("--kv-orthogonal-sketch" in argv) == (mode != "f16")
        assert float(argv[argv.index("--video-seconds-per-pair") + 1]) == 112.5
        path = Path(argv[argv.index("--tokens-file") + 1])
        ids = list(map(int, path.read_text().split()))
        assert ids[:512] == [512] * 512
        calls.append((mode, bytes(ids[512:]).decode()))
        reply = b"07:30" if mode == "f16" else b"00:00"
        stdout.write(json.dumps({"tokens": [*reply, 0], "kv_orthogonal_sketch": mode != "f16"}))

    monkeypatch.setattr(replay.subprocess, "run", generate)
    monkeypatch.setattr(sys, "argv", ["replay", "--model", str(model), "--native-cli", str(native),
                                     "--timeline-control", str(control), "--output-dir", str(out),
                                     "--modes", "f16", "tq3_5", "--kv-center-keys", "--kv-orthogonal-sketch"])
    replay.main()
    assert histories == [None, "07:30"]
    assert calls == [("f16", ""), ("f16", "07:30"), ("tq3_5", ""), ("tq3_5", "07:30")]
    results = json.loads((out / "summary.json").read_text())
    assert all(r["same_prompt_as_f16"] and r["content_token_parity_with_mlx"] is None
               and r["same_prompt_as_mlx"] is None for r in results)
    assert results[-1]["exact_token_parity_with_f16"] is False
    manifest = json.loads((out / "manifest.json").read_text())
    assert (manifest["source_model_revision"], manifest["model_revision"]) == ("source-revision", model.name)


@pytest.mark.parametrize("tokens", [[512, 13, 512], [512]])
def test_qwen25_rejects_mismatched_video_slots(tokens):
    tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: "one <video>",
                                convert_ids_to_tokens=lambda i: "<video>", encode=lambda *args, **kwargs: tokens)
    with pytest.raises(ValueError, match="one slot"):
        replay.qwen25_prompt(tokenizer, None, 512, 2)


def test_video_coverage_counts_feature_slots_across_timestamp_tokens():
    prompt = [1, 9, 9, 2, 3, 9, 9, 4]
    indices = [0, 1, 50, 51]
    raw = {"last_prefill_packed_token_range": [1, 6],
           "paged_kv_memory": {"resident_code_bytes": 64, "spilled_payload_bytes": 0, "resident_key_center_bytes": 8}}

    def coverage(onset, mode, result):
        return replay.video_page_coverage(prompt, 9, 2, indices, onset, mode, result)

    row = coverage(51, "tq2_5", raw)
    assert row == {"video_feature_tokens": 4, "packed_video_feature_tokens": 3, "onset_frame_sampled": True,
                   "feature_tokens_per_pair": 2, "packed_onset_pair_feature_tokens": 1,
                   "resident_key_center_bytes_after_generation": 8}
    assert coverage(12, "tq2_5", raw)["packed_onset_pair_feature_tokens"] is None
    assert coverage(0, "tq2_5", {})["packed_video_feature_tokens"] is None
    assert coverage(0, "f16", {})["packed_onset_pair_feature_tokens"] == 0
    raw["paged_kv_memory"]["resident_code_bytes"] = 0
    with pytest.raises(ValueError, match="without stored codes"):
        coverage(0, "tq3_5", raw)
