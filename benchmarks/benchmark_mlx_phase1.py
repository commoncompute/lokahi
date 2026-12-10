"""Offline MLX control worker for one Phase 1 scoreboard row."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import time
from typing import Any

from benchmarks import phase1_fixtures as fixtures
from benchmarks.benchmark_mlx_lm import (
    _artifact_metadata,
    _distribution,
    _hardware,
    _run_batch,
    validate_local_snapshot,
)
from benchmarks.commoncompute_model_ladder import (
    PHASE1_WORKLOADS,
    load_model_ladder,
    phase1_matrix,
    phase1_model,
)


CODE_ROWS = PHASE1_WORKLOADS[:2]
VISION_ROWS = PHASE1_WORKLOADS[-2:]
PREFIX_SIZES = (16384, 32768, 65536)
FRAME_COUNTS = (64, 128, 256)
CODE_OUTPUT_TOKENS = 512
BATCH_PREFIX_TOKENS = 4096
CODE_ALLOCATOR_CACHE_BYTES = 512 * 1024**2
PHASE1_WARMUPS = 3
PHASE1_REPETITIONS = 5


def snapshot_path(root: Path, entry: dict) -> Path:
    repository = entry["repo"].replace("/", "--")
    return root / f"models--{repository}" / "snapshots" / entry["revision"]


def _validate_snapshot_file(path: Path, home: Path, device: int) -> None:
    """Check each cache/blob link before following it, including deduplicated weights."""
    for _ in range(40):
        if not path.is_relative_to(home):
            raise ValueError("snapshot artifact points outside the internal home directory")
        parts = path.relative_to(home).parts
        current = home
        for index, part in enumerate(parts):
            current /= part
            info = current.lstat()
            if info.st_dev != device:
                raise ValueError("snapshot artifact is on a different filesystem from the internal SSD")
            if stat.S_ISLNK(info.st_mode):
                destination = current.parent / os.readlink(current)
                path = Path(os.path.normpath(destination.joinpath(*parts[index + 1:])))
                break
        else:
            if not parts or not stat.S_ISREG(info.st_mode):
                raise ValueError("snapshot artifacts must be regular files")
            return
    raise ValueError("snapshot artifact contains too many symbolic links")


def admit_hardware() -> dict:
    from lokahi.lab.system import admission

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Phase 1 MLX baselines require a physical Apple Silicon Mac")
    return admission()


def _versions(ladder: dict, workload: str) -> dict:
    pins = {"mlx": ladder["mlx_lm_baseline"]["mlx_version"]}
    if workload in VISION_ROWS:
        pins["mlx-vlm"] = phase1_matrix(ladder)["mlx_vlm_version"]
    else:
        pins["mlx-lm"] = ladder["mlx_lm_baseline"]["mlx_lm_version"]
    for package, expected in pins.items():
        actual = metadata.version(package)
        if actual != expected:
            raise ValueError(f"{package} {actual} does not match the ladder pin {expected}")
    packages = list(pins) + ["transformers"]
    if workload in VISION_ROWS:
        packages.extend(("Pillow", "numpy"))
    if workload == "structured-tool-call":
        # MLX-VLM's LLGuidance adapter is also used as an MLX-LM logits processor.
        packages.extend(("mlx-vlm", "llguidance"))
    return {"python": platform.python_version(), **{name: metadata.version(name) for name in packages}}


def _prefill_prefix(mx, model, prefix):
    from mlx_lm.generate import BatchGenerator

    if not prefix:
        raise ValueError("a non-empty prefix is required")

    # Build the snapshot with the same batched attention and cache types as
    # a cold request. The trailing segment keeps the prefix in prefill so
    # we can export it before the scheduler samples any tokens.
    generator = BatchGenerator(model, max_tokens=1, completion_batch_size=1, prefill_batch_size=1)
    started = time.perf_counter()
    try:
        uid, = generator.insert_segments([[prefix, prefix[-1:]]])
        while True:
            responses, generated = generator.next()
            if generated or len(responses) != 1:
                raise RuntimeError("MLX-LM did not stay in prefill while building the shared prefix")
            response, = responses
            if response.uid != uid or response.end_of_prompt:
                raise RuntimeError("MLX-LM crossed the shared prefix boundary")
            if response.end_of_segment:
                cache, processed = generator.remove([uid], return_prompt_caches=True)[uid]
                break
        if processed != prefix or any(layer.offset != len(prefix) for layer in cache):
            raise RuntimeError("MLX prefix cache does not cover the entire shared prefix")
        mx.eval([layer.state for layer in cache])
    finally:
        generator.close()
    return cache, (time.perf_counter() - started) * 1000


def _decode_before_eos(tokenizer, tokens):
    eos = set(tokenizer.eos_token_ids)
    stop = next((i for i, token in enumerate(tokens) if token in eos), len(tokens))
    return tokenizer.decode(tokens[:stop], skip_special_tokens=True)


def _code_benchmark(mx, snapshot, workload, prefix_tokens, warmups, repetitions, artifact):
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.utils import load

    lanes = 1 if workload == "shared-prefix-repo-edit" else 4
    if lanes == 4:
        prefix_tokens = BATCH_PREFIX_TOKENS
    config = json.loads((snapshot / "config.json").read_text())
    # Bound both the batch and the retained prefix conservatively, as if all
    # layers kept full-length FP16/BF16 K and V.
    token_bytes = 4 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"]
    cache_bytes = token_bytes * (lanes * (prefix_tokens + CODE_OUTPUT_TOKENS + 512) + prefix_tokens)
    weight_bytes = sum(weight["bytes"] for weight in artifact["weights"])
    recommended = mx.device_info()["max_recommended_working_set_size"]
    if cache_bytes + weight_bytes >= recommended:
        raise ValueError("code workload exceeds the GPU working-set recommendation with warm prefix and batch KV")

    model, tokenizer = load(str(snapshot), lazy=False)
    prefix, suffixes = fixtures.repo_prompts(tokenizer, prefix_tokens, lanes)
    full = [prefix + suffix for suffix in suffixes]
    context_limit = config.get("max_position_embeddings")
    if context_limit and max(map(len, full)) + CODE_OUTPUT_TOKENS > context_limit:
        raise ValueError(f"code workload exceeds the snapshot context limit of {context_limit} tokens")
    sampler = make_sampler(temp=0.0)
    cache, setup_ms = _prefill_prefix(mx, model, prefix)
    mx.clear_cache()
    rows = []
    for index in range(warmups + repetitions):
        pair = {}
        order = ("cold", "reused") if index % 2 == 0 else ("reused", "cold")
        for mode in order:
            admit_hardware()
            started = time.perf_counter()
            caches = [deepcopy(cache) for _ in suffixes] if mode == "reused" else None
            clone_ms = (time.perf_counter() - started) * 1000 if caches is not None else 0
            result = _run_batch(mx=mx, model=model, batch_generator_type=BatchGenerator, sampler=sampler,
                                prompts=suffixes if caches is not None else full,
                                output_tokens=CODE_OUTPUT_TOKENS, caches=caches)
            del caches
            responses = [_decode_before_eos(tokenizer, tokens) for tokens in result["token_ids"]]
            pair[mode] = {**result, "response_text": responses, "cache_clone_ms": clone_ms,
                          "exact_edits": [fixtures.edit_matches(text) for text in responses]}
        if index >= warmups:
            rows.append({"order": order, **pair})

    invariant = all(row[mode]["token_ids"] == rows[0][mode]["token_ids"]
                    for row in rows for mode in ("cold", "reused"))
    identical = all(row["cold"]["token_ids"] == row["reused"]["token_ids"] for row in rows)
    scores = {mode: sum(any(row[mode]["exact_edits"]) for row in rows) for mode in ("cold", "reused")}
    correctness = {
        "repetition_token_invariance": invariant, "cold_reused_exact_token_parity": identical,
        "exact_edit_runs": scores, "scored_runs_per_mode": len(rows),
    }
    if lanes == 1:
        correctness["untimed_prompt_lookup_replay"] = fixtures.replay_prompt_lookup(
            full[0], rows[0]["reused"]["token_ids"][0],
        )
    parameters = {
        "shared_prefix_tokens": len(prefix), "suffix_tokens": [len(suffix) for suffix in suffixes],
        "output_tokens_per_sequence": CODE_OUTPUT_TOKENS, "batch_size": lanes,
        "prompt_sha256": fixtures.sha256_bytes(json.dumps(full).encode()),
        "prefix_setup_ms": setup_ms, "retained_prefix_bytes": sum(layer.nbytes for layer in cache),
        "prefix_cache_build": "MLX-LM BatchGenerator prefill segment",
        "timed_speculation": False, "kv_dtype": str(cache[0].keys.dtype), "kv_quantization": "disabled",
        "allocator_cache_limit_bytes": CODE_ALLOCATOR_CACHE_BYTES,
    }
    summary = {mode: _summarize([row[mode] for row in rows]) for mode in ("cold", "reused")}
    summary["ttft_median_saved_ms"] = summary["cold"]["ttft_ms"]["median"] - summary["reused"]["ttft_ms"]["median"]
    return parameters, rows, summary, correctness


def _summarize(rows):
    metrics = ("ttft_ms", "decode_tokens_per_second", "wall_time_seconds", "peak_memory_gb")
    result = {}
    for metric in metrics:
        samples = [row[metric] for row in rows if row[metric] is not None]
        result[metric] = _distribution(samples) if samples else None
    return result


def _timing(mx, start, times, token_count):
    return {
        "ttft_ms": (times[0] - start) * 1000 if times else None,
        "decode_tokens_per_second": (token_count - 1) / (times[-1] - times[0])
        if len(times) >= 2 else None,
        "wall_time_seconds": time.perf_counter() - start,
        "peak_memory_gb": mx.get_peak_memory() / 1e9,
    }


def _tool_benchmark(mx, snapshot, warmups, repetitions):
    from mlx_lm.generate import generate_step
    from mlx_lm.utils import load
    from mlx_vlm.structured import build_json_schema_logits_processor

    model, tokenizer = load(str(snapshot), lazy=False)
    text = tokenizer.apply_chat_template([{"role": "user", "content": fixtures.TOOL_REQUEST}],
                                         tokenize=False, add_generation_prompt=True)
    prompt = tokenizer.encode(text, add_special_tokens=False)
    grammar = build_json_schema_logits_processor(tokenizer._tokenizer, fixtures.TOOL_SCHEMA)
    rows = []
    for index in range(warmups + repetitions):
        mx.reset_peak_memory()
        started = time.perf_counter()
        tokens, times = [], []
        eos = set(tokenizer.eos_token_ids)
        with_token_mask = generate_step(mx.array(prompt), model, max_tokens=128,
                                        logits_processors=[grammar.clone()])
        try:
            for token, _ in with_token_mask:
                if token in eos:
                    break
                tokens.append(int(token))
                times.append(time.perf_counter())
        finally:
            with_token_mask.close()
            mx.synchronize()
        result = _timing(mx, started, times, len(tokens))
        decoded = tokenizer.decode(tokens, skip_special_tokens=True)
        try:
            value = json.loads(decoded)
        except ValueError:
            value = None
        valid = (isinstance(value, dict) and value.keys() == {"name", "arguments"}
                 and value["name"] in fixtures.TOOL_SCHEMA["properties"]["name"]["enum"]
                 and isinstance(value["arguments"], dict) and value["arguments"].keys() == {"city", "days"}
                 and isinstance(value["arguments"]["city"], str) and type(value["arguments"]["days"]) is int)
        if index >= warmups:
            rows.append({**result, "token_ids": tokens, "response_text": decoded,
                         "schema_valid": valid, "expected_tool_call": valid and value == fixtures.TOOL_EXPECTED})
    params = {"prompt_tokens": len(prompt), "output_token_cap": 128, "schema": fixtures.TOOL_SCHEMA,
              "prompt_sha256": fixtures.sha256_bytes(json.dumps(prompt).encode())}
    return params, rows, _summarize(rows), {
        "repetition_token_invariance": all(row["token_ids"] == rows[0]["token_ids"] for row in rows),
        "schema_valid_runs": sum(row["schema_valid"] for row in rows),
        "expected_tool_call_runs": sum(row["expected_tool_call"] for row in rows),
    }


def _vision_turn(mx, model, processor, messages, inputs, max_tokens, *, disable_thinking=False):
    from mlx_vlm import stream_generate

    mx.reset_peak_memory()
    start = time.perf_counter()
    prompt = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                     **({"enable_thinking": False} if disable_thinking else {}))
    processed = dict(processor(text=prompt, add_special_tokens=False, **inputs))
    mask = processed.pop("attention_mask")
    tokens = processed["input_ids"]
    grid = processed.get("video_grid_thw", processed.get("image_grid_thw")).tolist()
    pixel_dtype = str(processed.get("pixel_values_videos", processed.get("pixel_values")).dtype)
    times, pieces = [], []
    final = None
    for result in stream_generate(model, processor, prompt, temperature=0.0, max_tokens=max_tokens,
                                  mask=mask, skip_special_tokens=True, **processed):
        pieces.append(result.text)
        if result.token_ids is None:
            times.append(time.perf_counter())
        else:
            final = result
    if final is None or not times:
        raise RuntimeError("MLX-VLM emitted no measurable output tokens")
    mx.synchronize()
    content_ids = final.token_ids[:len(times)]
    timing = _timing(mx, start, times, len(content_ids))
    return {**timing, "response_text": "".join(pieces), "token_ids": content_ids,
            "prompt_tokens": tokens.size, "vision_grid_thw": grid, "pixel_dtype": pixel_dtype,
            "prompt_sha256": fixtures.sha256_bytes(json.dumps(tokens.tolist()).encode()),
            "finish_reason": final.finish_reason}


def _vision_benchmark(mx, snapshot, workload, frames, warmups, repetitions, video_duration_seconds=None,
                      video_pairs_per_batch=None, disable_thinking=False):
    from mlx_vlm import load

    model, processor = load(str(snapshot), lazy=False, trust_remote_code=False)
    video = workload == "video-timestamp-grounding"
    if video:
        source_count = frames if video_duration_seconds is None else int(video_duration_seconds * fixtures.VIDEO_FPS)
        indices = fixtures.video_sample_indices(frames, source_count)
        pixels, expected = fixtures.video_frames(frames, source_frame_count=source_count)
        inputs = {"videos": [pixels], "video_metadata": [{
            "frames_indices": indices, "fps": fixtures.VIDEO_FPS,
        }]}
        params = {"frames": frames, "fps": fixtures.VIDEO_FPS, "frame_size_wh": fixtures.VIDEO_SIZE,
                  "source_frame_count": source_count, "source_duration_seconds": source_count / fixtures.VIDEO_FPS,
                  "source_frame_indices": indices,
                  "temporal_patch_size": processor.video_processor.temporal_patch_size, "turns": 2,
                  "prefix_cache": False, "output_token_cap_per_turn": 24,
                  "rgb_sha256": fixtures.sha256_bytes(pixels.tobytes())}
        if disable_thinking:
            params["chat_template_flags"] = {"enable_thinking": False}
        if params["temporal_patch_size"] != 2:
            raise ValueError("the video control requires 2-frame temporal patches")
        if video_pairs_per_batch is not None:
            from benchmarks.mlx_video_tower import BatchedVideoTower

            if model.config.model_type not in ("qwen3_vl", "qwen3_5"):
                raise ValueError("batched video encoding requires a Qwen3-VL or dense Qwen3.5 vision tower")
            model.vision_tower = BatchedVideoTower(model.vision_tower, video_pairs_per_batch)
            params["video_pairs_per_batch"] = video_pairs_per_batch
        first = {"role": "user", "content": [{"type": "video"},
                                            {"type": "text", "text": fixtures.VIDEO_QUESTIONS[0]}]}
    else:
        image = fixtures.ocr_image()
        inputs = {"images": [image]}
        params = {"image_size_wh": fixtures.OCR_SIZE, "output_token_cap": 256,
                  "rgb_sha256": fixtures.sha256_bytes(image.tobytes())}
        first = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": fixtures.OCR_REQUEST}]}
    rows = []
    for index in range(warmups + repetitions):
        if video:
            one = _vision_turn(mx, model, processor, [first], inputs, 24, disable_thinking=disable_thinking)
            if one["vision_grid_thw"][0][0] != frames // 2:
                raise RuntimeError("MLX-VLM consumed a different number of temporal patches")
            two = _vision_turn(mx, model, processor, [first, {"role": "assistant", "content": one["response_text"]},
                               {"role": "user", "content": fixtures.VIDEO_QUESTIONS[1]}], inputs, 24,
                               disable_thinking=disable_thinking)
            turns = [one, two]
            for turn, answer in zip(turns, expected):
                turn["timestamp_score"] = fixtures.score_timestamp(turn["response_text"], answer)
            row = {"turns": turns, "token_ids": [turn["token_ids"] for turn in turns]}
        else:
            row = _vision_turn(mx, model, processor, [first], inputs, 256)
            row["ocr_score"] = fixtures.score_ocr(row["response_text"])
        if index >= warmups:
            rows.append(row)

    correctness = {"repetition_token_invariance": all(row["token_ids"] == rows[0]["token_ids"] for row in rows)}
    if video:
        correctness["timestamps_within_one_second"] = sum(
            turn["timestamp_score"]["within_one_second"] for row in rows for turn in row["turns"])
        correctness["timestamps_scored"] = 2 * len(rows)
        summary = {"turn_1": _summarize([row["turns"][0] for row in rows]),
                   "turn_2": _summarize([row["turns"][1] for row in rows])}
    else:
        correctness["exact_table_runs"] = sum(row["ocr_score"]["exact_table"] for row in rows)
        correctness["matched_cells"] = sum(row["ocr_score"]["matched_cells"] for row in rows)
        correctness["cells_scored"] = sum(row["ocr_score"]["expected_cells"] for row in rows)
        summary = _summarize(rows)
    return params, rows, summary, correctness


def run(args) -> dict[str, Any]:
    from lokahi.lab.system import real_path

    ladder = load_model_ladder(args.ladder)
    entry = phase1_model(ladder, args.workload)
    admission_before = admit_hardware()
    home = real_path(Path.home())
    device = home.stat().st_dev
    root = real_path(args.model_root.expanduser())
    if root.stat().st_dev != device:
        raise ValueError("Phase 1 snapshots must be staged on the internal SSD")
    candidate = real_path(snapshot_path(root, entry))
    for name in candidate.iterdir():
        _validate_snapshot_file(name, home, device)
    snapshot = validate_local_snapshot(candidate, root, entry["revision"])

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    versions = _versions(ladder, args.workload)
    import mlx.core as mx

    if not mx.metal.is_available():
        raise ValueError("Metal is unavailable")
    mx.set_default_device(mx.gpu)
    artifact = _artifact_metadata(snapshot)
    if args.workload in CODE_ROWS:
        mx.set_cache_limit(CODE_ALLOCATOR_CACHE_BYTES)
        result = _code_benchmark(mx, snapshot, args.workload, args.prefix_tokens,
                                 args.warmups, args.repetitions, artifact)
    elif args.workload == "structured-tool-call":
        result = _tool_benchmark(mx, snapshot, args.warmups, args.repetitions)
    else:
        result = _vision_benchmark(mx, snapshot, args.workload, args.frames, args.warmups, args.repetitions,
                                   args.video_duration_seconds, args.video_pairs_per_batch, args.disable_thinking)
    parameters, repetitions, summary, correctness = result
    try:
        admission_after = admit_hardware()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        admission_after = {"error": str(exc)}
    hardware = _hardware()
    return {
        "schema_version": 1, "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_kind": "hardware", "runner": "mlx-vlm" if args.workload in VISION_ROWS else "mlx-lm",
        "model": {**entry, "artifact": artifact}, "hardware": hardware, "software": versions,
        "admission": {"before": admission_before, "after": admission_after},
        "workload": {"id": args.workload, "sampling": "greedy", "warmups": args.warmups,
                     "repetitions": args.repetitions, **parameters},
        "measurement": {
            "input_kind": "generated fixture", "model_load_timed": False, "hardware_video_decode_timed": False,
            "peak_memory": "decimal GB allocated by MLX, not process RSS",
            "code_timing": "MLX-LM batch generation; TTFT is median across lanes, excludes prefix prefill and clone",
            "vision_timing": "MLX-VLM host call includes processor and prefill; decode measures visible tokens",
            "tool_timing": "host call includes grammar state setup, masking and prefill, excludes grammar compilation",
        },
        "summary": summary, "correctness": correctness, "repetitions": repetitions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, choices=PHASE1_WORKLOADS)
    parser.add_argument("--ladder", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefix-tokens", type=int, choices=PREFIX_SIZES, default=PREFIX_SIZES[0])
    parser.add_argument("--frames", type=int, choices=FRAME_COUNTS, default=FRAME_COUNTS[0])
    parser.add_argument("--video-duration-seconds", type=int, choices=fixtures.VIDEO_DURATION_CHOICES,
                        help="sample adjacent frame pairs across this generated video timeline")
    parser.add_argument("--video-pairs-per-batch", type=int,
                        help="encode the sampled video in batches of this many temporal patches")
    parser.add_argument("--warmups", type=int, default=PHASE1_WARMUPS)
    parser.add_argument("--repetitions", type=int, default=PHASE1_REPETITIONS)
    parser.add_argument("--disable-thinking", action="store_true",
                        help="pass enable_thinking=false to the video chat template")
    args = parser.parse_args()
    if args.disable_thinking and args.workload != "video-timestamp-grounding":
        parser.error("--disable-thinking requires the video workload")
    if args.video_pairs_per_batch is not None and (args.video_pairs_per_batch <= 0
                                                  or args.workload != "video-timestamp-grounding"):
        parser.error("--video-pairs-per-batch requires a positive count and the video workload")
    if args.warmups < 0 or args.repetitions <= 0:
        parser.error("warmups must be non-negative and repetitions positive")
    report = run(args)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
