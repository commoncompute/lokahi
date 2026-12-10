"""Replay a local timestamp fixture through native video-capable Qwen KV modes."""

from __future__ import annotations

import argparse
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

from benchmarks import phase1_fixtures as fixtures
from benchmarks.benchmark_mlx_phase1 import _validate_snapshot_file
from benchmarks.benchmark_native_retrieval import (
    MODES, TURBOQUANT_MODES, add_page_layout, confirm_page_layout, digest, layout_for_mode, validate_page_layout, write_json,
)
from benchmarks.native_kv_evidence import count_packed_positions
from lokahi.lab.system import admission, real_path, system_info


def replay_frames(workload):
    count = workload["frames"]
    # Early controls used a consecutive 2 fps clip.
    fields = {"source_frame_count", "source_frame_indices", "source_duration_seconds"}
    if fields.intersection(workload) and not fields.issubset(workload):
        raise ValueError("incomplete source timeline in the MLX control")
    source_count = workload.get("source_frame_count", count)
    indices = fixtures.video_sample_indices(count, source_count)
    duration = source_count / fixtures.VIDEO_FPS
    if (workload["fps"] != fixtures.VIDEO_FPS
            or workload.get("source_frame_indices", indices) != indices
            or workload.get("source_duration_seconds", duration) != duration):
        raise ValueError("the source timeline differs from the MLX control")
    frames, expected = fixtures.video_frames(count, source_frame_count=source_count)
    if fixtures.sha256_bytes(frames.tobytes()) != workload["rgb_sha256"]:
        raise ValueError("the generated frame fixture differs from the control")
    return frames, expected, indices


def video_messages(first_reply):
    messages = [{"role": "user", "content": [{"type": "video"},
                 {"type": "text", "text": fixtures.VIDEO_QUESTIONS[0]}]}]
    if first_reply is not None:
        messages.extend([{"role": "assistant", "content": first_reply},
                         {"role": "user", "content": fixtures.VIDEO_QUESTIONS[1]}])
    return messages


def video_prompt(processor, frames, indices, fps, patch, first_reply=None, *, disable_thinking=False):
    text = processor.tokenizer.apply_chat_template(video_messages(first_reply), tokenize=False, add_generation_prompt=True,
                                                   **({"enable_thinking": False} if disable_thinking else {}))
    processed = processor(text=text, add_special_tokens=False, videos=[frames],
                          video_metadata=[{"frames_indices": indices, "fps": fps}])
    count, height, width, _ = frames.shape
    grid, = processed["video_grid_thw"].tolist()
    if grid != [(count + 1) // 2, height // patch, width // patch]:
        raise ValueError("the replay requires a fixture whose RGB frames need no resize or resampling")
    prompt, = processed["input_ids"].tolist()
    return prompt


def qwen25_prompt(tokenizer, template, video_id, rows, first_reply=None):
    """Qwen2.5-VL represents the timeline with one contiguous run of video tokens."""
    marker = tokenizer.convert_ids_to_tokens(video_id)
    text = tokenizer.apply_chat_template(video_messages(first_reply), chat_template=template,
                                         tokenize=False, add_generation_prompt=True)
    if not marker or text.count(marker) != 1:
        raise ValueError("expected one video placeholder in the checkpoint's chat template")
    ids = tokenizer.encode(text.replace(marker, marker * rows), add_special_tokens=False)
    indices = [i for i, token in enumerate(ids) if token == video_id]
    if not indices or len(indices) != rows or indices[-1] - indices[0] + 1 != rows:
        raise ValueError("video tokens must form a single run with one slot per feature row")
    return ids


def write_prompt(path, prompt, cap, context_limit):
    if context_limit is not None and len(prompt) + cap > context_limit:
        raise ValueError("the prompt and answer exceed the checkpoint context")
    path.write_text("\n".join(map(str, prompt)) + "\n")
    return path, len(prompt), digest(path)


def video_page_coverage(prompt, video_token, rows_per_pair, source_indices, onset_frame, mode, result):
    """Count visual slots on cold pages at the query that predicts the first answer token."""
    slots = [i for i, token in enumerate(prompt) if token == video_token]
    if rows_per_pair < 1 or len(slots) != (len(source_indices) + 1) // 2 * rows_per_pair:
        raise ValueError("video feature slots do not match the replayed frame pairs")
    # A generated event can fall between samples. Only attribute an onset
    # when the frame at that source index is actually in the prompt.
    onset_slots = None
    if onset_frame in source_indices:
        start = source_indices.index(onset_frame) // 2 * rows_per_pair
        onset_slots = slots[start:start + rows_per_pair]
    bounds = result.get("last_prefill_packed_token_range")
    memory = result.get("paged_kv_memory", {})
    if mode not in TURBOQUANT_MODES:
        bounds = [0, 0]
    if bounds is not None:
        begin, end = bounds
        if not 0 <= begin <= end <= len(prompt):
            raise ValueError("invalid packed token range at the final video prompt query")
        if end > begin and memory.get("resident_code_bytes") == 0 and memory.get("spilled_payload_bytes") == 0:
            raise ValueError("decoder reported packed video prompt tokens without stored codes")

    return {"video_feature_tokens": len(slots), "packed_video_feature_tokens": count_packed_positions(bounds, slots),
            "onset_frame_sampled": onset_slots is not None, "feature_tokens_per_pair": rows_per_pair,
            "packed_onset_pair_feature_tokens": count_packed_positions(bounds, onset_slots),
            "resident_key_center_bytes_after_generation": memory.get("resident_key_center_bytes")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "metal"), default="metal",
                        help="use CPU for fixture correctness or Metal for the paired hardware replay")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mlx-control", type=Path, help="match the source checkpoint, prompts and timeline")
    source.add_argument("--timeline-control", type=Path,
                        help="reuse only the source clip and questions, comparing to the target checkpoint's native FP16")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--kv-fp16-tail", type=int, metavar="TOKENS",
                        help="keep 32 to 256 recent tokens in FP16 in TurboQuant modes (default 128)")
    parser.add_argument("--kv-fp16-layers", type=int, default=0,
                        help="keep this many early layers in FP16 for TurboQuant")
    parser.add_argument("--kv-orthogonal-sketch", action="store_true", help="use an orthogonal residual projection in packed modes")
    parser.add_argument("--kv-center-keys", action="store_true", help="center cold-page keys in TurboQuant modes")
    parser.add_argument("--prefill-f32-inputs", action="store_true", help="use FP32 projection inputs in every Metal arm")
    parser.add_argument("--history", choices=("mlx", "native", "fp16"),
                        help="use the MLX reply, each mode's own reply, or the shared native FP16 reply on turn two")
    add_page_layout(parser)
    args = parser.parse_args()
    validate_page_layout(parser, args)
    matched_mlx = args.mlx_control is not None
    if args.history is None:
        args.history = "mlx" if matched_mlx else "fp16"
    if args.history == "mlx" and not matched_mlx:
        parser.error("--history mlx requires a checkpoint-matched --mlx-control")
    if args.kv_fp16_tail is not None and (not 32 <= args.kv_fp16_tail <= 256
                                          or not set(args.modes).intersection(TURBOQUANT_MODES)):
        parser.error("--kv-fp16-tail requires 32 to 256 tokens and a TurboQuant mode")
    if args.kv_orthogonal_sketch and not set(args.modes).intersection(TURBOQUANT_MODES):
        parser.error("--kv-orthogonal-sketch requires a TurboQuant mode")
    if args.prefill_f32_inputs and args.backend != "metal":
        parser.error("--prefill-f32-inputs requires Metal")
    if args.kv_center_keys and not set(args.modes).intersection(TURBOQUANT_MODES):
        parser.error("--kv-center-keys requires a TurboQuant mode")
    if args.modes[0] != "f16" or len(set(args.modes)) != len(args.modes):
        parser.error("start with f16 and list each KV mode once")
    if args.kv_fp16_layers < 0 or (args.kv_fp16_layers and not set(args.modes).intersection(TURBOQUANT_MODES)):
        parser.error("use a nonnegative FP16 layer count with a TurboQuant mode")

    control_path = real_path(args.mlx_control or args.timeline_control)
    control = json.loads(control_path.read_text())
    workload = control["workload"]
    if workload["id"] != "video-timestamp-grounding" or workload["temporal_patch_size"] != 2:
        parser.error("use a video timestamp receipt with two frames per temporal patch")
    model = real_path(args.model)
    if matched_mlx and model.name != control["model"]["revision"]:
        parser.error("use the local model revision pinned in the MLX control")
    home = real_path(Path.home())
    out = real_path(args.output_dir, exists=False)
    if out.parent.stat().st_dev != home.stat().st_dev or not out.is_relative_to(home):
        parser.error("write the video replay on the internal SSD")
    native = real_path(args.native_cli)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    admission()
    assets = {}
    for path in sorted(model.iterdir()):
        if path.suffix in (".json", ".jinja", ".safetensors"):
            _validate_snapshot_file(path, home, home.stat().st_dev)
            assets[path.name] = digest(path)
    if matched_mlx:
        for weight in control["model"]["artifact"]["weights"]:
            if assets.get(weight["filename"]) != weight["sha256"]:
                parser.error("the local checkpoint differs from the control's weights")
    frames, expected, indices = replay_frames(workload)
    _, height, width, _ = frames.shape
    fps = workload["fps"]
    cap = workload["output_token_cap_per_turn"]
    reference_turns = control["repetitions"][0]["turns"]
    if [turn["timestamp_score"]["expected_seconds"] for turn in reference_turns] != list(expected):
        raise ValueError("the generated event times differ from the MLX control")
    mlx_reply = reference_turns[0]["response_text"] if matched_mlx else None
    config = json.loads((model / "config.json").read_text())
    vision = config["vision_config"]
    patch = vision["patch_size"]
    factor = patch * vision.get("spatial_merge_size", 2)
    rows_per_pair = (height // factor) * (width // factor)
    text_config = config.get("text_config", config)
    context_limit = text_config["max_position_embeddings"]
    flags = workload.get("chat_template_flags", {}) if matched_mlx else {}
    if not matched_mlx and config.get("model_type") in ("qwen3_5", "qwen3_5_moe"):
        flags = {"enable_thinking": False}
    if flags not in ({}, {"enable_thinking": False}):
        raise ValueError("unrecognized video chat-template flags in the MLX control")
    seconds_per_pair = None
    if config.get("model_type") == "qwen2_5_vl":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
        template_path = model / "chat_template.json"
        template = (json.loads(template_path.read_text())["chat_template"]
                    if template_path.exists() else tokenizer.chat_template)
        if height % factor or width % factor or vision.get("temporal_patch_size", 2) != 2:
            parser.error("the Qwen2.5-VL fixture must align with the model's temporal and spatial patches")
        pairs = (len(frames) + 1) // 2
        feature_rows = pairs * rows_per_pair
        seconds_per_pair = workload.get("source_frame_count", len(frames)) / fps / pairs
        prompt_for = partial(qwen25_prompt, tokenizer, template, config["video_token_id"], feature_rows)
        processor_package = "transformers"
    else:
        from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

        processor = Qwen3VLProcessor.from_pretrained(str(model), local_files_only=True)
        tokenizer = processor.tokenizer

        prompt_for = partial(video_prompt, processor, frames, indices, fps, patch,
                             disable_thinking="enable_thinking" in flags)
        processor_package = "mlx-vlm"
    generation = model / "generation_config.json"
    generation_config = json.loads(generation.read_text()) if generation.exists() else {}
    eos = generation_config.get("eos_token_id")
    if eos is None or eos == []:
        eos = config.get("eos_token_id", text_config.get("eos_token_id", []))
    eos = {eos} if isinstance(eos, int) else set(eos)
    tokenizer_eos = getattr(tokenizer, "eos_token_id", None)
    if tokenizer_eos is not None:
        eos.add(tokenizer_eos)

    out.mkdir(exist_ok=False)
    ppm_files = []
    for index, frame in enumerate(frames):
        path = out / f"frame-{index:03d}.ppm"
        path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + frame.tobytes())
        ppm_files.append(str(path))
    prompts = {}
    replies = (None, mlx_reply) if matched_mlx else (None,)
    for index, reply in enumerate(replies):
        prompt = prompt_for(reply)
        if matched_mlx and fixtures.sha256_bytes(json.dumps([prompt]).encode()) != reference_turns[index]["prompt_sha256"]:
            raise ValueError("the native prompt differs from the control's token IDs")
        prompts[index, reply] = write_prompt(out / f"turn-{index + 1}.tokens", prompt, cap, context_limit)
    mlx_prompt_hashes = [prompts[i, reply][2] for i, reply in enumerate(replies)] if matched_mlx else []

    write_json(out / "manifest.json", {
        "evidence_kind": "correctness on a generated clip with a local checkpoint",
        "hardware": system_info(), "backend": args.backend, "model_revision": model.name, "model_sha256": assets,
        "runner_sha256": digest(native), "fixture_sha256": digest(Path(fixtures.__file__)),
        "script_sha256": digest(Path(__file__)), "mlx_control_sha256": digest(control_path),
        "processor_package": processor_package, "processor_version": version(processor_package),
        "mlx_control_workload": workload, "matched_mlx_control": matched_mlx,
        "source_model_revision": control["model"]["revision"], "seconds_per_pair": seconds_per_pair,
        "native_repetitions_per_turn": 1, "native_warmups": 0,
        "prefill_f32_inputs": args.prefill_f32_inputs,
        "modes": args.modes, "kv_fp16_layers": args.kv_fp16_layers, "kv_center_keys": args.kv_center_keys, "kv_page_layout": args.kv_page_layout,
        "kv_orthogonal_sketch": args.kv_orthogonal_sketch,
        "kv_fp16_tail": args.kv_fp16_tail,
        "prompts_sha256": [sha for _, _, sha in prompts.values()],
        "history_mode": args.history,
        "history": {"mlx": "use the saved MLX reply for every second turn",
                    "fp16": "use the target checkpoint's native FP16 reply for every second turn",
                    "native": "each native mode uses its own first reply for turn two"}[args.history],
    })
    rows = []
    fp16_tokens = {}
    fp16_prompts = {}
    fp16_reply = None
    for mode in args.modes:
        first_reply = None
        for index in range(2):
            turn = index + 1
            prefix = out / f"turn-{turn}.{mode}"
            history = None
            if turn == 2:
                history = {"native": first_reply, "fp16": fp16_reply, "mlx": mlx_reply}[args.history]
            if (index, history) not in prompts:
                prompts[index, history] = write_prompt(out / f"turn-{turn}.{mode}.tokens",
                                                       prompt_for(history), cap, context_limit)
            path, length, prompt_sha = prompts[index, history]
            command = [str(native), "generate", "--model", str(model), "--backend", args.backend, "--kv-cache", mode,
                       "--max-context", str(length + cap), "--max-new", str(cap),
                       "--tokens-file", str(path), "--video-frames", ",".join(ppm_files)]
            if args.backend == "metal":
                command.extend(["--prefill-f32-inputs", str(int(args.prefill_f32_inputs))])
            if seconds_per_pair is not None:
                command.extend(["--video-seconds-per-pair", str(seconds_per_pair)])
            retained = args.kv_fp16_layers if mode in TURBOQUANT_MODES else 0
            if mode in TURBOQUANT_MODES and args.kv_fp16_tail is not None:
                command.extend(["--kv-fp16-tail", str(args.kv_fp16_tail)])
            orthogonal = args.kv_orthogonal_sketch and mode in TURBOQUANT_MODES
            if orthogonal:
                command.append("--kv-orthogonal-sketch")
            layout = layout_for_mode(mode, args.kv_page_layout)
            centered = args.kv_center_keys and mode in TURBOQUANT_MODES
            if layout != "standard":
                command.extend(["--kv-page-layout", layout])
            if centered:
                command.append("--kv-center-keys")
            if retained:
                command.extend(["--kv-fp16-layers", str(retained)])
            write_json(Path(f"{prefix}.invocation.json"), {"args": command, "admission": admission()})
            with open(f"{prefix}.raw.json", "x") as stdout, open(f"{prefix}.stderr", "x") as stderr:
                subprocess.run(command, check=True, stdout=stdout, stderr=stderr, timeout=1200)
            result = json.loads(Path(f"{prefix}.raw.json").read_text())
            confirm_page_layout(result, layout)
            if orthogonal and not result.get("kv_orthogonal_sketch"):
                raise ValueError("decoder did not confirm the requested orthogonal sketch")
            tokens = result["tokens"]
            content = tokens[:-1] if tokens and tokens[-1] in eos else tokens
            if mode == "f16":
                fp16_tokens[turn] = tokens
                fp16_prompts[turn] = prompt_sha
            response = tokenizer.decode(content, skip_special_tokens=True)
            if turn == 1:
                first_reply = response
                if mode == "f16":
                    fp16_reply = response
            row = {"mode": mode, "kv_fp16_layers": retained, "kv_center_keys": centered, "kv_page_layout": layout, "kv_orthogonal_sketch": orthogonal, "turn": turn, "response": response,
                   "video_page_coverage": video_page_coverage(
                       list(map(int, path.read_text().split())), config["video_token_id"], rows_per_pair,
                       indices, expected[index] * fps, mode, result),
                   "kv_fp16_tail": (args.kv_fp16_tail or 128) if mode in TURBOQUANT_MODES else None,
                   "prompt_sha256": prompt_sha, "same_prompt_as_mlx": prompt_sha == mlx_prompt_hashes[index] if matched_mlx else None,
                   "same_prompt_as_f16": prompt_sha == fp16_prompts[turn],
                   "timestamp_score": fixtures.score_timestamp(response, expected[index]),
                   "exact_token_parity_with_f16": tokens == fp16_tokens[turn],
                   "content_token_parity_with_mlx": content == reference_turns[index]["token_ids"] if matched_mlx else None}
            write_json(Path(f"{prefix}.score.json"), row)
            print(json.dumps(row), flush=True)
            rows.append(row)
    write_json(out / "summary.json", rows)


if __name__ == "__main__":
    main()
