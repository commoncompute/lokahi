"""Score native Gemma 4 cache modes on the exact inputs of a local MLX video reference."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

from benchmarks.benchmark_mlx_gemma4_video import video_prompt
from benchmarks.benchmark_mlx_phase1 import _validate_snapshot_file
from benchmarks.benchmark_native_retrieval import (
    MODES, TURBOQUANT_MODES, add_page_layout, checked_generation,
    digest, layout_for_mode, validate_page_layout, write_json,
)
from benchmarks.benchmark_native_video import replay_frames, write_prompt
from benchmarks.native_kv_evidence import count_packed_positions, generation_cache_evidence
from benchmarks.phase1_fixtures import score_timestamp, sha256_bytes
from lokahi.lab.system import admission, real_path, system_info


def gemma4_frame(processor, frame):
    """Recover the preprocessed RGB frame and verify its non-padding patch rows."""
    import numpy as np

    data = processor([frame.transpose(2, 0, 1)[None]])
    if data["num_frames_per_video"] != [1]:
        raise ValueError("each Gemma 4 input must yield exactly one frame")
    positions = np.asarray(data["video_position_ids"])[0, 0]
    keep = (positions >= 0).all(axis=1)
    positions = positions[keep]
    pixels = np.asarray(data["pixel_values_videos"])[0, 0][keep]
    if not len(positions):
        raise ValueError("empty Gemma 4 frame")
    cols, rows = positions.max(axis=0) + 1
    yy, xx = np.indices((rows, cols))
    if not np.array_equal(positions, np.stack((xx.ravel(), yy.ravel()), axis=-1)):
        raise ValueError("the Gemma 4 decoder expects row-major spatial patches")
    patch = processor.patch_size
    samples = np.rint(255 * pixels)
    if (samples.min() < 0 or samples.max() > 255 or
            not np.allclose(samples / 255, pixels, rtol=0, atol=1e-7)):
        raise ValueError("the processed Gemma 4 frame cannot be represented as uint8 RGB")
    rgb = samples.astype(np.uint8).reshape(rows, cols, patch, patch, 3).transpose(0, 2, 1, 3, 4)
    count, = data["num_soft_tokens_per_frame"]
    if count * processor.pooling_kernel_size**2 != len(pixels):
        raise ValueError("Gemma 4 pooled token count differs from its patch grid")
    return np.ascontiguousarray(rgb.reshape(rows * patch, cols * patch, 3)), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--timeline-control", type=Path, required=True)
    parser.add_argument("--mlx-reference", type=Path, required=True, help="completed Gemma 4 reference directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "metal"), default="metal")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=["f16", "tq3_5", "tq2_5"])
    parser.add_argument("--kv-center-keys", action="store_true")
    parser.add_argument("--kv-pack-512", action="store_true", help="enable experimental 512-wide packed heads")
    add_page_layout(parser)
    args = parser.parse_args()
    validate_page_layout(parser, args)
    if args.modes[0] != "f16" or len(args.modes) != len(set(args.modes)):
        parser.error("list f16 first and each cache mode once")
    if args.kv_center_keys and not set(args.modes).intersection(TURBOQUANT_MODES):
        parser.error("key centering requires a packed mode")
    if args.kv_pack_512 and not set(args.modes).intersection(TURBOQUANT_MODES):
        parser.error("512-wide packing requires a packed mode")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    admission()
    from mlx_vlm.models.gemma4.processing_gemma4 import Gemma4Processor

    model, native = real_path(args.model), real_path(args.native_cli)
    source, reference = real_path(args.timeline_control), real_path(args.mlx_reference)
    out, home = real_path(args.output_dir, exists=False), real_path(Path.home())
    if not out.is_relative_to(home) or out.parent.stat().st_dev != home.stat().st_dev:
        parser.error("write the native comparison on the internal SSD")
    read = lambda path: json.loads(path.read_text())
    ref = read(reference / "manifest.json")
    assets = {}
    for path in sorted(model.iterdir()):
        if path.suffix in (".json", ".jinja", ".safetensors"):
            _validate_snapshot_file(path, home, home.stat().st_dev)
            assets[path.name] = digest(path)
    if assets != ref["model_sha256"] or digest(source) != ref["timeline_sha256"]:
        parser.error("the checkpoint and source timeline must match the MLX reference")
    workload = read(source)["workload"]
    frames, expected, indices = replay_frames(workload)
    if workload["rgb_sha256"] != ref["rgb_sha256"] or indices != ref["source_frame_indices"]:
        parser.error("the MLX reference has different sampled frames")
    processor = Gemma4Processor.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    config = read(model / "config.json")
    if config.get("model_type") != "gemma4":
        parser.error("select a Gemma 4 video checkpoint")
    context_limit = config["text_config"].get("max_position_embeddings", config.get("max_position_embeddings"))
    cap = workload["output_token_cap_per_turn"]
    if cap != ref["output_cap"] or ref["fps"] != workload["fps"]:
        parser.error("the MLX reference has a different output cap or source clock")
    stops = read(model / "generation_config.json")["eos_token_id"]
    stops = {stops} if isinstance(stops, int) else set(stops)
    out.mkdir(exist_ok=False)
    paths, lengths = [], []
    for i, frame in enumerate(frames):
        rgb, count = gemma4_frame(processor.video_processor, frame)
        height, width = rgb.shape[:2]
        path = out / f"frame-{i:03d}.ppm"
        path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + rgb.tobytes())
        paths.append(str(path))
        lengths.append(count)
    prompts, history = [], None
    for turn, onset in enumerate(expected, 1):
        gold = read(reference / f"turn-{turn}.score.json")
        ids = video_prompt(processor, indices, workload["fps"], lengths, history)
        sha = sha256_bytes(json.dumps(ids).encode())
        if (ids != read(reference / f"turn-{turn}.prompt.json") or sha != gold["prompt_sha256"]
                or gold["history"] != history or gold["score"]["expected_seconds"] != onset):
            raise ValueError("the reconstructed prompt, conversation or event time differs from the MLX reference")
        path, length, _ = write_prompt(out / f"turn-{turn}.tokens", ids, cap, context_limit)
        prompts.append((path, length, ids, gold))
        history = gold["response"]
    manifest = {
        "evidence_kind": "paired native video answer correctness", "hardware": system_info(), "backend": args.backend,
        "model_sha256": assets, "timeline_sha256": digest(source), "reference_sha256": digest(reference / "manifest.json"),
        "runner_sha256": digest(native), "script_sha256": digest(Path(__file__)), "processor_version": version("mlx-vlm"),
        "frames_sha256": [digest(Path(p)) for p in paths], "visual_tokens_per_frame": lengths,
        "modes": args.modes, "kv_center_keys": args.kv_center_keys, "kv_pack_512": args.kv_pack_512,
        "kv_page_layout": args.kv_page_layout,
        "prefill_chunk": ref["prefill_chunk"],
        "output_cap": cap, "history": "MLX FP16 first answer on every second turn", "warmups": 0, "repetitions": 1,
    }
    write_json(out / "manifest.json", manifest)
    rows, fp16 = [], {}
    for mode in args.modes:
        layout = layout_for_mode(mode, args.kv_page_layout)
        for turn, (path, length, ids, gold) in enumerate(prompts, 1):
            prefix = out / f"turn-{turn}.{mode}"
            cmd = [str(native), "generate", "--model", str(model), "--backend", args.backend,
                   "--kv-cache", mode, "--tokens-file", str(path), "--video-frames", ",".join(paths),
                   "--max-new", str(cap), "--max-context", str(length + cap), "--prefill-chunk", str(ref["prefill_chunk"])]
            centered = args.kv_center_keys and mode in TURBOQUANT_MODES
            if centered:
                cmd.append("--kv-center-keys")
            if layout != "standard":
                cmd.extend(["--kv-page-layout", layout])
            if args.kv_pack_512 and mode in TURBOQUANT_MODES:
                cmd.append("--kv-pack-512")
            write_json(Path(f"{prefix}.invocation.json"), {"args": cmd, "admission": admission()})
            result = json.loads(checked_generation(cmd, os.environ.copy(), 1200, admission))
            write_json(Path(f"{prefix}.raw.json"), result)
            cache = {"mode": mode, "kv_page_layout": layout, "kv_center_keys": centered}
            evidence = generation_cache_evidence(manifest, cache, result, length)
            tokens = result["tokens"]
            if not 0 < len(tokens) <= cap:
                raise ValueError("native decoder returned an invalid answer length")
            if mode == "f16":
                fp16[turn] = tokens
            response = processor.tokenizer.decode(tokens[:-1] if tokens[-1] in stops else tokens, skip_special_tokens=True)
            slots = [i for i, x in enumerate(ids) if x == config["video_token_id"]]
            bounds = evidence["last_prefill_packed_token_range"]
            if len(slots) != sum(lengths):
                raise ValueError("video feature positions differ from the reference")
            onset = expected[turn - 1] * workload["fps"]
            sampled = indices.index(onset) if onset in indices else None
            count = sum(lengths[:sampled]) if sampled is not None else 0
            onset_slots = slots[count:count + lengths[sampled]] if sampled is not None else None
            memory = result.get("paged_kv_memory", {})
            row = {**cache, **evidence, "turn": turn, "response": response,
                   "tokens": tokens, "prompt_sha256": gold["prompt_sha256"],
                   "history": gold["history"], "timestamp_score": score_timestamp(response, expected[turn - 1]),
                   "exact_with_fp16": tokens == fp16[turn], "exact_with_mlx": tokens == gold["tokens"],
                   "packed_visual_tokens": count_packed_positions(bounds, slots),
                   "onset_sampled": sampled is not None,
                   "packed_onset_tokens": count_packed_positions(bounds, onset_slots),
                   "key_center_bytes": memory.get("resident_key_center_bytes", 0),
                   "value_correction_bytes": memory.get("resident_value_correction_bytes", 0)}
            has_packed_tokens = bounds is not None and bounds[0] < bounds[1]
            if (centered or layout != "standard") and has_packed_tokens and not row["key_center_bytes"]:
                raise ValueError("decoder reported packed tokens without the requested key centers")
            if layout == "channel-keys-corrected-values" and has_packed_tokens and not row["value_correction_bytes"]:
                raise ValueError("decoder reported packed tokens without the requested value corrections")
            write_json(Path(f"{prefix}.score.json"), row)
            rows.append(row)
    write_json(out / "summary.json", rows)


if __name__ == "__main__":
    main()
