"""Compare synchronized native decode with FP16 and TurboQuant on a fixed continuation."""
from __future__ import annotations

import argparse
from itertools import islice
import json
import math
from pathlib import Path
import platform
import subprocess

from benchmarks.benchmark_mlx_phase1 import _validate_snapshot_file
from benchmarks.benchmark_native_retrieval import digest, write_json
from lokahi.lab.bench.statistics import paired_comparison, summary
from lokahi.lab.system import admission, command, real_path

PACKED_MODES = ("tq2_5", "tq3_5")
WARMUPS, PAIRS = 3, 10
WARMUP_STEPS, STEPS = 4, 8
CONTINUATION = WARMUPS * WARMUP_STEPS + PAIRS * STEPS


def verify_timed_predictions(blocks: list[dict], reference: list[dict], vocab: int) -> int | None:
    """Cross-check both recorded winners against the scored mismatches in every timed block."""
    first = None
    for row, fp16 in zip(blocks, reference, strict=True):
        for arm in (row, fp16):
            ids = arm.get("top1_ids")
            if (not isinstance(ids, list) or len(ids) != arm["steps"]
                    or any(type(i) is not int or not 0 <= i < vocab for i in ids)):
                raise ValueError("invalid timed top-token predictions")
        pairs = zip(fp16["top1_ids"], row["top1_ids"], strict=True)
        mismatches = [(row["start"] + i, a, b) for i, (a, b) in enumerate(pairs) if a != b]
        if row["steps"] - len(mismatches) != row["top1_matches"]:
            raise ValueError("top-token agreement differs from timed predictions")
        if "top1_disagreements" in row:
            reported = [(e["input_position"], e["f16_id"], e["packed_id"]) for e in row["top1_disagreements"]]
            if reported != mismatches:
                raise ValueError("invalid token disagreement trace for timed predictions")
        if first is None and mismatches:
            first = mismatches[0][0]
    return first


def disagreement_report(blocks: list[dict], vocab: int, reference: list[dict]) -> dict:
    """Locate differences among the timed predictions in a matched continuation."""
    # Older workers recorded one agreement count per block.
    first_bounds = None
    for block in blocks:
        if block["top1_matches"] < block["steps"]:
            first_bounds = [block["start"], block["start"] + block["top1_matches"]]
            break
    result = {"first_disagreement_input_position_bounds": first_bounds}
    if any("top1_disagreements" in b for b in blocks):
        disagreements = []
        for block in blocks:
            entries = block.get("top1_disagreements")
            if not isinstance(entries, list) or len(entries) != block["steps"] - block["top1_matches"]:
                raise ValueError("incomplete token disagreement trace")
            prior = block["start"] - 1
            for entry in entries:
                pos, f16, packed = (entry[k] for k in ("input_position", "f16_id", "packed_id"))
                if (any(type(v) is not int for v in (pos, f16, packed))
                        or not prior < pos < block["start"] + block["steps"]
                        or f16 == packed or not (0 <= f16 < vocab and 0 <= packed < vocab)
                        or any(not math.isfinite(entry[k]) or entry[k] < 0 for k in ("f16_gap", "packed_gap"))):
                    raise ValueError("invalid token disagreement trace")
                prior = pos
            disagreements.extend(entries)
        if disagreements:
            first = disagreements[0]["input_position"]
            result["first_disagreement_input_position_bounds"] = [first, first]
        result["top1_disagreements"] = disagreements
    if any("top1_ids" in row for row in blocks + reference):
        first = verify_timed_predictions(blocks, reference, vocab)
        result["first_disagreement_input_position_bounds"] = [first, first] if first is not None else None
    return result


def summarize(rows: list[dict], prefix: int, replica: int, backend: str, packed: str,
              *, profile_input: int | None = None, prefill_f32_inputs: bool = False, paged_matrix: bool = False,
              orthogonal_sketch: bool = False, page_layout: str = "standard", channel_words: bool = False,
              paired_heads: bool = False, share_weights: bool = False) -> dict:
    """Validate positions and matched block order before forming a timing ratio."""
    pair_modes = ("f16", packed)
    header = rows[0]
    expected = {"type": "protocol", "backend": backend, "packed_mode": packed, "replica": replica,
                "prefill_tokens": prefix, "warmup_blocks": WARMUPS, "blocks": PAIRS,
                "steps_per_block": STEPS, "center_packed_keys": page_layout == "standard"}
    if page_layout != "standard":
        expected["kv_page_layout"] = page_layout
    if profile_input is not None:
        expected["profile_next"] = True
    if prefill_f32_inputs:
        expected["prefill_f32_inputs"] = True
    if paged_matrix:
        expected["paged_matrix_attention"] = True
    if channel_words:
        expected["paged_channel_words"] = True
    if share_weights:
        expected["shared_metal_weights"] = True
    if paired_heads:
        expected["paged_paired_heads"] = True
    if orthogonal_sketch:
        expected["kv_orthogonal_sketch"] = True
    if header != expected:
        raise ValueError("worker protocol differs from requested comparison")
    modes = list(pair_modes if replica == 0 else reversed(pair_modes))
    prefills = rows[1:1 + len(modes)]
    if [(r["type"], r["mode"], r["tokens"]) for r in prefills] != [("prefill", m, prefix) for m in modes]:
        raise ValueError("worker did not prefill all modes to the requested position")
    for row in prefills:
        if row.get("kv_orthogonal_sketch", False) is not (orthogonal_sketch and row["mode"] == packed):
            raise ValueError("prefill cache did not confirm the requested key sketch")
        layout = page_layout if row["mode"] == packed else "standard"
        if row.get("kv_page_layout", "standard") != layout:
            raise ValueError("prefill cache did not confirm the requested page layout")
    prefill_seconds = {r["mode"]: r["seconds"] for r in prefills}
    if any(not math.isfinite(t) or t <= 0 for t in prefill_seconds.values()):
        raise ValueError("invalid prefill timing")
    rates = {m: [] for m in modes}
    correct = dict.fromkeys(modes, 0)
    errors = dict.fromkeys(modes, 0.)
    cursor = 1 + len(modes)
    pos = prefix
    for pair in range(-WARMUPS, PAIRS):
        kind, steps = ("warmup", WARMUP_STEPS) if pair < 0 else ("decode", STEPS)
        for mode in pair_modes:
            row = rows[cursor]
            cursor += 1
            signature = (row["type"], row["mode"], row["pair"], row["start"], row["steps"], row["order"])
            if signature != (kind, mode, pair, pos, steps, modes.index(mode)):
                raise ValueError("unmatched decode position, mode or execution order")
            times = row["token_seconds"]
            if len(times) != steps or any(not math.isfinite(t) or t <= 0 for t in times):
                raise ValueError("invalid per-token timing")
            if pair >= 0:
                error = row["normalized_rmse"]
                matches = row["top1_matches"]
                if (not math.isfinite(error) or error < 0 or type(matches) is not int or not 0 <= matches <= steps
                        or (mode == "f16" and (matches != steps or error != 0))):
                    raise ValueError("invalid correctness observation")
                rates[mode].append(steps / sum(times))
                correct[mode] += row["top1_matches"]
                errors[mode] = max(errors[mode], error)
        modes = modes[1:] + modes[:1]
        pos += steps
    profiles = {}
    if profile_input is not None:
        if len(rows) != cursor + len(modes) + 1:
            raise ValueError("incomplete post-timing profile")
        vocab = prefills[0]["vocab"]
        for mode in modes:
            row = rows[cursor]
            cursor += 1
            if ((row.get("type"), row.get("mode"), row.get("input_position"), row.get("input_id"))
                    != ("profile", mode, pos, profile_input)):
                raise ValueError("unmatched diagnostic input or execution order")
            if (type(row["top_id"]) is not int or not 0 <= row["top_id"] < vocab
                    or not math.isfinite(row["wall_seconds"]) or row["wall_seconds"] <= 0):
                raise ValueError("invalid diagnostic prediction or time")
            sections = row["sections"]
            if (not sections or len({s["name"] for s in sections}) != len(sections)
                    or any(s["calls"] <= 0 or not math.isfinite(s["seconds"]) or s["seconds"] < 0 for s in sections)):
                raise ValueError("invalid diagnostic sections")
            profiles[mode] = row
    if (len(rows) != cursor + 1 or rows[-1]["type"] != "complete"
            or rows[-1]["end"] != pos + int(profile_input is not None)):
        raise ValueError("incomplete worker output")
    report = {
        "prefill_f32_inputs": prefill_f32_inputs,
        "timed_start": prefix + WARMUPS * WARMUP_STEPS, "timed_end_exclusive": pos,
        "prefill_seconds": prefill_seconds,
        "prefill_tok_s": {mode: prefix / seconds for mode, seconds in prefill_seconds.items()},
        "peak_process_rss_bytes": rows[-1]["peak_process_rss_bytes"], "top1_matches_of_80": correct,
        "max_normalized_rmse": errors, "decode_tok_s": {m: summary(rates[m]) for m in pair_modes},
        "vs_f16": paired_comparison(rates["f16"], rates[packed], larger_is_better=True),
    }
    for requested, field in ((paged_matrix, "timed_matrix_dispatches"), (channel_words, "timed_channel_word_dispatches"),
                             (paired_heads, "timed_paired_head_dispatches")):
        if requested:
            count = rows[-1].get(field)
            if type(count) is not int or count <= 0:
                raise ValueError(f"requested kernel did not dispatch during timed decode ({field})")
            report[field] = count
    if share_weights:
        shared_bytes = rows[-1].get("shared_device_weight_bytes")
        if type(shared_bytes) is not int or shared_bytes <= 0:
            raise ValueError("worker did not confirm the shared Metal weight allocation")
        report["shared_device_weight_bytes"] = shared_bytes
    packed_prefill = next(row for row in prefills if row["mode"] == packed)
    if page_layout != "standard":
        report["kv_page_layout"] = page_layout
    if orthogonal_sketch:
        report["kv_orthogonal_sketch"] = True
    packed_blocks = [row for row in rows if row["type"] == "decode" and row["mode"] == packed]
    reference_blocks = [row for row in rows if row["type"] == "decode" and row["mode"] == "f16"]
    report.update(disagreement_report(packed_blocks, packed_prefill["vocab"], reference_blocks))
    if "paged_kv_memory" in packed_prefill:
        report["packed_kv_at_prefill_end"] = packed_prefill["paged_kv_memory"]
    if profiles:
        report["post_timing_profile"] = profiles
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "model", "tokens-file", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--packed-mode", choices=PACKED_MODES, help="run both replicas of one packed precision")
    parser.add_argument("--prefill", type=int, default=32768)
    parser.add_argument("--backend", choices=("cpu", "metal"), default="metal")
    parser.add_argument("--prefill-f32-inputs", action="store_true",
                        help="keep dense Metal projection inputs in FP32 during prefill in both cache modes")
    parser.add_argument("--paged-matrix", action="store_true", help="measure grouped-query matrix attention in packed Metal modes")
    parser.add_argument("--channel-words", action="store_true", help="measure SIMD word reads in single-row Metal channel-key attention")
    parser.add_argument("--share-weights", action="store_true", help="share immutable Metal weight buffers between the two arms")
    parser.add_argument("--paired-heads", action="store_true", help="share cold-page reads across two Metal query heads")
    parser.add_argument("--kv-page-layout", choices=("standard", "channel-keys", "channel-keys-corrected-values"),
                        default="standard", help="select the page layout of the packed comparison arm")
    parser.add_argument("--kv-orthogonal-sketch", action="store_true",
                        help="use orthogonal directions for the packed arm's one-bit key residual")
    parser.add_argument("--profile-next", action="store_true",
                        help="attribute one additional matched decode after all timed blocks")
    args = parser.parse_args()
    if args.share_weights and args.backend != "metal":
        parser.error("--share-weights requires Metal")
    if args.paired_heads and args.backend != "metal":
        parser.error("--paired-heads requires Metal")
    if args.channel_words and (args.backend != "metal" or args.kv_page_layout == "standard"):
        parser.error("--channel-words requires Metal and a channel-key page layout")
    if args.kv_page_layout != "standard" and (args.paged_matrix or args.kv_orthogonal_sketch):
        parser.error("channel keys require scalar attention and per-channel bounds")
    if args.paged_matrix and args.backend != "metal":
        parser.error("--paged-matrix requires Metal")
    if args.prefill_f32_inputs and args.backend != "metal":
        parser.error("--prefill-f32-inputs requires Metal")
    modes = (args.packed_mode,) if args.packed_mode else PACKED_MODES
    continuation = CONTINUATION + int(args.profile_next)
    if not 1 <= args.prefill <= 2**31 - 1 - continuation:
        parser.error("prefill plus continuation must fit the native context")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("the native benchmark requires an Apple Silicon Mac")
    worker, model, source = map(real_path, (args.worker, args.model, args.tokens_file))
    out = real_path(args.output_dir, exists=False)
    home = Path.home()
    device = home.stat().st_dev
    if any(p.stat().st_dev != device for p in (worker, model, source, out.parent)):
        parser.error("use the internal SSD for benchmark inputs and results")
    assets = sorted(p for p in model.iterdir() if p.is_symlink() or p.is_file())
    for asset in assets:
        _validate_snapshot_file(asset, home, device)
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    needed = args.prefill + continuation
    limit = text.get("max_position_embeddings")
    if limit is not None and needed > limit:
        parser.error("prefill plus continuation exceeds the checkpoint context")
    with source.open() as stream:
        ids = list(islice((int(s) for line in stream for s in line.split()), needed))
    if len(ids) != needed or min(ids) < 0:
        parser.error(f"the workload needs {needed} nonnegative token IDs")
    out.mkdir(exist_ok=False)
    tokens = out / "tokens.txt"
    tokens.write_text("\n".join(map(str, ids)) + "\n")
    files = [worker, tokens, *assets]
    hashes = {str(p): digest(p) for p in files}
    geometry = {k: text[k] for k in ("model_type", "num_hidden_layers", "hidden_size", "num_attention_heads",
                                     "num_key_value_heads", "head_dim", "layer_types", "sliding_window") if k in text}
    write_json(out / "manifest.json", {"sha256": hashes, "runner_sha256": digest(Path(__file__)),
               "model_revision": model.name, "source_tokens_sha256": digest(source), "backend": args.backend,
               "geometry": geometry, "checkpoint_quantization": config.get("quantization"),
               "cache_modes": ["f16", *modes],
               "kv_page_layout": args.kv_page_layout,
               **({"paged_channel_words": True} if args.channel_words else {}),
               **({"shared_metal_weights": True} if args.share_weights else {}),
               **({"paged_paired_heads": True} if args.paired_heads else {}),
               "kv_orthogonal_sketch": args.kv_orthogonal_sketch,
               "prefill": args.prefill, "prefill_f32_inputs": args.prefill_f32_inputs,
               "paged_matrix_attention": args.paged_matrix, "profile_next": args.profile_next, "os_build": command(["sw_vers", "-buildVersion"]),
               "chip": command(["sysctl", "-n", "machdep.cpu.brand_string"]), "admission": admission(),
               "timing": "synchronized model.decode through readable float logits; trace copy and scoring excluded"})
    for replica in (0, 1):
        for packed in (modes if replica == 0 else reversed(modes)):
            admission()
            path = out / f"{packed}-replica-{replica}.jsonl"
            with path.open("x") as raw, (out / f"{packed}-replica-{replica}.log").open("x") as log:
                argv = [worker, model, tokens, str(args.prefill), str(replica), args.backend, packed]
                if args.kv_page_layout != "standard":
                    argv.extend(["--kv-page-layout", args.kv_page_layout])
                if args.paged_matrix:
                    argv.append("--paged-matrix")
                if args.channel_words:
                    argv.append("--channel-words")
                if args.share_weights:
                    argv.append("--share-weights")
                if args.paired_heads:
                    argv.append("--paired-heads")
                if args.kv_orthogonal_sketch:
                    argv.append("--kv-orthogonal-sketch")
                if args.profile_next:
                    argv.append("--profile-next")
                if args.prefill_f32_inputs:
                    argv.append("--prefill-f32-inputs")
                proc = subprocess.Popen(argv, cwd=out, stdout=raw, stderr=log)
                try:
                    while proc.poll() is None:
                        try:
                            proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            admission()
                    if proc.returncode:
                        raise RuntimeError(f"replica {replica} exited {proc.returncode}, see {log.name}")
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            report = summarize(rows, args.prefill, replica, args.backend, packed,
                               profile_input=ids[-1] if args.profile_next else None, prefill_f32_inputs=args.prefill_f32_inputs,
                               paged_matrix=args.paged_matrix, orthogonal_sketch=args.kv_orthogonal_sketch,
                               page_layout=args.kv_page_layout, channel_words=args.channel_words, paired_heads=args.paired_heads,
                               share_weights=args.share_weights)
            write_json(out / f"{packed}-replica-{replica}-summary.json", report)
    if any(digest(p) != hashes[str(p)] for p in files):
        raise RuntimeError("worker, model or token input changed during comparison")
    write_json(out / "complete.json", {"replicas_per_comparison": 2, "timed_steps_per_comparison_arm": 2 * PAIRS * STEPS})


if __name__ == "__main__":
    main()
