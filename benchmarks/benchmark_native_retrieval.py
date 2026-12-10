"""Phase 2 native KV retrieval comparison on a local, pinned checkpoint."""

from __future__ import annotations

import argparse
from bisect import bisect_left
import hashlib
import importlib.metadata
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time


TURBOQUANT_MODES = ("tq2_5", "tq3_5")
MODES = ("f16", "paged-f16", *TURBOQUANT_MODES)
ANSWER_TOKENS = 16
DEFAULT_PREFILL_CHUNK = 512
RESERVE = 40 * 2**30
MARKER = "LOKAHI_HAYSTACK_PLACEHOLDER"


PAGE_LAYOUTS = ("standard", "channel-keys", "channel-keys-corrected-values")


def add_page_layout(parser):
    parser.add_argument("--kv-page-layout", choices=PAGE_LAYOUTS, default="standard",
                        help="apply this layout only to the TurboQuant comparison arms")


def validate_page_layout(parser, args):
    if args.kv_page_layout == "standard":
        return
    if not set(args.modes).intersection(TURBOQUANT_MODES):
        parser.error("--kv-page-layout requires a TurboQuant mode")
    if args.kv_center_keys or getattr(args, "kv_orthogonal_sketch", False) or getattr(args, "paged_matrix", False):
        parser.error("channel keys require scalar attention and per-channel bounds")


def layout_for_mode(mode, requested):
    return requested if mode in TURBOQUANT_MODES else "standard"


def confirm_page_layout(raw, layout):
    if raw.get("kv_page_layout", "standard") != layout:
        raise ValueError("decoder did not confirm the requested page layout")


def write_json(path: Path, data) -> None:
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_prefill_trace(path: Path, prompt_length: int) -> None:
    previous = 0
    with path.open() as stream:
        for line in stream:
            sample = json.loads(line)
            completed = sample.get("completed_prompt_tokens") if isinstance(sample, dict) else None
            if type(completed) is not int or not previous < completed <= prompt_length:
                raise ValueError("invalid completed prompt position in prefill trace")
            previous = completed
    if previous != prompt_length:
        raise ValueError("prefill trace ended before the prompt was complete")


def paged_backing_directory(path, modes, device):
    if path is None:
        return None
    from lokahi.lab.system import real_path

    backing = real_path(path)
    info = backing.stat()
    if ("paged-f16" not in modes or not backing.is_dir() or info.st_dev != device
            or info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise ValueError("--kv-backing-dir requires paged-f16 and a private directory on the internal SSD")
    return backing


def checked_generation(argv, environment, timeout, check_admission, *, poll_seconds=8):
    """Recheck host pressure while a long native prefill is in flight."""
    check_admission()
    deadline = None if timeout is None else time.monotonic() + timeout
    with subprocess.Popen(argv, stdout=subprocess.PIPE, text=True, env=environment) as child:
        try:
            while True:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    output, _ = child.communicate(timeout=poll_seconds if remaining is None else min(poll_seconds, remaining))
                except subprocess.TimeoutExpired:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(argv, timeout) from None
                    check_admission()
                    continue
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, argv, output=output)
                return output
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate()


def filler_boundaries(tokenize, filler, filler_ids):
    """Locate ends of complete register lines in the original token stream."""
    ends = [0]
    lines = filler.splitlines(keepends=True)
    for start in range(0, len(lines), 512):
        batch = lines[start:start + 512]
        encoded = tokenize(batch)
        if len(encoded) != len(batch):
            raise ValueError("tokenizer omitted register lines")
        for row in encoded:
            begin = ends[-1]
            end = begin + len(row)
            if not row or row != filler_ids[begin:end]:
                raise ValueError("tokenizer changes register IDs at a line boundary")
            ends.append(end)
    if ends[-1] != len(filler_ids):
        raise ValueError("register boundaries do not cover the tokenized filler")
    return ends


def cases(tokenize, render, lengths, depths, *, include_absent=False, align_needle=False):
    rng = random.Random(7814)
    shapes = list(product(lengths, depths))
    answers = rng.sample(range(1000, 10000), len(shapes))
    reserved = set(answers)
    decoys = [value for value in range(1000, 10000) if value not in reserved]
    filler = "".join(f"Depot {index:05d} has verification code {rng.choice(decoys)}.\n"
                     for index in range(max(lengths) // 4))
    filler_ids, = tokenize([filler])
    boundaries = filler_boundaries(tokenize, filler, filler_ids) if align_needle else None
    for pair, ((length, depth), answer) in enumerate(zip(shapes, answers, strict=True)):
        depot = rng.randrange(100, 1000)
        key = f"Alpine Delta {depot}"
        code = str(answer)
        content = (
            "Read the depot register below.\n\n" + MARKER + "\n\n"
            f"What is the verification code for depot {key}? "
            "Reply with only its four digits. If the depot is absent, reply UNKNOWN."
        )
        prefix, suffix = render(content).split(MARKER)
        needle = f"\nDepot {key} has verification code {code}.\n"
        before, record, after = tokenize([prefix, needle, suffix])
        remaining = length - len(before) - len(record) - len(after)
        if not 0 < remaining <= len(filler_ids):
            raise ValueError("haystack cannot fill the requested prompt")
        position = round(depth * remaining / 100)
        nominal = position
        if boundaries is not None:
            i = bisect_left(boundaries, position)
            nearest = boundaries[max(0, i - 1):i + 1]
            position = min((b for b in nearest if b <= remaining), key=lambda b: abs(b - nominal))
        left = before + filler_ids[:position]
        right = filler_ids[position:remaining] + after
        case = {
            "length": length,
            "depth_percent": depth,
            "needle_token_start": len(before) + position,
            "needle_token_count": len(record),
            "answer": code,
        }
        if align_needle:
            case["nominal_needle_token_start"] = len(before) + nominal
        if include_absent:
            case.update(pair=pair, query_depot=key, record_depot=key, record_code=code, target_present=True)
        yield {**case, "tokens": left + record + right}
        if include_absent:
            # Keep the register, question, depth and token count matched. Change
            # just the name on the one record that could answer the question.
            for offset in range(1, 900, 16):
                names = [f"Alpine Delta {100 + (depot - 100 + delta) % 900}"
                         for delta in range(offset, min(offset + 16, 900))]
                options = tokenize([needle.replace(key, name) for name in names])
                match = next(((name, ids) for name, ids in zip(names, options, strict=True)
                              if len(ids) == len(record) and ids != record), None)
                if match:
                    name, renamed = match
                    yield {**case, "target_present": False, "record_depot": name,
                           "answer": "UNKNOWN", "tokens": left + renamed + right}
                    break
            else:
                raise ValueError("no distinct absent-control record matches the original token length")


def score_retrieval_pairs(rows, reference_rows):
    """Count successful lookups that also rejected the renamed record."""
    def outcomes(group):
        pairs = {}
        for row in group:
            sides = pairs.setdefault(row["pair"], {})
            side = row["target_present"]
            if side in sides:
                raise ValueError("duplicate retrieval result for one side of a pair")
            sides[side] = row["correct"]
        return pairs

    pairs = outcomes(rows)
    complete = {i for i, sides in pairs.items() if sides.keys() == {True, False}}
    passed = {i for i in complete if all(pairs[i].values())}
    summary = {"complete_pairs": len(complete), "incomplete_pairs": len(pairs) - len(complete),
               "both_correct": len(passed), "reference_both_correct": None,
               "reference_correct_pairs_recovered": None}
    if reference_rows is not None:
        references = outcomes(reference_rows)
        qualified = {i for i in complete if references.get(i) == {True: True, False: True}}
        summary.update(reference_both_correct=len(qualified), reference_correct_pairs_recovered=len(passed & qualified))
    return summary


def answer_margin(scores, first_token, code_id, unknown_id):
    """Log odds for the first code token versus the first UNKNOWN token on a greedy row."""
    ids = list(dict.fromkeys([first_token, code_id, unknown_id]))
    if not isinstance(scores, list) or [row["id"] for row in scores] != ids:
        raise ValueError("first-token scores do not match the generated and probed tokens")
    if scores[0]["logit_gap_to_best"] != 0:
        raise ValueError("generated token is not the best first-token score")
    best_logp = scores[0]["log_probability"]
    gaps = {}
    for row in scores:
        gap, logp = row["logit_gap_to_best"], row["log_probability"]
        if (not math.isfinite(gap) or not math.isfinite(logp) or gap < 0 or logp > 0
                or not math.isclose(best_logp - gap, logp, rel_tol=1e-10, abs_tol=1e-8)):
            raise ValueError("inconsistent first-token log probability or gap")
        gaps[row["id"]] = gap
    return {"code_first_token_id": code_id, "unknown_first_token_id": unknown_id,
            "log_odds_code_over_unknown": gaps[unknown_id] - gaps[code_id]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-cli", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "metal"), default="metal")
    parser.add_argument("--threads", type=int, help="number of CPU decoder threads")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[32752])
    parser.add_argument("--prefill-chunk", type=int, default=DEFAULT_PREFILL_CHUNK,
                        help="maximum tokens per native prefill pass in every KV mode (default 512)")
    parser.add_argument("--fp16-passes-per-buffer", type=int, metavar="PASSES",
                        help="Metal contiguous FP16 prefill passes per command buffer; trace positions update after each buffer")
    parser.add_argument("--trace-prefill", action="store_true", help="save completed native prefill positions per row")
    parser.add_argument("--generation-timeout", type=int, metavar="SECONDS",
                        help="optional wall time limit for each generation on this host")
    parser.add_argument("--depths", type=int, nargs="+", default=[10, 50, 90])
    parser.add_argument("--only-depths", type=int, nargs="+",
                        help="score only these depths from the full --depths sweep, preserving its seeded prompts")
    parser.add_argument("--first-token-scores", action="store_true",
                        help="record the first-token log odds for the register code versus UNKNOWN in each mode")
    parser.add_argument("--include-absent", action="store_true",
                        help="pair each retrieval case with a register missing the requested depot")
    parser.add_argument("--align-needle", action="store_true",
                        help="move the planted record to the nearest complete filler-line boundary at the same context length")
    parser.add_argument("--only-presence", choices=("present", "absent"),
                        help="run one member of each --include-absent pair, retaining the original case indices")
    parser.add_argument("--disable-thinking", action="store_true",
                        help="render the checkpoint chat template with enable_thinking=false")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES),
                        help="start with an FP16 reference, or list only packed modes to score answers independently")
    parser.add_argument("--kv-fp16-tail", type=int, metavar="TOKENS",
                        help="keep 32 to 256 recent tokens in FP16 in TurboQuant modes (default 128)")
    parser.add_argument("--kv-fp16-layers", type=int, default=0,
                        help="keep this many early layers in FP16 in each TurboQuant mode")
    parser.add_argument("--kv-backing-dir", type=Path, help="private internal SSD scratch for the paged-f16 mode")
    parser.add_argument("--kv-orthogonal-sketch", action="store_true", help="use an orthogonal residual projection in packed modes")
    parser.add_argument("--kv-center-keys", action="store_true", help="center cold-page keys in TurboQuant modes")
    parser.add_argument("--prefill-f32-inputs", action="store_true", help="keep dense Metal prefill inputs in FP32")
    parser.add_argument("--paged-flash-prefill", action="store_true", help="tile Metal prefill over visible FP16 pages")
    parser.add_argument("--paged-matrix", action="store_true",
                        help="use grouped-query Metal matrix attention for eligible packed page splits")
    parser.add_argument("--mlx-fp16-control", action="store_true",
                        help="also score upstream MLX-LM with FP16 floating parameters and FP16 KV on the same IDs")
    add_page_layout(parser)
    args = parser.parse_args()
    if args.prefill_f32_inputs and args.backend != "metal":
        parser.error("--prefill-f32-inputs requires Metal")
    validate_page_layout(parser, args)
    if args.paged_flash_prefill and (args.backend != "metal" or not any(m != "f16" for m in args.modes)):
        parser.error("--paged-flash-prefill requires Metal and a paged cache mode")
    if args.paged_matrix and (args.backend != "metal" or not set(args.modes).intersection(TURBOQUANT_MODES)):
        parser.error("--paged-matrix requires Metal and a TurboQuant mode")
    if args.fp16_passes_per_buffer is not None and (
            args.backend != "metal" or "f16" not in args.modes or not 1 <= args.fp16_passes_per_buffer <= 2**31 - 1):
        parser.error("--fp16-passes-per-buffer requires Metal, f16 and a positive 32-bit integer")
    if args.prefill_chunk < 1:
        parser.error("--prefill-chunk must be positive")
    if args.threads is not None and (args.backend != "cpu" or args.threads < 1):
        parser.error("--threads requires the CPU backend and a positive thread count")
    if args.generation_timeout is not None and args.generation_timeout <= 0:
        parser.error("--generation-timeout must be positive")
    if args.kv_fp16_tail is not None and (not 32 <= args.kv_fp16_tail <= 256
                                          or not set(args.modes).intersection(TURBOQUANT_MODES)):
        parser.error("--kv-fp16-tail requires 32 to 256 tokens and a TurboQuant mode")
    if args.kv_orthogonal_sketch and not set(args.modes).intersection(TURBOQUANT_MODES):
        parser.error("--kv-orthogonal-sketch requires a TurboQuant mode")
    if args.kv_center_keys and not set(args.modes).intersection(TURBOQUANT_MODES):
        parser.error("--kv-center-keys requires a TurboQuant mode")
    if min(args.lengths) < 256 or any(not 0 <= depth <= 100 for depth in args.depths):
        parser.error("use at least 256 tokens and depths between 0 and 100")
    if args.only_depths and not set(args.only_depths).issubset(args.depths):
        parser.error("--only-depths must be a subset of --depths")
    if args.only_presence and not args.include_absent:
        parser.error("--only-presence requires --include-absent")
    reference_mode = next((mode for mode in args.modes if mode not in TURBOQUANT_MODES), None)
    if args.mlx_fp16_control and reference_mode != "f16":
        parser.error("--mlx-fp16-control requires contiguous f16 as the native reference")
    if ((reference_mode is not None and args.modes[0] != reference_mode)
            or ("f16" in args.modes and reference_mode != "f16")):
        parser.error("start with f16 when comparing contiguous FP16, or paged-f16 when it is the sole FP16 reference")
    if len(set(args.modes)) != len(args.modes):
        parser.error("list each KV mode once")
    if args.kv_fp16_layers < 0 or (args.kv_fp16_layers and not set(args.modes).intersection(TURBOQUANT_MODES)):
        parser.error("use a nonnegative FP16 layer count with a TurboQuant mode")
    # Support the documented standalone invocation in a source checkout.
    if __package__ in (None, ""):
        root = Path(__file__).resolve().parents[1]
        sys.path[:0] = [str(root), str(root / "src")]
    from benchmarks.benchmark_mlx_phase1 import _validate_snapshot_file
    from lokahi.lab.system import admission, real_path

    cli, model = real_path(args.native_cli), real_path(args.model)
    out = real_path(args.output_dir, exists=False)
    home = Path.home()
    device = home.stat().st_dev
    if model.stat().st_dev != device or next(p for p in out.parents if p.exists()).stat().st_dev != device:
        parser.error("use an internal SSD model and output directory")
    try:
        backing = paged_backing_directory(args.kv_backing_dir, args.modes, device)
    except ValueError as error:
        parser.error(str(error))
    snapshot_root = model.parent.parent if model.parent.name == "snapshots" else model
    asset_root = home if model.is_relative_to(home) else snapshot_root
    assets = sorted(p for p in model.iterdir() if p.suffix in {".safetensors", ".jinja"} or p.name in {
        "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
    })
    for asset in assets:
        _validate_snapshot_file(asset, asset_root, device)
    config = json.loads((model / "config.json").read_text())
    text_config = config.get("text_config", config)
    context_limit = text_config.get("max_position_embeddings")
    if context_limit is not None and max(args.lengths) + ANSWER_TOKENS > context_limit:
        parser.error("prompt plus answer exceeds the checkpoint context limit")
    layer_count = text_config.get("num_hidden_layers")
    if args.kv_fp16_layers and layer_count is not None and args.kv_fp16_layers >= layer_count:
        parser.error("FP16 layer count must be smaller than the checkpoint's decoder layer count")
    out.mkdir(parents=True, exist_ok=False)
    fp16_tuning = out / "contiguous-prefill-tuning.json"
    if args.fp16_passes_per_buffer is not None:
        write_json(fp16_tuning, {"prefill_passes_per_buffer": args.fp16_passes_per_buffer})
    prefill_tuning = out / "paged-prefill-tuning.json"
    matrix_tuning = out / "paged-matrix-tuning.json"
    prefill_settings = {"paged_flash_prefill": 1} if args.paged_flash_prefill else {}
    if prefill_settings:
        write_json(prefill_tuning, prefill_settings)
    if args.paged_matrix:
        write_json(matrix_tuning, {**prefill_settings, "paged_matrix_attention": 1})
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}

    def invoke(command, *arguments):
        argv = [str(cli), command, "--model", str(model), *map(str, arguments)]
        if command == "generate" and sys.platform == "darwin":
            return checked_generation(argv, environment, args.generation_timeout, admission)
        timeout = args.generation_timeout if command == "generate" else 900
        return subprocess.check_output(argv, text=True, env=environment, timeout=timeout)

    def tokenize(texts):
        path = out / "tokenizer-input.json"
        path.write_text(json.dumps(texts))
        return json.loads(invoke("tokenize", "--texts-file", path, "--no-special"))["ids"]

    def render(content):
        path = out / "messages.json"
        path.write_text(json.dumps([{"role": "user", "content": content}]))
        flags = ("--flag", "enable_thinking=false") if args.disable_thinking else ()
        return invoke("chat-template", "--messages-file", path, *flags)

    mlx_reference = Path(__file__).with_name("mlx_retrieval_reference.py")

    def mlx_control(case, prompt, native_tokens, native_correct, probe_ids):
        stem = f"case-{case['case_index']:02d}.mlx-fp16"
        command = [sys.executable, str(mlx_reference), "--model", str(model), "--tokens-file", str(prompt),
                   "--backend", args.backend, "--prefill-chunk", str(args.prefill_chunk),
                   "--max-new", str(ANSWER_TOKENS), "--answer", case["answer"]]
        for token in dict.fromkeys([*native_tokens[:1], *probe_ids]):
            command += ["--probe-token", str(token)]
        try:
            if sys.platform == "darwin":
                output = checked_generation(command, environment, args.generation_timeout, admission)
            else:
                output = subprocess.check_output(command, env=environment, timeout=args.generation_timeout, text=True)
            raw = json.loads(output)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            write_json(out / f"{stem}.failure.json", {"prompt_sha256": case["prompt_sha256"], "error": str(exc)})
            raise
        write_json(out / f"{stem}.raw.json", raw)
        row = {**case, "response": raw["text"], "correct": raw["text"].strip() == case["answer"],
               "native_correct": native_correct, "exact_tokens_with_f16": raw["tokens"] == native_tokens,
               "kv_dtype": raw["kv_dtype"], "kv_layers": raw["kv_layers"],
               "mlx_version": importlib.metadata.version("mlx"), "mlx_lm_version": importlib.metadata.version("mlx-lm")}
        if probe_ids:
            # MLX also reports its own winner and the native winner, which can differ.
            full = {item["id"]: item for item in raw["first_token_scores"]}
            wanted = dict.fromkeys([raw["tokens"][0], *probe_ids])
            row["first_token_margin"] = answer_margin([full[i] for i in wanted], raw["tokens"][0], *probe_ids)
        write_json(out / f"{stem}.json", row)
        return row

    mlx_rows = []
    write_json(out / "manifest.json", {
        "model_revision": model.name,
        "model_sha256": {path.name: digest(path) for path in assets},
        "runner_sha256": digest(cli),
        "backend": args.backend,
        "cpu_threads": args.threads,
        "chat_template_flags": {"enable_thinking": False} if args.disable_thinking else {},
        "fixture_sha256": digest(Path(__file__)),
        "lengths": args.lengths,
        "prefill_chunk": args.prefill_chunk,
        "trace_prefill": args.trace_prefill,
        "fp16_passes_per_buffer": args.fp16_passes_per_buffer,
        "prefill_f32_inputs": args.prefill_f32_inputs,
        "mlx_fp16_reference_sha256": digest(mlx_reference) if args.mlx_fp16_control else None,
        "paged_flash_prefill": args.paged_flash_prefill,
        "paged_matrix_attention": args.paged_matrix,
        "depths": args.depths,
        "only_depths": args.only_depths,
        "modes": args.modes, "reference_kv_cache": reference_mode,
        "kv_fp16_layers": args.kv_fp16_layers, "kv_center_keys": args.kv_center_keys, "kv_page_layout": args.kv_page_layout,
        "kv_orthogonal_sketch": args.kv_orthogonal_sketch,
        "file_backed_paged_f16": backing is not None,
        "kv_fp16_tail": args.kv_fp16_tail,
        "answer_tokens": ANSWER_TOKENS, "generation_timeout_seconds": args.generation_timeout,
        "include_absent": args.include_absent, "align_needle": args.align_needle,
        "first_token_scores": args.first_token_scores,
        "only_presence": args.only_presence,
        "scoring": "whole trimmed response must equal the recorded answer",
    })
    results = []
    initial_count = 0 if reference_mode is not None else None
    scores = {mode: {"correct": 0, "exact_token_parity_with_reference": initial_count,
                     "reference_correct_cases_recovered": initial_count} for mode in args.modes}
    by_presence = {mode: {} for mode in args.modes}
    pair_rows = {mode: [] for mode in args.modes}
    for index, case in enumerate(cases(tokenize, render, args.lengths, args.depths,
                                       include_absent=args.include_absent, align_needle=args.align_needle)):
        if args.only_depths and case["depth_percent"] not in args.only_depths:
            continue
        if args.only_presence and case["target_present"] != (args.only_presence == "present"):
            continue
        tokens = case.pop("tokens")
        case["case_index"] = index
        prompt = out / f"case-{index:02d}.tokens"
        prompt.write_text("\n".join(map(str, tokens)) + "\n")
        case["prompt_sha256"] = digest(prompt)
        results.append(case)
        probe_ids = []
        if args.first_token_scores:
            candidates = tokenize([case.get("record_code", case["answer"]), "UNKNOWN"])
            if len(candidates) != 2 or not all(candidates):
                raise ValueError("both answer alternatives must have a first token")
            probe_ids = [ids[0] for ids in candidates]
        control = None
        control_correct = False
        for mode in args.modes:
            fp16_layers = args.kv_fp16_layers if mode in TURBOQUANT_MODES else 0
            flags = ("--threads", args.threads) if args.threads is not None else ()
            trace = out / f"case-{index:02d}.{mode}.prefill.jsonl"
            if args.trace_prefill:
                flags += ("--prefill-trace", trace)
            if probe_ids:
                flags += ("--first-token-probes", ",".join(map(str, probe_ids)))
            if mode == "f16" and args.fp16_passes_per_buffer is not None:
                flags += ("--tuning", fp16_tuning)
            elif args.paged_matrix and mode in TURBOQUANT_MODES:
                flags += ("--tuning", matrix_tuning)
            elif args.paged_flash_prefill and mode != "f16":
                flags += ("--tuning", prefill_tuning)
            if mode == "paged-f16" and backing is not None:
                flags += ("--kv-backing-dir", backing)
            if args.backend == "metal":
                flags += ("--prefill-f32-inputs", str(int(args.prefill_f32_inputs)))
            if fp16_layers:
                flags += ("--kv-fp16-layers", fp16_layers)
            if mode in TURBOQUANT_MODES and args.kv_fp16_tail is not None:
                flags += ("--kv-fp16-tail", args.kv_fp16_tail)
            orthogonal = args.kv_orthogonal_sketch and mode in TURBOQUANT_MODES
            if orthogonal:
                flags += ("--kv-orthogonal-sketch",)
            layout = layout_for_mode(mode, args.kv_page_layout)
            centered = args.kv_center_keys and mode in TURBOQUANT_MODES
            if layout != "standard":
                flags += ("--kv-page-layout", layout)
            if centered:
                flags += ("--kv-center-keys",)
            try:
                if shutil.disk_usage(out).free < RESERVE:
                    raise RuntimeError("below the Lōkahi 40 GiB SSD reserve")
                generated = json.loads(invoke(
                    "generate", "--backend", args.backend, "--kv-cache", mode,
                    "--max-context", len(tokens) + ANSWER_TOKENS, "--max-new", ANSWER_TOKENS,
                    "--tokens-file", prompt, "--prefill-chunk", args.prefill_chunk, *flags,
                ))
                if args.trace_prefill:
                    check_prefill_trace(trace, len(tokens))
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                write_json(out / f"case-{index:02d}.{mode}.failure.json", {
                    "mode": mode, "prompt_sha256": case["prompt_sha256"],
                    "error_type": type(exc).__name__, "error": str(exc),
                })
                raise
            raw_path = out / f"case-{index:02d}.{mode}.raw.json"
            write_json(raw_path, generated)
            confirm_page_layout(generated, layout)
            if orthogonal and not generated.get("kv_orthogonal_sketch"):
                raise ValueError("decoder did not confirm the requested orthogonal sketch")
            ids = generated["tokens"]
            response = json.loads(invoke("detokenize", "--tokens", ",".join(map(str, ids))))["text"] if ids else ""
            correct = bool(re.fullmatch(case["answer"], response.strip()))
            if mode == reference_mode:
                control = ids
                control_correct = correct
            # Older paged binaries report storage after generation only. Decode
            # can seal another page after the logits for the first answer token.
            cold_range = generated.get("last_prefill_packed_token_range")
            cold_record_tokens = 0 if mode in ("f16", "paged-f16") else None
            if cold_range is not None:
                begin, end = cold_range
                if not 0 <= begin <= end <= len(tokens):
                    raise ValueError("invalid packed token range at the final prompt query")
                record_start = case["needle_token_start"]
                record_end = record_start + case["needle_token_count"]
                cold_record_tokens = max(0, min(end, record_end) - max(begin, record_start))
            mapped_bytes = generated.get("paged_kv_memory", {}).get("mapped_fp16_page_bytes", 0)
            if mode == "paged-f16" and backing is not None and mapped_bytes <= 0:
                raise ValueError("decoder did not report any mapped FP16 pages")
            row = {
                "raw_sha256": digest(raw_path),
                "mapped_fp16_page_bytes": mapped_bytes,
                "paged_flash_dispatches": generated.get("paged_flash_dispatches", 0),
                "paged_matrix_dispatches": generated.get("paged_matrix_dispatches", {"single_row": 0, "multi_row": 0}),
                **case, "mode": mode, "kv_fp16_layers": fp16_layers, "kv_center_keys": centered, "kv_page_layout": layout, "kv_orthogonal_sketch": orthogonal, "response": response, "correct": correct,
                "kv_fp16_tail": (args.kv_fp16_tail or 128) if mode in TURBOQUANT_MODES else None,
                "last_prefill_packed_token_range": cold_range,
                "record_tokens_on_cold_pages": cold_record_tokens,
                "reference_kv_cache": reference_mode,
                "exact_token_parity_with_reference": ids == control if control is not None else None,
                "exact_token_parity_with_f16": ids == control if reference_mode == "f16" else None,
            }
            if probe_ids:
                row["first_token_margin"] = answer_margin(generated.get("first_token_scores"), ids[0], *probe_ids)
            write_json(out / f"case-{index:02d}.{mode}.json", row)
            if args.mlx_fp16_control and mode == "f16":
                mlx_rows.append(mlx_control(case, prompt, ids, correct, probe_ids))
            scores[mode]["correct"] += correct
            if control is not None:
                scores[mode]["exact_token_parity_with_reference"] += row["exact_token_parity_with_reference"]
                scores[mode]["reference_correct_cases_recovered"] += control_correct and correct
            if args.include_absent:
                pair_rows[mode].append(row)
                condition = "present" if case["target_present"] else "absent"
                totals = by_presence[mode].setdefault(condition, {"correct": 0, "cases": 0})
                totals["correct"] += correct
                totals["cases"] += 1
            print(json.dumps(row), flush=True)
    contiguous = reference_mode == "f16"
    for totals in scores.values():
        totals["exact_token_parity_with_f16"] = totals["exact_token_parity_with_reference"] if contiguous else None
        totals["f16_correct_cases_recovered"] = totals["reference_correct_cases_recovered"] if contiguous else None
    summary = {"case_count": len(results), "cases": results, "scores": scores, "reference_kv_cache": reference_mode}
    if args.mlx_fp16_control:
        summary["mlx_fp16_control"] = {
            "cases": len(mlx_rows), "correct": sum(r["correct"] for r in mlx_rows),
            "exact_tokens_with_f16": sum(r["exact_tokens_with_f16"] for r in mlx_rows),
        }
    if args.include_absent:
        summary["scores_by_presence"] = by_presence
        if args.mlx_fp16_control:
            pair_rows["mlx-fp16"] = mlx_rows
        summary["paired_retrieval"] = {
            mode: score_retrieval_pairs(rows, pair_rows.get(reference_mode)) for mode, rows in pair_rows.items()
        }
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
