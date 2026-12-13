#!/usr/bin/env python3
"""Paired fresh-process A/B hardware evaluator for Lōkahi engine/kernel/KV changes.

Implements the AGENTS.md empirical protocol:
  - Real macOS hardware + 40 GiB internal SSD reserve check (`lokahi.lab.system.admission`)
  - Serialized fresh processes per measurement
  - 3 warmups per process (`--warmups 3`)
  - >= 10 alternating interleaved pairs (`AB`, `BA`, ...) across >= 2 independent replications
  - Exact greedy token ID parity on every pair
  - Paired log-ratio bootstrap 95% CI > +2% on objective with no > 2% regression on the companion phase
  - Emits hashed hardware-evidence JSON (and optional .raw.jsonl)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from lokahi.lab.system import admission, command
from lokahi.lab.tune import METRIC, judge_value, prompt_tokens


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_once(
    engine: Path,
    model: Path,
    tokens_file: Path,
    *,
    kv_cache: str,
    tuning: Path | None,
    max_new: int,
    max_context: int,
    warmups: int,
) -> dict:
    cmd = [
        str(engine),
        "bench",
        "--model",
        str(model),
        "--backend",
        "metal",
        "--kv-cache",
        kv_cache,
        "--tokens-file",
        str(tokens_file),
        "--max-new",
        str(max_new),
        "--max-context",
        str(max_context),
        "--warmups",
        str(warmups),
        "--repetitions",
        "1",
    ]
    if tuning is not None:
        cmd.extend(["--tuning", str(tuning)])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if res.returncode != 0:
        raise RuntimeError(f"bench failed ({engine}): {res.stderr.strip()[-400:]}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-engine", type=Path, required=True, help="baseline lokahi CLI binary")
    parser.add_argument("--candidate-engine", type=Path, help="candidate lokahi CLI binary (defaults to control-engine)")
    parser.add_argument("--model", type=Path, required=True, help="local model snapshot directory on internal SSD")
    parser.add_argument("--control-kv-cache", default=None, help="control --kv-cache (defaults to --kv-cache)")
    parser.add_argument("--candidate-kv-cache", default=None, help="candidate --kv-cache (defaults to --kv-cache)")
    parser.add_argument("--kv-cache", default="paged-f16", help="shared --kv-cache mode (default: paged-f16)")
    parser.add_argument("--control-tuning", type=Path, default=None, help="optional control tuning JSON")
    parser.add_argument("--candidate-tuning", type=Path, default=None, help="optional candidate tuning JSON")
    parser.add_argument("--objective", choices=("decode", "prefill"), default="decode")
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--replications", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.02, help="minimum 95%% CI relative improvement (default 0.02)")
    parser.add_argument("--tokens", default=None, help="explicit comma-separated token IDs (skips tokenizer)")
    parser.add_argument("--out", type=Path, default=None, help="optional output path for JSON evidence report")
    args = parser.parse_args()

    if args.warmups < 3 or args.pairs < 10 or args.replications < 2:
        raise SystemExit("AGENTS.md hardware gate requires warmups >= 3, pairs >= 10, replications >= 2")

    control_engine = args.control_engine.expanduser().resolve()
    candidate_engine = (args.candidate_engine or args.control_engine).expanduser().resolve()
    model = args.model.expanduser().resolve()
    if str(model).startswith("/Volumes/Tyler HDD"):
        raise SystemExit("refusing to run hardware benchmark from HDD / failed external volume")

    control_kv = args.control_kv_cache or args.kv_cache
    candidate_kv = args.candidate_kv_cache or args.kv_cache

    guard = admission()
    if args.tokens:
        tokens = [int(t) for t in args.tokens.split(",") if t.strip()]
    else:
        tokens = prompt_tokens(control_engine, model, args.prompt_tokens)
    max_context = max(4096, len(tokens) + args.max_new + 16)

    raw_records: list[dict] = []
    blocks: list[list[tuple[dict, dict]]] = []

    with tempfile.TemporaryDirectory(prefix="lokahi-ab-") as folder:
        tokens_file = Path(folder) / "prompt.txt"
        tokens_file.write_text(",".join(map(str, tokens)))

        def run_control() -> dict:
            return _run_once(
                control_engine,
                model,
                tokens_file,
                kv_cache=control_kv,
                tuning=args.control_tuning,
                max_new=args.max_new,
                max_context=max_context,
                warmups=args.warmups,
            )

        def run_candidate() -> dict:
            return _run_once(
                candidate_engine,
                model,
                tokens_file,
                kv_cache=candidate_kv,
                tuning=args.candidate_tuning,
                max_new=args.max_new,
                max_context=max_context,
                warmups=args.warmups,
            )

        for rep in range(args.replications):
            block: list[tuple[dict, dict]] = []
            for idx in range(args.pairs):
                control_first = (idx + rep) % 2 == 0
                if control_first:
                    ctrl, cand = run_control(), run_candidate()
                else:
                    cand, ctrl = run_candidate(), run_control()
                block.append((ctrl, cand))
                raw_records.append(
                    {
                        "replication": rep,
                        "pair": idx,
                        "order": "AB" if control_first else "BA",
                        "control": ctrl,
                        "candidate": cand,
                    }
                )
            blocks.append(block)

    verdict = judge_value(blocks, args.objective, threshold=args.threshold)
    raw_jsonl = "".join(json.dumps(r, sort_keys=True) + "\n" for r in raw_records).encode()
    report = {
        "evidence_class": "hardware",
        "hardware": guard,
        "git_head": command(["git", "-C", str(Path(__file__).resolve().parents[4]), "rev-parse", "HEAD"]),
        "model": str(model),
        "control": {
            "engine": str(control_engine),
            "engine_sha256": _sha256(control_engine),
            "kv_cache": control_kv,
            "tuning": json.loads(args.control_tuning.read_text()) if args.control_tuning else None,
        },
        "candidate": {
            "engine": str(candidate_engine),
            "engine_sha256": _sha256(candidate_engine),
            "kv_cache": candidate_kv,
            "tuning": json.loads(args.candidate_tuning.read_text()) if args.candidate_tuning else None,
        },
        "workload": {
            "prompt_tokens": len(tokens),
            "max_new": args.max_new,
            "max_context": max_context,
            "warmups": args.warmups,
            "pairs": args.pairs,
            "replications": args.replications,
            "objective": args.objective,
            "objective_metric": METRIC[args.objective],
            "threshold": args.threshold,
        },
        "raw_records_sha256": hashlib.sha256(raw_jsonl).hexdigest(),
        "verdict": verdict,
    }

    if args.out is not None:
        out_path = args.out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path = out_path.with_suffix(".raw.jsonl")
        raw_path.write_bytes(raw_jsonl)
        out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
