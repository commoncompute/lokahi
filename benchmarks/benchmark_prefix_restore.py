"""Measure a returning Metal request at fixed peer-token arrival boundaries."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from benchmarks.benchmark_native_retrieval import checked_generation, digest
from lokahi.lab.bench.statistics import paired_comparison
from lokahi.lab.system import admission, real_path, system_info


def run_arm(worker, model, prompt, output, arrival, arm, timeout):
    with tempfile.TemporaryDirectory(dir=output) as directory:
        logits = Path(directory) / "outputs.f32"
        argv = [worker, model, directory, prompt, arm, logits, str(arrival)]
        row = json.loads(checked_generation(argv, os.environ, timeout, admission))
        values = np.fromfile(logits, dtype=np.float32)
        if values.size != 7 * row["vocab"] or not np.isfinite(values).all():
            raise ValueError("expected seven finite full-vocabulary outputs")
        if (row["arm"] != arm or row["arrival_after_peer_steps"] != arrival or row["peer_steps"] != 4
                or (row["peer_after_arrival_seconds"] == 0) != (arrival == 4)
                or (row["bytes_read"] == 0) != (arm == "resident")
                or (arm != "resident" and row["page_bytes_parked"] >= row["page_bytes_before"])):
            raise ValueError("worker did not exercise the requested arrival and restore policy")
        return {**row, "logit_sha256": digest(logits)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--tokens-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="fresh directory on the internal SSD")
    parser.add_argument("--arrival-after", required=True, type=int, choices=range(5),
                        help="number of completed peer steps when the parked sequence returns")
    parser.add_argument("--arm-timeout", type=int, default=600, help="per-process time budget in seconds")
    parser.add_argument("--time-budget", type=int, help="maximum total wall time in seconds")
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args()
    if args.arm_timeout <= 0:
        parser.error("--arm-timeout must be positive")
    if args.time_budget is not None and args.time_budget <= 0:
        parser.error("--time-budget must be positive")
    deadline = time.monotonic() + args.time_budget if args.time_budget is not None else None
    worker, model, prompt = (real_path(p) for p in (args.worker, args.model, args.tokens_file))
    out = real_path(args.output_dir, exists=False)
    if any(p.stat().st_dev != Path.home().stat().st_dev for p in (out.parent, model)):
        parser.error("use an internal SSD for the checkpoint and the output directory")
    admission()
    out.mkdir(mode=0o700)
    repo = Path(__file__).resolve().parents[1]
    schema = {
        "hardware": system_info(), "worker_sha256": digest(worker), "prompt_sha256": digest(prompt),
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "dirty_worktree": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo)),
        "runner_sha256": digest(Path(__file__)),
        "model_files_sha256": {p.name: digest(p) for p in sorted([model / "config.json", *model.glob("*.safetensors")])},
        "arrival_after_peer_steps": args.arrival_after, "timing_requested": not args.correctness_only,
        "warmup_pairs_per_replica": 3, "measured_pairs_per_replica": 10,
        "timing": "Time to first token starts at the specified peer decode boundary and ends after returning logit readback. Peer active time includes four decodes and logit copies. Synchronous restore starts after the last peer token. Model load, prefill and spill writes precede arrival.",
        "cache": "tq2_5 channel-keys-corrected-values; FP16 recent window 32, FP32 projection inputs, 192 MiB page budget.",
        "limits": "Fixed peer schedule, one returning sequence and an uncontrolled OS file cache.",
    }
    (out / "manifest.json").write_text(json.dumps(schema, indent=2) + "\n")

    def arm(name):
        timeout = args.arm_timeout if deadline is None else min(args.arm_timeout, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("restore experiment exhausted its time budget")
        return run_arm(worker, model, prompt, out, args.arrival_after, name, timeout)

    with (out / "rows.jsonl").open("x") as log:
        def measure(name, replica, pair):
            row = arm(name)
            print(json.dumps({"replica": replica, "pair": pair, **row}), file=log, flush=True)
            return row

        resident = measure("resident", None, None)
        control = measure("sync", None, None)

        def check(row):
            if row["logit_sha256"] != resident["logit_sha256"] or row["bytes_read"] != control["bytes_read"]:
                raise ValueError("restored logits or payload size differ from control")

        check(control)
        check(measure("prefetch", None, None))
        if args.correctness_only:
            return
        summaries = []
        for replica in range(2):
            rows = {"sync": [], "prefetch": []}
            for pair in range(-3, 10):
                order = ("sync", "prefetch") if (replica + pair) % 2 == 0 else ("prefetch", "sync")
                for name in order:
                    row = measure(name, replica, pair)
                    check(row)
                    if pair >= 0:
                        rows[name].append(row)
            summaries.append({field: paired_comparison([r[field] for r in rows["sync"]],
                                                       [r[field] for r in rows["prefetch"]])
                              for field in ("ttft_seconds", "peer_seconds", "peak_page_bytes", "peak_rss_bytes")})
            (out / "timing.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
