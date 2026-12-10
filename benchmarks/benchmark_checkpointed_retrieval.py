"""Run or resume a bounded, local TurboQuant text retrieval row on macOS."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time

from benchmarks.benchmark_mlx_phase1 import _validate_snapshot_file
from benchmarks.benchmark_native_retrieval import checked_generation, digest
from lokahi.lab.system import admission, real_path


class ResourceGuard(RuntimeError):
    """A host resource check interrupted a native interval."""


def check_resources():
    try:
        return admission()
    except ValueError as error:
        raise ResourceGuard(str(error)) from error


def publish_bytes(path, payload):
    """Atomically publish the bytes and sync the directory entry."""
    fd, name = tempfile.mkstemp(prefix=".record-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


def publish(path, value):
    publish_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def validated_inputs(model, device, score_text):
    home = Path.home()
    root = home if model.is_relative_to(home) else model
    assets = {"config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json"}
    paths = sorted(p for p in model.iterdir() if p.suffix == ".safetensors" or
                   p.name.endswith(".safetensors.index.json") or p.name in assets)
    if score_text and model / "tokenizer.json" not in paths:
        raise ValueError("text scoring requires a local tokenizer.json")
    for p in paths:
        _validate_snapshot_file(p, root, device)
    if not any(p.suffix == ".safetensors" for p in paths):
        raise ValueError("checkpoint requires local safetensors weights")
    return {p.name: digest(p) for p in paths}


def set_budget(worker, store, limit):
    if type(limit) is not int or not 0 <= limit < 2**64:
        raise ValueError("store budget must fit an unsigned 64-bit byte count")
    lib = ctypes.CDLL(str(worker.with_name("liblokahi.dylib")))
    lib.lokahi_last_error.restype = ctypes.c_char_p
    setter = lib.lokahi_kv_set_spill_budget_v1
    setter.argtypes, setter.restype = [ctypes.c_char_p, ctypes.c_uint64], ctypes.c_int
    result = setter(os.fsencode(store), limit)
    if result:
        raise ValueError(lib.lokahi_last_error().decode())


def private_directory(path, device):
    info = path.stat()
    if not path.is_dir() or info.st_dev != device or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("checkpoint results require a private internal SSD directory")


def branch_seed(segment, out, device, identity, ids):
    segment = real_path(segment)
    private_directory(segment.parent, device)
    if segment.parent == out or not re.fullmatch(r"segment-[0-9]{6}\.json", segment.name):
        raise ValueError("--branch-from requires a sealed segment in a different result directory")
    source = json.loads(real_path(segment.parent / "manifest.json").read_text())
    if source.get("cpu_threads", 1) != identity.get("cpu_threads", 1):
        raise ValueError("source checkpoint differs in CPU thread count")
    for key in ("worker_sha256", "backend", "mode", "prompt_tokens", "kv_page_layout", "fp16_tail", "prefill_chunk", "max_new"):
        if source[key] != identity[key]:
            raise ValueError(f"source checkpoint differs in {key}")
    if identity["model_files_sha256"] != source["model_files_sha256"]:
        raise ValueError("source checkpoint differs in model or tokenizer assets")
    seed = json.loads(segment.read_text())
    end, handle = seed["end"], seed["checkpoint"]
    if (type(end) is not int or end < 196 or end >= len(ids) or (end - 196) % 64 or
            segment.name != f"segment-{end:06d}.json" or not re.fullmatch(r"[0-9a-f]{64}", handle)):
        raise ValueError("invalid source checkpoint boundary or digest")
    store = real_path(Path(source["branch"]["store"]) if "branch" in source else segment.parent / "objects")
    private_directory(store, device)
    descriptor = real_path(store / handle)
    if descriptor.stat().st_size > 1024**2 or digest(descriptor) != handle:
        raise ValueError("invalid source checkpoint descriptor")
    data = json.loads(descriptor.read_bytes())
    prefix = hashlib.sha256(struct.pack(f"<{end}i", *ids[:end])).hexdigest()
    if (data["version"] not in (1, 2) or data["identity"] != seed["identity"] or data["tokens"] != end or
            data["prefix"] != prefix):
        raise ValueError("source checkpoint does not match the requested prompt prefix")
    identity["branch"] = {"store": str(store), "checkpoint": handle, "end": end,
                          "source_prompt_sha256": source["prompt_sha256"]}
    return store, seed


def run(args):
    if min(args.time_budget, args.pages_per_checkpoint) < 1:
        raise ValueError("time and checkpoint intervals must be positive")
    deadline = time.monotonic() + args.time_budget
    worker, model, prompt = (real_path(p) for p in (args.worker, args.model, args.tokens_file))
    out = real_path(args.output_dir, exists=False)
    device = Path.home().stat().st_dev
    if any(p.stat().st_dev != device for p in (model, prompt, worker, out.parent)):
        raise ValueError("use the internal SSD for the worker, model, token file and output directory")
    admission()
    prompt_bytes = prompt.read_bytes()
    ids = list(map(int, prompt_bytes.split()))
    if not 1 <= len(ids) <= 131072:
        raise ValueError("expected 1 to 131072 prompt IDs")
    if any(not 0 <= token < 2**31 for token in ids):
        raise ValueError("expected nonnegative int32 prompt IDs")
    end = len(ids) if args.until is None else args.until
    if end != len(ids) and not (196 <= end < len(ids) and (end - 196) % 64 == 0):
        raise ValueError("--until must be the full length or a sealed boundary at 196 + 64*n")
    identity = {
        "format": 1, "worker_sha256": digest(worker), "model_files_sha256": validated_inputs(model, device, args.expected_answer is not None),
        "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(), "prompt_tokens": len(ids), "backend": args.backend, "mode": args.mode,
        "kv_page_layout": "channel-keys-corrected-values", "fp16_tail": 128, "prefill_chunk": 512,
        "max_new": 16, "expected_answer": args.expected_answer,
    }
    canonical_ids = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
    cpu_threads = getattr(args, "cpu_threads", 1)
    if not 1 <= cpu_threads <= 256 or (args.backend != "cpu" and cpu_threads != 1):
        raise ValueError("CPU threads must be 1 to 256 on the CPU backend")
    if cpu_threads != 1:
        identity["cpu_threads"] = cpu_threads
    seed = {"end": 0, "checkpoint": "-"}
    store = real_path(out / "objects", exists=False)
    if args.branch_from is not None:
        store, seed = branch_seed(args.branch_from, out, device, identity, ids)
        if seed["end"] > end:
            raise ValueError("source checkpoint extends beyond --until")
    out.mkdir(mode=0o700, exist_ok=True)
    private_directory(out, device)
    lock = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.branch_from is None:
            store.mkdir(mode=0o700, exist_ok=True)
        private_directory(store, device)
        manifest = real_path(out / "manifest.json", exists=False)
        if manifest.exists():
            if json.loads(manifest.read_text()) != identity:
                raise ValueError("saved run identity differs from the requested row")
        else:
            if ((args.branch_from is None and (set(out.iterdir()) != {store} or any(store.iterdir()))) or
                    (args.branch_from is not None and any(out.iterdir()))):
                raise ValueError("cannot initialize a nonempty checkpoint result directory")
            publish(manifest, identity)
        frozen_prompt = real_path(out / "input.ids", exists=False)
        if not frozen_prompt.exists():
            publish_bytes(frozen_prompt, prompt_bytes)
        elif digest(frozen_prompt) != identity["prompt_sha256"]:
            raise ValueError("saved token input differs from the run manifest")
        if args.store_budget_bytes is not None:
            set_budget(worker, store, args.store_budget_bytes)
        progress = real_path(out / "progress.json", exists=False)
        state = json.loads(progress.read_text()) if progress.exists() else seed
        result = real_path(out / "result.json", exists=False)
        if result.exists() and end == len(ids):
            saved = json.loads(result.read_text())
            if saved.get("status") != "complete" or saved.get("prompt_sha256") != identity["prompt_sha256"] or saved.get("end") != end:
                raise ValueError("saved result differs from the requested row")
            return saved
        # A completed row can later be asked for an earlier branch boundary.
        # Reuse its nearest preceding segment and preserve the furthest cursor.
        furthest = state["end"]
        if furthest > end or result.exists():
            state = seed
            for path in sorted(out.glob("segment-*.json"), reverse=True):
                match = re.fullmatch(r"segment-([0-9]{6})\.json", path.name)
                if match and seed["end"] <= int(match[1]) <= end:
                    state = json.loads(real_path(path).read_text())
                    if state["end"] != int(match[1]):
                        raise ValueError("saved segment position differs from its name")
                    break
        start, parent = state["end"], state["checkpoint"]
        if type(start) is not int or (start == 0 and parent != "-") or (start != 0 and
                (start < 196 or start >= len(ids) or (start - 196) % 64 or not re.fullmatch(r"[0-9a-f]{64}", parent))):
            raise ValueError("invalid saved checkpoint position or digest")
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PIP_NO_INDEX="1")
        reason, detail, stop = "time_budget_reached", None, start
        while start < end:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            boundary = start + 64 * args.pages_per_checkpoint if start else 4 + 64 * max(3, args.pages_per_checkpoint)
            stop = min(boundary, end)
            action = "finish" if stop == len(ids) else "save"
            argv = [worker, model, store, frozen_prompt, args.backend, args.mode, action, str(stop), parent, "-"]
            if cpu_threads != 1:
                argv.append(str(cpu_threads))
            try:
                raw = json.loads(checked_generation(argv, env, remaining, check_resources))
            except subprocess.TimeoutExpired:
                break
            except ResourceGuard as error:
                reason, detail = "resource_guard", str(error)
                break
            except subprocess.CalledProcessError as error:
                publish(out / f"stop-{time.time_ns()}.json", {"status": "worker_failed", "returncode": error.returncode,
                        "committed_tokens": start, "attempted_end": stop, "checkpoint": parent})
                raise
            if (raw.get("prompt_ids_sha256", canonical_ids) != canonical_ids or
                    digest(frozen_prompt) != identity["prompt_sha256"]):
                raise ValueError("worker read different prompt IDs from the frozen input")
            if raw["start"] != start or raw["end"] != stop:
                raise ValueError("worker reported an unexpected checkpoint interval")
            if start and state["identity"] != raw["identity"]:
                raise ValueError("worker execution identity changed across checkpoint intervals")
            if action == "finish":
                raw.update(status="complete", prompt_sha256=identity["prompt_sha256"])
                if args.expected_answer is not None:
                    from tokenizers import Tokenizer
                    tokenizer = model / "tokenizer.json"
                    if digest(tokenizer) != identity["model_files_sha256"]["tokenizer.json"]:
                        raise ValueError("tokenizer changed during generation")
                    raw["text"] = Tokenizer.from_file(str(tokenizer)).decode(raw["tokens"], skip_special_tokens=True)
                    raw["correct"] = raw["text"].strip() == args.expected_answer
                publish(result, raw)
                return raw
            if not re.fullmatch(r"[0-9a-f]{64}", raw["checkpoint"]):
                raise ValueError("invalid worker checkpoint digest")
            publish(out / f"segment-{stop:06d}.json", raw)
            if stop > furthest:
                publish(progress, raw)
                furthest = stop
            start, parent, state = stop, raw["checkpoint"], raw
        report = {"status": "saved" if start == end else reason, "committed_tokens": start,
                  "prompt_tokens": len(ids), "checkpoint": parent}
        if start != end:
            report["attempted_end"] = stop
            if detail is not None:
                report["detail"] = detail
            publish(out / f"stop-{time.time_ns()}.json", report)
        return report
    finally:
        os.close(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "model", "tokens-file", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("cpu", "metal"))
    parser.add_argument("--cpu-threads", type=int, default=1, help="CPU threads per native worker; stored in the checkpoint identity")
    parser.add_argument("--mode", required=True, choices=("tq2_5", "tq3_5"))
    parser.add_argument("--time-budget", required=True, type=int, help="maximum wall seconds for this invocation")
    parser.add_argument("--pages-per-checkpoint", type=int, default=16, help="64-token pages per saved interval")
    parser.add_argument("--until", type=int, help="stop after persisting this sealed prefix")
    parser.add_argument("--branch-from", type=Path, help="reuse a sealed segment JSON from a same-length prompt sharing its prefix")
    parser.add_argument("--store-budget-bytes", type=int, help="set the packed object's directory byte ceiling")
    parser.add_argument("--expected-answer", help="decode using the local tokenizer and score exact trimmed text")
    args = parser.parse_args()
    if min(args.time_budget, args.pages_per_checkpoint) < 1:
        parser.error("time and checkpoint intervals must be positive")
    if args.store_budget_bytes is not None and not 0 <= args.store_budget_bytes < 2**64:
        parser.error("store budget must fit an unsigned 64-bit byte count")
    print(json.dumps(run(args), allow_nan=False))


if __name__ == "__main__":
    main()
