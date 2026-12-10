"""Replay the vision constructor edit from Lōkahi history on a pinned local checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

from benchmarks.benchmark_native_retrieval import (
    DEFAULT_PREFILL_CHUNK, MODES, RESERVE, TURBOQUANT_MODES, add_page_layout, check_prefill_trace,
    checked_generation, confirm_page_layout, digest, layout_for_mode, paged_backing_directory,
    validate_page_layout, write_json,
)

REPO = Path(__file__).resolve().parents[1]
FIX = "0fd8aaec5f0d1b024f7d57d55c570c98ea6e8ab0"
TARGET = "native/engine/src/metal/metal_vision.mm"
FILLER = "native/engine/src/decoder.cpp"
OUTPUT_TOKENS = 512
MARKER = "LOKAHI_PINNED_CODE_EXCERPTS"
REQUEST = (
    f"Edit only {TARGET}. In the MetalKit constructor, call check_fragment_layout "
    "with the device, queue and library immediately after compiling the kernels. "
    "Make exactly this one-line addition. Return a unified diff with a/ and b/ file "
    "headers and three lines of unchanged context on both sides of the insertion. "
    "Copy the context from the original file, including indentation."
)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def score(response: str, parent: bytes, expected: bytes, out: Path) -> dict:
    lines = response.strip("\n").splitlines()
    if len(lines) >= 2 and lines[0] in ("```diff", "```patch", "```") and lines[-1] == "```":
        lines = lines[1:-1]
    patch = ("\n".join(lines) + "\n").encode()
    with tempfile.TemporaryDirectory(dir=out) as directory:
        work = Path(directory)
        # A private Git root keeps apply independent of the caller's checkout.
        subprocess.run(["git", "init", "-q", str(work)], check=True)
        target = work / TARGET
        target.parent.mkdir(parents=True)
        target.write_bytes(parent)
        apply = ["git", "-C", directory, "apply"]
        numstat = subprocess.run([*apply, "--numstat", "-z", "-"], input=patch, capture_output=True)
        names = [row.split(b"\t", 2)[-1] for row in numstat.stdout.split(b"\0") if row]
        if numstat.returncode or names != [TARGET.encode()]:
            return {"applies": False, "exact_file_match": False, "error": "invalid patch or unexpected target"}
        result = subprocess.run([*apply, "-"], input=patch, capture_output=True)
        # The pinned target is a non-executable Git blob (mode 100644).
        file_ok = not target.is_symlink() and target.is_file() and not (target.stat().st_mode & stat.S_IXUSR)
        return {"applies": result.returncode == 0,
                "exact_file_match": result.returncode == 0 and file_ok and target.read_bytes() == expected,
                "error": result.stderr.decode(errors="replace").strip()}


def prepared_prompt(directory: Path, length: int, model: Path, parent_revision: str,
                    disable_thinking: bool) -> tuple[list[int], bool, dict]:
    from lokahi.lab.system import real_path

    manifest_path = real_path(directory / "manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if (manifest["fix"], manifest["parent"], manifest["target"], manifest["model_revision"]) != (
            FIX, parent_revision, TARGET, model.name):
        raise ValueError("prepared prompt targets a different revision, file or model")
    if disable_thinking and not manifest["disable_thinking"]:
        raise ValueError("prepared prompt used a different thinking setting")
    tokenizer_files = {p.name: digest(p) for p in model.iterdir() if p.suffix in (".json", ".jinja", ".txt", ".model")}
    if tokenizer_files != manifest["tokenizer_sha256"]:
        raise ValueError("prepared prompt has a different tokenizer")
    short = manifest.get("short_control")
    if short and length == short["tokens"]:
        row, filename = short, "control.tokens"
    else:
        if str(length) not in manifest["workloads"]:
            raise ValueError("requested length is missing from prepared prompts")
        row, filename = manifest["workloads"][str(length)], f"prompt-{length}.tokens"
    path = real_path(directory / filename)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["prompt_sha256"]:
        raise ValueError("prepared prompt token hash mismatch")
    ids = list(map(int, data.split()))
    if len(ids) != length or any(i < 0 for i in ids):
        raise ValueError("prepared prompt has an invalid length or token ID")
    return ids, manifest["disable_thinking"], {
        "prepared_manifest_sha256": digest(manifest_path), "context_files": row.get("sources", []),
        "format_example": manifest.get("format_example", False),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, help="replay a verified prepare_native_edit bundle")
    parser.add_argument("--backend", choices=("cpu", "metal"), default="metal")
    parser.add_argument("--threads", type=int, help="CPU decoder threads")
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--prefill-chunk", type=int, default=DEFAULT_PREFILL_CHUNK,
                        help="maximum tokens per native prefill pass in every KV mode (default 512)")
    parser.add_argument("--trace-prefill", action="store_true", help="save completed native prefill positions per row")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=["f16", "tq2_5", "tq3_5"],
                        help="start with an FP16 reference, or run just the packed modes for independent patch scoring")
    parser.add_argument("--kv-center-keys", action="store_true")
    parser.add_argument("--kv-backing-dir", type=Path, help="private internal SSD scratch for paged FP16 pages")
    parser.add_argument("--disable-thinking", action="store_true",
                        help="render the checkpoint chat template with enable_thinking=false")
    parser.add_argument("--speculate", type=int, default=0, help="also replay each mode with prompt-lookup drafts")
    parser.add_argument("--prefill-f32-inputs", action="store_true", help="keep dense Metal prefill inputs in FP32")
    parser.add_argument("--paged-flash-prefill", action="store_true", help="tile Metal prefill over visible FP16 pages")
    add_page_layout(parser)
    args = parser.parse_args()
    if args.prefill_f32_inputs and args.backend != "metal":
        parser.error("--prefill-f32-inputs requires Metal")
    validate_page_layout(parser, args)
    if args.paged_flash_prefill and (args.backend != "metal" or not any(m != "f16" for m in args.modes)):
        parser.error("--paged-flash-prefill requires Metal and a paged cache mode")
    if args.prefill_chunk < 1:
        parser.error("--prefill-chunk must be positive")
    if args.length < 1 or (args.threads is not None and (args.backend != "cpu" or args.threads < 1)):
        parser.error("use a positive length and specify threads only for CPU decoding")
    reference_mode = next((mode for mode in args.modes if mode not in TURBOQUANT_MODES), None)
    if ((reference_mode is not None and args.modes[0] != reference_mode)
            or ("f16" in args.modes and reference_mode != "f16")):
        parser.error("start with f16 when comparing contiguous FP16, or paged-f16 when it is the sole FP16 reference")
    if len(set(args.modes)) != len(args.modes) or args.speculate < 0:
        parser.error("list each mode once and use a nonnegative draft length")
    if args.kv_center_keys and not set(args.modes).intersection(TURBOQUANT_MODES):
        parser.error("--kv-center-keys requires a TurboQuant mode")
    from lokahi.lab.system import admission, real_path
    from benchmarks.benchmark_mlx_phase1 import _validate_snapshot_file

    cli, model = real_path(args.native_cli), real_path(args.model)
    out = real_path(args.output_dir, exists=False)
    home = Path.home()
    ssd = home.stat().st_dev
    if next(p for p in out.parents if p.exists()).stat().st_dev != ssd or model.stat().st_dev != ssd:
        parser.error("use an internal SSD model and output directory")
    try:
        backing = paged_backing_directory(args.kv_backing_dir, args.modes, ssd)
    except ValueError as error:
        parser.error(str(error))
    assets = sorted(p for p in model.iterdir() if p.is_symlink() or p.is_file())
    for asset in assets:
        _validate_snapshot_file(asset, home, ssd)
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((model / "config.json").read_text())
    if args.length + OUTPUT_TOKENS > config.get("text_config", config)["max_position_embeddings"]:
        parser.error("checkpoint context limit exceeded")

    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}

    def invoke(command, *flags):
        argv = [str(cli), command, "--model", str(model), *map(str, flags)]
        if command == "generate" and sys.platform == "darwin":
            return checked_generation(argv, environment, None, admission)
        return subprocess.check_output(argv, text=True, env=environment)

    parent = git("show", f"{FIX}^:{TARGET}")
    expected = git("show", f"{FIX}:{TARGET}")
    known = git("diff", "--no-ext-diff", "--no-color", f"{FIX}^", FIX, "--", TARGET).decode()
    control = score(known, parent, expected, out)
    wrong = score(known.replace("check_fragment_layout(device_", "check_fragment_layout(library_"),
                  parent, expected, out)
    if not control["exact_file_match"] or not wrong["applies"] or wrong["exact_file_match"]:
        raise RuntimeError("historical or deliberately incorrect patch control failed")
    parent_revision = git("rev-parse", f"{FIX}^").decode().strip()
    if args.prepared_dir:
        tokens, disable_thinking, prompt_info = prepared_prompt(
            args.prepared_dir, args.length, model, parent_revision, args.disable_thinking)
    else:
        from benchmarks.prepare_native_edit import edit_prompts, filler_files

        disable_thinking = args.disable_thinking
        messages = out / "messages.json"
        write_json(messages, [{"role": "system", "content": "Repository excerpts follow.\n" + MARKER},
                              {"role": "user", "content": REQUEST}])
        template_flags = ["--flag", "enable_thinking=false"] if args.disable_thinking else []
        before, after = invoke("chat-template", "--messages-file", messages, *template_flags).split(MARKER)
        excerpt = f"\nFile: {TARGET}, lines 1-120\n" + "".join(parent.decode().splitlines(keepends=True)[:120])
        texts = out / "texts.json"

        def tokenize(pieces):
            texts.write_text(json.dumps(pieces))
            return json.loads(invoke("tokenize", "--texts-file", texts, "--no-special"))["ids"]

        _, tokens, context_files = next(edit_prompts(tokenize, before, excerpt, after, [args.length],
                                                      filler_files(parent_revision)))
        prompt_info = {"target_excerpt_token_start": len(tokenize([before])[0]), "context_files": context_files}
    path = out / "prompt.tokens"
    path.write_text("\n".join(map(str, tokens)) + "\n")
    prompt_hash = digest(path)
    write_json(out / "manifest.json", {
        "paged_flash_prefill": args.paged_flash_prefill,
        "fix": FIX, "parent": parent_revision, "target": TARGET,
        "prompt_tokens": len(tokens), **prompt_info,
        "backend": args.backend, "cpu_threads": args.threads, "max_new": OUTPUT_TOKENS,
        "prefill_chunk": args.prefill_chunk,
        "trace_prefill": args.trace_prefill,
        "prefill_f32_inputs": args.prefill_f32_inputs,
        "prompt_sha256": prompt_hash, "runner_sha256": digest(cli), "fixture_sha256": digest(Path(__file__)),
        "model_revision": model.name, "model_sha256": {p.name: digest(p) for p in assets},
        "modes": args.modes, "reference_kv_cache": reference_mode,
        "file_backed_paged_f16": backing is not None,
        "kv_center_keys": args.kv_center_keys, "kv_page_layout": args.kv_page_layout, "max_draft": args.speculate,
        "chat_template_flags": {"enable_thinking": False} if disable_thinking else {},
        "known_patch": control, "wrong_patch": wrong,
    })
    rows = []
    tuning = out / "paged-prefill-tuning.json"
    if args.paged_flash_prefill:
        write_json(tuning, {"paged_flash_prefill": 1})
    cpu_flags = ("--threads", args.threads) if args.threads is not None else ()
    reference_ids = None
    for mode in args.modes:
        for draft in ([0, args.speculate] if args.speculate else [0]):
            layout = layout_for_mode(mode, args.kv_page_layout)
            centered = args.kv_center_keys and mode in TURBOQUANT_MODES
            flags = ["--kv-center-keys"] if centered else []
            if layout != "standard":
                flags.extend(["--kv-page-layout", layout])
            if args.paged_flash_prefill and mode != "f16":
                flags.extend(["--tuning", str(tuning)])
            if mode == "paged-f16" and backing is not None:
                flags.extend(["--kv-backing-dir", str(backing)])
            if args.backend == "metal":
                flags.extend(["--prefill-f32-inputs", str(int(args.prefill_f32_inputs))])
            started = time.monotonic()
            stem = f"{mode}-draft{draft}"
            trace = out / f"{stem}.prefill.jsonl"
            if args.trace_prefill:
                flags.extend(["--prefill-trace", trace])
            try:
                if shutil.disk_usage(out).free < RESERVE:
                    raise RuntimeError("below the Lōkahi 40 GiB SSD reserve")
                raw = json.loads(invoke("generate", "--backend", args.backend, *cpu_flags, "--kv-cache", mode,
                                        "--max-context", len(tokens) + OUTPUT_TOKENS, "--tokens-file", path,
                                        "--max-new", OUTPUT_TOKENS, "--speculate", draft,
                                        "--prefill-chunk", args.prefill_chunk, *flags))
                if args.trace_prefill:
                    check_prefill_trace(trace, len(tokens))
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                write_json(out / f"{stem}.failure.json", {
                    "mode": mode, "max_draft": draft, "prompt_sha256": digest(path),
                    "error_type": type(exc).__name__, "error": str(exc),
                })
                raise
            elapsed = time.monotonic() - started
            raw_path = out / f"{stem}.raw.json"
            write_json(raw_path, raw)
            confirm_page_layout(raw, layout)
            memory = raw.get("paged_kv_memory", {})
            mapped_bytes = memory.get("mapped_fp16_page_bytes", 0)
            if mode == "paged-f16" and backing is not None:
                # The four-token sink stays resident. The first 64-token page
                # can be mapped only after it seals.
                if "mapped_fp16_page_bytes" not in memory or (len(tokens) >= 68 and mapped_bytes <= 0):
                    raise ValueError("decoder did not confirm mapped FP16 pages")
            ids = raw["tokens"]
            response = json.loads(invoke("detokenize", "--tokens", ",".join(map(str, ids))))["text"] if ids else ""
            if draft == 0:
                greedy = ids
                if mode == reference_mode:
                    reference_ids = ids
            row = {"mode": mode, "kv_center_keys": centered, "kv_page_layout": layout, "max_draft": draft, "response": response,
                   "raw_sha256": digest(raw_path), "prompt_sha256": prompt_hash,
                   "paged_flash_dispatches": raw.get("paged_flash_dispatches", 0),
                   "mapped_fp16_page_bytes": mapped_bytes,
                   **score(response, parent, expected, out), "generate_wall_seconds": elapsed,
                   "reference_kv_cache": reference_mode,
                   "exact_tokens_with_reference": ids == reference_ids if reference_ids is not None else None,
                   "exact_tokens_with_f16": ids == reference_ids if reference_mode == "f16" else None,
                   "exact_tokens_with_same_mode_greedy": ids == greedy, "speculation": raw["speculation"]}
            write_json(out / f"{stem}.json", row)
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_json(out / "summary.json", rows)


if __name__ == "__main__":
    main()
