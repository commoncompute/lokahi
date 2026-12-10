"""Prepare historical code-edit prompts for native or reference inference offline."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator, Sequence
import json
import os
from pathlib import Path
import subprocess

from benchmarks.benchmark_native_edit import FILLER, FIX, MARKER, OUTPUT_TOKENS, REQUEST, TARGET, git
from benchmarks.benchmark_native_retrieval import digest, write_json


def format_example_system(parent_file: str) -> str:
    example = (
        "--- a/src/logging.cpp\n+++ b/src/logging.cpp\n@@ -2,6 +2,7 @@\n"
        "   auto file = open_log();\n   auto writer = make_writer(file);\n"
        "   writer.configure();\n+  writer.flush();\n   writer.start();\n   watch(writer);\n }\n"
    )
    excerpt = "".join(parent_file.splitlines(keepends=True)[60:76])
    return ("Return a unified diff. Example for a different file: insert a flush call after configuration.\n"
            + example + f"\nRepository excerpts for the actual request follow.\n\nFile: {TARGET}, lines 61-76\n" + excerpt)


def filler_files(parent: str) -> Iterator[tuple[str, str]]:
    paths = git("ls-tree", "-r", "--name-only", parent, "native/engine/src").decode().splitlines()
    ordered = [FILLER, *sorted(p for p in paths if p not in (TARGET, FILLER)
                               and p.endswith((".cpp", ".h", ".mm", ".metal")))]
    for path in ordered:
        yield path, f"\nFile: {path}\n" + git("show", f"{parent}:{path}").decode()


def edit_prompts(tokenize: Callable, prefix: str, excerpt: str, suffix: str, lengths: Sequence[int],
                 files: Iterable[tuple[str, str]]) -> Iterator[tuple[int, list[int], list[dict]]]:
    """Keep the target early and fill each length with distinct parent-revision sources."""
    before, target, after = tokenize([prefix, excerpt, suffix])
    start = before + target
    room = {n: n - len(start) - len(after) for n in lengths}
    if not room or min(room.values()) < 1:
        raise ValueError("requested length leaves no room for repository context")
    pool: list[int] = []
    sources = []
    for name, text in files:
        ids, = tokenize([text])
        sources.append((name, len(pool), len(ids)))
        pool.extend(ids)
        if len(pool) >= max(room.values()):
            break
    if len(pool) < max(room.values()):
        raise ValueError("distinct parent-revision sources cannot fill the requested length")
    for length in lengths:
        limit = room[length]
        used = [{"path": name, "token_start": len(start) + offset, "tokens_used": min(count, limit - offset)}
                for name, offset, count in sources if offset < limit]
        yield length, start + pool[:limit] + after, used


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[16384, 65536, 131072])
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--format-example", action="store_true",
                        help="use the short FP16 control's unrelated example and 16-line target excerpt")
    args = parser.parse_args()
    if len(set(args.lengths)) != len(args.lengths) or min(args.lengths) < 1:
        parser.error("lengths must be positive and unique")
    from lokahi.lab.system import real_path

    cli, model = real_path(args.native_cli), real_path(args.model)
    from benchmarks.benchmark_mlx_phase1 import _validate_snapshot_file

    home = Path.home()
    tokenizer_files = sorted(p for p in model.iterdir() if p.suffix in (".json", ".jinja", ".txt", ".model"))
    for path in tokenizer_files:
        _validate_snapshot_file(path, home, home.stat().st_dev)
    config = json.loads((model / "config.json").read_text())
    if max(args.lengths) + OUTPUT_TOKENS > config.get("text_config", config)["max_position_embeddings"]:
        parser.error("prompt plus generation exceeds the checkpoint context limit")
    out = real_path(args.output_dir, exists=False)
    if out.parent.stat().st_dev != home.stat().st_dev:
        parser.error("prepare the prompts on the internal SSD")
    out.mkdir(exist_ok=False)
    parent = git("rev-parse", FIX + "^").decode().strip()
    original = git("show", f"{parent}:{TARGET}").decode()
    excerpt = f"\nFile: {TARGET}, lines 1-120\n" + "".join(original.splitlines(keepends=True)[:120])
    system = "Repository excerpts follow.\n"
    if args.format_example:
        system = format_example_system(original)
        excerpt = ""  # The short control already includes the target before the distractors.
    messages = [{"role": "system", "content": system + MARKER},
                {"role": "user", "content": REQUEST}]
    write_json(out / "messages.json", messages)

    def invoke(command, *flags):
        return subprocess.check_output([cli, command, "--model", model, *flags], text=True,
                                       env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})

    def tokenize(texts):
        path = out / "texts.json"
        path.write_text(json.dumps(texts))
        return json.loads(invoke("tokenize", "--texts-file", path, "--no-special"))["ids"]

    flags = ["--flag", "enable_thinking=false"] if args.disable_thinking else []
    prefix, suffix = invoke("chat-template", "--messages-file", out / "messages.json", *flags).split(MARKER)
    short_control = None
    if args.format_example:
        control = [{"role": "system", "content": system}, messages[1]]
        write_json(out / "control-messages.json", control)
        rendered = invoke("chat-template", "--messages-file", out / "control-messages.json", *flags)
        # Templates differ on trimming trailing whitespace from the system message.
        if prefix + suffix != rendered and prefix.rstrip() + suffix == rendered:
            prefix = prefix.rstrip()
        ids, = tokenize([rendered])
        before, after = tokenize([prefix, suffix])
        if rendered != prefix + suffix or ids != before + after:
            raise ValueError("inserting repository context would change the short control at the boundary")
        path = out / "control.tokens"
        path.write_text("\n".join(map(str, ids)) + "\n")
        short_control = {"tokens": len(ids), "prompt_sha256": digest(path)}
    rows = {}
    for n, ids, sources in edit_prompts(tokenize, prefix, excerpt, suffix, args.lengths, filler_files(parent)):
        path = out / f"prompt-{n}.tokens"
        path.write_text("\n".join(map(str, ids)) + "\n")
        rows[n] = {"prompt_sha256": digest(path), "sources": sources}
    write_json(out / "manifest.json", {
        "fix": FIX, "parent": parent, "target": TARGET, "model_revision": model.name,
        "tokenizer_sha256": {path.name: digest(path) for path in tokenizer_files},
        "cli_sha256": digest(cli), "fixture_sha256": digest(Path(__file__)),
        "messages_sha256": digest(out / "messages.json"), "disable_thinking": args.disable_thinking,
        "format_example": args.format_example, "short_control": short_control,
        "max_new": OUTPUT_TOKENS, "workloads": rows,
    })


if __name__ == "__main__":
    main()
