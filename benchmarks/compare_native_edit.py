"""Compare completed native edit rows on the same prompt without running inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from benchmarks.benchmark_native_edit import FIX, TARGET, git, score
from benchmarks.benchmark_native_retrieval import digest
from benchmarks.native_kv_evidence import generation_cache_evidence


# Cache layout, backing and speculation are properties of each arm.
MATCH_FIELDS = ("fix", "parent", "target", "model_revision", "model_sha256", "runner_sha256",
                "fixture_sha256", "backend", "cpu_threads", "prompt_sha256", "prompt_tokens",
                "chat_template_flags", "prefill_chunk", "prefill_f32_inputs", "max_new")


def load_row(path: Path):
    row = json.loads(path.read_text())
    root = path.parent
    manifest = json.loads((root / "manifest.json").read_text())
    mode, draft = row["mode"], row["max_draft"]
    stem = f"{mode}-draft{draft}"
    if path.name != stem + ".json" or mode not in manifest["modes"] or draft not in (0, manifest["max_draft"]):
        raise ValueError(f"edit row does not match its manifest: {path.name}")
    prompt = root / "prompt.tokens"
    if (digest(prompt) != manifest["prompt_sha256"]
            or row.get("prompt_sha256", manifest["prompt_sha256"]) != manifest["prompt_sha256"]):
        raise ValueError("edit prompt hash mismatch")
    if len(prompt.read_bytes().split()) != manifest["prompt_tokens"]:
        raise ValueError("edit prompt length mismatch")
    raw_path = root / (stem + ".raw.json")
    raw_hash = digest(raw_path)
    if "raw_sha256" in row and raw_hash != row["raw_sha256"]:
        raise ValueError("edit generation hash mismatch")
    raw = json.loads(raw_path.read_text())
    tokens = raw["tokens"]
    if (raw["backend"] != manifest["backend"] or not isinstance(tokens, list)
            or not 0 < len(tokens) <= manifest["max_new"]
            or any(type(token) is not int or token < 0 for token in tokens)):
        raise ValueError("invalid edit generation output")
    evidence = generation_cache_evidence(manifest, row, raw, manifest["prompt_tokens"])
    return manifest, row, tokens, raw_hash, evidence


def edit_hunk_range(tokenizer, ids, context):
    """Locate tokens overlapping the exact parent-side hunk context, including partial boundary tokens."""
    from tokenizers.decoders import DecodeStream

    text = tokenizer.decode(ids, skip_special_tokens=False)
    if not context or text.count(context) != 1:
        return None
    start = text.index(context)
    end = start + len(context)
    stream = DecodeStream(skip_special_tokens=False)
    offset = pending = 0
    first = None
    for i, token in enumerate(ids):
        chunk = stream.step(tokenizer, token)
        if not chunk:
            continue
        if not text.startswith(chunk, offset):
            raise ValueError("incremental edit prompt decode differs from the full token stream")
        offset += len(chunk)
        if first is None and offset > start:
            first = pending
        if offset >= end:
            return [first, i + 1]
        pending = i + 1
    raise ValueError("incomplete edit prompt decode at the historical hunk")


def compare(reference: Path, candidates: list[Path], tokenizer_path: Path | None = None) -> dict:
    manifest, control, reference_ids, reference_hash, ref_cache = load_row(reference)
    if control["mode"] not in ("f16", "paged-f16") or control["max_draft"] != 0:
        raise ValueError("reference must be a greedy FP16 edit row")
    tokenizer = None
    hunk = None
    if tokenizer_path is not None:
        from tokenizers import Tokenizer

        if digest(tokenizer_path) != manifest["model_sha256"]["tokenizer.json"]:
            raise ValueError("tokenizer differs from the recorded checkpoint")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    parent_revision = git("rev-parse", FIX + "^").decode().strip()
    if (manifest["fix"], manifest["parent"], manifest["target"]) != (FIX, parent_revision, TARGET):
        raise ValueError("unexpected historical edit")
    parent = git("show", f"{parent_revision}:{TARGET}")
    expected = git("show", f"{FIX}:{TARGET}")
    if tokenizer is not None:
        diff = git("diff", "--no-color", "--no-ext-diff", "--unified=3", parent_revision, FIX, "--", TARGET).decode()
        context = "".join(line[1:] for line in diff.splitlines(keepends=True) if line.startswith(" "))
        prompt = list(map(int, (reference.parent / "prompt.tokens").read_bytes().split()))
        hunk = edit_hunk_range(tokenizer, prompt, context)
    comparisons = []
    with tempfile.TemporaryDirectory() as tmp:
        def rescore(row, tokens):
            text = row["response"]
            if tokenizer is not None:
                if any(i > 2**31 - 1 or tokenizer.id_to_token(i) is None for i in tokens):
                    raise ValueError("edit generation contains an unknown token ID")
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                if text != row["response"]:
                    raise ValueError("saved edit response differs from decoded generation")
            result = score(text, parent, expected, Path(tmp))
            if any(result[key] != row[key] for key in ("applies", "exact_file_match")):
                raise ValueError("saved patch score differs from replay on the pinned parent")
            return result["exact_file_match"]

        reference_correct = rescore(control, reference_ids)
        for path in candidates:
            other, row, tokens, raw_hash, cache = load_row(path)
            if path.parent.resolve() != reference.parent.resolve():
                for field in MATCH_FIELDS:
                    if field not in manifest or field not in other or manifest[field] != other[field]:
                        raise ValueError(f"unmatched edit setting {field}")
            bounds = cache["last_prefill_packed_token_range"]
            covered = None if hunk is None or bounds is None else max(0, min(hunk[1], bounds[1]) - max(hunk[0], bounds[0]))
            comparisons.append({"mode": row["mode"], "max_draft": row["max_draft"],
                                "kv_page_layout": row.get("kv_page_layout", "standard"),
                                **cache, "hunk_context_tokens_on_packed_pages": covered,
                                "kv_center_keys": row["kv_center_keys"], "raw_sha256": raw_hash,
                                "exact_file_match": rescore(row, tokens), "exact_tokens_with_reference": tokens == reference_ids})
    return {"prompt_sha256": manifest["prompt_sha256"], "prompt_tokens": manifest["prompt_tokens"],
            "hunk_context_token_range": hunk,
            "model_revision": manifest["model_revision"], "runner_sha256": manifest["runner_sha256"],
            "tokenizer_sha256": manifest["model_sha256"]["tokenizer.json"] if tokenizer is not None else None,
            "reference_kv_cache": control["mode"], "reference_raw_sha256": reference_hash,
            "reference_reported_kv_cache": ref_cache["reported_kv_cache"],
            "reference_sequence_kv_allocation_ratio_after_generation": ref_cache["sequence_kv_allocation_ratio_after_generation"],
            "reference_exact_file_match": reference_correct, "verified_decoded_responses": tokenizer is not None,
            "rows": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path,
                        help="verify saved patch text against raw IDs using the pinned local tokenizer.json")
    parser.add_argument("reference", type=Path, help="completed f16-draft0.json or paged-f16-draft0.json")
    parser.add_argument("candidates", type=Path, nargs="+", help="completed scored edit row files")
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidates, args.tokenizer), indent=2))


if __name__ == "__main__":
    main()
