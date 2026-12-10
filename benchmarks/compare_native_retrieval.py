"""Rescore and compare saved retrieval generations on the same pinned input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from benchmarks.benchmark_native_retrieval import TURBOQUANT_MODES, digest
from benchmarks.native_kv_evidence import generation_cache_evidence


REGISTER_RECORD = re.compile(r"\nDepot (Alpine Delta [0-9]{3}) has verification code ([0-9]{4})\.\n")


def verify_register(tokens, row, tokenizer):
    start, count = row["needle_token_start"], row["needle_token_count"]
    if type(start) is not int or type(count) is not int or start < 0 or count <= 0 or start + count > len(tokens):
        raise ValueError("invalid retrieval record token range")
    if any(not 0 <= i <= 2**31 - 1 or tokenizer.id_to_token(i) is None for i in set(tokens)):
        raise ValueError("unknown token ID in retrieval prompt")
    record = tokenizer.decode(tokens[start:start + count], skip_special_tokens=False)
    match = REGISTER_RECORD.fullmatch(record)
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    questions = re.findall(r"What is the verification code for depot (Alpine Delta [0-9]{3})\?", text)
    if not match or len(questions) != 1 or text.count(record) != 1:
        raise ValueError("retrieval prompt does not contain the specified record and one depot question")
    query, = questions
    depot, code = match.groups()
    present = depot == query
    hits = re.findall(r"Depot " + re.escape(query) + r" has verification code ([0-9]{4})\.", text)
    answer = code if present else "UNKNOWN"
    if hits != ([code] if present else []) or row["answer"] != answer:
        raise ValueError("retrieval answer differs from the register and question")
    for key, expected in (("query_depot", query), ("record_depot", depot), ("record_code", code), ("target_present", present)):
        if key in row and row[key] != expected:
            raise ValueError(f"retrieval prompt differs from {key}")
    return answer


def verify_register_pair(present_ids, present, absent_ids, absent, tokenizer):
    answer = verify_register(present_ids, present, tokenizer)
    if answer == "UNKNOWN" or verify_register(absent_ids, absent, tokenizer) != "UNKNOWN":
        raise ValueError("expected a present case and its absent control")
    for key in ("length", "depth_percent", "needle_token_start", "needle_token_count"):
        if present[key] != absent[key]:
            raise ValueError(f"unmatched control {key}")
    start = present["needle_token_start"]
    end = start + present["needle_token_count"]
    if present_ids[:start] != absent_ids[:start] or present_ids[end:] != absent_ids[end:]:
        raise ValueError("retrieval control changed tokens outside the planted record")
    renamed = tokenizer.decode(absent_ids[start:end], skip_special_tokens=False)
    if REGISTER_RECORD.fullmatch(renamed)[2] != answer:
        raise ValueError("retrieval control changed the planted verification code")
    return [i for i in range(start, end) if present_ids[i] != absent_ids[i]]


def load_row(path, tokenizer):
    row = json.loads(path.read_text())
    match = re.fullmatch(r"case-(\d+)\.(f16|paged-f16|tq2_5|tq3_5)\.json", path.name)
    if not match or match[2] != row["mode"] or row.get("case_index", int(match[1])) != int(match[1]):
        raise ValueError("filename differs from retrieval case or mode")
    stem = "case-" + match[1]
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if row["mode"] not in manifest["modes"]:
        raise ValueError("retrieval mode missing from run manifest")
    prompt = path.parent / (stem + ".tokens")
    if digest(prompt) != row["prompt_sha256"]:
        raise ValueError("retrieval prompt hash or length mismatch")
    prompt_ids = list(map(int, prompt.read_bytes().split()))
    if len(prompt_ids) != row["length"]:
        raise ValueError("retrieval prompt hash or length mismatch")
    answer = verify_register(prompt_ids, row, tokenizer)
    raw_path = path.with_suffix(".raw.json")
    raw_hash = digest(raw_path)
    if row.get("raw_sha256", raw_hash) != raw_hash:
        raise ValueError("retrieval generation hash mismatch")
    raw = json.loads(raw_path.read_text())
    if raw["backend"] != manifest.get("backend", raw["backend"]):
        raise ValueError("generation backend differs from run manifest")
    ids = raw["tokens"]
    if (not isinstance(ids, list) or not 0 < len(ids) <= manifest["answer_tokens"]
            or any(type(i) is not int or not 0 <= i <= 2**31 - 1 or tokenizer.id_to_token(i) is None for i in ids)):
        raise ValueError("invalid retrieval generation tokens")
    text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    correct = text == answer
    if text != row["response"].strip() or correct is not row["correct"]:
        raise ValueError("saved retrieval answer differs from decoded tokens or score")
    cache = generation_cache_evidence(manifest, row, raw, row["length"])
    start, count = row["needle_token_start"], row["needle_token_count"]
    bounds = cache["last_prefill_packed_token_range"]
    covered = None if bounds is None else max(0, min(start + count, bounds[1]) - max(start, bounds[0]))
    for field, expected in (("record_tokens_on_cold_pages", covered),
                            ("last_prefill_packed_token_range", raw.get("last_prefill_packed_token_range"))):
        if field in row and row[field] != expected:
            raise ValueError("retrieval record coverage differs from native generation")
    result = {**cache, "record_tokens_on_cold_pages": covered, "mode": row["mode"], "response": text, "correct": correct, "raw_sha256": raw_hash,
              "manifest_sha256": digest(path.parent / "manifest.json")}
    return manifest, row, raw, result


def compare(reference: Path, candidates: list[Path], tokenizer_path: Path):
    from tokenizers import Tokenizer

    expected = json.loads((reference.parent / "manifest.json").read_text())
    if digest(tokenizer_path) != expected["model_sha256"]["tokenizer.json"]:
        raise ValueError("tokenizer differs from the recorded checkpoint")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    manifest, control, fp16, ref_result = load_row(reference, tokenizer)
    if control["mode"] not in ("f16", "paged-f16"):
        raise ValueError("reference must be an FP16 retrieval row")
    results = []
    for path in candidates:
        other, row, raw, result = load_row(path, tokenizer)
        if row["mode"] not in TURBOQUANT_MODES:
            raise ValueError("candidate must be a packed retrieval row")
        for key in ("model_revision", "model_sha256", "runner_sha256", "answer_tokens"):
            if other[key] != manifest[key]:
                raise ValueError(f"retrieval runs differ in {key}")
        # A historical single run can predate explicit prefill metadata.
        # Independent runs must document the same numerical configuration.
        if path.parent.resolve() != reference.parent.resolve():
            for key in ("backend", "prefill_chunk", "prefill_f32_inputs", "cpu_threads"):
                if key not in manifest or key not in other or manifest[key] != other[key]:
                    raise ValueError(f"unmatched retrieval setting {key}")
        for key in ("length", "depth_percent", "needle_token_start", "needle_token_count", "prompt_sha256", "answer"):
            if row[key] != control[key]:
                raise ValueError(f"retrieval cases differ in {key}")
        if raw["backend"] != fp16["backend"]:
            raise ValueError("retrieval runs used different backends")
        settings = {k: row[k] for k in ("kv_center_keys", "kv_fp16_layers", "kv_fp16_tail", "kv_orthogonal_sketch", "kv_page_layout")
                    if k in row}
        results.append({**result, **settings, "exact_token_parity_with_reference": raw["tokens"] == fp16["tokens"]})
    return {"reference": ref_result, "prompt_sha256": control["prompt_sha256"], "prompt_tokens": control["length"],
            "depth_percent": control["depth_percent"], "expected": control["answer"],
            "model_revision": manifest["model_revision"], "runner_sha256": manifest["runner_sha256"], "rows": results}


def compare_pair(present_paths, absent_paths, tokenizer_path):
    from tokenizers import Tokenizer

    if len(present_paths) != len(absent_paths):
        raise ValueError("the absent control needs one row per present arm")
    reports = [compare(paths[0], paths[1:], tokenizer_path) for paths in (present_paths, absent_paths)]
    controls = []
    for path, report in zip((present_paths[0], absent_paths[0]), reports, strict=True):
        case = json.loads(path.read_bytes())
        prompt = path.with_name(path.name.split(".")[0] + ".tokens")
        if digest(prompt) != report["prompt_sha256"]:
            raise ValueError("control prompt changed after scoring")
        controls.extend((list(map(int, prompt.read_bytes().split())), case))
    changed = verify_register_pair(*controls, Tokenizer.from_file(str(tokenizer_path)))
    arms = []
    for i, (pos, neg) in enumerate(zip(present_paths, absent_paths, strict=True)):
        p, n = (json.loads(path.read_bytes()) for path in (pos, neg))
        for key in ("mode", "kv_fp16_layers", "kv_fp16_tail", "kv_center_keys", "kv_page_layout", "kv_orthogonal_sketch"):
            if p.get(key) != n.get(key):
                raise ValueError(f"unmatched control {key}")
        if pos.parent.resolve() != neg.parent.resolve():
            a, b = (json.loads((path.parent / "manifest.json").read_bytes()) for path in (pos, neg))
            if p["mode"] == "f16" and a.get("fp16_passes_per_buffer") != b.get("fp16_passes_per_buffer"):
                raise ValueError("unmatched control fp16_passes_per_buffer")
            for key in ("model_revision", "model_sha256", "runner_sha256", "backend", "cpu_threads", "prefill_chunk",
                        "prefill_f32_inputs", "answer_tokens"):
                if key not in a or key not in b or a[key] != b[key]:
                    raise ValueError(f"unmatched control {key}")
            mode = p["mode"]
            for key, relevant in (("paged_flash_prefill", mode != "f16"),
                                  ("paged_matrix_attention", mode in TURBOQUANT_MODES),
                                  ("file_backed_paged_f16", mode == "paged-f16")):
                if relevant and a.get(key, False) != b.get(key, False):
                    raise ValueError(f"unmatched control {key}")
        pos_row, neg_row = (r["rows"][i - 1] if i else r["reference"] for r in reports)
        arms.append({"mode": p["mode"], "present_correct": pos_row["correct"], "absent_correct": neg_row["correct"],
                     "both_correct": pos_row["correct"] and neg_row["correct"]})
    return {"changed_prompt_token_positions": changed, "arms": arms, "present": reports[0], "absent": reports[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path, help="pinned local checkpoint's tokenizer.json")
    parser.add_argument("reference", type=Path, help="scored case-NN.f16.json or case-NN.paged-f16.json")
    parser.add_argument("candidates", type=Path, nargs="+", help="scored packed rows on the same prompt")
    parser.add_argument("--absent-rows", type=Path, nargs="+", help="matched absent FP16 and packed rows in the same order")
    args = parser.parse_args()
    if args.absent_rows:
        report = compare_pair([args.reference, *args.candidates], args.absent_rows, args.tokenizer)
    else:
        report = compare(args.reference, args.candidates, args.tokenizer)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
