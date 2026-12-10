"""Check sealed CPU KV across a one-token contrast using frozen first-layer projections."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from benchmarks.benchmark_checkpointed_retrieval import private_directory, publish
from benchmarks.benchmark_native_retrieval import checked_generation, digest
from lokahi.lab.system import admission, real_path
from lokahi.oracles import TurboQuantOracle
from lokahi.oracles.page_values import encode_value_page
from lokahi.oracles.turboquant import encode_channel_key_page


WIDTH = 128
GROUP = 4


def rotate(x, positions, frequencies):
    low, high = np.split(x, 2, axis=-1)
    angle = positions[:, None, None] * frequencies
    cosine, sine = np.cos(angle).astype("f4"), np.sin(angle).astype("f4")
    return np.concatenate([low * cosine - high * sine, high * cosine + low * sine], axis=-1)


def oracle_error(row_path, n, queries, bits, observed, cold_end):
    codec = TurboQuantOracle(WIDTH, bits, seed=0)
    heads = observed.shape[0]
    maxima = np.full((heads, GROUP), -np.inf)
    sums = np.zeros((heads, GROUP))
    numerators = np.zeros((heads, GROUP, WIDTH))
    # Keep only one block of decoded FP64 keys/values in RAM. Merge each
    # block's softmax at a common maximum across the complete context.
    with row_path.open("rb") as stream:
        for first, last, is_cold in ((0, 4, False), (4, cold_end, True), (cold_end, n, False)):
            for start in range(first, last, 1024):
                admission()
                count = min(1024, last - start)
                block = np.fromfile(stream, "<f2", count=count * heads * 2 * WIDTH).reshape(count, heads, 2, WIDTH)
                for head in range(heads):
                    keys = block[:, head, 0].astype("f8")
                    values = block[:, head, 1].astype("f8")
                    if is_cold:
                        for pos in range(0, count, 64):
                            page = slice(pos, pos + 64)
                            keys[page] = encode_channel_key_page(keys[page], bits + 1, seed=0, head=head,
                                                                start=start + pos).decode()
                            values[page] = encode_value_page(codec, values[page]).decode(codec)
                    q = queries[head * GROUP:(head + 1) * GROUP].astype("f8")
                    scores = q @ keys.T / np.sqrt(WIDTH)
                    peak = np.maximum(maxima[head], scores.max(axis=1))
                    old_weight = np.exp(maxima[head] - peak)
                    weights = np.exp(scores - peak[:, None])
                    sums[head] = sums[head] * old_weight + weights.sum(axis=1)
                    numerators[head] = numerators[head] * old_weight[:, None] + weights @ values
                    maxima[head] = peak
    return float(np.abs(observed - numerators / sums[:, :, None]).max())


def compare(worker, directory, unique, freq, projections, branches):
    query, key, value = projections
    n, heads = len(branches[0]), key.shape[1]
    if len(branches[1]) != n or n > 131072:
        raise ValueError("expected two equal-length prompts of at most 131072 tokens")
    differences = np.flatnonzero(branches[0] != branches[1])
    if len(differences) != 1 or differences[0] < 196:
        raise ValueError("expected one change after a sealable common prefix")
    changed = int(differences[0])
    cut = 4 + ((changed - 4) // 64) * 64
    positions = np.arange(n)
    cold_end = 4 + ((n - 128 - 4) // 64) * 64
    handles, first_attention, records = {}, {}, []
    directory.mkdir(mode=0o700)
    store = directory / "objects"
    store.mkdir(mode=0o700)

    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        temp = Path(scratch)
        row_path, token_path, query_path = (temp / name for name in ("rows.f16", "ids.txt", "queries.f32"))
        for label, ids in zip(("present", "absent"), branches, strict=True):
            admission()
            indexes = np.searchsorted(unique, ids)
            if (indexes >= len(unique)).any() or not np.array_equal(unique[indexes], ids):
                raise ValueError("the projection archive lacks a token in the prompt")
            disk = os.statvfs(temp)
            if disk.f_bavail * disk.f_frsize < 40 * 1024**3 + n * heads * 2 * WIDTH * 2:
                raise ValueError("the full FP16 replay rows would breach the internal SSD reserve")
            with row_path.open("wb") as stream:
                for start in range(0, n, 1024):
                    section = slice(start, min(start + 1024, n))
                    rows = np.empty((section.stop - start, heads, 2, WIDTH), dtype="<f2")
                    rows[:, :, 0] = rotate(key[indexes[section]], positions[section], freq)
                    rows[:, :, 1] = value[indexes[section]]
                    rows.tofile(stream)
            queries = rotate(query[indexes[-1:]], positions[-1:], freq)[0]
            queries.astype("<f4").tofile(query_path)
            np.savetxt(token_path, ids, fmt="%d")
            for bits in (2, 3):
                base = [worker, row_path, token_path, query_path, str(bits), str(cut), str(heads), store]

                def invoke(action, parent="-", output="-"):
                    return json.loads(checked_generation([*base, action, parent, output], os.environ.copy(), None, admission))

                if label == "present":
                    handles[bits] = invoke("save")["checkpoint"]
                direct, resumed = temp / "direct.f32", temp / "resumed.f32"
                ordinary = invoke("direct", output=direct)
                restored = invoke("resume", handles[bits], resumed)
                if ordinary["packed_pages"] != (cold_end - 4) // 64 or ordinary["packed_pages"] != restored["packed_pages"]:
                    raise ValueError("the restored and expected packed page counts differ")
                if direct.read_bytes() != resumed.read_bytes():
                    raise ValueError("restoring the common prefix changed the final attention")
                got = np.fromfile(resumed, "<f4").reshape(heads, GROUP, WIDTH)
                error = oracle_error(row_path, n, queries, bits, got, cold_end)
                if not np.isfinite(error) or error >= 1e-5:
                    raise ValueError(f"final attention exceeds the fixed NumPy tolerance: {error}")
                record = dict(suffix=label, scalar_bits=bits, abs_max_error_numpy=error,
                              equal_direct_and_restored=True, attention_sha256=digest(resumed),
                              packed_pages=ordinary["packed_pages"], packed_token_range=[4, cold_end],
                              store_read_bytes=restored["store_read_bytes"], checkpoint=handles[bits])
                if label == "present":
                    first_attention[bits] = got
                else:
                    record.update(perturbed_output_coordinates=int(np.count_nonzero(first_attention[bits] != got)),
                                  max_attention_change=float(np.abs(first_attention[bits] - got).max()))
                records.append(record)
            row_path.unlink()
    result = dict(tokens=n, checkpoint_tokens=cut, changed_token_position=changed, kv_heads=heads,
                  query_heads=heads * GROUP, width=WIDTH, rows=records)
    publish(directory / "result.json", result)
    return result


def synthetic():
    rng = np.random.default_rng(771)
    key = rng.normal(size=(48, 2, WIDTH)).astype("f4")
    value = rng.normal(size=key.shape).astype("f4")
    query = rng.normal(size=(48, 8, WIDTH)).astype("f4")
    present = rng.integers(0, 48, size=389)
    absent = present.copy()
    absent[203] = (absent[203] + 1) % 48
    return np.arange(48), 10000 ** (-np.arange(0, WIDTH, 2) / WIDTH), (query, key, value), (present, absent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "output-dir", "unique-ids", "projections", "present-ids", "absent-ids"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    worker, unique_ids, projections, present, absent = (real_path(path) for path in
        (args.worker, args.unique_ids, args.projections, args.present_ids, args.absent_ids))
    out = real_path(args.output_dir, exists=False)
    device = Path.home().stat().st_dev
    if any(p.stat().st_dev != device for p in (out.parent, worker, unique_ids, projections, present, absent)):
        raise ValueError("use local internal SSD inputs and outputs")
    admission()
    out.mkdir(mode=0o700)
    private_directory(out, device)
    compare(worker, out / "generated", *synthetic())
    unique = np.atleast_1d(np.loadtxt(unique_ids, dtype=np.int32))
    if not np.array_equal(unique, np.unique(unique)) or not len(unique):
        raise ValueError("projection token IDs must be unique and sorted")
    # Archived Qwen3 4B layer-zero projections: 64 FP64 inverse frequencies,
    # then all unique tokens' FP32 pre-RoPE Q (32 heads), K and V (8 each).
    size = len(unique) * WIDTH
    if projections.stat().st_size != 512 + size * (32 + 8 + 8) * 4:
        raise ValueError("Qwen3 first-layer projection archive has the wrong size")
    freq = np.fromfile(projections, "<f8", count=64)
    arrays = np.split(np.fromfile(projections, "<f4", offset=512), [size * 32, size * 40])
    qkv = [arr.reshape(len(unique), heads, WIDTH) for arr, heads in zip(arrays, (32, 8, 8), strict=True)]
    branches = [np.atleast_1d(np.loadtxt(p, dtype=np.int32)) for p in (present, absent)]
    result = compare(worker, out / "frozen", unique, freq, qkv, branches)
    result.update(projections_sha256=digest(projections), unique_ids_sha256=digest(unique_ids),
                  prompt_sha256={"present": digest(present), "absent": digest(absent)}, worker_sha256=digest(worker))
    publish(out / "result.json", result)


if __name__ == "__main__":
    main()
