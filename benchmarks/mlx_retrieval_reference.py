"""Offline MLX-LM FP16 reference for the native retrieval benchmark."""

from __future__ import annotations

import argparse
import json
import time
from itertools import chain
from pathlib import Path

import numpy as np


def first_token_scores(logits, probe_ids):
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("expected one finite first-token logit per vocabulary entry")
    if any(i < 0 or i >= scores.size for i in probe_ids):
        raise ValueError("first-token probe outside the model vocabulary")
    best = int(scores.argmax())
    normalizer = float(np.log(np.exp(scores - scores[best]).sum()))
    return [{"id": i, "logit_gap_to_best": float(scores[best] - scores[i]),
             "log_probability": float(scores[i] - scores[best] - normalizer)}
            for i in dict.fromkeys([best, *probe_ids])]


def generate(weights, ids, stops, chunk, cap, probe_ids=(), progress=None):
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, CacheList, make_prompt_cache

    if len(ids) == 0 or min(chunk, cap) < 1:
        raise ValueError("reference generation requires a prompt and positive chunk and output sizes")
    cache = make_prompt_cache(weights)
    for begin in range(0, len(ids), chunk):
        stop = min(begin + chunk, len(ids))
        logits = weights(mx.array(ids[begin:stop], dtype=mx.int32)[None], cache=cache)
        states = [c.state for c in cache if c is not None]
        if stop == len(ids):
            final = logits[0, -1].astype(mx.float32)
            mx.eval(final, states)
        else:
            mx.eval(states)
        if progress:
            progress(stop)
        if stop // 4096 != begin // 4096:
            mx.clear_cache()

    # Recurrent state in hybrid models has a separate dtype and no K/V arrays.
    pending = list(cache)
    owners = 0
    while pending:
        layer = pending.pop()
        if isinstance(layer, CacheList):
            pending.extend(layer.caches)
        elif layer is not None and not isinstance(layer, ArraysCache):
            for attr in ("keys", "values"):
                if getattr(getattr(layer, attr, None), "dtype", None) != mx.float16:
                    raise ValueError(f"MLX-LM did not materialize FP16 {attr} in {type(layer).__name__}")
            owners += 1
    if not owners:
        raise ValueError("MLX-LM did not materialize any attention KV buffers")
    stats = first_token_scores(np.asarray(final), probe_ids)
    token = stats[0]["id"]
    tokens = []
    for _ in range(cap):
        tokens.append(token)
        if token in stops or len(tokens) == cap:
            break
        logits = weights(mx.array([[token]], dtype=mx.int32), cache=cache)
        token = int(mx.argmax(logits[0, -1]).item())
    return {"tokens": tokens, "kv_layers": owners, "kv_dtype": "float16", "first_token_scores": stats}


def generate_layerwise_qwen3(weights, ids, stops, chunk, cap, probe_ids=(), draft_ids=(), layer_progress=None):
    """Greedy FP16 reference with one live layer cache. A draft only saves replays."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import KVCache
    from mlx_lm.models.qwen3 import Model

    if type(weights) is not Model:
        raise ValueError("layerwise verification requires the MLX-LM dense Qwen3 model")
    if len(ids) == 0 or min(chunk, cap) < 1:
        raise ValueError("reference generation requires a prompt and positive chunk and output sizes")
    vocab = weights.args.vocab_size
    if any(not 0 <= token < vocab for token in chain(ids, draft_ids)):
        raise ValueError("input token outside the Qwen3 vocabulary")

    body = weights.model
    output = body.embed_tokens.as_linear if weights.args.tie_word_embeddings else weights.lm_head
    prompt_parts = [ids[start:start + chunk] for start in range(0, len(ids), chunk)]
    accepted = []
    first_scores = None
    passes = 0
    while len(accepted) < cap:
        passes += 1
        proposal = accepted + list(draft_ids[len(accepted):cap - 1])
        parts = prompt_parts + [[token] for token in proposal]
        hidden = []
        for tokens in parts:
            embedding = body.embed_tokens(mx.array(tokens, dtype=mx.int32)[None])
            mx.eval(embedding)
            hidden.append(embedding)
        for index, layer in enumerate(body.layers):
            cache = KVCache()
            for part, h in enumerate(hidden):
                h = layer(h, create_attention_mask(h, cache), cache)
                mx.eval(h, cache.state)
                hidden[part] = h
            if cache.keys.dtype != mx.float16 or cache.values.dtype != mx.float16:
                raise ValueError("layerwise Qwen3 did not materialize FP16 keys and values")
            del cache
            mx.clear_cache()
            if layer_progress:
                layer_progress(passes, index + 1)

        # Project the full final prompt chunk to preserve the ordinary prefill
        # matrix shape. Draft inputs use separate single-token decoder steps.
        greedy = []
        for h in hidden[len(prompt_parts) - 1:]:
            logits = output(body.norm(h))[0, -1].astype(mx.float32)
            if not greedy:
                scores = first_token_scores(np.asarray(logits), probe_ids)
                if first_scores is not None and scores != first_scores:
                    raise ValueError("Qwen3 prompt logits changed during replay")
                first_scores = scores
                greedy.append(scores[0]["id"])
            else:
                greedy.append(int(mx.argmax(logits).item()))
        del hidden
        if greedy[:len(accepted)] != accepted:
            raise ValueError("Qwen3 greedy prefix changed during replay")
        for pos in range(len(accepted), len(greedy)):
            token = greedy[pos]
            accepted.append(token)
            if token in stops or len(accepted) == cap:
                return {"tokens": accepted, "kv_layers": len(body.layers), "kv_dtype": "float16",
                        "first_token_scores": first_scores, "layerwise_passes": passes}
            # Later logits were conditioned on the proposed token at this
            # position. Recompute them when the full-vocabulary argmax differs.
            if pos >= len(proposal) or token != proposal[pos]:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens-file", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "metal"), required=True)
    parser.add_argument("--prefill-chunk", type=int, required=True)
    parser.add_argument("--max-new", type=int, required=True)
    parser.add_argument("--answer", required=True)
    parser.add_argument("--probe-token", type=int, action="append", default=[])
    parser.add_argument("--layerwise-qwen3", action="store_true",
                        help="verify greedy tokens with one live Qwen3 layer cache")
    parser.add_argument("--draft-tokens-file", type=Path,
                        help="optional whitespace-separated draft IDs for layerwise verification")
    parser.add_argument("--progress-file", type=Path,
                        help="create a JSONL trace of completed prefill chunks or verified model layers")
    args = parser.parse_args()
    if args.draft_tokens_file and not args.layerwise_qwen3:
        parser.error("--draft-tokens-file requires --layerwise-qwen3")

    import mlx.core as mx
    from mlx_lm.utils import load_model
    from transformers import AutoTokenizer

    model = args.model.resolve(strict=True)
    mx.set_default_device(mx.cpu if args.backend == "cpu" else mx.gpu)
    if args.layerwise_qwen3:
        # Successive attention and KV allocation shapes differ as the layer
        # grows. Bound reusable allocator memory on small unified-memory Macs.
        mx.set_cache_limit(128 * 1024**2)
    weights, config = load_model(model, strict=True)
    weights.set_dtype(mx.float16)
    mx.eval(weights.parameters())
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    stops = {tokenizer.eos_token_id}
    for cfg in (config, config.get("text_config", {})):
        eos = cfg.get("eos_token_id")
        stops.update(eos if isinstance(eos, list) else [eos])
    expected_ids = tokenizer.encode(args.answer, add_special_tokens=False)
    inputs = (weights, list(map(int, args.tokens_file.read_text().split())), stops,
              args.prefill_chunk, args.max_new, [*expected_ids[:1], *args.probe_token])
    start = time.monotonic()
    trace = args.progress_file.open("x") if args.progress_file else None
    def record(**fields):
        fields["elapsed_seconds"] = time.monotonic() - start
        fields["mlx_peak_bytes"] = mx.get_peak_memory()
        print(json.dumps(fields), file=trace, flush=True)

    try:
        if args.layerwise_qwen3:
            draft = list(map(int, args.draft_tokens_file.read_text().split())) if args.draft_tokens_file else []
            progress = (lambda p, n: record(verification_pass=p, completed_layers=n)) if trace else None
            result = generate_layerwise_qwen3(*inputs, draft_ids=draft, layer_progress=progress)
        else:
            progress = (lambda n: record(completed_prompt_tokens=n)) if trace else None
            result = generate(*inputs, progress=progress)
    finally:
        if trace:
            trace.close()
    if args.progress_file:
        result["generation_seconds"] = time.monotonic() - start
        result["mlx_peak_bytes"] = mx.get_peak_memory()
    result["text"] = tokenizer.decode(result["tokens"], skip_special_tokens=True)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
