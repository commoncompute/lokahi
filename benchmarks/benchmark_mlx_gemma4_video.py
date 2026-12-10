"""Offline Gemma 4 causal-video reference for the Phase 2 timestamp comparison."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path

from benchmarks.benchmark_mlx_phase1 import _validate_snapshot_file
from benchmarks.benchmark_native_retrieval import digest, write_json
from benchmarks.benchmark_native_video import replay_frames, video_messages
from benchmarks.phase1_fixtures import score_timestamp, sha256_bytes
from lokahi.lab.system import admission, real_path, system_info


def wide_head_attention(queries, keys, values, *, scale, mask):
    """Grouped dot products with FP32 softmax and accumulation on the selected MLX device."""
    import mlx.core as mx

    batch, heads, rows, width = queries.shape
    kv_heads, count = keys.shape[1:3]
    groups = heads // kv_heads
    q = queries.astype(mx.float32).reshape(batch, kv_heads, groups, rows, width)
    k = keys.astype(mx.float32)[:, :, None]
    scores = ((q * scale) @ k.swapaxes(-1, -2)).reshape(batch, heads, rows, count)
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"unsupported Gemma attention mask {mask!r}")
        mask = mx.arange(count)[None, :] <= (mx.arange(rows) + count - rows)[:, None]
    if mask is not None:
        scores = mx.where(mask, scores, -float("inf")) if mask.dtype == mx.bool_ else scores + mask
    weights = mx.softmax(scores, axis=-1).reshape(batch, kv_heads, groups, rows, count)
    result = weights @ values.astype(mx.float32)[:, :, None]
    return result.reshape(batch, heads, rows, values.shape[-1]).astype(queries.dtype)


@contextmanager
def attention_backend(implementation):
    """Select the 512-wide attention implementation for this standalone reference run."""
    if implementation == "mlx":
        yield
        return
    from unittest.mock import patch
    from mlx_vlm.models.gemma4 import language

    upstream = language.scaled_dot_product_attention

    def attention(q, k, v, *, cache, scale, mask):
        if q.shape[-1] == 512:
            return wide_head_attention(q, k, v, scale=scale, mask=mask)
        return upstream(q, k, v, cache=cache, scale=scale, mask=mask)

    with patch.object(language, "scaled_dot_product_attention", attention):
        yield


def video_features(model, processor, frames, check_host=None):
    """Encode the supplied RGB frames in order, retaining one frame's tower activations."""
    import mlx.core as mx

    features = []
    for frame in frames:
        if check_host is not None:
            check_host()
        processed = processor.video_processor([frame.transpose(2, 0, 1)[None]])
        pixels = mx.array(processed["pixel_values_videos"])
        positions = mx.array(processed["video_position_ids"])
        encoded = model.embed_vision(model.vision_tower(pixels, positions))
        if processed["num_frames_per_video"] != [1] or encoded.shape[:2] != (1, processed["num_soft_tokens_per_frame"][0]):
            raise ValueError("Gemma 4 video features differ from the processor's frame layout")
        mx.eval(encoded)
        features.append(encoded)
    # MLX-VLM requires a video tensor to select the video branch even on
    # an explicit feature-cache hit. Keep the last frame for this argument.
    return mx.concatenate(features, axis=1), [f.shape[1] for f in features], pixels


def video_prompt(processor, indices, fps, frame_lengths, first_answer=None):
    tokenizer = processor.tokenizer
    text = tokenizer.apply_chat_template(video_messages(first_answer), tokenize=False, add_generation_prompt=True)
    if text.count(processor.video_token) != 1:
        raise ValueError("expected one video in the Gemma 4 conversation")
    parts = []
    for index, length in zip(indices, frame_lengths, strict=True):
        seconds = int(index / fps)
        parts.append(f"{seconds // 60:02}:{seconds % 60:02} {processor.boi_token}"
                     f"{processor.video_token * length}{processor.eoi_token}")
    ids = tokenizer.encode(text.replace(processor.video_token, " ".join(parts)), add_special_tokens=False)
    if ids.count(processor.video_token_id) != sum(frame_lengths):
        raise ValueError("the video prompt must retain one slot for each feature")
    return ids


def greedy_video(model, prompt, features, pixels, chunk, limit, stops, check_host=None):
    """Prefill the model's causal video chunks and greedily decode with a new FP16 KV cache."""
    import mlx.core as mx

    if chunk < 1 or limit < 1 or not prompt:
        raise ValueError("prompt, prefill chunk and answer cap must be nonempty")
    if model.language_model.config.use_bidirectional_attention == "vision":
        raise ValueError("this chunked Gemma 4 control requires causal frame attention")
    video_id = model.config.video_token_id
    if prompt.count(video_id) != features.shape[1]:
        raise ValueError("prompt slots and cached visual features disagree")
    cache = model.language_model.make_cache()
    offset = 0
    for begin in range(0, len(prompt), chunk):
        if check_host is not None:
            check_host()
        tokens = prompt[begin:begin + chunk]
        n = tokens.count(video_id)
        kwargs = {}
        if n:
            kwargs = {"pixel_values_videos": pixels, "cached_video_features": features[:, offset:offset + n]}
            offset += n
        ids = mx.array([tokens])
        out = model(ids, cache=cache, mm_token_type_ids=(ids == video_id).astype(mx.int32) * 2,
                    logits_to_keep=1, **kwargs)
        mx.eval(out.logits, [c.state for c in cache])
    if any(t.dtype != mx.float16 for layer in cache for t in layer.state):
        raise ValueError("the Gemma 4 control requires FP16 keys and values")
    tokens = []
    for _ in range(limit):
        token = int(mx.argmax(out.logits[0, -1]).item())
        tokens.append(token)
        if token in stops or len(tokens) == limit:
            break
        if check_host is not None:
            check_host()
        out = model(mx.array([[token]]), cache=cache, logits_to_keep=1)
    return tokens


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--timeline-control", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--backend", choices=("cpu", "metal"), default="metal",
                     help="use CPU for a generated fixture or Metal for the hardware replay")
    cli.add_argument("--prefill-chunk", type=int, default=128)
    cli.add_argument("--wide-attention", choices=("mlx", "matmul"), default="mlx",
                     help="use explicit MLX matrix products for 512-wide heads on devices with a smaller threadgroup limit")
    args = cli.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import mlx.core as mx
    from mlx_vlm.models.gemma4.processing_gemma4 import Gemma4Processor
    from mlx_vlm.utils import load_model

    model_dir = real_path(args.model)
    home = real_path(Path.home())
    output = real_path(args.output_dir, exists=False)
    device = home.stat().st_dev
    if not output.is_relative_to(home) or output.parent.stat().st_dev != device:
        cli.error("write the reference receipt on the internal SSD")
    if args.backend == "metal" and not mx.metal.is_available():
        cli.error("the Gemma 4 hardware control requires Metal")
    admission()
    files = {}
    for asset in sorted(model_dir.iterdir()):
        if asset.suffix in (".safetensors", ".json", ".jinja"):
            _validate_snapshot_file(asset, home, device)
            files[asset.name] = digest(asset)
    config = json.loads((model_dir / "config.json").read_text())
    if (config.get("model_type") != "gemma4" or config["text_config"].get("use_bidirectional_attention") == "vision"
            or args.prefill_chunk <= 0):
        cli.error("select a causal Gemma 4 checkpoint and a positive prefill chunk")
    control = real_path(args.timeline_control)
    reference = json.loads(control.read_text())
    workload = reference["workload"]
    if workload["id"] != "video-timestamp-grounding":
        cli.error("expected the video timestamp workload")
    frames, expected, indices = replay_frames(workload)
    previous = [r["timestamp_score"]["expected_seconds"] for r in reference["repetitions"][0]["turns"]]
    if list(expected) != previous:
        cli.error("the source timeline has different expected event times")
    output.mkdir(exist_ok=False)
    write_json(output / "manifest.json", {
        "evidence_kind": "video answer correctness on a physical Mac", "hardware": system_info(), "backend": args.backend,
        "model_sha256": files, "timeline_sha256": digest(control), "runner_sha256": digest(Path(__file__)),
        "mlx": version("mlx"), "mlx_vlm": version("mlx-vlm"), "transformers": version("transformers"),
        "rgb_sha256": workload["rgb_sha256"], "source_frame_indices": indices, "fps": workload["fps"],
        "prefill_chunk": args.prefill_chunk, "dtype": "FP16 activations and KV with checkpoint weight quantization",
        "wide_attention": args.wide_attention,
        "warmups": 0, "repetitions": 1, "output_cap": workload["output_token_cap_per_turn"],
    })
    mx.set_default_device(mx.gpu if args.backend == "metal" else mx.cpu)
    mx.set_cache_limit(128 * 1024**2)
    model = load_model(model_dir, lazy=True)
    model.set_dtype(mx.float16)
    processor = Gemma4Processor.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    stops = json.loads((model_dir / "generation_config.json").read_text())["eos_token_id"]
    stops = {stops} if isinstance(stops, int) else set(stops)
    features, lengths, pixels = video_features(model, processor, frames, admission)
    history = None
    for turn, onset in enumerate(expected, 1):
        admission()
        prompt = video_prompt(processor, indices, workload["fps"], lengths, history)
        write_json(output / f"turn-{turn}.prompt.json", prompt)
        with attention_backend(args.wide_attention):
            tokens = greedy_video(model, prompt, features, pixels, args.prefill_chunk,
                                  workload["output_token_cap_per_turn"], stops, admission)
        content = tokens[:-1] if tokens[-1] in stops else tokens
        answer = processor.tokenizer.decode(content, skip_special_tokens=True)
        write_json(output / f"turn-{turn}.score.json", {
            "turn": turn, "history": history, "response": answer, "tokens": tokens, "prompt_tokens": len(prompt),
            "prompt_sha256": sha256_bytes(json.dumps(prompt).encode()), "visual_tokens": sum(lengths),
            "score": score_timestamp(answer, onset),
        })
        history = answer


if __name__ == "__main__":
    main()
