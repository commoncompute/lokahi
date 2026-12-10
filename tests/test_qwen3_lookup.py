"""Generated answer-sensitive retrieval on sealed pages of a Qwen3 decoder."""
import json
import os
import subprocess

import numpy as np
import pytest

from lokahi.fixtures.qwen3_lookup import distractor_lookup_cases, lookup_cases, write_qwen3_lookup
from lokahi.oracles import PagedKvReference
from lokahi.oracles.llama import LlamaFamilyReference, _rope
from lokahi.oracles.turboquant import TurboQuantOracle, encode_channel_key_page


def final_lookup_logits(model, tokens, records, bits, *, channel_keys=False):
    """Evaluate both record pages. Every omitted key and value is zero in this fixture."""
    starts = [4 + 64 * ((position - 4) // 64) for position in records]
    positions = np.concatenate([np.arange(start, start + 64) for start in starts])
    page_ids = np.array([tokens[i] for i in positions])
    embedding = model.w["model.embed_tokens"]
    prefix = "model.layers.0.self_attn."

    def inputs(ids):
        return model._norm("model.layers.0.input_layernorm", embedding[ids])

    def rotated(name, ids, pos):
        vector = model._project(prefix + name + "_proj", inputs(ids))
        normed = model._norm(prefix + name + "_norm", vector)
        return _rope(normed[:, None, :], np.asarray(pos), model.config.inv_freq())[:, 0, :].astype(np.float64)

    other_ids = [4, tokens[-1]]
    assert not np.any(rotated("k", other_ids, [0, len(tokens) - 1]))
    assert not np.any(model._project(prefix + "v_proj", inputs(other_ids)))
    query = rotated("q", [tokens[-1]], [len(tokens) - 1])
    keys = rotated("k", page_ids, positions)
    values = model._project(prefix + "v_proj", inputs(page_ids))
    if bits:
        codec = TurboQuantOracle(64, bits, seed=0)
        scores = []
        for start, page in zip(starts, np.split(keys.astype(np.float16), 2)):
            if channel_keys:
                packed = encode_channel_key_page(page, bits + 1, seed=0, head=0, start=start)
                scores.extend((query @ packed.decode().T)[0])
            else:
                mean, codes = codec.encode_centered_page(page)
                scores.extend(codec.score_centered_page(query, mean, codes)[0])
        values = codec.decode_values(codec.encode_values(values.astype(np.float16).astype(np.float64)))
    else:
        scores = (query @ keys.T)[0]
    scores = np.asarray(scores) / np.sqrt(keys.shape[1])
    peak = max(0, scores.max())
    weights = np.exp(scores - peak)
    # The omitted tokens each add exp(0) before softmax stabilization.
    denominator = weights.sum() + (len(tokens) - len(positions)) * np.exp(-peak)
    value = ((weights @ values) / denominator).astype(np.float32)
    hidden = embedding[tokens[-1]] + model._project(prefix + "o_proj", value)
    hidden += model._mlp(0, model._norm("model.layers.0.post_attention_layernorm", hidden))
    return model._norm("model.norm", hidden) @ model.w["lm_head"].T


def dense_lookup_logits(model, tokens, cache):
    """Evaluate the last query over every KV row of the one-layer fixture."""
    embedding = model.w["model.embed_tokens"]
    inputs = model._norm("model.layers.0.input_layernorm", embedding)
    attn = "model.layers.0.self_attn."
    positions = np.arange(len(tokens))

    def rotate(name, ids, pos):
        vectors = model._project(attn + name + "_proj", inputs)
        vectors = model._norm(attn + name + "_norm", vectors)
        return _rope(vectors[ids, None, :], pos, model.config.inv_freq())

    query = rotate("q", tokens[-1:], positions[-1:])
    keys = rotate("k", tokens, positions)
    values = model._project(attn + "v_proj", inputs)[tokens, None, :]
    out = cache.attention(query, keys, values, layer=0, slot=0, query_start=len(tokens) - 1)
    hidden = embedding[tokens[-1]] + model._project(attn + "o_proj", out[0, 0])
    hidden += model._mlp(0, model._norm("model.layers.0.post_attention_layernorm", hidden))
    return model._norm("model.norm", hidden) @ model.w["lm_head"].T


def test_distractor_pages_match_full_decoder(tmp_path, native_cli):
    model = write_qwen3_lookup(tmp_path / "model")
    reference = LlamaFamilyReference.load(model)
    cases = list(distractor_lookup_cases(536))
    for name, tokens, expected, target in cases:
        baseline = cases[0 if name.startswith("a-") else 3][1]
        assert np.array_equal(tokens[:target], baseline[:target])
        assert np.array_equal(tokens[target + 1:], baseline[target + 1:])
        for bits, mode in [(0, "paged-f16"), (2, "tq2_5"), (3, "tq3_5")]:
            cache = PagedKvReference(bits, channel_keys=bool(bits), correct_page_values=bool(bits))
            gold = dense_lookup_logits(reference, tokens, cache)
            full = reference.logits(tokens, paged_kv=cache)[-1]
            np.testing.assert_allclose(gold, full, atol=2e-5)
            assert gold.argmax() == expected
            args = [native_cli, "generate", "--model", model, "--backend", "cpu", "--threads", "1",
                    "--kv-cache", mode, "--tokens", ",".join(map(str, tokens)), "--max-new", "1",
                    "--max-context", str(len(tokens) + 1), "--first-token-probes", "11,12,13"]
            if bits:
                args += ["--kv-page-layout", "channel-keys-corrected-values"]
            raw = json.loads(subprocess.check_output(args, text=True))
            assert raw["tokens"] == [expected]
            if bits:
                first, end = raw["last_prefill_packed_token_range"]
                assert first <= target < end and raw["paged_kv_memory"]["resident_value_correction_bytes"] > 0
            for probe in raw["first_token_scores"]:
                assert abs(probe["logit_gap_to_best"] - (gold[expected] - gold[probe["id"]])) < 0.08


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=pytest.mark.skipif(
    "metal" not in os.environ.get("LOKAHI_TEST_BACKENDS", "").split(","), reason="Metal backend required"))])
def test_absent_address_in_pages_of_opposing_values(native_cli, tmp_path, backend):
    model = write_qwen3_lookup(tmp_path / "model")
    ref = LlamaFamilyReference.load(model)
    # Three of every four positions carry a BLUE payload for the other address.
    # Including the exactly-zero rows in the page correction used to answer BLUE.
    tokens = np.where((np.arange(536) - 4) % 4 == 0, 4, 8)
    tokens[323], tokens[-1] = 4, 9
    for bits in (2, 3):
        gold = dense_lookup_logits(ref, tokens, PagedKvReference(bits, channel_keys=True, correct_page_values=True))
        result = json.loads(subprocess.check_output([
            native_cli, "generate", "--model", model, "--backend", backend, "--kv-cache", f"tq{bits}_5",
            "--kv-page-layout", "channel-keys-corrected-values", "--tokens", ",".join(map(str, tokens)),
            "--max-context", "537", "--max-new", "1", "--first-token-probes", "11,12,13",
        ], text=True))
        assert gold.argmax() == 13 and result["tokens"] == [13]
        for probe in result["first_token_scores"]:
            assert abs(probe["logit_gap_to_best"] - (gold[13] - gold[probe["id"]])) < 0.08


@pytest.mark.parametrize("length", [536, 32_768, 131_072])
def test_cold_page_lookup_answers(tmp_path, native_cli, length):
    model = write_qwen3_lookup(tmp_path / "model")
    reference = LlamaFamilyReference.load(model)
    prompt = tmp_path / "tokens"
    for name, tokens, answer, (left, right) in lookup_cases(length):
        prompt.write_text(" ".join(map(str, tokens)))
        for mode, bits in (("f16", 0), ("tq2_5", 2), ("tq3_5", 3)):
            args = [native_cli, "generate", "--backend", "cpu", "--model", model, "--kv-cache", mode,
                    "--tokens-file", prompt, "--max-context", str(length + 1), "--max-new", "1", "--threads", "1",
                    "--first-token-probes", "11,12,13"]
            if bits:
                args.append("--kv-center-keys")
            raw = json.loads(subprocess.check_output(args, text=True))
            if bits:
                start, end = raw["last_prefill_packed_token_range"]
                assert start <= left < right < end
            assert raw["tokens"] == [answer], (name, mode)
            logits = final_lookup_logits(reference, tokens, (left, right), bits)
            if length == 536:
                cache = PagedKvReference(bits, center_keys=True) if bits else None
                np.testing.assert_allclose(logits, reference.logits(tokens, paged_kv=cache)[-1], atol=2e-5)
                if bits:
                    channel = final_lookup_logits(reference, tokens, (left, right), bits, channel_keys=True)
                    cache = PagedKvReference(bits, channel_keys=True)
                    np.testing.assert_allclose(channel, reference.logits(tokens, paged_kv=cache)[-1], atol=2e-5)
            assert int(logits.argmax()) == answer, (name, mode)
            for score in raw["first_token_scores"]:
                gap = float(logits[answer] - logits[score["id"]])
                assert abs(score["logit_gap_to_best"] - gap) < 0.08, (name, mode)
