"""Correctness fixtures for the TurboQuant oracle and native paged cache."""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess

import numpy as np
import pytest

from lokahi.oracles.turboquant import (
    PagedKvReference, TurboQuantOracle, encode_channel_key_page, key_scales_from_norm_gains, lloyd_max_codebook,
)


@pytest.mark.parametrize(("bits", "expected"), [
    (3, "36ef981bb36facc58122db2317dfe64ba4fa407ac111a383d6a40f6a62ad70b1"),
    (4, "eab6a0099b842a1ba4e43fb434296b5d6d9e367880098743a48dedc5444f730e"),
])
def test_channel_key_indices_match_unpacked_native_page(bits, expected):
    # The native pager published this first cold block after a four-token sink.
    t = np.arange(4, 68)[:, None]
    d = np.arange(64)
    keys = np.where(d == 0, -42, (31*d*d + 17*t + 7*d*t) % 539 - 267) / 64
    page = encode_channel_key_page(keys, bits, seed=31, head=0, start=4)
    assert hashlib.sha256(page.indices.tobytes()).hexdigest() == expected


@pytest.mark.parametrize(("bits", "maximum", "seed", "random53", "expected"), [
    (3, 3, 0x97461671E87040AC, 3002399751580331, 2),
    (4, 7, 0x3B6A293723D25DEF, 1286742750677284, 3),
])
def test_channel_rounding_at_a_53_bit_boundary(bits, maximum, seed, random53, expected):
    # These seeds place the draw for token 5, coordinate 0 next to a rational
    # threshold. Double-precision rounding used to flip the decision in each direction.
    page = np.zeros((64, 64), dtype=np.float16)
    page[1, 0], page[2, 0] = 1, maximum
    base, remainder = divmod((1 << bits) - 1, maximum)
    assert base + (random53 * maximum < remainder << 53) == expected
    encoded = encode_channel_key_page(page, bits, seed=seed, head=0, start=4)
    assert encoded.indices[1, 0] == expected


@pytest.mark.parametrize("bits", [3, 4])
def test_channel_key_rounding_uses_logical_position_and_preserves_constant_channels(bits):
    keys = np.random.default_rng(87).normal(size=(64, 128)).astype(np.float16)
    keys[:, 0] = -1.5
    kwargs = dict(seed=2**69 + 13, head=1, start=68)
    page = encode_channel_key_page(keys, bits, **kwargs)
    np.testing.assert_array_equal(page.indices, encode_channel_key_page(keys.copy(), bits, **kwargs).indices)
    for change in (dict(start=4), dict(head=0), dict(seed=17)):
        other = encode_channel_key_page(keys, bits, **(kwargs | change))
        assert np.any(other.indices != page.indices)
    result = page.decode()
    np.testing.assert_array_equal(result[:, 0], keys[:, 0])
    np.testing.assert_allclose(result.min(axis=0), keys.min(axis=0), atol=1e-12)
    np.testing.assert_allclose(result.max(axis=0), keys.max(axis=0), atol=1e-12)
    step = (keys.max(axis=0).astype(float) - keys.min(axis=0)) / (2**bits - 1)
    assert np.all(abs(result - keys) <= step + 1e-12)


def test_channel_keys_use_the_packed_value_path_only_after_the_page_turns_cold():
    rng = np.random.default_rng(9127)
    q = rng.normal(size=(3, 4, 64))
    k, v = rng.normal(size=(2, 101, 2, 64)).astype(np.float16)
    pager = PagedKvReference(2, fp16_tail=32, channel_keys=True)
    got = pager.attention(q, k, v, layer=1, slot=2, query_start=98)
    seed = 2 * 0x9E3779B97F4A7C15
    values = TurboQuantOracle(64, 2, seed)
    for h in range(4):
        keys = k[:, h // 2].astype(float)
        vals = v[:, h // 2].astype(float)
        for i, position in enumerate((98, 99, 100)):
            if position == 100:
                keys[4:68] = encode_channel_key_page(keys[4:68], 3, seed=seed, head=h // 2, start=4).decode()
                vals[4:68] = values.decode_values(values.encode_values(vals[4:68]))
            scores = keys[:position + 1] @ q[i, h] / 8
            weights = np.exp(scores - scores.max())
            np.testing.assert_allclose(got[i, h], (weights / weights.sum()) @ vals[:position + 1], atol=1e-12)


def test_paged_reference_masks_cold_pages_and_keeps_one_sink_per_query_head():
    rng = np.random.default_rng(348)
    q = rng.normal(size=(204, 4, 64))
    k, v = rng.normal(size=(2, 204, 2, 64)).astype(np.float16)
    sinks = np.array([1., 3., 5., 7.])
    got = PagedKvReference(3, center_keys=True).attention(q, k, v, layer=0, slot=0, window=3, sinks=sinks)
    for row in (0, 1, 100, 203):
        visible = slice(max(0, row - 2), row + 1)
        for head, sink in enumerate(sinks):
            group = head // 2
            scores = np.append(k[visible, group] @ q[row, head] / 8, sink)
            weights = np.exp(scores - scores.max())
            expected = (weights[:-1] / weights.sum()) @ v[visible, group]
            np.testing.assert_allclose(got[row, head], expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("visible", [True, False])
def test_image_queries_keep_page_precision_until_the_block_finishes(visible):
    rng = np.random.default_rng(42)
    q = rng.normal(size=(171, 1, 64))
    k, v = rng.normal(size=(2, 171, 1, 64)).astype(np.float16).astype(np.float64)
    codec = TurboQuantOracle(64, 3, seed=0)
    # This block spans both the 100- and 164-token transitions. Its last
    # query can still read raw values even on layers with causal visibility.
    begin, end = 98, 168
    output = PagedKvReference(3, center_keys=True, fp16_tail=32).attention(
        q, k, v, layer=0, slot=0, image_blocks=[(begin, end)], bidirectional_images=visible,
        scale=0.75, softcap=2.0,
    )
    for t in (begin - 1, begin, 100, 164, end - 1, end, end + 1):
        hi = end if visible and begin <= t < end else t + 1
        scores = k[:hi, 0] @ q[t, 0]
        values = v[:hi, 0].copy()
        if t >= end:
            for page in (slice(4, 68), slice(68, 132)):
                mean, codes = codec.encode_centered_page(k[page, 0])
                scores[page] = codec.score_centered_page(q[t, 0], mean, codes)
                values[page] = codec.decode_values(codec.encode_values(v[page, 0]))
        scores = 2.0 * np.tanh(0.75 * scores / 2.0)
        weights = np.exp(scores - scores.max())
        np.testing.assert_allclose(output[t, 0], (weights / weights.sum()) @ values, atol=1e-6, rtol=0)


def fixture(width: int, position: int, salt: int) -> np.ndarray:
    i = np.arange(width, dtype=np.int64)
    codes = (17 * (position + 1) * (i + 3) + 29 * i**2 + 31 * salt + 7 * (position + 3) * salt) % 211
    return (codes - 105).astype(np.float64) / 64


def unpack_codes(data: bytes, width: int, bits: int) -> np.ndarray:
    value = int.from_bytes(data, "little")
    return np.array([(value >> (i * bits)) & ((1 << bits) - 1) for i in range(width)])


def dense_attention(scores: np.ndarray, values: np.ndarray) -> np.ndarray:
    logits = scores / np.sqrt(values.shape[-1])
    weights = np.exp(logits - logits.max())
    return (weights / weights.sum()) @ values


def test_oracle_rotation_and_lloyd_max():
    width = 64
    rows = np.random.default_rng(114).normal(size=(128, width))
    error = []
    for bits in (2, 3, 4):
        oracle = TurboQuantOracle(width, bits, seed=12)
        np.testing.assert_allclose(oracle.rotation @ oracle.rotation.T, np.eye(width), atol=1e-14)
        centers = lloyd_max_codebook(width, bits)
        np.testing.assert_array_equal(centers, -centers[::-1])
        assert np.all(np.diff(centers) > 0)
        restored = oracle.decode_values(oracle.encode_values(rows))
        error.append(np.mean((restored - rows) ** 2))
        assert not np.any(oracle.decode_values(oracle.encode_values(np.zeros((1, width)))))
        assert not np.any(oracle.score_keys(rows[0], oracle.encode_keys(np.zeros((1, width)))))
    assert error[2] < error[1] < error[0] < 0.15
    with pytest.raises(ValueError):
        TurboQuantOracle(63, 3, seed=0)
    with pytest.raises(ValueError):
        oracle.encode_values(np.full(width, np.nan))


@pytest.mark.parametrize(("key_bits", "value_bits"), [(3, 1), (3, 2), (4, 2)])
def test_independent_key_and_value_precision(key_bits, value_bits):
    import math

    rng = np.random.default_rng(851)
    keys, values = rng.normal(size=(2, 64, 128)).astype(np.float16)
    query = rng.normal(size=(3, 128))
    separate = TurboQuantOracle(128, key_bits, seed=21, value_bits=value_bits)
    symmetric = TurboQuantOracle(128, key_bits, seed=21)
    mean, codes = separate.encode_centered_page(keys)
    expected_mean, expected_keys = symmetric.encode_centered_page(keys)
    np.testing.assert_array_equal(mean, expected_mean)
    np.testing.assert_array_equal(codes.scalar.indices, expected_keys.scalar.indices)
    np.testing.assert_array_equal(codes.positive, expected_keys.positive)
    np.testing.assert_array_equal(separate.score_centered_page(query, mean, codes),
                                  symmetric.score_centered_page(query, mean, expected_keys))

    values = values.astype(np.float64)
    packed = separate.encode_values(values)
    if value_bits == 1:
        # The optimal two centroids for a sphere coordinate are +/- E|X|.
        center = math.exp(math.lgamma(64) - math.lgamma(64.5)) / math.sqrt(math.pi)
        np.testing.assert_allclose(separate.value_centers, [-center, center], atol=1e-13, rtol=0)
        rotated = values @ separate.rotation.T
        np.testing.assert_array_equal(packed.indices, rotated > 0)
        expected = (np.where(rotated > 0, center, -center) * packed.norms[:, None]) @ separate.rotation
        np.testing.assert_allclose(separate.decode_values(packed), expected, atol=1e-12, rtol=0)
    else:
        value_ref = TurboQuantOracle(128, value_bits, seed=21)
        np.testing.assert_array_equal(separate.decode_values(packed), value_ref.decode_values(value_ref.encode_values(values)))


def test_key_scales_from_effective_norm_gains():
    keys = np.array([2.**-12, -0.125, 0.5, -1, 2, 8, 2.**12, 0, 16])
    queries = np.ones_like(keys)
    queries[-1] = 0
    np.testing.assert_array_equal(key_scales_from_norm_gains(keys, queries),
                                  [0.125, 0.25, 1, 1, 1, 4, 8, 1, 1])
    np.testing.assert_array_equal(key_scales_from_norm_gains(16 * keys, queries),
                                  key_scales_from_norm_gains(keys, queries))
    np.testing.assert_array_equal(key_scales_from_norm_gains([0, 4], [2, 0]), [1, 1])
    for k, q in (([], []), ([1], [1, 2]), ([[1]], [[1]]), ([np.nan], [1])):
        with pytest.raises(ValueError):
            key_scales_from_norm_gains(k, q)


@pytest.mark.parametrize("unit", [True, False])
def test_key_scaling_with_original_page_mean(unit):
    width = 16
    scales = np.ones(width) if unit else np.exp2(np.arange(width) % 7 - 3)
    reference = TurboQuantOracle(width, 3, seed=17, value_bits=2)
    scaled = TurboQuantOracle(width, 3, seed=17, value_bits=2, key_scales=scales.copy())
    rng = np.random.default_rng(122)
    keys = (rng.normal(size=(64, width)) + 4).astype(np.float16)
    queries = rng.normal(size=(2, width))
    mean, codes = scaled.encode_centered_page(keys)
    np.testing.assert_array_equal(mean, keys.mean(axis=0, dtype=np.float32).astype(np.float16))
    manual = reference.encode_keys((keys.astype(np.float64) - mean) / scales)
    for lhs, rhs in ((codes.scalar.indices, manual.scalar.indices), (codes.scalar.norms, manual.scalar.norms),
                     (codes.positive, manual.positive), (codes.residual_norms, manual.residual_norms)):
        np.testing.assert_array_equal(lhs, rhs)
    expected = reference.score_keys(queries * scales, manual) + (queries @ mean)[:, None]
    np.testing.assert_array_equal(scaled.score_centered_page(queries, mean, codes), expected)
    np.testing.assert_array_equal(scaled.decode_values(scaled.encode_values(keys)),
                                  reference.decode_values(reference.encode_values(keys)))
    for invalid in (scales[:-1], scales * 0, scales * 0.75, scales * np.nan, np.full(width, 16)):
        with pytest.raises(ValueError):
            TurboQuantOracle(width, 3, seed=17, key_scales=invalid)


@pytest.mark.parametrize("interleaved", [False, True])
def test_rotary_pair_scales_commute_with_rotation(interleaved):
    key = np.array([0, 2, -16, 128, 0.125, 0, 2, 8, 0.5, 64, 1, 0], dtype=float)
    query = np.array([1, 0, 4, 0.125, 2, 0.5, -8, 4, 64, 2, 1, 0], dtype=float)
    first = np.arange(0, 8, 2) if interleaved else np.arange(4)
    second = first + (1 if interleaved else 4)
    expected = []
    for gains in (key, query):
        pooled = gains.copy()
        pooled[first] = pooled[second] = np.hypot(gains[first], gains[second]) / np.sqrt(2)
        expected.append(pooled)
    scales = key_scales_from_norm_gains(key, query, rotary_dim=8, interleaved=interleaved)
    np.testing.assert_array_equal(scales, key_scales_from_norm_gains(*expected))
    np.testing.assert_array_equal(scales[first], scales[second])
    assert np.unique(scales).size > 1
    angle = np.array([0.2, 1.0, 8.0, 130816.0])
    def rotate(row):
        y = row.copy()
        y[first] = row[first] * np.cos(angle) - row[second] * np.sin(angle)
        y[second] = row[second] * np.cos(angle) + row[first] * np.sin(angle)
        return y
    np.testing.assert_array_equal(rotate(key * scales), rotate(key) * scales)
    for bad in (-2, 3, 14, 2.5):
        with pytest.raises(ValueError, match="rotary_dim"):
            key_scales_from_norm_gains(key, query, rotary_dim=bad)


def qjl_trials(key, query, bits, mean):
    width = len(key)
    scores = []
    expected_variances = []
    for seed in range(512):
        oracle = TurboQuantOracle(width, bits, seed)
        packed = oracle.encode_keys((key - mean)[None, :])
        scores.append(oracle.score_keys(query, packed).item() + query @ mean)
        residual = key - mean - oracle.decode_values(packed.scalar)[0]
        # Each independent Gaussian projection contributes E[Y²] =
        # (pi / 2) ||r||² ||q||² after scaling the sign by sqrt(pi / 2).
        expected_variances.append((np.pi / 2 * (residual @ residual) * (query @ query)
                                   - (query @ residual) ** 2) / width)
    return np.asarray(scores), np.mean(expected_variances)


def check_qjl_moments(errors, expected):
    assert abs(np.mean(errors)) < 3.5 * np.sqrt(expected / len(errors))
    assert 0.80 < np.mean(np.square(errors)) / expected < 1.20


def test_qjl_key_dot_matches_gaussian_first_and_second_moments():
    key, query = fixture(64, 7, 1), fixture(64, 5, 3)
    scores, variance = qjl_trials(key, query, 2, np.zeros_like(key))
    check_qjl_moments(scores - query @ key, variance)


def test_orthogonal_sketch_is_normalized_for_finite_width():
    # For r of unit length, the sign estimate's squared norm is constant
    # and E[<estimate,r>] is one. Test a transverse direction as well.
    width = 64
    rng = np.random.default_rng(1405)
    residual, transverse = rng.normal(size=(2, width))
    residual /= np.linalg.norm(residual)
    transverse -= (transverse @ residual) * residual
    transverse /= np.linalg.norm(transverse)
    errors = []
    for seed in range(512):
        oracle = TurboQuantOracle(width, 2, seed, orthogonal_sketch=True)
        p = oracle.projection
        estimate = (np.where(p @ residual >= 0, 1., -1.) @ p) * (np.sqrt(np.pi / 2) / width)
        errors.append([estimate @ residual - 1, estimate @ transverse, np.linalg.norm(estimate - residual)**2])
    errors = np.asarray(errors)
    sphere_mean_abs = np.exp(math.lgamma(width / 2) - math.lgamma((width + 1) / 2)) / np.sqrt(np.pi)
    expected = [0, 0, 1 / (width * sphere_mean_abs**2) - 1]
    assert np.all(abs(errors.mean(axis=0) - expected) < 4 * errors.std(axis=0, ddof=1) / np.sqrt(len(errors)))


def test_native_cold_page_key_dot_matches_seeded_oracle_and_moments(native_cli):
    exe = native_cli.with_name("lokahi_kv_paged_tests")
    cases = json.loads(subprocess.check_output([str(exe), "--key-dot-trials"], text=True))
    assert [(row["bits"], row["centered"]) for row in cases] == [(2, False), (2, True), (3, False), (3, True)]
    query = fixture(64, 5, 3)
    for row in cases:
        page = np.stack([fixture(64, pos, 1) for pos in range(4, 68)])
        if row["centered"]:
            page = (page + 4 * query).astype(np.float16).astype(np.float64)
            mean = page.mean(axis=0, dtype=np.float32).astype(np.float16).astype(np.float64)
        else:
            mean = np.zeros_like(query)
        key = page[3]  # Absolute position 7, in the first compressed page.
        scores, variance = qjl_trials(key, query, row["bits"], mean)
        actual = np.asarray(row["scores"])
        np.testing.assert_allclose(actual, scores, atol=3e-5, rtol=0)
        check_qjl_moments(actual - query @ key, variance)


def test_four_live_radix_lanes_match_independent_attention(native_cli):
    exe = native_cli.with_name("lokahi_kv_paged_tests")
    rows = json.loads(subprocess.check_output([exe, "--four-lane-fixture"], text=True))
    assert [r["bits"] for r in rows] == [0, 2, 3]
    for row in rows:
        assert row["unique_sealed_bytes"] < row["sum_sealed_bytes"]
        oracle = PagedKvReference(row["bits"], fp16_tail=64, center_keys=bool(row["bits"]))
        outputs = []
        for i, (lane, count) in enumerate(zip(row["lanes"], (3, 62, 66, 132), strict=True)):
            positions = [*range(201), *range(600 + 311 * i, 600 + 311 * i + count)]
            assert lane["length"] == len(positions)
            keys, values = (np.stack([fixture(64, p, salt) for p in positions])[:, None, :] for salt in (1, 2))
            query = fixture(64, 17 + i, 3).reshape(1, 1, 64)
            expected = oracle.attention(query, keys, values, layer=0, slot=0, query_start=len(positions) - 1)
            np.testing.assert_allclose(lane["attention"], expected[0, 0], atol=2e-7, rtol=0)
            outputs.append(lane["attention"])
        assert len({tuple(a) for a in outputs}) == 4


def test_native_codec_and_mixed_pages_match_numpy(native_cli):
    raw = subprocess.check_output([str(native_cli.with_name("lokahi_kv_paged_tests")), "--fixture"], text=True)
    result = json.loads(raw)
    assert len(result["rows"]) == 12
    for row in result["rows"]:
        width, bits = row["width"], row["bits"]
        centroids_end = 4 + width * bits // 8
        oracle = TurboQuantOracle(width, bits, seed=19)
        query = fixture(width, 5, 3)
        key = oracle.encode_keys(fixture(width, 7, 1)[None, :])
        value = oracle.encode_values(fixture(width, 9, 2)[None, :])
        packed_key, packed_value = bytes.fromhex(row["key"]), bytes.fromhex(row["value"])
        assert len(packed_value) == centroids_end
        assert len(packed_key) == centroids_end + 4 + width // 8
        np.testing.assert_array_equal(unpack_codes(packed_key[4:centroids_end], width, bits), key.scalar.indices[0])
        np.testing.assert_array_equal(unpack_codes(packed_value[4:], width, bits), value.indices[0])
        np.testing.assert_array_equal(unpack_codes(packed_key[centroids_end + 4:], width, 1), key.positive[0])
        assert struct.unpack_from("<f", packed_key, 0)[0] == np.float32(key.scalar.norms[0])
        assert struct.unpack_from("<f", packed_value, 0)[0] == np.float32(value.norms[0])
        np.testing.assert_allclose(struct.unpack_from("<f", packed_key, centroids_end)[0],
                                   key.residual_norms[0], rtol=2e-7)
        np.testing.assert_allclose(row["dot"], oracle.score_keys(query, key).item(), atol=2e-6)
        np.testing.assert_allclose(row["decoded"], oracle.decode_values(value)[0], atol=2e-7)

    width = 64
    keys = np.stack([fixture(width, pos, 1) for pos in range(151)])
    values = np.stack([fixture(width, pos, 2) for pos in range(151)])
    query = fixture(width, 5, 3)
    scores = keys @ query
    reference = dense_attention(scores[1:], values[1:])
    np.testing.assert_allclose(result["fp16"], reference, atol=2e-7)

    # Four FP16 sink positions, one compressed 64-token block, then exact
    # FP16 hot/partial/staged rows. The visible range starts at position 1.
    oracle = TurboQuantOracle(width, 3, seed=19)
    cold = slice(4, 68)
    packed_keys = oracle.encode_keys(keys[cold])
    packed_values = oracle.encode_values(values[cold])
    scores[cold] = oracle.score_keys(query, packed_keys)
    values[cold] = oracle.decode_values(packed_values)
    np.testing.assert_allclose(oracle.attention(query, packed_keys, packed_values),
                               dense_attention(scores[cold], values[cold]), atol=1e-14)
    mixed = dense_attention(scores[1:], values[1:])
    np.testing.assert_allclose(result["mixed"], mixed, atol=2e-7)
    assert np.linalg.norm(mixed - reference) / np.linalg.norm(reference) < 0.45

    aliased_values = keys.copy()
    aliased_values[cold] = oracle.decode_values(packed_keys.scalar)
    np.testing.assert_allclose(result["aliased"], dense_attention(scores[1:], aliased_values[1:]), atol=2e-7)


@pytest.mark.skipif("metal" not in os.environ.get("LOKAHI_TEST_BACKENDS", "").split(","),
                    reason="Metal backend required")
def test_metal_paged_attention_matches_cpu_and_numpy(native_cli):
    packed = native_cli.with_name("lokahi_kv_paged_metal_tests")
    metal = json.loads(subprocess.check_output([str(packed), "--attention-fixture"], text=True))
    cpu_exe = native_cli.with_name("lokahi_kv_paged_tests")
    cpu = json.loads(subprocess.check_output([str(cpu_exe), "--fixture"], text=True))
    native_attention = {(row["width"], row["bits"]): row["attention"] for row in cpu["mixed_cases"]}
    native_attention[64, 0] = cpu["fp16"]
    native_codes = {(row["width"], row["bits"]): row for row in cpu["rows"]}
    assert len(metal) == 9
    for row in metal:
        width, bits = row["width"], row["bits"]
        keys = np.stack([fixture(width, pos, 1) for pos in range(151)])
        values = np.stack([fixture(width, pos, 2) for pos in range(151)])
        query = fixture(width, 5, 3)
        scores = keys @ query
        if bits:
            oracle = TurboQuantOracle(width, bits, seed=19)
            value_bytes = 4 + width * bits // 8
            metal_key, metal_value = bytes.fromhex(row["key"]), bytes.fromhex(row["value"])
            reference_row = native_codes[width, bits]
            cpu_key = bytes.fromhex(reference_row["key"])
            cpu_value = bytes.fromhex(reference_row["value"])
            assert metal_key[4:value_bytes] == cpu_key[4:value_bytes]
            assert metal_value[4:] == cpu_value[4:]
            assert metal_key[value_bytes + 4:] == cpu_key[value_bytes + 4:]
            for gpu, native, offset in ((metal_key, cpu_key, 0), (metal_value, cpu_value, 0),
                                        (metal_key, cpu_key, value_bytes)):
                np.testing.assert_allclose(struct.unpack_from("<f", gpu, offset),
                                           struct.unpack_from("<f", native, offset), rtol=1e-6)
            cold = slice(4, 68)
            scores[cold] = oracle.score_keys(query, oracle.encode_keys(keys[cold]))
            values[cold] = oracle.decode_values(oracle.encode_values(values[cold]))
        expected = dense_attention(scores[1:], values[1:])
        np.testing.assert_allclose(row["attention"], expected, atol=3e-6, rtol=0)
        np.testing.assert_allclose(row["attention"], native_attention[width, bits], atol=3e-6, rtol=0)


@pytest.mark.parametrize("backend", ["cpu", "metal"])
@pytest.mark.parametrize("orthogonal", [False, True])
def test_centered_page_attention(native_cli, backend, orthogonal):
    if backend == "metal" and "metal" not in os.environ.get("LOKAHI_TEST_BACKENDS", "").split(","):
        pytest.skip("Metal backend required")
    exe = native_cli.with_name("lokahi_kv_paged" + ("_metal" if backend == "metal" else "") + "_tests")
    flag = "--orthogonal-fixture" if orthogonal else "--centered-fixture"
    data = json.loads(subprocess.check_output([str(exe), flag], text=True))
    cases = data if backend == "metal" else data["mixed_cases"]
    packed_shapes = sorted((case["width"], case["bits"]) for case in cases if case["bits"])
    assert packed_shapes == [(width, bits) for width in (64, 128, 256, 512) for bits in (2, 3, 4)]
    for row in cases:
        width, bits = row["width"], row["bits"]
        if not bits:
            continue
        q = fixture(width, 5, 3)
        keys = np.stack([fixture(width, pos, 1) for pos in range(151)])
        values = np.stack([fixture(width, pos, 2) for pos in range(151)])
        oracle = TurboQuantOracle(width, bits, seed=19, orthogonal_sketch=orthogonal)
        cold = slice(4, 68)
        mean, residual = oracle.encode_centered_page(keys[cold])
        scores = keys @ q
        scores[cold] = oracle.score_centered_page(q, mean, residual)
        values[cold] = oracle.decode_values(oracle.encode_values(values[cold]))
        expected = dense_attention(scores[1:], values[1:])
        np.testing.assert_allclose(row["attention"], expected, atol=3e-6, rtol=0)
        np.testing.assert_array_equal(np.frombuffer(bytes.fromhex(row["mean"]), dtype="<f2"), mean)
        key = bytes.fromhex(row["key"])  # Position 7 is row 3 of the first cold page.
        value_bytes = 4 + width * bits // 8
        np.testing.assert_array_equal(unpack_codes(key[4:value_bytes], width, bits), residual.scalar.indices[3])
        np.testing.assert_array_equal(unpack_codes(key[value_bytes + 4:], width, 1), residual.positive[3])
        np.testing.assert_allclose(struct.unpack_from("<f", key)[0], residual.scalar.norms[3], rtol=1e-6)
        np.testing.assert_allclose(struct.unpack_from("<f", key, value_bytes)[0], residual.residual_norms[3], rtol=1e-6)
        if backend == "cpu" and width == 64 and bits == 3:
            original_values = keys.copy()
            original_values[cold] = oracle.decode_values(oracle.encode_values(keys[cold]))
            np.testing.assert_allclose(data["aliased"], dense_attention(scores[1:], original_values[1:]), atol=3e-6)


@pytest.mark.parametrize("bits,orthogonal", [(0, False), (2, False), (3, True)])
@pytest.mark.parametrize("bidirectional,window", [(True, None), (False, 79)])
def test_selected_query_rows_match_full_paged_attention(bits, orthogonal, bidirectional, window):
    rng = np.random.default_rng(836)
    q = rng.normal(size=(270, 4, 64))
    k, v = rng.normal(size=(2, 270, 2, 64))
    ref = PagedKvReference(bits, center_keys=bool(bits), fp16_tail=32, orthogonal_sketch=orthogonal)
    opts = dict(layer=1, slot=2, image_blocks=[(97, 104), (160, 171)], window=window,
                sinks=np.arange(4.), softcap=7., scale=0.175, bidirectional_images=bidirectional)
    full = ref.attention(q, k, v, **opts)
    for start, stop in [(0, 2), (96, 106), (100, 101), (163, 172), (268, 270)]:
        got = ref.attention(q[start:stop], k, v, query_start=start, **opts)
        np.testing.assert_allclose(got, full[start:stop], rtol=1e-6, atol=1e-7)
    wrong_offset = ref.attention(q[-1:], k, v, query_start=0, **opts)
    assert not np.allclose(wrong_offset, full[-1:])


@pytest.mark.parametrize("start", [None, -1, 3, 0.5, True])
def test_partial_query_range_must_be_explicit_and_valid(start):
    rows = np.zeros((4, 1, 64))
    ref = PagedKvReference(0)
    with pytest.raises(ValueError):
        ref.attention(rows[:2], rows, rows, layer=0, slot=0, query_start=start)
    with pytest.raises(ValueError):
        ref.attention(rows[:0], rows, rows, layer=0, slot=0, query_start=0)
