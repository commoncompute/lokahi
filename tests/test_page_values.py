import hashlib

import numpy as np
import pytest

from lokahi.oracles.page_values import encode_value_page
from lokahi.oracles.turboquant import TurboQuantOracle


@pytest.mark.parametrize(("bits", "native_sha256"), [
    (2, "21246166ebee3b8b2ec3847ec4ce34600fee0bfde59df98427e4eded04f7399c"),
    (3, "98a58c42c9662c43e611fbebd28a5edd541e685cdaed7b47e778f3cdda10e5da"),
])
def test_value_correction_matches_native_page_and_softmax_weighting(bits, native_sha256):
    width = 512
    codec = TurboQuantOracle(width, bits, seed=31)
    # Physical head 1's values, starting after the four pinned sink tokens.
    coordinate = np.arange(3 * width, 4 * width)
    position = np.arange(4, 68)[:, None]
    values = np.where(coordinate % width == 0, -42,
                      (31 * coordinate**2 + 17 * position + 7 * coordinate * position) % 539 - 267) / 64
    page = encode_value_page(codec, values)
    raw = codec.decode_values(page.codes)
    assert hashlib.sha256(page.mean_error.astype("<f2").tobytes()).hexdigest() == native_sha256
    assert np.linalg.norm((values - page.decode(codec)).mean(0)) < 0.001 * np.linalg.norm((values - raw).mean(0))

    weights = np.exp(np.linspace(-3, 1, 64))
    weights /= 2 * weights.sum()  # This page carries half of the attention mass.
    np.testing.assert_allclose(weights @ page.decode(codec),
                               weights @ raw + weights.sum() * page.mean_error.astype(float), atol=1e-12)


def test_value_page_requires_64_finite_fp16_rows():
    codec = TurboQuantOracle(64, 2, seed=1)
    for invalid in (np.zeros((63, 64)), np.zeros((64, 32)), np.full((64, 64), 1e7)):
        with pytest.raises(ValueError, match="full page"):
            encode_value_page(codec, invalid)
    zeros = encode_value_page(codec, np.zeros((64, 64)))
    assert not zeros.mean_error.any()
    assert not zeros.decode(codec).any()


@pytest.mark.parametrize("bits", [2, 3])
def test_value_correction_preserves_zero_rows_and_the_page_mean(bits):
    codec = TurboQuantOracle(128, bits, seed=49)
    values = np.random.default_rng(440).normal(size=(64, 128)).astype("f2")
    values[3::4] = 0
    values[0] = 0
    page = encode_value_page(codec, values)
    active = page.codes.norms != 0
    raw = codec.decode_values(page.codes)
    residual = values.astype(float) - raw
    assert active.sum() == 47
    np.testing.assert_array_equal(page.mean_error, residual[active].mean(0).astype("f2"))
    np.testing.assert_array_equal(page.decode(codec)[~active], values[~active])
    weights = np.exp(np.linspace(-5, 2, 64))
    weights /= weights.sum()
    np.testing.assert_allclose(weights @ page.decode(codec),
                               weights @ raw + weights[active].sum() * page.mean_error.astype(float), atol=1e-12)
