"""NumPy oracle for Lōkahi's structured-rotation TurboQuant codec.

The MSE stage uses the sphere-coordinate Beta law and Lloyd–Max codebooks.
The rotation is a seeded signed Walsh–Hadamard transform, rather than the
paper's Haar rotation. The independent Gaussian QJL sketch corrects key dot
products. Values use the MSE reconstruction alone. See arXiv:2504.19874.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .page_values import encode_value_page


_MASK = (1 << 64) - 1
_QJL_DOMAIN = 0xD1B54A32D192ED03


def _splitmix(seed: int, count: int) -> np.ndarray:
    state = seed & _MASK
    words = []
    for _ in range(count):
        state = (state + 0x9E3779B97F4A7C15) & _MASK
        word = state
        word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & _MASK
        words.append(word ^ (word >> 31))
    return np.array(words, dtype=np.uint64)


@lru_cache(maxsize=24)
def lloyd_max_codebook(width: int, bits: int) -> np.ndarray:
    """Find centroids for X with density proportional to (1 - X²)^((d-3)/2)."""
    if width < 2 or bits not in (1, 2, 3, 4):
        raise ValueError("Lloyd–Max requires dimension >= 2 and 1 to 4 bits")
    nodes, weights = np.polynomial.legendre.leggauss(64)
    count = 1 << bits
    centers = np.linspace(-1, 1, count + 2)[1:-1] / np.sqrt(width / 3)
    for _ in range(4096):
        boundaries = np.r_[-1.0, (centers[:-1] + centers[1:]) / 2, 1.0]
        # x = sin(theta) avoids an endpoint singularity for dimension two.
        left, right = np.arcsin(boundaries[:-1]), np.arcsin(boundaries[1:])
        angles = (left + right)[:, None] / 2 + (right - left)[:, None] * nodes / 2
        measure = weights * np.cos(angles) ** (width - 2)
        updated = (measure * np.sin(angles)).sum(axis=1) / measure.sum(axis=1)
        updated = (updated - updated[::-1]) / 2  # Enforce the analytic symmetry.
        if np.max(np.abs(updated - centers)) < 1e-13:
            updated.setflags(write=False)
            return updated
        centers = updated
    raise RuntimeError("Lloyd–Max codebook did not converge")


@dataclass(frozen=True)
class ScalarCodes:
    indices: np.ndarray
    norms: np.ndarray


@dataclass(frozen=True)
class KeyCodes:
    scalar: ScalarCodes
    positive: np.ndarray
    residual_norms: np.ndarray


@dataclass(frozen=True)
class ChannelKeyPage:
    """Experimental uniform key codes with one pair of FP16 bounds per channel."""

    minimum: np.ndarray
    maximum: np.ndarray
    indices: np.ndarray
    bits: int

    def decode(self) -> np.ndarray:
        lower = self.minimum.astype(np.float64)
        step = (self.maximum.astype(np.float64) - lower) / ((1 << self.bits) - 1)
        return lower + self.indices * step


def encode_channel_key_page(keys: np.ndarray, bits: int, *, seed: int, head: int, start: int) -> ChannelKeyPage:
    """Stochastically round each FP16 key coordinate using its absolute token position."""
    keys = np.asarray(keys, dtype=np.float16)
    if keys.ndim != 2 or keys.shape[0] != 64 or not keys.shape[1] or not np.isfinite(keys).all():
        raise ValueError("expected a finite 64-row FP16 key page")
    if bits not in (3, 4) or min(head, start) < 0:
        raise ValueError("expected 3 or 4 key bits and nonnegative head and position")
    lower, upper = keys.min(axis=0), keys.max(axis=0)
    limit = (1 << bits) - 1
    # Express the fraction in units of the smallest FP16 subnormal.
    span = np.ldexp(upper.astype(np.float64) - lower, 24).astype(np.uint64)
    span = np.maximum(span, np.uint64(1))
    delta = np.ldexp(keys.astype(np.float64) - lower, 24).astype(np.uint64)
    floor, remainder = np.divmod(delta * limit, span)

    def mix(word):
        word = (word ^ (word >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        word = (word ^ (word >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return word ^ (word >> np.uint64(31))

    # Counter-based rounding gives the same codes after repacking or branching.
    counter = np.arange(keys.size, dtype=np.uint64).reshape(keys.shape)
    with np.errstate(over="ignore"):
        counter += np.uint64((start * keys.shape[1]) & _MASK)
        stream = mix(np.uint64(seed & _MASK) ^ mix(np.uint64(head & _MASK) + np.uint64(0x517CC1B727220A95)))
        words = mix(counter + stream + np.uint64(0x9E3779B97F4A7C15))
    # Long division gives ceil(2^53 * remainder / span) without widening
    # NumPy's integer dtype. Each intermediate uses at most 61 bits.
    threshold = np.zeros_like(remainder)
    for shift in (20, 20, 13):
        chunk, remainder = np.divmod(remainder << shift, span)
        threshold = (threshold << shift) + chunk
    threshold += remainder != 0
    indices = (floor + ((words >> 11) < threshold)).astype(np.uint8)
    return ChannelKeyPage(lower, upper, indices, bits)


def key_scales_from_norm_gains(key_gains: np.ndarray, query_gains: np.ndarray, *,
                              rotary_dim: int = 0, interleaved: bool = False) -> np.ndarray:
    """Derive powers of two from effective Q/K gains, optionally tied within RoPE pairs.

    Rotary channels occupy the first rotary_dim coordinates. A split-half
    layout pairs i with i + rotary_dim/2. Interleaved layouts pair neighbors.
    The remaining coordinates and the default use independent channel gains.
    """
    key = np.abs(np.asarray(key_gains, dtype=np.float64))
    query = np.abs(np.asarray(query_gains, dtype=np.float64))
    if key.ndim != 1 or key.size == 0 or key.shape != query.shape:
        raise ValueError("expected matching nonempty one-dimensional gain arrays")
    if not (np.isfinite(key).all() and np.isfinite(query).all()):
        raise ValueError("normalization gains must be finite")
    if not isinstance(rotary_dim, (int, np.integer)) or not 0 <= rotary_dim <= key.size or rotary_dim % 2:
        raise ValueError("rotary_dim must be even and within the head width")
    if rotary_dim:
        for gains in (key, query):
            prefix = gains[:rotary_dim]
            planes = prefix.reshape(-1, 2).T if interleaved else prefix.reshape(2, -1)
            # RMS within each rotation plane. Taking the ratio first also
            # handles very large finite gains without squaring them.
            high = planes.max(axis=0)
            ratio = planes.min(axis=0) / np.where(high > 0, high, 1.0)
            planes[:] = high * np.sqrt((1 + ratio**2) / 2)
    usable = (key != 0) & (query != 0)
    scales = np.ones_like(key)
    if usable.any():
        exponents = 0.5 * (np.log2(key[usable]) - np.log2(query[usable]))
        scales[usable] = np.exp2(np.clip(np.rint(exponents - np.median(exponents)), -3, 3))
    return scales


class TurboQuantOracle:
    """Use `bits` scalar bits plus a QJL sketch for keys. Values default to the same scalar precision."""

    def __init__(self, width: int, bits: int, seed: int, *, value_bits: int | None = None,
                 key_scales: np.ndarray | None = None, orthogonal_sketch: bool = False):
        if width < 2 or width & (width - 1):
            raise ValueError("TurboQuant requires a power-of-two dimension >= 2")
        if bits not in (2, 3, 4):
            raise ValueError("TurboQuant keys require 2, 3 or 4 scalar bits")
        self.width = width
        self.key_scales = None
        if key_scales is not None:
            scales = np.array(key_scales, dtype=np.float64, copy=True)
            if scales.shape != (width,) or not np.isin(scales, np.exp2(np.arange(-3, 4))).all():
                raise ValueError("expected one power-of-two key scale from 1/8 to 8 per channel")
            scales.setflags(write=False)
            self.key_scales = scales
        self.centers = lloyd_max_codebook(width, bits)
        self.boundaries = (self.centers[:-1] + self.centers[1:]) / 2
        self.value_centers = lloyd_max_codebook(width, bits if value_bits is None else value_bits)
        self.value_boundaries = (self.value_centers[:-1] + self.value_centers[1:]) / 2

        # Explicit dense matrices make this an independent reference for the
        # native butterfly implementation, including the inverse order D Hᵀ.
        hadamard = np.ones((1, 1))
        while len(hadamard) < width:
            hadamard = np.block([[hadamard, hadamard], [hadamard, -hadamard]])
        signs = np.where(_splitmix(seed, width) & 1, -1.0, 1.0)
        self._signed_hadamard = hadamard * signs
        self._rotation_scale = 1 / np.sqrt(width)
        self.rotation = self._signed_hadamard * self._rotation_scale

        words = _splitmix(seed ^ _QJL_DOMAIN, width * width)
        uniforms = ((words >> 11).astype(np.float64) + 0.5) * 2.0**-53
        radii = np.sqrt(-2 * np.log(uniforms[::2]))
        angles = 2 * np.pi * uniforms[1::2]
        self.projection = np.column_stack((radii * np.cos(angles), radii * np.sin(angles))).reshape(width, width)
        if orthogonal_sketch:
            # QR with a positive diagonal generates orthonormal rows from the
            # independent Gaussian draw. Fold the finite-width normalization
            # into the table so score_keys uses the same decoder equation.
            basis, triangular = np.linalg.qr(self.projection.T)
            scale = math.sqrt(2) * math.exp(math.lgamma((width + 1) / 2) - math.lgamma(width / 2))
            self.projection = (basis * np.sign(triangular.diagonal())).T * scale

    def _rows(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim == 0 or rows.shape[-1] != self.width or not np.isfinite(rows).all():
            raise ValueError("expected finite vectors with the configured trailing dimension")
        return rows

    def _encode_scalar(self, values: np.ndarray, boundaries: np.ndarray) -> ScalarCodes:
        values = self._rows(values)
        norms = np.linalg.norm(values, axis=-1)
        if not np.all(norms <= np.finfo(np.float32).max):
            raise ValueError("vector norm does not fit the float32 scale")
        rotated = (values @ self._signed_hadamard.T) * self._rotation_scale
        unit = rotated / np.where(norms == 0, 1.0, norms)[..., None]
        indices = np.searchsorted(boundaries, unit).astype(np.uint8)
        return ScalarCodes(indices, norms.astype(np.float32))

    def encode_values(self, values: np.ndarray) -> ScalarCodes:
        return self._encode_scalar(values, self.value_boundaries)

    def decode_values(self, codes: ScalarCodes) -> np.ndarray:
        return (self.value_centers[codes.indices] * codes.norms[..., None]) @ self.rotation

    def encode_keys(self, keys: np.ndarray) -> KeyCodes:
        keys = self._rows(keys)
        if self.key_scales is not None:
            keys = keys / self.key_scales
        scalar = self._encode_scalar(keys, self.boundaries)
        reconstructed = (self.centers[scalar.indices] * scalar.norms[..., None]) @ self.rotation
        residual = keys - reconstructed
        return KeyCodes(scalar, residual @ self.projection.T >= 0, np.linalg.norm(residual, axis=-1).astype(np.float32))

    def encode_centered_page(self, keys: np.ndarray) -> tuple[np.ndarray, KeyCodes]:
        """One rounded mean per KV head for a sealed 64-token page."""
        keys = self._rows(keys)
        if keys.shape != (64, self.width):
            raise ValueError("expected one 64-token key page for one head")
        mean = keys.mean(axis=0, dtype=np.float32).astype(np.float16)
        return mean, self.encode_keys(keys - mean)

    def score_centered_page(self, queries: np.ndarray, mean: np.ndarray, codes: KeyCodes) -> np.ndarray:
        queries = self._rows(queries)
        return self.score_keys(queries, codes) + (queries @ mean)[..., None]

    def score_keys(self, queries: np.ndarray, codes: KeyCodes) -> np.ndarray:
        queries = self._rows(queries)
        if self.key_scales is not None:
            queries = queries * self.key_scales
        centroids = self.centers[codes.scalar.indices] * codes.scalar.norms[..., None]
        base = (queries @ self.rotation.T) @ centroids.T
        signs = np.where(codes.positive, 1.0, -1.0)
        correction = (queries @ self.projection.T) @ signs.T
        return base + correction * (np.sqrt(np.pi / 2) / self.width) * codes.residual_norms

    def attention(self, queries: np.ndarray, keys: KeyCodes, values: ScalarCodes) -> np.ndarray:
        """Scaled dot-product attention over already-visible positions of one head."""
        if keys.scalar.indices.ndim != 2 or not len(values.indices) or values.indices.shape != keys.scalar.indices.shape:
            raise ValueError("attention requires matching, nonempty key and value rows")
        scores = self.score_keys(queries, keys) / np.sqrt(self.width)
        probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        return probabilities @ self.decode_values(values)


@dataclass(frozen=True)
class PagedKvReference:
    """NumPy attention using the native page layout and publication rules."""

    bits: int
    center_keys: bool = False
    fp16_tail: int = 128
    fp16_layers: int = 0
    orthogonal_sketch: bool = False
    channel_keys: bool = False
    correct_page_values: bool = False

    def __post_init__(self):
        if self.bits not in (0, 2, 3) or not 32 <= self.fp16_tail <= 256 or self.fp16_layers < 0:
            raise ValueError("expected FP16 or 2/3 scalar bits, a 32–256 token tail and nonnegative layer count")
        if self.bits == 0 and self.center_keys:
            raise ValueError("only packed keys can be centered")
        if self.bits == 0 and self.orthogonal_sketch:
            raise ValueError("only packed keys have a residual sketch")
        if self.channel_keys and (not self.bits or self.center_keys or self.orthogonal_sketch):
            raise ValueError("channel keys require packed values and their own per-channel bounds")
        if self.correct_page_values and not self.channel_keys:
            raise ValueError("page value correction requires channel keys")

    def attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, *, layer: int, slot: int,
                  window: int | None = None, sinks: np.ndarray | None = None,
                  image_blocks: Sequence[tuple[int, int]] = (), bidirectional_images: bool = True,
                  scale: float | None = None, softcap: float | None = None,
                  query_start: int | None = None) -> np.ndarray:
        """Use post-RoPE Q/K in [tokens, heads, width] order.

        With query_start, q contains only the consecutive queries beginning
        at that cache position. K/V and image block indices cover the full
        sequence. Score and mask storage scale with the supplied query count.
        All layers publish KV after a bidirectional image block. Only the
        layers with bidirectional_images enabled can attend to future patches.
        """
        q = np.asarray(q, dtype=np.float64)
        k, v = np.asarray(k), np.asarray(v)
        query_count, heads, width = q.shape
        if k.ndim != 3 or k.shape != v.shape or k.shape[2] != width:
            raise ValueError("expected matching KV shapes and query head width")
        tokens, kv_heads, _ = k.shape
        if query_start is None:
            if query_count != tokens:
                raise ValueError("queries, keys and values must have matching token counts")
            query_start = 0
        if (isinstance(query_start, (bool, np.bool_)) or not isinstance(query_start, (int, np.integer))
                or not 0 <= query_start <= tokens - query_count):
            raise ValueError("query range must fall inside the KV sequence")
        if not kv_heads or not heads or heads % kv_heads or not query_count:
            raise ValueError("expected a nonempty sequence and whole groups of query heads")
        group = heads // kv_heads
        codec = None
        if self.bits and layer >= self.fp16_layers:
            codec = TurboQuantOracle(width, self.bits, seed=slot * 0x9E3779B97F4A7C15,
                                     orthogonal_sketch=self.orthogonal_sketch)
        positions = np.arange(int(query_start), int(query_start) + query_count)
        keys_at = np.arange(tokens)
        masked = keys_at[None, :] > positions[:, None]
        committed = positions.copy()
        previous_end = 0
        for begin, end in sorted(image_blocks):
            if not previous_end <= begin < end <= tokens:
                raise ValueError("expected disjoint image blocks inside the prompt")
            previous_end = end
            inside = slice(*np.searchsorted(positions, [begin, end]))
            committed[inside] = begin
            if bidirectional_images:
                masked[inside, begin:end] = False
        if window is not None:
            if window <= 0:
                raise ValueError("the sliding attention window must be positive")
            masked |= keys_at[None, :] <= positions[:, None] - window
        if sinks is not None and np.shape(sinks) != (heads,):
            raise ValueError("expected one attention sink per query head")
        out = np.empty_like(q, dtype=np.float32)
        for head in range(kv_heads):
            span = slice(head * group, (head + 1) * group)
            queries = q[:, span]
            keys = k[:, head].astype(np.float16).astype(np.float64)
            values = v[:, head].astype(np.float16).astype(np.float64)
            scores = queries @ keys.T
            deltas = []
            if codec is not None:
                for start in range(4, tokens - 64 - self.fp16_tail, 64):
                    page = slice(start, start + 64)
                    cold = int(np.searchsorted(committed, page.stop + self.fp16_tail))
                    if cold >= query_count:
                        break
                    if self.channel_keys:
                        packed_keys = encode_channel_key_page(keys[page], self.bits + 1, head=head, start=start,
                                                             seed=slot * 0x9E3779B97F4A7C15)
                        scores[cold:, :, page] = queries[cold:] @ packed_keys.decode().T
                    elif self.center_keys:
                        mean, codes = codec.encode_centered_page(keys[page])
                        scores[cold:, :, page] = codec.score_centered_page(queries[cold:], mean, codes)
                    else:
                        scores[cold:, :, page] = codec.score_keys(queries[cold:], codec.encode_keys(keys[page]))
                    if self.correct_page_values:
                        packed = encode_value_page(codec, values[page]).decode(codec)
                    else:
                        packed = codec.decode_values(codec.encode_values(values[page]))
                    deltas.append((cold, page, packed - values[page]))
            scores *= 1 / np.sqrt(width) if scale is None else scale
            if softcap:
                scores = np.tanh(scores / softcap) * softcap
            scores = np.where(masked[:, None, :], -np.inf, scores)
            if sinks is not None:
                sink_logits = np.broadcast_to(sinks[span, None], (query_count, group, 1))
                scores = np.concatenate((scores, sink_logits), axis=-1)
            probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            probabilities = probabilities[..., :tokens]
            result = probabilities @ values
            # The same value page is still FP16 for the queries before its seal.
            for cold, page, delta in deltas:
                result[cold:] += probabilities[cold:, :, page] @ delta
            out[:, span] = result
        return out
