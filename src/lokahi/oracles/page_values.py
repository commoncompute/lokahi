"""NumPy reference for correcting the mean error of a sealed TurboQuant value page."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .turboquant import ScalarCodes, TurboQuantOracle


@dataclass(frozen=True)
class QuantizedValuePage:
    codes: ScalarCodes
    mean_error: np.ndarray

    def decode(self, codec: TurboQuantOracle) -> np.ndarray:
        return codec.decode_values(self.codes) + (self.codes.norms != 0)[..., None] * self.mean_error


def encode_value_page(codec: TurboQuantOracle, values: np.ndarray) -> QuantizedValuePage:
    """Encode 64 consecutive FP16 value vectors for one head with a shared correction."""
    with np.errstate(over="ignore"):
        page = np.asarray(values, dtype=np.float16)
    if page.shape != (64, codec.width) or not np.isfinite(page).all():
        raise ValueError("expected a full page of finite FP16 values for one head")
    codes = codec.encode_values(page)
    nonzero = codes.norms != 0
    residual = page - codec.decode_values(codes)
    mean_error = residual[nonzero].mean(axis=0) if nonzero.any() else np.zeros(codec.width)
    # The stored correction has one finite FP16 entry per coordinate.
    limit = float(np.finfo(np.float16).max)
    return QuantizedValuePage(codes, np.clip(mean_error, -limit, limit).astype(np.float16))
