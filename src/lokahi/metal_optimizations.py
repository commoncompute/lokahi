"""Compatibility import for :mod:`lokahi.legacy_mlx.metal_optimizations`."""

import sys

from .legacy_mlx import metal_optimizations

if __name__ == "__main__":
    metal_optimizations.main()
else:
    sys.modules[__name__] = metal_optimizations
