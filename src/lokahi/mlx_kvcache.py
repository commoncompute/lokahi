"""Compatibility import for :mod:`lokahi.legacy_mlx.mlx_kvcache`."""

import sys

from .legacy_mlx import mlx_kvcache

sys.modules[__name__] = mlx_kvcache
