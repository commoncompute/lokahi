"""Compatibility import for :mod:`lokahi.legacy_mlx.mlx_loader`."""

import sys

from .legacy_mlx import mlx_loader

sys.modules[__name__] = mlx_loader
