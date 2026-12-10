"""Compatibility import for :mod:`lokahi.legacy_mlx.mlx_utils`."""

import sys

from .legacy_mlx import mlx_utils

sys.modules[__name__] = mlx_utils
