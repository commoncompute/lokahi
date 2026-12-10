"""Compatibility import for :mod:`lokahi.legacy_mlx.deepseek_mlx`."""

import sys

from .legacy_mlx import deepseek_mlx

sys.modules[__name__] = deepseek_mlx
