"""Compatibility import for :mod:`lokahi.legacy_mlx.llama_mlx`."""

import sys

from .legacy_mlx import llama_mlx

sys.modules[__name__] = llama_mlx
