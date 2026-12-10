"""Compatibility import for :mod:`lokahi.legacy_mlx.generation`."""

import sys

from .legacy_mlx import generation

sys.modules[__name__] = generation
