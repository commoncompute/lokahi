"""Bound Qwen3-VL vision activations while retaining every temporal patch."""

import mlx.core as mx
import mlx.nn as nn


class BatchedVideoTower(nn.Module):
    """Run the reference vision tower on groups of independent frame pairs."""

    def __init__(self, tower, pairs_per_batch):
        super().__init__()
        if pairs_per_batch < 1:
            raise ValueError("pairs_per_batch must be positive")
        self.tower = tower
        self.pairs_per_batch = pairs_per_batch

    @property
    def patch_embed(self):
        return self.tower.patch_embed

    def __call__(self, pixels, grid_thw):
        (pairs, height, width), = grid_thw.tolist()
        rows = height * width
        if min(pairs, height, width) <= 0 or pixels.shape[0] != pairs * rows:
            raise ValueError("temporal grid and video patch rows disagree")
        if pairs <= self.pairs_per_batch:
            return self.tower(pixels, grid_thw)
        merged = []
        deepstack = []
        for first in range(0, pairs, self.pairs_per_batch):
            stop = min(first + self.pairs_per_batch, pairs)
            grid = mx.array([[stop - first, height, width]], dtype=mx.int32)
            features, layers = self.tower(pixels[first * rows:stop * rows], grid)
            # Realize this batch before constructing the next activation graph.
            mx.eval(features, layers)
            merged.append(features)
            deepstack.append(layers)
        return mx.concatenate(merged), [mx.concatenate(layer) for layer in zip(*deepstack, strict=True)]
