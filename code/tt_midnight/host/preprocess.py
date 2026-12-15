"""Tile -> model input, as the upstream card: ToTensor() then Normalize(mean=0.5, std=0.5) on a 224 x 224 RGB tile.
The card's Resize(224) + CenterCrop(224) are the identity on a 224 x 224 tile, the only size this accepts."""

from __future__ import annotations

import numpy as np
import torch

from tt_midnight.reference.arch import MIDNIGHT, Arch


def to_pixels(tiles, arch: Arch = MIDNIGHT) -> torch.Tensor:
    """List of (H, W, 3) uint8 RGB arrays (or PIL images) -> (N, 3, H, W) fp32, normalised."""
    arr = np.stack([np.asarray(t, dtype=np.uint8)[..., :3] for t in tiles])
    if arr.shape[1:] != (arch.img, arch.img, 3):
        raise ValueError(f"tiles are {arr.shape[1:]}, expected ({arch.img}, {arch.img}, 3)")
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(arch.mean).view(1, 3, 1, 1)
    std = torch.tensor(arch.std).view(1, 3, 1, 1)
    return (x - mean) / std
