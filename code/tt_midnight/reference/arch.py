"""One table for the Midnight-12k tile encoder: the reference, the weight mapping and the device graph read only this.

Source: code/tt_midnight/reference/config_adc6b156.json (transformers Dinov2Model: hidden 1536, 40 layers, 24 heads, patch 14,
use_swiglu_ffn, layer_norm_eps 1e-6, image_size 518) and refs/upstream/hf_README_adc6b156.md (224 x 224 input,
mean = std = (0.5, 0.5, 0.5), embedding = [CLS, mean of the 256 patch tokens]). No register tokens. The SwiGLU width
is transformers' Dinov2SwiGLUFFN rule: (int(1536 * 4 * 2 / 3) + 7) // 8 * 8 = 4096.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Arch:
    img: int
    patch: int
    dim: int
    depth: int
    heads: int
    mlp_hidden: int  # SwiGLU: weights_in -> [x1 | x2] of this width each, silu(x1) * x2, weights_out
    ln_eps: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    mpp: float
    pos_grid: int  # side of the checkpoint's position-embedding grid (518 / 14 = 37)

    @property
    def grid(self) -> int:
        return self.img // self.patch

    @property
    def prefix(self) -> int:
        return 1

    @property
    def tokens(self) -> int:
        return self.prefix + self.grid * self.grid

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def out_dim(self) -> int:
        """The card's classification embedding: CLS and the patch-token mean, concatenated."""
        return 2 * self.dim


MIDNIGHT = Arch(img=224, patch=14, dim=1536, depth=40, heads=24, mlp_hidden=4096, ln_eps=1e-6,
                mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), mpp=0.5, pos_grid=37)
