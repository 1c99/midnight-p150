"""Midnight-12k tile encoder in TTNN on one Blackhole p150: device patch embed, 40 ViT-g blocks, final LayerNorm,
and the card's embedding (CLS and patch-token mean) pooled on the device.

Copy-and-adapt of h-optimus-0-p150 `tt_hoptimus/tt/model.py` (Apache-2.0; itself from rad-dino-p150 and tt-metal
v0.81.0-rc1 `models/experimental/depth_anything_v2/tt/model_def.py` `vit_layer`). Kept: logical-length token tensor
(257 tokens, tile-padded to 288; SDPA masks the 31 pad keys from the logical length), the host weight layout of
`tt_med_common.vit_weights` (LayerScale folded into proj / fc2, patch embed as one matmul on patch rows plus a
constant table; mapped in `tt_midnight.tt.weights`), minimal_matmul with fused SwiGLU, one-chunk SDPA.
Changed: CLS only (no registers) in the table, transformers weight names, the pooled (B, 1, 3072) output, and an fp32
residual stream (RESIDUAL below).
The block itself is the shared `tt_med_common.vit.ViTBlock` (vendored under `tt_midnight._vendor`, `spec` below);
this module keeps the weight upload, the block range, the pooling and the forward.
"""

from __future__ import annotations

import torch

import ttnn

from tt_midnight.reference.arch import MIDNIGHT, Arch
from tt_midnight._vendor.tt_med_common.vit import Profile, ViTBlock, ViTSpec, swiglu_pairs, to_host
from tt_midnight.tt.weights import (IM2COL_DTYPE, MATMUL_WEIGHTS, block_tensors, embed_tables, final_norm_tensors,
                                     im2col)

# Midnight's residual stream stays near 0.1 through block 23 while each LayerScaled branch adds about a tenth of that,
# so a bf16 residual drops most of every update; from block 24 a few tokens grow to 40 and amplify the drift. During
# development a bf16 residual graph missed the block gates from block 24. Branch outputs and every matmul input stay
# bf16.
RESIDUAL = "float32"


def spec(arch: Arch) -> ViTSpec:
    """The shared block as h-optimus-0-p150 runs it (minimal_matmul, fused SwiGLU, one q and one k chunk over the
    whole padded sequence, also 288 tokens: 64-token chunks lose accuracy once one call holds more than 4 tiles), with
    the fp32 residual stream."""
    return ViTSpec(heads=arch.heads, head_dim=arch.head_dim, ln_eps=arch.ln_eps, tokens=arch.tokens, mlp="swiglu",
                   matmul="minimal", residual=RESIDUAL)


class TtMidnight:
    """Device-resident weights of blocks [start, stop) for one profile. `embed` / `final_norm` need with_ends=True."""

    def __init__(self, device, sd, profile: Profile, arch: Arch = MIDNIGHT, start: int = 0, stop: int | None = None,
                 with_ends: bool = True, perturb: float = 0.0):
        self.device, self.profile, self.arch = device, profile, arch
        self.start, self.stop = start, arch.depth if stop is None else stop
        self.vit = ViTBlock(device, spec(arch), profile)
        self.poison_pad: float | None = None  # test hook: fill the tile-pad rows of qkv with this value
        gen = torch.Generator().manual_seed(1234)

        def noisy(t: torch.Tensor, name: str) -> torch.Tensor:
            if perturb and name in MATMUL_WEIGHTS:  # negative control: relative Gaussian noise on matmul weights
                return t + perturb * t.std() * torch.randn(t.shape, generator=gen)
            return t

        def up(t: torch.Tensor, dtype=ttnn.bfloat16, name: str = ""):
            t = noisy(t, name)
            t = t if t.dim() > 1 else t[None]
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

        def block_weights(i: int) -> dict:
            host = {k: noisy(v, k) for k, v in block_tensors(sd, i, arch).items()}
            # one fused matmul, silu(h @ fc1) * (h @ fc1g); tile-wise, so rounding is unchanged
            host["fc1_w"] = swiglu_pairs(host["fc1_w"], host.pop("fc1g_w"))
            host["fc1_b"] = swiglu_pairs(host["fc1_b"][None], host.pop("fc1g_b")[None])[0]
            return {k: up(v, getattr(ttnn, profile.dtype_of(k)) if k in MATMUL_WEIGHTS else ttnn.bfloat16)
                    for k, v in host.items()}

        if with_ends:
            w, table = embed_tables(sd, arch)
            self.embed_w = up(w, getattr(ttnn, profile.embed_weight_dtype))
            self.embed_table = up(table[None], getattr(ttnn, RESIDUAL))
            self.norm_w, self.norm_b = map(up, final_norm_tensors(sd))
        self.blocks = {i: block_weights(i) for i in range(self.start, self.stop)}

    def upload_tokens(self, x: torch.Tensor):
        return ttnn.from_torch(x.float(), dtype=getattr(ttnn, RESIDUAL), layout=ttnn.TILE_LAYOUT, device=self.device)

    def upload_cols(self, cols: torch.Tensor):
        return ttnn.from_torch(cols, dtype=getattr(ttnn, IM2COL_DTYPE), layout=ttnn.TILE_LAYOUT, device=self.device)

    def embed(self, pixels: torch.Tensor):
        cols = self.upload_cols(im2col(pixels, self.arch))
        out = self.embed_cols(cols)
        ttnn.deallocate(cols)
        return out

    def embed_cols(self, cols):
        """Device im2col columns (kept) -> token tensor."""
        return self.vit.embed(cols, self.embed_w, self.embed_table)

    def encode_cols(self, cols):
        """Device im2col columns (kept) -> device embeddings (B, 1, 2D), [CLS | mean of the patch tokens] of the final
        LayerNorm. The traced graph."""
        x, _ = self.run(self.embed_cols(cols))
        y = self.final_norm(x)
        ttnn.deallocate(x)
        out = self.pool(y)
        ttnn.deallocate(y)
        return out

    def pool(self, y):
        """(B, 257, D) device tokens -> (B, 1, 2D). The slice to the 256 patch rows drops the tile padding before the
        mean, so the pad rows never enter it."""
        b, d = y.shape[0], y.shape[2]
        cls = ttnn.slice(y, [0, 0, 0], [b, 1, d])
        patches = ttnn.slice(y, [0, self.arch.prefix, 0], [b, self.arch.tokens, d])
        mean = ttnn.mean(patches, dim=1, keepdim=True, compute_kernel_config=self.vit.ln)
        ttnn.deallocate(patches)
        out = ttnn.concat([cls, mean], dim=2)
        ttnn.deallocate(cls)
        ttnn.deallocate(mean)
        return out

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, 3, 224, 224) normalised pixels -> (B, 2D) fp32 embeddings, eager."""
        cols = self.upload_cols(im2col(pixels, self.arch))
        emb = self.encode_cols(cols)
        ttnn.deallocate(cols)
        out = to_embedding(emb, pixels.shape[0])
        ttnn.deallocate(emb)
        return out

    def block(self, i: int, x, branches: dict | None = None):
        return self.vit(self.blocks[i], x, poison_pad=self.poison_pad, branches=branches, name=f"block{i:02d}")

    def final_norm(self, x):
        return self.vit.final_norm(x, self.norm_w, self.norm_b)

    def run(self, x, capture: bool = False, on_block=None) -> tuple[object, dict[str, torch.Tensor]]:
        """Blocks [start, stop) on device tokens x (consumed). Returns (device output, host stages if capture)."""
        stages: dict[str, torch.Tensor] = {}
        for i in range(self.start, self.stop):
            y = self.block(i, x, stages if capture else None)
            ttnn.deallocate(x)
            x = y
            if capture:
                stages[f"block{i:02d}"] = to_host(x)
            if on_block:
                on_block(i, stages)
        return x, stages


def to_embedding(t, batch: int) -> torch.Tensor:
    """Device (B, 1, 2D) -> host (B, 2D) fp32."""
    out = ttnn.to_torch(t).float()
    return out.reshape(batch, -1, out.shape[-1])[:, 0]

