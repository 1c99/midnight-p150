"""Midnight-12k tile encoder in TTNN on one Blackhole p150: device patch embed, 40 ViT-g blocks, final LayerNorm,
and the card's embedding (CLS and patch-token mean) pooled on the device.

Copy-and-adapt of h-optimus-0-p150 `tt_hoptimus/tt/model.py` (Apache-2.0; itself from rad-dino-p150 and tt-metal
v0.81.0-rc1 `models/experimental/depth_anything_v2/tt/model_def.py` `vit_layer`). Kept: logical-length token tensor
(257 tokens, tile-padded to 288; SDPA masks the 31 pad keys from the logical length), LayerScale folded into proj /
fc2, patch embed as one matmul on an im2col plus a constant table, minimal_matmul with fused SwiGLU, one-chunk SDPA.
Changed: CLS only (no registers) in the table, transformers weight names, the pooled (B, 1, 3072) output, and an fp32
residual stream (RESIDUAL below).
"""

from __future__ import annotations

import math

import torch

import ttnn

from tt_midnight.reference.arch import MIDNIGHT, Arch
from tt_midnight.tt.profiles import Kernel, Profile
from tt_midnight.tt.weights import (IM2COL_DTYPE, MATMUL_WEIGHTS, block_tensors, embed_tables, final_norm_tensors,
                                     im2col, swiglu_pairs)

# Midnight's residual stream stays near 0.1 through block 23 while each LayerScaled branch adds about a tenth of that,
# so a bf16 residual drops most of every update; from block 24 a few tokens grow to 40 and amplify the drift. During
# development a bf16 residual graph missed the block gates from block 24. Branch outputs and every matmul input stay
# bf16.
RESIDUAL = "float32"


def kernel_config(k: Kernel | None):
    if k is None:
        return None
    return ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, k.fidelity), math_approx_mode=k.approx,
                                            fp32_dest_acc_en=k.fp32_acc, packer_l1_acc=True)


class TtMidnight:
    """Device-resident weights of blocks [start, stop) for one profile. `embed` / `final_norm` need with_ends=True."""

    def __init__(self, device, sd, profile: Profile, arch: Arch = MIDNIGHT, start: int = 0, stop: int | None = None,
                 with_ends: bool = True, perturb: float = 0.0):
        self.device, self.profile, self.arch = device, profile, arch
        self.start, self.stop = start, arch.depth if stop is None else stop
        self.mm, self.ln, self.sdpa = (kernel_config(profile.matmul), kernel_config(profile.layernorm),
                                       kernel_config(profile.sdpa))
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
        self.grid = grid = device.compute_with_storage_grid_size()
        # One q and one k chunk over the whole padded sequence (288). As in h-optimus-0-p150, also 288 padded
        # tokens: 64-token chunks lose accuracy once one call holds more than 4 tiles; one chunk keeps the accuracy at
        # any batch.
        seq = -(-arch.tokens // 32) * 32
        self.sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=seq, k_chunk_size=seq,
                                              exp_approx_mode=False)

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
        x = ttnn.linear(cols, self.embed_w, compute_kernel_config=self.mm, dtype=getattr(ttnn, RESIDUAL))
        out = ttnn.add(x, self.embed_table, dtype=getattr(ttnn, RESIDUAL))
        ttnn.deallocate(x)
        return out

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
        mean = ttnn.mean(patches, dim=1, keepdim=True, compute_kernel_config=self.ln)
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
        a, p = self.arch, self.blocks[i]
        h = self.norm(x, p["norm1_w"], p["norm1_b"])
        qkv = self.linear(h, p, "qkv")
        ttnn.deallocate(h)
        if self.poison_pad is not None:
            qkv = ttnn.fill_implicit_tile_padding(qkv, self.poison_pad)
        q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(qkv, num_heads=a.heads, transpose_key=False)
        ttnn.deallocate(qkv)
        ctx = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, scale=a.head_dim ** -0.5,
                                                            program_config=self.sdpa_pc, compute_kernel_config=self.sdpa)
        for t in (q, k, v):
            ttnn.deallocate(t)
        ctx = ttnn.transformer.concatenate_heads(ctx)
        attn = self.linear(ctx, p, "proj")
        ttnn.deallocate(ctx)
        x = ttnn.add(x, attn, dtype=getattr(ttnn, RESIDUAL))
        h = self.norm(x, p["norm2_w"], p["norm2_b"])
        h1 = self.linear(h, p, "fc1", fuse_swiglu=True)
        ttnn.deallocate(h)
        mlp = self.linear(h1, p, "fc2")
        ttnn.deallocate(h1)
        out = ttnn.add(x, mlp, dtype=getattr(ttnn, RESIDUAL))
        ttnn.deallocate(x)
        if branches is not None:
            branches[f"block{i:02d}.attn"], branches[f"block{i:02d}.mlp"] = to_host(attn), to_host(mlp)
        ttnn.deallocate(attn)
        ttnn.deallocate(mlp)
        return out

    def norm(self, x, w, b):
        """LayerNorm of the fp32 residual, cast to the bf16 the matmuls read (layer_norm returns its input dtype)."""
        y = ttnn.layer_norm(x, weight=w, bias=b, epsilon=self.arch.ln_eps, compute_kernel_config=self.ln)
        h = ttnn.typecast(y, ttnn.bfloat16)
        ttnn.deallocate(y)
        return h

    def linear(self, x, p: dict, name: str, fuse_swiglu: bool = False):
        """x @ p[name_w] + p[name_b] in bf16, through minimal_matmul; the fused SwiGLU gets an explicit blocking in
        which only M_block changes with the batch. Both choices come from h-optimus-0-p150's
        development, where minimal_matmul ran faster than ttnn.linear and the explicit blocking faster than the op's
        own; a different N_block (8 at batch 1, 4 above) gave tile 0 of a batch of 8 other bits than alone."""
        cfg = None
        if fuse_swiglu:
            shape = x.padded_shape
            m_tiles = math.prod(shape[i] for i in range(len(shape) - 1)) // 32
            cfg = ttnn.MinimalMatmulConfig(M_block_size=1 if m_tiles <= self.grid.x else 4, K_block_size=8,
                                           N_block_size=8, subblock_h=1, subblock_w=4,
                                           compute_with_storage_grid_size=self.grid)
        return ttnn.experimental.minimal_matmul(x, p[f"{name}_w"], bias_tensor=p[f"{name}_b"], config=cfg,
                                                compute_kernel_config=self.mm, dtype=ttnn.bfloat16,
                                                fuse_swiglu=fuse_swiglu)

    def final_norm(self, x):
        a = self.arch
        return ttnn.layer_norm(x, weight=self.norm_w, bias=self.norm_b, epsilon=a.ln_eps, compute_kernel_config=self.ln)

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


def to_host(t) -> torch.Tensor:
    out = ttnn.to_torch(t).float()
    return out.reshape(-1, out.shape[-2], out.shape[-1])
