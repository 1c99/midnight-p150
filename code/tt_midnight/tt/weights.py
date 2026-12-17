"""Host-side (no ttnn) weight layout for the device graph, from the transformers Dinov2Model state dict of Midnight.

The math is `tt_med_common.vit_weights` (vendored under `tt_midnight._vendor`): patch rows for a one-matmul patch
embed, the additive embedding table and LayerScale folded into proj and fc2 in fp32. This module maps Midnight's
transformers key names onto it: no register tokens, CLS with its position, separate query / key / value fused into
one qkv, the position embedding resampled 37 x 37 -> 16 x 16 the way transformers does it at 224 px, and the SwiGLU
weights_in split into its x1 (SiLU) and x2 (gate) halves.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tt_midnight._vendor.tt_med_common import vit_weights as vw
from tt_midnight.reference.arch import MIDNIGHT, Arch

MATMUL_WEIGHTS = ("qkv_w", "proj_w", "fc1_w", "fc1g_w", "fc2_w")
EMB = "embeddings."


# The im2col columns go to the device in fp32: bf16 holds 8 mantissa bits, so it rounds normalised 8-bit pixels
# (2 v / 255 - 1) near +-1. The patch-embed matmul reads fp32 at HiFi4.
IM2COL_DTYPE = "float32"


def im2col(pixels: torch.Tensor, arch: Arch = MIDNIGHT) -> torch.Tensor:
    """(B, 3, 224, 224) -> (B, 257, 608) fp32: row 0 zero (CLS), then the 14x14x3 patches in conv order."""
    return vw.patch_columns(pixels, arch.patch, prefix=arch.prefix)


def position_table(sd: dict, arch: Arch = MIDNIGHT) -> torch.Tensor:
    """(tokens, D) position embeddings at arch.img: transformers Dinov2Embeddings.interpolate_pos_encoding (5.12.1),
    a bicubic resample of the patch grid in fp32 with size=(grid, grid), align_corners=False; CLS unchanged."""
    pos = sd[EMB + "position_embeddings"].float()[0]
    return torch.cat([pos[:1], vw.resample_patch_pos(pos[1:], arch.pos_grid, arch.grid)])


def embed_tables(sd: dict, arch: Arch = MIDNIGHT) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-embed weight (608, D) and the additive table (257, D): CLS + its position, then positions + conv bias."""
    pos = position_table(sd, arch)
    table = vw.embed_table(pos[1:], sd[EMB + "patch_embeddings.projection.bias"], sd[EMB + "cls_token"][0],
                           prefix_pos=pos[:1])
    return vw.patch_embed_weight(sd[EMB + "patch_embeddings.projection.weight"]), table


def final_norm_tensors(sd: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return sd["layernorm.weight"].float(), sd["layernorm.bias"].float()


def block_tensors(sd: dict, i: int, arch: Arch = MIDNIGHT) -> dict[str, torch.Tensor]:
    """fp32 weights of block i in ttnn.linear layout (in, out), LayerScale folded into proj and fc2 before rounding."""
    pair = lambda n: (sd[f"encoder.layer.{i}.{n}.weight"], sd[f"encoder.layer.{i}.{n}.bias"])  # noqa: E731
    att = "attention.attention."
    return vw.block_tensors(norm1=pair("norm1"), qkv=vw.fuse_qkv(pair(att + "query"), pair(att + "key"),
                                                                 pair(att + "value")),
                            proj=pair("attention.output.dense"), ls1=sd[f"encoder.layer.{i}.layer_scale1.lambda1"],
                            norm2=pair("norm2"), fc1=pair("mlp.weights_in"), fc2=pair("mlp.weights_out"),
                            ls2=sd[f"encoder.layer.{i}.layer_scale2.lambda1"], swiglu_hidden=arch.mlp_hidden)


def host_block(p: dict, x: torch.Tensor, arch: Arch = MIDNIGHT) -> torch.Tensor:
    """The device block's math in fp32 torch, on the folded tensors (sim probes compare against it)."""
    h = F.layer_norm(x, (arch.dim,), p["norm1_w"], p["norm1_b"], arch.ln_eps)
    q, k, v = (h @ p["qkv_w"] + p["qkv_b"]).reshape(x.shape[0], -1, 3, arch.heads, arch.head_dim).permute(2, 0, 3, 1, 4)
    ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
    x = x + ctx @ p["proj_w"] + p["proj_b"]
    h = F.layer_norm(x, (arch.dim,), p["norm2_w"], p["norm2_b"], arch.ln_eps)
    m = F.silu(h @ p["fc1_w"] + p["fc1_b"]) * (h @ p["fc1g_w"] + p["fc1g_b"])
    return x + m @ p["fc2_w"] + p["fc2_b"]


class LazyState:
    """Read-on-demand view of a safetensors state dict (a 4.5 GB fp32 file)."""

    def __init__(self, path: str):
        from safetensors import safe_open

        self._f = safe_open(path, framework="pt")

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._f.get_tensor(name)

    def keys(self):
        return self._f.keys()
