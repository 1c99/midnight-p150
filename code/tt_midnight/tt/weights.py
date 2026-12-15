"""Host-side (no ttnn) weight layout for the device graph, from the transformers Dinov2Model state dict of Midnight.

Adapted from h-optimus-0-p150 `tt_hoptimus/tt/weights.py` (Apache-2.0; itself from rad-dino-p150). Changes for
Midnight: no register tokens, transformers key names (separate query / key / value fused here into one qkv), the
position embedding resampled 37 x 37 -> 16 x 16 the way transformers does it at 224 px, the SwiGLU weights_in split
into its x1 (SiLU) and x2 (gate) halves.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tt_midnight.reference.arch import MIDNIGHT, Arch

TILE = 32
MATMUL_WEIGHTS = ("qkv_w", "proj_w", "fc1_w", "fc1g_w", "fc2_w")
EMB = "embeddings."


# The im2col columns go to the device in fp32: bf16 holds 8 mantissa bits, so it rounds normalised 8-bit pixels
# (2 v / 255 - 1) near +-1. The patch-embed matmul reads fp32 at HiFi4.
IM2COL_DTYPE = "float32"


def patch_k(arch: Arch) -> tuple[int, int]:
    k = 3 * arch.patch * arch.patch
    return k, -(-k // TILE) * TILE


def im2col(pixels: torch.Tensor, arch: Arch = MIDNIGHT) -> torch.Tensor:
    """(B, 3, 224, 224) -> (B, 257, 608) fp32: row 0 zero (CLS), then the 14x14x3 patches in conv order."""
    b, g, p = pixels.shape[0], arch.grid, arch.patch
    k, kp = patch_k(arch)
    cols = pixels.float().reshape(b, 3, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, k)
    out = torch.zeros(b, arch.tokens, kp)
    out[:, arch.prefix:, :k] = cols
    return out


def position_table(sd: dict, arch: Arch = MIDNIGHT) -> torch.Tensor:
    """(tokens, D) position embeddings at arch.img: transformers Dinov2Embeddings.interpolate_pos_encoding (5.12.1),
    a bicubic resample of the patch grid in fp32 with size=(grid, grid), align_corners=False; CLS unchanged."""
    pos = sd[EMB + "position_embeddings"].float()[0]
    if arch.grid == arch.pos_grid:
        return pos
    patch = pos[1:].reshape(1, arch.pos_grid, arch.pos_grid, -1).permute(0, 3, 1, 2)
    patch = F.interpolate(patch, size=(arch.grid, arch.grid), mode="bicubic", align_corners=False)
    return torch.cat([pos[:1], patch.permute(0, 2, 3, 1).reshape(arch.grid * arch.grid, -1)])


def embed_tables(sd: dict, arch: Arch = MIDNIGHT) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-embed weight (608, D) and the additive table (257, D): CLS + its position, then positions + conv bias."""
    k, kp = patch_k(arch)
    w = torch.zeros(kp, arch.dim)
    w[:k] = sd[EMB + "patch_embeddings.projection.weight"].float().reshape(arch.dim, k).T
    pos = position_table(sd, arch)
    table = torch.cat([sd[EMB + "cls_token"].float()[0] + pos[:1],
                       pos[1:] + sd[EMB + "patch_embeddings.projection.bias"].float()])
    return w, table


def final_norm_tensors(sd: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return sd["layernorm.weight"].float(), sd["layernorm.bias"].float()


def block_tensors(sd: dict, i: int, arch: Arch = MIDNIGHT) -> dict[str, torch.Tensor]:
    """fp32 weights of block i in ttnn.linear layout (in, out), LayerScale folded into proj and fc2 before rounding."""
    f = lambda n: sd[f"encoder.layer.{i}.{n}"].float()  # noqa: E731
    att = "attention.attention."
    l1, l2 = f("layer_scale1.lambda1"), f("layer_scale2.lambda1")
    fc1_w, fc1_b = f("mlp.weights_in.weight"), f("mlp.weights_in.bias")
    h = arch.mlp_hidden
    out = {
        "norm1_w": f("norm1.weight"), "norm1_b": f("norm1.bias"),
        "qkv_w": torch.cat([f(att + n + ".weight") for n in ("query", "key", "value")]).T.contiguous(),
        "qkv_b": torch.cat([f(att + n + ".bias") for n in ("query", "key", "value")]),
        "proj_w": (f("attention.output.dense.weight").T * l1).contiguous(),
        "proj_b": f("attention.output.dense.bias") * l1,
        "norm2_w": f("norm2.weight"), "norm2_b": f("norm2.bias"),
        "fc1_w": fc1_w[:h].T.contiguous(), "fc1_b": fc1_b[:h], "fc1g_w": fc1_w[h:].T.contiguous(), "fc1g_b": fc1_b[h:],
        "fc2_w": (f("mlp.weights_out.weight").T * l2).contiguous(), "fc2_b": f("mlp.weights_out.bias") * l2,
    }
    return out


def swiglu_pairs(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """(K, N) gate and up -> (K, 2N) with column tiles [gate_0, up_0, gate_1, up_1, ...], the weight (and bias) layout
    of ttnn.experimental.minimal_matmul(fuse_swiglu=True), which returns silu(gate) * up."""
    k, n = gate.shape
    return torch.stack([gate.reshape(k, n // TILE, TILE), up.reshape(k, n // TILE, TILE)], dim=2).reshape(k, 2 * n)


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
