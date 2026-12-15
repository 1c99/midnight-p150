"""fp32 CPU reference: the transformers Dinov2Model Midnight is published as, plus per-stage capture for goldens.

Weights (see LICENSES.md): kaiko-ai/midnight @ MIDNIGHT_REVISION, model.safetensors (MIT, not gated), read from
$MIDNIGHT_WEIGHTS or the Hub at the pinned revision; a local file must have the pinned file's sha256. The checkpoint
stores 37 x 37 position embeddings (518 px); at 224 px transformers resamples them to 16 x 16 on every forward
(bicubic, `size=`, transformers 5.12.1).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

from tt_midnight.reference.arch import MIDNIGHT, Arch

MIDNIGHT_REPO, MIDNIGHT_REVISION = "kaiko-ai/midnight", "adc6b15679c981cce6f9b018bbad09d16eeeda9f"
MIDNIGHT_SHA256 = "52c14f20386ca17c2af8a7bf32c31c352668a8fbf6aefc88d86be6eaa0c72ca1"  # the Hub's LFS sha256 at the pin
TRANSFORMERS_VERSION = "5.12.1"
ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("MIDNIGHT_DATA", ROOT / "data")).expanduser()
CONFIG = Path(__file__).resolve().parent / "config_adc6b156.json"


def weights_file() -> str:
    """model.safetensors: $MIDNIGHT_WEIGHTS, else $MIDNIGHT_DATA/weights/midnight/, else the Hub at the pin. A local
    file whose sha256 is not the pinned checkpoint's raises ValueError."""
    path = os.environ.get("MIDNIGHT_WEIGHTS", str(DATA / "weights" / "midnight" / "model.safetensors"))
    if os.path.exists(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        digest = h.hexdigest()
        if digest != MIDNIGHT_SHA256:
            raise ValueError(f"{path}: sha256 {digest} is not {MIDNIGHT_REPO}@{MIDNIGHT_REVISION} ({MIDNIGHT_SHA256})")
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MIDNIGHT_REPO, "model.safetensors", revision=MIDNIGHT_REVISION)


def config(arch: Arch = MIDNIGHT):
    """Dinov2Config of `arch`: the pinned upstream config, with the sizes of `arch` (equal for MIDNIGHT)."""
    from transformers import Dinov2Config

    c = Dinov2Config(**{k: v for k, v in json.loads(CONFIG.read_text()).items()
                        if k not in ("architectures", "transformers_version", "torch_dtype")})
    c.hidden_size, c.num_hidden_layers, c.num_attention_heads = arch.dim, arch.depth, arch.heads
    c.image_size, c.patch_size, c.layer_norm_eps = arch.pos_grid * arch.patch, arch.patch, arch.ln_eps
    if (int(arch.dim * c.mlp_ratio * 2 / 3) + 7) // 8 * 8 != arch.mlp_hidden:  # Dinov2SwiGLUFFN's width rule
        raise ValueError(f"mlp_hidden {arch.mlp_hidden} is not the SwiGLU width of dim {arch.dim}")
    return c


def build_model(arch: Arch = MIDNIGHT, weights: str | None = None) -> torch.nn.Module:
    """transformers Dinov2Model of `arch`; `weights` is None (random init) or "midnight" (the pinned checkpoint)."""
    from transformers import Dinov2Model

    m = Dinov2Model(config(arch))
    if weights == "midnight":
        from safetensors.torch import load_file

        m.load_state_dict(load_file(weights_file()), strict=True)
    elif weights is not None:
        raise KeyError(weights)
    return m.eval().float()


def pool(tokens: torch.Tensor) -> torch.Tensor:
    """(B, 257, D) final-LayerNorm tokens -> (B, 2D): CLS then the mean of the patch tokens, as the upstream card."""
    return torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=-1)


@torch.no_grad()
def embed(m: torch.nn.Module, pixels: torch.Tensor) -> torch.Tensor:
    return pool(m(pixel_values=pixels.float()).last_hidden_state)


@torch.no_grad()
def randomize_(m: torch.nn.Module, seed: int) -> torch.nn.Module:
    """Random weights with trained-like scales: LayerScale ~ U(0.05, 0.5), so every branch counts."""
    g = torch.Generator().manual_seed(seed)
    for name, p in m.named_parameters():
        if name.endswith(".lambda1"):
            p.copy_(0.05 + 0.45 * torch.rand(p.shape, generator=g))
        elif name.endswith(("cls_token", "mask_token", "position_embeddings")):
            p.copy_(0.5 * torch.randn(p.shape, generator=g))
        elif p.dim() >= 2:
            p.copy_(torch.randn(p.shape, generator=g) / p[0].numel() ** 0.5)
        elif "norm" in name and name.endswith(".weight"):
            p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
        else:
            p.copy_(0.02 * torch.randn(p.shape, generator=g))
    return m


@torch.no_grad()
def stages(m: torch.nn.Module, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
    """Every stage the device gates: embeddings, per block the two LayerScaled branches and the output, final_norm,
    and the pooled embedding."""
    out = {}
    x = m.embeddings(pixels.float())
    out["embeddings"] = x
    for i, b in enumerate(m.encoder.layer):
        a = b.layer_scale1(b.attention(b.norm1(x)))
        x = x + a
        f = b.layer_scale2(b.mlp(b.norm2(x)))
        x = x + f
        out[f"block{i:02d}.attn"], out[f"block{i:02d}.mlp"], out[f"block{i:02d}"] = a, f, x
    y = m.layernorm(x)
    out["final_norm"] = y
    out["embedding"] = pool(y)
    return out
