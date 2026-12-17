"""Midnight adapter of cleanroom_v2.py: the e2e splits of test_e2e_device.py, with its metrics.

ref_fp32 is upstream transformers Dinov2Model on the pinned weights; ref_bf16 is the same model after
`.to(torch.bfloat16)`, fed bfloat16 pixels. The device runs the production `Midnight.embed_tiles` (one batched call
per split), each tile alone, and the token path of the same TtMidnight graph, as the e2e test does."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tt_midnight._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)
from tt_midnight._vendor.tt_med_common.gates import worst
from tt_midnight._vendor.tt_med_common.metrics import cosine
from tt_midnight.host.preprocess import to_pixels
from tt_midnight.reference.midnight import DATA, build_model, pool

PORT = "midnight-p150"
PROFILES = ("fast", "accurate")
SPLITS = ("sample", "gate", "heldout")
_ALL = ("cls_cosine", "embedding_cosine", "patch_cosine_mean", "batch_vs_single_embedding_cosine")
METRICS = {s: _ALL for s in SPLITS}
PKG = Path(__file__).resolve().parents[1] / "tt_midnight"
SUBSETS = json.loads((PKG / "tests" / "e2e_subsets.json").read_text())["splits"]


@dataclass(frozen=True)
class Split:
    name: str
    names: tuple[str, ...]
    tiles: tuple[np.ndarray, ...]

    def describe(self) -> dict:
        return {"n": len(self.names), "tiles": list(self.names),
                "sha256": [hashlib.sha256(t.tobytes()).hexdigest() for t in self.tiles]}


def _sample_tile(name: str) -> np.ndarray:
    return np.asarray(Image.open(PKG / "samples" / f"{name}.png").convert("RGB"))


def _nct_tiles(rows: list[dict]) -> list[np.ndarray]:
    import pyarrow.parquet as pq

    out, shards = [], {}
    for r in rows:
        if r["shard"] not in shards:
            shards[r["shard"]] = pq.read_table(DATA / "nct" / "data" / r["shard"]).column("image").to_pylist()
        raw = shards[r["shard"]][r["row"]]["bytes"]
        if hashlib.sha256(raw).hexdigest() != r["sha256"]:
            raise ValueError(f"{r['path']}: bytes differ from the pinned subset")
        out.append(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")))
    return out


def load_split(split: str) -> Split:
    if split == "sample":
        return Split(split, ("cmu1_t0",), (_sample_tile("cmu1_t0"),))
    s = SUBSETS[split]
    names = tuple(s["samples"] + [r["path"] for r in s["nct"]])
    return Split(split, names, tuple([_sample_tile(n) for n in s["samples"]] + _nct_tiles(s["nct"])))


def reference(dtype: torch.dtype):
    m = build_model(weights="midnight").to(dtype)

    @torch.no_grad()
    def run(s: Split) -> dict[str, torch.Tensor]:
        return {"tokens": m(pixel_values=to_pixels(list(s.tiles)).to(dtype)).last_hidden_state.float()}

    return run


@contextmanager
def device(profile: str):
    from tt_midnight.api import Midnight
    from tt_midnight.tt.device import open_p150
    from tt_midnight.tt.model import to_host

    with open_p150() as d:
        model = Midnight(backend="tt", profile=profile, device=d)

        def run(s: Split) -> dict[str, torch.Tensor]:
            tiles = list(s.tiles)
            emb = model.embed_tiles(tiles)
            alone = torch.cat([model.embed_tiles([t]) for t in tiles])
            tt = model._tt
            x, _ = tt.run(tt.embed(to_pixels(tiles)))
            return {"emb": emb, "alone": alone, "tokens": to_host(tt.final_norm(x)).float()}

        yield run


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    """The metrics of test_e2e_device.py, of `out` against ref_fp32 tokens. A reference has no batched embedding of
    its own, so its embedding is the upstream pooling of its tokens; batch_vs_single exists for the device only."""
    r = ref["tokens"]
    d = r.shape[-1]
    emb = out["emb"] if "emb" in out else pool(out["tokens"])
    m = {"cls_cosine": worst(cosine(emb[:, :d], r[:, 0]).tolist(), "min"),
         "embedding_cosine": worst(cosine(emb, pool(r)).tolist(), "min"),
         "patch_cosine_mean": worst(cosine(out["tokens"][:, 1:], r[:, 1:]).mean(-1).tolist(), "min")}
    if "alone" in out:
        m["batch_vs_single_embedding_cosine"] = worst(cosine(emb, out["alone"]).tolist(), "min")
    return m


def synthetic_split(split: str) -> Split:
    n = 1 if split == "sample" else 3
    return Split(split, tuple(f"x{i}" for i in range(n)), (np.zeros((1,), np.uint8),) * n)


def synthetic_outputs(split: str) -> dict[str, torch.Tensor]:
    g, n = torch.Generator().manual_seed(0), len(synthetic_split(split).names)
    tokens = torch.randn(n, 5, 16, generator=g)
    return {"tokens": tokens, "emb": pool(tokens), "alone": pool(tokens)}
