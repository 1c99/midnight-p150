"""End to end on a device through the production path (`Midnight.embed_tiles`, one batched call per split), scored
against the fp32 CPU reference (transformers Dinov2Model) of the same weights, with the gates of
`test_e2e_device.gates.json`.

  sample   the shipped cmu1_t0.png alone (batch 1)
  gate     cmu1_t0 + 7 NCT-CRC-HE tiles in one batch of 8
  heldout  cmu1_t1, cmu1_t2 + 14 NCT-CRC-HE tiles in one batch of 16, which never chose a precision

Metrics per split: worst-tile CLS cosine, worst-tile embedding cosine ([CLS | patch mean], 3072), worst-tile mean
patch-token cosine (the device patch tokens come from the same TtMidnight graph), and the worst embedding cosine of
the batched call against each tile run alone. The sample split is a batch of one, so its batch_vs_single gate compares
two calls on the same tile: a run-to-run repeatability check, not a batching check. Needs ttnn, a device, the Midnight weights and, for gate and heldout,
pyarrow and the CRC-VAL-HE-7K parquet shards in $MIDNIGHT_DATA/nct/data. MIDNIGHT_E2E_OUT names a directory for the per-case
result JSON (default: the current directory).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

pytestmark = pytest.mark.device
ttnn = pytest.importorskip("ttnn")

from tt_midnight.api import Midnight  # noqa: E402
from tt_midnight.gates import e2e_verdict, worst  # noqa: E402
from tt_midnight.host.preprocess import to_pixels  # noqa: E402
from tt_midnight.reference.midnight import DATA, build_model  # noqa: E402
from tt_midnight.reference.midnight import pool  # noqa: E402
from tt_midnight.tt.device import open_p150  # noqa: E402
from tt_midnight.tt.model import to_host  # noqa: E402

HERE = Path(__file__).resolve().parent
GATES = json.loads((HERE / "test_e2e_device.gates.json").read_text())
SUBSETS = json.loads((HERE / "e2e_subsets.json").read_text())["splits"]
SAMPLES = HERE.parent / "samples"
PROFILES = ["fast", "accurate"]


def sample_tile(name: str) -> np.ndarray:
    return np.asarray(Image.open(SAMPLES / f"{name}.png").convert("RGB"))


def nct_tiles(rows: list[dict]) -> list[np.ndarray]:
    import pyarrow.parquet as pq

    out, shards = [], {}
    for r in rows:
        if r["shard"] not in shards:
            shards[r["shard"]] = pq.read_table(DATA / "nct" / "data" / r["shard"]).column("image").to_pylist()
        raw = shards[r["shard"]][r["row"]]["bytes"]
        assert hashlib.sha256(raw).hexdigest() == r["sha256"], f"{r['path']}: bytes differ from the pinned subset"
        out.append(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")))
    return out


def split_tiles(split: str) -> tuple[list[str], list[np.ndarray]]:
    if split == "sample":
        return ["cmu1_t0"], [sample_tile("cmu1_t0")]
    s = SUBSETS[split]
    return s["samples"] + [r["path"] for r in s["nct"]], [sample_tile(n) for n in s["samples"]] + nct_tiles(s["nct"])


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)


@pytest.fixture(scope="module")
def device():
    with open_p150() as d:
        yield d


@pytest.fixture(scope="module")
def reference():
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    m = build_model(weights="midnight")
    cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def tokens(names, tiles):
        todo = [i for i, n in enumerate(names) if n not in cache]
        if todo:
            out = m(pixel_values=to_pixels([tiles[i] for i in todo])).last_hidden_state
            cache.update({names[i]: out[j] for j, i in enumerate(todo)})
        return torch.stack([cache[n] for n in names])

    return tokens


@pytest.fixture(scope="module", params=PROFILES)
def model(request, device):
    return Midnight(backend="tt", profile=request.param, device=device)


@pytest.mark.parametrize("split", ["sample", "gate", "heldout"])
def test_split(model, reference, split):
    if split != "sample":
        pytest.importorskip("pyarrow")
    names, tiles = split_tiles(split)
    emb = model.embed_tiles(tiles)
    alone = torch.cat([model.embed_tiles([t]) for t in tiles])
    tt = model._tt
    x, _ = tt.run(tt.embed(to_pixels(tiles)))
    tokens = to_host(tt.final_norm(x))
    ref = reference(names, tiles)
    d = ref.shape[-1]
    cls_cos = cosine(emb[:, :d], ref[:, 0])
    emb_cos = cosine(emb, pool(ref))
    patch_cos = cosine(tokens[:, 1:], ref[:, 1:]).mean(-1)
    batch_cos = cosine(emb, alone)
    metrics = {"cls_cosine": worst(cls_cos.tolist(), "min"), "embedding_cosine": worst(emb_cos.tolist(), "min"),
               "patch_cosine_mean": worst(patch_cos.tolist(), "min"),
               "batch_vs_single_embedding_cosine": worst(batch_cos.tolist(), "min")}
    verdict, fail = e2e_verdict(GATES, split, metrics)
    out = Path(os.environ.get("MIDNIGHT_E2E_OUT", "."))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"e2e.{split}.{model.profile}.json").write_text(json.dumps({
        "profile": model.profile, "split": split, "n": len(names), "batch": len(names),
        "weights": {"repo": "kaiko-ai/midnight", "revision": model.DEFAULT_REVISION},
        "simulator": bool(os.environ.get("TT_METAL_SIMULATOR")), "tiles": names, "metrics": metrics,
        "cls_cosine": [round(float(v), 7) for v in cls_cos], "embedding_cosine": [round(float(v), 7) for v in emb_cos],
        "patch_cosine_mean": [round(float(v), 7) for v in patch_cos],
        "batch_vs_single_embedding_cosine": [round(float(v), 7) for v in batch_cos],
        "cls_equals_token_path": bool(torch.equal(emb[:, :d], tokens[:, 0])),
        "device_pool_vs_host_pool_of_device_tokens": round(float(cosine(emb, pool(tokens)).min()), 7),
        "verdict": verdict, "fail": fail},
        indent=1) + "\n")
    if verdict == "XFAIL":
        pytest.xfail(f"target not met (never frozen, threshold unchanged): {fail}")
    assert verdict == "PASS", fail
