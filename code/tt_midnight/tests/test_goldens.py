import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from tt_midnight import goldens
from tt_midnight.host.preprocess import to_pixels
from tt_midnight.reference.midnight import pool

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
ENTRIES = json.loads(goldens.MANIFEST.read_text())["samples"]


def test_manifest_pins_the_weights_and_sample_pngs():
    from tt_midnight.reference.midnight import MIDNIGHT_REVISION

    m = json.loads(goldens.MANIFEST.read_text())
    assert m["weights"]["revision"] == MIDNIGHT_REVISION
    assert len(ENTRIES) >= 3
    for e in ENTRIES:
        assert goldens.sha256(SAMPLES / f"{e['name']}.png") == e["png_sha256"]


@pytest.mark.parametrize("e", ENTRIES, ids=lambda e: e["name"])
def test_golden_tensors_match_their_png_and_chain(e):
    if not (goldens.tensor_dir() / e["file"]).exists():
        pytest.skip("golden tensors not generated (code/scripts/make_goldens.py)")
    g = goldens.load(e["name"])
    torch.testing.assert_close(g["input"], to_pixels([np.asarray(Image.open(SAMPLES / f"{e['name']}.png").convert("RGB"))]))
    x = g["embeddings"]
    for i in range(40):
        x = x + g[f"block{i:02d}.attn"] + g[f"block{i:02d}.mlp"]
        torch.testing.assert_close(x, g[f"block{i:02d}"], rtol=1e-4, atol=1e-3)
        x = g[f"block{i:02d}"]
    torch.testing.assert_close(g["embedding"], pool(g["final_norm"]))
