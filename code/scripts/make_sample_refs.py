"""Write code/tt_midnight/samples/<name>.reference.json: the fp32 CPU reference embedding of each shipped sample tile.

    PYTHONPATH=code python code/scripts/make_sample_refs.py

The server smoke test compares a served /predict against it.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image

from tt_midnight.host.preprocess import to_pixels
from tt_midnight.reference import midnight

SAMPLES = Path(midnight.__file__).resolve().parents[1] / "samples"

torch.set_num_threads(8)
model = midnight.build_model(weights="midnight")
for png in sorted(SAMPLES.glob("cmu1_t*.png")):
    tile = np.asarray(Image.open(png).convert("RGB"))
    emb = midnight.embed(model, to_pixels([tile]))[0]
    ref = {"input": {"file": png.name, "sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
                     "source": "openslide-testdata CMU-1.svs (CC0-1.0)"},
           "weights": {"repo": midnight.MIDNIGHT_REPO, "revision": midnight.MIDNIGHT_REVISION},
           "backend": "cpu (transformers Dinov2Model, torch.float32)", "torch": torch.__version__,
           "transformers": transformers.__version__,
           "embedding": {"dim": int(emb.numel()), "layout": "[CLS | mean of the 256 patch tokens]",
                         "norm": float(emb.norm()), "values": [float(v) for v in emb]}}
    out = png.with_suffix(".reference.json")
    out.write_text(json.dumps(ref, indent=1) + "\n")
    print(out.name, round(ref["embedding"]["norm"], 4))
