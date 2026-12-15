"""Per-stage fp32 goldens for sample tiles cut from one WSI by the host pipeline.

  python code/scripts/make_goldens.py data/wsi/CMU-1.svs
Writes code/tt_midnight/samples/<name>.png (the 224 px tile, CC0 like the slide), the tensors to
data/goldens/<name>.midnight.safetensors and their sha256 to code/tt_midnight/tests/goldens/manifest.json.
Samples: the tissue tiles at 1/4, 1/2 and 3/4 of the grid order, so they spread across the slide.
Each sample also runs the device weight layout in fp32 torch (stage_check.host_emulation) against its goldens; the
worst stage PCC lands in the manifest, and a stage under stage_check.HOST_PCC stops the script.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tiffslide
import torch
import transformers
from PIL import Image
from safetensors.torch import save_file

from tt_midnight import goldens
from tt_midnight.host.preprocess import to_pixels
from tt_midnight.host.slide import read_tile, tile_grid
from tt_midnight.reference import midnight
from tt_midnight.stage_check import host_emulation
from tt_midnight.tt.weights import LazyState

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("slide")
args = ap.parse_args()
slide = tiffslide.TiffSlide(args.slide)
grid = tile_grid(slide)
picks = [grid.tiles[int(len(grid.tiles) * q)] for q in (0.25, 0.5, 0.75)]
model = midnight.build_model(weights="midnight")
sd = LazyState(midnight.weights_file())
by_name = {}
goldens.tensor_dir().mkdir(parents=True, exist_ok=True)
for k, tile in enumerate(picks):
    name = f"cmu1_t{k}"
    rgb = read_tile(slide, grid, tile)
    png = ROOT / "code" / "tt_midnight" / "samples" / f"{name}.png"
    Image.fromarray(rgb).save(png)
    px = to_pixels([np.asarray(Image.open(png).convert("RGB"))])
    s = midnight.stages(model, px)
    s["input"] = px
    s = {k2: v.clone().contiguous() for k2, v in s.items()}
    emu = host_emulation(sd, s)
    if emu["failures"]:
        raise SystemExit(f"{name}: the device weight layout does not reproduce the reference: {emu['failures']}")
    path = goldens.tensor_dir() / f"{name}.midnight.safetensors"
    save_file(s, str(path))
    by_name[name] = {
        "name": name, "file": path.name, "file_sha256": goldens.sha256(path),
        "png_sha256": goldens.sha256(png), "slide": Path(args.slide).name, "x": tile.x, "y": tile.y,
        "tissue": round(tile.tissue, 4), "stages": len(s), "embedding_norm": float(s["embedding"].norm()),
        "host_emulation_min_pcc": min(m["pcc"] for m in emu["stages"].values())}
    print(name, tile, path.stat().st_size // 2**20, "MiB", flush=True)
manifest = {"slide_sha256": json.loads((ROOT / "eval/slide/CMU-1.json").read_text())["sha256"],
            "weights": {"repo": midnight.MIDNIGHT_REPO, "revision": midnight.MIDNIGHT_REVISION},
            "transformers": transformers.__version__, "torch": torch.__version__,
            "samples": [by_name[n] for n in sorted(by_name)]}
goldens.MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
if transformers.__version__ != midnight.TRANSFORMERS_VERSION:
    print(f"warning: transformers {transformers.__version__}, the reference pins {midnight.TRANSFORMERS_VERSION}")
