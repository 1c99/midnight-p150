"""Run the host slide pipeline on one WSI and write the evidence: eval/slide/<name>.json and a thumbnail overlay.

  python code/scripts/tile_slide.py data/wsi/CMU-1.svs [--read 256]
Times are host wall seconds on this Mac (tiffslide decode, 4 torch threads), not a p150 number.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tiffslide
from PIL import ImageDraw

from tt_midnight.host.slide import batches, tile_grid, tissue_mask

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("slide")
ap.add_argument("--read", type=int, default=256, help="tiles to read + normalise for the host throughput line")
args = ap.parse_args()
path = Path(args.slide)
h = hashlib.sha256()
with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
slide = tiffslide.TiffSlide(str(path))
t = time.perf_counter()
grid = tile_grid(slide)
grid_s = time.perf_counter() - t
n = min(args.read, len(grid.tiles))
t = time.perf_counter()
done = sum(px.shape[0] for _, px in batches(slide, grid, grid.tiles[:n], batch_size=32))
read_s = time.perf_counter() - t
out = {"slide": path.name, "sha256": h.hexdigest(), "dimensions": slide.dimensions, "levels": slide.level_count,
       "level_downsamples": [round(d, 3) for d in slide.level_downsamples], "mpp": grid.mpp, "read_px_l0": grid.read_px,
       "otsu_threshold": grid.threshold, "grid_candidates": grid.candidates, "tissue_tiles": len(grid.tiles),
       "tissue_fraction_mean": round(float(np.mean([x.tissue for x in grid.tiles])), 4),
       "host_grid_s": round(grid_s, 2), "host_read_tiles": done, "host_read_s": round(read_s, 2),
       "host_tiles_per_s": round(done / read_s, 1), "note": "host Mac wall time, tiffslide JPEG decode, not a p150 number"}
ev = ROOT / "eval" / "slide"
ev.mkdir(parents=True, exist_ok=True)
(ev / f"{path.stem}.json").write_text(json.dumps(out, indent=1) + "\n")
mask, scale, _ = tissue_mask(slide, thumb_px=1024)
thumb = slide.get_thumbnail((mask.shape[1], mask.shape[0])).convert("RGB")
d = ImageDraw.Draw(thumb)
for tile in grid.tiles:
    x, y, s = tile.x / scale, tile.y / scale, grid.read_px / scale
    d.rectangle([x, y, x + s, y + s], outline=(0, 160, 0))
thumb.save(ev / f"{path.stem}.tiles.jpg", quality=80)
print(json.dumps(out))
