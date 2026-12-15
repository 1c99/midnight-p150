"""Whole-slide image -> batches of model tiles on the host: tissue mask, tile grid at the model's mpp, read, batch.

Tissue: Otsu threshold on HSV saturation of a thumbnail (floor SAT_FLOOR, so a blank slide yields no tissue).
Tiling: non-overlapping squares of `read_px` level-0 pixels, read_px = 224 * 0.5 / slide_mpp; within 2 % of the
target mpp the native pixels are read with no resample (CMU-1: 0.499 mpp -> 224 px). Otherwise the region is read
at the best pyramid level and resized to 224 with PIL bilinear (the upstream card names the mpp, not a resampler).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from tt_midnight.host.preprocess import to_pixels
from tt_midnight.reference.arch import MIDNIGHT

SAT_FLOOR = 20
THUMB_PX = 2048
MPP_TOLERANCE = 0.02


@dataclass(frozen=True)
class Tile:
    x: int  # level-0 top-left
    y: int
    tissue: float  # fraction of the tile footprint the mask calls tissue


@dataclass
class Grid:
    mpp: float
    read_px: int
    candidates: int
    threshold: int
    tiles: list[Tile] = field(default_factory=list)


def slide_mpp(slide) -> float:
    p = slide.properties
    for k in ("tiffslide.mpp-x", "openslide.mpp-x"):
        if p.get(k):
            return float(p[k])
    raise ValueError("slide has no mpp-x property; cannot tile at a physical resolution")


def read_size_l0(mpp: float, target_mpp: float, size: int) -> int:
    if abs(mpp - target_mpp) <= MPP_TOLERANCE * target_mpp:
        return size
    return int(round(size * target_mpp / mpp))


def otsu(values: np.ndarray) -> int:
    hist = np.bincount(values.ravel().astype(np.uint8), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu[-1] * w0 - mu) ** 2 / (w0 * (1 - w0))
    return int(np.nanargmax(between))


def tissue_mask(slide, thumb_px: int = THUMB_PX) -> tuple[np.ndarray, float, int]:
    """(mask, level-0 pixels per mask pixel, threshold) from a thumbnail no larger than thumb_px on its long side."""
    w, h = slide.dimensions
    scale = max(w, h) / thumb_px if max(w, h) > thumb_px else 1.0
    thumb = np.asarray(slide.get_thumbnail((int(w / scale), int(h / scale))).convert("RGB"), dtype=np.int16)
    scale = w / thumb.shape[1]
    mx, mn = thumb.max(-1), thumb.min(-1)
    sat = np.where(mx > 0, (mx - mn) * 255 // np.maximum(mx, 1), 0).astype(np.uint8)
    t = max(otsu(sat), SAT_FLOOR)
    return sat > t, scale, t


def tile_grid(slide, mpp: float = MIDNIGHT.mpp, size: int = MIDNIGHT.img, min_tissue: float = 0.5) -> Grid:
    smpp = slide_mpp(slide)
    rp = read_size_l0(smpp, mpp, size)
    mask, scale, t = tissue_mask(slide)
    w, h = slide.dimensions
    grid = Grid(mpp=smpp, read_px=rp, candidates=(w // rp) * (h // rp), threshold=t)
    for y in range(0, h - rp + 1, rp):
        for x in range(0, w - rp + 1, rp):
            m = mask[int(y / scale):int(np.ceil((y + rp) / scale)), int(x / scale):int(np.ceil((x + rp) / scale))]
            frac = float(m.mean()) if m.size else 0.0
            if frac >= min_tissue:
                grid.tiles.append(Tile(x, y, frac))
    return grid


def read_tile(slide, grid: Grid, tile: Tile, size: int = MIDNIGHT.img) -> np.ndarray:
    if grid.read_px == size:
        img = slide.read_region((tile.x, tile.y), 0, (size, size))
    else:
        level = slide.get_best_level_for_downsample(grid.read_px / size)
        ds = slide.level_downsamples[level]
        n = int(round(grid.read_px / ds))
        img = slide.read_region((tile.x, tile.y), level, (n, n)).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img.convert("RGB") if hasattr(img, "convert") else img, dtype=np.uint8)[..., :3]


def batches(slide, grid: Grid, tiles: list[Tile], batch_size: int = 32):
    """Yield (tiles, (n, 3, 224, 224) normalised pixels) in order."""
    for i in range(0, len(tiles), batch_size):
        chunk = tiles[i:i + batch_size]
        yield chunk, to_pixels([read_tile(slide, grid, t) for t in chunk])
