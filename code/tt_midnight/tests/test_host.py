from pathlib import Path

import numpy as np
import pytest
import torch

from tt_midnight.host.preprocess import to_pixels
from tt_midnight.host.slide import Tile, batches, otsu, read_size_l0, tile_grid
from tt_midnight.reference.arch import MIDNIGHT

SMALL = Path(__file__).resolve().parents[3] / "data" / "wsi" / "CMU-1-Small-Region.svs"


def test_to_pixels_is_totensor_then_normalize():
    rgb = np.zeros((224, 224, 3), np.uint8)
    rgb[..., 0] = 255
    px = to_pixels([rgb])
    assert px.shape == (1, 3, 224, 224) and px.dtype == torch.float32
    expect = [(1 - MIDNIGHT.mean[0]) / MIDNIGHT.std[0], -MIDNIGHT.mean[1] / MIDNIGHT.std[1],
              -MIDNIGHT.mean[2] / MIDNIGHT.std[2]]
    torch.testing.assert_close(px[0, :, 5, 7], torch.tensor(expect))


def test_to_pixels_rejects_wrong_size():
    with pytest.raises(ValueError):
        to_pixels([np.zeros((256, 256, 3), np.uint8)])


def test_otsu_splits_two_modes():
    v = np.concatenate([np.full(900, 10), np.full(100, 200)]).astype(np.uint8)
    t = otsu(v)
    assert 10 <= t < 200


def test_read_size_tracks_mpp():
    assert read_size_l0(0.499, 0.5, 224) == 224  # within 2 %: read native pixels, no resample
    assert read_size_l0(0.25, 0.5, 224) == 448
    assert read_size_l0(0.2265, 0.5, 224) == 494


@pytest.mark.skipif(not SMALL.exists(), reason="data/wsi/CMU-1-Small-Region.svs not downloaded")
def test_small_region_tiles_are_tissue_and_batch():
    import tiffslide

    slide = tiffslide.TiffSlide(str(SMALL))
    grid = tile_grid(slide, min_tissue=0.5)
    assert grid.mpp == pytest.approx(0.499) and grid.read_px == 224
    assert 0 < len(grid.tiles) < grid.candidates
    assert all(isinstance(t, Tile) and t.tissue >= 0.5 for t in grid.tiles)
    got = list(batches(slide, grid, grid.tiles[:5], batch_size=2))
    assert [len(t) for t, _ in got] == [2, 2, 1]
    tiles, px = got[0]
    assert px.shape == (2, 3, 224, 224) and torch.isfinite(px).all()
