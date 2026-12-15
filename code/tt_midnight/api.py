"""Python API: tile embeddings from the fp32 CPU reference (`cpu`) or the TTNN encoder on one p150 (`tt`).

    from tt_midnight.api import Midnight
    m = Midnight(backend="tt", profile="fast")
    emb = m.embed_tiles(tiles)                  # (N, 3072): [CLS | mean of the 256 patch tokens], the card's embedding
    tiles, emb = m.embed_slide("slide.svs")     # host tiling at 0.5 mpp, then the same embedding per tile
"""

from __future__ import annotations

import functools

import torch

from tt_midnight.host.preprocess import to_pixels
from tt_midnight.reference import midnight
from tt_midnight.reference.arch import MIDNIGHT


class Midnight:
    DEFAULT_REVISION = midnight.MIDNIGHT_REVISION
    DEFAULT_PROFILE = "accurate"

    def __init__(self, backend: str = "tt", profile: str = DEFAULT_PROFILE, device=None, model=None):
        """`model` replaces the encoder with any callable from (N, 3, 224, 224) pixels to (N, E) embeddings (tests)."""
        self.backend, self.profile = backend, profile
        if model is not None:
            self._cpu = model
        elif backend == "cpu":
            self._cpu = functools.partial(midnight.embed, midnight.build_model(weights="midnight"))
        elif backend == "tt":
            from tt_midnight.tt.model import TtMidnight
            from tt_midnight.tt.profiles import PROFILES
            from tt_midnight.tt.weights import LazyState

            self._tt = TtMidnight(device, LazyState(midnight.weights_file()), PROFILES[profile])
        else:
            raise ValueError(f"backend {backend!r}: expected cpu or tt")

    @torch.no_grad()
    def embed(self, pixels: torch.Tensor) -> torch.Tensor:
        """(N, 3, 224, 224) normalised pixels -> (N, 3072) fp32 embeddings."""
        if pixels.shape[1:] != (3, MIDNIGHT.img, MIDNIGHT.img):
            raise ValueError(f"pixels {tuple(pixels.shape)}: expected (N, 3, 224, 224)")
        out = self._cpu(pixels.float()) if hasattr(self, "_cpu") else self._tt.encode(pixels)
        if not torch.isfinite(out).all():
            raise FloatingPointError("non-finite embedding")
        return out

    def embed_tiles(self, tiles) -> torch.Tensor:
        """List of 224 x 224 x 3 uint8 RGB tiles -> (N, 3072)."""
        return self.embed(to_pixels(tiles))

    def embed_slide(self, path: str, batch_size: int = 32, min_tissue: float = 0.5):
        import tiffslide

        from tt_midnight.host.slide import batches, tile_grid

        slide = tiffslide.TiffSlide(path)
        grid = tile_grid(slide, min_tissue=min_tissue)
        out = [self.embed(px) for _, px in batches(slide, grid, grid.tiles, batch_size)]
        return grid.tiles, torch.cat(out) if out else torch.zeros(0, MIDNIGHT.out_dim)
