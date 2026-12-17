# Python API: Midnight-12k (kaiko-ai/midnight) on Blackhole

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


Use this API from Python code (a slide pipeline, a notebook, a feature-extraction job). You do not need the HTTP server: the server calls `Midnight.embed_tiles` on one tile per request.

## Install

The `tt` backend needs an environment that already has `ttnn` (a tt-metal `python_env` at `18b718f8cc9c9f15ecec754e28489d1dc915dd81`, v0.81.0-rc1, or the tt-model container). The `cpu` backend needs only PyTorch and transformers. From the root of the model repository (the directory that holds `pyproject.toml` and `code/`):

```bash
pip install -e .                        # the Python API
pip install -e ".[server,test,eval]"    # + the HTTP server, the tests and the parquet reader of the e2e tiles
```

| You want to run | Extras |
|---|---|
| the Python API | none |
| the HTTP server (`tt_midnight.server.app`, see `SERVING.md`) | `server` |
| host tests (no device): `python -m pytest -q code/tt_midnight/tests -m "not device"` | `server,test` |
| device tests: `python -m pytest -q -m device code/tt_midnight/tests` | `test,eval` |

## Quickstart

```python
import numpy as np
from PIL import Image
from tt_midnight.api import Midnight
from tt_midnight.tt.device import open_p150

tile = np.asarray(Image.open("code/tt_midnight/samples/cmu1_t0.png").convert("RGB"))   # 224 x 224 at 0.5 mpp, CC0
with open_p150() as device:
    model = Midnight(backend="tt", profile="accurate", device=device)
    emb = model.embed_tiles([tile])                  # (1, 3072) fp32: [CLS | mean of the 256 patch tokens]
    tiles, embs = model.embed_slide("slide.svs")     # host tiling at 0.5 mpp, (n_tiles, 3072)
```

`examples/quickstart.py` runs this on the shipped sample and writes `examples/output/quickstart.json`; `--backend cpu` runs the fp32 reference on any machine.

## `Midnight(backend="tt", profile="accurate", device=None)`

| argument | meaning |
|---|---|
| `backend` | `tt` (the TTNN encoder on the open `device`) or `cpu` (fp32 transformers `Dinov2Model` reference) |
| `profile` | `fast` (bfloat8_b block matmul weights except fc2, HiFi3 matmuls) or `accurate` (bf16 weights, HiFi4); both run attention and LayerNorm at HiFi4 with fp32 accumulation and keep the residual stream in fp32 |
| `device` | an open device (`tt_midnight.tt.device.open_p150()`); the caller owns opening and closing it |

Weights: `kaiko-ai/midnight` at the pinned revision (`Midnight.DEFAULT_REVISION`), read from `$MIDNIGHT_WEIGHTS`, else `$MIDNIGHT_DATA/weights/midnight/model.safetensors`, else downloaded from the Hub. A local file must have the pinned file's sha256 (`MIDNIGHT_SHA256` in `tt_midnight.reference.midnight`); any other file raises `ValueError`.

| method | input | output |
|---|---|---|
| `embed(pixels)` | `(N, 3, 224, 224)` normalised fp32 (mean = std = 0.5) | `(N, 3072)` fp32: CLS and the patch-token mean after the final LayerNorm |
| `embed_tiles(tiles)` | list of `(224, 224, 3)` uint8 RGB at 0.5 mpp | `(N, 3072)` |
| `embed_slide(path, batch_size=32, min_tissue=0.5)` | a WSI that tiffslide opens | `(tiles, (n, 3072))`, Otsu tissue mask, 0.5 mpp grid |

A non-finite embedding raises `FloatingPointError`. Pixels of another size raise `ValueError`. The first 1536 values are the CLS token; use `emb[:, :1536]` where a CLS-only embedding is wanted.

## Throughput

`tt_midnight.tt.trace.TracedEncoder(model._tt)` captures the encoder for one batch size as a metal trace (fast dispatch, `open_p150(trace_region_size=64 << 20)`); `run_cols(im2col(pixels))` replays it and returns the embedding rows. `code/scripts/bench.py` measures tiles/s per batch size and checks the traced output against the eager call.

Research use only. Not a medical device.
