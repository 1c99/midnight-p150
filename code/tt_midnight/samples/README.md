# Samples

> **Release v0.2.** The `*.reference.json` files described here are not in this release. Accuracy check v2
> results are in `docs/ACCURACY.md`.


Three 224 x 224 RGB tiles at 0.5 microns per pixel and what the fp32 CPU reference returns for each. The server smoke
test, the trace and end-to-end device tests and `examples/quickstart.py` read them.

| file | source | licence | sha256 |
|---|---|---|---|
| `cmu1_t0.png` | openslide-testdata `CMU-1.svs`, level 0, tile at x 31136, y 9184 | CC0-1.0 | `b7caf87c025a8056da1a08403308eb6d14b65a3695df1e3a0ca4a72327abf258` |
| `cmu1_t1.png` | openslide-testdata `CMU-1.svs`, level 0, tile at x 11872, y 15680 | CC0-1.0 | `385c37372a308711689f86dbb9ab6c5fc208df8c300f71e05df1a235ca81e073` |
| `cmu1_t2.png` | openslide-testdata `CMU-1.svs`, level 0, tile at x 3136, y 22624 | CC0-1.0 | `13eba58bf613a2538a5a5a26f71089f81a10a2a7fe6eee59969ae684dbeba68b` |

The host slide pipeline (Otsu tissue mask, 0.5 mpp grid) cut the tiles from the slide; `code/scripts/make_goldens.py`
wrote them. No pixels were changed after the cut.

Each `<name>.reference.json` holds the 3072-value embedding (`[CLS | mean of the 256 patch tokens]` after the final
LayerNorm) of the fp32 CPU reference (transformers 5.12.1 `Dinov2Model`, torch 2.11.0+cpu) on `kaiko-ai/midnight` at
`adc6b15679c981cce6f9b018bbad09d16eeeda9f`, written by `code/scripts/make_sample_refs.py`. The smoke test compares a
served `/predict` against it.

Research use only. These samples and outputs are not for diagnosis.
