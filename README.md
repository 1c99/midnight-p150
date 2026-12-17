**Research use only. Not a medical device. Not for diagnosis or treatment.**

# Midnight-12k on Tenstorrent p150a

kaiko.ai's Midnight-12k pathology tile encoder running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend, a whole-slide tiling pipeline and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/midnight-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/midnight-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Embeds one 224 x 224 H&E tile at 0.5 microns per pixel into a 3072-value embedding: the CLS token and the mean of the 256 patch tokens after the final LayerNorm, concatenated, as the upstream card recommends.
- Tiles a whole slide on the host (tiffslide, Otsu tissue mask, 0.5 mpp grid) and embeds every tissue tile (`embed_slide`).
- Runs the TTNN port on the p150a (`tt`) or the fp32 transformers reference on any CPU (`cpu`), in two precision profiles: `fast` (bfloat8_b block weights except fc2, HiFi3) and `accurate` (bf16, HiFi4, the card default). Both keep the residual stream in fp32.
- Serves `POST /predict` (one tile per request), `GET /health` and `GET /info` with FastAPI.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Encoder, device trace replay, batch 1 (p50, N=50) | 20.9 | 23.3 | ms |
| Encoder, device trace replay, batch 64 (p50, N=50) | 629.1 | 751.6 | ms |
| Encoder throughput, device trace replay, batch 64 (batch / p50) | 101.7 | 85.1 | tiles/s |
| Python `Midnight.embed_tiles`, eager, batch 1 (p50, N=50) | 21.6 | 23.7 | ms |
| Served `POST /predict`, client wall (p50, N=50) | 25.5 | 27.9 | ms |

Source: [`speed_table.accurate.json`](packaging/evidence/p150/wavefive-r7-9700x/speed_table.accurate.json), [`speed_table.fast.json`](packaging/evidence/p150/wavefive-r7-9700x/speed_table.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/midnight-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row with its N, p90 and evidence file: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/midnight-p150
cd midnight-p150
pip install -e ".[server]"
```

**Run.**

```python
import numpy as np
from PIL import Image
from tt_midnight.api import Midnight

tile = np.asarray(Image.open("code/tt_midnight/samples/cmu1_t0.png").convert("RGB"))
model = Midnight(backend="cpu", profile="accurate")   # backend="tt", device=open_p150() on a p150a
print(model.embed_tiles([tile]).shape)                # (1, 3072)
```

**Serve.**

```bash
MIDNIGHT_BACKEND=tt python -m uvicorn --port 20000 --lifespan on tt_midnight.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 12 | 9 | 0 | 0 | 3 | 0 |
| `fast` | 12 | 9 | 0 | 0 | 3 | 0 |

Port verdict: **PASS** (no row failed, and at least one passed). Scored on 2026-12-15 on the WAVEFIVE p150a, code at `9b723fb`.

Rows that did not pass:

- 3 `accurate` and 3 `fast` rows: **NOT-GATED**. These rows compare the p150a's batch run with its single-tile run, not with fp32, so they are reported but not judged. Recorded reason: not a comparison with ref_fp32 (`eval/gates_v2.metrics.json`: compares the device's batched embedding with the device's per-tile embedding (batch against single run), not an output with ref_fp32; reported, not a v2 gate). Measured value: batch_vs_single_embedding_cosine 1.

This run used the code at commit `9b723fb`. The code changed after the run. On the same card, every device output of both profiles (126 outputs per profile) is bit-identical before (`dc32526`) and after (`440dc37`) the change, so the result still holds ([`bitcheck/`](packaging/evidence/p150/wavefive-r7-9700x/bitcheck/README.md)).

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `9b723fb`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

## Limitations

- Research use only. Embeddings are features for research probes and aggregators, not a diagnosis.
- Input is one 224 x 224 RGB tile at 0.5 microns per pixel. Tiles of another size raise `ValueError`.
- `POST /predict` takes one tile per request. Batches run through the Python API (`embed_tiles`, `embed_slide`).
- No task evaluation ran on the device. Downstream accuracy is the upstream card's.
- One p150a host. Speed: 2026-12-10. Accuracy check v2: 2026-12-15. Bit check: 2026-12-17. The ttsim simulator was not run.

## Citation

Cite the Midnight paper: M. Karasikov, J. van Doorn, N. Känzig et al.,
[Training state-of-the-art pathology foundation models with orders of magnitude less data](https://arxiv.org/abs/2504.05186),
arXiv:2504.05186 (2025).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  [kaiko-ai/midnight](https://huggingface.co/kaiko-ai/midnight) at commit
  `adc6b15679c981cce6f9b018bbad09d16eeeda9f` from Hugging Face the first time it runs.
- **Upstream terms.** Midnight-12k is released by kaiko.ai under the MIT licence
  ([model card](https://huggingface.co/kaiko-ai/midnight); Karasikov et al. 2025, arXiv:2504.05186). Your use of
  the weights is governed by those terms.
- **Download.** The repository is not gated, so no token is required. If you prefer an authenticated download, or
  your network requires one, log in with your own account first:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token
  hf download kaiko-ai/midnight --revision adc6b15679c981cce6f9b018bbad09d16eeeda9f
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The three sample tiles are cut from the openslide-testdata slide CMU-1.svs, CC0-1.0. The NCT-CRC-HE
  evaluation tiles (CC BY 4.0) are not redistributed. See [NOTICE](NOTICE) and
  `code/tt_midnight/samples/README.md`.
