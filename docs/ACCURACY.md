# Midnight-12k on Tenstorrent p150a: accuracy

Port verdict: **PASS**. `accurate`: 9 PASS, 3 NOT-GATED; `fast`: 9 PASS, 3 NOT-GATED.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-15, port code at `9b723fb`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data.
- Metrics by type: similarity: `cls_cosine`, `embedding_cosine`, `patch_cosine_mean`; out_of_envelope: `batch_vs_single_embedding_cosine`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `9b723fb`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

`fast` uses bfloat8_b (bfp8) block weights, which are less precise than bf16 by design. A `fast` row outside the bf16 envelope keeps its FAIL; the note says whether `accurate` passes the same row.

## `accurate` profile

9 PASS, 3 NOT-GATED.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | cls_cosine | 0.99998 | 2.035e-05 | 7.54e-05 | 0.0001231 | PASS |  |
| sample | embedding_cosine | 0.99998 | 2.003e-05 | 7.266e-05 | 0.000119 | PASS |  |
| sample | patch_cosine_mean | 0.999854 | 0.000146 | 0.0005571 | 0.0008457 | PASS |  |
| sample | batch_vs_single_embedding_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |
| gate | cls_cosine | 0.999921 | 7.866e-05 | 0.0007017 | 0.001062 | PASS |  |
| gate | embedding_cosine | 0.99992 | 7.988e-05 | 0.0007808 | 0.001181 | PASS |  |
| gate | patch_cosine_mean | 0.998708 | 0.001292 | 0.01066 | 0.016 | PASS |  |
| gate | batch_vs_single_embedding_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |
| heldout | cls_cosine | 0.99971 | 0.0002896 | 0.001412 | 0.002128 | PASS |  |
| heldout | embedding_cosine | 0.999712 | 0.0002885 | 0.001475 | 0.002223 | PASS |  |
| heldout | patch_cosine_mean | 0.995227 | 0.004773 | 0.009684 | 0.01454 | PASS |  |
| heldout | batch_vs_single_embedding_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |

## `fast` profile

9 PASS, 3 NOT-GATED.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | cls_cosine | 0.999953 | 4.712e-05 | 7.54e-05 | 0.0001231 | PASS |  |
| sample | embedding_cosine | 0.999954 | 4.592e-05 | 7.266e-05 | 0.000119 | PASS |  |
| sample | patch_cosine_mean | 0.999854 | 0.0001459 | 0.0005571 | 0.0008457 | PASS |  |
| sample | batch_vs_single_embedding_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |
| gate | cls_cosine | 0.999875 | 0.0001252 | 0.0007017 | 0.001062 | PASS |  |
| gate | embedding_cosine | 0.999883 | 0.0001169 | 0.0007808 | 0.001181 | PASS |  |
| gate | patch_cosine_mean | 0.998664 | 0.001336 | 0.01066 | 0.016 | PASS |  |
| gate | batch_vs_single_embedding_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |
| heldout | cls_cosine | 0.999778 | 0.0002221 | 0.001412 | 0.002128 | PASS |  |
| heldout | embedding_cosine | 0.999786 | 0.0002138 | 0.001475 | 0.002223 | PASS |  |
| heldout | patch_cosine_mean | 0.99724 | 0.00276 | 0.009684 | 0.01454 | PASS |  |
| heldout | batch_vs_single_embedding_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |

## Notes

1. NOT-GATED: These rows compare the p150a's batch run with its single-tile run, not with fp32, so they are reported but not judged. Recorded reason: not a comparison with ref_fp32 (`eval/gates_v2.metrics.json`: compares the device's batched embedding with the device's per-tile embedding (batch against single run), not an output with ref_fp32; reported, not a v2 gate).

## Code after the run

This run used the code at commit `9b723fb`. The code changed after the run. On the same card, every device output of both profiles (126 outputs per profile) is bit-identical before (`dc32526`) and after (`440dc37`) the change, so the result still holds ([`bitcheck/`](../packaging/evidence/p150/wavefive-r7-9700x/bitcheck/README.md)).

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)
- [`eval/gates_v2.metrics.json`](../eval/gates_v2.metrics.json)
- [`bitcheck/`](../packaging/evidence/p150/wavefive-r7-9700x/bitcheck/)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run needs this port installed in the tt-metal Python environment and a p150a. The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`. The references ran with torch `2.11.0+cpu`.

`refs` also needs the weights and the NCT-CRC-HE tiles of the `gate` and `heldout` splits. Before it, from the repository
root, install the `eval` extra (`pip install -e ".[eval]"`) and run `bash code/scripts/fetch_samples.sh` (942 MB).
`refs` stops with `not the canonical environment` unless the variables below are set, torch reports AVX2 and 8 threads,
and the torch version is `2.11.0+cpu`.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python code/scripts/cleanroom_v2.py refs     # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device   # every profile on the p150a, then the scores
python code/scripts/cleanroom_v2.py score    # the verdicts again, from the saved outputs
```

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped: compare the ones you recompute with the sha256 values in the manifest.
