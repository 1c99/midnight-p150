# code/scripts

| script | purpose | device |
|---|---|---|
| `fetch_samples.sh` | downloads the NCT-CRC-HE CRC-VAL-HE-7K parquet shards (CC BY 4.0, sha256-checked) that the e2e gate and held-out cases read | no |
| `make_e2e_subsets.py` | pins the e2e gate and held-out tiles by shard, row and sha256 (`tests/e2e_subsets.json`) | no |
| `make_goldens.py` | cuts the sample tiles from CMU-1.svs and writes their per-stage fp32 goldens (transformers reference) | no |
| `make_sample_refs.py` | writes `samples/<name>.reference.json`, the fp32 CPU embedding of each shipped tile; the server smoke test reads it | no |
| `stage_pcc.py` | per-stage PCC / NRMSE of one (profile, sample, mode) case on a device: chained, isolated, perturbed (negative control), poison | yes |
| `freeze_gates.py` | freezes one profile's per-stage gates at its first green run; never changes a threshold | no |
| `card_performance.py` | prints the card's per-stage table and negative-control lines from `packaging/evidence/p150/stage/` | no |
| `bench.py` | tiles/s per batch on one p150: trace replay, traced call from host pixels, eager Python call, served `/predict`; p50 / p90 / N, JSON with `--out` | yes |
| `speed_table.py` | prints the throughput rows from `packaging/evidence/p150/wavefive-r7-9700x/speed_table.<profile>.json`; it then exits 1 (also with `--write-card` or `--check`) because this `tt-model.yaml` has no speed-table markers | no |
| `profile_summary.py` | op tables from a device-profiler ops CSV | no |
| `make_demo.py` | renders the sample tiles and their embedding similarity to `media/`, writes `media/ATTRIBUTION.md` | `--backend tt`: yes |
| `container_smoke.sh` | serves one serve profile of the built package, runs `server/smoke_test.py --expect-backend tt` against it, always stops the container it served with `tt-model stop`, refuses to start over an existing container of the same name | yes |
| `tile_slide.py` | runs the host slide pipeline on one WSI | no |
| `cleanroom_v2.py` | accuracy check v2 (`docs/ACCURACY.md`): CPU references, device outputs, verdicts; `cleanroom_v2_port.py` is its Midnight part | `device`: yes |

`card_performance.py`, `freeze_gates.py` and `stage_pcc.py` read v1 gate or golden files that this release does not
ship, so they do not run here. `make_goldens.py` fails at its last step unless the folder
`code/tt_midnight/tests/goldens/` exists, and this release does not ship it.

`source.extra_code` ships `bench.py` and `container_smoke.sh` beside `tt_midnight`, because `SERVING.md` and
`PYTHON.md` run them; the other scripts stay in the repository.
