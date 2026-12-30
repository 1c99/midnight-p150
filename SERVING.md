# Serving Midnight-12k (kaiko-ai/midnight) on Blackhole with tt-model-manager

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


This repo is the authoring source of the tt-model container package `1c99/midnight-p150` (`kind: tt-dit-server`, schema 5.1): `tt-model.yaml` is the manifest, `code/` the port, and `code/tt_midnight/server/app.py` the ASGI app uvicorn runs. Weights are a pinned pointer, never baked into the image.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1), unmodified |
| weights | `kaiko-ai/midnight` @ `adc6b15679c981cce6f9b018bbad09d16eeeda9f`, file `model.safetensors` (1.14B parameters, fp32, 4.5 GB), MIT, not gated |
| app | `tt_midnight.server.app:app` (uvicorn; the ASGI lifespan loads the weights, opens the device and uploads them) |
| device recipe | `ttnn.open_device(device_id, l1_small_size=32768)`; `TT_DISPATCH_CORE_TYPE` `auto` (the default on a card: worker dispatch and an 11 x 10 grid, with a warning, because the pinned tt-metal has no Blackhole ETH-dispatch patch), `worker` or `eth` (`code/tt_midnight/tt/device.py`) |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |
| backends | `MIDNIGHT_BACKEND=tt` (pinned in the manifest) or `cpu` (the fp32 transformers reference, for hosts without a device) |

## 1. Run on the host (no Docker)

### 1.1 Any machine, `cpu` backend

The smoke test reads `code/tt_midnight/samples/cmu1_t0.reference.json`, which this release does not ship. Without it the
test stops with `FileNotFoundError` after `/predict`, before the malformed-request checks. `code/scripts/make_sample_refs.py` (in the GitHub repository) writes
the file with the fp32 CPU reference (it needs the weights and downloads them if they are not there). Sections 1.2 and 2
run the same smoke test, so they need the file too.

```bash
pip install -e ".[server,test]"
python code/scripts/make_sample_refs.py
MIDNIGHT_BACKEND=cpu python -m uvicorn --host 127.0.0.1 --port 20102 --lifespan on tt_midnight.server.app:app &
S=$!
python code/tt_midnight/server/smoke_test.py --url http://127.0.0.1:20102 --wait 600 --expect-backend cpu
R=$?; kill -TERM $S; wait $S; echo exit=$R
```

### 1.2 One p150

```bash
pip install -e ".[server,test,eval]"       # into a tt-metal python_env at the pin
export MIDNIGHT_DATA=<dir with weights/midnight/model.safetensors, goldens/ and nct/data>
python code/scripts/make_sample_refs.py    # once; the smoke test below reads its output
python -m pytest -q -m device code/tt_midnight/tests    # the trace tests run; the v1 accuracy tests are skipped
MIDNIGHT_BACKEND=tt MIDNIGHT_PROFILE=accurate \
  python -m uvicorn --host 127.0.0.1 --port 20102 --lifespan on tt_midnight.server.app:app &
S=$!
python code/tt_midnight/server/smoke_test.py --url http://127.0.0.1:20102 --wait 1800 --expect-backend tt --profile accurate
R=$?; kill -TERM $S; wait $S; echo exit=$R    # bench.py needs the p150 and port 20102, so stop the server first
python code/scripts/bench.py --profile fast --batches 1 4 8 16 32 64 --out speed_table.fast.json
python code/scripts/bench.py --profile accurate --batches 1 4 8 16 32 64 --out speed_table.accurate.json
```

Fast dispatch is required for the trace rows of `bench.py` (leave `TT_METAL_SLOW_DISPATCH_MODE` unset). A process that has opened the p150 holds it until it exits, so start a server in its own process, never from one that has opened the device. The card's speed rows come from these commands on a p150a (`packaging/evidence/p150/wavefive-r7-9700x/`); the device-test logs are not part of this release.

### 1.3 Batching

`POST /predict` takes one tile. `Midnight.embed_tiles(tiles)` and `Midnight.embed_slide(path, batch_size=32)` run a batch of tiles in one device call; attention runs over the whole batch in one call.

## 2. Package, serve (Docker)

```bash
TTM=<tt-model-manager checkout>
$TTM/.venv/bin/python -c "from tt_kernel.container_manifest import load_container_manifest as L; m=L('tt-model.yaml', check_sources=True); p=m.resolve_profile(); print('VALID', m.name, m.kind, p.hardware, p.mesh_device)"
tt-model package --container tt-model.yaml --out <out>
bash code/scripts/container_smoke.sh <out>/midnight-p150 20000 --profile accurate
```

The `build_info.json` in the GitHub repository was written before the container image was built, so it records
`image: null`. The published Hugging Face package `1c99/midnight-p150` holds an image built on 2026-12-20 from release
0.2.2's `code/`; release 0.2.3 adds only `__version__` to `tt_midnight` and a note in `code/scripts/README.md`. The `build_info.json` of that package records the
image.

## 3. Endpoints

| method, path | body | answer |
|---|---|---|
| `GET /health` | | `{"status": "ok"}` once the model is on the device, 503 before |
| `GET /info` | | model, backend, profile, weights repo and revision, output layout |
| `POST /predict` | `{"image": "<base64 PNG or JPEG, 224 x 224 RGB at 0.5 mpp>"}` | `{"model", "backend", "profile", "embedding": [3072], "embedding_norm", "timing_ms": {"decode", "lock_wait", "model_call", "total"}}` |

`embedding` is the CLS token (first 1536 values) and the mean of the 256 patch tokens (last 1536 values) after the final LayerNorm. Errors: 400 for a body that is not base64, not PNG or JPEG, or not 224 x 224; 413 over 4 MiB; 500 for a non-finite embedding. Requests run one at a time on the device (a lock).

Research use only. Not a medical device.
