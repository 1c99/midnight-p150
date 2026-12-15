# Performance

Every number below was measured on 2026-12-10 on the platform below and is read from the JSON files in
[`packaging/evidence/p150/wavefive-r7-9700x/`](../packaging/evidence/p150/wavefive-r7-9700x/). This package was not run on the ttsim simulator.

One p150a in the WAVEFIVE test PC: AMD Ryzen 7 9700X, ASRock B850M, 64 GB DDR5, p150a at PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`, fast dispatch with worker dispatch cores, 11 x 10 compute grid, 1 command queue.

## How the rows are measured

`code/scripts/bench.py` measures every row. Rows are warm: p50 and p90 over N calls after the warm-up calls.
Tiles/s is batch / p50. The tiles are the shipped samples and their flips and rotations. The traced embedding
equals the eager call bit for bit at batch 1, 4, 8, 16, 32 and 64 (the `trace` block of each JSON file).

- `fast`: `speed_table.fast.json`, recorded 2026-12-10T13:11:48Z, 5 warm-up calls, N = 50, worker dispatch, 11x10 grid, 1 command queue, weights `kaiko-ai/midnight@adc6b15679c981cce6f9b018bbad09d16eeeda9f`.
- `accurate`: `speed_table.accurate.json`, recorded 2026-12-10T13:17:41Z, 5 warm-up calls, N = 50, worker dispatch, 11x10 grid, 1 command queue, weights `kaiko-ai/midnight@adc6b15679c981cce6f9b018bbad09d16eeeda9f`.

| path | mode | batch | fast p50 / p90 ms | fast tiles/s | accurate p50 / p90 ms | accurate tiles/s | N |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 1 | 20.9 / 20.9 | 47.9 | 23.3 / 23.3 | 43.0 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 4 | 48.8 / 48.8 | 82.0 | 56.2 / 56.4 | 71.2 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 8 | 92.7 / 93.0 | 86.3 | 106.4 / 107.3 | 75.2 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 16 | 168.6 / 169.5 | 94.9 | 199.3 / 201.0 | 80.3 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 32 | 325.3 / 326.5 | 98.4 | 388.9 / 390.5 | 82.3 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 64 | 629.1 / 632.4 | 101.7 | 751.6 / 755.0 | 85.1 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + embedding readback | trace | 1 | 21.4 / 21.5 | 46.8 | 23.8 / 23.9 | 42.0 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + embedding readback | trace | 4 | 49.6 / 50.2 | 80.6 | 57.2 / 57.5 | 69.9 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + embedding readback | trace | 8 | 94.3 / 94.7 | 84.8 | 108.5 / 109.0 | 73.8 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + embedding readback | trace | 16 | 176.3 / 205.1 | 90.8 | 202.9 / 204.1 | 78.9 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + embedding readback | trace | 32 | 330.9 / 332.5 | 96.7 | 399.5 / 419.1 | 80.1 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + embedding readback | trace | 64 | 665.7 / 666.8 | 96.1 | 783.3 / 801.4 | 81.7 | 50 |
| Python `Midnight.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + embedding readback | eager | 1 | 21.6 / 21.6 | 46.4 | 23.7 / 23.8 | 42.2 | 50 |
| Python `Midnight.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + embedding readback | eager | 4 | 48.1 / 49.0 | 83.1 | 55.9 / 57.7 | 71.5 | 50 |
| Python `Midnight.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + embedding readback | eager | 8 | 93.8 / 94.4 | 85.3 | 107.4 / 108.3 | 74.5 | 50 |
| Python `Midnight.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + embedding readback | eager | 16 | 172.8 / 173.5 | 92.6 | 201.9 / 202.8 | 79.2 | 50 |
| Python `Midnight.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + embedding readback | eager | 32 | 330.1 / 331.8 | 96.9 | 396.4 / 432.9 | 80.7 | 50 |
| Python `Midnight.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + embedding readback | eager | 64 | 666.3 / 670.1 | 96.1 | 782.0 / 798.3 | 81.8 | 50 |
| Served `POST /predict`, HTTP client wall (base64 PNG tile in JSON, embedding out) | served, eager | 1 | 25.5 / 26.1 | 39.2 | 27.9 / 28.1 | 35.8 | 50 |

## Reading the table

- Device trace throughput rises from batch 1 to batch 64 in both profiles. The device trace rows are tight (p90
  within 0.9 % of p50).
- At batch 64, slides like CMU-1.svs (5,581 tissue tiles on the 0.5 mpp grid, `eval/slide/CMU-1.json`) take about
  66 slides per hour in fast and 55 in accurate, counting device time only. Host decode is not included.
- The eager Python call adds 0.4 to 0.7 ms at batch 1 and 4 to 6 % at batch 64: the host im2col, upload and
  readback.
- The served `POST /predict` row is one tile per request.

## Precision profiles

| profile | block matmul weights | matmul fidelity | attention and LayerNorm | residual stream |
| --- | --- | --- | --- | --- |
| `fast` | bfloat8_b, except fc2 | HiFi3 | HiFi4, fp32 accumulation | fp32 |
| `accurate` | bf16 | HiFi4 | HiFi4, fp32 accumulation | fp32 |

`accurate` is the card's default profile and the default of the Python class and the server.
