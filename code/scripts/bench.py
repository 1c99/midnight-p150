#!/usr/bin/env python3
"""Tile throughput on one p150: tiles/s at several batch sizes, warm, p50 / p90 over --iters calls.

    python code/scripts/bench.py --profile fast --batches 1 4 8 16 32 --iters 50 --out speed.json   # needs a device
    python code/scripts/bench.py --profile fast --skip-served ...                                    # no uvicorn child

Rows per batch (code/tt_midnight/speed.py has the schema): device trace replay (TracedEncoder, CQ 0, input already
on the device), traced call from host pixels (im2col + H2D + replay + embedding readback), and the eager Python
`Midnight.embed_tiles` call. One served `POST /predict` row at batch 1 runs first in a uvicorn child on --port: a
process that has opened the p150 keeps it until it exits, so the child must start before this process opens it.
Each traced embedding is compared bitwise with the eager call on the same tiles. On ttsim (TT_METAL_SIMULATOR set) every
row is labelled `sim`. Trace capture needs fast dispatch.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

SAMPLES = Path(__file__).resolve().parents[1] / "tt_midnight" / "samples"


def tiles(n: int) -> list[np.ndarray]:
    """n tiles cycled from the 3 shipped samples and their flips and rotations (distinct up to 12)."""
    base = [np.asarray(Image.open(SAMPLES / f"cmu1_t{i}.png").convert("RGB")) for i in range(3)]
    pool = [np.ascontiguousarray(t) for k in range(4) for t in (np.rot90(b, k) for b in base)]
    return [pool[i % len(pool)] for i in range(n)]


def served_row(a, sim: bool) -> dict:
    from tt_midnight import speed
    from tt_midnight.server.client import build_request, post

    body = build_request(SAMPLES / "cmu1_t0.png")
    env = {"MIDNIGHT_BACKEND": "tt", "MIDNIGHT_PROFILE": a.profile}
    log = a.out.with_name(a.out.stem + ".server.log").open("w") if a.out else None

    def once():
        code, resp = post(base, "/predict", body)
        if code != 200:
            raise RuntimeError(f"POST /predict returned {code}: {str(resp)[:200]}")

    try:
        with speed.served(a.port, env, wait_s=a.server_wait, log=log) as base:
            ms = speed.time_ms(once, a.iters, a.warmup)
            return speed.row("served_predict", ms, batch=1, warmup=a.warmup, simulator=sim, port=a.port)
    except Exception as e:  # noqa: BLE001 -- a failed row is a result, the other rows still run
        return speed.failed("served_predict", e, batch=1, port=a.port)


def device_rows(a, sim: bool) -> tuple[list[dict], dict]:
    import torch

    import ttnn
    from tt_midnight import speed
    from tt_midnight.api import Midnight
    from tt_midnight.host.preprocess import to_pixels
    from tt_midnight.tt.device import open_p150, resolve_dispatch
    from tt_midnight.tt.trace import DEFAULT_TRACE_REGION_SIZE, TracedEncoder
    from tt_midnight.tt.weights import im2col

    rows, trace = [], {}
    with open_p150(trace_region_size=a.trace_region_size or DEFAULT_TRACE_REGION_SIZE) as dev:
        m = Midnight(backend="tt", profile=a.profile, device=dev)
        grid = dev.compute_with_storage_grid_size()
        for b in a.batches:
            ts = tiles(b)
            try:
                eager = m.embed_tiles(ts)
                rows.append(speed.row("python_call", speed.time_ms(lambda: m.embed_tiles(ts), a.iters, a.warmup),
                                      batch=b, warmup=a.warmup, simulator=sim))
                enc = TracedEncoder(m._tt)
                try:
                    enc.capture(im2col(to_pixels(ts)))
                    traced = enc.run_cols(im2col(to_pixels(ts)))
                    trace[f"batch{b}"] = {"bitwise_equal_eager": bool(torch.equal(traced, eager)),
                                          "max_abs_diff": float((traced - eager).abs().max())}
                    rows.append(speed.row("device_trace", speed.trace_replay_ms(ttnn, dev, enc.trace_id, a.iters,
                                                                                a.warmup),
                                          batch=b, warmup=a.warmup, simulator=sim))
                    rows.append(speed.row("traced_call",
                                          speed.time_ms(lambda: enc.run_cols(im2col(to_pixels(ts))), a.iters, a.warmup),
                                          batch=b, warmup=a.warmup, simulator=sim))
                finally:
                    enc.close()
            except Exception as e:  # noqa: BLE001 -- a batch that does not fit is a row; larger ones are not tried
                rows.append(speed.failed("device_trace", e, batch=b))
                break
            print(f"batch {b} done", flush=True)
        cfg = {"profile": a.profile, "weights": f"kaiko-ai/midnight@{Midnight.DEFAULT_REVISION}", "dispatch": resolve_dispatch(), "grid": f"{grid.x}x{grid.y}",
               "trace_region_size": a.trace_region_size or DEFAULT_TRACE_REGION_SIZE,
               "fast_dispatch": not os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"), "simulator": sim}
    return rows, {"trace": trace, **cfg}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile", default="fast", choices=("fast", "accurate"))
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--port", type=int, default=20102)
    ap.add_argument("--server-wait", type=float, default=1800.0)
    ap.add_argument("--skip-served", action="store_true")
    ap.add_argument("--trace-region-size", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from tt_midnight import speed

    sim = bool(os.environ.get("TT_METAL_SIMULATOR"))
    if sim:
        print("simulator: timings are not hardware latency")
    rows = [] if a.skip_served else [served_row(a, sim)]
    dev_rows, cfg = device_rows(a, sim)
    trace = cfg.pop("trace")
    res = {**speed.table(rows + dev_rows, {**cfg, "iters": a.iters, "warmup": a.warmup,
                                           "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}),
           "trace": trace}
    for r in res["rows"]:
        nums = (f"p50 {r['p50_ms']:9.3f} ms  p90 {r['p90_ms']:9.3f} ms  {r['tiles_per_s']:8.1f} tiles/s  n={r['n']}"
                if "n" in r else r["error"])
        print(f"{r['key']:15s} b={r['batch']:<3d} {r['status']:9s} {nums}")
    print("trace", json.dumps(trace))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
