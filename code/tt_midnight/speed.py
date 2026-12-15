"""The card's throughput table: tiles per second at several batch sizes on one p150.

A table is `{"schema", "config", "rows"}`; a row is `{key, what, batch, status, warmup, n, p50_ms, p90_ms, min_ms,
max_ms, mean_ms, tiles_per_s, error}` with status `measured` (a p150), `sim` (ttsim: not a speed) or `failed`.
`tiles_per_s` is batch / p50. `render` turns the per-profile tables into the card's markdown rows; only `measured` rows show a time.
`code/scripts/bench.py --out` fills one table per profile; `code/scripts/speed_table.py` writes the rows into the card.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time

import numpy as np

SCHEMA = "midnight-p150/speed-table/1"
ROWS = {
    "device_trace": "Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`)",
    "traced_call": "Traced call from host pixels: im2col + H2D + trace replay + embedding readback",
    "python_call": "Python `Midnight.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + embedding readback",
    "served_predict": "Served `POST /predict`, HTTP client wall (base64 PNG tile in JSON, embedding out)",
}
PRIVATE_PORT = 20102
SHARED_PORT = 20000
READY_POLL_S = 5.0


def summarize(ms: list[float]) -> dict:
    if not ms:
        raise ValueError("no samples")
    a = np.asarray(ms, dtype=float)
    r = lambda v: round(float(v), 3)  # noqa: E731
    return {"n": len(a), "p50_ms": r(np.percentile(a, 50)), "p90_ms": r(np.percentile(a, 90)), "min_ms": r(a.min()),
            "max_ms": r(a.max()), "mean_ms": r(a.mean())}


def time_ms(fn, n: int, warmup: int, clock=time.perf_counter) -> list[float]:
    out = []
    for i in range(warmup + n):
        t0 = clock()
        fn()
        if i >= warmup:
            out.append((clock() - t0) * 1e3)
    return out


def trace_replay_ms(ttnn, device, trace_id, n: int, warmup: int, cq_id: int = 0) -> list[float]:
    """Device-only time of one replay: non-blocking execute_trace, then wait for the device. No H2D, no readback."""
    def once():
        ttnn.execute_trace(device, trace_id, cq_id=cq_id, blocking=False)
        ttnn.synchronize_device(device)

    return time_ms(once, n, warmup)


def row(key: str, ms: list[float], *, batch: int, warmup: int, simulator: bool, **extra) -> dict:
    s = summarize(ms)
    return {"key": key, "what": ROWS[key], "batch": batch, "status": "sim" if simulator else "measured",
            "warmup": warmup, **s, "tiles_per_s": round(1e3 * batch / s["p50_ms"], 1), "error": None, **extra}


def failed(key: str, err: BaseException, *, batch: int, **extra) -> dict:
    return {"key": key, "what": ROWS[key], "batch": batch, "status": "failed", "error": f"{type(err).__name__}: {err}",
            **extra}


def table(rows: list[dict], config: dict) -> dict:
    return {"schema": SCHEMA, "config": {"warm": True, "num_command_queues": 1, **config}, "rows": rows}


def _cells(r: dict | None) -> str:
    if r is None:
        return "not run | "
    if r["status"] == "measured":
        return f"{r['p50_ms']:.1f} · {r['p90_ms']:.1f} | **{r['tiles_per_s']:.1f}**"
    if r["status"] == "failed":
        return f"failed on p150 (`{r['error'][:80]}`) | "
    return "ttsim only, not a speed | "


def render(tables: dict[str, dict]) -> list[str]:
    """One row per (path, batch), one pair of columns per profile (p50 · p90 ms, tiles/s at p50), N last."""
    profiles = list(tables)
    by = {p: {(r["key"], r["batch"]): r for r in t["rows"]} for p, t in tables.items()}
    keys = sorted({k for b in by.values() for k in b}, key=lambda k: (list(ROWS).index(k[0]), k[1]))
    head = "| Path | batch | " + " | ".join(f"{p} p50 · p90 ms | {p} tiles/s" for p in profiles) + " | N |"
    lines = [head, "|---|---:|" + "---:|---:|" * len(profiles) + "---:|"]
    for k in keys:
        rows = [by[p].get(k) for p in profiles]
        n = sorted({r["n"] for r in rows if r and "n" in r})
        lines.append(f"| {ROWS[k[0]]} | {k[1]} | " + " | ".join(_cells(r) for r in rows) +
                     f" | {'/'.join(map(str, n))} |")
    return lines


@contextlib.contextmanager
def served(port: int, env: dict, wait_s: float = 1800.0, log=None):
    """uvicorn serving tt_midnight.server.app on 127.0.0.1:port; yields the base URL and always stops the server."""
    if port == SHARED_PORT:
        raise ValueError(f"port {SHARED_PORT} is the shared serving port; use a private one such as {PRIVATE_PORT}")
    import socket

    from tt_midnight.server.client import get

    with socket.socket() as s:  # a server already on the port would answer /health in place of the child
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"port {port} is in use: another server would answer the benchmark")
    base = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "uvicorn", "--host", "127.0.0.1", "--port", str(port), "--lifespan", "on",
           "tt_midnight.server.app:app"]
    proc = subprocess.Popen(cmd, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT if log else None)
    try:
        deadline = time.monotonic() + wait_s
        while get(base, "/health")[0] != 200:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode} before it was ready")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"server not ready after {wait_s:.0f} s")
            time.sleep(READY_POLL_S)
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
