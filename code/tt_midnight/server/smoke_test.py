#!/usr/bin/env python3
"""Smoke test of a running midnight-p150 server. Standard library only, no numpy.

    python3 code/tt_midnight/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800 --expect-backend tt \
        --profile accurate --out smoke.json

Collects every failure and prints one line, `PASS ...` or `FAIL ...`; exit code 0 or 1. Checks:
  * `/health` reports ok within `--wait` seconds; `/info` answers with `--expect-backend` and `--profile`;
  * `POST /predict` of the shipped sample cmu1_t0.png returns 200 with the documented keys and 3072 finite values;
  * when the server runs the weights revision of `cmu1_t0.reference.json`, its embedding cosine to that fp32 CPU
    reference is at least REFERENCE_MIN_COSINE (the e2e `sample.embedding_cosine` gate); a server on any other
    revision skips the comparison and says so;
  * a request that is not base64 and a tile of the wrong size return 400.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parent / "samples" / "cmu1_t0.png"
REFERENCE_MIN_COSINE = 0.999
REQUIRED_KEYS = ("model", "backend", "profile", "embedding", "embedding_norm", "timing_ms")
DIM = 3072


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def png_rgb(w: int, h: int) -> bytes:
    """A blank RGB PNG of w x h, standard library only."""
    raw = b"".join(b"\x00" + b"\x80" * (3 * w) for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--wait", type=float, default=600.0)
    ap.add_argument("--expect-backend", default="tt")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    fails, res = [], {"url": a.url}
    deadline = time.monotonic() + a.wait
    while client.get(a.url, "/health")[0] != 200:
        if time.monotonic() > deadline:
            print(f"FAIL /health not ok after {a.wait:.0f} s")
            return 1
        time.sleep(5)
    code, info = client.get(a.url, "/info")
    res["info"] = info
    if code != 200:
        fails.append(f"/info {code}")
    if info.get("backend") != a.expect_backend:
        fails.append(f"backend {info.get('backend')!r} != {a.expect_backend!r}")
    if a.profile and info.get("profile") != a.profile:
        fails.append(f"profile {info.get('profile')!r} != {a.profile!r}")
    code, body = client.post(a.url, "/predict", client.build_request(SAMPLE))
    res["predict_status"] = code
    if code != 200:
        fails.append(f"/predict {code}: {str(body)[:200]}")
    else:
        missing = [k for k in REQUIRED_KEYS if k not in body]
        emb = body.get("embedding", [])
        if missing:
            fails.append(f"missing keys {missing}")
        if len(emb) != DIM or not all(math.isfinite(v) for v in emb):
            fails.append(f"embedding: {len(emb)} values, finite={all(math.isfinite(v) for v in emb)}")
        ref = json.loads(SAMPLE.with_suffix(".reference.json").read_text())
        res["timing_ms"] = body.get("timing_ms")
        served = (info.get("weights") or {}).get("revision")
        if served == ref["weights"]["revision"]:
            c = cosine(emb, ref["embedding"]["values"])
            res["reference"] = {"revision": served, "embedding_cosine": c}
            if not c >= REFERENCE_MIN_COSINE:
                fails.append(f"embedding_cosine {c:.6f} < {REFERENCE_MIN_COSINE}")
        else:
            res["reference"] = {"skipped": f"server weights revision {served!r}, reference {ref['weights']['revision']!r}"}
    bad = {"not_base64": {"image": "%%%"}, "wrong_size": {"image": base64.b64encode(png_rgb(100, 80)).decode()}}
    res["bad_requests"] = {}
    for name, req in bad.items():
        code, _ = client.post(a.url, "/predict", req)
        res["bad_requests"][name] = code
        if code != 400:
            fails.append(f"{name}: {code} != 400")
    res["fail"] = fails
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(("FAIL " + "; ".join(fails)) if fails else f"PASS {a.url} backend={info.get('backend')} "
          f"profile={info.get('profile')} {json.dumps(res.get('reference'))}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
