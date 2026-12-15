"""Standard-library client for the tile server: build a /predict body from a PNG or JPEG file, GET and POST JSON.

    python -m tt_midnight.server.client --url http://127.0.0.1:20000 code/tt_midnight/samples/cmu1_t0.png
"""

from __future__ import annotations

import argparse
import base64
import json
import urllib.error
import urllib.request
from pathlib import Path


def build_request(path) -> dict:
    return {"image": base64.b64encode(Path(path).read_bytes()).decode()}


def _send(req: urllib.request.Request, timeout: float) -> tuple[int, dict]:
    """(HTTP status, JSON body); (0, {"error": ...}) when nothing answered, so a caller can poll a starting server."""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except json.JSONDecodeError:
            return e.code, {"error": str(e)}
    except (urllib.error.URLError, OSError) as e:
        return 0, {"error": f"{type(e).__name__}: {e}"}


def get(base: str, path: str, timeout: float = 10.0) -> tuple[int, dict]:
    return _send(urllib.request.Request(base.rstrip("/") + path), timeout)


def post(base: str, path: str, body: dict, timeout: float = 600.0) -> tuple[int, dict]:
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return _send(req, timeout)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    a = ap.parse_args()
    code, out = post(a.url, "/predict", build_request(a.image))
    if "embedding" in out:
        out["embedding"] = out["embedding"][:4] + ["..."]
    print(code, json.dumps(out))


if __name__ == "__main__":
    main()
