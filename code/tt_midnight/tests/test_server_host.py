import base64
import dataclasses
import functools
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tt_midnight.api import Midnight
from tt_midnight.reference.arch import MIDNIGHT
from tt_midnight.reference.midnight import build_model, embed, randomize_
from tt_midnight.server import app as srv


@pytest.fixture(scope="module")
def client():
    arch = dataclasses.replace(MIDNIGHT, dim=64, depth=1, heads=4, mlp_hidden=176)
    srv.STATE["model"] = Midnight(backend="cpu", model=functools.partial(embed, randomize_(build_model(arch), seed=0)))
    with TestClient(srv.app) as c:
        yield c
    srv.STATE.clear()


def b64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def test_predict_returns_the_embedding_of_the_tile(client):
    tile = Image.fromarray(np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8))
    r = client.post("/predict", json={"image": b64(tile)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["embedding"]) == 2 * 64 and body["backend"] == "cpu" and body["embedding_norm"] > 0


@pytest.mark.parametrize("payload, code", [
    ({"image": "%%%"}, 400),
    ({"image": base64.b64encode(b"not an image").decode()}, 400),
    ({"image": "", "extra": 1}, 422),
])
def test_bad_requests(client, payload, code):
    assert client.post("/predict", json=payload).status_code == code


def test_wrong_tile_size_is_400(client):
    r = client.post("/predict", json={"image": b64(Image.new("RGB", (256, 256)))})
    assert r.status_code == 400 and "224" in r.json()["detail"]


def test_mesh_shape_parser():
    assert srv.parse_mesh_shape("1x1") == srv.parse_mesh_shape("(1, 1)") == srv.parse_mesh_shape("1,1") == (1, 1)


def test_client_request_decodes_to_the_sample_tile():
    from pathlib import Path

    from tt_midnight.server.client import build_request

    png = Path(srv.__file__).resolve().parents[1] / "samples" / "cmu1_t0.png"
    tile = srv.decode_tile(build_request(png)["image"])
    assert np.array_equal(tile, np.asarray(Image.open(png).convert("RGB")))


def test_client_get_reports_a_closed_port_instead_of_raising():
    from tt_midnight.server.client import get

    code, body = get("http://127.0.0.1:9", "/health", timeout=2)
    assert code == 0 and "error" in body


class _Stub:
    backend, profile, DEFAULT_REVISION = "cpu", "fast", "none"

    def embed_tiles(self, tiles):
        import torch

        return torch.ones(len(tiles), 3072)


def test_smoke_test_passes_a_live_server_and_skips_the_reference_for_another_revision(tmp_path):
    import socket
    import subprocess
    import sys
    import threading
    import time
    from pathlib import Path

    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    saved = dict(srv.STATE)
    srv.STATE.clear()
    srv.STATE["model"] = _Stub()
    server = uvicorn.Server(uvicorn.Config(srv.app, host="127.0.0.1", port=port, log_level="error", lifespan="off"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        while not server.started:
            time.sleep(0.05)
        smoke = Path(srv.__file__).resolve().parent / "smoke_test.py"
        out = tmp_path / "smoke.json"
        r = subprocess.run([sys.executable, str(smoke), "--url", f"http://127.0.0.1:{port}", "--wait", "10",
                            "--expect-backend", "cpu", "--profile", "fast", "--out", str(out)],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        import json

        res = json.loads(out.read_text())
        assert "skipped" in res["reference"] and res["bad_requests"] == {"not_base64": 400, "wrong_size": 400}
        r = subprocess.run([sys.executable, str(smoke), "--url", f"http://127.0.0.1:{port}", "--wait", "10",
                            "--expect-backend", "tt"], capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and "backend" in r.stdout
    finally:
        server.should_exit = True
        t.join(timeout=10)
        srv.STATE.clear()
        srv.STATE.update(saved)
