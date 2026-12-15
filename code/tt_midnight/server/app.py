"""Minimal FastAPI server: POST /predict with one base64 224 x 224 RGB tile (PNG or JPEG) -> the 3072-value Midnight
embedding, [CLS | mean of the 256 patch tokens].

Env: MIDNIGHT_BACKEND (tt | cpu, default tt), MIDNIGHT_PROFILE (fast | accurate), TT_MESH_SHAPE (1x1 only).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import io
import os
import re
import threading
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict

from tt_midnight.reference.arch import MIDNIGHT

MAX_BYTES = 4 << 20
STATE: dict = {}
LOCK = threading.Lock()


def parse_mesh_shape(text: str) -> tuple[int, int]:
    nums = [int(n) for n in re.findall(r"\d+", text)]
    if len(nums) != 2:
        raise ValueError(f"mesh shape {text!r}: expected two integers")
    return nums[0], nums[1]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: str


def decode_tile(b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(400, f"image is not valid base64: {e}") from e
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"image over {MAX_BYTES} bytes")
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format not in ("PNG", "JPEG"):
            raise HTTPException(400, f"image format {im.format}: expected PNG or JPEG")
        im = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, f"image cannot be decoded: {e}") from e
    if im.size != (MIDNIGHT.img, MIDNIGHT.img):
        raise HTTPException(400, f"tile is {im.size[0]} x {im.size[1]}; expected 224 x 224")
    return np.asarray(im, dtype=np.uint8)


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    if "model" not in STATE:
        from tt_midnight.api import Midnight

        backend = os.environ.get("MIDNIGHT_BACKEND", "tt")
        profile = os.environ.get("MIDNIGHT_PROFILE", Midnight.DEFAULT_PROFILE)
        parse_mesh_shape(os.environ.get("TT_MESH_SHAPE", "1x1"))
        with contextlib.ExitStack() as stack:
            device = None
            if backend == "tt":
                from tt_midnight.tt.device import open_p150

                device = stack.enter_context(open_p150())
            STATE["model"] = Midnight(backend=backend, profile=profile, device=device)
            yield
            STATE.clear()
            return
    yield


MODEL = "midnight-p150"
app = FastAPI(title=MODEL, lifespan=lifespan)


@app.get("/health")
def health():
    if "model" not in STATE:
        raise HTTPException(503, "starting")
    return {"status": "ok"}


@app.get("/info")
def info():
    m = STATE.get("model")
    return {"model": MODEL, "backend": getattr(m, "backend", None), "profile": getattr(m, "profile", None),
            "weights": {"repo": "kaiko-ai/midnight", "revision": getattr(m, "DEFAULT_REVISION", None)},
            "output": {"embedding": f"{MIDNIGHT.out_dim} float32, [CLS | mean of the patch tokens]"}}


@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    tile = decode_tile(req.image)
    m = STATE.get("model")
    if m is None:
        raise HTTPException(503, "starting")
    t1 = time.perf_counter()
    with LOCK:
        t2 = time.perf_counter()
        try:
            emb = m.embed_tiles([tile])[0]
        except FloatingPointError as e:
            raise HTTPException(500, str(e)) from e
    t3 = time.perf_counter()
    return {"model": MODEL, "backend": m.backend, "profile": m.profile, "embedding": emb.tolist(),
            "embedding_norm": float(emb.norm()),
            "timing_ms": {"decode": round(1e3 * (t1 - t0), 2), "lock_wait": round(1e3 * (t2 - t1), 2),
                          "model_call": round(1e3 * (t3 - t2), 2), "total": round(1e3 * (time.perf_counter() - t0), 2)}}
