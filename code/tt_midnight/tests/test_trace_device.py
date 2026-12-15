"""On a device: the traced encoder gives the eager encoder's embedding bits, at batch 1 and at batch 8, and batch 8
gives each tile the embedding it gets alone.

Needs fast dispatch (no TT_METAL_SLOW_DISPATCH_MODE). MIDNIGHT_TRACE_OUT, when set, receives the comparison as JSON.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ttnn = pytest.importorskip("ttnn")

from tt_midnight.host.preprocess import to_pixels  # noqa: E402
from tt_midnight.reference.midnight import weights_file  # noqa: E402
from tt_midnight.tt.device import open_p150, resolve_dispatch  # noqa: E402
from tt_midnight.tt.model import TtMidnight  # noqa: E402
from tt_midnight.tt.profiles import PROFILES  # noqa: E402
from tt_midnight.tt.trace import DEFAULT_TRACE_REGION_SIZE, TracedEncoder  # noqa: E402
from tt_midnight.tt.weights import LazyState, im2col  # noqa: E402

pytestmark = pytest.mark.device
SAMPLES = Path(__file__).resolve().parents[1] / "samples"
RESULTS: dict = {}


def tiles8() -> torch.Tensor:
    """8 distinct tiles: the 3 shipped samples, then their flips and rotations."""
    base = [np.asarray(Image.open(SAMPLES / f"cmu1_t{i}.png").convert("RGB")) for i in range(3)]
    extra = [b[::-1] for b in base] + [np.rot90(b) for b in base[:2]]
    return to_pixels([np.ascontiguousarray(t) for t in base + extra])


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)


@pytest.fixture(scope="module")
def device():
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        pytest.fail("trace capture needs fast dispatch: unset TT_METAL_SLOW_DISPATCH_MODE")
    with open_p150(trace_region_size=DEFAULT_TRACE_REGION_SIZE) as d:
        yield d
    out = os.environ.get("MIDNIGHT_TRACE_OUT")
    if out:
        Path(out).write_text(json.dumps(RESULTS, indent=1) + "\n")


@pytest.fixture(scope="module")
def sd():
    return LazyState(weights_file())


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_traced_equals_eager_and_batch8_matches_batch1(device, sd, profile):
    px = tiles8()
    model = TtMidnight(device, sd, PROFILES[profile])
    alone = torch.cat([model.encode(px[i:i + 1]) for i in range(8)])
    eager = {1: model.encode(px[:1]), 8: model.encode(px)}
    eager_other = model.encode(px[1:2])
    traced = {}
    for b in (1, 8):
        enc = TracedEncoder(model)
        try:
            enc.capture(im2col(px[:b]))
            traced[b] = enc.run_cols(im2col(px[:b]))
            if b == 1:
                traced["other"] = enc.run_cols(im2col(px[1:2]))
        finally:
            enc.close()
    batch_cos = cosine(eager[8], alone)
    grid = device.compute_with_storage_grid_size()
    res = {"profile": profile, "dispatch": resolve_dispatch(), "grid": f"{grid.x}x{grid.y}",
           "simulator": bool(os.environ.get("TT_METAL_SIMULATOR")), "num_command_queues": 1,
           "bitwise_equal": {f"batch{b}": bool(torch.equal(traced[b], eager[b])) for b in (1, 8)},
           "max_abs_diff": {f"batch{b}": float((traced[b] - eager[b]).abs().max()) for b in (1, 8)},
           "negative_control": {"traced_t1_equals_eager_t0": bool(torch.equal(traced["other"], eager[1])),
                                "traced_t1_equals_eager_t1": bool(torch.equal(traced["other"], eager_other))},
           "batch8_vs_batch1_cosine": [round(float(c), 7) for c in batch_cos],
           "batch8_vs_batch1_bitwise": bool(torch.equal(eager[8], alone))}
    RESULTS[profile] = res
    print(json.dumps(res))
    assert traced[1].shape == (1, 3072) and traced[8].shape == (8, 3072)
    assert not res["negative_control"]["traced_t1_equals_eager_t0"], "the traced output must follow the new input"
    assert res["negative_control"]["traced_t1_equals_eager_t1"]
    assert res["bitwise_equal"] == {"batch1": True, "batch8": True}, res["max_abs_diff"]
    assert float(batch_cos.min()) >= 0.9999, res["batch8_vs_batch1_cosine"]
