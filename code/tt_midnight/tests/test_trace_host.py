"""Trace plumbing without a device: a recording stand-in for ttnn shows what reaches open_device and the trace calls."""

import sys
import types

import pytest
import torch


class FakeTtnn(types.SimpleNamespace):
    def __init__(self):
        super().__init__(calls=[], bfloat16="bf16", float32="f32", TILE_LAYOUT="tile")
        self.DispatchCoreConfig = lambda t: ("dispatch", t)
        self.DispatchCoreType = types.SimpleNamespace(ETH="eth")

    def open_device(self, **kw):
        self.calls.append(("open_device", kw))
        return "dev"

    def close_device(self, d):
        self.calls.append(("close_device",))

    def from_torch(self, t, **kw):
        return {"host": t.clone(), **kw}

    def begin_trace_capture(self, dev, cq_id):
        self.calls.append(("begin",))
        return 7

    def end_trace_capture(self, dev, tid, cq_id):
        self.calls.append(("end", tid))

    def copy_host_to_device_tensor(self, host, dev_tensor, cq_id):
        dev_tensor["host"] = host["host"]
        self.calls.append(("h2d",))

    def execute_trace(self, dev, tid, cq_id, blocking):
        self.calls.append(("execute", tid, blocking))

    def to_torch(self, t):
        return t["host"]

    def release_trace(self, dev, tid):
        self.calls.append(("release", tid))

    def deallocate(self, t):
        self.calls.append(("deallocate",))


class FakeModel:
    device = "dev"

    def encode_cols(self, cols):
        return cols  # stands in for the device graph: the output follows the input buffer


@pytest.fixture
def fake_ttnn(monkeypatch):
    f = FakeTtnn()
    monkeypatch.setitem(sys.modules, "ttnn", f)
    return f


def test_open_p150_reserves_a_trace_region_only_when_asked(fake_ttnn, monkeypatch):
    from tt_midnight.tt.device import open_p150

    monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    with open_p150():
        pass
    with open_p150(trace_region_size=1 << 20):
        pass
    opens = [c[1] for c in fake_ttnn.calls if c[0] == "open_device"]
    assert "trace_region_size" not in opens[0]
    assert opens[1]["trace_region_size"] == 1 << 20


def test_traced_encoder_refuses_to_run_before_capture(fake_ttnn):
    from tt_midnight.tt.trace import TracedEncoder

    with pytest.raises(RuntimeError, match="not captured"):
        TracedEncoder(FakeModel(), ttnn_mod=fake_ttnn).run_cols(torch.zeros(1, 261, 608))


def test_traced_encoder_replays_new_input_and_releases_once(fake_ttnn):
    from tt_midnight.tt.trace import TracedEncoder

    enc = TracedEncoder(FakeModel(), ttnn_mod=fake_ttnn)
    enc.capture(torch.zeros(2, 261, 608))
    with pytest.raises(RuntimeError, match="already captured"):
        enc.capture(torch.zeros(2, 261, 608))
    out = enc.run_cols(torch.ones(2, 261, 608))
    assert torch.equal(out, torch.ones(2, 608))
    enc.close()
    enc.close()
    assert [c[0] for c in fake_ttnn.calls] == ["begin", "end", "h2d", "execute", "release", "deallocate", "deallocate"]
    assert enc.input is None and enc.output is None


def test_traced_encoder_refuses_a_different_batch(fake_ttnn):
    from tt_midnight.tt.trace import TracedEncoder

    enc = TracedEncoder(FakeModel(), ttnn_mod=fake_ttnn)
    enc.capture(torch.zeros(2, 261, 608))
    with pytest.raises(ValueError, match="batch"):
        enc.run_cols(torch.zeros(3, 261, 608))


def test_trace_input_keeps_the_im2col_precision_of_the_eager_path(fake_ttnn):
    """bf16 cannot hold every normalised 8-bit pixel (2 v / 255 - 1); the columns go up in IM2COL_DTYPE, traced and
    eager alike."""
    from tt_midnight.tt.trace import TracedEncoder
    from tt_midnight.tt.weights import IM2COL_DTYPE

    enc = TracedEncoder(FakeModel(), ttnn_mod=fake_ttnn)
    enc.capture(torch.zeros(2, 257, 608))
    assert IM2COL_DTYPE == "float32"
    assert enc.input["dtype"] == "f32"
    assert enc._host(torch.zeros(2, 257, 608))["dtype"] == "f32"


class BrokenModel(FakeModel):
    def encode_cols(self, cols):
        raise RuntimeError("capture broke")


def test_a_failed_capture_releases_the_trace_and_frees_its_input(fake_ttnn):
    from tt_midnight.tt.trace import TracedEncoder

    enc = TracedEncoder(BrokenModel(), ttnn_mod=fake_ttnn)
    with pytest.raises(RuntimeError, match="capture broke"):
        enc.capture(torch.zeros(2, 261, 608))
    assert [c[0] for c in fake_ttnn.calls] == ["begin", "end", "release", "deallocate"]
    assert enc.trace_id is None and enc.input is None and enc.output is None and enc.batch is None
    with pytest.raises(RuntimeError, match="not captured"):
        enc.run_cols(torch.zeros(2, 261, 608))
    enc.close()
    assert len(fake_ttnn.calls) == 4
