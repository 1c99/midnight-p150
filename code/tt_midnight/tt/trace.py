"""The tile encoder as one metal trace on command queue 0, for one batch size (copied from h-optimus-0-p150
`tt_hoptimus/tt/trace.py`, Apache-2.0): im2col columns in a persistent device buffer, `TtMidnight.encode_cols`
captured once, the pooled (B, 1, 3072) embeddings as the output buffer.

    enc = TracedEncoder(model)            # device opened with open_p150(trace_region_size=...)
    model.encode(pixels)                  # compile the programs once, eagerly, before the capture
    enc.capture(im2col(pixels))           # fixes the batch size
    cls = enc.run_cols(im2col(pixels2))   # H2D into the input buffer, execute_trace, read (B, 3072)
    enc.close()

Needs fast dispatch: slow dispatch refuses begin_trace_capture. No device buffer may be allocated between the
capture and the last replay except the readback, so eager comparisons run before `capture`.
"""

from __future__ import annotations

import importlib

import torch

from tt_midnight.tt.weights import IM2COL_DTYPE

DEFAULT_TRACE_REGION_SIZE = 64 << 20  # a guess for 40 blocks x ~20 ops; end_trace_capture says if it is short
CQ = 0


class TracedEncoder:
    def __init__(self, model, ttnn_mod=None):
        self.model = model
        self.ttnn = ttnn_mod or importlib.import_module("ttnn")
        self.input = self.output = self.trace_id = None
        self.batch: int | None = None
        self._closed = False

    def _host(self, cols: torch.Tensor):
        return self.ttnn.from_torch(cols.float(), dtype=getattr(self.ttnn, IM2COL_DTYPE), layout=self.ttnn.TILE_LAYOUT)

    def capture(self, cols: torch.Tensor) -> None:
        if self.trace_id is not None or self._closed:
            raise RuntimeError("TracedEncoder: already captured")
        tt, dev = self.ttnn, self.model.device
        self.batch = cols.shape[0]
        self.input = tt.from_torch(cols.float(), dtype=getattr(tt, IM2COL_DTYPE), layout=tt.TILE_LAYOUT, device=dev)
        self.trace_id = tt.begin_trace_capture(dev, cq_id=CQ)
        try:
            self.output = self.model.encode_cols(self.input)
        except BaseException:
            tt.end_trace_capture(dev, self.trace_id, cq_id=CQ)
            tt.release_trace(dev, self.trace_id)
            tt.deallocate(self.input)
            self.trace_id = self.input = self.batch = None
            raise
        tt.end_trace_capture(dev, self.trace_id, cq_id=CQ)

    def replay(self, blocking: bool = False) -> None:
        if self.trace_id is None:
            raise RuntimeError("TracedEncoder: not captured")
        self.ttnn.execute_trace(self.model.device, self.trace_id, cq_id=CQ, blocking=blocking)

    def run_cols(self, cols: torch.Tensor) -> torch.Tensor:
        """(B, 3072) fp32 embeddings for these columns, through the captured trace."""
        if self.trace_id is None:
            raise RuntimeError("TracedEncoder: not captured")
        if cols.shape[0] != self.batch:
            raise ValueError(f"batch {cols.shape[0]}: the trace was captured at batch {self.batch}")
        self.ttnn.copy_host_to_device_tensor(self._host(cols), self.input, cq_id=CQ)
        self.replay(blocking=True)
        out = self.ttnn.to_torch(self.output).float()
        return out.reshape(self.batch, -1, out.shape[-1])[:, 0]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.trace_id is not None:
            self.ttnn.release_trace(self.model.device, self.trace_id)
            self.trace_id = None
        for name in ("input", "output"):
            t = getattr(self, name)
            if t is not None:
                self.ttnn.deallocate(t)
                setattr(self, name, None)
