"""Open one p150. Reduced from rad-dino-p150 `tt_rad_dino/tt/device.py` (Apache-2.0): ETH dispatch under the
simulator (TT_METAL_SIMULATOR set), the stock worker dispatch otherwise (the pinned 18b718f8 tree has no Blackhole
ETH-dispatch patch); TT_DISPATCH_CORE_TYPE=eth|worker overrides."""

from __future__ import annotations

import contextlib
import os


def resolve_dispatch() -> str:
    mode = os.environ.get("TT_DISPATCH_CORE_TYPE") or ("eth" if os.environ.get("TT_METAL_SIMULATOR") else "worker")
    if mode not in ("eth", "worker"):
        raise ValueError(f"TT_DISPATCH_CORE_TYPE={mode!r}: expected eth or worker")
    return mode


@contextlib.contextmanager
def open_p150(device_id: int = 0, trace_region_size: int | None = None):
    import ttnn

    kwargs = {"device_id": device_id, "l1_small_size": 32768}
    if trace_region_size:
        kwargs["trace_region_size"] = trace_region_size
    if resolve_dispatch() == "eth":
        kwargs["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
    device = ttnn.open_device(**kwargs)
    try:
        yield device
    finally:
        ttnn.close_device(device)
