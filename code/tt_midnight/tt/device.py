"""Open one p150: `tt_med_common.device` (vendored under `tt_midnight._vendor`). TT_DISPATCH_CORE_TYPE picks the dispatch
core type (auto | eth | worker): eth under the simulator (TT_METAL_SIMULATOR set), auto on hardware, which is the
stock worker dispatch (an 11 x 10 grid) on the pinned 18b718f8 tree because it has no Blackhole ETH-dispatch patch."""

from tt_midnight._vendor.tt_med_common.device import open_p150, resolve_dispatch  # noqa: F401  (this module is the port's API)
