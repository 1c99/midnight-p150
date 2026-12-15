"""Per-stage gates on a p150 for (profile, sample, mode) cases; see tt_midnight/stage_check.py. Every case runs in
one device session (one open), the product of --profile, --sample and --mode.

  flock ~/.p150.lock python code/scripts/stage_pcc.py --profile fast accurate --sample cmu1_t0 --mode chained perturbed

Exit code 3 (stage_check.GATE_EXIT) when a chained run misses a gate or the perturbed negative control meets them all.
"""

import argparse
import gc
import itertools
import json
import sys

import torch

from tt_midnight.reference.midnight import weights_file
from tt_midnight.stage_check import GATE_EXIT, exit_code, run_case, run_poison
from tt_midnight.tt.device import open_p150
from tt_midnight.tt.weights import LazyState

ap = argparse.ArgumentParser()
ap.add_argument("--profile", nargs="+", required=True)
ap.add_argument("--sample", nargs="+", default=["cmu1_t0"])
ap.add_argument("--mode", nargs="+", default=["chained"], choices=["chained", "isolated", "perturbed", "poison"])
args = ap.parse_args()
torch.set_num_threads(4)
sd = LazyState(weights_file())
codes = []
with open_p150() as dev:
    for profile, sample, mode in itertools.product(args.profile, args.sample, args.mode):
        if mode == "poison":
            print("RESULT", json.dumps(run_poison(dev, sd, profile, sample)), flush=True)
            continue
        r = run_case(dev, sd, profile, sample, mode)
        print("RESULT", json.dumps({k: r[k] for k in ("profile", "sample", "mode", "task", "wall_s", "gate_failures")}),
              flush=True)
        codes.append(exit_code(mode, r["gate_failures"]))
        del r
        gc.collect()  # drops the case's TtMidnight, so its device weights are freed before the next upload
sys.exit(GATE_EXIT if any(codes) else 0)
