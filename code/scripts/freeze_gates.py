"""Freeze one profile's gates in test_pcc_device.gates.json at its first green run: refuses unless every
packaging/evidence/p150/stage/<profile>.*.chained.json passes the current targets and has a matching .perturbed.json that fails them
(stage_check.freeze_refusal). Never changes a threshold.

  python code/scripts/freeze_gates.py --profile accurate
"""

import argparse
import json
import subprocess

from tt_midnight.stage_check import GATES, RESULTS, freeze_refusal

ap = argparse.ArgumentParser()
ap.add_argument("--profile", required=True)
profile = ap.parse_args().profile
g = json.loads(GATES.read_text())
why = freeze_refusal(profile, g)
if why:
    raise SystemExit(why)
chained = sorted(RESULTS.glob(f"{profile}.*.chained.json"))
perturbed = [p.with_name(p.name[: -len("chained.json")] + "perturbed.json") for p in chained]
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
g["frozen"][profile] = {"commit": commit, "first_green": [p.name for p in chained],
                        "negative_controls": [p.name for p in perturbed],
                        "stage_gates_at_freeze": g["stage_gates"][profile], "task_gates_at_freeze": g["task_gates"],
                        "guard": "tests/test_gates_evidence.py; a gate change must not loosen (gates.loosened)"}
GATES.write_text(json.dumps(g, indent=1) + "\n")
print("frozen", profile, "at", commit, [p.name for p in chained])
