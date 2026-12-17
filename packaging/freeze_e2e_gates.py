"""Fill value_at_freeze / frozen_at of code/tt_midnight/tests/test_e2e_device.gates.json from the first green p150 run.

    .venv/bin/python packaging/freeze_e2e_gates.py

Sources: packaging/evidence/p150/e2e/e2e.<split>.<profile>.json (test_e2e_device.py with MIDNIGHT_E2E_OUT). Each
value is the worse of the two profiles. Thresholds are never touched. Refuses when a source is missing, ran on the
simulator, or fails a threshold, or when a gate is already frozen.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from tt_midnight._vendor.tt_med_common.gates import passes  # noqa: E402  (targets_not_met entries are left as they are)

GATES = ROOT / "code/tt_midnight/tests/test_e2e_device.gates.json"
EVIDENCE = ROOT / "packaging/evidence/p150/e2e"
PROFILES = ("fast", "accurate")

d = json.loads(GATES.read_text())
now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
for key, g in d["gates"].items():
    if g["value_at_freeze"] is not None:
        sys.exit(f"{key}: already frozen at {g['frozen_at']}")
    split, metric = key.split(".", 1)
    by = {}
    for p in PROFILES:
        f = EVIDENCE / f"e2e.{split}.{p}.json"
        if not f.is_file():
            sys.exit(f"{f.relative_to(ROOT)}: missing")
        r = json.loads(f.read_text())
        if r["simulator"]:
            sys.exit(f"{f.name}: a simulator run; freeze from the p150 run")
        by[p] = r["metrics"][metric]
        if not passes(by[p], g["threshold"], g["direction"]):
            sys.exit(f"{key} {p} = {by[p]} fails {g['direction']} {g['threshold']}: not green, not frozen")
    g.update(value_at_freeze=(min if g["direction"] == "min" else max)(by.values()), frozen_at=now, by_profile=by,
             source={p: f"packaging/evidence/p150/e2e/e2e.{split}.{p}.json" for p in PROFILES})
GATES.write_text(json.dumps(d, indent=1) + "\n")
print("frozen", len(d["gates"]), "gates")
