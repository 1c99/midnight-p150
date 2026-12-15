"""Pin the end-to-end tiles of test_e2e_device.py: NCT-CRC-HE CRC-VAL-HE-7K tiles (CC-BY-4.0, HF mirror
1aurent/NCT-CRC-HE @ 97765ecb) by parquet shard, row and sha256, plus the shipped CMU-1 sample tiles.

    PYTHONPATH=code .venv/bin/python code/scripts/make_e2e_subsets.py > code/tt_midnight/tests/e2e_subsets.json

gate: cmu1_t0 + one tile of each of the first 7 classes (batch 8). heldout: cmu1_t1, cmu1_t2 + one tile of each of
the 9 classes + 5 more (batch 16). Seeded; the heldout tiles never overlap the gate tiles.
"""

import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from tt_midnight.reference.midnight import DATA

NAMES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
rows = []
for f in sorted(glob.glob(str(DATA / "nct" / "data" / "CRC_VAL_HE_7K-*.parquet"))):
    t = pq.read_table(f)
    for i, (img, lab) in enumerate(zip(t.column("image").to_pylist(), t.column("label").to_pylist())):
        rows.append({"shard": Path(f).name, "row": i, "path": img["path"], "label": NAMES[lab],
                     "sha256": hashlib.sha256(img["bytes"]).hexdigest()})
rng = np.random.default_rng(1130)
by = {n: [r for r in rows if r["label"] == n] for n in NAMES}
pick = {n: [by[n][k] for k in rng.permutation(len(by[n]))[:2]] for n in NAMES}
gate = [pick[n][0] for n in NAMES[:7]]
held = [pick[n][1] for n in NAMES] + [pick[n][0] for n in NAMES[7:]]
extra = [r for r in (by[n][k] for n in NAMES[:3] for k in rng.permutation(len(by[n]))[:1])
         if r not in gate + held][:3]
held += extra
print(json.dumps({"source": "1aurent/NCT-CRC-HE@97765ecb CRC_VAL_HE_7K (Kather et al., Zenodo 1214456, CC-BY-4.0)",
                  "splits": {"gate": {"samples": ["cmu1_t0"], "nct": gate},
                             "heldout": {"samples": ["cmu1_t1", "cmu1_t2"], "nct": held}}}, indent=1))
