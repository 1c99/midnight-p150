"""Print the accuracy part of the card's performance block from the p150 evidence (stage_check.EVIDENCE):
stage/<profile>.cmu1_t0.{chained,perturbed}.json and e2e/e2e.<split>.<profile>.json.

  PYTHONPATH=code python code/scripts/card_performance.py   (pasted into tt-model.yaml card.performance)

The checker's column headers name ttsim; this package never ran on ttsim, so every cell says so and gives the p150a
value.
"""

import json
from pathlib import Path

from tt_midnight.stage_check import GATED, GATES, RESULTS, failures

G = json.loads(GATES.read_text())
E2E = RESULTS.parent / "e2e"
SAMPLE = "cmu1_t0"
PROFILES = ("fast", "accurate")


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


chained = {p: load(RESULTS / f"{p}.{SAMPLE}.chained.json") for p in PROFILES}
perturbed = {p: load(RESULTS / f"{p}.{SAMPLE}.perturbed.json") for p in PROFILES}
e2e = {(s, p): load(E2E / f"e2e.{s}.{p}.json") for s in ("sample", "gate", "heldout") for p in PROFILES}


def cell(v) -> str:
    return "not run" if v is None else f"not run on ttsim; p150a {v:.6f}"


def worst_block(r):
    b = {k: v for k, v in r["stages"].items() if k in GATED and k.startswith("block")}
    k = min(b, key=lambda n: b[n]["pcc"])
    return b[k]["pcc"], k


print("| eval | split | this package, fast (ttsim) | this package, accurate (ttsim) | fp32 CPU reference | N |")
print("| --- | --- | --- | --- | --- | --- |")
for split, label in (("sample", "sample"), ("gate", "gate"), ("heldout", "held-out")):
    for key, name in (("embedding_cosine", "Embedding (CLS and patch mean) cosine to the fp32 reference, worst tile"),
                      ("cls_cosine", "CLS cosine to the fp32 reference, worst tile"),
                      ("patch_cosine_mean", "Patch-token cosine, mean per tile, worst tile")):
        vals = [e2e[(split, p)]["metrics"][key] if e2e[(split, p)] else None for p in PROFILES]
        n = next((e2e[(split, p)]["n"] for p in PROFILES if e2e[(split, p)]), "-")
        print(f"| {name} | {label} | {cell(vals[0])} | {cell(vals[1])} | 1 | {n} |")

gates = G["stage_gates"]["accurate"]
print("\n| stage | PCC gate | fast (ttsim) | accurate (ttsim) | N |")
print("| --- | --- | --- | --- | --- |")
for stage, gate in (("embeddings", gates["embeddings"]["pcc"]), ("final_norm", gates["final_norm"]["pcc"])):
    label = "embeddings" if stage == "embeddings" else "final LayerNorm"
    print(f"| {label} | {gate} | " + " | ".join(cell(chained[p]["stages"][stage]["pcc"]) for p in PROFILES) + " | 1 |")
wb = {p: worst_block(chained[p]) for p in PROFILES}
print(f"| worst of 40 blocks | {gates['block']['pcc']} | "
      + " | ".join(f"not run on ttsim; p150a {wb[p][0]:.6f} ({wb[p][1]})" for p in PROFILES) + " | 1 |")
print()
for p in PROFILES:
    f = failures(chained[p], G)
    print(f"- {p}: {'meets every stage gate on the p150a' if not f else 'misses ' + '; '.join(f)}.")
for p in PROFILES:
    f = failures(perturbed[p], G)
    print(f"- Negative control ({p}, 5 % relative noise on every matmul weight): "
          f"{'fails the gates as it must (' + f[0] + ')' if f else 'PASSES the gates, so they do not detect it'}.")
