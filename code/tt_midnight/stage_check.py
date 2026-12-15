"""Per-stage device-vs-golden metrics (copied from h-optimus-0-p150 `stage_check.py`, Apache-2.0).

A case is (profile, sample, mode):
  chained    pixels -> 40 blocks -> final LayerNorm on device; every stage read back.
  isolated   each block gets the fp32 golden input of that block (localises a bad block).
  perturbed  NEGATIVE CONTROL: chained with 5 % relative Gaussian noise on every matmul weight. Must fail the gates.
  poison     block 0 with the 31 tile-pad rows of qkv set to 30 and to NaN: the 257 real rows must not change.
Results land in <EVIDENCE>/stage/<profile>.<sample>.<mode>.json (EVIDENCE: the p150 host the card cites,
packaging/evidence/p150/wavefive-r7-9700x unless MIDNIGHT_EVIDENCE is set).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from tt_midnight.gates import passes
from tt_midnight.reference.arch import MIDNIGHT as A
from tt_midnight.reference.arch import Arch

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(os.environ.get("MIDNIGHT_EVIDENCE") or ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x")
RESULTS = EVIDENCE / "stage"
GATES = Path(__file__).resolve().parent / "tests" / "test_pcc_device.gates.json"
PERTURB = 0.05
HOST_PCC = 0.99999  # fp32 emulation of the device layout vs the fp32 reference: only summation order differs
STAGES = ["embeddings"] + [f"block{i:02d}{s}" for i in range(A.depth) for s in (".attn", ".mlp", "")] + ["final_norm"]
GATED = [s for s in STAGES if not s.endswith((".attn", ".mlp"))]


def result_path(profile: str, sample: str, mode: str, out: Path | None = None) -> Path:
    out = out or RESULTS
    return out / f"{profile}.{sample}.{mode}.json"


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)


def stage_metrics(golden: torch.Tensor, actual: torch.Tensor) -> dict:
    if golden.shape != actual.shape:
        raise ValueError(f"shape {tuple(actual.shape)} != golden {tuple(golden.shape)}")
    g, a = golden.double(), actual.double()
    err = a - g
    return {"pcc": pcc(g, a), "nrmse": float(err.pow(2).mean().sqrt() / g.std()), "max_abs": float(err.abs().max()),
            "golden_absmax": float(g.abs().max())}


def task_metrics(golden_final: torch.Tensor, final: torch.Tensor) -> dict:
    from tt_midnight.reference.midnight import pool

    patch = cosine(final[:, A.prefix:], golden_final[:, A.prefix:])
    return {"cls_cosine": float(cosine(final[:, 0], golden_final[:, 0]).min()),
            "embedding_cosine": float(cosine(pool(final), pool(golden_final)).min()),
            "patch_cosine_mean": float(patch.mean()), "patch_cosine_min": float(patch.min())}


def failures(result: dict, gates_all: dict) -> list[str]:
    gates = gates_all["stage_gates"][result["profile"]]
    out = []
    for stage in GATED:
        g = gates["embeddings" if stage == "embeddings" else "final_norm" if stage == "final_norm" else "block"]
        m = result["stages"].get(stage)
        if m is None:
            out.append(f"{stage}: missing")
        elif not (passes(m["pcc"], g["pcc"], "min") and passes(m["nrmse"], g["nrmse"], "max")):
            out.append(f"{stage}: pcc {m['pcc']:.6f} (gate {g['pcc']}), nrmse {m['nrmse']:.5f} (gate {g['nrmse']})")
    t, tg = result["task"], gates_all["task_gates"]
    if not passes(t["cls_cosine"], tg["cls_cosine_min"], "min"):
        out.append(f"cls_cosine {t['cls_cosine']:.6f} < {tg['cls_cosine_min']}")
    if not passes(t["embedding_cosine"], tg["embedding_cosine_min"], "min"):
        out.append(f"embedding_cosine {t['embedding_cosine']:.6f} < {tg['embedding_cosine_min']}")
    if not passes(t["patch_cosine_mean"], tg["patch_cosine_mean_min"], "min"):
        out.append(f"patch_cosine_mean {t['patch_cosine_mean']:.6f} < {tg['patch_cosine_mean_min']}")
    return out


GATE_EXIT = 3  # stage_pcc exit code when a case misses its expectation; any other non-zero code is a crash


def exit_code(mode: str, gate_failures: list[str]) -> int:
    """A chained run must meet its gates; the negative control (perturbed) must miss them."""
    bad = bool(gate_failures) if mode == "chained" else not gate_failures if mode == "perturbed" else False
    return GATE_EXIT if bad else 0


def verdict(result: dict, gates_all: dict) -> str:
    """PASS when a case meets its expectation; a chained miss on a profile whose gates are not frozen yet is XFAIL
    (the honest state of a profile that has not reached its targets), on a frozen profile FAIL."""
    if not exit_code(result["mode"], result["gate_failures"]):
        return "PASS"
    return "XFAIL" if result["mode"] == "chained" and not gates_all["frozen"][result["profile"]] else "FAIL"


def freeze_refusal(profile: str, gates_all: dict, results: Path = RESULTS) -> str | None:
    """Why `profile` may not freeze yet, or None: every <profile>.*.chained.json must pass the current gates and have
    a <same case>.perturbed.json negative control that misses them."""
    if gates_all["frozen"][profile]:
        return f"{profile} already frozen"
    chained = sorted(results.glob(f"{profile}.*.chained.json"))
    bad = {p.name: f for p in chained if (f := failures(json.loads(p.read_text()), gates_all))}
    if not chained or bad:
        return f"not green: {bad or 'no chained results'}"
    controls = [p.with_name(p.name[: -len("chained.json")] + "perturbed.json") for p in chained]
    missing = [c.name for c in controls if not c.exists()]
    if missing:
        return f"no negative control (stage_pcc.py --mode perturbed) for: {missing}"
    passing = [c.name for c in controls if not failures(json.loads(c.read_text()), gates_all)]
    if passing:
        return f"negative control passes the gates: {passing}"
    return None


def run_case(device, sd, profile_name: str, sample: str, mode: str) -> dict:
    from tt_midnight import goldens
    from tt_midnight.tt.model import TtMidnight, to_host
    from tt_midnight.tt.profiles import PROFILES

    g = goldens.load(sample)
    t0 = time.perf_counter()
    model = TtMidnight(device, sd, PROFILES[profile_name], perturb=PERTURB if mode == "perturbed" else 0.0)
    upload_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    if mode in ("chained", "perturbed"):
        x = model.embed(g["input"])
        stages = {"embeddings": to_host(x)}
        x, s = model.run(x, capture=True, on_block=lambda i, st: print(
            f"  {profile_name}/{sample}/{mode} block{i:02d} pcc {pcc(g[f'block{i:02d}'], st[f'block{i:02d}']):.6f}",
            flush=True))
        stages.update(s)
    elif mode == "isolated":
        x = model.embed(g["input"])
        stages = {"embeddings": to_host(x)}
        for i in range(A.depth):
            y = model.block(i, model.upload_tokens(g["embeddings" if i == 0 else f"block{i - 1:02d}"]), stages)
            stages[f"block{i:02d}"] = to_host(y)
            print(f"  {profile_name}/{sample}/isolated block{i:02d} pcc {pcc(g[f'block{i:02d}'], stages[f'block{i:02d}']):.6f}",
                  flush=True)
        x = model.upload_tokens(g[f"block{A.depth - 1:02d}"])
    else:
        raise ValueError(mode)
    stages["final_norm"] = to_host(model.final_norm(x))
    device_s = time.perf_counter() - t0
    result = {"profile": profile_name, "sample": sample, "mode": mode,
              "stages": {k: stage_metrics(g[k], stages[k]) for k in STAGES if k in stages},
              "task": task_metrics(g["final_norm"], stages["final_norm"]),
              "wall_s": {"weights_upload": round(upload_s, 1), "forward_with_readbacks": round(device_s, 1)},
              "note": "p150 wall times of the staged forward with a host readback per stage, not inference latency"}
    result["gate_failures"] = failures(result, json.loads(GATES.read_text()))
    out = result_path(profile_name, sample, mode)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    return result


def run_poison(device, sd, profile_name: str, sample: str) -> dict:
    """Block 0 on the golden input: clean, then the tile-pad rows of qkv set to 30 and to NaN. 30 in K gives logits
    ~1e2, so an unmasked pad key would dominate its softmax row; NaN is the positive control that the poison lands."""
    from tt_midnight import goldens
    from tt_midnight.tt.model import TtMidnight, to_host
    from tt_midnight.tt.profiles import PROFILES

    g = goldens.load(sample)
    model = TtMidnight(device, sd, PROFILES[profile_name], stop=1, with_ends=False)
    clean = to_host(model.block(0, model.upload_tokens(g["embeddings"])))
    result = {"profile": profile_name, "sample": sample, "mode": "poison", "rows": clean.shape[1],
              "pcc_clean_vs_golden": pcc(g["block00"], clean)}
    for name, value in (("finite_30", 30.0), ("nan", float("nan"))):
        model.poison_pad = value
        out = to_host(model.block(0, model.upload_tokens(g["embeddings"])))
        result[name] = {"max_abs_diff_real_rows": float((clean - out).abs().nan_to_num(float("inf")).max()),
                        "nan_count": int(out.isnan().sum())}
    out = result_path(profile_name, sample, "poison")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    return result


@torch.no_grad()
def host_emulation(sd, golden: dict, arch: Arch = A) -> dict:
    """The device weight layout (im2col embed, folded blocks, final LayerNorm) run in fp32 torch on a state dict,
    stage by stage against fp32 goldens. Checks an export before any sim time is spent on it."""
    from tt_midnight.tt.weights import block_tensors, embed_tables, final_norm_tensors, host_block, im2col

    w, table = embed_tables(sd, arch)
    x = im2col(golden["input"], arch) @ w + table
    got = {"embeddings": x}
    for i in range(arch.depth):
        x = got[f"block{i:02d}"] = host_block(block_tensors(sd, i, arch), x, arch)
    got["final_norm"] = torch.nn.functional.layer_norm(x, (arch.dim,), *final_norm_tensors(sd), arch.ln_eps)
    stages = {k: stage_metrics(golden[k], v) for k, v in got.items()}
    return {"stages": stages, "failures": [f"{k}: pcc {m['pcc']:.7f} < {HOST_PCC}" for k, m in stages.items()
                                           if not passes(m["pcc"], HOST_PCC, "min")]}
