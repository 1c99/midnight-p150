"""The committed p150 stage results under packaging/evidence/p150/stage/ against the gates file: chained runs pass, the negative control
fails, the pad-key poison leaves real rows unchanged. Host only; skips a result file that is not there yet."""

import json
from pathlib import Path

import pytest

from tt_midnight.stage_check import GATES, RESULTS, failures

G = json.loads(GATES.read_text())


def load(name: str) -> dict:
    p = RESULTS / name
    if not p.exists():
        pytest.skip(f"{name} not committed")
    return json.loads(p.read_text())


@pytest.mark.parametrize("name", sorted(p.name for p in Path(RESULTS).glob("*.chained.json")) or ["none.chained.json"])
def test_chained_results_pass_gates(name):
    """A profile's gates freeze at its first green run. A frozen profile's results must pass; an unfrozen profile's
    failing result is the honest state and shows as xfail with its failures."""
    r = load(name)
    f = failures(r, G)
    if f and not G["frozen"][r["profile"]]:
        pytest.xfail(f"{r['profile']} targets not met yet: {f}")
    assert f == []


@pytest.mark.parametrize("name", sorted(p.name for p in Path(RESULTS).glob("*.perturbed.json")) or ["none.perturbed.json"])
def test_negative_control_fails_gates(name):
    assert failures(load(name), G)


@pytest.mark.parametrize("name", sorted(p.name for p in Path(RESULTS).glob("*.poison.json")) or ["none.poison.json"])
def test_poisoned_pad_rows_do_not_leak(name):
    r = load(name)
    assert r["finite_30"]["max_abs_diff_real_rows"] == 0.0, "a finite pad key leaked into the 257 real rows"
    # Positive control: the NaN poison must visibly land, as NaN or as huge finite values.
    nan = r["nan"]
    assert nan["nan_count"] > 0 or nan["max_abs_diff_real_rows"] > 1e3, "the poison never reached the computation"


@pytest.mark.parametrize("profile", sorted(G["stage_gates"]))
def test_gates_frozen_after_first_green(profile):
    runs = [json.loads(p.read_text()) for p in Path(RESULTS).glob(f"{profile}.*.chained.json")]
    if any(not failures(r, G) for r in runs):
        assert G["frozen"][profile], f"a green {profile} run exists: python code/scripts/freeze_gates.py --profile {profile}"


# The thresholds each profile froze at, copied here from the gates file at the freeze commit. Living outside the
# gates file, they catch an edit that lowers a live gate and its stage_gates_at_freeze record together.
PINNED_AT_FREEZE: dict = {
    p: {"commit": "6bd4579", "stage_gates": {"embeddings": {"pcc": 0.9999, "nrmse": 0.015}, "block": {"pcc": 0.999, "nrmse": 0.045}, "final_norm": {"pcc": 0.9995, "nrmse": 0.032}},
        "task_gates": {"cls_cosine_min": 0.999, "embedding_cosine_min": 0.999, "patch_cosine_mean_min": 0.9995}}
    for p in ("accurate", "fast")
}


def loosened_gates(g: dict, profile: str) -> list[str]:
    from tt_midnight.gates import loosened

    f = g["frozen"][profile]
    out = []
    for was_stage, was_task in ((f["stage_gates_at_freeze"], f["task_gates_at_freeze"]),
                                (PINNED_AT_FREEZE[profile]["stage_gates"], PINNED_AT_FREEZE[profile]["task_gates"])):
        for stage, was in was_stage.items():
            now = g["stage_gates"][profile][stage]
            if loosened(now["pcc"], was["pcc"], "min") or loosened(now["nrmse"], was["nrmse"], "max"):
                out.append(stage)
        out += [key for key, was in was_task.items() if loosened(g["task_gates"][key], was, "min")]
    return out


@pytest.mark.parametrize("profile", sorted(G["stage_gates"]))
def test_frozen_gates_never_loosen(profile):
    if not G["frozen"][profile]:
        pytest.skip(f"{profile} not frozen")
    assert profile in PINNED_AT_FREEZE, f"{profile} froze: copy its thresholds into PINNED_AT_FREEZE"
    assert G["frozen"][profile]["commit"] == PINNED_AT_FREEZE[profile]["commit"]
    assert loosened_gates(G, profile) == []


def test_lowering_a_gate_and_its_freeze_record_together_is_caught():
    import copy

    if not PINNED_AT_FREEZE:
        pytest.skip("no profile frozen yet")
    g = copy.deepcopy(G)
    for p in PINNED_AT_FREEZE:
        for d in (g["stage_gates"][p], g["frozen"][p]["stage_gates_at_freeze"]):
            d["final_norm"]["pcc"] = 0.99
        assert "final_norm" in loosened_gates(g, p)
    g = copy.deepcopy(G)
    p = next(iter(PINNED_AT_FREEZE))
    g["stage_gates"][p]["block"]["pcc"] = 0.9997  # tightening is allowed
    assert loosened_gates(g, p) == []
