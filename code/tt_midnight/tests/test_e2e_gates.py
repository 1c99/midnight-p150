"""The end-to-end gates file: frozen gates must hold, unmet targets are reported as such, and none can be loosened."""

import json
from pathlib import Path

import pytest

from tt_midnight._vendor.tt_med_common.gates import e2e_verdict
from tt_midnight.stage_check import EVIDENCE

HERE = Path(__file__).resolve().parent
DOC = json.loads((HERE / "test_e2e_device.gates.json").read_text())
SET_BEFORE_THE_FIRST_RUN = {"cls_cosine": 0.999, "embedding_cosine": 0.999, "patch_cosine_mean": 0.9995,
                            "batch_vs_single_embedding_cosine": 0.9999}
FROZEN: set[str] = {f"{s}.{m}" for s in ("sample", "gate", "heldout")
                     for m in ("cls_cosine", "embedding_cosine", "batch_vs_single_embedding_cosine")} | {
    "sample.patch_cosine_mean"}
FLOORS_AT_THE_FIRST_P150_RUN: dict[str, float] = {"gate.patch_cosine_mean": 0.9985, "heldout.patch_cosine_mean": 0.995}

G = {"gates": {"gate.cls_cosine": {"threshold": 0.999, "direction": "min"}},
     "targets_not_met": {"gate.patch_cosine_mean": {"threshold": 0.9995, "direction": "min",
                                                    "regression_floor": {"threshold": 0.9965, "direction": "min"}}}}


def test_all_met_is_pass():
    assert e2e_verdict(G, "gate", {"cls_cosine": 0.9999, "patch_cosine_mean": 0.9996})[0] == "PASS"


def test_a_frozen_gate_miss_is_fail_even_when_a_target_also_misses():
    v, msgs = e2e_verdict(G, "gate", {"cls_cosine": 0.99, "patch_cosine_mean": 0.99})
    assert v == "FAIL" and any("cls_cosine" in m for m in msgs)


def test_an_unmet_target_alone_is_xfail_with_the_number():
    v, msgs = e2e_verdict(G, "gate", {"cls_cosine": 0.9999, "patch_cosine_mean": 0.997})
    assert v == "XFAIL" and "0.997" in msgs[0]


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), "0.999"])
def test_a_missing_or_non_finite_target_metric_is_fail(value):
    metrics = {"cls_cosine": 0.9999} if value is None else {"cls_cosine": 0.9999, "patch_cosine_mean": value}
    assert e2e_verdict(G, "gate", metrics)[0] == "FAIL"


def test_a_target_below_its_regression_floor_is_fail_with_the_number():
    v, msgs = e2e_verdict(G, "gate", {"cls_cosine": 0.9999, "patch_cosine_mean": 0.5})
    assert v == "FAIL" and any("0.5" in m and "regression_floor" in m for m in msgs)


def test_a_target_without_a_regression_floor_is_fail():
    target = {"threshold": 0.9995, "direction": "min"}
    doc = {"gates": G["gates"], "targets_not_met": {"gate.patch_cosine_mean": target}}
    assert e2e_verdict(doc, "gate", {"cls_cosine": 0.9999, "patch_cosine_mean": 0.997})[0] == "FAIL"


@pytest.mark.parametrize("split", ["sample", "gate", "heldout"])
@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_the_committed_p150_results_keep_their_verdict(split, profile):
    r = json.loads((EVIDENCE / "e2e" / f"e2e.{split}.{profile}.json").read_text())
    assert e2e_verdict(DOC, split, r["metrics"])[0] == r["verdict"]


@pytest.mark.parametrize("section", ["gates", "targets_not_met"])
def test_no_threshold_is_looser_than_the_one_set_before_the_first_run(section):
    for key, g in DOC.get(section, {}).items():
        metric = key.split(".", 1)[1]
        assert g["direction"] == "min" and g["threshold"] >= SET_BEFORE_THE_FIRST_RUN[metric], key


def test_every_gate_set_before_the_first_run_is_still_listed():
    keys = set(DOC["gates"]) | set(DOC.get("targets_not_met", {}))
    assert keys == {f"{s}.{m}" for s in ("sample", "gate", "heldout") for m in SET_BEFORE_THE_FIRST_RUN}


def test_no_frozen_gate_moved_to_the_unmet_targets():
    assert FROZEN <= set(DOC["gates"]), FROZEN - set(DOC["gates"])
    assert set(DOC.get("targets_not_met", {})) <= set(FLOORS_AT_THE_FIRST_P150_RUN)


def test_no_regression_floor_is_looser_than_the_one_set_at_the_first_p150_run():
    for key, g in DOC.get("targets_not_met", {}).items():
        floor = g["regression_floor"]
        assert floor["direction"] == "min" and floor["threshold"] >= FLOORS_AT_THE_FIRST_P150_RUN[key], key
        assert floor["threshold"] < g["threshold"], key


def test_frozen_gates_were_frozen_from_a_passing_value():
    for key, g in DOC["gates"].items():
        if key not in FROZEN:
            assert g["value_at_freeze"] is None, f"{key} froze: add it to FROZEN"
            continue
        assert g["value_at_freeze"] is not None and g["value_at_freeze"] >= g["threshold"], key


def test_every_unmet_target_records_the_owner_decision():
    for key, g in DOC.get("targets_not_met", {}).items():
        assert g.get("owner_decision"), key
