"""Gate logic on synthetic results: NaN, a scaled output and a missing stage must fail; an exact copy passes."""

import json
import math

import torch

from tt_midnight.stage_check import GATES, STAGES, failures, stage_metrics, task_metrics

G = json.loads(GATES.read_text())


def result_from(golden: dict, actual: dict, profile="fast") -> dict:
    return {"profile": profile, "stages": {k: stage_metrics(golden[k], actual[k]) for k in STAGES if k in actual},
            "task": task_metrics(golden["final_norm"], actual["final_norm"])}


def fake_golden(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(1, 257, 64, generator=g) for k in STAGES}


def test_exact_copy_passes():
    g = fake_golden()
    assert failures(result_from(g, g), G) == []


def test_nan_fails_every_way():
    g = fake_golden()
    a = dict(g, block17=torch.full_like(g["block17"], math.nan))
    assert any(f.startswith("block17") for f in failures(result_from(g, a), G))


def test_scaled_output_fails_on_nrmse_not_pcc():
    g = fake_golden()
    a = dict(g, final_norm=g["final_norm"] * 1.2)
    r = result_from(g, a)
    assert r["stages"]["final_norm"]["pcc"] > 0.9999
    assert any(f.startswith("final_norm") for f in failures(r, G))


def test_missing_stage_fails():
    g = fake_golden()
    a = {k: v for k, v in g.items() if k != "block39"}
    assert any("block39" in f for f in failures(result_from(g, a), G))


def test_result_path_names_profile_sample_mode():
    from tt_midnight.stage_check import RESULTS, result_path

    assert result_path("fast", "cmu1_t0", "chained") == RESULTS / "fast.cmu1_t0.chained.json"


def test_host_emulation_check_passes_true_weights_and_fails_perturbed(tiny_arch):
    from tt_midnight.reference.midnight import build_model, randomize_, stages
    from tt_midnight.stage_check import HOST_PCC, host_emulation

    m = randomize_(build_model(tiny_arch), seed=3)
    sd = m.state_dict()
    px = torch.randn(1, 3, tiny_arch.img, tiny_arch.img)
    g = dict(stages(m, px), input=px)
    good = host_emulation(sd, g, tiny_arch)
    assert good["failures"] == [] and min(v["pcc"] for v in good["stages"].values()) >= HOST_PCC
    bad_sd = dict(sd)
    key = "encoder.layer.1.attention.attention.query.weight"
    bad_sd[key] = sd[key] + 0.3 * sd[key].std() * torch.randn(sd[key].shape, generator=torch.Generator().manual_seed(0))
    assert host_emulation(bad_sd, g, tiny_arch)["failures"]


def test_verdict_and_exit_code_follow_the_case_expectation():
    from tt_midnight.stage_check import GATE_EXIT, exit_code, verdict

    gates = {**G, "frozen": {"accurate": {"x": 1}, "fast": False}}
    for profile, mode, fails, want in [("accurate", "chained", [], "PASS"), ("accurate", "chained", ["b"], "FAIL"),
                                       ("fast", "chained", ["b"], "XFAIL"), ("fast", "chained", [], "PASS"),
                                       ("accurate", "perturbed", ["b"], "PASS"), ("accurate", "perturbed", [], "FAIL")]:
        assert verdict({"profile": profile, "mode": mode, "gate_failures": fails}, gates) == want, (profile, mode, fails)
    assert exit_code("chained", ["b"]) == GATE_EXIT and exit_code("perturbed", []) == GATE_EXIT
    assert exit_code("chained", []) == 0 and exit_code("perturbed", ["b"]) == 0 and exit_code("isolated", ["b"]) == 0


def test_freeze_needs_a_failing_control_for_every_chained_case(tmp_path):
    from tt_midnight.stage_check import freeze_refusal

    gold = fake_golden()
    green = {**result_from(gold, gold, "fast"), "mode": "chained"}
    red = {**result_from(gold, {k: v * 0 for k, v in gold.items()}, "fast"), "mode": "perturbed"}
    gates = {**G, "frozen": {"accurate": False, "fast": False}}
    (tmp_path / "fast.a.chained.json").write_text(json.dumps(green))
    (tmp_path / "fast.b.chained.json").write_text(json.dumps(green))
    (tmp_path / "fast.a.perturbed.json").write_text(json.dumps(red))
    assert "fast.b.perturbed.json" in freeze_refusal("fast", gates, tmp_path)
    (tmp_path / "fast.b.perturbed.json").write_text(json.dumps(green))
    assert "passes the gates" in freeze_refusal("fast", gates, tmp_path)
    (tmp_path / "fast.b.perturbed.json").write_text(json.dumps(red))
    assert freeze_refusal("fast", gates, tmp_path) is None

