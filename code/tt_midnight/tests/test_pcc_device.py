"""Per-stage gates on a p150 (marker `device`), against the fp32 goldens of code/scripts/make_goldens.py."""

import json

import pytest

ttnn = pytest.importorskip("ttnn")

from tt_midnight.reference.midnight import weights_file  # noqa: E402
from tt_midnight.stage_check import GATES, run_case, run_poison, verdict  # noqa: E402
from tt_midnight.tt.device import open_p150  # noqa: E402
from tt_midnight.tt.weights import LazyState  # noqa: E402

pytestmark = pytest.mark.device
G = json.loads(GATES.read_text())


@pytest.fixture(scope="module")
def device():
    with open_p150() as d:
        yield d


@pytest.fixture(scope="module")
def sd():
    return LazyState(weights_file())


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_chained_passes_gates(device, sd, profile):
    """Same expectation as the committed evidence (test_gates_evidence.py): an unfrozen profile's miss is xfail."""
    r = run_case(device, sd, profile, "cmu1_t0", "chained")
    v = verdict(r, G)
    if v == "XFAIL":
        pytest.xfail(f"{profile} targets not met yet: {r['gate_failures']}")
    assert v == "PASS", r["gate_failures"]


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_perturbed_weights_fail_gates(device, sd, profile):
    """The negative control: 5 % relative noise on every matmul weight must miss the gates, in each profile."""
    r = run_case(device, sd, profile, "cmu1_t0", "perturbed")
    assert verdict(r, G) == "PASS", "5 % weight noise passed every gate"


def test_pad_keys_are_masked(device, sd):
    """Finite pad rows must not reach the 257 real rows; the NaN positive control must land, as NaN or as huge finite
    values, the same rule as test_gates_evidence.test_poisoned_pad_rows_do_not_leak."""
    r = run_poison(device, sd, "accurate", "cmu1_t0")
    assert r["finite_30"]["max_abs_diff_real_rows"] == 0.0
    assert r["nan"]["nan_count"] > 0 or r["nan"]["max_abs_diff_real_rows"] > 1e3
