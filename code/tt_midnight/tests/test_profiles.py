"""The precision profiles the device graph uploads with (tt/model.py reads only PROFILES)."""

from tt_midnight.tt.profiles import PROFILES
from tt_midnight.tt.weights import MATMUL_WEIGHTS


def test_fast_keeps_fc2_in_bf16_and_the_other_block_matmul_weights_in_bfloat8_b():
    # Measured on h-optimus-0-p150 (its dev/fast_ablation.py, eval/host/fast_ablation.jsonl): on the host emulation
    # fc2 in bf16 is the one weight that moves fast's final LayerNorm toward accurate.
    fast = PROFILES["fast"]
    assert {w: fast.dtype_of(w) for w in MATMUL_WEIGHTS} == {
        "qkv_w": "bfloat8_b", "proj_w": "bfloat8_b", "fc1_w": "bfloat8_b", "fc1g_w": "bfloat8_b", "fc2_w": "bfloat16"}


def test_accurate_uploads_every_block_matmul_weight_in_bf16():
    assert {PROFILES["accurate"].dtype_of(w) for w in MATMUL_WEIGHTS} == {"bfloat16"}


def test_fast_runs_attention_at_hifi4_with_fp32_accumulation():
    # Measured on h-optimus-0-p150 on ttsim (its dev/fast_variants.py, eval/sim/fast_variants.cmu1_t0.jsonl): SDPA at
    # HiFi4 is the knob that moves fast's attention branch furthest toward accurate.
    sdpa = PROFILES["fast"].sdpa
    assert (sdpa.fidelity, sdpa.fp32_acc) == ("HiFi4", True)
