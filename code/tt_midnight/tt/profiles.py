"""Precision profiles for the TTNN encoder: one table, `fast` and `accurate`. `model.py` reads only this table.

Copied from h-optimus-0-p150 `tt_hoptimus/tt/profiles.py` (Apache-2.0; itself from rad-dino-p150). Midnight keeps the
field choices unchanged. Both profiles run the residual stream in fp32 (`model.py` RESIDUAL), which is not a profile
field. Every number and path in the two "Why" paragraphs below was measured on h-optimus-0-p150 (ViT-g/14 with
stand-in DINOv2 weights, bf16 residual) and lives in that repo; none was re-measured on Midnight.

  accurate  bf16 weights, every matmul / LayerNorm / SDPA at HiFi4 with fp32 dest accumulation.
  fast      bfloat8_b block matmul weights except fc2 (bf16), matmuls HiFi3, SDPA HiFi4 (not RAD-DINO's HiFi2, see
            below), both fp32 accumulation; LayerNorm HiFi4 + fp32 acc.

Why fast keeps fc2 in bf16 (stand-in weights; dev/fast_ablation.py emulates the device rounding on the host,
eval/host/fast_ablation.jsonl): all-bfloat8_b fast missed final_norm pcc 0.9995 on ttsim (0.999487). On the
emulation at fast's fidelity, fc2 alone in bf16 lifts final_norm pcc by 5e-5 to 1e-4 on each of 3 tiles, about two
thirds of the gap to accurate; any other single weight moves it by -2e-5 to +4e-5, and proj on top of fc2 adds 1e-5
on average, inside that scatter. On ttsim (jobs/fast.t0.chained.fc2bf16.log) fc2 in bf16 makes blocks 0-25 match
accurate and lifts final_norm to 0.999506 / nrmse 0.03151 (both pass); mean patch cosine 0.999494 still misses 0.9995.
The emulation overstated the gain: the late blocks' attention branch keeps most of fast's error.

Why fast's SDPA is HiFi4 (ttsim, isolated blocks 35 and 38 on golden inputs, dev/fast_variants.py,
eval/sim/fast_variants.cmu1_t0.jsonl): attention-branch nrmse 0.02495 / 0.03313 at HiFi2, 0.02171 / 0.03092 at
HiFi4 (accurate 0.01821 / 0.02836). proj in bf16 gives 0.02392 / 0.03199, HiFi4 matmuls and qkv in bf16 less.
fc2 in bf16 + SDPA HiFi4, chained on ttsim: final_norm pcc 0.999556 / nrmse 0.02995, mean patch cosine 0.999547,
every gate met (eval/sim/fast.cmu1_t0.chained.json); its 5 % weight-noise control fails (fast.cmu1_t0.perturbed.json).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Kernel:
    fidelity: str
    fp32_acc: bool
    approx: bool = False


HIFI4_FP32 = Kernel("HiFi4", True)
HIFI3_FP32 = Kernel("HiFi3", True)
HIFI2_FP32 = Kernel("HiFi2", True)


@dataclass(frozen=True)
class Profile:
    name: str
    weight_dtype: str
    matmul: Kernel
    layernorm: Kernel
    sdpa: Kernel | None  # None = the op's own default config
    embed_weight_dtype: str = "bfloat16"
    weight_dtype_overrides: tuple[tuple[str, str], ...] = ()

    def dtype_of(self, weight: str) -> str:
        return dict(self.weight_dtype_overrides).get(weight, self.weight_dtype)


PROFILES: dict[str, Profile] = {
    "accurate": Profile("accurate", weight_dtype="bfloat16", matmul=HIFI4_FP32, layernorm=HIFI4_FP32, sdpa=HIFI4_FP32),
    "fast": Profile("fast", weight_dtype="bfloat8_b", matmul=HIFI3_FP32, layernorm=HIFI4_FP32, sdpa=HIFI4_FP32,
                    weight_dtype_overrides=(("fc2_w", "bfloat16"),)),
}
