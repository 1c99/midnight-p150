import hashlib

import pytest
import torch

from tt_midnight.reference.arch import MIDNIGHT
from tt_midnight.reference.midnight import build_model, embed, pool, randomize_, stages


def test_full_arch_matches_the_upstream_config():
    with torch.device("meta"):
        m = build_model(MIDNIGHT)
    n = sum(p.numel() for name, p in m.named_parameters() if "mask_token" not in name)
    assert 1.13e9 < n < 1.15e9, n  # 1.14B on the Hub page
    assert len(m.encoder.layer) == 40 and m.config.hidden_size == 1536 and m.config.num_attention_heads == 24
    assert m.encoder.layer[0].mlp.weights_out.in_features == MIDNIGHT.mlp_hidden == 4096
    assert m.embeddings.position_embeddings.shape == (1, 1 + 37 * 37, 1536)
    assert MIDNIGHT.tokens == 257 and MIDNIGHT.out_dim == 3072


def test_stages_reproduce_the_transformers_forward(tiny_arch):
    m = randomize_(build_model(tiny_arch), seed=0)
    x = torch.randn(2, 3, tiny_arch.img, tiny_arch.img)
    s = stages(m, x)
    assert s["embeddings"].shape == (2, tiny_arch.tokens, tiny_arch.dim)
    torch.testing.assert_close(s["final_norm"], m(pixel_values=x).last_hidden_state, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s["embedding"], embed(m, x), rtol=1e-5, atol=1e-5)
    blk = s["embeddings"]
    for i in range(tiny_arch.depth):
        blk = blk + s[f"block{i:02d}.attn"]
        torch.testing.assert_close(blk + s[f"block{i:02d}.mlp"], s[f"block{i:02d}"], rtol=1e-6, atol=1e-6)
        blk = s[f"block{i:02d}"]


def test_pool_is_cls_then_patch_mean():
    t = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    torch.testing.assert_close(pool(t), torch.cat([t[:, 0], t[:, 1:].mean(1)], -1))
    assert pool(t).shape == (2, 6)


def test_randomize_makes_branches_matter(tiny_arch):
    m = randomize_(build_model(tiny_arch), seed=0)
    s = stages(m, torch.randn(1, 3, tiny_arch.img, tiny_arch.img))
    ratio = s["block00.mlp"].norm() / s["embeddings"].norm()
    assert ratio > 0.05, f"branch is {ratio:.3g} of the residual: LayerScale left at init"


def test_a_local_weights_file_other_than_the_pinned_checkpoint_is_refused(tmp_path, monkeypatch):
    from tt_midnight.reference import midnight

    f = tmp_path / "model.safetensors"
    f.write_bytes(b"not the pinned checkpoint")
    monkeypatch.setenv("MIDNIGHT_WEIGHTS", str(f))
    with pytest.raises(ValueError, match="sha256"):
        midnight.weights_file()


def test_a_local_weights_file_with_the_pinned_digest_is_used(tmp_path, monkeypatch):
    from tt_midnight.reference import midnight

    f = tmp_path / "model.safetensors"
    f.write_bytes(b"stand-in")
    monkeypatch.setenv("MIDNIGHT_WEIGHTS", str(f))
    monkeypatch.setattr(midnight, "MIDNIGHT_SHA256", hashlib.sha256(b"stand-in").hexdigest())
    assert midnight.weights_file() == str(f)


def test_the_pinned_digest_is_the_hub_sha256_of_model_safetensors_at_the_pinned_revision():
    from tt_midnight.reference import midnight

    assert midnight.MIDNIGHT_REVISION == "adc6b15679c981cce6f9b018bbad09d16eeeda9f"
    assert midnight.MIDNIGHT_SHA256 == "52c14f20386ca17c2af8a7bf32c31c352668a8fbf6aefc88d86be6eaa0c72ca1"
