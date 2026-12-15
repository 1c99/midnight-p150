"""The device weight layout, run as plain fp32 torch ops in the device graph's order, reproduces the reference."""

import torch

from tt_midnight.reference.midnight import build_model, randomize_, stages
from tt_midnight.tt.weights import TILE, block_tensors, embed_tables, host_block, im2col, position_table, swiglu_pairs


def test_folded_layout_reproduces_reference(tiny_arch):
    m = randomize_(build_model(tiny_arch), seed=1)
    sd = m.state_dict()
    px = torch.randn(2, 3, tiny_arch.img, tiny_arch.img)
    s = stages(m, px)
    w, table = embed_tables(sd, tiny_arch)
    x = im2col(px, tiny_arch) @ w + table
    torch.testing.assert_close(x, s["embeddings"], rtol=1e-5, atol=1e-5)
    for i in range(tiny_arch.depth):
        x = host_block(block_tensors(sd, i, tiny_arch), x, tiny_arch)
        torch.testing.assert_close(x, s[f"block{i:02d}"], rtol=1e-4, atol=1e-4)


def test_position_table_is_the_transformers_resample(tiny_arch):
    m = randomize_(build_model(tiny_arch), seed=2)
    dummy = torch.zeros(1, tiny_arch.tokens, tiny_arch.dim)
    want = m.embeddings.interpolate_pos_encoding(dummy, tiny_arch.img, tiny_arch.img)[0]
    assert tiny_arch.grid != tiny_arch.pos_grid
    torch.testing.assert_close(position_table(m.state_dict(), tiny_arch), want, rtol=0, atol=0)


def test_swiglu_pairs_layout_gives_silu_gate_times_up():
    """minimal_matmul(fuse_swiglu=True) reads column tile 2p as gate and 2p+1 as up; emulate that read on the host."""
    g = torch.Generator().manual_seed(0)
    x, gate, up = (torch.randn(5, 64, generator=g), torch.randn(64, 96, generator=g), torch.randn(64, 96, generator=g))
    gate_b, up_b = torch.randn(96, generator=g), torch.randn(96, generator=g)
    w, b = swiglu_pairs(gate, up), swiglu_pairs(gate_b[None], up_b[None])[0]
    y = (x @ w + b).reshape(5, -1, 2, TILE)
    torch.testing.assert_close(torch.nn.functional.silu(y[:, :, 0]) * y[:, :, 1],
                               (torch.nn.functional.silu(x @ gate + gate_b) * (x @ up + up_b)).reshape(5, -1, TILE))
