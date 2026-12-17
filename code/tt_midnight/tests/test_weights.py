"""The device weight layout, run as plain fp32 torch ops in the device graph's order, reproduces the reference."""

import torch

from tt_midnight.reference.midnight import build_model, randomize_, stages
from tt_midnight.tt.weights import block_tensors, embed_tables, host_block, im2col, position_table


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
