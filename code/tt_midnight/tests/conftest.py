import dataclasses

import pytest
import torch

from tt_midnight.reference.arch import MIDNIGHT

torch.set_num_threads(4)


@pytest.fixture
def tiny_arch():
    """The Midnight layout (LayerScale, SwiGLU, a 37 x 37 position grid resampled to the input) at test size."""
    return dataclasses.replace(MIDNIGHT, img=56, dim=64, depth=2, heads=4, mlp_hidden=176)
