import pytest
import torch


@pytest.fixture
def tiny_image_batch():
    """A small batch of (B=4, C=3, H=8, W=8) images in [-1, 1]."""
    return torch.rand(4, 3, 8, 8) * 2 - 1


@pytest.fixture
def tiny_mlp_model():
    from ebm.models.architectures.mlp import MLPEBM
    return MLPEBM(input_dim=3 * 8 * 8, hidden_dims=[32, 32])


@pytest.fixture
def tiny_resnet_model():
    from ebm.models.architectures.resnet import ResNetEBM
    return ResNetEBM(in_channels=3, n_filters=16, n_res_blocks=2, spectral_norm=False)
