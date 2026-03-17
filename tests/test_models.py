import torch
import pytest


def test_mlp_forward_shape(tiny_image_batch, tiny_mlp_model):
    energies = tiny_mlp_model(tiny_image_batch)
    assert energies.shape == (4,), f"Expected (4,), got {energies.shape}"


def test_resnet_forward_shape(tiny_image_batch, tiny_resnet_model):
    energies = tiny_resnet_model(tiny_image_batch)
    assert energies.shape == (4,)


def test_score_shape(tiny_image_batch, tiny_mlp_model):
    score = tiny_mlp_model.score(tiny_image_batch)
    assert score.shape == tiny_image_batch.shape


def test_energy_is_scalar_per_sample(tiny_image_batch, tiny_resnet_model):
    energies = tiny_resnet_model(tiny_image_batch)
    assert energies.ndim == 1
    assert torch.isfinite(energies).all()
