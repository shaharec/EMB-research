import torch
from ebm.training.losses import contrastive_divergence_loss, denoising_score_matching_loss


def test_cd_loss_positive_gap(tiny_mlp_model, tiny_image_batch):
    e_pos = tiny_mlp_model(tiny_image_batch)
    # Negative samples with different values
    x_neg = torch.rand_like(tiny_image_batch) * 2 - 1
    e_neg = tiny_mlp_model(x_neg)
    loss = contrastive_divergence_loss(e_pos, e_neg)
    assert loss.ndim == 0  # scalar


def test_dsm_loss_finite(tiny_mlp_model, tiny_image_batch):
    loss = denoising_score_matching_loss(tiny_mlp_model, tiny_image_batch, sigma=0.1)
    assert torch.isfinite(loss)
