"""Loss functions for EBM training."""

import torch
import torch.nn.functional as F
from torch import Tensor


def contrastive_divergence_loss(e_pos: Tensor, e_neg: Tensor) -> Tensor:
    """CD loss: E(x_pos) - E(x_neg). Minimized when real data has lower energy."""
    return (e_pos - e_neg).mean()


def score_matching_loss(model, x: Tensor) -> Tensor:
    """Explicit score matching: E[tr(∂s/∂x) + 0.5||s||²]."""
    x = x.requires_grad_(True)
    s = model.score_with_graph(x)
    norm_sq = 0.5 * (s ** 2).sum(dim=list(range(1, s.ndim))).mean()

    # Trace of Jacobian via Hutchinson estimator
    v = torch.randn_like(s)
    vJs = torch.autograd.grad((s * v).sum(), x, create_graph=False)[0]
    trace_J = (v * vJs).sum(dim=list(range(1, vJs.ndim))).mean()

    return norm_sq + trace_J


def denoising_score_matching_loss(model, x: Tensor, sigma: float = 0.1) -> Tensor:
    """DSM: train score to denoise corrupted samples."""
    noise = torch.randn_like(x) * sigma
    x_noisy = x + noise
    target = -noise / (sigma ** 2)
    score = model.score(x_noisy)
    return F.mse_loss(score, target)


def ddpm_loss(model, x0: Tensor, diffusion_sampler) -> Tensor:
    """DDPM denoising loss: E[||eps - eps_theta(x_t, t)||²]."""
    B = x0.shape[0]
    t = torch.randint(0, diffusion_sampler.T, (B,), device=x0.device)
    noise = torch.randn_like(x0)
    x_t = diffusion_sampler.q_sample(x0, t, noise)
    noise_pred = model.predict_noise(x_t, t)
    return F.mse_loss(noise_pred, noise)


def l2_energy_regularization(energies: Tensor, weight: float = 1.0) -> Tensor:
    """Regularize energy magnitude to prevent explosion."""
    return weight * (energies ** 2).mean()
