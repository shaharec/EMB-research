"""Noise-Conditional Score Network (NCSN / NCSNv2)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..base import BaseEnergyModel


class NCSNScore(BaseEnergyModel):
    """Simplified NCSN that predicts ∇_x log p_sigma(x).

    forward() returns a scalar proxy energy: 0.5 * ||score||^2.
    The score itself is accessed via score_conditional().
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_filters: int = 128,
        n_sigmas: int = 10,
    ):
        super().__init__()
        self.n_sigmas = n_sigmas
        self.sigma_embed = nn.Embedding(n_sigmas, n_filters)

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, n_filters, 3, padding=1),
            nn.GroupNorm(32, n_filters),
            nn.SiLU(),
            nn.Conv2d(n_filters, n_filters * 2, 3, stride=2, padding=1),
            nn.GroupNorm(32, n_filters * 2),
            nn.SiLU(),
            nn.Conv2d(n_filters * 2, n_filters * 2, 3, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(n_filters * 2, n_filters, 4, stride=2, padding=1),
            nn.GroupNorm(32, n_filters),
            nn.SiLU(),
            nn.Conv2d(n_filters, in_channels, 3, padding=1),
        )

    def score_conditional(self, x: Tensor, sigma_idx: Tensor) -> Tensor:
        """Predicted score for a given noise level index."""
        h = self.encoder(x)
        s_emb = self.sigma_embed(sigma_idx)[:, :, None, None]
        s_emb = s_emb.expand_as(h[:, : s_emb.shape[1]])
        h = h + F.pad(s_emb, (0, 0, 0, 0, 0, h.shape[1] - s_emb.shape[1]))
        return self.decoder(h)

    def forward(self, x: Tensor) -> Tensor:
        sigma_idx = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        score = self.score_conditional(x, sigma_idx)
        return 0.5 * (score ** 2).mean(dim=[1, 2, 3])
