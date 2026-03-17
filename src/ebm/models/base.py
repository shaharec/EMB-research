"""Abstract base for all energy-based models."""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch import Tensor


class BaseEnergyModel(nn.Module, ABC):
    """All EBMs must implement forward(x) → scalar energy per sample.

    The energy function E(x) is an unnormalized log-probability:
        p(x) ∝ exp(-E(x))

    Lower energy = higher probability.
    """

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """Compute scalar energy for each sample.

        Args:
            x: Input tensor of shape (B, C, H, W) or (B, D).

        Returns:
            Energy tensor of shape (B,).
        """

    def score(self, x: Tensor) -> Tensor:
        """Compute the score function ∂E/∂x via autograd.

        Args:
            x: Input tensor. Must require grad.

        Returns:
            Score tensor, same shape as x.
        """
        x = x.detach().requires_grad_(True)
        energy = self.forward(x).sum()
        return torch.autograd.grad(energy, x, create_graph=False)[0]

    def score_with_graph(self, x: Tensor) -> Tensor:
        """Score keeping the computational graph (needed for some losses)."""
        x = x.requires_grad_(True)
        energy = self.forward(x).sum()
        return torch.autograd.grad(energy, x, create_graph=True)[0]
