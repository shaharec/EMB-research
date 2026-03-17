from abc import ABC, abstractmethod

import torch
from torch import Tensor

from ..models.base import BaseEnergyModel


class BaseSampler(ABC):
    """Abstract base for MCMC samplers used in EBM training."""

    @abstractmethod
    def sample(
        self,
        model: BaseEnergyModel,
        x_init: Tensor,
        n_steps: int | None = None,
    ) -> Tensor:
        """Run the chain and return final samples."""

    def sample_chain(
        self,
        model: BaseEnergyModel,
        x_init: Tensor,
        n_steps: int | None = None,
        save_every: int = 1,
    ) -> list[Tensor]:
        """Return intermediate chain states for diagnostics."""
        raise NotImplementedError
