"""Unadjusted Langevin Algorithm (ULA) / SGLD sampler."""

import torch
from torch import Tensor
from omegaconf import DictConfig

from .base import BaseSampler
from ..models.base import BaseEnergyModel


class LangevinSampler(BaseSampler):
    """Langevin MCMC: x_{t+1} = x_t - (α/2) ∇E(x_t) + √α ε, ε ~ N(0,I)

    step_size α corresponds to 2 * noise_std^2 / step_size in some notations.
    We use the IGEBM convention: step_size is the learning rate of the gradient step.
    """

    def __init__(
        self,
        n_steps: int = 60,
        step_size: float = 10.0,
        noise_std: float = 0.005,
        clamp_min: float = -1.0,
        clamp_max: float = 1.0,
    ):
        self.n_steps = n_steps
        self.step_size = step_size
        self.noise_std = noise_std
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> "LangevinSampler":
        return cls(
            n_steps=cfg.n_steps,
            step_size=cfg.step_size,
            noise_std=cfg.get("noise_std", 0.005),
            clamp_min=cfg.get("clamp_min", -1.0),
            clamp_max=cfg.get("clamp_max", 1.0),
        )

    def sample(
        self,
        model: BaseEnergyModel,
        x_init: Tensor,
        n_steps: int | None = None,
    ) -> Tensor:
        n = n_steps or self.n_steps
        x = x_init.clone().detach()
        model.eval()
        with torch.enable_grad():
            for _ in range(n):
                x.requires_grad_(True)
                energy = model(x).sum()
                grad = torch.autograd.grad(energy, x)[0]
                noise = torch.randn_like(x) * self.noise_std
                x = (x - self.step_size * grad + noise).detach()
                if self.clamp_min is not None:
                    x = x.clamp(self.clamp_min, self.clamp_max)
        return x.detach()

    def sample_chain(
        self,
        model: BaseEnergyModel,
        x_init: Tensor,
        n_steps: int | None = None,
        save_every: int = 1,
    ) -> list[Tensor]:
        n = n_steps or self.n_steps
        x = x_init.clone().detach()
        chain = []
        model.eval()
        with torch.enable_grad():
            for step in range(n):
                x.requires_grad_(True)
                energy = model(x).sum()
                grad = torch.autograd.grad(energy, x)[0]
                noise = torch.randn_like(x) * self.noise_std
                x = (x - self.step_size * grad + noise).detach()
                if self.clamp_min is not None:
                    x = x.clamp(self.clamp_min, self.clamp_max)
                if (step + 1) % save_every == 0:
                    chain.append(x.clone())
        return chain
