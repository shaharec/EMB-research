"""Hamiltonian Monte Carlo sampler."""

import torch
from torch import Tensor
from omegaconf import DictConfig

from .base import BaseSampler
from ..models.base import BaseEnergyModel


class HMCSampler(BaseSampler):
    """Basic HMC sampler with leapfrog integrator and MH correction."""

    def __init__(self, n_steps: int = 10, step_size: float = 0.1, n_leapfrog: int = 5):
        self.n_steps = n_steps
        self.step_size = step_size
        self.n_leapfrog = n_leapfrog

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> "HMCSampler":
        return cls(
            n_steps=cfg.n_steps,
            step_size=cfg.step_size,
            n_leapfrog=cfg.n_leapfrog,
        )

    def _energy_and_grad(self, model, x):
        x = x.detach().requires_grad_(True)
        E = model(x).sum()
        grad = torch.autograd.grad(E, x)[0]
        return E.detach(), grad.detach()

    def sample(self, model: BaseEnergyModel, x_init: Tensor, n_steps: int | None = None) -> Tensor:
        n = n_steps or self.n_steps
        x = x_init.clone().detach()
        model.eval()
        with torch.enable_grad():
            for _ in range(n):
                p = torch.randn_like(x)
                current_E, _ = self._energy_and_grad(model, x)
                current_K = 0.5 * (p ** 2).sum()

                x_prop, p_prop = x.clone(), p.clone()
                for _ in range(self.n_leapfrog):
                    _, grad = self._energy_and_grad(model, x_prop)
                    p_prop = p_prop - 0.5 * self.step_size * grad
                    x_prop = x_prop + self.step_size * p_prop
                    _, grad = self._energy_and_grad(model, x_prop)
                    p_prop = p_prop - 0.5 * self.step_size * grad

                prop_E, _ = self._energy_and_grad(model, x_prop)
                prop_K = 0.5 * (p_prop ** 2).sum()

                accept_prob = torch.exp(
                    (current_E + current_K) - (prop_E + prop_K)
                ).clamp(max=1.0)
                if torch.rand(1).item() < accept_prob.item():
                    x = x_prop
        return x.detach()

    def sample_chain(self, model, x_init, n_steps=None, save_every=1):
        n = n_steps or self.n_steps
        x = x_init.clone().detach()
        chain = []
        model.eval()
        with torch.enable_grad():
            for step in range(n):
                x = self.sample(model, x, n_steps=1)
                if (step + 1) % save_every == 0:
                    chain.append(x.clone())
        return chain
