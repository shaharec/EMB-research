"""EBM-specific evaluation metrics."""

import torch
from torch import Tensor

from .base import BaseEvaluator
from ..models.base import BaseEnergyModel


class EnergyMetricsEvaluator(BaseEvaluator):
    name = "energy"

    def compute(self, real: Tensor, fake: Tensor, model: BaseEnergyModel | None = None) -> dict[str, float]:
        if model is None:
            return {}
        model.eval()
        with torch.no_grad():
            e_real = model(real)
            e_fake = model(fake)
        return {
            "eval/energy_real_mean": e_real.mean().item(),
            "eval/energy_fake_mean": e_fake.mean().item(),
            "eval/energy_gap": (e_fake.mean() - e_real.mean()).item(),
            "eval/energy_real_std": e_real.std().item(),
            "eval/energy_fake_std": e_fake.std().item(),
        }


class MCMCDiagnosticsEvaluator(BaseEvaluator):
    """Measures chain autocorrelation as a proxy for MCMC mixing quality."""

    name = "mcmc"

    def __init__(self, model=None, sampler=None, n_chain_steps: int = 100, save_every: int = 5):
        self.sampler = sampler
        self.n_chain_steps = n_chain_steps
        self.save_every = save_every

    def compute(self, real: Tensor, fake: Tensor, model: BaseEnergyModel | None = None) -> dict[str, float]:
        if model is None or self.sampler is None:
            return {}
        x_init = fake[:8].clone()
        chain = self.sampler.sample_chain(model, x_init, n_steps=self.n_chain_steps,
                                           save_every=self.save_every)
        if len(chain) < 2:
            return {}
        # Lag-1 autocorrelation of pixel values along chain
        c0 = chain[0].view(chain[0].shape[0], -1).float()
        c1 = chain[1].view(chain[1].shape[0], -1).float()
        corr = ((c0 - c0.mean()) * (c1 - c1.mean())).mean() / (c0.std() * c1.std() + 1e-8)
        return {"eval/mcmc_lag1_autocorr": corr.item()}
