"""EvaluationPipeline — runs all evaluators and pushes results to the logger."""

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base import BaseEvaluator
from .fid import FIDEvaluator, InceptionScoreEvaluator
from .energy_metrics import EnergyMetricsEvaluator
from ..models.base import BaseEnergyModel
from ..samplers.base import BaseSampler


class EvaluationPipeline:
    def __init__(
        self,
        evaluators: list[BaseEvaluator] | None = None,
        logger=None,
    ):
        self.evaluators = evaluators or [
            FIDEvaluator(),
            InceptionScoreEvaluator(),
            EnergyMetricsEvaluator(),
        ]
        self.logger = logger

    def run(
        self,
        model: BaseEnergyModel,
        sampler: BaseSampler,
        real_loader: DataLoader,
        n_samples: int = 50_000,
        step: int = 0,
        device: str | torch.device = "cuda",
    ) -> dict[str, float]:
        device = torch.device(device)
        model.eval()

        # Collect real samples
        real_batches = []
        count = 0
        for batch in real_loader:
            real_batches.append(batch["image"])
            count += batch["image"].shape[0]
            if count >= n_samples:
                break
        real = torch.cat(real_batches)[:n_samples].to(device)

        # Generate fake samples
        fake_batches = []
        bs = real_loader.batch_size or 64
        generated = 0
        with torch.no_grad():
            while generated < n_samples:
                x_init = torch.randn(min(bs, n_samples - generated), *real.shape[1:], device=device)
                x_fake = sampler.sample(model, x_init)
                fake_batches.append(x_fake.cpu())
                generated += x_fake.shape[0]
        fake = torch.cat(fake_batches)[:n_samples].to(device)

        # Run all evaluators
        all_metrics: dict[str, float] = {}
        for ev in self.evaluators:
            m = ev.compute(real.cpu(), fake.cpu(), model=model)
            all_metrics.update(m)

        if self.logger:
            self.logger.log(all_metrics, step=step)

        return all_metrics
