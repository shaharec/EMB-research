"""DDPM trainer."""

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from .base_trainer import BaseTrainer
from .losses import ddpm_loss
from .scheduler import EMAModel
from ..models.base import BaseEnergyModel
from ..samplers.diffusion import DiffusionSampler


class DDPMTrainer(BaseTrainer):
    def __init__(
        self,
        model: BaseEnergyModel,
        sampler: DiffusionSampler,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        optimizer: torch.optim.Optimizer,
        cfg: DictConfig,
        logger=None,
        device: str | torch.device = "cuda",
    ):
        super().__init__(model, sampler, train_loader, val_loader, optimizer, cfg, logger, device)
        self.grad_clip = cfg.training.get("grad_clip", 1.0)
        ema_decay = cfg.training.get("ema_decay", 0.9999)
        self.ema = EMAModel(model, decay=ema_decay)

    def train_step(self, batch: dict) -> dict[str, float]:
        x0 = batch["image"]
        self.model.train()
        self.optimizer.zero_grad()
        loss = ddpm_loss(self.model, x0, self.sampler)
        loss.backward()
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        self.ema.update(self.model)
        return {"train/ddpm_loss": loss.item()}

    def sample_ema(self, n_samples: int, image_shape: tuple) -> "torch.Tensor":
        """Generate samples using the EMA model."""
        self.ema.apply_shadow(self.model)
        x_init = torch.randn(n_samples, *image_shape, device=self.device)
        samples = self.sampler.sample(self.model, x_init)
        self.ema.restore(self.model)
        return samples
