"""Score Matching and Denoising Score Matching trainers."""

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from .base_trainer import BaseTrainer
from .losses import score_matching_loss, denoising_score_matching_loss
from ..models.base import BaseEnergyModel
from ..samplers.base import BaseSampler


class ScoreMatchingTrainer(BaseTrainer):
    def __init__(self, model, sampler, train_loader, val_loader, optimizer, cfg,
                 logger=None, device="cuda"):
        super().__init__(model, sampler, train_loader, val_loader, optimizer, cfg, logger, device)
        self.grad_clip = cfg.training.get("grad_clip", 1.0)

    def train_step(self, batch: dict) -> dict[str, float]:
        x = batch["image"]
        self.model.train()
        self.optimizer.zero_grad()
        loss = score_matching_loss(self.model, x)
        loss.backward()
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        return {"train/loss": loss.item()}


class DSMTrainer(BaseTrainer):
    def __init__(self, model, sampler, train_loader, val_loader, optimizer, cfg,
                 logger=None, device="cuda"):
        super().__init__(model, sampler, train_loader, val_loader, optimizer, cfg, logger, device)
        self.sigma = cfg.training.get("noise_std", 0.1)
        self.grad_clip = cfg.training.get("grad_clip", 1.0)

    def train_step(self, batch: dict) -> dict[str, float]:
        x = batch["image"]
        self.model.train()
        self.optimizer.zero_grad()
        loss = denoising_score_matching_loss(self.model, x, sigma=self.sigma)
        loss.backward()
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        return {"train/dsm_loss": loss.item()}
