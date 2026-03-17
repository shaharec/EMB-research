"""Contrastive Divergence trainer with persistent replay buffer."""

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from .base_trainer import BaseTrainer
from .losses import contrastive_divergence_loss, l2_energy_regularization
from ..models.base import BaseEnergyModel
from ..samplers.base import BaseSampler
from ..samplers.replay_buffer import ReplayBuffer


class CDTrainer(BaseTrainer):
    def __init__(
        self,
        model: BaseEnergyModel,
        sampler: BaseSampler,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        optimizer: torch.optim.Optimizer,
        cfg: DictConfig,
        logger=None,
        device: str | torch.device = "cuda",
    ):
        super().__init__(model, sampler, train_loader, val_loader, optimizer, cfg, logger, device)

        # Infer image shape from first batch
        batch = next(iter(train_loader))
        image_shape = tuple(batch["image"].shape[1:])  # (C, H, W)

        self.replay_buffer = ReplayBuffer(
            max_size=cfg.training.get("replay_buffer_size", 10_000),
            replay_prob=cfg.training.get("replay_prob", 0.95),
            image_shape=image_shape,
        )
        self.l2_reg = cfg.training.get("l2_reg", 0.0)
        self.grad_clip = cfg.training.get("grad_clip", 0.0)

    def train_step(self, batch: dict) -> dict[str, float]:
        x_pos = batch["image"]
        B = x_pos.shape[0]

        # Draw negative samples from replay buffer
        x_neg_init = self.replay_buffer.sample(B, device=self.device)

        # Run MCMC from replay init
        x_neg = self.sampler.sample(self.model, x_neg_init)

        # Push updated negatives back to buffer
        self.replay_buffer.push(x_neg)

        self.model.train()
        self.optimizer.zero_grad()

        e_pos = self.model(x_pos)
        e_neg = self.model(x_neg.detach())

        cd_loss = contrastive_divergence_loss(e_pos, e_neg)
        reg_loss = (l2_energy_regularization(e_pos, self.l2_reg) +
                    l2_energy_regularization(e_neg, self.l2_reg))
        loss = cd_loss + reg_loss
        loss.backward()

        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        return {
            "train/loss": loss.item(),
            "train/cd_loss": cd_loss.item(),
            "train/energy_pos": e_pos.mean().item(),
            "train/energy_neg": e_neg.mean().item(),
            "train/energy_gap": (e_neg.mean() - e_pos.mean()).item(),
        }
