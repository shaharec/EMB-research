"""Abstract base trainer wiring model, sampler, dataloader, and logger together."""

from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from ..models.base import BaseEnergyModel
from ..samplers.base import BaseSampler


class BaseTrainer(ABC):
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
        self.model = model.to(device)
        self.sampler = sampler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.cfg = cfg
        self.logger = logger
        self.device = torch.device(device)
        self.global_step = 0

    @abstractmethod
    def train_step(self, batch: dict) -> dict[str, float]:
        """Perform one gradient step. Return a dict of scalar metrics."""

    def val_step(self, batch: dict) -> dict[str, float]:
        return {}

    def train(self, n_epochs: int | None = None) -> None:
        epochs = n_epochs or self.cfg.training.n_epochs
        for epoch in range(epochs):
            self.model.train()
            for batch in self.train_loader:
                batch = {k: v.to(self.device) if hasattr(v, "to") else v
                         for k, v in batch.items()}
                metrics = self.train_step(batch)
                self.global_step += 1
                if self.logger and self.global_step % self.cfg.logging.log_every_n_steps == 0:
                    self.logger.log(metrics, step=self.global_step, epoch=epoch)

            # Validation
            if self.val_loader and (epoch + 1) % self.cfg.logging.eval_every_n_epochs == 0:
                self.model.eval()
                val_metrics: dict[str, float] = {}
                with torch.no_grad():
                    for batch in self.val_loader:
                        batch = {k: v.to(self.device) if hasattr(v, "to") else v
                                 for k, v in batch.items()}
                        m = self.val_step(batch)
                        for k, v in m.items():
                            val_metrics[k] = val_metrics.get(k, 0.0) + v
                if val_metrics and self.logger:
                    n = len(self.val_loader)
                    self.logger.log(
                        {k: v / n for k, v in val_metrics.items()},
                        step=self.global_step, epoch=epoch
                    )

    def save_checkpoint(self, path: Path, meta: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "meta": meta or {},
        }, path)

    def load_checkpoint(self, path: Path) -> dict:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.global_step = ckpt.get("global_step", 0)
        return ckpt.get("meta", {})
