"""Learning rate and noise schedule utilities."""

import math

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, _LRScheduler


def get_lr_scheduler(optimizer: Optimizer, cfg) -> _LRScheduler | None:
    name = cfg.get("lr_scheduler", "none")
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=cfg.n_epochs)
    if name == "step":
        return StepLR(optimizer, step_size=cfg.get("lr_step", 50), gamma=cfg.get("lr_gamma", 0.5))
    return None


class EMAModel:
    """Exponential Moving Average of model weights.

    Used in DDPM training for stable sample quality.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow: dict = {}
        self.backup: dict = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + (1 - self.decay) * param.data
                )

    def apply_shadow(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}
