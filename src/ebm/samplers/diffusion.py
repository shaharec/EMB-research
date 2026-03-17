"""DDPM / DDIM sampler for score-based diffusion models."""

import torch
import torch.nn.functional as F
from torch import Tensor
from omegaconf import DictConfig

from .base import BaseSampler
from ..models.base import BaseEnergyModel


def _cosine_beta_schedule(T: int) -> Tensor:
    import math
    s = 0.008
    steps = torch.arange(T + 1, dtype=torch.float32)
    f = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(max=0.999)


def _linear_beta_schedule(T: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> Tensor:
    return torch.linspace(beta_start, beta_end, T)


class DiffusionSampler(BaseSampler):
    """DDPM reverse-process sampler (also supports DDIM)."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_schedule: str = "linear",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        eta: float = 0.0,          # 0.0 = DDIM deterministic, 1.0 = DDPM stochastic
        ddim_steps: int = 50,
    ):
        self.T = num_timesteps
        self.eta = eta
        self.ddim_steps = ddim_steps

        if beta_schedule == "cosine":
            betas = _cosine_beta_schedule(num_timesteps)
        else:
            betas = _linear_beta_schedule(num_timesteps, beta_start, beta_end)

        alphas = 1.0 - betas
        self.register_buffers(betas, alphas)

    def register_buffers(self, betas: Tensor, alphas: Tensor):
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas.cumprod(dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_alphas_cumprod = self.alphas_cumprod.sqrt()
        self.sqrt_one_minus_alphas_cumprod = (1 - self.alphas_cumprod).sqrt()

    def _to_device(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.alphas_cumprod_prev = self.alphas_cumprod_prev.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)

    def q_sample(self, x0: Tensor, t: Tensor, noise: Tensor | None = None) -> Tensor:
        """Forward diffusion: q(x_t | x_0)."""
        self._to_device(x0.device)
        noise = noise if noise is not None else torch.randn_like(x0)
        a = self.sqrt_alphas_cumprod[t].view(-1, *([1] * (x0.ndim - 1)))
        b = self.sqrt_one_minus_alphas_cumprod[t].view(-1, *([1] * (x0.ndim - 1)))
        return a * x0 + b * noise

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> "DiffusionSampler":
        return cls(
            num_timesteps=cfg.num_timesteps,
            eta=cfg.get("eta", 0.0),
            ddim_steps=cfg.get("ddim_steps", 50),
        )

    @torch.no_grad()
    def sample(
        self,
        model: BaseEnergyModel,
        x_init: Tensor,
        n_steps: int | None = None,
    ) -> Tensor:
        """Run DDPM / DDIM reverse process from pure noise."""
        self._to_device(x_init.device)
        x = x_init.clone()
        timesteps = list(reversed(range(0, self.T, self.T // (n_steps or self.ddim_steps))))

        for i, t_val in enumerate(timesteps):
            t = torch.full((x.shape[0],), t_val, dtype=torch.long, device=x.device)
            # model.predict_noise if UNetScore, else fallback to score
            if hasattr(model, "predict_noise"):
                noise_pred = model.predict_noise(x, t)
            else:
                noise_pred = -model.score(x)

            alpha_t = self.alphas_cumprod[t_val]
            alpha_prev = self.alphas_cumprod_prev[t_val]
            x0_pred = (x - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()
            x0_pred = x0_pred.clamp(-1, 1)

            sigma = self.eta * ((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev)).sqrt()
            dir_xt = (1 - alpha_prev - sigma ** 2).sqrt() * noise_pred
            x = alpha_prev.sqrt() * x0_pred + dir_xt
            if self.eta > 0:
                x = x + sigma * torch.randn_like(x)

        return x

    def sample_chain(self, model, x_init, n_steps=None, save_every=1):
        self._to_device(x_init.device)
        x = x_init.clone()
        chain = []
        timesteps = list(reversed(range(0, self.T, self.T // (n_steps or self.ddim_steps))))
        for i, t_val in enumerate(timesteps):
            t = torch.full((x.shape[0],), t_val, dtype=torch.long, device=x.device)
            with torch.no_grad():
                if hasattr(model, "predict_noise"):
                    noise_pred = model.predict_noise(x, t)
                else:
                    noise_pred = -model.score(x)
            alpha_t = self.alphas_cumprod[t_val]
            alpha_prev = self.alphas_cumprod_prev[t_val]
            x0_pred = (x - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()
            x0_pred = x0_pred.clamp(-1, 1)
            sigma = self.eta * ((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev)).sqrt()
            x = alpha_prev.sqrt() * x0_pred + (1 - alpha_prev - sigma ** 2).sqrt() * noise_pred
            if self.eta > 0:
                x = x + sigma * torch.randn_like(x)
            if (i + 1) % save_every == 0:
                chain.append(x.clone())
        return chain
