"""U-Net score network for DDPM / score-based diffusion."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..base import BaseEnergyModel


def _timestep_embedding(t: Tensor, dim: int) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv1d(ch, ch * 3, 1)
        self.proj = nn.Conv1d(ch, ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        B, C, H, W = x.shape
        h = self.norm(x).view(B, C, -1)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        scale = C ** -0.5
        attn = torch.softmax((q.transpose(1, 2) @ k) * scale, dim=-1)
        h = (attn @ v.transpose(1, 2)).transpose(1, 2)
        return x + self.proj(h).view(B, C, H, W)


class UNetScore(BaseEnergyModel):
    """U-Net that predicts noise (DDPM) or score.

    When used as an EBM, forward() should not be called directly —
    use the denoising / diffusion trainer which handles timestep conditioning.
    Calling forward() here returns the L2 norm of the predicted noise
    as a proxy energy (useful for Langevin sampling at a fixed noise level).
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_mults: tuple[int, ...] = (1, 2, 2, 2),
        num_res_blocks: int = 2,
        attention_resolutions: tuple[int, ...] = (16,),
        dropout: float = 0.1,
        time_embed_dim: int = 512,
    ):
        super().__init__()
        ch = base_channels
        self.time_embed = nn.Sequential(
            nn.Linear(ch, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.init_conv = nn.Conv2d(in_channels, ch, 3, padding=1)

        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        channels = [ch]
        now_res = None  # tracked externally in training

        for level, mult in enumerate(channel_mults):
            out_ch = ch * mult
            for _ in range(num_res_blocks):
                self.downs.append(ResBlock(channels[-1], out_ch, time_embed_dim, dropout))
                channels.append(out_ch)
            if level < len(channel_mults) - 1:
                self.downs.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))
                channels.append(out_ch)

        mid_ch = ch * channel_mults[-1]
        self.mid_res1 = ResBlock(mid_ch, mid_ch, time_embed_dim, dropout)
        self.mid_attn = AttentionBlock(mid_ch)
        self.mid_res2 = ResBlock(mid_ch, mid_ch, time_embed_dim, dropout)

        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = ch * mult
            for _ in range(num_res_blocks + 1):
                self.ups.append(ResBlock(channels.pop() + out_ch, out_ch, time_embed_dim, dropout))
            if level > 0:
                self.ups.append(nn.ConvTranspose2d(out_ch, out_ch, 4, stride=2, padding=1))

        self.out_norm = nn.GroupNorm(32, ch)
        self.out_conv = nn.Conv2d(ch, in_channels, 3, padding=1)

    def predict_noise(self, x: Tensor, t: Tensor) -> Tensor:
        t_emb = self.time_embed(_timestep_embedding(t, self.time_embed[0].in_features))
        h = self.init_conv(x)
        hs = [h]
        for module in self.downs:
            if isinstance(module, ResBlock):
                h = module(h, t_emb)
            else:
                h = module(h)
            hs.append(h)
        h = self.mid_res1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_res2(h, t_emb)
        for module in self.ups:
            if isinstance(module, ResBlock):
                h = module(torch.cat([h, hs.pop()], dim=1), t_emb)
            else:
                h = module(h)
        return self.out_conv(F.silu(self.out_norm(h)))

    def forward(self, x: Tensor) -> Tensor:
        # Proxy energy at noise level t=0 (for Langevin use at inference time).
        t = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        noise_pred = self.predict_noise(x, t)
        return (noise_pred ** 2).mean(dim=[1, 2, 3])
