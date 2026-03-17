"""ResNet-based Energy-Based Model with spectral normalization."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..base import BaseEnergyModel


def _sn(module, use_sn: bool):
    return nn.utils.spectral_norm(module) if use_sn else module


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, downsample: bool = False, sn: bool = True):
        super().__init__()
        stride = 2 if downsample else 1
        self.conv1 = _sn(nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1), sn)
        self.conv2 = _sn(nn.Conv2d(out_ch, out_ch, 3, padding=1), sn)
        self.skip = None
        if in_ch != out_ch or downsample:
            self.skip = _sn(nn.Conv2d(in_ch, out_ch, 1, stride=stride), sn)

    def forward(self, x: Tensor) -> Tensor:
        h = F.leaky_relu(x, 0.2)
        h = F.leaky_relu(self.conv1(h), 0.2)
        h = self.conv2(h)
        return h + (self.skip(x) if self.skip else x)


class ResNetEBM(BaseEnergyModel):
    """Wide ResNet energy function for image data.

    Architecture mirrors JEM / IGEBM baselines.
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_filters: int = 128,
        n_res_blocks: int = 4,
        spectral_norm: bool = True,
    ):
        super().__init__()
        ch = n_filters
        self.init_conv = _sn(nn.Conv2d(in_channels, ch, 3, padding=1), spectral_norm)

        blocks = []
        for i in range(n_res_blocks):
            downsample = (i < n_res_blocks - 1)
            blocks.append(ResBlock(ch, ch * 2 if downsample else ch, downsample, spectral_norm))
            if downsample:
                ch = ch * 2
        self.blocks = nn.Sequential(*blocks)
        self.energy_head = _sn(nn.Linear(ch, 1), spectral_norm)

    def forward(self, x: Tensor) -> Tensor:
        h = self.init_conv(x)
        h = self.blocks(h)
        h = F.leaky_relu(h, 0.2)
        h = h.mean(dim=[2, 3])  # global average pool
        return self.energy_head(h).squeeze(-1)
