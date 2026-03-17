"""Simple MLP Energy-Based Model."""

import torch.nn as nn
from torch import Tensor

from ..base import BaseEnergyModel


class Swish(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * x.sigmoid()


_ACTIVATIONS = {"swish": Swish, "relu": nn.ReLU, "leaky_relu": nn.LeakyReLU}


class MLPEBM(BaseEnergyModel):
    """Fully-connected EBM. Suitable for low-dimensional data and quick experiments."""

    def __init__(self, input_dim: int, hidden_dims: list[int], activation: str = "swish"):
        super().__init__()
        act_cls = _ACTIVATIONS.get(activation, Swish)
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), act_cls()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        B = x.shape[0]
        return self.net(x.view(B, -1)).squeeze(-1)
