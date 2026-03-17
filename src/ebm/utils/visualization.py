"""Visualization helpers for EBM research."""

import numpy as np
import torch
from torch import Tensor


def make_image_grid(images: Tensor, nrow: int = 8) -> Tensor:
    """Create a single grid image from a batch tensor (B, C, H, W)."""
    from torchvision.utils import make_grid
    images = (images.clamp(-1, 1) + 1) / 2  # [-1,1] → [0,1]
    return make_grid(images, nrow=nrow, normalize=False, pad_value=0.5)


def plot_energy_surface(x_grid, y_grid, energy_grid, title: str = "Energy Surface"):
    """Return a matplotlib figure of the 2D energy landscape."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    cf = ax.contourf(x_grid, y_grid, energy_grid, levels=40, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="E(x)")
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    return fig
