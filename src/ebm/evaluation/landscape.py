"""Energy landscape visualization helpers (PCA projection → 2D energy surface)."""

import numpy as np
import torch
from torch import Tensor

from ..models.base import BaseEnergyModel


def compute_energy_surface_pca(
    model: BaseEnergyModel,
    data: Tensor,
    n_grid: int = 50,
    std_scale: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project data to 2D PCA subspace and compute E(x) on a grid.

    Returns:
        x_grid, y_grid: (n_grid, n_grid) coordinate grids
        energy_grid:    (n_grid, n_grid) energy values
    """
    model.eval()
    flat = data.view(data.shape[0], -1).float().cpu().numpy()

    # PCA via SVD
    flat -= flat.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(flat, full_matrices=False)
    pc1, pc2 = Vt[0], Vt[1]

    # Build grid in PCA space
    proj = flat @ np.stack([pc1, pc2], axis=1)
    xlim = proj[:, 0].std() * std_scale
    ylim = proj[:, 1].std() * std_scale

    xs = np.linspace(-xlim, xlim, n_grid)
    ys = np.linspace(-ylim, ylim, n_grid)
    xg, yg = np.meshgrid(xs, ys)

    # Reconstruct full-dim points from grid coords
    grid_flat = xg.ravel()[:, None] * pc1 + yg.ravel()[:, None] * pc2
    grid_tensor = torch.tensor(grid_flat, dtype=torch.float32).reshape(
        n_grid * n_grid, *data.shape[1:]
    ).to(next(model.parameters()).device)

    with torch.no_grad():
        energies = model(grid_tensor).cpu().numpy()

    energy_grid = energies.reshape(n_grid, n_grid)
    return xg, yg, energy_grid
