"""Generate and save samples from a trained model.

Usage:
    python scripts/sample.py +checkpoint=<path> +n_samples=64
"""

import hydra
import torch
from omegaconf import DictConfig
from pathlib import Path

from ebm.models.registry import get_model
from ebm.samplers.langevin import LangevinSampler
from ebm.samplers.diffusion import DiffusionSampler
from ebm.utils.seed import set_seed
from ebm.utils.device import get_device
from ebm.utils.visualization import make_image_grid
from torchvision.utils import save_image


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    checkpoint_path = cfg.get("checkpoint")
    if not checkpoint_path:
        raise ValueError("Provide +checkpoint=<path>")

    n_samples = cfg.get("n_samples", 64)
    out_path = Path(cfg.get("output", "samples.png"))

    model = get_model(cfg.model, cfg.dataset).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    sampler_name = cfg.sampler.name
    if sampler_name == "langevin":
        sampler = LangevinSampler.from_cfg(cfg.sampler)
    else:
        sampler = DiffusionSampler.from_cfg(cfg.sampler)

    C, H, W = cfg.dataset.channels, cfg.dataset.image_size, cfg.dataset.image_size
    x_init = torch.randn(n_samples, C, H, W, device=device)

    with torch.no_grad():
        samples = sampler.sample(model, x_init)

    grid = make_image_grid(samples.cpu())
    save_image(grid, out_path)
    print(f"Saved {n_samples} samples to {out_path}")


if __name__ == "__main__":
    main()
