"""Evaluate a checkpoint.

Usage:
    python scripts/evaluate.py +checkpoint=data/artifacts/<run_id>/checkpoints/ckpt.pt
"""

import hydra
import torch
from omegaconf import DictConfig

from ebm.data.loaders import build_dataloader
from ebm.models.registry import get_model
from ebm.samplers.langevin import LangevinSampler
from ebm.samplers.diffusion import DiffusionSampler
from ebm.evaluation.pipeline import EvaluationPipeline
from ebm.utils.seed import set_seed
from ebm.utils.device import get_device
from logger.ebm_logger import ExperimentLogger


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    checkpoint_path = cfg.get("checkpoint")
    if not checkpoint_path:
        raise ValueError("Provide +checkpoint=<path>")

    model = get_model(cfg.model, cfg.dataset).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    sampler_name = cfg.sampler.name
    if sampler_name == "langevin":
        sampler = LangevinSampler.from_cfg(cfg.sampler)
    else:
        sampler = DiffusionSampler.from_cfg(cfg.sampler)

    real_loader = build_dataloader(cfg.dataset, split="val")

    run_id = cfg.get("run_id")
    with ExperimentLogger(
        name=f"eval_{cfg.dataset.name}",
        tags=["eval"],
        server=cfg.logging.server,
        run_id=run_id,
    ) as logger:
        pipeline = EvaluationPipeline(logger=logger)
        metrics = pipeline.run(
            model=model,
            sampler=sampler,
            real_loader=real_loader,
            n_samples=cfg.evaluator.n_samples,
            device=str(device),
        )

    print("Evaluation results:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
