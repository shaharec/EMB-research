"""Train an EBM.

Usage:
    python scripts/train.py experiment=cifar10_cd_resnet
    python scripts/train.py experiment=cifar10_cd_resnet training.n_epochs=10
    python scripts/train.py --multirun training.lr=1e-3,1e-4 sampler.n_steps=20,60
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
import torch
import torch.backends.mps
from omegaconf import DictConfig, OmegaConf

from ebm.data.loaders import build_dataloader
from ebm.models.registry import get_model
from ebm.samplers.langevin import LangevinSampler
from ebm.samplers.diffusion import DiffusionSampler
from ebm.training.cd_trainer import CDTrainer
from ebm.training.ddpm_trainer import DDPMTrainer
from ebm.training.score_matching_trainer import DSMTrainer, ScoreMatchingTrainer
from ebm.utils.seed import set_seed
from ebm.utils.device import get_device
from logger.ebm_logger import ExperimentLogger


def _build_sampler(cfg: DictConfig):
    name = cfg.sampler.name
    if name == "langevin":
        return LangevinSampler.from_cfg(cfg.sampler)
    if name == "ddpm":
        return DiffusionSampler.from_cfg(cfg.sampler)
    raise ValueError(f"Unknown sampler '{name}'")


def _build_trainer(model, sampler, train_loader, val_loader, optimizer, cfg, logger, device):
    method = cfg.training.method
    kwargs = dict(model=model, sampler=sampler, train_loader=train_loader,
                  val_loader=val_loader, optimizer=optimizer, cfg=cfg,
                  logger=logger, device=device)
    if method == "cd":
        return CDTrainer(**kwargs)
    if method == "ddpm":
        return DDPMTrainer(**kwargs)
    if method == "score_matching":
        return ScoreMatchingTrainer(**kwargs)
    if method == "dsm":
        return DSMTrainer(**kwargs)
    raise ValueError(f"Unknown training method '{method}'")


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    train_loader = build_dataloader(cfg.dataset, split="train")
    val_loader = build_dataloader(cfg.dataset, split="val") if False else None  # optional

    model = get_model(cfg.model, cfg.dataset)
    sampler = _build_sampler(cfg)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.get("weight_decay", 0.0),
    )

    run_name = f"{cfg.dataset.name}_{cfg.training.method}_{cfg.model.arch}"
    with ExperimentLogger(
        name=run_name,
        config=OmegaConf.to_container(cfg, resolve=True),
        tags=[cfg.dataset.name, cfg.training.method, cfg.model.arch],
        server=cfg.logging.server,
    ) as logger:
        trainer = _build_trainer(model, sampler, train_loader, val_loader,
                                  optimizer, cfg, logger, str(device))
        trainer.train()


if __name__ == "__main__":
    main()
