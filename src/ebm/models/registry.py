"""Maps config arch names to model classes."""

from omegaconf import DictConfig

from .architectures.mlp import MLPEBM
from .architectures.resnet import ResNetEBM
from .architectures.unet import UNetScore
from .architectures.ncsn import NCSNScore

_REGISTRY = {
    "mlp": MLPEBM,
    "resnet": ResNetEBM,
    "unet": UNetScore,
    "ncsn": NCSNScore,
}


def get_model(cfg: DictConfig, dataset_cfg: DictConfig):
    """Instantiate a model from its config.

    Args:
        cfg: Model config (from configs/model/*.yaml).
        dataset_cfg: Dataset config (provides image_size, channels).
    """
    arch = cfg.arch
    if arch not in _REGISTRY:
        raise ValueError(f"Unknown model arch '{arch}'. Available: {list(_REGISTRY)}")

    cls = _REGISTRY[arch]

    if arch == "mlp":
        input_dim = dataset_cfg.channels * dataset_cfg.image_size ** 2
        return cls(
            input_dim=input_dim,
            hidden_dims=list(cfg.hidden_dims),
            activation=cfg.get("activation", "swish"),
        )
    if arch == "resnet":
        return cls(
            in_channels=dataset_cfg.channels,
            n_filters=cfg.n_filters,
            n_res_blocks=cfg.n_res_blocks,
            spectral_norm=cfg.get("spectral_norm", True),
        )
    if arch == "unet":
        return cls(
            in_channels=dataset_cfg.channels,
            base_channels=cfg.base_channels,
            channel_mults=tuple(cfg.channel_mults),
            num_res_blocks=cfg.num_res_blocks,
            attention_resolutions=tuple(cfg.attention_resolutions),
            dropout=cfg.get("dropout", 0.1),
            time_embed_dim=cfg.get("time_embed_dim", 512),
        )
    if arch == "ncsn":
        return cls(
            in_channels=dataset_cfg.channels,
            n_filters=cfg.get("n_filters", 128),
            n_sigmas=cfg.get("n_sigmas", 10),
        )
    raise ValueError(f"No factory for arch '{arch}'")
