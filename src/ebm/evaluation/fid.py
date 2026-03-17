"""FID and Inception Score via torch-fidelity."""

import tempfile
from pathlib import Path

import torch
from torch import Tensor
from torchvision.utils import save_image

from .base import BaseEvaluator


class FIDEvaluator(BaseEvaluator):
    name = "fid"

    def __init__(self, feature_layer: int = 2048):
        self.feature_layer = feature_layer

    def compute(self, real: Tensor, fake: Tensor, model=None) -> dict[str, float]:
        try:
            import torch_fidelity
        except ImportError:
            return {"fid": float("nan")}

        with tempfile.TemporaryDirectory() as tmpdir:
            real_dir = Path(tmpdir) / "real"
            fake_dir = Path(tmpdir) / "fake"
            real_dir.mkdir()
            fake_dir.mkdir()

            _save_grid(real, real_dir)
            _save_grid(fake, fake_dir)

            metrics = torch_fidelity.calculate_metrics(
                input1=str(real_dir),
                input2=str(fake_dir),
                cuda=torch.cuda.is_available(),
                fid=True,
                verbose=False,
            )
        return {"eval/fid": metrics["frechet_inception_distance"]}


class InceptionScoreEvaluator(BaseEvaluator):
    name = "inception_score"

    def compute(self, real: Tensor, fake: Tensor, model=None) -> dict[str, float]:
        try:
            import torch_fidelity
        except ImportError:
            return {"eval/is_mean": float("nan"), "eval/is_std": float("nan")}

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_dir = Path(tmpdir) / "fake"
            fake_dir.mkdir()
            _save_grid(fake, fake_dir)
            metrics = torch_fidelity.calculate_metrics(
                input1=str(fake_dir),
                cuda=torch.cuda.is_available(),
                isc=True,
                verbose=False,
            )
        return {
            "eval/is_mean": metrics["inception_score_mean"],
            "eval/is_std": metrics["inception_score_std"],
        }


def _save_grid(images: Tensor, directory: Path) -> None:
    images = (images.clamp(-1, 1) + 1) / 2  # [-1,1] → [0,1]
    for i, img in enumerate(images):
        save_image(img, directory / f"{i:06d}.png")
