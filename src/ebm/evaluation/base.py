from abc import ABC, abstractmethod

from torch import Tensor

from ..models.base import BaseEnergyModel


class BaseEvaluator(ABC):
    name: str  # used as metric key prefix

    @abstractmethod
    def compute(
        self,
        real: Tensor,
        fake: Tensor,
        model: BaseEnergyModel | None = None,
    ) -> dict[str, float]:
        """Compute metrics. Return a flat dict of scalar values."""
