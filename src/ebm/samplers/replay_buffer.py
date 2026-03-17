"""Persistent replay buffer for stable Contrastive Divergence training."""

import random

import torch
from torch import Tensor


class ReplayBuffer:
    """Fixed-size buffer of MCMC samples, used for persistent CD.

    On each draw:
    - With probability `replay_prob`, return a stored sample (warm start).
    - Otherwise, return uniform noise (cold start).

    This keeps the buffer warm and prevents mode collapse from stale samples.
    """

    def __init__(
        self,
        max_size: int = 10_000,
        replay_prob: float = 0.95,
        image_shape: tuple[int, ...] = (3, 32, 32),
    ):
        self.max_size = max_size
        self.replay_prob = replay_prob
        self.image_shape = image_shape
        self._buffer: list[Tensor] = []

    def __len__(self) -> int:
        return len(self._buffer)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> Tensor:
        """Draw a batch, mixing replay samples with fresh noise."""
        replay_mask = torch.rand(batch_size) < self.replay_prob
        samples = []
        for use_replay in replay_mask:
            if use_replay and len(self._buffer) > 0:
                idx = random.randint(0, len(self._buffer) - 1)
                samples.append(self._buffer[idx])
            else:
                samples.append(torch.rand(self.image_shape) * 2 - 1)  # U[-1, 1]
        return torch.stack(samples).to(device)

    def push(self, samples: Tensor) -> None:
        """Add new samples to the buffer, evicting oldest if full."""
        for s in samples.detach().cpu():
            if len(self._buffer) < self.max_size:
                self._buffer.append(s)
            else:
                idx = random.randint(0, self.max_size - 1)
                self._buffer[idx] = s
