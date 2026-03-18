from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator


class GenerationJobCreate(BaseModel):
    checkpoint_artifact_id: int
    sampler_cfg: dict[str, Any] = {
        "name": "langevin",
        "n_steps": 60,
        "step_size": 10.0,
        "noise_std": 0.005,
    }
    n_samples: int = 64

    @field_validator("n_samples")
    @classmethod
    def clamp_n_samples(cls, v: int) -> int:
        return max(1, min(v, 512))


class GenerationJobRead(BaseModel):
    id: str
    run_id: str
    status: str
    sampler_cfg: dict[str, Any]
    n_samples: int
    artifact_id: int | None
    created_at: datetime
    finished_at: datetime | None
    error: str | None
    model_config = ConfigDict(from_attributes=True)
