from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class DatasetCreate(BaseModel):
    id: str
    name: str
    root_path: str
    meta: dict[str, Any] = {}


class DatasetRead(BaseModel):
    id: str
    name: str
    root_path: str
    num_samples: int
    num_classes: int | None
    image_shape: list[int] | None
    stats: dict[str, Any]
    registered_at: datetime
    meta: dict[str, Any]
    model_config = ConfigDict(from_attributes=True)


class DatasetSample(BaseModel):
    url: str
    label: int | None = None
    filename: str
