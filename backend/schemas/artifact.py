from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class ArtifactRead(BaseModel):
    id: int
    run_id: str
    name: str
    category: str
    path: str
    size_bytes: int
    step: int | None
    created_at: datetime
    meta: dict[str, Any]
    model_config = ConfigDict(from_attributes=True)
