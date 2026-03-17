from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class RunCreate(BaseModel):
    name: str
    description: str = ""
    tags: list[str] = []
    config: dict[str, Any] = {}


class RunUpdate(BaseModel):
    status: Literal["running", "finished", "failed", "killed"] | None = None
    finished_at: datetime | None = None
    description: str | None = None


class RunRead(BaseModel):
    id: str
    name: str
    description: str
    tags: list[str]
    status: str
    created_at: datetime
    finished_at: datetime | None
    config: dict[str, Any]
    model_config = ConfigDict(from_attributes=True)


class RunSummary(RunRead):
    """RunRead + latest scalar value for each tracked metric key."""
    latest_metrics: dict[str, float] = {}
