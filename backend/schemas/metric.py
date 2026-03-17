import time

from pydantic import BaseModel, ConfigDict, Field


class MetricCreate(BaseModel):
    key: str
    step: int
    value: float
    epoch: int | None = None
    wall_time: float | None = Field(default_factory=time.time)


class MetricBatch(BaseModel):
    metrics: list[MetricCreate]


class MetricRead(MetricCreate):
    id: int
    run_id: str
    model_config = ConfigDict(from_attributes=True)


class MetricSeries(BaseModel):
    key: str
    steps: list[int]
    values: list[float]
    wall_times: list[float]
