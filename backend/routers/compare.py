from pydantic import BaseModel

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..database import get_db
from ..models.metric import Metric
from ..schemas.metric import MetricSeries

router = APIRouter()


class CompareRequest(BaseModel):
    run_ids: list[str]
    keys: list[str]


@router.post("/metrics", response_model=dict[str, dict[str, MetricSeries]])
def compare_metrics(body: CompareRequest, db: Session = Depends(get_db)):
    """Return {run_id: {key: MetricSeries}} for the requested runs and keys."""
    result: dict[str, dict[str, MetricSeries]] = {}
    for run_id in body.run_ids:
        result[run_id] = {}
        for key in body.keys:
            rows = (
                db.query(Metric)
                .filter(Metric.run_id == run_id, Metric.key == key)
                .order_by(Metric.step.asc())
                .all()
            )
            result[run_id][key] = MetricSeries(
                key=key,
                steps=[m.step for m in rows],
                values=[m.value for m in rows],
                wall_times=[m.wall_time for m in rows],
            )
    return result
