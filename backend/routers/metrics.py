import asyncio
import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..database import get_db
from ..models.metric import Metric
from ..models.run import Run
from ..schemas.metric import MetricCreate, MetricBatch, MetricSeries
from ..services.sse_manager import sse_manager
from ..config import MAX_BATCH_METRICS

router = APIRouter()


def _run_or_404(db: Session, run_id: str) -> Run:
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.post("/{run_id}/metrics", status_code=201)
async def log_metric(run_id: str, body: MetricCreate, db: Session = Depends(get_db)):
    _run_or_404(db, run_id)
    m = Metric(run_id=run_id, wall_time=body.wall_time or time.time(), **body.model_dump(exclude={"wall_time"}))
    db.add(m)
    db.commit()
    await sse_manager.publish(run_id, {"type": "metric", **body.model_dump()})
    return {"ok": True}


@router.post("/{run_id}/metrics/batch", status_code=201)
async def log_metrics_batch(run_id: str, body: MetricBatch, db: Session = Depends(get_db)):
    _run_or_404(db, run_id)
    if len(body.metrics) > MAX_BATCH_METRICS:
        raise HTTPException(status_code=422, detail=f"Batch too large (max {MAX_BATCH_METRICS})")

    now = time.time()
    rows = []
    events = []
    for m in body.metrics:
        wt = m.wall_time or now
        rows.append(Metric(run_id=run_id, wall_time=wt, **m.model_dump(exclude={"wall_time"})))
        events.append({"type": "metric", **m.model_dump(), "wall_time": wt})

    db.bulk_save_objects(rows)
    db.commit()

    for event in events:
        await sse_manager.publish(run_id, event)

    return {"ok": True, "count": len(rows)}


@router.get("/{run_id}/metrics", response_model=dict[str, MetricSeries])
def get_all_metrics(run_id: str, db: Session = Depends(get_db)):
    _run_or_404(db, run_id)
    rows = (
        db.query(Metric)
        .filter(Metric.run_id == run_id)
        .order_by(Metric.step.asc())
        .all()
    )
    series: dict[str, MetricSeries] = {}
    for m in rows:
        if m.key not in series:
            series[m.key] = MetricSeries(key=m.key, steps=[], values=[], wall_times=[])
        series[m.key].steps.append(m.step)
        series[m.key].values.append(m.value)
        series[m.key].wall_times.append(m.wall_time)
    return series


@router.get("/{run_id}/metrics/{key}", response_model=MetricSeries)
def get_metric_series(run_id: str, key: str, db: Session = Depends(get_db)):
    _run_or_404(db, run_id)
    rows = (
        db.query(Metric)
        .filter(Metric.run_id == run_id, Metric.key == key)
        .order_by(Metric.step.asc())
        .all()
    )
    return MetricSeries(
        key=key,
        steps=[m.step for m in rows],
        values=[m.value for m in rows],
        wall_times=[m.wall_time for m in rows],
    )
