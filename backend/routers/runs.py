import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..database import get_db
from ..models.run import Run
from ..models.metric import Metric
from ..schemas.run import RunCreate, RunUpdate, RunSummary
from ..services.storage import delete_run_artifacts

router = APIRouter()


@router.post("", response_model=RunSummary, status_code=201)
def create_run(body: RunCreate, db: Session = Depends(get_db)):
    run = Run(id=uuid.uuid4().hex, **body.model_dump())
    db.add(run)
    db.commit()
    db.refresh(run)
    return RunSummary.model_validate(run)


@router.get("", response_model=list[RunSummary])
def list_runs(
    status: Optional[str] = None,
    tag: Optional[str] = None,
    db: Session = Depends(get_db),
):
    q = db.query(Run)
    if status:
        q = q.filter(Run.status == status)
    runs = q.order_by(Run.created_at.desc()).all()

    result = []
    for run in runs:
        if tag and tag not in (run.tags or []):
            continue
        latest = _latest_metrics(db, run.id)
        summary = RunSummary.model_validate(run)
        summary.latest_metrics = latest
        result.append(summary)
    return result


@router.get("/{run_id}", response_model=RunSummary)
def get_run(run_id: str, db: Session = Depends(get_db)):
    run = _get_or_404(db, run_id)
    summary = RunSummary.model_validate(run)
    summary.latest_metrics = _latest_metrics(db, run_id)
    return summary


@router.patch("/{run_id}", response_model=RunSummary)
def update_run(run_id: str, body: RunUpdate, db: Session = Depends(get_db)):
    run = _get_or_404(db, run_id)
    for field, val in body.model_dump(exclude_none=True).items():
        setattr(run, field, val)
    db.commit()
    db.refresh(run)
    summary = RunSummary.model_validate(run)
    summary.latest_metrics = _latest_metrics(db, run_id)
    return summary


@router.delete("/{run_id}", status_code=204)
def delete_run(run_id: str, db: Session = Depends(get_db)):
    run = _get_or_404(db, run_id)
    db.delete(run)
    db.commit()
    delete_run_artifacts(run_id)


def _get_or_404(db: Session, run_id: str) -> Run:
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


def _latest_metrics(db: Session, run_id: str) -> dict[str, float]:
    # For each key, get the metric with the highest step.
    rows = (
        db.query(Metric.key, func.max(Metric.step).label("max_step"))
        .filter(Metric.run_id == run_id)
        .group_by(Metric.key)
        .all()
    )
    result = {}
    for key, max_step in rows:
        m = (
            db.query(Metric)
            .filter(Metric.run_id == run_id, Metric.key == key, Metric.step == max_step)
            .first()
        )
        if m:
            result[key] = m.value
    return result
