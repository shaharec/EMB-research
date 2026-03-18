import asyncio
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..config import ARTIFACTS_ROOT
from ..database import get_db
from ..models.artifact import Artifact
from ..models.generation_job import GenerationJob
from ..models.run import Run
from ..schemas.generation_job import GenerationJobCreate, GenerationJobRead
from ..services.generation_worker import run_generation_job

router = APIRouter()


def _run_or_404(db: Session, run_id: str) -> Run:
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.post("/{run_id}/generation", response_model=GenerationJobRead, status_code=201)
async def submit_generation_job(
    run_id: str,
    body: GenerationJobCreate,
    db: Session = Depends(get_db),
):
    run = _run_or_404(db, run_id)
    if not run.config:
        raise HTTPException(status_code=400, detail="Run has no config — cannot reconstruct model")

    art = db.query(Artifact).filter(
        Artifact.id == body.checkpoint_artifact_id,
        Artifact.run_id == run_id,
        Artifact.category == "checkpoint",
    ).first()
    if art is None:
        raise HTTPException(status_code=404, detail="Checkpoint artifact not found for this run")

    checkpoint_path = str(ARTIFACTS_ROOT / art.path)

    job = GenerationJob(
        id=uuid.uuid4().hex,
        run_id=run_id,
        status="queued",
        sampler_cfg=body.sampler_cfg,
        n_samples=body.n_samples,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    asyncio.create_task(run_generation_job(
        job_id=job.id,
        run_id=run_id,
        checkpoint_path=checkpoint_path,
        run_config=run.config,
        sampler_cfg=body.sampler_cfg,
        n_samples=body.n_samples,
        ckpt_step=art.step,
    ))

    return GenerationJobRead.model_validate(job)


@router.get("/{run_id}/generation", response_model=list[GenerationJobRead])
def list_generation_jobs(run_id: str, db: Session = Depends(get_db)):
    _run_or_404(db, run_id)
    jobs = (
        db.query(GenerationJob)
        .filter(GenerationJob.run_id == run_id)
        .order_by(GenerationJob.created_at.desc())
        .all()
    )
    return [GenerationJobRead.model_validate(j) for j in jobs]


@router.get("/{run_id}/generation/{job_id}", response_model=GenerationJobRead)
def get_generation_job(run_id: str, job_id: str, db: Session = Depends(get_db)):
    job = db.query(GenerationJob).filter(
        GenerationJob.id == job_id,
        GenerationJob.run_id == run_id,
    ).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return GenerationJobRead.model_validate(job)
