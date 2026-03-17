import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from sqlalchemy.orm import Session

from ..database import get_db
from ..models.artifact import Artifact
from ..models.run import Run
from ..schemas.artifact import ArtifactRead
from ..services.storage import artifact_path, artifact_relative, delete_run_artifacts

router = APIRouter()


def _run_or_404(db: Session, run_id: str) -> Run:
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.post("/{run_id}/artifacts", response_model=ArtifactRead, status_code=201)
async def upload_artifact(
    run_id: str,
    name: str = Query(...),
    category: str = Query(...),
    step: Optional[int] = Query(None),
    meta: Optional[str] = Query(None),  # JSON string
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    _run_or_404(db, run_id)
    meta_dict = json.loads(meta) if meta else {}
    filename = name

    dest = artifact_path(run_id, category, filename)
    data = await file.read()
    dest.write_bytes(data)

    rel_path = artifact_relative(run_id, category, filename)
    art = Artifact(
        run_id=run_id,
        name=name,
        category=category,
        path=rel_path,
        size_bytes=len(data),
        step=step,
        meta=meta_dict,
    )
    db.add(art)
    db.commit()
    db.refresh(art)
    return ArtifactRead.model_validate(art)


@router.get("/{run_id}/artifacts", response_model=list[ArtifactRead])
def list_artifacts(
    run_id: str,
    category: Optional[str] = None,
    db: Session = Depends(get_db),
):
    _run_or_404(db, run_id)
    q = db.query(Artifact).filter(Artifact.run_id == run_id)
    if category:
        q = q.filter(Artifact.category == category)
    return [ArtifactRead.model_validate(a) for a in q.order_by(Artifact.created_at).all()]


@router.delete("/{run_id}/artifacts/{artifact_id}", status_code=204)
def delete_artifact(run_id: str, artifact_id: int, db: Session = Depends(get_db)):
    art = db.query(Artifact).filter(Artifact.id == artifact_id, Artifact.run_id == run_id).first()
    if art is None:
        raise HTTPException(status_code=404, detail="Artifact not found")
    from ..config import ARTIFACTS_ROOT
    full_path = ARTIFACTS_ROOT / art.path
    if full_path.exists():
        full_path.unlink()
    db.delete(art)
    db.commit()
