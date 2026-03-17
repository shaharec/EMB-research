from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..database import get_db
from ..models.dataset import Dataset
from ..schemas.dataset import DatasetCreate, DatasetRead, DatasetSample
from ..services.dataset_scanner import scan_dataset, _iter_images

router = APIRouter()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@router.get("", response_model=list[DatasetRead])
def list_datasets(db: Session = Depends(get_db)):
    return [DatasetRead.model_validate(d) for d in db.query(Dataset).all()]


@router.get("/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    d = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if d is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return DatasetRead.model_validate(d)


@router.post("", response_model=DatasetRead, status_code=201)
def register_dataset(body: DatasetCreate, db: Session = Depends(get_db)):
    d = Dataset(id=body.id, name=body.name, root_path=body.root_path, meta=body.meta)
    db.add(d)
    db.commit()
    db.refresh(d)
    return DatasetRead.model_validate(d)


@router.post("/{dataset_id}/scan", response_model=DatasetRead)
def trigger_scan(dataset_id: str, db: Session = Depends(get_db)):
    record = scan_dataset(db, dataset_id)
    return DatasetRead.model_validate(record)


@router.get("/{dataset_id}/samples", response_model=list[DatasetSample])
def get_samples(
    dataset_id: str,
    page: int = Query(0, ge=0),
    limit: int = Query(32, ge=1, le=200),
    db: Session = Depends(get_db),
):
    d = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if d is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    root = Path(d.root_path)
    all_images = sorted(_iter_images(root))
    page_imgs = all_images[page * limit : (page + 1) * limit]

    samples = []
    for p in page_imgs:
        rel = p.relative_to(root)
        url = f"/api/datasets/{dataset_id}/files/{rel}"
        # Try to extract label from parent folder name
        label_str = p.parent.name
        try:
            label = int(label_str)
        except ValueError:
            label = None
        samples.append(DatasetSample(url=url, label=label, filename=p.name))
    return samples


@router.get("/{dataset_id}/files/{file_path:path}")
def serve_dataset_file(dataset_id: str, file_path: str, db: Session = Depends(get_db)):
    d = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if d is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    root = Path(d.root_path).resolve()
    full_path = (root / file_path).resolve()

    # Prevent path traversal
    try:
        full_path.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied")

    if not full_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(str(full_path))
