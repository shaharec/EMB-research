"""Scan a dataset directory and compute basic statistics."""

import random
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from ..models.dataset import Dataset

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _iter_images(root: Path):
    for p in root.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            yield p


def scan_dataset(db: Session, dataset_id: str) -> Dataset:
    """Scan the dataset directory and update stats in the DB."""
    record = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if record is None:
        raise ValueError(f"Dataset '{dataset_id}' not found")

    root = Path(record.root_path)
    all_paths = list(_iter_images(root))
    num_samples = len(all_paths)

    # Detect class structure (ImageFolder-style sub-dirs)
    subdirs = [d for d in root.iterdir() if d.is_dir()]
    class_dirs = [d for d in subdirs if any(_iter_images(d))]
    num_classes = len(class_dirs) if class_dirs else None

    # Sample up to 200 images for mean/std estimation
    sample_paths = random.sample(all_paths, min(200, len(all_paths)))
    pixels = []
    image_shape = None
    for p in sample_paths:
        try:
            img = np.array(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
            pixels.append(img)
            image_shape = [3, img.shape[0], img.shape[1]]
        except Exception:
            continue

    stats: dict = {}
    if pixels:
        stacked = np.stack(pixels, axis=0)  # (N, H, W, 3)
        stats = {
            "mean": stacked.mean(axis=(0, 1, 2)).tolist(),
            "std": stacked.std(axis=(0, 1, 2)).tolist(),
        }

    record.num_samples = num_samples
    record.num_classes = num_classes
    record.image_shape = image_shape
    record.stats = stats
    db.commit()
    db.refresh(record)
    return record
