"""Download a dataset, extract images, and register it with the experiment tracker.

Usage:
    python scripts/fetch_data.py dataset=cifar10
    python scripts/fetch_data.py dataset=mnist
"""

from pathlib import Path

import hydra
import requests
from omegaconf import DictConfig
from PIL import Image

from ebm.data.downloader import download_dataset
from ebm.data.registry import get_dataset


def _extract_images(cfg: DictConfig, max_per_split: int = 5000) -> None:
    """Save individual PNG files so the dashboard sample browser can display them."""
    root = Path(cfg.root)
    images_dir = root / "images"

    if images_dir.exists() and any(images_dir.rglob("*.png")):
        print("Images already extracted, skipping.")
        return

    print(f"Extracting images to {images_dir} ...")
    for split in ("train", "test"):
        try:
            ds = get_dataset(cfg.name, root=str(root), split=split)
        except Exception:
            continue

        count = min(len(ds), max_per_split)
        for i in range(count):
            img, label = ds._load_item(i)
            # img may be a PIL Image or a tensor
            if not isinstance(img, Image.Image):
                from torchvision.transforms.functional import to_pil_image
                img = to_pil_image(img)
            out = images_dir / str(label)
            out.mkdir(parents=True, exist_ok=True)
            img.save(out / f"{split}_{i:06d}.png")

        print(f"  {split}: {count} images")

    print("Extraction complete.")


def _register_dataset(cfg: DictConfig, server: str) -> None:
    root = Path(cfg.root).resolve()
    images_dir = root / "images"
    # Register pointing at the images sub-directory so the scanner finds PNGs
    reg_path = str(images_dir) if images_dir.exists() else str(root)

    payload = {
        "id": cfg.name,
        "name": cfg.name.upper(),
        "root_path": reg_path,
        "meta": {
            "image_size": cfg.get("image_size"),
            "channels": cfg.get("channels"),
            "num_classes": cfg.get("num_classes"),
        },
    }
    try:
        r = requests.post(f"{server}/api/datasets", json=payload, timeout=5)
        if r.status_code == 201:
            print(f"Registered '{cfg.name}' with tracker.")
        elif r.status_code == 422:
            # Already exists — update root_path in case it changed
            requests.patch = getattr(requests, "patch", None)
            print(f"Dataset '{cfg.name}' already registered.")
        else:
            print(f"Tracker registration returned {r.status_code}: {r.text}")
            return
        # Scan to populate num_samples / stats
        requests.post(f"{server}/api/datasets/{cfg.name}/scan", timeout=120)
        print("Scan complete.")
    except requests.exceptions.ConnectionError:
        print("Tracker not running — skipping registration (start backend first).")


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    download_dataset(cfg.dataset)
    _extract_images(cfg.dataset)
    _register_dataset(cfg.dataset, server=cfg.logging.server)


if __name__ == "__main__":
    main()
