"""ExperimentLogger — the interface between training scripts and the FastAPI backend."""

import io
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


class ExperimentLogger:
    """Logs metrics and artifacts to the EBM Tracker backend.

    Usage:
        logger = ExperimentLogger(
            name="ebm_cifar10_run1",
            config={"lr": 1e-4, "batch_size": 128},
            tags=["cifar10", "ebm"],
        )
        for epoch in range(100):
            ...
            logger.log({"train/loss": loss, "val/fid": fid}, step=epoch)
            logger.log_image_grid(grid_tensor, name=f"samples_ep{epoch}.png", step=epoch)
            logger.save_checkpoint(model, f"ckpt_ep{epoch}.pt", step=epoch, optimizer=opt)
        logger.finish()
    """

    def __init__(
        self,
        name: str,
        config: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        description: str = "",
        server: str = "http://localhost:8000",
        run_id: str | None = None,
        buffer_size: int = 50,
        flush_interval: float = 10.0,
    ):
        self._server = server.rstrip("/")
        self._buffer: list[dict] = []
        self._buffer_size = buffer_size
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        if run_id:
            self.run_id = run_id
        else:
            resp = requests.post(
                f"{self._server}/api/runs",
                json={
                    "name": name,
                    "config": config or {},
                    "tags": tags or [],
                    "description": description,
                },
                timeout=10,
            )
            resp.raise_for_status()
            self.run_id = resp.json()["id"]

        self._flush_thread = threading.Thread(
            target=self._flush_loop, args=(flush_interval,), daemon=True
        )
        self._flush_thread.start()

    # -------------------------------------------------------------------------
    # Core metric logging
    # -------------------------------------------------------------------------

    def log(self, metrics: dict[str, float], step: int, epoch: int | None = None) -> None:
        """Buffer scalar metrics. Flushed in the background every flush_interval seconds."""
        wall_time = time.time()
        with self._lock:
            for key, value in metrics.items():
                self._buffer.append({
                    "key": key,
                    "step": step,
                    "value": float(value),
                    "epoch": epoch,
                    "wall_time": wall_time,
                })
            if len(self._buffer) >= self._buffer_size:
                self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buffer:
            return
        batch = self._buffer[:]
        self._buffer.clear()
        try:
            requests.post(
                f"{self._server}/api/runs/{self.run_id}/metrics/batch",
                json={"metrics": batch},
                timeout=15,
            )
        except Exception as e:
            print(f"[EBMLogger] flush failed: {e}", file=sys.stderr)

    def _flush_loop(self, interval: float) -> None:
        while not self._stop_event.wait(timeout=interval):
            with self._lock:
                self._flush_locked()

    # -------------------------------------------------------------------------
    # Artifact logging
    # -------------------------------------------------------------------------

    def log_image_grid(
        self,
        tensor_or_path,
        name: str,
        step: int | None = None,
        meta: dict | None = None,
    ) -> None:
        """Upload a sample image grid. Accepts a torchvision grid Tensor or a file path."""
        if hasattr(tensor_or_path, "numpy"):
            import torchvision.transforms.functional as TF
            pil = TF.to_pil_image(tensor_or_path.clamp(0, 1).cpu())
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            file_bytes = buf.getvalue()
        else:
            with open(tensor_or_path, "rb") as f:
                file_bytes = f.read()
        self._upload_artifact(name=name, category="image_grid", file_bytes=file_bytes,
                               step=step, meta=meta or {})

    def save_checkpoint(
        self,
        model,
        name: str,
        step: int | None = None,
        optimizer=None,
        meta: dict | None = None,
    ) -> None:
        """Serialize and upload a model checkpoint."""
        import torch
        buf = io.BytesIO()
        payload: dict[str, Any] = {"model_state_dict": model.state_dict()}
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if meta:
            payload["meta"] = meta
        torch.save(payload, buf)
        self._upload_artifact(name=name, category="checkpoint", file_bytes=buf.getvalue(),
                               step=step, meta=meta or {})

    def log_csv(self, df_or_path, name: str, step: int | None = None) -> None:
        """Upload a CSV artifact. Accepts a pandas DataFrame or a file path."""
        if hasattr(df_or_path, "to_csv"):
            buf = io.StringIO()
            df_or_path.to_csv(buf, index=False)
            file_bytes = buf.getvalue().encode()
        else:
            with open(df_or_path, "rb") as f:
                file_bytes = f.read()
        self._upload_artifact(name=name, category="csv", file_bytes=file_bytes, step=step)

    def log_energy_surface(
        self,
        x_grid,
        y_grid,
        energy_grid,
        name: str,
        step: int | None = None,
    ) -> None:
        """Upload a 2D energy surface as a compressed .npz artifact."""
        import numpy as np
        buf = io.BytesIO()
        np.savez_compressed(buf, x=x_grid, y=y_grid, energy=energy_grid)
        self._upload_artifact(name=name, category="energy_surface",
                               file_bytes=buf.getvalue(), step=step)

    def _upload_artifact(
        self,
        name: str,
        category: str,
        file_bytes: bytes,
        step: int | None = None,
        meta: dict | None = None,
    ) -> None:
        params: dict[str, Any] = {"name": name, "category": category}
        if step is not None:
            params["step"] = step
        if meta:
            params["meta"] = json.dumps(meta)
        try:
            requests.post(
                f"{self._server}/api/runs/{self.run_id}/artifacts",
                params=params,
                files={"file": (name, file_bytes)},
                timeout=60,
            )
        except Exception as e:
            print(f"[EBMLogger] artifact upload failed: {e}", file=sys.stderr)

    # -------------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------------

    def finish(self, status: str = "finished") -> None:
        """Flush remaining metrics and mark the run as finished."""
        self._stop_event.set()
        with self._lock:
            self._flush_locked()
        try:
            requests.patch(
                f"{self._server}/api/runs/{self.run_id}",
                json={"status": status, "finished_at": datetime.utcnow().isoformat()},
                timeout=10,
            )
        except Exception as e:
            print(f"[EBMLogger] finish failed: {e}", file=sys.stderr)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        status = "failed" if exc_type else "finished"
        self.finish(status=status)
        return False
