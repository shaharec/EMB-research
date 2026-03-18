"""Background worker that loads a checkpoint, runs a sampler, and saves a generated image grid."""

import asyncio
import io
import traceback
from datetime import datetime
from pathlib import Path

import torch
import torchvision.utils as vutils
from omegaconf import OmegaConf
from torchvision.transforms.functional import to_pil_image

from ..config import ARTIFACTS_ROOT
from ..database import SessionLocal
from ..models.artifact import Artifact
from ..models.generation_job import GenerationJob
from ..services.sse_manager import sse_manager
from ..services.storage import artifact_path, artifact_relative


# ---------------------------------------------------------------------------
# Sampler factory
# ---------------------------------------------------------------------------

def _build_sampler(sampler_cfg: dict):
    name = sampler_cfg.get("name", "langevin")
    if name in ("diffusion", "ddpm"):
        from ebm.samplers.diffusion import DiffusionSampler
        return DiffusionSampler(
            num_timesteps=sampler_cfg.get("num_timesteps", 1000),
            eta=sampler_cfg.get("eta", 0.0),
            ddim_steps=sampler_cfg.get("ddim_steps", 50),
        )
    if name == "hmc":
        from ebm.samplers.hmc import HMCSampler
        return HMCSampler(
            n_steps=sampler_cfg.get("n_steps", 10),
            step_size=sampler_cfg.get("step_size", 0.1),
            n_leapfrog=sampler_cfg.get("n_leapfrog", 5),
        )
    # default: langevin
    from ebm.samplers.langevin import LangevinSampler
    return LangevinSampler(
        n_steps=sampler_cfg.get("n_steps", 60),
        step_size=sampler_cfg.get("step_size", 10.0),
        noise_std=sampler_cfg.get("noise_std", 0.005),
        clamp_min=sampler_cfg.get("clamp_min", -1.0),
        clamp_max=sampler_cfg.get("clamp_max", 1.0),
    )


# ---------------------------------------------------------------------------
# Blocking generation (runs in thread pool executor)
# ---------------------------------------------------------------------------

def _blocking_generate(model, sampler, n_samples: int, image_shape: tuple, device) -> torch.Tensor:
    batch_size = min(16, n_samples)
    all_samples: list[torch.Tensor] = []
    done = 0
    while done < n_samples:
        cur = min(batch_size, n_samples - done)
        x_init = torch.randn(cur, *image_shape, device=device)
        samples = sampler.sample(model, x_init)
        all_samples.append(samples.detach().cpu())
        done += cur
    return torch.cat(all_samples, dim=0)


# ---------------------------------------------------------------------------
# Async job orchestrator
# ---------------------------------------------------------------------------

async def run_generation_job(
    job_id: str,
    run_id: str,
    checkpoint_path: str,
    run_config: dict,
    sampler_cfg: dict,
    n_samples: int,
    ckpt_step: int | None,
) -> None:
    db = SessionLocal()

    def _set_job(**kwargs):
        j = db.query(GenerationJob).filter(GenerationJob.id == job_id).first()
        for k, v in kwargs.items():
            setattr(j, k, v)
        db.commit()

    try:
        _set_job(status="running")
        await sse_manager.publish(run_id, {
            "type": "generation_progress",
            "job_id": job_id,
            "done": 0,
            "total": n_samples,
        })

        # ---- reconstruct model ----
        cfg = OmegaConf.create(run_config)

        device_str = run_config.get("device", "cpu")
        try:
            if device_str == "mps" and not torch.backends.mps.is_available():
                device_str = "cpu"
            elif device_str.startswith("cuda") and not torch.cuda.is_available():
                device_str = "cpu"
        except Exception:
            device_str = "cpu"
        device = torch.device(device_str)

        from ebm.models.registry import get_model
        model = get_model(cfg.model, cfg.dataset).to(device)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        sampler = _build_sampler(sampler_cfg)

        channels = int(cfg.dataset.get("channels", 3))
        image_size = int(cfg.dataset.get("image_size", 32))
        image_shape = (channels, image_size, image_size)

        # ---- run sampler in thread pool ----
        loop = asyncio.get_event_loop()
        samples = await loop.run_in_executor(
            None,
            _blocking_generate,
            model, sampler, n_samples, image_shape, device,
        )

        await sse_manager.publish(run_id, {
            "type": "generation_progress",
            "job_id": job_id,
            "done": n_samples,
            "total": n_samples,
        })

        # ---- save image grid ----
        samples_01 = (samples.clamp(-1.0, 1.0) + 1.0) / 2.0
        nrow = min(8, n_samples)
        grid = vutils.make_grid(samples_01, nrow=nrow, padding=2)

        buf = io.BytesIO()
        to_pil_image(grid).save(buf, format="PNG")
        buf.seek(0)

        filename = f"gen_{job_id[:8]}.png"
        dest = artifact_path(run_id, "generated_image_grid", filename)
        dest.write_bytes(buf.read())

        rel_path = artifact_relative(run_id, "generated_image_grid", filename)
        art = Artifact(
            run_id=run_id,
            name=filename,
            category="generated_image_grid",
            path=rel_path,
            size_bytes=dest.stat().st_size,
            step=ckpt_step,
            meta={"job_id": job_id, "sampler": sampler_cfg, "n_samples": n_samples},
        )
        db.add(art)
        db.commit()
        db.refresh(art)

        _set_job(status="finished", finished_at=datetime.utcnow(), artifact_id=art.id)
        await sse_manager.publish(run_id, {
            "type": "generation_done",
            "job_id": job_id,
            "artifact_id": art.id,
            "error": None,
        })

    except Exception:
        err = traceback.format_exc()
        _set_job(status="failed", finished_at=datetime.utcnow(), error=err)
        await sse_manager.publish(run_id, {
            "type": "generation_done",
            "job_id": job_id,
            "artifact_id": None,
            "error": err.splitlines()[-1],
        })
    finally:
        db.close()
