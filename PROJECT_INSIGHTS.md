# EBM Research — Project Insights

## What This Project Is

A complete **Energy-Based Model (EBM) research platform** built with Python, FastAPI, and React. It covers the full ML research loop: data download → training → evaluation → visualization, with a live experiment tracking dashboard.

The core idea: models learn a scalar energy function `E(x)` where low energy = high probability. The infrastructure supports multiple ways to train and sample from these models.

---

## Architecture at a Glance

```
src/ebm/           Core ML library (models, samplers, trainers, evaluators)
backend/           FastAPI server — SQLite + filesystem artifact storage
frontend/          React + TypeScript dashboard (Vite, Plotly)
logger/            ExperimentLogger — bridge between training scripts and backend
configs/           Hydra YAML config tree
scripts/           CLI entry points (fetch_data, train, evaluate, sample)
```

---

## Training Methods Supported

| Method | Trainer | Key Idea |
|--------|---------|----------|
| Contrastive Divergence (CD) | `CDTrainer` | `loss = E(real) - E(MCMC)` using a persistent replay buffer |
| Score Matching (SM) | `ScoreMatchingTrainer` | Train score `∇E(x)` directly without sampling; Hutchinson trace estimator |
| Denoising Score Matching (DSM) | `DSMTrainer` | Add noise, train model to denoise — avoids trace computation |
| DDPM / Diffusion | `DDPMTrainer` | Predict noise at random timesteps; EMA weights for stable sampling |

---

## Model Architectures

| Name | Class | Use Case |
|------|-------|----------|
| `mlp` | `MLPEBM` | Toy / low-dimensional data |
| `resnet` | `ResNetEBM` | Image EBMs (CIFAR-10 baseline); spectral norm for stability |
| `unet` | `UNetScore` | Diffusion / score models; time-conditioned with attention |
| `ncsn` | `NCSNScore` | Multi-scale noise conditional score network |

All architectures subclass `BaseEnergyModel`. Score `∂E/∂x` is computed via autograd — models only define energy, not score.

---

## Samplers

| Sampler | Algorithm | Notes |
|---------|-----------|-------|
| `LangevinSampler` | SGLD | `x ← x - (α/2)∇E + √α·ε` — most common for CD |
| `DiffusionSampler` | DDPM / DDIM | Linear or cosine schedules; deterministic (η=0) or stochastic (η=1) |
| `HMCSampler` | HMC + leapfrog | Metropolis-Hastings correction; better mixing, higher cost |
| `ReplayBuffer` | Persistent CD | 95% warm-start replay, 5% fresh noise; random eviction |

---

## Evaluation Pipeline

`EvaluationPipeline` orchestrates:
- **FID** — Fréchet Inception Distance via `torch-fidelity`
- **Inception Score** — IS mean + std
- **Energy Metrics** — real vs. fake energy statistics, energy gap
- **MCMC Diagnostics** — lag-1 autocorrelation as chain mixing proxy

All results are logged back to the backend.

---

## Backend & API

FastAPI on port 8000. SQLite + filesystem (no external DB needed).

Key endpoints:
```
POST /api/runs                        Create experiment run
GET  /api/runs                        List runs (filter by status/tag)
POST /api/runs/{id}/metrics/batch     Bulk metric logging
POST /api/runs/{id}/artifacts         Upload checkpoints / images / surfaces
GET  /api/stream/{id}                 SSE live metric stream
GET  /api/datasets/{id}/samples       Paginated sample browser
POST /api/runs/{id}/generation        Queue async generation job
```

SSE streams enable real-time metric updates in the dashboard without polling.

Async generation worker loads checkpoints and runs samplers in a thread pool, publishing progress via SSE.

---

## Frontend Dashboard Pages

| Route | Purpose |
|-------|---------|
| `/runs` | Experiment table — filter by status/tag |
| `/runs/:id` | Live metrics (SSE), artifacts gallery, config view |
| `/compare` | Overlay metric curves for up to 6 runs |
| `/datasets` | Sample browser + dataset statistics |
| `/energy/:runId` | Interactive 3D Plotly energy surface from `.npz` artifacts |
| `/compare-images` | Side-by-side generated sample comparison |

---

## Configuration System (Hydra)

All experiments are configured with Hydra YAML overrides:

```bash
python scripts/train.py experiment=cifar10_cd_resnet
python scripts/train.py model=unet_score training=ddpm sampler=ddpm_sampler
```

Config groups: `dataset`, `model`, `training`, `sampler`, `evaluator`, `experiment` (presets).

---

## ExperimentLogger

The `logger/ebm_logger.py` module is a standalone bridge training scripts use:

```python
with ExperimentLogger(name="run1", config={...}, tags=["cifar10"]) as logger:
    logger.log({"train/loss": 0.34, "val/fid": 45.2}, step=100)
    logger.log_image_grid(grid_tensor, "samples.png", step=100)
    logger.save_checkpoint(model, "ckpt.pt", step=100, optimizer=opt)
    logger.log_energy_surface(x, y, E, "surface.npz", step=100)
```

Metrics are buffered and flushed in a background thread. Context manager marks run as finished on exit.

---

## Key Design Decisions

1. **Score via autograd** — All models define only `E(x)`. Score `∂E/∂x` is computed on-demand, removing the need for separate score network training.

2. **Self-contained backend** — SQLite + filesystem means zero external infrastructure. No MLflow, no Postgres, no S3.

3. **Persistent replay buffer** — 95% warm-start prevents mixing-time issues in CD while 5% fresh noise prevents mode collapse.

4. **Spectral normalization** — Applied to ResNet layers to enforce Lipschitz constraint and stabilize EBM training.

5. **EMA weights for DDPM** — Shadow weights smoothed over training; only EMA model used for inference.

6. **Device-agnostic** — CUDA, MPS (Apple Silicon), and CPU all supported transparently.

7. **Experiment presets** — `configs/experiment/` provides reproducible presets that compose all config groups.

---

## Adding New Components

**New training method:**
1. Add `configs/training/<method>.yaml`
2. Subclass `BaseTrainer` → `src/ebm/training/<method>_trainer.py`
3. Register in `scripts/train.py` `_build_trainer()` dict

**New model architecture:**
1. Add `configs/model/<arch>.yaml` with `arch: <name>`
2. Subclass `BaseEnergyModel` → `src/ebm/models/architectures/<name>.py`
3. Register in `src/ebm/models/registry.py`

**New sampler:**
1. Subclass `BaseSampler`
2. Add config YAML and register in trainer

---

## Quick Start

```bash
# Setup
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cd frontend && npm install

# Run backend + frontend
uvicorn backend.main:app --reload          # port 8000
cd frontend && npm run dev                  # port 5173

# Download data, train, evaluate
python scripts/fetch_data.py dataset=cifar10
python scripts/train.py experiment=cifar10_cd_resnet
python scripts/evaluate.py +checkpoint=data/artifacts/<run_id>/checkpoints/ckpt.pt
```

---

## Class Reference

| Class | File | Role |
|-------|------|------|
| `BaseEnergyModel` | `src/ebm/models/base.py` | `forward(x)→E(x)`, `score(x)` via autograd |
| `BaseSampler` | `src/ebm/samplers/base.py` | `sample(model, x_init)→samples` |
| `LangevinSampler` | `src/ebm/samplers/langevin.py` | SGLD |
| `DiffusionSampler` | `src/ebm/samplers/diffusion.py` | DDPM/DDIM |
| `HMCSampler` | `src/ebm/samplers/hmc.py` | HMC + MH |
| `ReplayBuffer` | `src/ebm/samplers/replay_buffer.py` | Persistent CD buffer |
| `BaseTrainer` | `src/ebm/training/base_trainer.py` | Train loop wiring |
| `CDTrainer` | `src/ebm/training/cd_trainer.py` | Contrastive Divergence |
| `ScoreMatchingTrainer` | `src/ebm/training/score_matching_trainer.py` | SM / DSM |
| `DDPMTrainer` | `src/ebm/training/ddpm_trainer.py` | Diffusion |
| `EvaluationPipeline` | `src/ebm/evaluation/pipeline.py` | Runs all metrics → logger |
| `ExperimentLogger` | `logger/ebm_logger.py` | Training → backend API bridge |
