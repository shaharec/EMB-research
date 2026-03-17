# EBM Research

Energy-Based Model research infrastructure supporting Contrastive Divergence, Score Matching, DDPM, and Langevin dynamics sampling — with a built-in experiment tracking dashboard.

## Features

- **Training methods**: Contrastive Divergence (CD), Score Matching, DDPM
- **Samplers**: Langevin dynamics with replay buffer
- **Experiment tracking**: FastAPI backend + React dashboard (no MLflow dependency)
- **Live metrics**: SSE-based streaming to dashboard during training
- **Energy surface visualization**: 3D Plotly surfaces from `.npz` artifacts
- **Evaluation**: FID, LPIPS, and custom metrics via `EvaluationPipeline`

## Architecture

```
src/ebm/       Python package (models, samplers, trainers, evaluators, data)
backend/       FastAPI experiment tracking server (SQLite + filesystem)
frontend/      React + TypeScript dashboard (Vite)
logger/        ExperimentLogger — training scripts → backend API
configs/       Hydra YAML config tree
scripts/       CLI entry points (fetch_data, train, evaluate, sample)
```

## Setup

**Requirements**: Python 3.11+, Node.js 18+

```bash
# Python environment
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Frontend
cd frontend && npm install
```

## Running

```bash
# Backend (port 8000)
uvicorn backend.main:app --reload

# Frontend (port 5173)
cd frontend && npm run dev

# Download dataset
python scripts/fetch_data.py dataset=cifar10

# Train
python scripts/train.py experiment=cifar10_cd_resnet

# Evaluate a checkpoint
python scripts/evaluate.py +checkpoint=data/artifacts/<run_id>/checkpoints/ckpt.pt
```

## Core Abstractions

| Class | File | Role |
|---|---|---|
| `BaseEnergyModel` | `src/ebm/models/base.py` | `forward(x) → E(x)` scalar energy; `score(x)` via autograd |
| `BaseSampler` | `src/ebm/samplers/base.py` | `sample(model, x_init)` → samples |
| `ReplayBuffer` | `src/ebm/samplers/replay_buffer.py` | Persistent CD buffer |
| `BaseTrainer` | `src/ebm/training/base_trainer.py` | Train loop wiring |
| `EvaluationPipeline` | `src/ebm/evaluation/pipeline.py` | Runs all metrics → logger |
| `ExperimentLogger` | `logger/ebm_logger.py` | Training → backend API |

## Logger API

```python
logger = ExperimentLogger(name="run1", config={...}, tags=["cifar10"])
logger.log({"train/loss": 0.34, "val/fid": 45.2}, step=100)
logger.log_image_grid(grid_tensor, name="samples.png", step=100)
logger.save_checkpoint(model, "ckpt.pt", step=100, optimizer=opt)
logger.log_energy_surface(x_grid, y_grid, E_grid, name="surface.npz", step=100)
logger.finish()  # or use as context manager
```

## Dashboard Pages

| Route | Description |
|---|---|
| `/runs` | Experiment table — filter by status/tag, select runs to compare |
| `/runs/:id` | Metrics (live via SSE), artifacts, config |
| `/compare` | Overlay metric curves for up to 6 runs |
| `/datasets` | Sample browser + dataset stats |
| `/energy/:runId` | 3D Plotly energy surface from `.npz` artifacts |

## Backend API

```
POST  /api/runs                     Create run
GET   /api/runs                     List runs
GET   /api/runs/{id}                Run + latest metrics
POST  /api/runs/{id}/metrics/batch  Bulk metric logging
POST  /api/runs/{id}/artifacts      Upload artifact
GET   /api/stream/{id}              SSE stream for live metrics
GET   /api/datasets/{id}/samples    Paginated sample images
GET   /files/<path>                 Static artifact serving
GET   /api/docs                     Interactive API docs (Swagger)
```

## Extending

**New training method:**
1. Add `configs/training/<method>.yaml`
2. Create `src/ebm/training/<method>_trainer.py` subclassing `BaseTrainer`
3. Register in `scripts/train.py` → `_build_trainer()`

**New model architecture:**
1. Add `configs/model/<arch>.yaml` with `arch: <name>`
2. Create `src/ebm/models/architectures/<name>.py` subclassing `BaseEnergyModel`
3. Register in `src/ebm/models/registry.py`

## Tests

```bash
pytest tests/ -v
```
