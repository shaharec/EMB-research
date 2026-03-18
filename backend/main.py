"""FastAPI application — EBM Experiment Tracker."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .database import init_db
from .config import ARTIFACTS_ROOT
from .routers import runs, metrics, artifacts, datasets, compare, stream, generation

app = FastAPI(title="EBM Tracker", version="0.1.0", docs_url="/api/docs")

# Allow the Vite dev server to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve artifact files at /files/<run_id>/...
app.mount("/files", StaticFiles(directory=str(ARTIFACTS_ROOT), html=False), name="files")

# Routers
app.include_router(runs.router,      prefix="/api/runs",      tags=["runs"])
app.include_router(metrics.router,   prefix="/api/runs",      tags=["metrics"])
app.include_router(artifacts.router, prefix="/api/runs",      tags=["artifacts"])
app.include_router(datasets.router,  prefix="/api/datasets",  tags=["datasets"])
app.include_router(compare.router,   prefix="/api/compare",   tags=["compare"])
app.include_router(stream.router,      prefix="/api/stream",    tags=["stream"])
app.include_router(generation.router,  prefix="/api/runs",      tags=["generation"])


@app.on_event("startup")
def on_startup():
    init_db()
    ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)


@app.get("/api/health")
def health():
    return {"status": "ok"}
