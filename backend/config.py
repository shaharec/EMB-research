from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_ROOT = DATA_DIR / "artifacts"
DATABASE_URL = f"sqlite:///{DATA_DIR}/experiments.db"
DATASETS_ROOT = BASE_DIR / "datasets"

MAX_BATCH_METRICS = 500
SSE_KEEPALIVE_SEC = 15

# Ensure data dirs exist at import time
DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
