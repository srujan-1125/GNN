"""
common/config.py
Laptop-level configuration, loaded from configs/laptop.json (the only per-laptop config file).

The protocol itself (splits, blocks, training, methods, statistics) is identical on every laptop and
lives in common/data.py and common/methods.py. Do not change it per laptop.
"""

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
LAPTOP_CONFIG_PATH = ROOT_DIR / "configs" / "laptop.json"

_cfg = json.loads(LAPTOP_CONFIG_PATH.read_text(encoding="utf-8"))

LAPTOP_ID: str = _cfg["laptop_id"]
MIN_CLASS_SIZE: int = int(_cfg.get("min_class_size", 20))
DATASET_LIST: list[dict] = _cfg["datasets"]
DATASETS: dict = {d["id"]: d for d in DATASET_LIST}
DATASET_ORDER: list[str] = [d["slug"] for d in DATASET_LIST]          # run order (small -> large)
IMAGE_DATASETS: list[str] = [d["slug"] for d in DATASET_LIST if d.get("feature_type", "image") == "image"]

PREPARED_DIR = ROOT_DIR / "prepared"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / LAPTOP_ID
PROGRESS_DIR = ROOT_DIR / "progress" / LAPTOP_ID
ANALYSIS_DIR = ROOT_DIR / "analysis_output"
for _d in (PREPARED_DIR, ARTIFACTS_DIR, PROGRESS_DIR, ANALYSIS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Display-only mirrors of the protocol (authoritative values: common/methods.py, common/data.py)
HYPERPARAMS = {"hidden_dim": 128, "lr_grid": [0.01, 0.005], "wd_grid": [5e-4, 5e-5], "dropout": 0.5,
               "max_epochs": 300, "patience": 50, "min_epochs": 100, "seeds": [42, 43, 44], "n_splits": 5, "default_k": 8}
BLOCK_SETTINGS = {
    "Block_A": "Natural imbalance (labeled = stratified 3/7 of train pool)",
    "Block_B": "Imbalance ratio {Natural, 5, 10, 20, 50, 100} at a fixed labeled budget",
    "Block_C": "Labeled fraction {5, 10, 20, 40, 60, 80}% of the train pool",
    "Block_D": "k-NN neighbours k in {3, 5, 8, 12, 20}",
}
