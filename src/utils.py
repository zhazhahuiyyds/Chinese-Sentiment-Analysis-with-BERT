import logging
import os
import random
from typing import Optional

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def init_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# -------- Path helpers --------
def get_project_root() -> str:
    """Return absolute path to the project root (directory containing src/)."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def to_abs_path(path: str) -> str:
    """Resolve a path relative to project root if not already absolute."""
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(get_project_root(), path))


def ensure_file_exists(path: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required file not found: {path}")


def ensure_dataset_splits_exist(dataset_dir: str) -> None:
    for name in ("train.csv", "dev.csv", "test.csv"):
        ensure_file_exists(os.path.join(dataset_dir, name))


def get_logs_dir() -> str:
    root = get_project_root()
    logs = os.path.join(root, "outputs", "web_logs")
    ensure_dir(logs)
    return logs

