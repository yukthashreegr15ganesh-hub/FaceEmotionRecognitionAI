"""Shared constants, seeding, device detection, and artifact helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Canonical FER2013 label mapping (ICML 2013 Challenges in Representation Learning)
EMOTION_CLASSES: list[str] = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(EMOTION_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(EMOTION_CLASSES)}

IMAGE_SIZE: int = 48
NUM_CLASSES: int = len(EMOTION_CLASSES)

# Project paths (resolved relative to repository root)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_RAW_DIR: Path = PROJECT_ROOT / "dataset" / "raw"
DATASET_PROCESSED_DIR: Path = PROJECT_ROOT / "dataset" / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "model_metrics"
BACKEND_MODELS_DIR: Path = PROJECT_ROOT / "backend" / "models"
BEST_MODEL_PATH: Path = BACKEND_MODELS_DIR / "best_emotion_cnn.pth"
MODEL_METADATA_PATH: Path = METRICS_DIR / "model_metadata.json"


def set_seed(seed: int = 42) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Detect CUDA GPU if available; otherwise fall back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_info() -> dict[str, Any]:
    """Return human-readable compute device metadata."""
    cuda_avail = torch.cuda.is_available()
    info: dict[str, Any] = {
        "device": "cuda" if cuda_avail else "cpu",
        "cuda_available": cuda_avail,
        "torch_version": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if cuda_avail else "CPU",
    }
    if cuda_avail:
        props = torch.cuda.get_device_properties(0)
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def ensure_dirs() -> None:
    """Ensure all standard output directories exist."""
    for d in (
        DATASET_RAW_DIR,
        DATASET_PROCESSED_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        BACKEND_MODELS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save a dictionary as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_class_weights(labels: np.ndarray, num_classes: int = NUM_CLASSES, damp_power: float = 0.5) -> np.ndarray:
    """Compute tempered inverse-frequency class weights to address imbalance.

    Using ``damp_power=0.5`` (square-root dampening) lifts severely underrepresented
    classes such as Disgust without destabilizing overall calibration.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw_weights = (counts.sum() / (num_classes * counts)) ** damp_power
    # Normalize so mean weight is 1.0
    normalized = raw_weights / raw_weights.mean()
    return normalized.astype(np.float32)
