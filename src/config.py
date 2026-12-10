"""Centralized configuration, runtime guards, and reproducibility helpers."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

# Reproducibility
SEED: int = 42

# Fixed alphabetical class mapping across all 5 roles
CLASS_TO_IDX: dict[str, int] = {
    "glioma": 0,
    "meningioma": 1,
    "notumor": 2,
    "pituitary": 3,
}
IDX_TO_CLASS: dict[int, str] = {v: k for k, v in CLASS_TO_IDX.items()}
NUM_CLASSES: int = len(CLASS_TO_IDX)

# Dataset & DataLoader settings (calibrated to Google Colab T4 with 2 vCPUs)
KAGGLE_DATASET_HANDLE: str = "masoudnickparvar/brain-tumor-mri-dataset"
IMG_SIZE: int = 224
BATCH_SIZE: int = 32
NUM_WORKERS: int = 2
VAL_RATIO: float = 0.2
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Optimization & training hyperparameters
NN_LR: float = 1e-3
CNN_LR: float = 1e-3
TRANSFER_STAGE1_LR: float = 1e-3
TRANSFER_STAGE2_LR: float = 1e-4
WEIGHT_DECAY: float = 1e-4
EARLY_STOPPING_PATIENCE: int = 5
LR_SCHEDULER_PATIENCE: int = 2

DEFAULT_EPOCHS: int = 20
TRANSFER_STAGE1_EPOCHS: int = 5
TRANSFER_STAGE2_EPOCHS: int = 15
SMOKE_TEST_EPOCHS: int = 1
SMOKE_TEST_MAX_BATCHES: int = 2

# Persistence & control flags
DRIVE_ARTIFACT_DIR: Path = Path(
    "/content/drive/MyDrive/brain-mri-classification/artifacts"
)
SMOKE_TEST: bool = False
FORCE_RETRAIN: bool = False


def assert_colab_runtime() -> None:
    """Abort execution if not running inside Google Colab."""
    if "google.colab" not in sys.modules:
        raise RuntimeError(
            "Execution aborted: Dataset download and full training are restricted "
            "to Google Colab to protect local internet bandwidth."
        )


def set_seed(seed: int = SEED) -> None:
    """Apply deterministic seeds across Python, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
