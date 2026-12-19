"""PyTorch Dataset and DataLoader utilities for preprocessed FER2013 splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from ml.preprocessing import get_eval_transforms, get_train_transforms
from ml.utils import DATASET_PROCESSED_DIR


class FER2013Dataset(Dataset):
    """In-memory PyTorch Dataset wrapping preprocessed 48x48 uint8 FER2013 arrays."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: Any = None,
    ) -> None:
        if len(images) != len(labels):
            raise ValueError(f"Mismatched images ({len(images)}) and labels ({len(labels)}) counts")
        self.images = images.astype(np.uint8)
        self.labels = labels.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = Image.fromarray(self.images[idx], mode="L")
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = torch.from_numpy(self.images[idx]).float().unsqueeze(0) / 255.0
        return tensor, int(self.labels[idx])


def load_processed_split(split: str, processed_dir: Path = DATASET_PROCESSED_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Load a processed split ('train', 'val', or 'test') from ``.npz``."""
    npz_path = processed_dir / f"{split}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Processed split not found at {npz_path}. Run `python -m ml.prepare_dataset` first."
        )
    data = np.load(npz_path)
    return data["images"], data["labels"]


def create_dataloaders(
    batch_size: int = 64,
    num_workers: int = 0,
    mean: float = 0.5077,
    std: float = 0.2550,
    processed_dir: Path = DATASET_PROCESSED_DIR,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train (augmented), validation (clean), and test (clean) DataLoaders."""
    train_images, train_labels = load_processed_split("train", processed_dir)
    val_images, val_labels = load_processed_split("val", processed_dir)
    test_images, test_labels = load_processed_split("test", processed_dir)

    train_ds = FER2013Dataset(train_images, train_labels, transform=get_train_transforms(mean, std))
    val_ds = FER2013Dataset(val_images, val_labels, transform=get_eval_transforms(mean, std))
    test_ds = FER2013Dataset(test_images, test_labels, transform=get_eval_transforms(mean, std))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
