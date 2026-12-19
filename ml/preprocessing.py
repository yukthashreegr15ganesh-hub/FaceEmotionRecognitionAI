"""Image preprocessing and training-only augmentation transforms for FER2013."""

from __future__ import annotations

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from ml.utils import IMAGE_SIZE

# Fallback defaults; overwritten at train time with exact training-split mean/std
DEFAULT_MEAN: float = 0.5077
DEFAULT_STD: float = 0.2550


def ensure_grayscale_pil(image: Image.Image | np.ndarray) -> Image.Image:
    """Convert a PIL image or NumPy array to a single-channel 48x48 grayscale PIL Image."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 3 and arr.shape[2] == 3:
            pil = Image.fromarray(arr.astype(np.uint8)).convert("L")
        elif arr.ndim == 3 and arr.shape[2] == 4:
            pil = Image.fromarray(arr.astype(np.uint8)).convert("RGBA").convert("L")
        elif arr.ndim == 3 and arr.shape[2] == 1:
            pil = Image.fromarray(arr[:, :, 0].astype(np.uint8), mode="L")
        else:
            pil = Image.fromarray(arr.astype(np.uint8), mode="L")
    else:
        pil = image.convert("L")

    if pil.size != (IMAGE_SIZE, IMAGE_SIZE):
        pil = pil.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BILINEAR)
    return pil


def get_train_transforms(mean: float = DEFAULT_MEAN, std: float = DEFAULT_STD) -> transforms.Compose:
    """Training-only augmentation pipeline.

    Applies small rotations, horizontal flips, small translations/scaling,
    mild brightness/contrast jitter, and light random erasing to improve generalization.
    """
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=12,
                translate=(0.08, 0.08),
                scale=(0.92, 1.08),
            ),
            transforms.ColorJitter(brightness=0.18, contrast=0.18),
            transforms.ToTensor(),
            transforms.Normalize(mean=[mean], std=[std]),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), value=0.0),
        ]
    )


def get_eval_transforms(mean: float = DEFAULT_MEAN, std: float = DEFAULT_STD) -> transforms.Compose:
    """Deterministic validation/test/inference pipeline (no random augmentation)."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[mean], std=[std]),
        ]
    )


def preprocess_face_array(
    face_gray_or_bgr: np.ndarray,
    mean: float = DEFAULT_MEAN,
    std: float = DEFAULT_STD,
) -> tuple[torch.Tensor, np.ndarray]:
    """Preprocess a cropped face image for CNN inference and Grad-CAM overlay.

    Returns:
        tensor: Normalized float tensor of shape ``(1, 1, 48, 48)``.
        resized_gray: Unnormalized uint8 grayscale array of shape ``(48, 48)``.
    """
    pil = ensure_grayscale_pil(face_gray_or_bgr)
    resized_gray = np.array(pil, dtype=np.uint8)
    tensor = get_eval_transforms(mean=mean, std=std)(pil).unsqueeze(0)
    return tensor, resized_gray
