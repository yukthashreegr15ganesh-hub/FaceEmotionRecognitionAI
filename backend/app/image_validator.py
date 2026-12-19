"""Image upload validation and basic image quality diagnostics."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_MIME_TYPES: set[str] = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}
ALLOWED_FORMATS: set[str] = {"JPEG", "PNG", "WEBP", "BMP"}
MIN_IMAGE_DIM: int = 32
MAX_IMAGE_DIM: int = 6000


class ImageValidationError(Exception):
    """Raised when an uploaded image fails type, size, or integrity validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class ValidatedImage:
    rgb: np.ndarray
    gray: np.ndarray
    width: int
    height: int
    format_name: str
    quality_warnings: list[str]


def _compute_quality_warnings(gray: np.ndarray, width: int, height: int) -> list[str]:
    warnings: list[str] = []
    if width < 120 or height < 120:
        warnings.append("Low resolution image detected; prediction accuracy may be reduced.")

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < 35.0:
        warnings.append("Image appears blurry or low-detail; clearer frontal images yield more reliable results.")

    mean_brightness = float(gray.mean())
    if mean_brightness < 35.0:
        warnings.append("Image appears very dark; lighting may affect expression classification.")
    elif mean_brightness > 225.0:
        warnings.append("Image appears overexposed; lighting may affect expression classification.")

    contrast = float(gray.std())
    if contrast < 18.0:
        warnings.append("Low image contrast detected; facial features may be less distinguishable.")

    return warnings


def validate_and_decode_image(
    raw_bytes: bytes,
    content_type: str | None,
    max_size_mb: float = 5.0,
) -> ValidatedImage:
    """Validate upload size, format, dimensions, and decode safely into RGB & Grayscale arrays."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.", status_code=400)

    max_bytes = int(max_size_mb * 1024 * 1024)
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            f"File exceeds maximum allowed size of {max_size_mb:.1f} MB.",
            status_code=413,
        )

    if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
        # Allow application/octet-stream to fall through to magic-byte inspection
        if content_type.lower() != "application/octet-stream":
            raise ImageValidationError(
                f"Unsupported content type '{content_type}'. Upload a JPEG, PNG, WebP, or BMP image.",
                status_code=400,
            )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    f"Unsupported or unrecognized image format '{fmt or 'unknown'}'. Use JPEG, PNG, WebP, or BMP.",
                    status_code=400,
                )
            img.load()
            rgb_pil = img.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("Uploaded file is not a valid or readable image.", status_code=400) from exc

    width, height = rgb_pil.size
    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        raise ImageValidationError(
            f"Image dimensions ({width}×{height}) are too small. Minimum size is {MIN_IMAGE_DIM}×{MIN_IMAGE_DIM} px.",
            status_code=400,
        )
    if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
        raise ImageValidationError(
            f"Image dimensions ({width}×{height}) exceed the maximum limit of {MAX_IMAGE_DIM}×{MAX_IMAGE_DIM} px.",
            status_code=400,
        )

    rgb = np.array(rgb_pil, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    warnings = _compute_quality_warnings(gray, width, height)

    return ValidatedImage(
        rgb=rgb,
        gray=gray,
        width=width,
        height=height,
        format_name=fmt,
        quality_warnings=warnings,
    )
