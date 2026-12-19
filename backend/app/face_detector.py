"""Open-source face detection using OpenCV Haar Cascades (offline-ready, no identity recognition)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectedFace:
    x: int
    y: int
    width: int
    height: int
    crop_gray: np.ndarray


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class FaceDetector:
    """Detect human faces solely for cropping expressions; performs zero identity analysis."""

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        alt_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
        self.primary = cv2.CascadeClassifier(cascade_path)
        self.secondary = cv2.CascadeClassifier(alt_cascade_path)
        if self.primary.empty():
            raise RuntimeError(f"Failed to load OpenCV Haar cascade from {cascade_path}")

    def detect_faces(
        self,
        gray: np.ndarray,
        padding_ratio: float = 0.08,
        min_face_size: int = 32,
        max_faces: int = 10,
    ) -> list[DetectedFace]:
        """Detect and crop up to ``max_faces`` frontal faces sorted left-to-right."""
        h, w = gray.shape[:2]
        # Contrast enhancement improves detection on dimly lit uploads
        equalized = cv2.equalizeHist(gray)

        # Adaptive minimum size keeps small real faces while rejecting tiny noise
        adaptive_min = max(min_face_size, min(h, w) // 16)
        boxes = self.primary.detectMultiScale(
            equalized,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(adaptive_min, adaptive_min),
        )

        # Gentle fallback detector for slightly tilted/softly lit faces
        if len(boxes) == 0 and not self.secondary.empty():
            boxes = self.secondary.detectMultiScale(
                equalized,
                scaleFactor=1.08,
                minNeighbors=4,
                minSize=(adaptive_min, adaptive_min),
            )

        if len(boxes) == 0:
            return []

        raw_boxes = [tuple(int(v) for v in b) for b in boxes]
        # Sort largest first for overlap suppression
        raw_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        kept: list[tuple[int, int, int, int]] = []
        for box in raw_boxes:
            if all(_iou(box, k) < 0.35 for k in kept):
                kept.append(box)
            if len(kept) >= max_faces:
                break

        # Present faces in intuitive left-to-right order
        kept.sort(key=lambda b: b[0])

        faces: list[DetectedFace] = []
        for (x, y, bw, bh) in kept:
            pad_x = int(bw * padding_ratio)
            pad_y = int(bh * padding_ratio)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + bw + pad_x)
            y2 = min(h, y + bh + pad_y)
            crop = gray[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            faces.append(DetectedFace(x=x1, y=y1, width=x2 - x1, height=y2 - y1, crop_gray=crop))
        return faces


def draw_annotated_boxes(
    rgb: np.ndarray,
    annotations: list[tuple[int, int, int, int, str, float]],
    max_side: int = 960,
) -> np.ndarray:
    """Draw clean teal/blue bounding boxes and expression labels on a copy of the RGB image."""
    canvas = rgb.copy()
    h, w = canvas.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        canvas = cv2.resize(canvas, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    thickness = max(2, int(round(max(canvas.shape[:2]) / 320)))
    font_scale = max(0.45, min(0.85, max(canvas.shape[:2]) / 1000))

    for idx, (x, y, bw, bh, label, conf) in enumerate(annotations, start=1):
        sx, sy, sw, sh = int(x * scale), int(y * scale), int(bw * scale), int(bh * scale)
        color = (13, 148, 136) if idx == 1 else (2, 132, 199)  # Teal / Sky Blue in RGB
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), color, thickness)

        text = f"#{idx} {label} {conf*100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty1 = max(0, sy - th - baseline - 8)
        ty2 = ty1 + th + baseline + 8
        tx2 = min(canvas.shape[1], sx + tw + 10)
        cv2.rectangle(canvas, (sx, ty1), (tx2, ty2), color, -1)
        cv2.putText(
            canvas,
            text,
            (sx + 5, ty2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas
