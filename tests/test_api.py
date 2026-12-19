"""Backend API tests covering health, model info, classes, validation, no-face, and multi-face prediction."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app
from app.model_service import model_service


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_blank_image_bytes(w: int = 200, h: int = 200) -> bytes:
    arr = np.full((h, w, 3), 240, dtype=np.uint8)
    return _pil_to_png_bytes(Image.fromarray(arr))


def _load_fer_sample_tile(indices: list[int], canvas_size: int = 240) -> bytes:
    """Create a clean test image embedding one or more real FER2013 test faces."""
    npz = np.load(ROOT / "dataset" / "processed" / "test.npz")
    images = npz["images"]

    if len(indices) == 1:
        face = cv2.resize(images[indices[0]], (canvas_size, canvas_size), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
        return _pil_to_png_bytes(Image.fromarray(rgb))

    # Place multiple faces side-by-side with margin so Haar cascade can detect each
    pad = 40
    tile = 160
    w = pad + len(indices) * (tile + pad)
    h = tile + 2 * pad
    canvas = np.full((h, w), 220, dtype=np.uint8)
    for k, idx in enumerate(indices):
        resized = cv2.resize(images[idx], (tile, tile), interpolation=cv2.INTER_CUBIC)
        x0 = pad + k * (tile + pad)
        canvas[pad : pad + tile, x0 : x0 + tile] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    return _pil_to_png_bytes(Image.fromarray(rgb))


def _find_detectable_face_indices(count: int = 2) -> list[int]:
    """Locate real FER2013 test images that the OpenCV Haar detector detects cleanly."""
    npz = np.load(ROOT / "dataset" / "processed" / "test.npz")
    images = npz["images"]
    detector = model_service.face_detector
    assert detector is not None

    found: list[int] = []
    for i in range(min(300, len(images))):
        tile = cv2.resize(images[i], (180, 180), interpolation=cv2.INTER_CUBIC)
        canvas = np.full((240, 240), 220, dtype=np.uint8)
        canvas[30:210, 30:210] = tile
        faces = detector.detect_faces(canvas)
        if len(faces) == 1:
            found.append(i)
            if len(found) >= count:
                break
    return found


def test_health_and_model_loaded() -> None:
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["device"] in ("cpu", "cuda")


def test_classes_endpoint() -> None:
    with TestClient(app) as client:
        res = client.get("/api/v1/classes")
        assert res.status_code == 200
        body = res.json()
        assert body["num_classes"] == 7
        labels = [c["label"] for c in body["classes"]]
        assert labels == ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def test_model_info_endpoint() -> None:
    with TestClient(app) as client:
        res = client.get("/api/v1/model-info")
        assert res.status_code == 200
        body = res.json()
        assert body["input_shape"] == [1, 48, 48]
        assert body["parameters"]["trainable_parameters"] > 1_000_000
        assert body["test_metrics"] is not None
        assert 0.0 < body["test_metrics"]["test_accuracy"] <= 1.0


def test_predict_rejects_invalid_file() -> None:
    with TestClient(app) as client:
        res = client.post(
            "/api/v1/predict",
            files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
        )
        assert res.status_code == 400

        # Spoofed MIME type with corrupted bytes
        res2 = client.post(
            "/api/v1/predict",
            files={"file": ("fake.png", b"not real png bytes", "image/png")},
        )
        assert res2.status_code == 400


def test_predict_no_face_returns_422() -> None:
    with TestClient(app) as client:
        blank = _make_blank_image_bytes()
        res = client.post(
            "/api/v1/predict",
            files={"file": ("blank.png", blank, "image/png")},
        )
        assert res.status_code == 422
        assert "No detectable frontal face" in res.json()["detail"]


def test_predict_single_face_with_gradcam() -> None:
    with TestClient(app) as client:
        idxs = _find_detectable_face_indices(1)
        assert len(idxs) == 1, "Expected at least one detectable FER2013 face"
        img_bytes = _load_fer_sample_tile(idxs, canvas_size=220)

        res = client.post(
            "/api/v1/predict?include_gradcam=true",
            files={"file": ("single_face.png", img_bytes, "image/png")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["num_faces_detected"] >= 1
        face = body["faces"][0]
        assert face["predicted_expression"] in ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
        assert 0.0 <= face["confidence"] <= 1.0
        assert len(face["top_three"]) == 3
        assert face["gradcam"] is not None
        assert face["gradcam"]["original_crop"].startswith("data:image/png;base64,")
        assert face["gradcam"]["heatmap"].startswith("data:image/png;base64,")
        assert face["gradcam"]["overlay"].startswith("data:image/png;base64,")


def test_predict_multiple_faces() -> None:
    with TestClient(app) as client:
        idxs = _find_detectable_face_indices(2)
        assert len(idxs) == 2
        img_bytes = _load_fer_sample_tile(idxs)

        res = client.post(
            "/api/v1/predict?include_gradcam=false",
            files={"file": ("group.png", img_bytes, "image/png")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["num_faces_detected"] >= 2
        assert len(body["faces"]) >= 2
        assert body["faces"][0]["gradcam"] is None
