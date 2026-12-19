"""Model loading, thread-safe EmotionCNN inference, and Grad-CAM service."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Ensure repository root is importable when running uvicorn from backend/
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.gradcam import GradCAM, build_gradcam_visuals, rgb_to_data_uri
from ml.model import EmotionCNN, count_parameters, get_architecture_summary
from ml.preprocessing import DEFAULT_MEAN, DEFAULT_STD, preprocess_face_array
from ml.utils import (
    BEST_MODEL_PATH,
    EMOTION_CLASSES,
    MODEL_METADATA_PATH,
    get_device,
    load_json,
)

from app.face_detector import FaceDetector, draw_annotated_boxes
from app.image_validator import ValidatedImage

RESPONSIBLE_USE_DISCLAIMER = (
    "This system predicts visual facial expression categories from FER2013 image patterns only. "
    "Predictions do not represent a person's true internal feelings, personality, intentions, "
    "or mental health, and the system does not identify individuals."
)

GRADCAM_EXPLANATION_NOTE = (
    "Grad-CAM heatmaps highlight spatial regions (warmer colors = higher influence) that drove "
    "the CNN's predicted score. These patterns illustrate model attention only and do not prove "
    "that a particular expression or emotion is genuinely present."
)

CLASS_GUIDE_DATA: list[dict[str, Any]] = [
    {
        "index": 0,
        "label": "Angry",
        "description": "Visual facial pattern often associated with furrowed brows, narrowed eyes, and tightened lips or jaw.",
        "visual_cues": ["Lowered inner eyebrows", "Tense eyelids or glare", "Compressed or squared open mouth"],
        "disclaimer": "Visual cue category only — may overlap with concentration or squinting.",
    },
    {
        "index": 1,
        "label": "Disgust",
        "description": "Visual pattern typically marked by a wrinkled nose bridge and raised upper lip. Underrepresented in FER2013.",
        "visual_cues": ["Wrinkled nose bridge", "Raised upper lip", "Narrowed lower eyelids"],
        "disclaimer": "FER2013 has significantly fewer Disgust samples; false negatives/positives are more common.",
    },
    {
        "index": 2,
        "label": "Fear",
        "description": "Visual pattern featuring raised, drawn-together brows, widened upper eyelids, and a horizontally stretched mouth.",
        "visual_cues": ["Raised and pulled-together eyebrows", "Exposed upper eye whites", "Tense open or stretched lips"],
        "disclaimer": "Frequently confused with Surprise and Sad in low-resolution 48×48 images.",
    },
    {
        "index": 3,
        "label": "Happy",
        "description": "Visual pattern characterized by upturned mouth corners, raised cheeks, and crinkled outer eye corners.",
        "visual_cues": ["Upturned lip corners (smile)", "Elevated cheeks", "Crow's-feet wrinkles near eyes"],
        "disclaimer": "Largest class in FER2013; smiles can be posed, polite, or conversational.",
    },
    {
        "index": 4,
        "label": "Sad",
        "description": "Visual pattern often linked to drooping mouth corners, raised inner brows, and lowered gaze or eyelids.",
        "visual_cues": ["Raised inner corners of eyebrows", "Downturned mouth corners", "Slightly heavy eyelids"],
        "disclaimer": "Frequently overlaps visually with Neutral or fatigued expressions.",
    },
    {
        "index": 5,
        "label": "Surprise",
        "description": "Visual pattern marked by arched eyebrows, widened eyes, and a dropped jaw or rounded open mouth.",
        "visual_cues": ["High arched eyebrows", "Widened eyes", "Dropped jaw / oval open mouth"],
        "disclaimer": "Shares raised-brow and open-mouth cues with Fear and excited speaking.",
    },
    {
        "index": 6,
        "label": "Neutral",
        "description": "Relaxed resting facial posture with minimal brow, eye, or mouth tension compared to other categories.",
        "visual_cues": ["Level relaxed eyebrows", "Natural eye aperture", "Relaxed closed lips"],
        "disclaimer": "Default visual baseline — does not indicate absence of emotion or disengagement.",
    },
]


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested while the CNN checkpoint is not loaded."""


class NoFaceDetectedError(ValueError):
    """Raised when no detectable frontal face is found in the uploaded image."""


def _resolve_model_path() -> Path:
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_absolute():
            return p
        # Support paths relative to either repo root (backend/models/...) or backend/ (models/...)
        repo_candidate = (PROJECT_ROOT / p).resolve()
        if repo_candidate.exists():
            return repo_candidate
        return (Path(__file__).resolve().parent.parent / p).resolve()
    return BEST_MODEL_PATH


def _resolve_device() -> torch.device:
    force_cpu = os.getenv("FORCE_CPU", "").strip().lower() in ("1", "true", "yes")
    if force_cpu:
        return torch.device("cpu")
    return get_device()


class EmotionModelService:
    """Manages lifecycle, inference, Grad-CAM explanations, and metadata for EmotionCNN."""

    def __init__(self) -> None:
        self.device: torch.device = _resolve_device()
        self.model: EmotionCNN | None = None
        self.face_detector: FaceDetector | None = None
        self.metadata: dict[str, Any] = {}
        self.norm_mean: float = DEFAULT_MEAN
        self.norm_std: float = DEFAULT_STD
        self.classes: list[str] = list(EMOTION_CLASSES)
        self.load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.face_detector is not None

    def load(self) -> None:
        """Load the trained CNN checkpoint, metadata JSON, and OpenCV face detector."""
        self.load_error = None
        self.device = _resolve_device()
        model_path = _resolve_model_path()
        try:
            self.face_detector = FaceDetector()
        except Exception as exc:
            self.load_error = f"Face detector initialization failed: {exc}"
            self.face_detector = None
            return

        if not model_path.exists():
            self.load_error = f"Trained model checkpoint not found at '{model_path}'."
            self.model = None
            return

        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            num_classes = int(checkpoint.get("num_classes", len(EMOTION_CLASSES)))
            in_channels = int(checkpoint.get("in_channels", 1))
            model = EmotionCNN(num_classes=num_classes, in_channels=in_channels).to(self.device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

            self.model = model
            self.norm_mean = float(checkpoint.get("norm_mean", DEFAULT_MEAN))
            self.norm_std = float(checkpoint.get("norm_std", DEFAULT_STD))
            self.classes = list(checkpoint.get("classes", EMOTION_CLASSES))

            if MODEL_METADATA_PATH.exists():
                self.metadata = load_json(MODEL_METADATA_PATH)
            else:
                self.metadata = {
                    "model_name": checkpoint.get("architecture", EmotionCNN.ARCHITECTURE_NAME),
                    "framework": f"PyTorch {torch.__version__}",
                    "classes": self.classes,
                    "input_shape": [in_channels, 48, 48],
                    "parameters": checkpoint.get("parameters", count_parameters(model)),
                    "architecture_summary": get_architecture_summary(),
                    "normalization": {"mean": self.norm_mean, "std": self.norm_std},
                    "training_config": {},
                    "best_validation": {
                        "epoch": checkpoint.get("epoch", 0),
                        "val_accuracy": checkpoint.get("best_val_acc", 0.0),
                        "val_loss": checkpoint.get("best_val_loss", 0.0),
                    },
                    "test_metrics": None,
                    "dataset_summary": None,
                }
        except Exception as exc:
            self.load_error = f"Failed to load model checkpoint: {exc}"
            self.model = None

    def get_model_info(self) -> dict[str, Any]:
        if not self.is_loaded or self.model is None:
            raise ModelNotReadyError(self.load_error or "Model is not loaded.")

        return {
            "model_name": self.metadata.get("model_name", EmotionCNN.ARCHITECTURE_NAME),
            "framework": self.metadata.get("framework", f"PyTorch {torch.__version__}"),
            "classes": self.classes,
            "input_shape": self.metadata.get("input_shape", [1, 48, 48]),
            "parameters": self.metadata.get("parameters", count_parameters(self.model)),
            "architecture_summary": self.metadata.get("architecture_summary", get_architecture_summary()),
            "normalization": {"mean": round(self.norm_mean, 6), "std": round(self.norm_std, 6)},
            "training_config": self.metadata.get("training_config", {}),
            "best_validation": self.metadata.get("best_validation", {}),
            "test_metrics": self.metadata.get("test_metrics"),
            "dataset_summary": self.metadata.get("dataset_summary"),
            "artifact": self.metadata.get("artifact"),
            "device": str(self.device),
            "responsible_use_notice": RESPONSIBLE_USE_DISCLAIMER,
        }

    def predict(
        self,
        validated: ValidatedImage,
        filename: str,
        include_gradcam: bool = True,
    ) -> dict[str, Any]:
        """Detect faces, run EmotionCNN + optional Grad-CAM on each face, and build API response."""
        if not self.is_loaded or self.model is None or self.face_detector is None:
            raise ModelNotReadyError(self.load_error or "Model is not loaded.")

        start = time.perf_counter()
        detected = self.face_detector.detect_faces(validated.gray)
        if not detected:
            raise NoFaceDetectedError(
                "No detectable frontal face was found in the image. "
                "Please upload a clear, well-lit image containing at least one visible face."
            )

        face_results: list[dict[str, Any]] = []
        annotations: list[tuple[int, int, int, int, str, float]] = []

        with self._lock:
            cam = GradCAM(self.model, self.model.gradcam_target_layer) if include_gradcam else None
            try:
                for face_id, face in enumerate(detected, start=1):
                    tensor, gray_48 = preprocess_face_array(
                        face.crop_gray,
                        mean=self.norm_mean,
                        std=self.norm_std,
                    )
                    tensor = tensor.to(self.device)

                    gradcam_payload = None
                    if cam is not None:
                        heatmap, pred_idx, logits = cam.generate(tensor)
                        orig_rgb, heat_rgb, overlay_rgb = build_gradcam_visuals(
                            gray_48, heatmap, output_size=192, alpha=0.45
                        )
                        gradcam_payload = {
                            "original_crop": rgb_to_data_uri(orig_rgb),
                            "heatmap": rgb_to_data_uri(heat_rgb),
                            "overlay": rgb_to_data_uri(overlay_rgb),
                            "explanation_note": GRADCAM_EXPLANATION_NOTE,
                        }
                    else:
                        with torch.no_grad():
                            logits = self.model(tensor)
                            pred_idx = int(torch.argmax(logits, dim=1).item())

                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                    top_idxs = np.argsort(probs)[::-1][:3]
                    pred_label = self.classes[pred_idx]
                    pred_conf = float(probs[pred_idx])

                    face_results.append(
                        {
                            "face_id": face_id,
                            "bbox": {
                                "x": face.x,
                                "y": face.y,
                                "width": face.width,
                                "height": face.height,
                            },
                            "predicted_expression": pred_label,
                            "confidence": round(pred_conf, 4),
                            "top_three": [
                                {"label": self.classes[int(i)], "confidence": round(float(probs[i]), 4)}
                                for i in top_idxs
                            ],
                            "all_probabilities": {
                                self.classes[i]: round(float(probs[i]), 4)
                                for i in range(len(self.classes))
                            },
                            "gradcam": gradcam_payload,
                        }
                    )
                    annotations.append((face.x, face.y, face.width, face.height, pred_label, pred_conf))
            finally:
                if cam is not None:
                    cam.remove_hooks()

        annotated_rgb = draw_annotated_boxes(validated.rgb, annotations)
        annotated_uri = rgb_to_data_uri(annotated_rgb)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return {
            "status": "success",
            "filename": filename,
            "image_width": validated.width,
            "image_height": validated.height,
            "num_faces_detected": len(face_results),
            "faces": face_results,
            "quality_warnings": validated.quality_warnings,
            "annotated_image": annotated_uri,
            "processing_time_ms": elapsed_ms,
            "disclaimer": RESPONSIBLE_USE_DISCLAIMER,
        }


# Singleton service instance used by FastAPI routes
model_service = EmotionModelService()
