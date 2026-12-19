"""Standalone CLI inference utility for single facial expression images with optional Grad-CAM.

Usage:
    python -m ml.predict path/to/image.jpg --gradcam-out gradcam.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from ml.gradcam import GradCAM, build_gradcam_visuals
from ml.model import EmotionCNN
from ml.preprocessing import preprocess_face_array
from ml.utils import BEST_MODEL_PATH, EMOTION_CLASSES, get_device


def load_model(checkpoint_path: Path = BEST_MODEL_PATH, device: torch.device | None = None) -> tuple[EmotionCNN, dict[str, Any]]:
    dev = device or get_device()
    checkpoint = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    model = EmotionCNN(num_classes=len(EMOTION_CLASSES), in_channels=1).to(dev)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def predict_face(
    model: EmotionCNN,
    face_array: np.ndarray,
    norm_mean: float,
    norm_std: float,
    device: torch.device,
    include_gradcam: bool = True,
) -> dict[str, Any]:
    """Run EmotionCNN inference (and optional Grad-CAM) on a single cropped face array."""
    tensor, gray_48 = preprocess_face_array(face_array, mean=norm_mean, std=norm_std)
    tensor = tensor.to(device)

    heatmap: np.ndarray | None = None
    if include_gradcam:
        cam = GradCAM(model, model.gradcam_target_layer)
        try:
            heatmap, pred_idx, logits = cam.generate(tensor)
        finally:
            cam.remove_hooks()
    else:
        with torch.no_grad():
            logits = model(tensor)
            pred_idx = int(torch.argmax(logits, dim=1).item())

    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    top_indices = np.argsort(probs)[::-1][:3]
    top_three = [
        {"label": EMOTION_CLASSES[int(i)], "confidence": round(float(probs[i]), 4)}
        for i in top_indices
    ]

    result: dict[str, Any] = {
        "predicted_expression": EMOTION_CLASSES[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "top_three": top_three,
        "all_probabilities": {EMOTION_CLASSES[i]: round(float(probs[i]), 4) for i in range(len(EMOTION_CLASSES))},
    }
    if heatmap is not None:
        result["gray_48"] = gray_48
        result["heatmap"] = heatmap
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict facial expression from a cropped face image")
    parser.add_argument("image_path", type=Path, help="Path to face image")
    parser.add_argument("--checkpoint", type=Path, default=BEST_MODEL_PATH, help="Model checkpoint path")
    parser.add_argument("--gradcam-out", type=Path, default=None, help="Optional output path for Grad-CAM overlay PNG")
    args = parser.parse_args()

    device = get_device()
    model, ckpt = load_model(args.checkpoint, device=device)
    img = np.array(Image.open(args.image_path).convert("RGB"))
    res = predict_face(
        model,
        img,
        norm_mean=float(ckpt.get("norm_mean", 0.5077)),
        norm_std=float(ckpt.get("norm_std", 0.2550)),
        device=device,
        include_gradcam=args.gradcam_out is not None,
    )
    print(f"Predicted: {res['predicted_expression']} ({res['confidence']*100:.2f}%)")
    print("Top 3:")
    for item in res["top_three"]:
        print(f"  - {item['label']}: {item['confidence']*100:.2f}%")

    if args.gradcam_out is not None and "heatmap" in res:
        _, _, overlay = build_gradcam_visuals(res["gray_48"], res["heatmap"])
        Image.fromarray(overlay).save(args.gradcam_out)
        print(f"Saved Grad-CAM overlay to {args.gradcam_out}")


if __name__ == "__main__":
    main()
