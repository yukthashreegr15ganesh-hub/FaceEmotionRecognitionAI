"""Unit tests for custom CNN model, preprocessing, dataset stats, and Grad-CAM."""

from __future__ import annotations

import numpy as np
import torch

from ml.gradcam import GradCAM, build_gradcam_visuals
from ml.model import EmotionCNN, count_parameters
from ml.preprocessing import get_eval_transforms, get_train_transforms, preprocess_face_array
from ml.utils import EMOTION_CLASSES, NUM_CLASSES, compute_class_weights


def test_emotion_cnn_forward_shape_and_params() -> None:
    model = EmotionCNN(num_classes=NUM_CLASSES, in_channels=1)
    model.eval()
    x = torch.randn(4, 1, 48, 48)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (4, 7)
    params = count_parameters(model)
    assert params["total_parameters"] == params["trainable_parameters"]
    assert params["trainable_parameters"] > 1_000_000


def test_preprocessing_and_transforms() -> None:
    fake_rgb = np.random.randint(0, 255, size=(120, 90, 3), dtype=np.uint8)
    tensor, gray_48 = preprocess_face_array(fake_rgb, mean=0.5, std=0.25)
    assert tensor.shape == (1, 1, 48, 48)
    assert gray_48.shape == (48, 48)
    assert gray_48.dtype == np.uint8

    from PIL import Image

    pil = Image.fromarray(gray_48, mode="L")
    assert get_train_transforms(0.5, 0.25)(pil).shape == (1, 48, 48)
    assert get_eval_transforms(0.5, 0.25)(pil).shape == (1, 48, 48)


def test_gradcam_heatmap_range() -> None:
    model = EmotionCNN(num_classes=NUM_CLASSES, in_channels=1)
    model.eval()
    cam = GradCAM(model, model.gradcam_target_layer)
    try:
        inp = torch.randn(1, 1, 48, 48)
        heatmap, pred_idx, logits = cam.generate(inp)
    finally:
        cam.remove_hooks()

    assert heatmap.shape == (48, 48)
    assert 0 <= pred_idx < len(EMOTION_CLASSES)
    assert logits.shape == (1, 7)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0001

    gray = np.full((48, 48), 128, dtype=np.uint8)
    orig, heat, overlay = build_gradcam_visuals(gray, heatmap, output_size=128)
    assert orig.shape == (128, 128, 3)
    assert heat.shape == (128, 128, 3)
    assert overlay.shape == (128, 128, 3)


def test_class_weights_boost_minority() -> None:
    labels = np.array([0] * 100 + [1] * 10 + [2] * 100 + [3] * 100 + [4] * 100 + [5] * 100 + [6] * 100)
    weights = compute_class_weights(labels, damp_power=0.5)
    assert weights.shape == (7,)
    assert weights[1] > weights[0]
