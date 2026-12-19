"""Grad-CAM visual explanation helper for EmotionCNN."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Compute class-discriminative Grad-CAM heatmaps for a target convolutional layer.

    Note: Grad-CAM highlights spatial regions that most influenced the model's logit
    for a given class. These attention patterns are *not* proof that a particular
    expression or internal emotion is genuinely present.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            self._activations = out.detach()

        def backward_hook(
            _module: nn.Module,
            _grad_in: tuple[torch.Tensor | None, ...],
            grad_out: tuple[torch.Tensor | None, ...],
        ) -> None:
            if grad_out[0] is not None:
                self._gradients = grad_out[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, torch.Tensor]:
        """Generate a normalized Grad-CAM heatmap in [0, 1].

        Args:
            input_tensor: Shape ``(1, 1, H, W)`` on the same device as ``model``.
            target_class: Class index to explain. Uses argmax prediction if ``None``.

        Returns:
            heatmap: Float32 array of shape ``(H, W)`` in ``[0, 1]``.
            class_idx: Explained class index.
            logits: Raw model logits ``(1, num_classes)``.
        """
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(x)

        if target_class is None:
            class_idx = int(torch.argmax(logits, dim=1).item())
        else:
            class_idx = int(target_class)

        score = logits[0, class_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global average pooling over spatial dimensions -> channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        target_size = (input_tensor.shape[2], input_tensor.shape[3])
        cam = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), class_idx, logits.detach()


def build_gradcam_visuals(
    gray_48: np.ndarray,
    heatmap_01: np.ndarray,
    output_size: int = 192,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create crisp upscaled RGB images for original face, heatmap, and overlay."""
    orig_resized = cv2.resize(gray_48, (output_size, output_size), interpolation=cv2.INTER_CUBIC)
    orig_rgb = cv2.cvtColor(orig_resized, cv2.COLOR_GRAY2RGB)

    heat_resized = cv2.resize(heatmap_01, (output_size, output_size), interpolation=cv2.INTER_CUBIC)
    heat_u8 = np.clip(heat_resized * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    overlay_rgb = cv2.addWeighted(orig_rgb, 1.0 - alpha, heat_rgb, alpha, 0)
    return orig_rgb, heat_rgb, overlay_rgb


def rgb_to_data_uri(rgb: np.ndarray) -> str:
    """Encode an RGB uint8 NumPy array as a base64 PNG data URI."""
    pil = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
