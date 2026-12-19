"""Custom PyTorch Convolutional Neural Network for 48x48 grayscale facial expression classification."""

from __future__ import annotations

import torch
import torch.nn as nn

from ml.utils import NUM_CLASSES


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm, ReLU, optional MaxPool, and Dropout2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool: bool = True,
        dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EmotionCNN(nn.Module):
    """Compact 4-stage custom CNN tailored for FER2013 (1x48x48 grayscale input).

    Spatial progression:
      Input:  1  x 48 x 48
      Block1: 64 x 24 x 24 (MaxPool2d)
      Block2: 128 x 12 x 12 (MaxPool2d)
      Block3: 256 x  6 x  6 (MaxPool2d)
      Block4: 512 x  6 x  6 (no pool — preserves spatial resolution for Grad-CAM)
      Head:   AdaptiveAvgPool2d(1) -> FC(512->256) -> BN -> ReLU -> Dropout -> FC(256->7)
    """

    ARCHITECTURE_NAME = "EmotionCNN-v1 (4-Block Custom VGG-Style CNN)"

    def __init__(self, num_classes: int = NUM_CLASSES, in_channels: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        self.block1 = ConvBlock(in_channels, 64, pool=True, dropout_p=0.15)
        self.block2 = ConvBlock(64, 128, pool=True, dropout_p=0.20)
        self.block3 = ConvBlock(128, 256, pool=True, dropout_p=0.25)
        # Keep 6x6 spatial map inside block4 for crisp Grad-CAM localization
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.45),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.35),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Return the final convolutional activation block used by Grad-CAM."""
        return self.block4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_pool(x)
        logits = self.classifier(x)
        return logits


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable}


def get_architecture_summary() -> list[dict[str, str]]:
    """Return human-readable layer specifications for API/docs/frontend."""
    return [
        {"stage": "Input", "output_shape": "1 × 48 × 48", "details": "Normalized grayscale face crop"},
        {"stage": "Block 1", "output_shape": "64 × 24 × 24", "details": "2× (Conv 3×3 + BN + ReLU), MaxPool 2×2, Dropout2d(0.15)"},
        {"stage": "Block 2", "output_shape": "128 × 12 × 12", "details": "2× (Conv 3×3 + BN + ReLU), MaxPool 2×2, Dropout2d(0.20)"},
        {"stage": "Block 3", "output_shape": "256 × 6 × 6", "details": "2× (Conv 3×3 + BN + ReLU), MaxPool 2×2, Dropout2d(0.25)"},
        {"stage": "Block 4 (Grad-CAM)", "output_shape": "512 × 6 × 6", "details": "2× (Conv 3×3 + BN + ReLU); target layer for visual explanations"},
        {"stage": "Global Avg Pool", "output_shape": "512", "details": "AdaptiveAvgPool2d(1×1) -> Flatten"},
        {"stage": "Classifier Head", "output_shape": "7", "details": "Dropout(0.45) -> FC(512→256) + BN + ReLU -> Dropout(0.35) -> FC(256→7)"},
    ]
