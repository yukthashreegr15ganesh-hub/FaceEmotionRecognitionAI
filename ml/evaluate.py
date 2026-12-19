"""Evaluate the best trained EmotionCNN on the held-out FER2013 test split and generate plots + Grad-CAM samples.

Usage:
    python -m ml.evaluate
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch

from ml.data_loader import create_dataloaders, load_processed_split
from ml.gradcam import GradCAM, build_gradcam_visuals
from ml.model import EmotionCNN
from ml.preprocessing import get_eval_transforms
from ml.utils import (
    BEST_MODEL_PATH,
    EMOTION_CLASSES,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_METADATA_PATH,
    ensure_dirs,
    get_device,
    load_json,
    save_json,
)


def _plot_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    epochs = history["epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#0284c7", linewidth=2)
    ax1.plot(epochs, history["val_loss"], label="Validation Loss", color="#0d9488", linewidth=2)
    ax1.set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(frameon=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Accuracy", color="#0284c7", linewidth=2)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], label="Validation Accuracy", color="#0d9488", linewidth=2)
    ax2.set_title("Training & Validation Accuracy", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(frameon=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray, out_path: Path, normalized: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 6.8), dpi=150)
    if normalized:
        data = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fmt = ".2f"
        title = "Normalized Confusion Matrix (Test Set)"
    else:
        data = cm
        fmt = "d"
        title = "Confusion Matrix — Held-Out Test Set (Counts)"

    sns.heatmap(
        data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=EMOTION_CLASSES,
        yticklabels=EMOTION_CLASSES,
        cbar=True,
        linewidths=0.5,
        linecolor="#e2e8f0",
        ax=ax,
    )
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Expression", fontsize=11)
    ax.set_ylabel("True Expression", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_metrics(per_class: dict[str, dict[str, float]], out_path: Path) -> None:
    x = np.arange(len(EMOTION_CLASSES))
    w = 0.25
    prec = [per_class[c]["precision"] * 100 for c in EMOTION_CLASSES]
    rec = [per_class[c]["recall"] * 100 for c in EMOTION_CLASSES]
    f1 = [per_class[c]["f1_score"] * 100 for c in EMOTION_CLASSES]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)
    ax.bar(x - w, prec, w, label="Precision", color="#0284c7")
    ax.bar(x, rec, w, label="Recall", color="#0d9488")
    ax.bar(x + w, f1, w, label="F1-Score", color="#334155")

    ax.set_title("Per-Class Test Set Performance (%)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Expression Category", fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels(EMOTION_CLASSES)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_gradcam_samples(
    model: EmotionCNN,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    preds: np.ndarray,
    mean: float,
    std: float,
    device: torch.device,
    out_path: Path,
) -> None:
    """Visualize Original / Heatmap / Overlay Grad-CAM examples across all 7 classes."""
    gradcam = GradCAM(model, model.gradcam_target_layer)
    eval_tf = get_eval_transforms(mean, std)
    from PIL import Image

    fig, axes = plt.subplots(len(EMOTION_CLASSES), 3, figsize=(7.5, 16.5), dpi=140)
    fig.suptitle(
        "Grad-CAM Attention Maps (Test Set Samples — Model Attention Only)",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )

    try:
        for row_idx, cls_name in enumerate(EMOTION_CLASSES):
            # Prefer a correctly predicted sample so attention maps are informative; fallback to any
            correct_idxs = np.where((test_labels == row_idx) & (preds == row_idx))[0]
            all_idxs = np.where(test_labels == row_idx)[0]
            sample_idx = int(correct_idxs[0]) if len(correct_idxs) > 0 else int(all_idxs[0])

            gray = test_images[sample_idx]
            pil = Image.fromarray(gray, mode="L")
            inp = eval_tf(pil).unsqueeze(0).to(device)
            heatmap, pred_idx, logits = gradcam.generate(inp)
            probs = torch.softmax(logits, dim=1)[0]
            conf = float(probs[pred_idx].item()) * 100.0
            orig_rgb, heat_rgb, overlay_rgb = build_gradcam_visuals(gray, heatmap, output_size=160)

            for col_idx, (img_rgb, title) in enumerate(
                [
                    (orig_rgb, "Original (48×48)"),
                    (heat_rgb, "Grad-CAM Heatmap"),
                    (overlay_rgb, f"Pred: {EMOTION_CLASSES[pred_idx]} ({conf:.1f}%)"),
                ]
            ):
                ax = axes[row_idx, col_idx]
                ax.imshow(img_rgb)
                ax.set_xticks([])
                ax.set_yticks([])
                if row_idx == 0:
                    ax.set_title(title, fontsize=9.5, fontweight="bold")
                elif col_idx == 2:
                    ax.set_title(title, fontsize=8.5, color="#0f172a")
                if col_idx == 0:
                    ax.set_ylabel(f"True:\n{cls_name}", fontsize=9, fontweight="bold", rotation=0, labelpad=38, va="center")
    finally:
        gradcam.remove_hooks()

    fig.tight_layout(rect=[0.04, 0, 1, 0.985])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def evaluate(checkpoint_path: Path = BEST_MODEL_PATH) -> dict[str, Any]:
    ensure_dirs()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Train model first.")

    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mean = float(checkpoint.get("norm_mean", 0.5077))
    std = float(checkpoint.get("norm_std", 0.2550))

    model = EmotionCNN(num_classes=len(EMOTION_CLASSES), in_channels=1).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, _, test_loader = create_dataloaders(batch_size=128, num_workers=0, mean=mean, std=std)
    test_images, test_labels = load_processed_split("test")

    all_preds: list[int] = []
    all_targets: list[int] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            all_preds.extend(preds.tolist())
            all_targets.extend(labels.numpy().tolist())
            all_probs.append(probs)

    y_true = np.array(all_targets, dtype=np.int64)
    y_pred = np.array(all_preds, dtype=np.int64)

    test_acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cls_p, cls_r, cls_f1, cls_sup = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EMOTION_CLASSES))))
    report_text = classification_report(y_true, y_pred, target_names=EMOTION_CLASSES, digits=4, zero_division=0)

    per_class: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(EMOTION_CLASSES):
        per_class[name] = {
            "precision": round(float(cls_p[i]), 4),
            "recall": round(float(cls_r[i]), 4),
            "f1_score": round(float(cls_f1[i]), 4),
            "support": int(cls_sup[i]),
        }

    metrics: dict[str, Any] = {
        "checkpoint": str(checkpoint_path.name),
        "best_epoch": int(checkpoint.get("epoch", 0)),
        "test_samples": int(len(y_true)),
        "test_accuracy": round(test_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": EMOTION_CLASSES,
        "classification_report_text": report_text,
    }

    save_json(metrics, METRICS_DIR / "test_metrics.json")
    (METRICS_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")

    # Merge test metrics into model_metadata.json so the backend API serves real evaluation stats
    if MODEL_METADATA_PATH.exists():
        metadata = load_json(MODEL_METADATA_PATH)
        metadata["test_metrics"] = {
            "test_samples": metrics["test_samples"],
            "test_accuracy": metrics["test_accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "weighted_precision": metrics["weighted_precision"],
            "weighted_recall": metrics["weighted_recall"],
            "weighted_f1": metrics["weighted_f1"],
            "per_class": metrics["per_class"],
            "confusion_matrix": metrics["confusion_matrix"],
        }
        save_json(metadata, MODEL_METADATA_PATH)

    # Generate evaluation figures
    history_path = METRICS_DIR / "training_history.json"
    if history_path.exists():
        _plot_training_curves(load_json(history_path), FIGURES_DIR / "training_curves.png")

    _plot_confusion_matrix(cm, FIGURES_DIR / "confusion_matrix.png", normalized=False)
    _plot_confusion_matrix(cm, FIGURES_DIR / "confusion_matrix_normalized.png", normalized=True)
    _plot_per_class_metrics(per_class, FIGURES_DIR / "per_class_metrics.png")
    _plot_gradcam_samples(model, test_images, test_labels, y_pred, mean, std, device, FIGURES_DIR / "gradcam_samples.png")

    print("\n=== HELD-OUT TEST EVALUATION ===")
    print(f"Test samples : {len(y_true)}")
    print(f"Test accuracy: {test_acc*100:.2f}%")
    print(f"Macro F1     : {macro_f1*100:.2f}% | Weighted F1: {weighted_f1*100:.2f}%")
    print("\n" + report_text)
    print(f"[evaluate] Saved metrics to {METRICS_DIR / 'test_metrics.json'}")
    print(f"[evaluate] Saved figures to {FIGURES_DIR}")
    return metrics


if __name__ == "__main__":
    evaluate()
