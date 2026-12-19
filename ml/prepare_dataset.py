"""Inspect, validate, deduplicate, visualize, and prepare canonical FER2013 splits.

Usage:
    python -m ml.prepare_dataset
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from ml.utils import (
    DATASET_PROCESSED_DIR,
    DATASET_RAW_DIR,
    EMOTION_CLASSES,
    FIGURES_DIR,
    IMAGE_SIZE,
    METRICS_DIR,
    NUM_CLASSES,
    ensure_dirs,
    save_json,
)


def _decode_image_entry(entry: Any) -> Image.Image:
    """Decode a Hugging Face parquet image struct (bytes/dict/PIL) into PIL Image."""
    if isinstance(entry, Image.Image):
        return entry
    if isinstance(entry, dict):
        if entry.get("bytes") is not None:
            return Image.open(io.BytesIO(entry["bytes"]))
        if entry.get("path"):
            return Image.open(entry["path"])
    if isinstance(entry, (bytes, bytearray)):
        return Image.open(io.BytesIO(entry))
    raise ValueError(f"Unsupported image entry type: {type(entry)}")


def _md5_array(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes()).hexdigest()


def _parse_split_parquet(parquet_path: Path, split_name: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read and validate one FER2013 parquet file."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing raw parquet file: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    total_rows = len(df)
    missing_values = int(df.isna().sum().sum())

    images: list[np.ndarray] = []
    labels: list[int] = []
    corrupted = 0
    invalid_labels = 0
    resized_count = 0
    non_grayscale_count = 0
    original_sizes: dict[str, int] = {}

    for _, row in df.iterrows():
        raw_label = row.get("label")
        if raw_label is None or pd.isna(raw_label):
            invalid_labels += 1
            continue
        label = int(raw_label)
        if not (0 <= label < NUM_CLASSES):
            invalid_labels += 1
            continue

        try:
            pil = _decode_image_entry(row["image"])
            size_key = f"{pil.size[0]}x{pil.size[1]}"
            original_sizes[size_key] = original_sizes.get(size_key, 0) + 1
            if pil.mode != "L":
                non_grayscale_count += 1
                pil = pil.convert("L")
            if pil.size != (IMAGE_SIZE, IMAGE_SIZE):
                resized_count += 1
                pil = pil.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BILINEAR)
            arr = np.array(pil, dtype=np.uint8)
            if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
                corrupted += 1
                continue
        except Exception:
            corrupted += 1
            continue

        images.append(arr)
        labels.append(label)

    images_np = np.stack(images, axis=0)
    labels_np = np.array(labels, dtype=np.int64)
    report = {
        "split": split_name,
        "source_file": parquet_path.name,
        "raw_rows": total_rows,
        "valid_rows": int(len(labels_np)),
        "missing_cells": missing_values,
        "corrupted_images": corrupted,
        "invalid_labels": invalid_labels,
        "non_grayscale_converted": non_grayscale_count,
        "resized_to_48x48": resized_count,
        "original_sizes": original_sizes,
    }
    return images_np, labels_np, report


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    return {EMOTION_CLASSES[i]: int(counts[i]) for i in range(NUM_CLASSES)}


def _plot_class_distribution(stats: dict[str, Any], out_path: Path) -> None:
    """Save grouped bar chart showing class counts and imbalance across splits."""
    x = np.arange(NUM_CLASSES)
    width = 0.26

    train_counts = [stats["splits"]["train"]["class_counts"][c] for c in EMOTION_CLASSES]
    val_counts = [stats["splits"]["val"]["class_counts"][c] for c in EMOTION_CLASSES]
    test_counts = [stats["splits"]["test"]["class_counts"][c] for c in EMOTION_CLASSES]

    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=150)
    b1 = ax.bar(x - width, train_counts, width, label="Train", color="#0284c7")
    b2 = ax.bar(x, val_counts, width, label="Validation", color="#0d9488")
    b3 = ax.bar(x + width, test_counts, width, label="Test", color="#64748b")

    ax.set_title("FER2013 Class Distribution Across Splits (After Leakage Check)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Expression Category", fontsize=11)
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(EMOTION_CLASSES, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=10)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#334155",
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_sample_images(images: np.ndarray, labels: np.ndarray, out_path: Path, samples_per_class: int = 5) -> None:
    """Save a grid of genuine FER2013 sample images (5 examples per class)."""
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(NUM_CLASSES, samples_per_class, figsize=(samples_per_class * 1.9, NUM_CLASSES * 1.9), dpi=150)
    fig.suptitle("FER2013 Training Set Samples (48×48 Grayscale)", fontsize=13, fontweight="bold", y=0.995)

    for row_idx, cls_name in enumerate(EMOTION_CLASSES):
        idxs = np.where(labels == row_idx)[0]
        chosen = rng.choice(idxs, size=min(samples_per_class, len(idxs)), replace=False)
        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            if col_idx < len(chosen):
                ax.imshow(images[chosen[col_idx]], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(cls_name, fontsize=10, fontweight="bold", rotation=0, labelpad=40, va="center")
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")
                spine.set_linewidth(0.8)

    fig.tight_layout(rect=[0.04, 0, 1, 0.985])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def prepare_dataset() -> dict[str, Any]:
    """Validate raw parquet splits, prevent cross-split exact duplicate leakage, and save .npz arrays."""
    ensure_dirs()

    raw_files = {
        "train": DATASET_RAW_DIR / "train-00000-of-00001.parquet",
        "val": DATASET_RAW_DIR / "valid-00000-of-00001.parquet",
        "test": DATASET_RAW_DIR / "test-00000-of-00001.parquet",
    }

    raw_data: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
    for split, path in raw_files.items():
        print(f"[prepare_dataset] Loading {split} from {path.name}...")
        raw_data[split] = _parse_split_parquet(path, split)

    # Deduplicate exact image hashes *across* splits (protect val/test integrity):
    # Priority: keep test as-is (dedup internally if desired), remove test/val overlaps from train,
    # and remove test overlaps from val. Also track within-split exact duplicates.
    def unique_hashes(imgs: np.ndarray) -> set[str]:
        return {_md5_array(img) for img in imgs}

    test_imgs, test_lbls, test_report = raw_data["test"]
    val_imgs, val_lbls, val_report = raw_data["val"]
    train_imgs, train_lbls, train_report = raw_data["train"]

    # Track internal duplicates before filtering
    def count_internal_dups(imgs: np.ndarray) -> int:
        hashes = [_md5_array(img) for img in imgs]
        return len(hashes) - len(set(hashes))

    raw_internal_dups = {
        "train": count_internal_dups(train_imgs),
        "val": count_internal_dups(val_imgs),
        "test": count_internal_dups(test_imgs),
    }

    # Filter exact duplicates inside test & val, and remove cross-split leaks into train/val
    seen_test: set[str] = set()
    keep_test: list[int] = []
    for i, img in enumerate(test_imgs):
        h = _md5_array(img)
        if h not in seen_test:
            seen_test.add(h)
            keep_test.append(i)
    test_imgs_clean = test_imgs[keep_test]
    test_lbls_clean = test_lbls[keep_test]
    test_removed = len(test_imgs) - len(test_imgs_clean)

    seen_val: set[str] = set()
    keep_val: list[int] = []
    val_test_overlap = 0
    for i, img in enumerate(val_imgs):
        h = _md5_array(img)
        if h in seen_test:
            val_test_overlap += 1
            continue
        if h not in seen_val:
            seen_val.add(h)
            keep_val.append(i)
    val_imgs_clean = val_imgs[keep_val]
    val_lbls_clean = val_lbls[keep_val]
    val_removed = len(val_imgs) - len(val_imgs_clean)

    seen_train: set[str] = set()
    keep_train: list[int] = []
    train_eval_overlap = 0
    eval_hashes = seen_test | seen_val
    for i, img in enumerate(train_imgs):
        h = _md5_array(img)
        if h in eval_hashes:
            train_eval_overlap += 1
            continue
        if h not in seen_train:
            seen_train.add(h)
            keep_train.append(i)
    train_imgs_clean = train_imgs[keep_train]
    train_lbls_clean = train_lbls[keep_train]
    train_removed = len(train_imgs) - len(train_imgs_clean)

    # Save processed splits
    np.savez_compressed(DATASET_PROCESSED_DIR / "train.npz", images=train_imgs_clean, labels=train_lbls_clean)
    np.savez_compressed(DATASET_PROCESSED_DIR / "val.npz", images=val_imgs_clean, labels=val_lbls_clean)
    np.savez_compressed(DATASET_PROCESSED_DIR / "test.npz", images=test_imgs_clean, labels=test_lbls_clean)

    # Compute pixel normalization stats strictly from cleaned training split
    train_float = train_imgs_clean.astype(np.float32) / 255.0
    train_mean = float(train_float.mean())
    train_std = float(train_float.std())

    train_counts = _class_counts(train_lbls_clean)
    total_counts = {
        cls: train_counts[cls] + _class_counts(val_lbls_clean)[cls] + _class_counts(test_lbls_clean)[cls]
        for cls in EMOTION_CLASSES
    }
    max_cls_count = max(train_counts.values())
    min_cls_count = min(train_counts.values())
    imbalance_ratio = round(max_cls_count / max(min_cls_count, 1), 2)

    stats: dict[str, Any] = {
        "dataset_name": "FER2013 (Facial Expression Recognition 2013)",
        "source_mirror": "https://huggingface.co/datasets/AutumnQiu/fer2013",
        "original_source": "ICML 2013 Challenges in Representation Learning: Facial Expression Recognition Challenge (Goodfellow et al., 2013)",
        "license_note": "Research/educational use; original dataset distributed via Kaggle ICML 2013 challenge terms.",
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "channels": 1,
        "color_mode": "Grayscale (L)",
        "classes": EMOTION_CLASSES,
        "raw_total_samples": int(len(train_imgs) + len(val_imgs) + len(test_imgs)),
        "clean_total_samples": int(len(train_imgs_clean) + len(val_imgs_clean) + len(test_imgs_clean)),
        "deduplication": {
            "raw_internal_exact_duplicates": raw_internal_dups,
            "val_removed_total": val_removed,
            "val_overlapping_test": val_test_overlap,
            "test_removed_internal_dups": test_removed,
            "train_removed_total": train_removed,
            "train_overlapping_val_or_test": train_eval_overlap,
        },
        "normalization_train_only": {
            "mean": round(train_mean, 6),
            "std": round(train_std, 6),
        },
        "class_imbalance_ratio_train": imbalance_ratio,
        "total_class_counts_clean": total_counts,
        "splits": {
            "train": {
                **train_report,
                "clean_rows": int(len(train_lbls_clean)),
                "class_counts": train_counts,
            },
            "val": {
                **val_report,
                "clean_rows": int(len(val_lbls_clean)),
                "class_counts": _class_counts(val_lbls_clean),
            },
            "test": {
                **test_report,
                "clean_rows": int(len(test_lbls_clean)),
                "class_counts": _class_counts(test_lbls_clean),
            },
        },
    }

    stats_path = DATASET_PROCESSED_DIR / "dataset_stats.json"
    save_json(stats, stats_path)
    save_json(stats, METRICS_DIR / "dataset_stats.json")

    _plot_class_distribution(stats, FIGURES_DIR / "class_distribution.png")
    _plot_sample_images(train_imgs_clean, train_lbls_clean, FIGURES_DIR / "sample_images.png")

    print(f"[prepare_dataset] Done! Raw total: {stats['raw_total_samples']} | Clean total: {stats['clean_total_samples']}")
    print(f"[prepare_dataset] Train mean={train_mean:.4f}, std={train_std:.4f}")
    print(f"[prepare_dataset] Leakage removed from train: {train_eval_overlap}, from val: {val_test_overlap}")
    print(f"[prepare_dataset] Train class counts: {train_counts}")
    print(f"[prepare_dataset] Imbalance ratio (max/min): {imbalance_ratio}x")
    return stats


if __name__ == "__main__":
    prepare_dataset()
