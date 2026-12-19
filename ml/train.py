"""Train the custom EmotionCNN on preprocessed FER2013 splits.

Usage:
    python -m ml.train --epochs 60 --batch-size 64 --lr 1e-3 --patience 12
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from ml.data_loader import create_dataloaders, load_processed_split
from ml.model import EmotionCNN, count_parameters, get_architecture_summary
from ml.utils import (
    BEST_MODEL_PATH,
    DATASET_PROCESSED_DIR,
    EMOTION_CLASSES,
    METRICS_DIR,
    MODEL_METADATA_PATH,
    compute_class_weights,
    ensure_dirs,
    get_device,
    get_device_info,
    load_json,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom PyTorch EmotionCNN on FER2013")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate for AdamW")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="Weight decay for AdamW")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience on val accuracy")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="Label smoothing factor")
    parser.add_argument("--class-weight-damp", type=float, default=0.35, help="Power dampening for class weights (0=none)")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes (0 safest on Windows)")
    return parser.parse_args()


def _train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    use_amp = scaler is not None and device.type == "cuda"
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        bs = labels.size(0)
        running_loss += float(loss.item()) * bs
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += bs

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def _evaluate_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        bs = labels.size(0)
        running_loss += float(loss.item()) * bs
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += bs

    return running_loss / max(total, 1), correct / max(total, 1)


def train(args: argparse.Namespace) -> dict[str, Any]:
    ensure_dirs()
    set_seed(args.seed)

    device = get_device()
    device_info = get_device_info()
    print(f"[train] Compute device: {device_info}")

    stats_path = DATASET_PROCESSED_DIR / "dataset_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Dataset stats not found at {stats_path}. Run `python -m ml.prepare_dataset` first."
        )
    dataset_stats = load_json(stats_path)
    mean = float(dataset_stats["normalization_train_only"]["mean"])
    std = float(dataset_stats["normalization_train_only"]["std"])

    _, train_labels = load_processed_split("train")
    if args.class_weight_damp > 0:
        cw = compute_class_weights(train_labels, damp_power=args.class_weight_damp)
        class_weights_tensor = torch.tensor(cw, dtype=torch.float32, device=device)
        print(f"[train] Tempered class weights (damp={args.class_weight_damp}): {dict(zip(EMOTION_CLASSES, [round(float(x), 3) for x in cw]))}")
    else:
        cw = np.ones(len(EMOTION_CLASSES), dtype=np.float32)
        class_weights_tensor = None

    train_loader, val_loader, _ = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mean=mean,
        std=std,
        pin_memory=(device.type == "cuda"),
    )

    model = EmotionCNN(num_classes=len(EMOTION_CLASSES), in_channels=1).to(device)
    param_counts = count_parameters(model)
    print(f"[train] Model: {EmotionCNN.ARCHITECTURE_NAME} | params={param_counts['trainable_parameters']:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_acc = _train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = _evaluate_epoch(model, val_loader, val_criterion, device)
        scheduler.step()

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["lr"].append(round(current_lr, 7))

        elapsed = time.time() - t0
        improved = ""
        if (val_acc > best_val_acc + 1e-5) or (abs(val_acc - best_val_acc) <= 1e-5 and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "architecture": EmotionCNN.ARCHITECTURE_NAME,
                    "classes": EMOTION_CLASSES,
                    "num_classes": len(EMOTION_CLASSES),
                    "image_size": 48,
                    "in_channels": 1,
                    "norm_mean": mean,
                    "norm_std": std,
                    "best_val_acc": round(best_val_acc, 5),
                    "best_val_loss": round(best_val_loss, 5),
                    "seed": args.seed,
                    "parameters": param_counts,
                },
                BEST_MODEL_PATH,
            )
            improved = " *BEST*"
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs} | lr={current_lr:.6f} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% | "
            f"{elapsed:.1f}s{improved}",
            flush=True,
        )

        # Persist history progressively so interrupted runs are transparent
        save_json(history, METRICS_DIR / "training_history.json")

        if epochs_no_improve >= args.patience:
            print(f"[train] Early stopping triggered at epoch {epoch} (patience={args.patience}).")
            break

    total_time_s = round(time.time() - start_time, 2)
    model_size_mb = round(BEST_MODEL_PATH.stat().st_size / (1024 * 1024), 2) if BEST_MODEL_PATH.exists() else 0.0

    metadata: dict[str, Any] = {
        "model_name": EmotionCNN.ARCHITECTURE_NAME,
        "framework": f"PyTorch {torch.__version__}",
        "classes": EMOTION_CLASSES,
        "num_classes": len(EMOTION_CLASSES),
        "input_shape": [1, 48, 48],
        "normalization": {"mean": mean, "std": std},
        "parameters": param_counts,
        "architecture_summary": get_architecture_summary(),
        "training_config": {
            "max_epochs": args.epochs,
            "epochs_run": len(history["epoch"]),
            "best_epoch": best_epoch,
            "batch_size": args.batch_size,
            "optimizer": "AdamW",
            "initial_lr": args.lr,
            "weight_decay": args.weight_decay,
            "scheduler": "CosineAnnealingLR",
            "label_smoothing": args.label_smoothing,
            "class_weight_damp": args.class_weight_damp,
            "class_weights": {EMOTION_CLASSES[i]: round(float(cw[i]), 4) for i in range(len(EMOTION_CLASSES))},
            "early_stopping_patience": args.patience,
            "seed": args.seed,
            "device": device_info,
            "training_duration_seconds": total_time_s,
        },
        "best_validation": {
            "epoch": best_epoch,
            "val_accuracy": round(best_val_acc, 5),
            "val_loss": round(best_val_loss, 5),
        },
        "artifact": {
            "checkpoint_path": str(BEST_MODEL_PATH.relative_to(BEST_MODEL_PATH.parent.parent.parent)).replace("\\", "/"),
            "size_mb": model_size_mb,
        },
        "dataset_summary": {
            "name": dataset_stats["dataset_name"],
            "source_mirror": dataset_stats["source_mirror"],
            "clean_total_samples": dataset_stats["clean_total_samples"],
            "train_samples": dataset_stats["splits"]["train"]["clean_rows"],
            "val_samples": dataset_stats["splits"]["val"]["clean_rows"],
            "test_samples": dataset_stats["splits"]["test"]["clean_rows"],
        },
    }

    save_json(metadata, MODEL_METADATA_PATH)
    print(f"[train] Finished in {total_time_s:.1f}s. Best val_acc={best_val_acc*100:.2f}% at epoch {best_epoch}.")
    print(f"[train] Saved checkpoint: {BEST_MODEL_PATH} ({model_size_mb:.2f} MB)")
    return metadata


if __name__ == "__main__":
    train(parse_args())
