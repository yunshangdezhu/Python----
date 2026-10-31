"""Training entrypoint: two-stage transfer learning with enhanced augmentation."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import FoodSubsetDataset
from src.labels import NUM_CLASSES
from src.model import build_model, freeze_backbone, unfreeze_last_blocks
from src.utils import (
    MODELS_DIR, OUTPUTS_DIR, PROCESSED_DIR,
    build_eval_transform, build_train_transform,
    ensure_dirs, get_device, save_json, set_seed, setup_logging,
)

logger = logging.getLogger(__name__)


def load_split(path: Path) -> List[Tuple[str, int]]:
    samples = []
    if not path.exists():
        raise FileNotFoundError(f"Split not found: {path}. Run preprocess.py first.")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                p, lbl = line.rsplit("\t", 1)
                samples.append((p, int(lbl)))
    return samples


def mixup_data(x, y, alpha=0.2):
    """Apply mixup augmentation."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_one_epoch(model, loader, criterion, optimizer, device, mixup_alpha=0.0):
    model.train()
    running_loss = 0.0
    n = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if mixup_alpha > 0:
            images, labels_a, labels_b, lam = mixup_data(images, labels, mixup_alpha)
            optimizer.zero_grad()
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        else:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        n += images.size(0)
    return running_loss / max(n, 1)


@torch.no_grad()
def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / max(total, 1)


def train(quick=False, epochs_override=None, seed=42, config_path=None):
    config_path = config_path or (Path(__file__).resolve().parent.parent / "configs" / "train_config.yaml")
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(seed)
    device = get_device()
    ensure_dirs(MODELS_DIR, OUTPUTS_DIR)

    mode = "quick" if quick else "full"
    train_samples = load_split(PROCESSED_DIR / "train_samples.txt")
    val_samples = load_split(PROCESSED_DIR / "test_samples.txt")
    logger.info("Loaded %d train / %d val (mode=%s)", len(train_samples), len(val_samples), mode)

    batch_size = cfg.get("batch_size", 64)
    if device.type == "cpu":
        batch_size = min(batch_size, 16)

    train_ds = FoodSubsetDataset(train_samples, transform=build_train_transform())
    val_ds = FoodSubsetDataset(val_samples, transform=build_eval_transform())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=cfg.get("num_workers", 2), pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=cfg.get("num_workers", 2), pin_memory=device.type == "cuda")

    model = build_model(num_classes=NUM_CLASSES, model_name=cfg["model_name"]).to(device)

    label_smoothing = cfg.get("label_smoothing", 0.0)
    mixup_alpha = cfg.get("mixup_alpha", 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    weight_decay = cfg.get("weight_decay", 0.02)
    unfreeze_blocks = cfg.get("unfreeze_blocks", 5)

    history = {"train_loss": [], "val_acc": [], "lr": [], "epoch_time": []}

    epochs_head = cfg["epochs_head"]
    epochs_finetune = cfg["epochs_finetune"]
    if epochs_override is not None:
        total = epochs_override
        epochs_head = max(1, total // 3)
        epochs_finetune = total - epochs_head

    best_acc = 0.0
    patience = 7
    no_improve = 0

    # Stage 1: train head
    logger.info("=== Stage 1: train head (%d epochs) ===", epochs_head)
    freeze_backbone(model)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                   lr=cfg["lr_head"], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_head)

    epoch_idx = 0
    for ep in range(epochs_head):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device, mixup_alpha)
        acc = evaluate_accuracy(model, val_loader, device)
        lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        history["train_loss"].append(loss)
        history["val_acc"].append(acc)
        history["lr"].append(lr)
        history["epoch_time"].append(dt)
        logger.info("[head %d/%d] loss=%.4f val_acc=%.4f lr=%.6f time=%.0fs",
                     ep+1, epochs_head, loss, acc, lr, dt)
        scheduler.step()
        if acc > best_acc:
            best_acc = acc
            no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "acc": acc,
                        "epoch": epoch_idx, "mode": mode}, MODELS_DIR / "best_model.pth")
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stop (head)")
                break
        epoch_idx += 1

    # Stage 2: finetune
    logger.info("=== Stage 2: finetune (%d epochs) ===", epochs_finetune)
    unfreeze_last_blocks(model, n_blocks=unfreeze_blocks)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                   lr=cfg["lr_finetune"], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_finetune)
    no_improve = 0

    for ep in range(epochs_finetune):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device, mixup_alpha)
        acc = evaluate_accuracy(model, val_loader, device)
        lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        history["train_loss"].append(loss)
        history["val_acc"].append(acc)
        history["lr"].append(lr)
        history["epoch_time"].append(dt)
        logger.info("[finetune %d/%d] loss=%.4f val_acc=%.4f lr=%.6f time=%.0fs",
                     ep+1, epochs_finetune, loss, acc, lr, dt)
        scheduler.step()
        if acc > best_acc:
            best_acc = acc
            no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "acc": acc,
                        "epoch": epoch_idx, "mode": mode}, MODELS_DIR / "best_model.pth")
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stop (finetune)")
                break
        epoch_idx += 1

    # Save curve
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], marker="o")
    plt.title("Train Loss")
    plt.xlabel("Epoch")
    plt.subplot(1, 2, 2)
    plt.plot(history["val_acc"], marker="o", color="green")
    plt.title("Val Accuracy")
    plt.xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "training_curve.png", dpi=100)
    plt.close()

    log = {"mode": mode, "best_val_acc": best_acc, "total_epochs": len(history["train_loss"]),
           "history": history, "model_name": cfg["model_name"], "seed": seed, "device": str(device)}
    save_json(log, OUTPUTS_DIR / "train_log.json")
    logger.info("Training done. Best val acc=%.4f", best_acc)
    return log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    setup_logging()
    train(quick=args.quick, epochs_override=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
