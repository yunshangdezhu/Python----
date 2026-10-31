"""Evaluation: accuracy, top-3, confusion matrix, classification report."""

from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Prefer CJK-capable fonts on Windows
for _font in ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"]:
    try:
        font_manager.findfont(_font, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_font, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        break
    except Exception:
        continue
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.dataset import FoodSubsetDataset
from src.labels import CLASSES, EN2ZH, NUM_CLASSES
from src.model import build_model
from src.utils import (
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    build_eval_transform,
    ensure_dirs,
    get_device,
    save_json,
    set_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)


def load_split(path: Path) -> List[tuple]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p, lbl = line.rsplit("\t", 1)
            samples.append((p, int(lbl)))
    return samples


@torch.no_grad()
def evaluate(
    model_path: Path | None = None,
    mode: str = "quick",
    seed: int = 42,
) -> Dict[str, Any]:
    """Load best model and compute metrics on the test split."""
    set_seed(seed)
    device = get_device()
    ensure_dirs(OUTPUTS_DIR)

    model_path = model_path or (MODELS_DIR / "best_model.pth")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train first.")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = build_model(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_samples = load_split(PROCESSED_DIR / "test_samples.txt")
    ds = FoodSubsetDataset(test_samples, transform=build_eval_transform())
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

    all_preds: List[int] = []
    all_labels: List[int] = []
    top3_correct = 0
    top1_correct = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        top3 = probs.topk(3, dim=1).indices
        preds = outputs.argmax(dim=1)

        top1_correct += (preds == labels).sum().item()
        for i in range(labels.size(0)):
            if labels[i].item() in top3[i].cpu().numpy():
                top3_correct += 1

        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    n = len(all_labels)
    test_acc = top1_correct / max(n, 1)
    top3_acc = top3_correct / max(n, 1)

    # Per-class accuracy
    per_class: Dict[str, float] = {}
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))
    for i, cls in enumerate(CLASSES):
        total = cm[i].sum()
        per_class[EN2ZH[cls]] = float(cm[i, i] / total) if total > 0 else 0.0

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix")
    plt.colorbar(im)
    tick_marks = np.arange(NUM_CLASSES)
    ax.set_xticks(tick_marks)
    ax.set_xticklabels([EN2ZH[c] for c in CLASSES], rotation=90, fontsize=7)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels([EN2ZH[c] for c in CLASSES], fontsize=7)
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    # Classification report
    report = classification_report(
        all_labels,
        all_preds,
        labels=list(range(NUM_CLASSES)),
        target_names=[EN2ZH[c] for c in CLASSES],
        output_dict=True,
        zero_division=0,
    )
    save_json(report, OUTPUTS_DIR / "classification_report.json")

    eval_report = {
        "mode": mode,
        "test_accuracy": round(test_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "num_classes": NUM_CLASSES,
        "num_test_samples": n,
        "per_class_accuracy": per_class,
        "model_name": "efficientnet_b0",
        "seed": seed,
        "device": str(device),
    }
    save_json(eval_report, OUTPUTS_DIR / "eval_report.json")

    logger.info("test_accuracy=%.4f  top3_accuracy=%.4f  n=%d", test_acc, top3_acc, n)
    return eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate food classifier")
    parser.add_argument("--mode", type=str, default="quick", choices=["quick", "full"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_logging()
    evaluate(mode=args.mode, seed=args.seed)


if __name__ == "__main__":
    main()
