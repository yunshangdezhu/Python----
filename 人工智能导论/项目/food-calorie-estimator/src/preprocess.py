"""Preprocess Food-101 to 20-class subset with stats and sample grid."""

from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.datasets import Food101
from torchvision.utils import make_grid

from src.labels import CLASSES
from src.utils import (
    OUTPUTS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    build_eval_transform,
    ensure_dirs,
    load_image_rgb,
    save_json,
    set_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)


def _collect_samples(
    root: Path,
    split: str,
    class_to_idx: Dict[str, int],
    max_per_class: int,
) -> List[Tuple[str, int]]:
    """Walk Food-101 images/<class> directories and collect (path, label) pairs."""
    images_dir = root / "food-101" / "images"
    samples: List[Tuple[str, int]] = []
    counts: Dict[str, int] = defaultdict(int)

    for cls_name in CLASSES:
        cls_dir = images_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Class directory not found: {cls_dir}")

        # Food-101 meta splits list file paths relative to images/
        meta_file = root / "food-101" / "meta" / f"{split}.txt"
        if meta_file.exists():
            rel_paths = [
                line.strip()
                for line in meta_file.read_text(encoding="utf-8").splitlines()
                if line.strip().startswith(cls_name + "/")
            ]
            # meta paths have no extension; images are .jpg
            paths = [images_dir / f"{rp}.jpg" for rp in rel_paths]
        else:
            # fallback: all images in class dir
            paths = sorted(cls_dir.glob("*.jpg"))

        for p in paths:
            if max_per_class > 0 and counts[cls_name] >= max_per_class:
                break
            if p.exists():
                samples.append((str(p), class_to_idx[cls_name]))
                counts[cls_name] += 1

        logger.info("  %s %s: %d samples", split, cls_name, counts[cls_name])

    return samples


def save_sample_grid(samples: List[Tuple[str, int]], out_path: Path, n: int = 16) -> None:
    """Save a grid of sample images for visual QA."""
    if not samples:
        return
    transform = build_eval_transform()
    chosen = random.sample(samples, min(n, len(samples)))
    tensors = []
    for path, _ in chosen:
        try:
            img = load_image_rgb(path)
            tensors.append(transform(img))
        except Exception:
            continue
    if not tensors:
        return

    grid = make_grid(torch.stack(tensors), nrow=4, normalize=True)
    np_img = grid.permute(1, 2, 0).cpu().numpy()
    plt.figure(figsize=(8, 8))
    plt.imshow(np_img)
    plt.axis("off")
    plt.title("Training samples")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=100)
    plt.close()
    logger.info("Saved sample grid -> %s", out_path)


def preprocess(quick: bool = False, seed: int = 42) -> None:
    """Build 20-class Food-101 subset and write stats."""
    set_seed(seed)
    ensure_dirs(PROCESSED_DIR, OUTPUTS_DIR, RAW_DIR)

    # Ensure Food-101 is present
    images_dir = RAW_DIR / "food-101" / "images"
    if not images_dir.exists():
        logger.info("Food-101 not found locally; downloading via torchvision...")
        Food101(root=str(RAW_DIR), split="train", download=True)

    class_to_idx = {c: i for i, c in enumerate(CLASSES)}

    if quick:
        max_train, max_test = 300, 100
        mode = "quick"
    else:
        max_train, max_test = 750, 250
        mode = "full"

    logger.info("Preprocessing mode=%s  max_train=%d  max_test=%d", mode, max_train, max_test)

    train_samples = _collect_samples(RAW_DIR, "train", class_to_idx, max_train)
    test_samples = _collect_samples(RAW_DIR, "test", class_to_idx, max_test)

    # Validation: each class needs >= 1 train and >= 1 test
    train_counts = defaultdict(int)
    test_counts = defaultdict(int)
    for _, lbl in train_samples:
        train_counts[CLASSES[lbl]] += 1
    for _, lbl in test_samples:
        test_counts[CLASSES[lbl]] += 1

    errors = []
    for cls in CLASSES:
        if train_counts[cls] < 1:
            errors.append(f"  train missing: {cls}")
        if test_counts[cls] < 1:
            errors.append(f"  test missing: {cls}")
    if errors:
        raise ValueError("Preprocess validation failed:\n" + "\n".join(errors))

    # Save sample lists for fast loading
    ensure_dirs(PROCESSED_DIR)
    with open(PROCESSED_DIR / "train_samples.txt", "w", encoding="utf-8") as f:
        for p, lbl in train_samples:
            f.write(f"{p}\t{lbl}\n")
    with open(PROCESSED_DIR / "test_samples.txt", "w", encoding="utf-8") as f:
        for p, lbl in test_samples:
            f.write(f"{p}\t{lbl}\n")

    # Save classes copy
    (PROCESSED_DIR / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    # Stats
    stats = {
        "mode": mode,
        "total_train": len(train_samples),
        "total_test": len(test_samples),
        "per_class_train": dict(train_counts),
        "per_class_test": dict(test_counts),
    }
    save_json(stats, OUTPUTS_DIR / "data_stats.json")

    # Sample grid
    save_sample_grid(train_samples, OUTPUTS_DIR / "sample_train.png", n=16)

    logger.info(
        "Preprocess done: %d train / %d test  mode=%s",
        len(train_samples),
        len(test_samples),
        mode,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Food-101 to 20-class subset")
    parser.add_argument("--quick", action="store_true", help="use small subset (300/100)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_logging()
    preprocess(quick=args.quick, seed=args.seed)


if __name__ == "__main__":
    main()
