"""Dataset wrappers for Food-101 20-class subset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class FoodSubsetDataset(Dataset):
    """Food image dataset returning (image_tensor, label_index).

    Reads a list of (image_path, label_index) pairs already filtered to
    the 20 target classes, with optional max_per_class cap.
    """

    def __init__(
        self,
        samples: Sequence[Tuple[str, int]],
        transform: Optional[Callable] = None,
        max_per_class: Optional[int] = None,
    ) -> None:
        """
        Args:
            samples: list of (image_path, label_index).
            transform: torchvision transform applied to PIL image.
            max_per_class: if set, cap number of samples per class.
        """
        if max_per_class is not None and max_per_class > 0:
            counts: dict[int, int] = {}
            capped: List[Tuple[str, int]] = []
            for path, label in samples:
                if counts.get(label, 0) < max_per_class:
                    capped.append((path, label))
                    counts[label] = counts.get(label, 0) + 1
            samples = capped
            logger.info("Capped dataset to max %d per class: %d samples total", max_per_class, len(samples))

        self.samples = list(samples)
        self.transform = transform

        if not self.samples:
            raise ValueError("FoodSubsetDataset received empty sample list")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to load image: {path}") from exc

        if self.transform is not None:
            image = self.transform(image)

        return image, label
