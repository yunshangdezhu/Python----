"""Tests for dataset shapes and dtypes."""

import numpy as np
import pytest
import torch
from PIL import Image

from src.dataset import FoodSubsetDataset
from src.utils import build_eval_transform, build_train_transform


def _make_dummy_samples(n: int = 4):
    """Create dummy samples using in-memory images."""
    from pathlib import Path
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    samples = []
    for i in range(n):
        img = Image.new("RGB", (256, 256), color=(i * 40 % 255, 100, 150))
        path = tmp / f"img_{i}.jpg"
        img.save(path)
        samples.append((str(path), i % 20))
    return samples


def test_eval_transform_shape():
    samples = _make_dummy_samples(2)
    ds = FoodSubsetDataset(samples, transform=build_eval_transform())
    img, label = ds[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 224, 224)
    assert img.dtype == torch.float32
    assert 0 <= label < 20


def test_train_transform_shape():
    samples = _make_dummy_samples(2)
    ds = FoodSubsetDataset(samples, transform=build_train_transform())
    img, label = ds[0]
    assert img.shape == (3, 224, 224)


def test_max_per_class():
    samples = _make_dummy_samples(8)
    ds = FoodSubsetDataset(samples, transform=build_eval_transform(), max_per_class=1)
    # all labels are i%20 so each unique; max_per_class=1 keeps 1 per label
    assert len(ds) <= 8
