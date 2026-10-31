"""Model builder: EfficientNet-B0 / MobileNetV3-Large with custom head."""

from __future__ import annotations

import logging
from typing import List, Optional

import torch
import torch.nn as nn
from torchvision import models

logger = logging.getLogger(__name__)


def build_model(
    num_classes: int,
    model_name: str = "efficientnet_b0",
    freeze_until: Optional[str] = None,
) -> nn.Module:
    """Build a torchvision backbone with a replaced classification head.

    Args:
        num_classes: Number of output classes.
        model_name: 'efficientnet_b0' or 'mobilenet_v3_large'.
        freeze_until: Optional parameter-name prefix; layers before it are frozen.

    Returns:
        PyTorch nn.Module ready for training/inference.
    """
    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    if freeze_until is not None:
        _freeze_until(model, freeze_until)

    logger.info("Built %s with head -> %d classes (freeze_until=%s)", model_name, num_classes, freeze_until)
    return model


def _freeze_until(model: nn.Module, prefix: str) -> None:
    """Freeze all parameters whose name does NOT start with `prefix` (and the head is trainable)."""
    for name, param in model.named_parameters():
        # Keep classifier head always trainable
        if name.startswith("classifier") or name.startswith("fc"):
            param.requires_grad = True
        elif name.startswith(prefix):
            param.requires_grad = True
        else:
            param.requires_grad = False


def freeze_backbone(model: nn.Module) -> None:
    """Freeze every parameter except the final classifier layer."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("classifier") or name.startswith("fc")
    logger.info("Backbone frozen; classifier head trainable.")


def unfreeze_last_blocks(model: nn.Module, n_blocks: int = 2) -> List[str]:
    """Unfreeze the last `n_blocks` feature blocks (EfficientNet features[i]).

    Returns:
        List of parameter names that became trainable.
    """
    trainable: List[str] = []
    if hasattr(model, "features"):
        blocks = list(model.features)
        for block in blocks[-n_blocks:]:
            for name, param in block.named_parameters():
                param.requires_grad = True
                trainable.append(name)
    # Ensure head is trainable
    for name, param in model.named_parameters():
        if name.startswith("classifier") or name.startswith("fc"):
            param.requires_grad = True
    logger.info("Unfroze last %d feature blocks (%d tensors).", n_blocks, len(trainable))
    return trainable
