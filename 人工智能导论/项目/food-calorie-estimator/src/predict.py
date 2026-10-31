"""Prediction API: top-k classification + nutrition estimation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from src.labels import CLASSES, EN2ZH, NUM_CLASSES
from src.model import build_model
from src.nutrition import estimate_calories
from src.utils import (
    MODELS_DIR,
    build_eval_transform,
    get_device,
    load_image_rgb,
)

logger = logging.getLogger(__name__)

LOW_CONFIDENCE_THRESHOLD = 0.5

_model: Optional[torch.nn.Module] = None
_device: Optional[torch.device] = None


def preload_model(model_path: Path | None = None) -> bool:
    """Eagerly load the model so the first user request is fast.

    Returns True if the model is ready, False if missing or mismatched.
    """
    try:
        _load_model(model_path)
        return True
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning("Model not ready: %s", exc)
        return False


def _load_model(model_path: Path | None = None) -> torch.nn.Module:
    """Lazy-load the trained model once."""
    global _model, _device
    if _model is not None:
        return _model

    model_path = model_path or (MODELS_DIR / "best_model.pth")
    if not model_path.exists():
        raise FileNotFoundError(
            f"模型文件不存在: {model_path}. 请先运行 python src/train.py --epochs 10"
        )

    _device = get_device()
    checkpoint = torch.load(model_path, map_location=_device, weights_only=False)
    _model = build_model(num_classes=NUM_CLASSES).to(_device)
    _model.load_state_dict(checkpoint["model_state_dict"])
    _model.eval()
    logger.info("Model loaded from %s", model_path)
    return _model


def _preprocess(image: Union[str, Path, np.ndarray, Image.Image]) -> torch.Tensor:
    """Apply the exact same eval transform used at training time."""
    pil_img = load_image_rgb(image)
    transform = build_eval_transform()
    return transform(pil_img).unsqueeze(0)


@torch.no_grad()
def predict_topk(
    image: Union[str, Path, np.ndarray, Image.Image],
    k: int = 3,
    model_path: Path | None = None,
) -> List[Tuple[str, float]]:
    """Return top-k (zh_name, probability) pairs.

    Args:
        image: path, ndarray, or PIL image.
        k: number of top predictions.
        model_path: optional override for model weights.

    Returns:
        List of (Chinese class name, probability) sorted by confidence desc.
    """
    model = _load_model(model_path)
    batch = _preprocess(image).to(_device)
    logits = model(batch)
    probs = torch.softmax(logits, dim=1)[0]
    topk = probs.topk(min(k, NUM_CLASSES))

    results: List[Tuple[str, float]] = []
    for idx, prob in zip(topk.indices.cpu().tolist(), topk.values.cpu().tolist()):
        en = CLASSES[idx]
        results.append((EN2ZH[en], float(prob)))
    return results


@torch.no_grad()
def predict_and_estimate(
    image: Union[str, Path, np.ndarray, Image.Image],
    serving_g: Optional[float] = None,
    model_path: Path | None = None,
) -> Dict[str, Any]:
    """Classify the image and estimate nutrition for the top-1 class.

    Returns:
        {
          "top3": [["披萨", 0.82], ...],
          "nutrition": {...},
          "low_confidence": false,
          "predicted_en": "pizza",
          "predicted_zh": "披萨",
        }
    """
    top3 = predict_topk(image, k=3, model_path=model_path)
    top1_zh, top1_prob = top3[0]
    low_conf = top1_prob < LOW_CONFIDENCE_THRESHOLD

    # Map Chinese back to English
    from src.labels import ZH2EN

    top1_en = ZH2EN.get(top1_zh, top1_zh)
    nutrition = estimate_calories(top1_en, serving_g=serving_g)

    return {
        "top3": [[zh, round(p, 4)] for zh, p in top3],
        "nutrition": nutrition,
        "low_confidence": low_conf,
        "predicted_en": top1_en,
        "predicted_zh": top1_zh,
        "confidence": round(top1_prob, 4),
    }
