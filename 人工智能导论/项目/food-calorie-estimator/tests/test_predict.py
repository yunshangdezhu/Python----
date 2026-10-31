"""Tests for predict module (requires trained model or random weights fallback)."""

import numpy as np
import pytest
from PIL import Image

from src.utils import MODELS_DIR


def _has_model() -> bool:
    return (MODELS_DIR / "best_model.pth").exists()


@pytest.mark.skipif(not _has_model(), reason="best_model.pth not trained yet")
def test_predict_topk_returns_three():
    from src.predict import predict_topk

    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    results = predict_topk(img, k=3)
    assert len(results) == 3
    for zh, prob in results:
        assert isinstance(zh, str)
        assert 0.0 <= prob <= 1.0


@pytest.mark.skipif(not _has_model(), reason="best_model.pth not trained yet")
def test_predict_and_estimate():
    from src.predict import predict_and_estimate

    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    result = predict_and_estimate(img)
    assert "top3" in result
    assert "nutrition" in result
    assert "low_confidence" in result
    assert result["nutrition"]["serving_g"] > 0
