"""Tests for nutrition database."""

import pytest

from src.nutrition import REQUIRED_FIELDS, estimate_calories, get_food_info, load_nutrition_db
from src.labels import CLASSES


def test_db_loads():
    db = load_nutrition_db()
    assert len(db) == len(CLASSES)


def test_all_classes_present():
    db = load_nutrition_db()
    for cls in CLASSES:
        assert cls in db, f"missing class: {cls}"


def test_fields_complete():
    db = load_nutrition_db()
    for key, entry in db.items():
        for field in REQUIRED_FIELDS:
            assert field in entry, f"'{key}' missing '{field}'"


def test_numeric_positive():
    db = load_nutrition_db()
    for key, entry in db.items():
        for nf in ("kcal_per_100g", "protein_g", "fat_g", "carbs_g"):
            assert float(entry[nf]) >= 0
        assert float(entry["typical_serving_g"]) > 0


def test_estimate_default_serving():
    result = estimate_calories("pizza")
    assert result["serving_g"] == 200
    assert result["total_kcal"] == pytest.approx(266 * 2, rel=0.01)


def test_estimate_custom_serving():
    result = estimate_calories("hamburger", serving_g=100)
    assert result["serving_g"] == 100
    assert result["total_kcal"] == pytest.approx(254, rel=0.01)


def test_invalid_serving_raises():
    with pytest.raises(ValueError):
        estimate_calories("pizza", serving_g=0)
    with pytest.raises(ValueError):
        estimate_calories("pizza", serving_g=-5)


def test_unknown_class_raises():
    with pytest.raises(KeyError):
        get_food_info("not_a_food")
