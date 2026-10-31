"""Nutrition database loader and calorie estimation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils import CONFIG_DIR, load_json

REQUIRED_FIELDS = [
    "en_name",
    "zh_name",
    "kcal_per_100g",
    "protein_g",
    "fat_g",
    "carbs_g",
    "typical_serving_g",
    "serving_desc",
    "health_tip",
    "source",
]


def load_nutrition_db(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load nutrition database from JSON.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if any required field is missing.
    """
    path = path or (CONFIG_DIR / "nutrition_db.json")
    if not path.exists():
        raise FileNotFoundError(f"nutrition db not found: {path}")

    data = load_json(path)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"nutrition db must be a non-empty object: {path}")

    errors: List[str] = []
    for key, entry in data.items():
        for field in REQUIRED_FIELDS:
            if field not in entry:
                errors.append(f"  - class '{key}' missing field '{field}'")
        for num_field in ("kcal_per_100g", "protein_g", "fat_g", "carbs_g", "typical_serving_g"):
            if num_field in entry:
                try:
                    val = float(entry[num_field])
                    if val < 0:
                        errors.append(f"  - class '{key}' field '{num_field}' must be >= 0, got {val}")
                    if num_field == "typical_serving_g" and val <= 0:
                        errors.append(f"  - class '{key}' field '{num_field}' must be > 0, got {val}")
                except (TypeError, ValueError):
                    errors.append(f"  - class '{key}' field '{num_field}' is not numeric")

    if errors:
        raise ValueError("nutrition_db validation failed:\n" + "\n".join(errors))
    return data


def get_food_info(en_name: str) -> Dict[str, Any]:
    """Return nutrition entry for an English class name.

    Raises:
        KeyError: if the class is not in the database.
    """
    db = load_nutrition_db()
    if en_name not in db:
        available = ", ".join(sorted(db.keys()))
        raise KeyError(f"Unknown food class '{en_name}'. Available: {available}")
    return dict(db[en_name])


def estimate_calories(en_name: str, serving_g: Optional[float] = None) -> Dict[str, Any]:
    """Estimate total calories and macros for a given serving.

    Args:
        en_name: English class name (must exist in nutrition DB).
        serving_g: Serving size in grams. If None, uses typical_serving_g.

    Returns:
        Dict with kcal_per_100g, serving_g, total_kcal, protein_g, fat_g,
        carbs_g (totals for the serving), and health_tip.

    Raises:
        ValueError: if serving_g is not positive.
        KeyError: if en_name is unknown.
    """
    info = get_food_info(en_name)

    if serving_g is None:
        serving_g = float(info["typical_serving_g"])
    else:
        serving_g = float(serving_g)
        if serving_g <= 0:
            raise ValueError(f"serving_g must be > 0, got {serving_g}")

    scale = serving_g / 100.0
    return {
        "en_name": info["en_name"],
        "zh_name": info["zh_name"],
        "kcal_per_100g": float(info["kcal_per_100g"]),
        "serving_g": serving_g,
        "serving_desc": info["serving_desc"],
        "total_kcal": round(float(info["kcal_per_100g"]) * scale, 1),
        "protein_g": round(float(info["protein_g"]) * scale, 1),
        "fat_g": round(float(info["fat_g"]) * scale, 1),
        "carbs_g": round(float(info["carbs_g"]) * scale, 1),
        "health_tip": info["health_tip"],
        "source": info["source"],
    }
