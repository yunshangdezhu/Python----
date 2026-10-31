#!/usr/bin/env python3
"""Validate nutrition_db.json against classes.txt."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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

NUMERIC_FIELDS = ["kcal_per_100g", "protein_g", "fat_g", "carbs_g"]


def main() -> int:
    classes_path = PROJECT_ROOT / "configs" / "classes.txt"
    db_path = PROJECT_ROOT / "configs" / "nutrition_db.json"

    if not classes_path.exists():
        print(f"ERROR: {classes_path} not found", file=sys.stderr)
        return 1
    if not db_path.exists():
        print(f"ERROR: {db_path} not found", file=sys.stderr)
        return 1

    classes = [l.strip() for l in classes_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    db = json.loads(db_path.read_text(encoding="utf-8"))

    errors: list[str] = []

    # 1. classes consistency
    db_keys = set(db.keys())
    class_set = set(classes)
    for c in classes:
        if c not in db_keys:
            errors.append(f"class '{c}' in classes.txt but missing from nutrition_db.json")
    for c in db_keys:
        if c not in class_set:
            errors.append(f"class '{c}' in nutrition_db.json but missing from classes.txt")

    # 2. field completeness and positivity
    for key, entry in db.items():
        for field in REQUIRED_FIELDS:
            if field not in entry:
                errors.append(f"'{key}' missing field '{field}'")
        for nf in NUMERIC_FIELDS:
            if nf in entry:
                try:
                    v = float(entry[nf])
                    if v < 0:
                        errors.append(f"'{key}'.{nf} must be >= 0, got {v}")
                except (TypeError, ValueError):
                    errors.append(f"'{key}'.{nf} is not numeric")
        if "typical_serving_g" in entry:
            try:
                v = float(entry["typical_serving_g"])
                if v <= 0:
                    errors.append(f"'{key}'.typical_serving_g must be > 0, got {v}")
            except (TypeError, ValueError):
                errors.append(f"'{key}'.typical_serving_g is not numeric")

    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"OK: {len(classes)} classes validated. All fields present, numeric values non-negative.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
