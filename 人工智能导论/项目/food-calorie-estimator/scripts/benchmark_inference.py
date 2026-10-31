#!/usr/bin/env python3
"""Benchmark single-image inference latency (CPU/GPU)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_topk
from src.utils import MODELS_DIR, OUTPUTS_DIR, get_device


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark inference latency")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    model_path = MODELS_DIR / "best_model.pth"
    if not model_path.exists():
        print(f"ERROR: model not found at {model_path}. Train first.", file=sys.stderr)
        return 1

    device = get_device()
    # Random 224x224 test image
    rng = np.random.default_rng(42)
    img = Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))

    # Warmup
    for _ in range(args.warmup):
        predict_topk(img)

    latencies = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        predict_topk(img)
        latencies.append((time.perf_counter() - t0) * 1000)

    lat = np.array(latencies)
    result = {
        "device": str(device),
        "runs": args.runs,
        "mean_ms": round(float(lat.mean()), 2),
        "p50_ms": round(float(np.percentile(lat, 50)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "min_ms": round(float(lat.min()), 2),
        "max_ms": round(float(lat.max()), 2),
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / "inference_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print(f"Saved -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
