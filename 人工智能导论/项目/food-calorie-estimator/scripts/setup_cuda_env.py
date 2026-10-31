#!/usr/bin/env python3
"""Auto-configure CUDA-enabled PyTorch for the detected GPU."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = PROJECT_ROOT / "outputs"


def detect_nvidia_gpu() -> dict:
    """Query nvidia-smi for GPU info."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
        )
        lines = [l.strip() for l in out.strip().splitlines() if l.strip()]
        gpus = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append({
                    "name": parts[0],
                    "driver": parts[1],
                    "memory": parts[2],
                    "compute_cap": parts[3],
                })
        return {"ok": True, "gpus": gpus}
    except Exception as exc:
        # Try WMI fallback on Windows
        if platform.system() == "Windows":
            try:
                out = subprocess.check_output(
                    ["powershell", "-Command", "Get-CimInstance Win32_VideoController | Where-Object {$_.Name -like '*NVIDIA*'} | Select-Object Name,DriverVersion | ConvertTo-Json"],
                    text=True,
                    timeout=15,
                )
                data = json.loads(out)
                if isinstance(data, dict):
                    data = [data]
                return {"ok": True, "gpus": [{"name": d.get("Name",""), "driver": d.get("DriverVersion",""), "memory": "?", "compute_cap": "?"} for d in data]}
            except Exception:
                pass
        return {"ok": False, "error": str(exc), "gpus": []}


def detect_cuda_torch() -> dict:
    try:
        import torch
        return {
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        }
    except ImportError:
        return {"torch_version": None, "cuda_available": False}


def main() -> int:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    gpu_info = detect_nvidia_gpu()
    log_lines.append(f"GPU detection: {json.dumps(gpu_info, ensure_ascii=False)}")
    logger.info("GPU: %s", gpu_info)

    torch_info = detect_cuda_torch()
    log_lines.append(f"Torch: {json.dumps(torch_info, ensure_ascii=False)}")
    logger.info("Torch: %s", torch_info)

    python_version = sys.version
    log_lines.append(f"Python: {python_version}")
    logger.info("Python: %s", python_version)

    # Determine desired CUDA wheel
    if gpu_info.get("ok") and gpu_info.get("gpus"):
        # Blackwell (50xx) needs cu128+
        gpu_name = gpu_info["gpus"][0].get("name", "")
        if "50" in gpu_name or "Blackwell" in gpu_name:
            index_url = "https://download.pytorch.org/whl/cu128"
        else:
            index_url = "https://download.pytorch.org/whl/cu121"
    else:
        index_url = "https://download.pytorch.org/whl/cu128"

    if not torch_info.get("cuda_available"):
        logger.warning("CUDA not available in current torch. Attempting install from %s", index_url)
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                "torch", "torchvision",
                "--index-url", index_url,
            ])
            torch_info = detect_cuda_torch()
            log_lines.append(f"After install: {json.dumps(torch_info, ensure_ascii=False)}")
        except Exception as exc:
            logger.error("Install failed: %s", exc)
            log_lines.append(f"Install error: {exc}")
            logger.info("Manual install command:")
            logger.info("  pip install torch torchvision --index-url %s", index_url)

    # Save env info
    env_info = {
        "python": python_version,
        "platform": platform.platform(),
        "gpu": gpu_info,
        "torch": torch_info,
        "index_url": index_url,
    }
    (OUTPUTS / "env_info.json").write_text(json.dumps(env_info, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUTPUTS / "setup_cuda_env.log").write_text("\n".join(log_lines), encoding="utf-8")

    if torch_info.get("cuda_available"):
        logger.info("SUCCESS: CUDA available on %s", torch_info.get("gpu_name"))
        return 0
    else:
        logger.warning("CUDA still not available — CPU mode will be used.")
        return 0  # not fatal


if __name__ == "__main__":
    sys.exit(main())
