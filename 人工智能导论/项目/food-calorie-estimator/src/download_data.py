"""Download Food-101 dataset into data/raw/."""

from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import logging
import sys
from pathlib import Path

from src.utils import RAW_DIR, ensure_dirs, setup_logging

logger = logging.getLogger(__name__)

FOOD101_URL = "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
FOOD101_URL_MIRROR = "https://www.robots.ox.ac.uk/~vgg/data/food/food-101.tar.gz"


def download_food101(dest: Path | None = None, quick: bool = False) -> None:
    """Download Food-101 via torchvision; fall back to manual instructions.

    Args:
        dest: Target directory (default data/raw).
        quick: If True, only note that a subset will be used later (no extra download).
    """
    dest = dest or RAW_DIR
    ensure_dirs(dest)

    # Check if already present
    food101_dir = dest / "food-101"
    meta_dir = food101_dir / "meta"
    if meta_dir.exists() and (meta_dir / "train.txt").exists():
        logger.info("Food-101 already present at %s — skipping download.", food101_dir)
        return

    try:
        from torchvision.datasets import Food101

        logger.info("Downloading Food-101 to %s ...", dest)
        Food101(root=str(dest), split="train", download=True)
        Food101(root=str(dest), split="test", download=True)
        logger.info("Food-101 download complete.")
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        logger.error(
            "Manual download options:\n"
            "  1) Direct link: %s\n"
            "  2) Mirror: %s\n"
            "  3) Place food-101.tar.gz into %s and extract so that\n"
            "     %s/meta/train.txt exists.\n",
            FOOD101_URL,
            FOOD101_URL_MIRROR,
            dest,
            food101_dir,
        )
        raise SystemExit(1) from exc

    if quick:
        logger.info("Quick mode: later preprocessing will use a 20-class subset only.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Food-101 dataset")
    parser.add_argument("--quick", action="store_true", help="mark for subset usage")
    parser.add_argument("--dest", type=Path, default=RAW_DIR, help="destination directory")
    args = parser.parse_args()

    setup_logging()
    download_food101(dest=args.dest, quick=args.quick)


if __name__ == "__main__":
    main()
