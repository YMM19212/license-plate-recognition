"""Resize plate crops with aspect-ratio preserving padding."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.image_ops import list_images, safe_imread, safe_imwrite
from src.utils.logger import setup_logger


def resize_pad(image: np.ndarray, target_size: tuple[int, int] = (160, 48), pad_value: int = 114) -> np.ndarray:
    """Resize image to target_size while preserving aspect ratio.

    Args:
        image: BGR image.
        target_size: (width, height).
        pad_value: Background value for padded area.
    """
    target_w, target_h = target_size
    if image is None or image.size == 0:
        return np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(target_w / max(1, w), target_h / max(1, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Resize and pad images to a fixed plate OCR size.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=48)
    args = parser.parse_args()

    logger = setup_logger("resize_pad")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in list_images(args.input_dir):
        image = safe_imread(path)
        if image is None:
            logger.warning("Failed to read %s", path)
            continue
        out = resize_pad(image, (args.width, args.height))
        safe_imwrite(args.output_dir / path.name, out)
        count += 1
    logger.info("Processed %d images", count)


if __name__ == "__main__":
    main()

