"""Perspective rectification for four-point plate annotations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rectification.resize_pad import resize_pad
from src.utils.image_ops import parse_ccpd_filename, safe_imread, safe_imwrite
from src.utils.logger import setup_logger


def order_points(points: list[tuple[int, int]] | np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError("four_points must have shape (4, 2)")
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    rect[1] = pts[np.argmin(diffs)]
    rect[3] = pts[np.argmax(diffs)]
    return rect


def rectify_plate_by_points(
    image: np.ndarray,
    four_points: list[tuple[int, int]] | np.ndarray,
    target_size: tuple[int, int] = (160, 48),
) -> np.ndarray:
    """Warp a plate region by four corner points and resize/pad it."""
    target_w, target_h = target_size
    rect = order_points(four_points)
    dst = np.array(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (target_w, target_h), flags=cv2.INTER_LINEAR)
    return resize_pad(warped, target_size=target_size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rectify one CCPD image using filename four-point annotation.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=48)
    args = parser.parse_args()

    logger = setup_logger("perspective")
    image = safe_imread(args.image)
    ann = parse_ccpd_filename(args.image)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {args.image}")
    if ann is None:
        raise ValueError(f"No CCPD four-point annotation found in filename: {args.image}")
    out = rectify_plate_by_points(image, ann.points, (args.width, args.height))
    safe_imwrite(args.output, out)
    logger.info("Saved %s", args.output)


if __name__ == "__main__":
    main()

