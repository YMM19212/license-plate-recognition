"""Image and CCPD filename utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ANN_EXTS = {".txt", ".json", ".xml", ".csv"}

CCPD_PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁",
    "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
]
CCPD_ALPHABETS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "U",
    "V", "W", "X", "Y", "Z",
]
CCPD_ADS = CCPD_ALPHABETS + [str(i) for i in range(10)]


@dataclass(frozen=True)
class CCPDAnnotation:
    """Parsed metadata embedded in a CCPD image filename."""

    bbox: tuple[int, int, int, int]
    points: list[tuple[int, int]]
    plate_text: str
    raw_plate_indices: list[int]


def list_images(root: Path) -> list[Path]:
    """Return all images under a directory."""
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def safe_imread(path: Path) -> np.ndarray | None:
    """Read an image from a possibly non-ASCII path."""
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def safe_imwrite(path: Path, image: np.ndarray) -> bool:
    """Write an image to a possibly non-ASCII path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def parse_point(text: str) -> tuple[int, int]:
    """Parse a CCPD point encoded as x&y."""
    x, y = text.split("&")
    return int(float(x)), int(float(y))


def parse_ccpd_filename(path: Path) -> CCPDAnnotation | None:
    """Parse bbox, four points and plate text from a CCPD filename.

    CCPD filenames are generally encoded as:
    area-tilt-bbox-points-plate-brightness-blur.jpg
    """
    stem = path.stem
    parts = stem.split("-")
    if len(parts) < 5:
        return None
    try:
        left_top, right_bottom = parts[2].split("_")
        x1, y1 = parse_point(left_top)
        x2, y2 = parse_point(right_bottom)
        bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

        points = [parse_point(p) for p in parts[3].split("_")]
        if len(points) != 4:
            return None

        indices = [int(x) for x in parts[4].split("_") if x != ""]
        if len(indices) < 2:
            return None
        chars: list[str] = []
        chars.append(CCPD_PROVINCES[indices[0]] if 0 <= indices[0] < len(CCPD_PROVINCES) else "?")
        chars.append(CCPD_ALPHABETS[indices[1]] if 0 <= indices[1] < len(CCPD_ALPHABETS) else "?")
        for idx in indices[2:]:
            chars.append(CCPD_ADS[idx] if 0 <= idx < len(CCPD_ADS) else "?")
        plate = "".join(chars)
        if "?" in plate:
            return None
        return CCPDAnnotation(bbox=bbox, points=points, plate_text=plate, raw_plate_indices=indices)
    except Exception:
        return None


def extract_plate_from_filename(path: Path) -> str | None:
    """Extract a readable plate label from common filename conventions."""
    ccpd = parse_ccpd_filename(path)
    if ccpd:
        return ccpd.plate_text
    candidates = re.findall(r"[\u4e00-\u9fff][A-Z][A-Z0-9]{5,6}", path.stem.upper())
    return candidates[0] if candidates else None


def yolo_line_from_bbox(bbox: tuple[int, int, int, int], image_shape: tuple[int, int, int]) -> str:
    """Convert an xyxy bbox to one YOLO detection label line."""
    h, w = image_shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    cx = ((x1 + x2) / 2) / w
    cy = ((y1 + y2) / 2) / h
    bw = max(1, x2 - x1) / w
    bh = max(1, y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def clamp_bbox(bbox: Iterable[float], width: int, height: int, pad: int = 0) -> tuple[int, int, int, int]:
    """Clamp xyxy bbox to image boundaries."""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    return (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(width, x2 + pad),
        min(height, y2 + pad),
    )


def expand_bbox(
    bbox: Iterable[float],
    width: int,
    height: int,
    pad_x_ratio: float = 0.0,
    pad_y_ratio: float = 0.0,
    min_pad_x: int = 0,
    min_pad_y: int = 0,
) -> tuple[int, int, int, int]:
    """Expand an xyxy bbox by relative padding and clamp to image boundaries."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = max(float(min_pad_x), bw * pad_x_ratio)
    pad_y = max(float(min_pad_y), bh * pad_y_ratio)
    return clamp_bbox((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height)


def expand_bbox_sides(
    bbox: Iterable[float],
    width: int,
    height: int,
    left_ratio: float = 0.0,
    right_ratio: float = 0.0,
    top_ratio: float = 0.0,
    bottom_ratio: float = 0.0,
    min_left: int = 0,
    min_right: int = 0,
    min_top: int = 0,
    min_bottom: int = 0,
) -> tuple[int, int, int, int]:
    """Expand an xyxy bbox with independent padding per side."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    left = max(float(min_left), bw * left_ratio)
    right = max(float(min_right), bw * right_ratio)
    top = max(float(min_top), bh * top_ratio)
    bottom = max(float(min_bottom), bh * bottom_ratio)
    return clamp_bbox((x1 - left, y1 - top, x2 + right, y2 + bottom), width, height)


def draw_label(image: np.ndarray, bbox: tuple[int, int, int, int], text: str, color: tuple[int, int, int]) -> None:
    """Draw a detection box and ASCII-safe text with OpenCV."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
