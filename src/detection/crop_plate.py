"""Crop plate regions from YOLO detections and generate OCR labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rectification.resize_pad import resize_pad
from src.utils.image_ops import clamp_bbox, extract_plate_from_filename, list_images, parse_ccpd_filename, safe_imread, safe_imwrite
from src.utils.logger import setup_logger


def load_detections(path: Path) -> dict[str, list[dict]]:
    """Load detections JSON as image path -> detections."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {item["image"]: item.get("detections", []) for item in data}


def detections_for_image(img_path: Path, det_map: dict[str, list[dict]]) -> list[dict]:
    """Find detections by exact or suffix path match."""
    key = img_path.as_posix()
    if key in det_map:
        return det_map[key]
    for k, v in det_map.items():
        if Path(k).name == img_path.name:
            return v
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop plate images from detections.")
    parser.add_argument("--image-dir", type=Path, default=Path("dataset/test"))
    parser.add_argument("--detections", type=Path, default=Path("outputs/detections.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/crops/test_detected"))
    parser.add_argument("--label-file", type=Path, default=Path("outputs/crops/test_detected_labels.txt"))
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--pad", type=int, default=2)
    parser.add_argument("--ccpd-fallback", action="store_true", help="Use CCPD filename bbox if detection JSON is missing/empty.")
    args = parser.parse_args()

    logger = setup_logger("crop_plate")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    det_map = load_detections(args.detections)
    rows: list[str] = []
    crop_count = 0

    for img_path in list_images(args.image_dir):
        image = safe_imread(img_path)
        if image is None:
            logger.warning("Failed to read %s", img_path)
            continue
        h, w = image.shape[:2]
        detections = detections_for_image(img_path, det_map)
        if not detections and args.ccpd_fallback:
            ann = parse_ccpd_filename(img_path)
            if ann:
                detections = [{"xyxy": list(ann.bbox), "confidence": 1.0, "class_id": 0}]
        if not detections:
            continue

        label = extract_plate_from_filename(img_path)
        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = clamp_bbox(det["xyxy"], w, h, pad=args.pad)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = image[y1:y2, x1:x2]
            crop = resize_pad(crop, (args.width, args.height))
            suffix = f"_{idx}" if len(detections) > 1 else ""
            out_path = args.output_dir / f"{img_path.stem}{suffix}.jpg"
            if safe_imwrite(out_path, crop):
                crop_count += 1
                if label:
                    rows.append(f"{out_path.as_posix()}\t{label}")

    args.label_file.parent.mkdir(parents=True, exist_ok=True)
    args.label_file.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    logger.info("Saved crops=%d to %s", crop_count, args.output_dir)
    logger.info("Saved OCR label rows=%d to %s", len(rows), args.label_file)


if __name__ == "__main__":
    main()

