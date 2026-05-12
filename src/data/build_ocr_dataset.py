"""Build cropped OCR dataset and label files from CCPD filenames."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rectification.perspective import rectify_plate_by_points
from src.rectification.resize_pad import resize_pad
from src.utils.image_ops import clamp_bbox, extract_plate_from_filename, list_images, parse_ccpd_filename, safe_imread, safe_imwrite
from src.utils.logger import setup_logger

SPLITS = ("train", "val", "test")


def crop_from_annotation(img_path: Path, use_perspective: bool, target_size: tuple[int, int]) -> tuple[object, str] | tuple[None, None]:
    """Crop one plate image and return crop plus text label."""
    image = safe_imread(img_path)
    if image is None:
        return None, None
    h, w = image.shape[:2]
    ccpd = parse_ccpd_filename(img_path)
    label = extract_plate_from_filename(img_path)
    if not label:
        return None, None

    if ccpd and use_perspective:
        crop = rectify_plate_by_points(image, ccpd.points, target_size=target_size)
        return crop, label
    if ccpd:
        x1, y1, x2, y2 = clamp_bbox(ccpd.bbox, w, h, pad=2)
        crop = image[y1:y2, x1:x2]
        return resize_pad(crop, target_size=target_size), label
    return resize_pad(image, target_size=target_size), label


def build_split(dataset: Path, output: Path, split: str, use_perspective: bool, target_size: tuple[int, int]) -> int:
    """Build OCR crops and label index for one split."""
    crop_dir = output / split
    crop_dir.mkdir(parents=True, exist_ok=True)
    label_file = output / f"{split}_labels.txt"
    rows: list[str] = []
    count = 0
    for img_path in list_images(dataset / split):
        crop, label = crop_from_annotation(img_path, use_perspective, target_size)
        if crop is None or not label:
            continue
        dst = crop_dir / f"{img_path.stem}.jpg"
        if safe_imwrite(dst, crop):
            rows.append(f"{dst.as_posix()}\t{label}")
            count += 1
    label_file.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OCR crop dataset from plate images.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("outputs/crops"))
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--perspective", action="store_true", help="Use CCPD four-point perspective rectification.")
    args = parser.parse_args()

    logger = setup_logger("build_ocr_dataset")
    for split in SPLITS:
        count = build_split(args.dataset, args.output, split, args.perspective, (args.width, args.height))
        logger.info("%s: crops=%d", split, count)
    logger.info("OCR crops written to %s", args.output)


if __name__ == "__main__":
    main()

