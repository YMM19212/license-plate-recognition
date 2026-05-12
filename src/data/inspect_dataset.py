"""Inspect dataset structure and infer annotation format."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.image_ops import ANN_EXTS, IMAGE_EXTS, extract_plate_from_filename, list_images, parse_ccpd_filename, safe_imread
from src.utils.logger import setup_logger

SPLITS = ("train", "val", "test")


def collect_split_stats(split_dir: Path, sample_size: int) -> dict:
    """Collect image, annotation and dimension statistics for one split."""
    images = list_images(split_dir)
    files = [p for p in split_dir.rglob("*") if p.is_file()] if split_dir.exists() else []
    suffix_counts = Counter(p.suffix.lower() for p in images)
    ann_counts = Counter(p.suffix.lower() for p in files if p.suffix.lower() in ANN_EXTS)
    yolo_txt = 0
    ccpd_count = 0
    filename_plate_count = 0
    sizes: list[tuple[int, int]] = []

    image_stems = {p.with_suffix("").as_posix() for p in images}
    for p in files:
        if p.suffix.lower() == ".txt" and p.with_suffix("").as_posix() in image_stems:
            yolo_txt += 1

    for img_path in images:
        if parse_ccpd_filename(img_path):
            ccpd_count += 1
        if extract_plate_from_filename(img_path):
            filename_plate_count += 1

    sampled = random.sample(images, min(sample_size, len(images))) if images else []
    for img_path in sampled:
        img = safe_imread(img_path)
        if img is not None:
            h, w = img.shape[:2]
            sizes.append((w, h))

    return {
        "images": images,
        "image_count": len(images),
        "suffix_counts": suffix_counts,
        "ann_counts": ann_counts,
        "yolo_txt": yolo_txt,
        "ccpd_count": ccpd_count,
        "filename_plate_count": filename_plate_count,
        "sizes": sizes,
    }


def infer_dataset_type(stats: dict[str, dict]) -> tuple[str, list[str]]:
    """Infer whether the dataset resembles detection, OCR or unknown data."""
    total_images = sum(s["image_count"] for s in stats.values())
    total_yolo = sum(s["yolo_txt"] for s in stats.values())
    total_ccpd = sum(s["ccpd_count"] for s in stats.values())
    total_plate_names = sum(s["filename_plate_count"] for s in stats.values())
    reasons: list[str] = []

    if total_images == 0:
        return "unknown", ["未发现图片文件"]
    if total_yolo >= max(1, int(0.8 * total_images)):
        reasons.append("大多数图片存在同名 YOLO txt")
        return "YOLO detection dataset", reasons
    if total_ccpd >= max(1, int(0.8 * total_images)):
        reasons.append("大多数图片符合 CCPD 文件名格式，包含 bbox、四角点和车牌文本编码")
        return "raw CCPD images with filename labels", reasons
    if total_plate_names >= max(1, int(0.8 * total_images)):
        reasons.append("大多数文件名可提取车牌文本")
        return "OCR or raw images with filename plate labels", reasons
    return "unknown or mixed format", ["未发现稳定的同名 YOLO txt、CCPD 文件名或车牌文本标签"]


def render_report(dataset_dir: Path, stats: dict[str, dict], dataset_type: str, reasons: list[str]) -> str:
    """Render a markdown report for the dataset."""
    total_images = sum(s["image_count"] for s in stats.values())
    has_yolo = sum(s["yolo_txt"] for s in stats.values()) > 0
    has_plate_text = sum(s["filename_plate_count"] for s in stats.values()) > 0
    has_ccpd_points = sum(s["ccpd_count"] for s in stats.values()) > 0
    needs_standard = not (dataset_dir / "images").exists() or not (dataset_dir / "labels").exists()

    lines = [
        "# Dataset Inspection Report",
        "",
        f"- Dataset root: `{dataset_dir}`",
        f"- Total images: `{total_images}`",
        f"- Inferred type: `{dataset_type}`",
        f"- YOLO txt exists: `{has_yolo}`",
        f"- Plate text label exists: `{has_plate_text}`",
        f"- CCPD bbox/four-point annotation exists: `{has_ccpd_points}`",
        f"- Need to generate standard images/labels structure: `{needs_standard}`",
        "",
        "## Evidence",
    ]
    lines.extend(f"- {r}" for r in reasons)
    lines.append("")

    for split, s in stats.items():
        sizes = s["sizes"]
        size_text = "none"
        if sizes:
            widths = [w for w, _ in sizes]
            heights = [h for _, h in sizes]
            size_text = f"sampled={len(sizes)}, width={min(widths)}-{max(widths)}, height={min(heights)}-{max(heights)}"
        lines.extend(
            [
                f"## Split: {split}",
                f"- Image count: `{s['image_count']}`",
                f"- Image suffixes: `{dict(s['suffix_counts'])}`",
                f"- Annotation suffixes: `{dict(s['ann_counts'])}`",
                f"- Same-stem YOLO txt count: `{s['yolo_txt']}`",
                f"- CCPD filename parse count: `{s['ccpd_count']}`",
                f"- Filename plate text count: `{s['filename_plate_count']}`",
                f"- Image size distribution: `{size_text}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Recommended Next Steps",
            "- Run `python src/data/build_yolo_dataset.py --dataset dataset --output dataset/yolo` to generate YOLO labels from CCPD filenames when txt labels are absent.",
            "- Run `python src/data/build_ocr_dataset.py --dataset dataset --output outputs/crops` to generate cropped OCR training images and label files.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect plate recognition dataset structure.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Dataset root containing train/val/test.")
    parser.add_argument("--output", type=Path, default=Path("dataset_report.md"), help="Markdown report path.")
    parser.add_argument("--sample-size", type=int, default=20, help="Images sampled per split for size statistics.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    logger = setup_logger("inspect_dataset")
    stats = {}
    for split in SPLITS:
        split_dir = args.dataset / split
        logger.info("Scanning %s", split_dir)
        stats[split] = collect_split_stats(split_dir, args.sample_size)

    dataset_type, reasons = infer_dataset_type(stats)
    report = render_report(args.dataset, stats, dataset_type, reasons)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    logger.info("Report saved to %s", args.output)
    logger.info("Inferred dataset type: %s", dataset_type)


if __name__ == "__main__":
    main()

