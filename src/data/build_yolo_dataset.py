"""Build an Ultralytics YOLO dataset from YOLO txt or CCPD filenames."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.image_ops import list_images, parse_ccpd_filename, safe_imread, yolo_line_from_bbox
from src.utils.logger import setup_logger

SPLITS = ("train", "val", "test")


def build_split(dataset: Path, output: Path, split: str, copy_images: bool = True) -> tuple[int, int]:
    """Build one YOLO split and return image/label counts."""
    image_out = output / "images" / split
    label_out = output / "labels" / split
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    image_count = 0
    label_count = 0
    for img_path in list_images(dataset / split):
        dst_img = image_out / img_path.name
        if copy_images:
            shutil.copy2(img_path, dst_img)
        elif not dst_img.exists():
            try:
                dst_img.symlink_to(img_path.resolve())
            except OSError:
                shutil.copy2(img_path, dst_img)
        image_count += 1

        same_stem_txt = img_path.with_suffix(".txt")
        label_path = label_out / f"{img_path.stem}.txt"
        if same_stem_txt.exists():
            shutil.copy2(same_stem_txt, label_path)
            label_count += 1
            continue

        ccpd = parse_ccpd_filename(img_path)
        if ccpd:
            image = safe_imread(img_path)
            if image is None:
                continue
            label_path.write_text(yolo_line_from_bbox(ccpd.bbox, image.shape) + "\n", encoding="utf-8")
            label_count += 1
        else:
            label_path.write_text("", encoding="utf-8")

    return image_count, label_count


def write_data_yaml(output: Path) -> None:
    """Write Ultralytics data.yaml inside the generated dataset."""
    content = "\n".join(
        [
            f"path: {output.as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "names:",
            "  0: plate",
            "",
        ]
    )
    (output / "data.yaml").write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate YOLO images/labels structure.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("dataset/yolo"))
    parser.add_argument("--symlink", action="store_true", help="Symlink images instead of copying when possible.")
    args = parser.parse_args()

    logger = setup_logger("build_yolo_dataset")
    for split in SPLITS:
        image_count, label_count = build_split(args.dataset, args.output, split, copy_images=not args.symlink)
        logger.info("%s: images=%d labels=%d", split, image_count, label_count)
    write_data_yaml(args.output)
    logger.info("YOLO dataset written to %s", args.output)


if __name__ == "__main__":
    main()

