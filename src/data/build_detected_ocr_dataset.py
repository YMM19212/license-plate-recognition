"""Build OCR datasets from detector-predicted plate boxes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rectification.resize_pad import resize_pad
from src.utils.device import resolve_yolo_device
from src.utils.image_ops import clamp_bbox, extract_plate_from_filename, list_images, parse_ccpd_filename, safe_imread, safe_imwrite
from src.utils.logger import setup_logger

SPLITS = ("train", "val", "test")


def bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute IoU between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def extract_detections(result) -> list[dict[str, float | list[float]]]:
    """Convert one Ultralytics result into plain detection dicts."""
    detections: list[dict[str, float | list[float]]] = []
    if result.boxes is None:
        return detections
    for box in result.boxes:
        xyxy = [float(x) for x in box.xyxy[0].detach().cpu().tolist()]
        conf = float(box.conf[0].detach().cpu().item()) if box.conf is not None else 0.0
        detections.append({"xyxy": xyxy, "confidence": conf})
    detections.sort(key=lambda item: float(item["confidence"]), reverse=True)
    return detections


def select_detection(
    detections: list[dict[str, float | list[float]]],
    gt_bbox: tuple[int, int, int, int] | None,
) -> tuple[dict[str, float | list[float]] | None, float]:
    """Select the detection most aligned with the ground-truth bbox when available."""
    if not detections:
        return None, 0.0
    if gt_bbox is None:
        return detections[0], 0.0

    best_det = detections[0]
    best_iou = -1.0
    for det in detections:
        det_bbox = tuple(int(round(v)) for v in det["xyxy"])  # type: ignore[arg-type]
        iou = bbox_iou(det_bbox, gt_bbox)
        if iou > best_iou or (iou == best_iou and float(det["confidence"]) > float(best_det["confidence"])):
            best_det = det
            best_iou = iou
    return best_det, max(0.0, best_iou)


def render_report(summary: dict[str, object]) -> str:
    """Render a compact markdown summary."""
    lines = [
        "# Detected OCR Dataset Report",
        "",
        f"- Dataset root: `{summary['dataset_root']}`",
        f"- Detector weight: `{summary['det_weight']}`",
        f"- Output root: `{summary['output_root']}`",
        f"- Confidence threshold: `{summary['conf']}`",
        f"- Fallback mode: `{summary['fallback']}`",
        "",
        "| Split | Images | Crops | Detection Hits | GT Fallbacks | Skipped | Detection Recall | Mean IoU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in SPLITS:
        stats = summary["splits"][split]  # type: ignore[index]
        lines.append(
            f"| {split} | {stats['images']} | {stats['crops']} | {stats['detection_hits']} | "
            f"{stats['gt_fallbacks']} | {stats['skipped']} | {stats['detection_recall']:.4f} | {stats['mean_iou']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OCR crop datasets from detector-predicted boxes.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--det-weight", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/crops_detected"))
    parser.add_argument("--report", type=Path, default=Path("outputs/reports/detected_ocr_dataset_report.md"))
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/reports/detected_ocr_dataset_summary.json"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--pad", type=int, default=2)
    parser.add_argument("--fallback", choices=("skip", "gt"), default="gt")
    args = parser.parse_args()

    logger = setup_logger("build_detected_ocr_dataset")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Please install ultralytics: pip install -r requirements.txt") from exc

    if not args.det_weight.exists():
        raise FileNotFoundError(f"Detector weight not found: {args.det_weight}")

    model = YOLO(str(args.det_weight))
    yolo_device = resolve_yolo_device(args.device)
    summary: dict[str, object] = {
        "dataset_root": args.dataset.as_posix(),
        "det_weight": args.det_weight.as_posix(),
        "output_root": args.output.as_posix(),
        "conf": args.conf,
        "fallback": args.fallback,
        "splits": {},
    }

    for split in SPLITS:
        split_dir = args.dataset / split
        images = list_images(split_dir)
        crop_dir = args.output / split
        label_file = args.output / f"{split}_labels.txt"
        crop_dir.mkdir(parents=True, exist_ok=True)
        rows: list[str] = []
        detection_hits = 0
        gt_fallbacks = 0
        skipped = 0
        multi_detections = 0
        iou_values: list[float] = []

        if not images:
            label_file.write_text("", encoding="utf-8")
            summary["splits"][split] = {  # type: ignore[index]
                "images": 0,
                "crops": 0,
                "detection_hits": 0,
                "gt_fallbacks": 0,
                "skipped": 0,
                "multiple_detections": 0,
                "detection_recall": 0.0,
                "mean_iou": 0.0,
            }
            continue

        results = model.predict(
            source=str(split_dir),
            imgsz=args.imgsz,
            conf=args.conf,
            device=yolo_device,
            verbose=False,
            stream=True,
            batch=args.batch_size,
        )

        for result in results:
            img_path = Path(result.path)
            image = safe_imread(img_path)
            if image is None:
                logger.warning("Failed to read %s", img_path)
                skipped += 1
                continue
            h, w = image.shape[:2]
            ann = parse_ccpd_filename(img_path)
            gt_bbox = ann.bbox if ann else None
            label = extract_plate_from_filename(img_path)
            if not label:
                skipped += 1
                continue

            detections = extract_detections(result)
            if len(detections) > 1:
                multi_detections += 1
            chosen, best_iou = select_detection(detections, gt_bbox)

            source_type = "det"
            bbox: tuple[int, int, int, int] | None = None
            if chosen is not None:
                bbox = clamp_bbox(chosen["xyxy"], w, h, pad=args.pad)  # type: ignore[arg-type]
                detection_hits += 1
                iou_values.append(best_iou)
            elif args.fallback == "gt" and gt_bbox is not None:
                bbox = clamp_bbox(gt_bbox, w, h, pad=args.pad)
                gt_fallbacks += 1
                source_type = "gt_fallback"
            else:
                skipped += 1
                continue

            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                skipped += 1
                continue
            crop = resize_pad(image[y1:y2, x1:x2], (args.width, args.height))
            out_path = crop_dir / f"{img_path.stem}.jpg"
            if not safe_imwrite(out_path, crop):
                skipped += 1
                continue
            rows.append(f"{out_path.as_posix()}\t{label}")
            logger.info("%s split=%s source=%s detections=%d iou=%.4f", img_path.name, split, source_type, len(detections), best_iou)

        label_file.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        split_summary = {
            "images": len(images),
            "crops": len(rows),
            "detection_hits": detection_hits,
            "gt_fallbacks": gt_fallbacks,
            "skipped": skipped,
            "multiple_detections": multi_detections,
            "detection_recall": detection_hits / len(images) if images else 0.0,
            "mean_iou": sum(iou_values) / len(iou_values) if iou_values else 0.0,
        }
        summary["splits"][split] = split_summary  # type: ignore[index]
        logger.info(
            "%s images=%d crops=%d det_hits=%d gt_fallbacks=%d skipped=%d recall=%.4f mean_iou=%.4f",
            split,
            split_summary["images"],
            split_summary["crops"],
            split_summary["detection_hits"],
            split_summary["gt_fallbacks"],
            split_summary["skipped"],
            split_summary["detection_recall"],
            split_summary["mean_iou"],
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(summary), encoding="utf-8")
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved report to %s", args.report)
    logger.info("Saved summary to %s", args.summary_json)


if __name__ == "__main__":
    main()
