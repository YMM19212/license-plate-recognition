"""End-to-end license plate detection, rectification, OCR and visualization."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.postprocess.plate_rule import correct_plate
from src.recognition.infer_crnn import load_crnn, recognize_image
from src.recognition.metrics import summarize_metrics
from src.rectification.resize_pad import resize_pad
from src.utils.image_ops import clamp_bbox, extract_plate_from_filename, list_images, safe_imread, safe_imwrite
from src.utils.logger import setup_logger


def load_font(size: int = 24) -> ImageFont.ImageFont:
    """Load a Chinese-capable font when available."""
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_result(image: np.ndarray, bbox: tuple[int, int, int, int], text: str, confidence: float) -> np.ndarray:
    """Draw bbox and recognition result on a BGR image."""
    x1, y1, x2, y2 = bbox
    vis = image.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    font = load_font(24)
    label = f"{text} {confidence:.2f}"
    text_box = draw.textbbox((0, 0), label, font=font)
    tw, th = text_box[2] - text_box[0], text_box[3] - text_box[1]
    ty = max(0, y1 - th - 8)
    draw.rectangle((x1, ty, x1 + tw + 8, ty + th + 8), fill=(0, 160, 0))
    draw.text((x1 + 4, ty + 3), label, fill=(255, 255, 255), font=font)
    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full plate recognition pipeline.")
    parser.add_argument("--image-dir", type=Path, default=Path("dataset/test"))
    parser.add_argument("--det-weight", type=Path, required=True)
    parser.add_argument("--rec-weight", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vis"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--crop-dir", type=Path, default=Path("outputs/crops/pipeline"))
    parser.add_argument("--error-dir", type=Path, default=Path("outputs/errors"))
    parser.add_argument("--report", type=Path, default=Path("outputs/reports/experiment_report.md"))
    args = parser.parse_args()

    logger = setup_logger("infer_pipeline")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Please install ultralytics: pip install -r requirements.txt") from exc

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.crop_dir.mkdir(parents=True, exist_ok=True)
    args.error_dir.mkdir(parents=True, exist_ok=True)

    det_model = YOLO(str(args.det_weight))
    rec_model = load_crnn(args.rec_weight, args.device)
    records = []
    preds_for_metrics: list[str] = []
    targets_for_metrics: list[str] = []

    for img_path in list_images(args.image_dir):
        image = safe_imread(img_path)
        if image is None:
            logger.warning("Failed to read %s", img_path)
            continue
        h, w = image.shape[:2]
        yolo_results = det_model.predict(
            source=str(img_path), imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False
        )
        result = yolo_results[0]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = [float(x) for x in box.xyxy[0].detach().cpu().tolist()]
                det_conf = float(box.conf[0].detach().cpu().item()) if box.conf is not None else 0.0
                detections.append((xyxy, det_conf))
        detections.sort(key=lambda item: item[1], reverse=True)

        vis = image.copy()
        image_records = []
        for idx, (xyxy, det_conf) in enumerate(detections):
            bbox = clamp_bbox(xyxy, w, h, pad=2)
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                continue
            crop = resize_pad(image[y1:y2, x1:x2], (160, 48))
            crop_path = args.crop_dir / f"{img_path.stem}_{idx}.jpg"
            safe_imwrite(crop_path, crop)
            raw_text, rec_conf = recognize_image(rec_model, crop, device=args.device)
            corrected = correct_plate(raw_text)
            final_conf = det_conf * rec_conf
            vis = draw_result(vis, bbox, corrected, final_conf)
            image_records.append(
                {
                    "bbox": list(bbox),
                    "det_confidence": det_conf,
                    "raw_text": raw_text,
                    "plate": corrected,
                    "rec_confidence": rec_conf,
                    "confidence": final_conf,
                    "crop": crop_path.as_posix(),
                }
            )

        out_path = args.output_dir / img_path.name
        safe_imwrite(out_path, vis)
        target = extract_plate_from_filename(img_path)
        best_pred = image_records[0]["plate"] if image_records else ""
        if target:
            preds_for_metrics.append(best_pred)
            targets_for_metrics.append(target)
            if best_pred != target:
                safe_imwrite(args.error_dir / img_path.name, vis)
        records.append(
            {
                "image": img_path.as_posix(),
                "target": target,
                "visualization": out_path.as_posix(),
                "detections": image_records,
            }
        )
        logger.info("%s -> %s target=%s detections=%d", img_path.name, best_pred, target, len(image_records))

    prediction_path = args.output_dir / "pipeline_predictions.json"
    prediction_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    report_lines = ["# Experiment Report", ""]
    if targets_for_metrics:
        metrics = summarize_metrics(preds_for_metrics, targets_for_metrics)
        report_lines.extend(
            [
                "## OCR / End-to-End Metrics",
                f"- Samples: `{len(targets_for_metrics)}`",
                f"- Character accuracy: `{metrics['char_accuracy']:.4f}`",
                f"- Plate accuracy: `{metrics['plate_accuracy']:.4f}`",
                f"- CER: `{metrics['cer']:.4f}`",
                f"- Avg edit distance: `{metrics['avg_edit_distance']:.4f}`",
                "",
                "## Error Cases",
                f"- Saved to `{args.error_dir}`",
            ]
        )
    else:
        report_lines.append("No filename ground-truth labels were available, so OCR metrics were not computed.")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    logger.info("Saved predictions to %s", prediction_path)
    logger.info("Saved report to %s", args.report)


if __name__ == "__main__":
    main()

