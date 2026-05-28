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

from src.analysis.pipeline_report import build_case_rows, render_markdown_report, summarize_case_rows, write_case_rows_csv
from src.postprocess.plate_rule import correct_plate
from src.recognition.infer_crnn import load_crnn, recognize_image
from src.rectification.resize_pad import resize_pad
from src.utils.device import resolve_torch_device, resolve_yolo_device
from src.utils.image_ops import (
    clamp_bbox,
    expand_bbox_sides,
    extract_plate_from_filename,
    list_images,
    safe_imread,
    safe_imwrite,
)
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


def crop_candidates(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    tta_modes: list[str],
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Generate one or more crop candidates from a detection box."""
    variants: list[tuple[str, tuple[int, int, int, int]]] = []
    for mode in tta_modes:
        if mode == "tight":
            variants.append((mode, bbox))
        elif mode == "left_pad":
            variants.append(
                (
                    mode,
                    expand_bbox_sides(
                        bbox,
                        width,
                        height,
                        left_ratio=0.14,
                        right_ratio=0.02,
                        top_ratio=0.10,
                        bottom_ratio=0.10,
                        min_left=8,
                        min_right=2,
                        min_top=4,
                        min_bottom=4,
                    ),
                )
            )
        elif mode == "right_pad":
            variants.append(
                (
                    mode,
                    expand_bbox_sides(
                        bbox,
                        width,
                        height,
                        left_ratio=0.02,
                        right_ratio=0.14,
                        top_ratio=0.10,
                        bottom_ratio=0.10,
                        min_left=2,
                        min_right=8,
                        min_top=4,
                        min_bottom=4,
                    ),
                )
            )
        elif mode == "vertical_pad":
            variants.append(
                (
                    mode,
                    expand_bbox_sides(
                        bbox,
                        width,
                        height,
                        left_ratio=0.04,
                        right_ratio=0.04,
                        top_ratio=0.18,
                        bottom_ratio=0.18,
                        min_left=3,
                        min_right=3,
                        min_top=6,
                        min_bottom=6,
                    ),
                )
            )
    deduped: list[tuple[str, tuple[int, int, int, int]]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for name, candidate_bbox in variants:
        if candidate_bbox in seen:
            continue
        seen.add(candidate_bbox)
        deduped.append((name, candidate_bbox))
    return deduped or [("tight", bbox)]


def parse_ocr_tta(text: str | None, strategy: str) -> list[str]:
    if text and text.strip():
        values = [item.strip() for item in text.split(",") if item.strip()]
        return values or ["tight"]
    return ["tight"] if strategy == "single" else ["tight", "left_pad", "right_pad", "vertical_pad"]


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
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/reports/experiment_summary.json"))
    parser.add_argument("--cases-csv", type=Path, default=Path("outputs/reports/case_details.csv"))
    parser.add_argument("--experiment-name", default="pipeline")
    parser.add_argument("--no-rule-correct", action="store_true", help="Disable plate rule correction for ablations.")
    parser.add_argument("--crop-strategy", choices=("single", "multi"), default="single")
    parser.add_argument("--img-width", type=int, default=None)
    parser.add_argument("--img-height", type=int, default=None)
    parser.add_argument("--decode-method", choices=("greedy", "beam"), default="beam")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--plate-mode", choices=("generic", "green8"), default="green8")
    parser.add_argument("--ocr-tta", default="tight,left_pad,right_pad,vertical_pad")
    args = parser.parse_args()

    logger = setup_logger("infer_pipeline")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Please install ultralytics: pip install -r requirements.txt") from exc

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.crop_dir.mkdir(parents=True, exist_ok=True)
    args.error_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)

    yolo_device = resolve_yolo_device(args.device)
    ocr_device = resolve_torch_device(args.device)
    det_model = YOLO(str(args.det_weight))
    rec_model = load_crnn(args.rec_weight, ocr_device)
    default_img_width, default_img_height = getattr(rec_model, "ocr_img_size", (224, 48))
    img_size = (args.img_width or default_img_width, args.img_height or default_img_height)
    tta_modes = parse_ocr_tta(args.ocr_tta, args.crop_strategy)
    records = []

    for img_path in list_images(args.image_dir):
        image = safe_imread(img_path)
        if image is None:
            logger.warning("Failed to read %s", img_path)
            continue
        h, w = image.shape[:2]
        yolo_results = det_model.predict(
            source=str(img_path), imgsz=args.imgsz, conf=args.conf, device=yolo_device, verbose=False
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

            best_candidate: dict[str, object] | None = None
            for variant_name, candidate_bbox in crop_candidates(bbox, w, h, tta_modes):
                cx1, cy1, cx2, cy2 = candidate_bbox
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                crop = resize_pad(image[cy1:cy2, cx1:cx2], img_size)
                recognition = recognize_image(
                    rec_model,
                    crop,
                    device=ocr_device,
                    img_size=img_size,
                    decode_method=args.decode_method,
                    beam_width=args.beam_width,
                    plate_mode=args.plate_mode,
                )
                raw_text = recognition.text
                candidate_is_valid = recognition.candidate.validity.valid
                corrected = raw_text if (args.no_rule_correct or candidate_is_valid) else correct_plate(
                    raw_text,
                    plate_mode=args.plate_mode,
                )
                score = recognition.score
                if best_candidate is None or score > float(best_candidate["sequence_score"]):
                    best_candidate = {
                        "variant": variant_name,
                        "bbox": candidate_bbox,
                        "crop": crop,
                        "raw_text": raw_text,
                        "plate": corrected,
                        "rec_confidence": recognition.confidence,
                        "sequence_score": score,
                        "beam_candidates": [candidate.to_dict() for candidate in recognition.candidates],
                        "plate_mode_valid": candidate_is_valid,
                    }

            if best_candidate is None:
                continue
            crop = best_candidate["crop"]
            selected_bbox = best_candidate["bbox"]
            raw_text = str(best_candidate["raw_text"])
            corrected = str(best_candidate["plate"])
            rec_conf = float(best_candidate["rec_confidence"])
            final_conf = det_conf * rec_conf
            crop_path = args.crop_dir / f"{img_path.stem}_{idx}.jpg"
            safe_imwrite(crop_path, crop)
            vis = draw_result(vis, bbox, corrected, final_conf)
            image_records.append(
                {
                    "bbox": list(bbox),
                    "selected_bbox": list(selected_bbox),
                    "det_confidence": det_conf,
                    "raw_text": raw_text,
                    "plate": corrected,
                    "rec_confidence": rec_conf,
                    "confidence": final_conf,
                    "sequence_score": float(best_candidate["sequence_score"]),
                    "plate_mode_valid": bool(best_candidate["plate_mode_valid"]),
                    "crop": crop_path.as_posix(),
                    "crop_variant": str(best_candidate["variant"]),
                    "beam_candidates": best_candidate["beam_candidates"],
                }
            )

        out_path = args.output_dir / img_path.name
        safe_imwrite(out_path, vis)
        target = extract_plate_from_filename(img_path)
        best_pred = image_records[0]["plate"] if image_records else ""
        if target and best_pred != target:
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
    case_rows = build_case_rows(records)
    summary = summarize_case_rows(case_rows, experiment_name=args.experiment_name)
    args.report.write_text(render_markdown_report(summary), encoding="utf-8")
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_case_rows_csv(case_rows, args.cases_csv)
    logger.info("Saved predictions to %s", prediction_path)
    logger.info("Saved report to %s", args.report)
    logger.info("Saved summary to %s", args.summary_json)
    logger.info("Saved case csv to %s", args.cases_csv)


if __name__ == "__main__":
    main()
