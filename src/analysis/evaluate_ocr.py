"""Evaluate a CRNN checkpoint on OCR label files and export report artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.pipeline_report import build_case_rows, render_markdown_report, summarize_case_rows, write_case_rows_csv
from src.postprocess.plate_rule import correct_plate
from src.recognition.infer_crnn import load_crnn, recognize_image
from src.utils.device import resolve_torch_device
from src.utils.image_ops import safe_imread
from src.utils.logger import setup_logger


def load_label_rows(path: Path) -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        rows.append((Path(parts[0]), parts[1].strip().upper()))
    if not rows:
        raise ValueError(f"No valid OCR rows found in {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CRNN OCR predictions on a label file.")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--label-file", type=Path, required=True)
    parser.add_argument("--name", default="ocr_eval")
    parser.add_argument("--predictions", type=Path, default=Path("outputs/reports/ocr_predictions.json"))
    parser.add_argument("--report", type=Path, default=Path("outputs/reports/ocr_report.md"))
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/reports/ocr_summary.json"))
    parser.add_argument("--cases-csv", type=Path, default=Path("outputs/reports/ocr_cases.csv"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-rule-correct", action="store_true")
    parser.add_argument("--img-width", type=int, default=None)
    parser.add_argument("--img-height", type=int, default=None)
    parser.add_argument("--decode-method", choices=("greedy", "beam"), default="beam")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--plate-mode", choices=("generic", "green8"), default="generic")
    args = parser.parse_args()

    logger = setup_logger("evaluate_ocr")
    device = resolve_torch_device(args.device)
    model = load_crnn(args.weight, device)
    default_img_width, default_img_height = getattr(model, "ocr_img_size", (224, 48))
    img_size = (args.img_width or default_img_width, args.img_height or default_img_height)
    rows = load_label_rows(args.label_file)
    records = []

    for image_path, target in rows:
        image = safe_imread(image_path)
        if image is None:
            logger.warning("Failed to read %s", image_path)
            records.append(
                {
                    "image": image_path.as_posix(),
                    "target": target,
                    "visualization": image_path.as_posix(),
                    "detections": [],
                }
            )
            continue
        recognition = recognize_image(
            model,
            image,
            device=device,
            img_size=img_size,
            decode_method=args.decode_method,
            beam_width=args.beam_width,
            plate_mode=args.plate_mode,
        )
        raw_text = recognition.text
        final_text = raw_text if (args.no_rule_correct or recognition.candidate.validity.valid) else correct_plate(
            raw_text,
            plate_mode=args.plate_mode,
        )
        records.append(
            {
                "image": image_path.as_posix(),
                "target": target,
                "visualization": image_path.as_posix(),
                "detections": [
                    {
                        "bbox": [],
                        "det_confidence": 1.0,
                        "raw_text": raw_text,
                        "plate": final_text,
                        "rec_confidence": recognition.confidence,
                        "confidence": recognition.confidence,
                        "sequence_score": recognition.score,
                        "plate_mode_valid": recognition.candidate.validity.valid,
                        "beam_candidates": [candidate.to_dict() for candidate in recognition.candidates],
                        "crop": image_path.as_posix(),
                    }
                ],
            }
        )

    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.predictions.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    case_rows = build_case_rows(records)
    summary = summarize_case_rows(case_rows, experiment_name=args.name)
    args.report.write_text(render_markdown_report(summary), encoding="utf-8")
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_case_rows_csv(case_rows, args.cases_csv)

    logger.info("Saved OCR predictions to %s", args.predictions)
    logger.info("Saved OCR report to %s", args.report)
    logger.info("Saved OCR summary to %s", args.summary_json)
    logger.info("Saved OCR case csv to %s", args.cases_csv)


if __name__ == "__main__":
    main()
