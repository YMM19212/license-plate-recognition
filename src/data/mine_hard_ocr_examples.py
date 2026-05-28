"""Mine OCR hard examples from an existing checkpoint and label file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    parser = argparse.ArgumentParser(description="Mine OCR hard examples that the current checkpoint still misses.")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--label-file", type=Path, required=True)
    parser.add_argument("--output-label", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/reports/hard_ocr_summary.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--img-width", type=int, default=None)
    parser.add_argument("--img-height", type=int, default=None)
    parser.add_argument("--decode-method", choices=("greedy", "beam"), default="beam")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--plate-mode", choices=("generic", "green8"), default="generic")
    parser.add_argument("--no-rule-correct", action="store_true")
    args = parser.parse_args()

    logger = setup_logger("mine_hard_ocr_examples")
    device = resolve_torch_device(args.device)
    model = load_crnn(args.weight, device)
    default_img_width, default_img_height = getattr(model, "ocr_img_size", (224, 48))
    img_size = (args.img_width or default_img_width, args.img_height or default_img_height)

    rows = load_label_rows(args.label_file)
    hard_rows: list[str] = []
    hard_cases: list[dict[str, object]] = []
    for image_path, target in rows:
        image = safe_imread(image_path)
        if image is None:
            logger.warning("Failed to read %s", image_path)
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
        pred = recognition.text if (args.no_rule_correct or recognition.candidate.validity.valid) else correct_plate(
            recognition.text,
            plate_mode=args.plate_mode,
        )
        if pred == target:
            continue
        hard_rows.append(f"{image_path.as_posix()}\t{target}")
        hard_cases.append(
            {
                "image": image_path.as_posix(),
                "target": target,
                "prediction": pred,
                "raw_prediction": recognition.text,
                "confidence": recognition.confidence,
                "score": recognition.score,
                "valid": recognition.candidate.validity.valid,
            }
        )

    args.output_label.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_label.write_text("\n".join(hard_rows) + ("\n" if hard_rows else ""), encoding="utf-8")
    summary = {
        "label_file": args.label_file.as_posix(),
        "output_label": args.output_label.as_posix(),
        "total_rows": len(rows),
        "hard_rows": len(hard_rows),
        "hard_ratio": len(hard_rows) / len(rows) if rows else 0.0,
        "sample_cases": hard_cases[:20],
    }
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved hard labels=%d to %s", len(hard_rows), args.output_label)
    logger.info("Saved summary to %s", args.summary_json)


if __name__ == "__main__":
    main()
