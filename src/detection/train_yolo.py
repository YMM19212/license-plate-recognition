"""Train YOLO detector with Ultralytics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.logger import setup_logger
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO plate detector.")
    parser.add_argument("--data", type=Path, default=Path("configs/detect.yaml"), help="Ultralytics data yaml.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model name/path, e.g. yolov8n.pt.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", default="", help="Use 'ram' or 'disk' to cache images for faster training.")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP checks and mixed precision.")
    parser.add_argument("--project", type=Path, default=Path("outputs/detect_train"))
    parser.add_argument("--name", default="plate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    logger = setup_logger("train_yolo")
    if not args.data.exists():
        raise FileNotFoundError(f"YOLO data yaml not found: {args.data}. Run build_yolo_dataset.py first.")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Please install ultralytics: pip install -r requirements.txt") from exc

    logger.info("Training YOLO model=%s data=%s", args.model, args.data)
    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache=args.cache or False,
        amp=not args.no_amp,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
    )
    logger.info("Training finished. Ultralytics results: %s", results)
    best = args.project / args.name / "weights" / "best.pt"
    if best.exists():
        logger.info("Best weight saved to %s", best)


if __name__ == "__main__":
    main()
