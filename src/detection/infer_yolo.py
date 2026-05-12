"""YOLO detector inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.image_ops import list_images, safe_imwrite
from src.utils.logger import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO plate detector inference.")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, default=Path("dataset/test"))
    parser.add_argument("--output", type=Path, default=Path("outputs/detections.json"))
    parser.add_argument("--vis-dir", type=Path, default=Path("outputs/vis/detect"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-vis", action="store_true")
    args = parser.parse_args()

    logger = setup_logger("infer_yolo")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Please install ultralytics: pip install -r requirements.txt") from exc

    model = YOLO(str(args.weight))
    results_json = []
    images = list_images(args.image_dir)
    args.vis_dir.mkdir(parents=True, exist_ok=True)
    for img_path in images:
        preds = model.predict(source=str(img_path), imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)
        result = preds[0]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = [float(x) for x in box.xyxy[0].detach().cpu().tolist()]
                conf = float(box.conf[0].detach().cpu().item()) if box.conf is not None else 0.0
                cls = int(box.cls[0].detach().cpu().item()) if box.cls is not None else 0
                detections.append({"xyxy": xyxy, "confidence": conf, "class_id": cls})
        results_json.append({"image": img_path.as_posix(), "detections": detections})
        logger.info("%s detections=%d", img_path.name, len(detections))
        if args.save_vis:
            plotted = result.plot()
            safe_imwrite(args.vis_dir / img_path.name, plotted)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results_json, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved detections to %s", args.output)


if __name__ == "__main__":
    main()

