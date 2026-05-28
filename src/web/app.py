"""FastAPI web demo for batch plate inference."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.image_ops import IMAGE_EXTS


@dataclass(frozen=True)
class WebConfig:
    det_weight: Path
    rec_weight: Path
    output_root: Path
    device: str
    imgsz: int
    conf: float
    crop_strategy: str
    img_width: int
    img_height: int
    decode_method: str
    beam_width: int
    plate_mode: str
    ocr_tta: str
    python_bin: str

    def missing_paths(self) -> list[str]:
        missing: list[str] = []
        for label, path in (("det_weight", self.det_weight), ("rec_weight", self.rec_weight)):
            if not path.exists():
                missing.append(f"{label}: {path}")
        return missing

    def display(self) -> dict[str, str]:
        return {
            "det_weight": str(self.det_weight),
            "rec_weight": str(self.rec_weight),
            "device": self.device,
            "imgsz": str(self.imgsz),
            "conf": f"{self.conf:.2f}",
            "crop_strategy": self.crop_strategy,
            "img_size": f"{self.img_width}x{self.img_height}",
            "decode_method": self.decode_method,
            "beam_width": str(self.beam_width),
            "plate_mode": self.plate_mode,
            "ocr_tta": self.ocr_tta,
            "output_root": str(self.output_root),
        }


def _sanitize_filename(name: str, index: int) -> str:
    stem = Path(name or f"image-{index + 1}").stem.strip() or f"image-{index + 1}"
    suffix = Path(name).suffix.lower()
    if suffix not in IMAGE_EXTS:
        suffix = ".jpg"
    safe_stem = "".join(ch if ch.isalnum() or ch in {"-", "_", "&"} else "_" for ch in stem)
    return f"{safe_stem}{suffix}"


def _create_run_dirs(output_root: Path) -> dict[str, Path]:
    request_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    run_root = output_root / request_id
    paths = {
        "request_id": Path(request_id),
        "run_root": run_root,
        "input_dir": run_root / "inputs",
        "output_dir": run_root / "visualizations",
        "crop_dir": run_root / "crops",
        "error_dir": run_root / "errors",
        "report_dir": run_root / "reports",
    }
    for key, path in paths.items():
        if key != "request_id":
            path.mkdir(parents=True, exist_ok=True)
    return paths


def _tail_text(text: str, limit: int = 40) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return "\n".join(lines[-limit:])


def _run_pipeline(config: WebConfig, paths: dict[str, Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    report_path = paths["report_dir"] / "web_infer_report.md"
    summary_path = paths["report_dir"] / "web_infer_summary.json"
    cases_path = paths["report_dir"] / "web_infer_cases.csv"
    command = [
        config.python_bin,
        "-m",
        "src.pipeline.infer_pipeline",
        "--image-dir",
        str(paths["input_dir"]),
        "--det-weight",
        str(config.det_weight),
        "--rec-weight",
        str(config.rec_weight),
        "--output-dir",
        str(paths["output_dir"]),
        "--crop-dir",
        str(paths["crop_dir"]),
        "--error-dir",
        str(paths["error_dir"]),
        "--report",
        str(report_path),
        "--summary-json",
        str(summary_path),
        "--cases-csv",
        str(cases_path),
        "--experiment-name",
        "web_demo",
        "--device",
        config.device,
        "--imgsz",
        str(config.imgsz),
        "--conf",
        str(config.conf),
        "--crop-strategy",
        config.crop_strategy,
        "--img-width",
        str(config.img_width),
        "--img-height",
        str(config.img_height),
        "--decode-method",
        config.decode_method,
        "--beam-width",
        str(config.beam_width),
        "--plate-mode",
        config.plate_mode,
        "--ocr-tta",
        config.ocr_tta,
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        detail = _tail_text(result.stderr or result.stdout or "Inference failed.")
        raise HTTPException(status_code=500, detail=detail)

    prediction_path = paths["output_dir"] / "pipeline_predictions.json"
    if not prediction_path.exists() or not summary_path.exists():
        detail = _tail_text(result.stdout or result.stderr or "Pipeline finished without artifacts.")
        raise HTTPException(status_code=500, detail=detail)

    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return predictions, summary


def _format_detection(det: dict[str, Any]) -> dict[str, Any]:
    return {
        "plate": str(det.get("plate", "")),
        "raw_text": str(det.get("raw_text", "")),
        "confidence": round(float(det.get("confidence", 0.0)), 4),
        "det_confidence": round(float(det.get("det_confidence", 0.0)), 4),
        "rec_confidence": round(float(det.get("rec_confidence", 0.0)), 4),
        "sequence_score": round(float(det.get("sequence_score", 0.0)), 4),
        "crop_variant": str(det.get("crop_variant", "tight")),
        "plate_mode_valid": bool(det.get("plate_mode_valid", False)),
        "beam_candidates": list(det.get("beam_candidates") or [])[:3],
    }


def _build_response(
    predictions: list[dict[str, Any]],
    summary: dict[str, Any],
    paths: dict[str, Path],
    elapsed_s: float,
) -> dict[str, Any]:
    request_id = paths["request_id"].as_posix()
    output_root = paths["run_root"].parent
    total_detections = 0
    detected_images = 0
    results: list[dict[str, Any]] = []

    for record in predictions:
        image_path = Path(str(record.get("image", "")))
        detections = [_format_detection(item) for item in (record.get("detections") or [])]
        if detections:
            detected_images += 1
            total_detections += len(detections)
        try:
            original_rel = image_path.relative_to(output_root)
        except ValueError:
            original_rel = Path(request_id) / "inputs" / image_path.name
        vis_path = Path(str(record.get("visualization", "")))
        try:
            vis_rel = vis_path.relative_to(output_root)
        except ValueError:
            vis_rel = Path(request_id) / "visualizations" / vis_path.name

        results.append(
            {
                "filename": image_path.name,
                "original_url": f"/runs/{original_rel.as_posix()}",
                "visualization_url": f"/runs/{vis_rel.as_posix()}",
                "best_plate": detections[0]["plate"] if detections else "",
                "detection_count": len(detections),
                "status": "detected" if detections else "missed",
                "target": str(record.get("target") or ""),
                "detections": detections,
            }
        )

    counts = summary.get("counts", {})
    final_metrics = (summary.get("metrics") or {}).get("final", {})
    evaluation_enabled = bool(counts.get("images_with_target", 0))

    return {
        "request_id": request_id,
        "elapsed_seconds": round(elapsed_s, 3),
        "run_root": str(paths["run_root"]),
        "request_summary": {
            "total_images": len(predictions),
            "detected_images": detected_images,
            "total_detections": total_detections,
            "avg_detections_per_image": round(total_detections / max(1, len(predictions)), 3),
            "elapsed_seconds": round(elapsed_s, 3),
            "avg_seconds_per_image": round(elapsed_s / max(1, len(predictions)), 3),
        },
        "evaluation": {
            "available": evaluation_enabled,
            "images_with_target": int(counts.get("images_with_target", 0)),
            "detection_recall": round(float((summary.get("rates") or {}).get("detection_recall", 0.0)) * 100, 2),
            "plate_accuracy": round(float(final_metrics.get("plate_accuracy", 0.0)) * 100, 2),
            "char_accuracy": round(float(final_metrics.get("char_accuracy", 0.0)) * 100, 2),
            "cer": round(float(final_metrics.get("cer", 0.0)), 4),
        },
        "results": results,
        "summary": summary,
    }


def create_app(config: WebConfig) -> FastAPI:
    config.output_root.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="License Plate Recognition Demo")
    templates = Jinja2Templates(directory=str(TEMPLATE_DIR))
    issues = config.missing_paths()

    app.state.config = config
    app.state.issues = issues
    app.state.ready = not issues

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/runs", StaticFiles(directory=str(config.output_root)), name="runs")

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "config": config.display(),
                "issues": issues,
                "ready": not issues,
            },
        )

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "ready": not issues,
                "issues": issues,
                "config": config.display(),
            }
        )

    @app.post("/api/infer")
    async def infer(files: list[UploadFile] = File(...)) -> JSONResponse:
        if issues:
            raise HTTPException(status_code=503, detail="Weights are missing. Fix startup config first.")
        if not files:
            raise HTTPException(status_code=400, detail="Please upload at least one image.")

        paths = _create_run_dirs(config.output_root)
        saved = 0
        for index, upload in enumerate(files):
            content = await upload.read()
            if not content:
                continue
            filename = _sanitize_filename(upload.filename or "", index)
            suffix = Path(filename).suffix.lower()
            if suffix not in IMAGE_EXTS:
                continue
            target = paths["input_dir"] / filename
            if target.exists():
                target = target.with_name(f"{target.stem}__{index + 1}{target.suffix}")
            target.write_bytes(content)
            saved += 1

        if saved == 0:
            raise HTTPException(status_code=400, detail="No valid image files were uploaded.")

        started = time.perf_counter()
        predictions, summary = _run_pipeline(config, paths)
        elapsed_s = time.perf_counter() - started
        payload = _build_response(predictions, summary, paths, elapsed_s)
        return JSONResponse(payload)

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the plate recognition web demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--det-weight", type=Path, default=Path("weights/plate_detector_yolov8n.pt"))
    parser.add_argument(
        "--rec-weight",
        type=Path,
        default=Path("weights/plate_ocr_green8_crnn.pth"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/web"))
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--crop-strategy", choices=("single", "multi"), default="multi")
    parser.add_argument("--img-width", type=int, default=224)
    parser.add_argument("--img-height", type=int, default=48)
    parser.add_argument("--decode-method", choices=("greedy", "beam"), default="beam")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--plate-mode", choices=("generic", "green8"), default="green8")
    parser.add_argument("--ocr-tta", default="tight,left_pad,right_pad,vertical_pad")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = WebConfig(
        det_weight=args.det_weight,
        rec_weight=args.rec_weight,
        output_root=args.output_root,
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        crop_strategy=args.crop_strategy,
        img_width=args.img_width,
        img_height=args.img_height,
        decode_method=args.decode_method,
        beam_width=args.beam_width,
        plate_mode=args.plate_mode,
        ocr_tta=args.ocr_tta,
        python_bin=args.python_bin,
    )
    app = create_app(config)
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError("Please install uvicorn and FastAPI dependencies first.") from exc
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
