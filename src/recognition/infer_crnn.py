"""CRNN inference for cropped plate images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.alphabet import num_classes
from src.recognition.decoder import RecognitionResult, decode_batch
from src.recognition.crnn import CRNN
from src.recognition.dataset import image_to_tensor
from src.rectification.resize_pad import resize_pad
from src.utils.device import resolve_torch_device
from src.utils.image_ops import list_images, safe_imread
from src.utils.logger import setup_logger


def load_crnn(weight: Path, device: str = "cpu") -> CRNN:
    """Load a CRNN checkpoint."""
    device = resolve_torch_device(device)
    checkpoint = torch.load(weight, map_location=device)
    model_args = checkpoint.get("model_args", {})
    hidden_size = int(model_args.get("hidden_size", 256))
    dropout = float(model_args.get("dropout", 0.0))
    img_width = int(model_args.get("img_width", 224))
    img_height = int(model_args.get("img_height", 48))
    model = CRNN(num_classes=num_classes(), img_height=img_height, hidden_size=hidden_size, dropout=dropout)
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    model.ocr_img_size = (img_width, img_height)
    model.ocr_decode_method = str(checkpoint.get("decode_method", "greedy"))
    model.ocr_beam_width = int(checkpoint.get("beam_width", 10))
    model.ocr_plate_mode = str(checkpoint.get("plate_mode", "generic"))
    return model


@torch.no_grad()
def recognize_image(
    model: CRNN,
    image,
    device: str = "cpu",
    img_size: tuple[int, int] | None = None,
    decode_method: str = "greedy",
    beam_width: int = 10,
    plate_mode: str = "generic",
) -> RecognitionResult:
    """Recognize one cropped plate image and return the best decoded sequence."""
    resolved_img_size = img_size or getattr(model, "ocr_img_size", (224, 48))
    plate = resize_pad(image, resolved_img_size)
    tensor = image_to_tensor(plate).unsqueeze(0).to(device)
    logits = model(tensor)
    return decode_batch(logits, method=decode_method, beam_width=beam_width, plate_mode=plate_mode)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CRNN OCR inference on cropped plates.")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/ocr_predictions.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--img-width", type=int, default=None)
    parser.add_argument("--img-height", type=int, default=None)
    parser.add_argument("--decode-method", choices=("greedy", "beam"), default="beam")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--plate-mode", choices=("generic", "green8"), default="generic")
    args = parser.parse_args()

    logger = setup_logger("infer_crnn")
    device = resolve_torch_device(args.device)
    model = load_crnn(args.weight, device)
    default_img_width, default_img_height = getattr(model, "ocr_img_size", (224, 48))
    img_size = (args.img_width or default_img_width, args.img_height or default_img_height)
    results = []
    for img_path in list_images(args.image_dir):
        image = safe_imread(img_path)
        if image is None:
            logger.warning("Failed to read %s", img_path)
            continue
        result = recognize_image(
            model,
            image,
            device=device,
            img_size=img_size,
            decode_method=args.decode_method,
            beam_width=args.beam_width,
            plate_mode=args.plate_mode,
        )
        results.append(
            {
                "image": img_path.as_posix(),
                "plate": result.text,
                "confidence": result.confidence,
                "score": result.score,
                "candidate": result.candidate.to_dict(),
                "candidates": [candidate.to_dict() for candidate in result.candidates],
            }
        )
        logger.info("%s -> %s conf=%.4f score=%.4f", img_path.name, result.text, result.confidence, result.score)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved %s", args.output)


if __name__ == "__main__":
    main()
