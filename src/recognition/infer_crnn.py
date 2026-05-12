"""CRNN inference for cropped plate images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.alphabet import BLANK_IDX, decode, num_classes
from src.recognition.crnn import CRNN
from src.recognition.dataset import image_to_tensor
from src.rectification.resize_pad import resize_pad
from src.utils.image_ops import list_images, safe_imread
from src.utils.logger import setup_logger


def load_crnn(weight: Path, device: str = "cpu") -> CRNN:
    """Load a CRNN checkpoint."""
    checkpoint = torch.load(weight, map_location=device)
    model = CRNN(num_classes=num_classes())
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def recognize_image(model: CRNN, image, device: str = "cpu", img_size: tuple[int, int] = (160, 48)) -> tuple[str, float]:
    """Recognize one cropped plate image and return text plus confidence."""
    plate = resize_pad(image, img_size)
    tensor = image_to_tensor(plate).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = F.softmax(logits, dim=2)
    max_probs, indices = probs.max(dim=2)
    raw = indices[:, 0].detach().cpu().tolist()
    pred = decode(raw)

    conf_values: list[float] = []
    prev = None
    for idx, prob in zip(raw, max_probs[:, 0].detach().cpu().tolist()):
        if idx == BLANK_IDX:
            prev = idx
            continue
        if idx == prev:
            continue
        conf_values.append(float(prob))
        prev = idx
    confidence = sum(conf_values) / len(conf_values) if conf_values else 0.0
    return pred, confidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CRNN OCR inference on cropped plates.")
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/ocr_predictions.json"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    logger = setup_logger("infer_crnn")
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    model = load_crnn(args.weight, device)
    results = []
    for img_path in list_images(args.image_dir):
        image = safe_imread(img_path)
        if image is None:
            logger.warning("Failed to read %s", img_path)
            continue
        text, conf = recognize_image(model, image, device=device)
        results.append({"image": img_path.as_posix(), "plate": text, "confidence": conf})
        logger.info("%s -> %s %.4f", img_path.name, text, conf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved %s", args.output)


if __name__ == "__main__":
    main()

