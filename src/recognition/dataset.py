"""OCR dataset and augmentation utilities."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.recognition.alphabet import encode
from src.rectification.resize_pad import resize_pad
from src.utils.image_ops import safe_imread


def jitter_plate_crop(image: np.ndarray) -> np.ndarray:
    """Simulate detector box shifts and scale noise on a cropped plate image."""
    h, w = image.shape[:2]
    pad_x = max(4, int(round(w * 0.14)))
    pad_y = max(4, int(round(h * 0.28)))
    expanded = cv2.copyMakeBorder(image, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    exp_h, exp_w = expanded.shape[:2]

    crop_w = int(round(w * random.uniform(0.90, 1.12)))
    crop_h = int(round(h * random.uniform(0.82, 1.18)))
    crop_w = min(max(8, crop_w), exp_w)
    crop_h = min(max(8, crop_h), exp_h)

    center_x = pad_x + (w / 2.0) + random.uniform(-0.10 * w, 0.10 * w)
    center_y = pad_y + (h / 2.0) + random.uniform(-0.16 * h, 0.16 * h)
    x1 = int(round(center_x - crop_w / 2.0))
    y1 = int(round(center_y - crop_h / 2.0))
    x1 = max(0, min(x1, exp_w - crop_w))
    y1 = max(0, min(y1, exp_h - crop_h))
    cropped = expanded[y1 : y1 + crop_h, x1 : x1 + crop_w]

    interp = random.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA))
    return cv2.resize(cropped, (w, h), interpolation=interp)


def asymmetric_horizontal_crop(image: np.ndarray) -> np.ndarray:
    """Bias the crop left or right to simulate dropped head/tail characters."""
    h, w = image.shape[:2]
    pad_x = max(6, int(round(w * 0.18)))
    expanded = cv2.copyMakeBorder(image, 0, 0, pad_x, pad_x, cv2.BORDER_REPLICATE)
    keep_w = min(expanded.shape[1], max(12, int(round(w * random.uniform(0.88, 1.06)))))
    left_bias = random.choice((-1, 1))
    offset = int(round(random.uniform(0.04, 0.16) * w)) * left_bias
    center_x = pad_x + (w / 2.0) + offset
    x1 = int(round(center_x - keep_w / 2.0))
    x1 = max(0, min(x1, expanded.shape[1] - keep_w))
    cropped = expanded[:, x1 : x1 + keep_w]
    return cv2.resize(cropped, (w, h), interpolation=random.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC)))


def motion_blur(image: np.ndarray) -> np.ndarray:
    """Apply mild directional blur similar to motion or defocus artifacts."""
    ksize = random.choice((3, 5))
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    if random.random() < 0.5:
        kernel[ksize // 2, :] = 1.0 / ksize
    else:
        kernel[:, ksize // 2] = 1.0 / ksize
    return cv2.filter2D(image, -1, kernel)


def jpeg_compress(image: np.ndarray) -> np.ndarray:
    """Simulate JPEG artifacts common in CCPD-style imagery."""
    quality = random.randint(45, 80)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return image
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else image


def mild_perspective_warp(image: np.ndarray) -> np.ndarray:
    """Apply a light shear/perspective warp to challenge sequence alignment."""
    h, w = image.shape[:2]
    dx = random.uniform(-0.05 * w, 0.05 * w)
    dy = random.uniform(-0.06 * h, 0.06 * h)
    src = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    dst = np.float32(
        [
            [0 + dx, 0 + dy],
            [w - 1 - dx, 0 - dy],
            [0 - dx, h - 1 + dy],
            [w - 1 + dx, h - 1 - dy],
        ]
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))


def augment_image(image: np.ndarray) -> np.ndarray:
    """Apply OCR augmentations with extra detector-box jitter simulation."""
    out = image.copy()
    if random.random() < 0.7:
        out = jitter_plate_crop(out)
    if random.random() < 0.45:
        out = asymmetric_horizontal_crop(out)
    if random.random() < 0.5:
        alpha = random.uniform(0.75, 1.25)
        beta = random.uniform(-20, 20)
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    if random.random() < 0.25:
        noise = np.random.normal(0, random.uniform(2, 8), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if random.random() < 0.20:
        out = motion_blur(out)
    if random.random() < 0.20:
        out = jpeg_compress(out)
    if random.random() < 0.3:
        h, w = out.shape[:2]
        angle = random.uniform(-3.0, 3.0)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out = cv2.warpAffine(out, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    if random.random() < 0.25:
        out = mild_perspective_warp(out)
    return out


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert BGR uint8 image to normalized CHW tensor."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1))


class OCRDataset(Dataset):
    """Dataset backed by label rows: image_path<TAB>plate_text."""

    def __init__(self, label_file: Path | list[Path], img_size: tuple[int, int] = (224, 48), augment: bool = False) -> None:
        label_files = label_file if isinstance(label_file, list) else [label_file]
        self.label_files = [Path(path) for path in label_files]
        self.img_size = img_size
        self.augment = augment
        self.samples: list[tuple[Path, str]] = []
        for label_path in self.label_files:
            if not label_path.exists():
                raise FileNotFoundError(f"Label file not found: {label_path}")
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    continue
                self.samples.append((Path(parts[0]), parts[1].strip().upper()))
        if not self.samples:
            joined = ", ".join(path.as_posix() for path in self.label_files)
            raise ValueError(f"No valid OCR samples in {joined}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        path, label = self.samples[index]
        image = safe_imread(path)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        image = resize_pad(image, self.img_size)
        if self.augment:
            image = augment_image(image)
        target = torch.tensor(encode(label), dtype=torch.long)
        return image_to_tensor(image), target, label


def ocr_collate(batch: list[tuple[torch.Tensor, torch.Tensor, str]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Collate OCR samples for CTC loss."""
    images, targets, labels = zip(*batch)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    flat_targets = torch.cat(targets)
    return torch.stack(images, dim=0), flat_targets, target_lengths, list(labels)
