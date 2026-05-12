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


def augment_image(image: np.ndarray) -> np.ndarray:
    """Apply lightweight OCR augmentations."""
    out = image.copy()
    if random.random() < 0.5:
        alpha = random.uniform(0.75, 1.25)
        beta = random.uniform(-20, 20)
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    if random.random() < 0.25:
        noise = np.random.normal(0, random.uniform(2, 8), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if random.random() < 0.3:
        h, w = out.shape[:2]
        angle = random.uniform(-3.0, 3.0)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out = cv2.warpAffine(out, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    return out


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert BGR uint8 image to normalized CHW tensor."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1))


class OCRDataset(Dataset):
    """Dataset backed by label rows: image_path<TAB>plate_text."""

    def __init__(self, label_file: Path, img_size: tuple[int, int] = (160, 48), augment: bool = False) -> None:
        self.label_file = Path(label_file)
        self.img_size = img_size
        self.augment = augment
        if not self.label_file.exists():
            raise FileNotFoundError(f"Label file not found: {self.label_file}")
        self.samples: list[tuple[Path, str]] = []
        for line in self.label_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            self.samples.append((Path(parts[0]), parts[1].strip().upper()))
        if not self.samples:
            raise ValueError(f"No valid OCR samples in {self.label_file}")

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

