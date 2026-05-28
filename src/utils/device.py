"""Device normalization helpers for PyTorch and Ultralytics."""

from __future__ import annotations

import re

import torch


_CUDA_INDEX_RE = re.compile(r"^\d+$")
_CUDA_DEVICE_RE = re.compile(r"^cuda:(\d+)$")


def resolve_torch_device(device: str | int | None) -> str:
    """Normalize user input into a device string accepted by PyTorch."""
    if device is None:
        return "cpu"
    raw = str(device).strip().lower()
    if not raw:
        return "cpu"
    if raw == "cpu":
        return "cpu"
    if raw == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if raw == "mps":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if "," in raw:
        raw = raw.split(",", 1)[0].strip()
    if _CUDA_INDEX_RE.fullmatch(raw):
        return f"cuda:{raw}" if torch.cuda.is_available() else "cpu"
    match = _CUDA_DEVICE_RE.fullmatch(raw)
    if match:
        return raw if torch.cuda.is_available() else "cpu"
    return raw


def resolve_yolo_device(device: str | int | None) -> str:
    """Normalize a device string for Ultralytics device arguments."""
    if device is None:
        return "cpu"
    raw = str(device).strip().lower()
    if not raw:
        return "cpu"
    if raw.startswith("cuda:"):
        return raw.split(":", 1)[1]
    return raw
