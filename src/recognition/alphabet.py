"""Chinese license plate alphabet for CTC OCR."""

from __future__ import annotations

PROVINCES = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
BLANK_TOKEN = "<blank>"
PROVINCES_SET = set(PROVINCES)
LETTERS_SET = set(LETTERS)
DIGITS_SET = set(DIGITS)
ALNUM_SET = LETTERS_SET | DIGITS_SET

CHARS = list(dict.fromkeys(list(PROVINCES + LETTERS + DIGITS)))
IDX_TO_CHAR = [BLANK_TOKEN] + CHARS
CHAR_TO_IDX = {ch: idx for idx, ch in enumerate(IDX_TO_CHAR)}
BLANK_IDX = 0


def encode(text: str) -> list[int]:
    """Encode a plate string to CTC target indices."""
    unknown = [ch for ch in text if ch not in CHAR_TO_IDX or ch == BLANK_TOKEN]
    if unknown:
        raise ValueError(f"Unsupported plate characters: {unknown}")
    return [CHAR_TO_IDX[ch] for ch in text]


def decode(indices: list[int], collapse_repeats: bool = True) -> str:
    """Decode CTC indices to a plate string."""
    chars: list[str] = []
    prev = None
    for idx in indices:
        if idx == BLANK_IDX:
            prev = idx
            continue
        if collapse_repeats and idx == prev:
            continue
        if 0 <= idx < len(IDX_TO_CHAR):
            chars.append(IDX_TO_CHAR[idx])
        prev = idx
    return "".join(chars)


def num_classes() -> int:
    """Return the number of CTC classes including blank."""
    return len(IDX_TO_CHAR)
