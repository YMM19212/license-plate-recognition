"""Plate-format constraints used by OCR decoding and postprocessing."""

from __future__ import annotations

from dataclasses import dataclass

from src.recognition.alphabet import ALNUM_SET, LETTERS_SET, PROVINCES_SET

PLATE_MODES = ("generic", "green8")


@dataclass(frozen=True)
class PlateValidity:
    """Structured validation result for one decoded plate string."""

    mode: str
    expected_length: int | None
    exact_length: bool
    province_valid: bool
    city_valid: bool
    tail_valid: bool
    position_valid: bool
    valid: bool


def normalize_plate_mode(mode: str | None) -> str:
    raw = (mode or "generic").strip().lower()
    return raw if raw in PLATE_MODES else "generic"


def expected_plate_length(mode: str | None) -> int | None:
    normalized = normalize_plate_mode(mode)
    if normalized == "green8":
        return 8
    return None


def validate_plate_text(text: str, mode: str | None = "generic") -> PlateValidity:
    normalized_mode = normalize_plate_mode(mode)
    expected_length = expected_plate_length(normalized_mode)
    length = len(text)
    exact_length = length == expected_length if expected_length is not None else length in {7, 8}
    province_valid = length >= 1 and text[0] in PROVINCES_SET
    city_valid = length >= 2 and text[1] in LETTERS_SET
    tail_valid = length >= 3 and all(ch in ALNUM_SET for ch in text[2:])
    position_valid = province_valid and city_valid and tail_valid
    valid = exact_length and position_valid
    return PlateValidity(
        mode=normalized_mode,
        expected_length=expected_length,
        exact_length=exact_length,
        province_valid=province_valid,
        city_valid=city_valid,
        tail_valid=tail_valid,
        position_valid=position_valid,
        valid=valid,
    )


def is_plate_mode_valid(text: str, mode: str | None = "generic") -> bool:
    return validate_plate_text(text, mode).valid
