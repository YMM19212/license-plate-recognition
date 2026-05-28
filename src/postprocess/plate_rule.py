"""Chinese license plate rule validation and correction."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.alphabet import ALNUM_SET, LETTERS_SET, PROVINCES
from src.recognition.plate_mode import is_plate_mode_valid, normalize_plate_mode

LETTERS = set(LETTERS_SET)
ALNUM = set(ALNUM_SET)

TO_LETTER = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z"}
TO_DIGIT = {"O": "0", "I": "1", "B": "8", "S": "5", "Z": "2"}

ORDINARY_RE = re.compile(rf"^[{PROVINCES}][A-Z][A-Z0-9]{{5}}$")
NEW_ENERGY_RE = re.compile(rf"^[{PROVINCES}][A-Z][A-Z0-9]{{6}}$")


def is_valid_plate(text: str, plate_mode: str = "generic") -> bool:
    """Check ordinary and new-energy plate shape."""
    text = normalize_plate_text(text)
    normalized_mode = normalize_plate_mode(plate_mode)
    if normalized_mode == "green8":
        return is_plate_mode_valid(text, normalized_mode)
    if len(text) == 7:
        return bool(ORDINARY_RE.match(text))
    if len(text) == 8:
        return bool(NEW_ENERGY_RE.match(text))
    return False


def normalize_plate_text(text: str) -> str:
    """Normalize OCR output before validation."""
    return text.strip().upper().replace(" ", "").replace("-", "")


def correct_plate(text: str, plate_mode: str = "generic") -> str:
    """Correct common OCR confusions using Chinese plate position constraints."""
    text = normalize_plate_text(text)
    if not text:
        return text

    normalized_mode = normalize_plate_mode(plate_mode)
    if is_valid_plate(text, normalized_mode):
        return text

    chars = list(text[:8])
    if len(chars) >= 1 and chars[0] not in PROVINCES:
        # A province cannot be safely inferred from ASCII confusions, so keep it for error visibility.
        chars[0] = chars[0]
    if len(chars) >= 2 and chars[1] not in LETTERS:
        chars[1] = TO_LETTER.get(chars[1], chars[1])

    for i in range(2, len(chars)):
        ch = chars[i]
        if ch in ALNUM:
            continue
        chars[i] = TO_LETTER.get(ch, TO_DIGIT.get(ch, ch))

    candidate = "".join(chars)
    if is_valid_plate(candidate, normalized_mode):
        return candidate

    # Try position-aware alternatives for common O/0, I/1, B/8, S/5, Z/2 confusions.
    alt = list(candidate)
    if len(alt) >= 2 and alt[1] in TO_LETTER:
        alt[1] = TO_LETTER[alt[1]]
    for i in range(2, len(alt)):
        if alt[i] in TO_LETTER and not is_valid_plate("".join(alt), normalized_mode):
            before = alt[i]
            alt[i] = TO_LETTER[before]
            if not is_valid_plate("".join(alt), normalized_mode):
                alt[i] = before
    return "".join(alt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate/correct Chinese license plates.")
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--plate-mode", default="generic")
    args = parser.parse_args()
    for text in args.texts:
        corrected = correct_plate(text, plate_mode=args.plate_mode)
        print(f"{text}\t{corrected}\tvalid={is_valid_plate(corrected, plate_mode=args.plate_mode)}")


if __name__ == "__main__":
    main()
