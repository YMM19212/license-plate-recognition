from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.alphabet import BLANK_IDX, CHAR_TO_IDX
from src.recognition.decoder import decode_logits
from src.recognition.plate_mode import validate_plate_text


class DecoderTests(unittest.TestCase):
    def test_green8_validation_rejects_wrong_shape(self) -> None:
        valid = validate_plate_text("皖AD12345", mode="green8")
        self.assertTrue(valid.valid)

        wrong_length = validate_plate_text("皖AD1234", mode="green8")
        self.assertFalse(wrong_length.valid)
        self.assertFalse(wrong_length.exact_length)

        wrong_city = validate_plate_text("皖1D12345", mode="green8")
        self.assertFalse(wrong_city.valid)
        self.assertFalse(wrong_city.city_valid)

    def test_beam_prefers_valid_green8_when_greedy_drops_tail(self) -> None:
        target = "皖AD12345"
        timesteps = len(target)
        num_classes = len(CHAR_TO_IDX)
        logits = torch.full((timesteps, num_classes), -8.0)
        for step, ch in enumerate(target[:-1]):
            logits[step, CHAR_TO_IDX[ch]] = 8.0

        logits[-1, BLANK_IDX] = 7.0
        logits[-1, CHAR_TO_IDX[target[-1]]] = 6.9

        greedy = decode_logits(logits, method="greedy", plate_mode="green8")[0]
        beam = decode_logits(logits, method="beam", beam_width=5, plate_mode="green8")[0]

        self.assertEqual(greedy.text, "皖AD1234")
        self.assertFalse(greedy.validity.valid)
        self.assertEqual(beam.text, target)
        self.assertTrue(beam.validity.valid)


if __name__ == "__main__":
    unittest.main()
