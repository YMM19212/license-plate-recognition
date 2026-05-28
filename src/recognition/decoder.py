"""CTC decoding helpers with beam search and plate-format scoring."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from src.recognition.alphabet import BLANK_IDX, decode
from src.recognition.plate_mode import PlateValidity, validate_plate_text


def _logaddexp(a: float, b: float) -> float:
    if math.isinf(a) and a < 0:
        return b
    if math.isinf(b) and b < 0:
        return a
    hi = max(a, b)
    lo = min(a, b)
    return hi + math.log1p(math.exp(lo - hi))


@dataclass(frozen=True)
class DecodedCandidate:
    """One OCR sequence candidate after CTC decoding and constraint scoring."""

    text: str
    log_prob: float
    normalized_log_prob: float
    score: float
    confidence: float
    validity: PlateValidity

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["validity"] = asdict(self.validity)
        return data


@dataclass(frozen=True)
class RecognitionResult:
    """Best decoded OCR result plus optional beam candidates."""

    text: str
    score: float
    confidence: float
    candidate: DecodedCandidate
    candidates: list[DecodedCandidate]


def candidate_score(text: str, normalized_log_prob: float, mode: str = "generic") -> tuple[float, PlateValidity]:
    validity = validate_plate_text(text, mode)
    score = normalized_log_prob
    if validity.expected_length is None:
        if validity.exact_length:
            score += 0.10
    else:
        if validity.exact_length:
            score += 0.45
        else:
            score -= 0.22 * abs(len(text) - validity.expected_length)
    score += 0.25 if validity.province_valid else -0.30
    score += 0.20 if validity.city_valid else -0.25
    score += 0.18 if validity.tail_valid else -0.22
    score += 0.22 if validity.position_valid else -0.18
    score += 0.45 if validity.valid else -0.25
    return score, validity


def _build_candidate(text: str, log_prob: float, mode: str) -> DecodedCandidate:
    normalized_log_prob = log_prob / max(1, len(text))
    score, validity = candidate_score(text, normalized_log_prob, mode)
    confidence = max(0.0, min(1.0, math.exp(max(-20.0, normalized_log_prob))))
    return DecodedCandidate(
        text=text,
        log_prob=log_prob,
        normalized_log_prob=normalized_log_prob,
        score=score,
        confidence=confidence,
        validity=validity,
    )


def greedy_decode_logits(logits: torch.Tensor, mode: str = "generic") -> list[DecodedCandidate]:
    log_probs = F.log_softmax(logits, dim=1).detach().cpu()
    max_log_probs, indices = log_probs.max(dim=1)
    text = decode(indices.tolist())
    return [_build_candidate(text, float(max_log_probs.sum().item()), mode)]


def beam_search_decode_logits(logits: torch.Tensor, beam_width: int = 10, mode: str = "generic") -> list[DecodedCandidate]:
    log_probs = F.log_softmax(logits, dim=1).detach().cpu()
    beams: dict[tuple[int, ...], float] = {(): 0.0}

    for timestep in range(log_probs.size(0)):
        next_beams: dict[tuple[int, ...], float] = {}
        step = log_probs[timestep]
        for path, prefix_log_prob in beams.items():
            for index, log_prob in enumerate(step.tolist()):
                extended = path + (index,)
                next_value = prefix_log_prob + float(log_prob)
                if extended in next_beams:
                    next_beams[extended] = _logaddexp(next_beams[extended], next_value)
                else:
                    next_beams[extended] = next_value
        beams = dict(sorted(next_beams.items(), key=lambda item: item[1], reverse=True)[: max(beam_width, 1)])

    merged: dict[str, float] = {}
    for path, log_prob in beams.items():
        text = decode(list(path))
        merged[text] = _logaddexp(merged.get(text, float("-inf")), log_prob)

    candidates = [_build_candidate(text, log_prob, mode) for text, log_prob in merged.items()]
    candidates.sort(
        key=lambda item: (
            item.score,
            item.validity.valid,
            item.validity.position_valid,
            item.normalized_log_prob,
            item.log_prob,
        ),
        reverse=True,
    )
    return candidates[: max(beam_width, 1)] or [_build_candidate("", float("-inf"), mode)]


def decode_logits(
    logits: torch.Tensor,
    method: str = "greedy",
    beam_width: int = 10,
    plate_mode: str = "generic",
) -> list[DecodedCandidate]:
    if method == "beam":
        return beam_search_decode_logits(logits, beam_width=beam_width, mode=plate_mode)
    return greedy_decode_logits(logits, mode=plate_mode)


def decode_batch(
    logits: torch.Tensor,
    method: str = "greedy",
    beam_width: int = 10,
    plate_mode: str = "generic",
) -> list[RecognitionResult]:
    results: list[RecognitionResult] = []
    for batch_index in range(logits.size(1)):
        candidates = decode_logits(logits[:, batch_index, :], method=method, beam_width=beam_width, plate_mode=plate_mode)
        best = candidates[0]
        results.append(
            RecognitionResult(
                text=best.text,
                score=best.score,
                confidence=best.confidence,
                candidate=best,
                candidates=candidates,
            )
        )
    return results
