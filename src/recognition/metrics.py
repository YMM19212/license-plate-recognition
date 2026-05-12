"""OCR metrics for plate recognition."""

from __future__ import annotations


def edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance."""
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, start=1):
            old = dp[j]
            cost = 0 if ca == cb else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = old
    return dp[-1]


def char_accuracy(preds: list[str], targets: list[str]) -> float:
    """Position-wise character accuracy over all target characters."""
    total = 0
    correct = 0
    for pred, target in zip(preds, targets):
        total += len(target)
        correct += sum(1 for p, t in zip(pred, target) if p == t)
    return correct / total if total else 0.0


def plate_accuracy(preds: list[str], targets: list[str]) -> float:
    """Exact plate string accuracy."""
    return sum(p == t for p, t in zip(preds, targets)) / len(targets) if targets else 0.0


def cer(preds: list[str], targets: list[str]) -> float:
    """Character error rate based on edit distance."""
    total_chars = sum(len(t) for t in targets)
    if total_chars == 0:
        return 0.0
    return sum(edit_distance(p, t) for p, t in zip(preds, targets)) / total_chars


def summarize_metrics(preds: list[str], targets: list[str]) -> dict[str, float]:
    """Return all OCR metrics in one dictionary."""
    return {
        "char_accuracy": char_accuracy(preds, targets),
        "plate_accuracy": plate_accuracy(preds, targets),
        "cer": cer(preds, targets),
        "avg_edit_distance": (
            sum(edit_distance(p, t) for p, t in zip(preds, targets)) / len(targets) if targets else 0.0
        ),
    }

