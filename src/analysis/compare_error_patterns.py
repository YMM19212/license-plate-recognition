"""Compare OCR error patterns between two experiment summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.logger import setup_logger


def parse_named_path(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise ValueError(f"Expected name=path for summary argument, got: {text}")
    name, path = text.split("=", 1)
    return name.strip(), Path(path.strip())


def load_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def key_length(item: dict) -> str:
    return f"{item['target_length']}->{item['pred_length']}"


def key_confusion(item: dict) -> str:
    return f"{item['target']}->{item['prediction']}"


def as_map(items: list[dict], key_fn) -> dict[str, int]:
    return {key_fn(item): int(item["count"]) for item in items}


def render_comparison(before_name: str, before: dict, after_name: str, after: dict) -> str:
    before_lengths = as_map(before.get("length_mismatches", []), key_length)
    after_lengths = as_map(after.get("length_mismatches", []), key_length)
    before_confusions = as_map(before.get("char_confusions", []), key_confusion)
    after_confusions = as_map(after.get("char_confusions", []), key_confusion)

    length_keys = sorted(set(before_lengths) | set(after_lengths), key=lambda key: (after_lengths.get(key, 0), before_lengths.get(key, 0)), reverse=True)
    confusion_keys = sorted(set(before_confusions) | set(after_confusions), key=lambda key: (after_confusions.get(key, 0), before_confusions.get(key, 0)), reverse=True)

    lines = [
        "# Error Pattern Comparison",
        "",
        f"- Before: `{before_name}`",
        f"- After: `{after_name}`",
        "",
        "## Length Mismatch Comparison",
        "",
        "| Pattern | Before | After | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in length_keys[:10]:
        old = before_lengths.get(key, 0)
        new = after_lengths.get(key, 0)
        lines.append(f"| {key} | {old} | {new} | {new - old:+d} |")
    if not length_keys:
        lines.append("| - | 0 | 0 | 0 |")
    lines.extend(
        [
            "",
            "## Character Confusion Comparison",
            "",
            "| Confusion | Before | After | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for key in confusion_keys[:15]:
        old = before_confusions.get(key, 0)
        new = after_confusions.get(key, 0)
        lines.append(f"| {key} | {old} | {new} | {new - old:+d} |")
    if not confusion_keys:
        lines.append("| - | 0 | 0 | 0 |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare error-pattern sections from two experiment summaries.")
    parser.add_argument("--before", required=True, help="Before summary in name=path.json format")
    parser.add_argument("--after", required=True, help="After summary in name=path.json format")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    logger = setup_logger("compare_error_patterns")
    before_name, before_path = parse_named_path(args.before)
    after_name, after_path = parse_named_path(args.after)
    before = load_summary(before_path)
    after = load_summary(after_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_comparison(before_name, before, after_name, after), encoding="utf-8")
    logger.info("Saved error-pattern comparison to %s", args.output)


if __name__ == "__main__":
    main()
