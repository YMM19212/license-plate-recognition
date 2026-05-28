"""Aggregate multiple experiment summaries into one ablation table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.logger import setup_logger


def parse_item(text: str) -> tuple[str, Path]:
    """Parse one compare item: name=summary.json."""
    if "=" not in text:
        raise ValueError(f"Invalid --item value: {text}. Expected name=path.json")
    name, path = text.split("=", 1)
    name = name.strip()
    summary_path = Path(path.strip())
    if not name or not summary_path:
        raise ValueError(f"Invalid --item value: {text}. Expected name=path.json")
    return name, summary_path


def load_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a summary JSON object in {path}")
    return data


def render_comparison(items: list[tuple[str, dict]]) -> str:
    lines = [
        "# Experiment Comparison",
        "",
        "| Experiment | Samples | Det Recall | Raw Plate Acc | Final Plate Acc | Raw Char Acc | Final Char Acc | Raw CER | Final CER | Rule Fixed | Rule Hurt |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, summary in items:
        counts = summary["counts"]
        rates = summary["rates"]
        raw = summary["metrics"]["raw"]
        final = summary["metrics"]["final"]
        lines.append(
            f"| {name} | {counts['images_with_target']} | {rates['detection_recall']:.4f} | "
            f"{raw['plate_accuracy']:.4f} | {final['plate_accuracy']:.4f} | "
            f"{raw['char_accuracy']:.4f} | {final['char_accuracy']:.4f} | "
            f"{raw['cer']:.4f} | {final['cer']:.4f} | {counts['rule_fixed']} | {counts['rule_hurt']} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare multiple experiment_summary.json files.")
    parser.add_argument(
        "--item",
        action="append",
        default=[],
        help="Experiment summary entry in the form name=path/to/summary.json. Can be repeated.",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/reports/experiment_comparison.md"))
    args = parser.parse_args()

    logger = setup_logger("compare_experiments")
    if len(args.item) < 2:
        raise ValueError("Please provide at least two --item entries for comparison.")

    items = []
    for raw_item in args.item:
        name, path = parse_item(raw_item)
        items.append((name, load_summary(path)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_comparison(items), encoding="utf-8")
    logger.info("Saved comparison table to %s", args.output)


if __name__ == "__main__":
    main()
