"""Utilities for evaluating end-to-end pipeline predictions."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.recognition.metrics import summarize_metrics
from src.utils.image_ops import parse_ccpd_filename, safe_imread


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _best_detection(record: dict[str, Any]) -> dict[str, Any] | None:
    detections = record.get("detections") or []
    return detections[0] if detections else None


def _plate_type(target: str) -> str:
    if len(target) == 7:
        return "ordinary_7"
    if len(target) == 8:
        return "new_energy_8"
    return "other"


def _size_bucket(image_path: str) -> tuple[str, float]:
    parsed = parse_ccpd_filename(Path(image_path))
    if not parsed:
        return "unknown", 0.0
    x1, y1, x2, y2 = parsed.bbox
    bbox_area = max(0, x2 - x1) * max(0, y2 - y1)
    image = safe_imread(Path(image_path))
    if image is not None:
        height, width = image.shape[:2]
        image_area = max(1, width * height)
    else:
        image_area = 720 * 1160
    ratio = _safe_div(bbox_area, image_area)
    if ratio < 0.02:
        return "small", ratio
    if ratio < 0.04:
        return "medium", ratio
    return "large", ratio


def _edge_angle_deg(p1: tuple[int, int], p2: tuple[int, int]) -> float:
    return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))


def _tilt_bucket(image_path: str) -> tuple[str, float]:
    parsed = parse_ccpd_filename(Path(image_path))
    if not parsed:
        return "unknown", 0.0
    points = parsed.points
    top_angle = abs(_edge_angle_deg(points[0], points[1]))
    bottom_angle = abs(_edge_angle_deg(points[3], points[2]))
    tilt = (top_angle + bottom_angle) / 2.0
    if tilt <= 5.0:
        return "low", tilt
    if tilt <= 12.0:
        return "medium", tilt
    return "high", tilt


def _bucket_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    targets = [row["target"] for row in rows]
    raw_preds = [row["raw_pred"] for row in rows]
    final_preds = [row["final_pred"] for row in rows]
    raw = summarize_metrics(raw_preds, targets) if targets else summarize_metrics([], [])
    final = summarize_metrics(final_preds, targets) if targets else summarize_metrics([], [])
    return {
        "samples": len(rows),
        "raw_char_accuracy": raw["char_accuracy"],
        "raw_plate_accuracy": raw["plate_accuracy"],
        "raw_cer": raw["cer"],
        "final_char_accuracy": final["char_accuracy"],
        "final_plate_accuracy": final["plate_accuracy"],
        "final_cer": final["cer"],
    }


def build_case_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize pipeline prediction records into flat per-image rows."""
    rows: list[dict[str, Any]] = []
    for record in records:
        image = str(record.get("image", ""))
        target = str(record.get("target") or "")
        det = _best_detection(record)
        raw_pred = str(det.get("raw_text", "")) if det else ""
        final_pred = str(det.get("plate", "")) if det else ""
        det_conf = float(det.get("det_confidence", 0.0)) if det else 0.0
        rec_conf = float(det.get("rec_confidence", 0.0)) if det else 0.0
        final_conf = float(det.get("confidence", 0.0)) if det else 0.0
        detections = record.get("detections") or []
        size_bucket, bbox_area_ratio = _size_bucket(image)
        tilt_bucket, tilt_deg = _tilt_bucket(image)
        rows.append(
            {
                "image": image,
                "visualization": str(record.get("visualization", "")),
                "target": target,
                "raw_pred": raw_pred,
                "final_pred": final_pred,
                "target_length": len(target),
                "raw_pred_length": len(raw_pred),
                "final_pred_length": len(final_pred),
                "detected": bool(det),
                "detections_count": len(detections),
                "det_confidence": det_conf,
                "rec_confidence": rec_conf,
                "final_confidence": final_conf,
                "plate_type": _plate_type(target) if target else "unknown",
                "size_bucket": size_bucket,
                "bbox_area_ratio": bbox_area_ratio,
                "tilt_bucket": tilt_bucket,
                "tilt_deg": tilt_deg,
                "rule_changed": bool(det) and raw_pred != final_pred,
                "rule_fixed": bool(det) and raw_pred != target and final_pred == target,
                "rule_hurt": bool(det) and raw_pred == target and final_pred != target,
                "raw_correct": bool(det) and raw_pred == target,
                "final_correct": bool(det) and final_pred == target,
                "error_type": (
                    "no_target"
                    if not target
                    else "detection_miss"
                    if not det
                    else "correct_after_rule"
                    if final_pred == target and raw_pred != target
                    else "ocr_error"
                    if final_pred != target
                    else "correct"
                ),
            }
        )
    return rows


def summarize_case_rows(rows: list[dict[str, Any]], experiment_name: str = "experiment") -> dict[str, Any]:
    """Build a rich experiment summary from flat per-image rows."""
    targeted = [row for row in rows if row["target"]]
    detected = [row for row in targeted if row["detected"]]
    raw_targets = [row["target"] for row in targeted]
    raw_preds = [row["raw_pred"] for row in targeted]
    final_preds = [row["final_pred"] for row in targeted]
    raw_metrics = summarize_metrics(raw_preds, raw_targets) if targeted else summarize_metrics([], [])
    final_metrics = summarize_metrics(final_preds, raw_targets) if targeted else summarize_metrics([], [])

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
        "plate_type": defaultdict(list),
        "size_bucket": defaultdict(list),
        "tilt_bucket": defaultdict(list),
    }
    for row in targeted:
        grouped["plate_type"][row["plate_type"]].append(row)
        grouped["size_bucket"][row["size_bucket"]].append(row)
        grouped["tilt_bucket"][row["tilt_bucket"]].append(row)

    top_confusions = Counter(
        (row["target"], row["final_pred"]) for row in targeted if row["detected"] and row["target"] != row["final_pred"]
    )
    length_pairs = Counter(
        (row["target_length"], row["final_pred_length"])
        for row in targeted
        if row["detected"] and row["target"] != row["final_pred"]
    )
    char_confusions = Counter()
    for row in targeted:
        if not row["detected"] or row["target"] == row["final_pred"]:
            continue
        for target_ch, pred_ch in zip(row["target"], row["final_pred"]):
            if target_ch != pred_ch:
                char_confusions[(target_ch, pred_ch)] += 1
    error_rows = [row for row in targeted if row["error_type"] in {"detection_miss", "ocr_error"}]
    error_rows.sort(key=lambda row: (row["error_type"], row["final_confidence"]))

    return {
        "experiment_name": experiment_name,
        "counts": {
            "total_images": len(rows),
            "images_with_target": len(targeted),
            "detection_hits": len(detected),
            "detection_misses": len(targeted) - len(detected),
            "multiple_detections": sum(1 for row in targeted if row["detections_count"] > 1),
            "rule_changed": sum(1 for row in targeted if row["rule_changed"]),
            "rule_fixed": sum(1 for row in targeted if row["rule_fixed"]),
            "rule_hurt": sum(1 for row in targeted if row["rule_hurt"]),
        },
        "rates": {
            "detection_recall": _safe_div(len(detected), len(targeted)),
            "avg_detections_per_image": _safe_div(sum(row["detections_count"] for row in targeted), len(targeted)),
        },
        "metrics": {
            "raw": raw_metrics,
            "final": final_metrics,
        },
        "breakdowns": {
            axis: {bucket: _bucket_metrics(bucket_rows) for bucket, bucket_rows in sorted(values.items())}
            for axis, values in grouped.items()
        },
        "error_types": dict(Counter(row["error_type"] for row in targeted)),
        "top_confusions": [
            {"target": target, "prediction": prediction, "count": count}
            for (target, prediction), count in top_confusions.most_common(10)
        ],
        "length_mismatches": [
            {"target_length": target_len, "pred_length": pred_len, "count": count}
            for (target_len, pred_len), count in length_pairs.most_common(10)
        ],
        "char_confusions": [
            {"target": target_ch, "prediction": pred_ch, "count": count}
            for (target_ch, pred_ch), count in char_confusions.most_common(20)
        ],
        "sample_errors": error_rows[:10],
    }


def load_prediction_records(path: Path) -> list[dict[str, Any]]:
    """Load saved pipeline predictions."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of prediction records in {path}")
    return data


def _render_breakdown_table(title: str, buckets: dict[str, dict[str, float]]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| Bucket | Samples | Final Plate Acc | Final Char Acc | Final CER | Raw Plate Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for bucket, stats in buckets.items():
        lines.append(
            "| "
            f"{bucket} | {int(stats['samples'])} | {stats['final_plate_accuracy']:.4f} | "
            f"{stats['final_char_accuracy']:.4f} | {stats['final_cer']:.4f} | {stats['raw_plate_accuracy']:.4f} |"
        )
    lines.append("")
    return lines


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a markdown experiment report."""
    counts = summary["counts"]
    rates = summary["rates"]
    raw = summary["metrics"]["raw"]
    final = summary["metrics"]["final"]
    lines = [
        "# Experiment Report",
        "",
        f"- Experiment: `{summary['experiment_name']}`",
        f"- Samples with target: `{counts['images_with_target']}`",
        f"- Detection recall: `{rates['detection_recall']:.4f}`",
        f"- Avg detections per image: `{rates['avg_detections_per_image']:.2f}`",
        "",
        "## Overall Metrics",
        "",
        "| Stage | Character Accuracy | Plate Accuracy | CER | Avg Edit Distance |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Raw OCR | {raw['char_accuracy']:.4f} | {raw['plate_accuracy']:.4f} | {raw['cer']:.4f} | {raw['avg_edit_distance']:.4f} |",
        f"| Final Output | {final['char_accuracy']:.4f} | {final['plate_accuracy']:.4f} | {final['cer']:.4f} | {final['avg_edit_distance']:.4f} |",
        "",
        "## Stage Contribution",
        "",
        f"- Detection misses: `{counts['detection_misses']}`",
        f"- Multi-detection images: `{counts['multiple_detections']}`",
        f"- Rule changed output: `{counts['rule_changed']}`",
        f"- Rule fixed errors: `{counts['rule_fixed']}`",
        f"- Rule hurt cases: `{counts['rule_hurt']}`",
        "",
    ]

    lines.extend(_render_breakdown_table("By Plate Type", summary["breakdowns"]["plate_type"]))
    lines.extend(_render_breakdown_table("By Plate Size", summary["breakdowns"]["size_bucket"]))
    lines.extend(_render_breakdown_table("By Tilt Severity", summary["breakdowns"]["tilt_bucket"]))

    lines.extend(
        [
            "## Error Type Distribution",
            "",
            "| Type | Count |",
            "| --- | ---: |",
        ]
    )
    for name, count in sorted(summary["error_types"].items()):
        lines.append(f"| {name} | {count} |")
    lines.append("")

    lines.extend(
        [
            "## Top Confusions",
            "",
            "| Target | Prediction | Count |",
            "| --- | --- | ---: |",
        ]
    )
    for item in summary["top_confusions"]:
        lines.append(f"| {item['target']} | {item['prediction']} | {item['count']} |")
    if not summary["top_confusions"]:
        lines.append("| - | - | 0 |")
    lines.append("")

    lines.extend(
        [
            "## Length Mismatch Patterns",
            "",
            "| Target Length | Pred Length | Count |",
            "| ---: | ---: | ---: |",
        ]
    )
    for item in summary["length_mismatches"]:
        lines.append(f"| {item['target_length']} | {item['pred_length']} | {item['count']} |")
    if not summary["length_mismatches"]:
        lines.append("| 0 | 0 | 0 |")
    lines.append("")

    lines.extend(
        [
            "## Top Character Confusions",
            "",
            "| Target | Prediction | Count |",
            "| --- | --- | ---: |",
        ]
    )
    for item in summary["char_confusions"]:
        lines.append(f"| {item['target']} | {item['prediction']} | {item['count']} |")
    if not summary["char_confusions"]:
        lines.append("| - | - | 0 |")
    lines.append("")

    lines.extend(
        [
            "## Sample Error Cases",
            "",
            "| Image | Error Type | Target | Raw | Final | Final Conf |",
            "| --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for row in summary["sample_errors"]:
        image_name = Path(row["image"]).name
        lines.append(
            f"| {image_name} | {row['error_type']} | {row['target']} | {row['raw_pred']} | "
            f"{row['final_pred']} | {row['final_confidence']:.2f} |"
        )
    if not summary["sample_errors"]:
        lines.append("| - | - | - | - | - | 0.00 |")
    lines.append("")

    return "\n".join(lines) + "\n"


def write_case_rows_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write flat per-image details as CSV for spreadsheet analysis."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image",
        "visualization",
        "target",
        "raw_pred",
        "final_pred",
        "target_length",
        "raw_pred_length",
        "final_pred_length",
        "detected",
        "detections_count",
        "det_confidence",
        "rec_confidence",
        "final_confidence",
        "plate_type",
        "size_bucket",
        "bbox_area_ratio",
        "tilt_bucket",
        "tilt_deg",
        "rule_changed",
        "rule_fixed",
        "rule_hurt",
        "raw_correct",
        "final_correct",
        "error_type",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
