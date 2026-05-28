"""Generate markdown, JSON and CSV evaluation artifacts from pipeline predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.pipeline_report import (
    build_case_rows,
    load_prediction_records,
    render_markdown_report,
    summarize_case_rows,
    write_case_rows_csv,
)
from src.utils.logger import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pipeline_predictions.json into report artifacts.")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to pipeline_predictions.json.")
    parser.add_argument("--name", default="experiment", help="Experiment name shown in reports.")
    parser.add_argument("--report", type=Path, default=Path("outputs/reports/experiment_report.md"))
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/reports/experiment_summary.json"))
    parser.add_argument("--cases-csv", type=Path, default=Path("outputs/reports/case_details.csv"))
    args = parser.parse_args()

    logger = setup_logger("evaluate_pipeline")
    records = load_prediction_records(args.predictions)
    rows = build_case_rows(records)
    summary = summarize_case_rows(rows, experiment_name=args.name)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_markdown_report(summary), encoding="utf-8")
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_case_rows_csv(rows, args.cases_csv)

    logger.info("Saved markdown report to %s", args.report)
    logger.info("Saved summary json to %s", args.summary_json)
    logger.info("Saved case csv to %s", args.cases_csv)


if __name__ == "__main__":
    main()
