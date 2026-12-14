"""End-to-end Task 1 pipeline runner for FremontFlow.

Executes all four Task 1 stages in order with clear progress reporting and
structured error handling:
  1. Data preprocessing
  2. Data validation
  3. Exploratory data analysis
  4. Data insights PDF report generation
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from src.config import (
    ANOMALY_SUMMARY_PATH,
    CLEANED_DATA_PATH,
    DATA_CLEANING_LOG_PATH,
    DATA_QUALITY_SUMMARY_PATH,
    EDA_METRICS_PATH,
    FIGURES_DIR,
    HISTORICAL_END_TS,
    HISTORICAL_START_TS,
    HOURLY_STATS_PATH,
    MISSING_VALUE_SUMMARY_PATH,
    MONTHLY_STATS_PATH,
    OVERNIGHT_STATS_PATH,
    RAW_DATA_PATH,
    TASK1_REPORT_PATH,
    TOTAL_ONLY_DATA_PATH,
    WEEKDAY_STATS_PATH,
    YEARLY_STATS_PATH,
)
from src.eda import _print_eda_summary, run_eda
from src.preprocessing import _print_summary, load_total_only_for_task2, run_preprocessing
from src.task1_report import generate_task1_report


def validate_preprocessed_outputs(dq_summary: dict) -> None:
    """Stage 2: Validate cleaned datasets, schema, boundaries, and integrity metrics."""
    required_files = [
        RAW_DATA_PATH,
        CLEANED_DATA_PATH,
        TOTAL_ONLY_DATA_PATH,
        DATA_QUALITY_SUMMARY_PATH,
        MISSING_VALUE_SUMMARY_PATH,
        DATA_CLEANING_LOG_PATH,
    ]
    missing = [str(p) for p in required_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing expected preprocessing output(s): {missing}")

    df_clean = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["Date"])
    df_total = load_total_only_for_task2(TOTAL_ONLY_DATA_PATH)

    if len(df_clean) != len(df_total):
        raise ValueError(
            f"Row count mismatch: cleaned ({len(df_clean)}) vs total-only ({len(df_total)})."
        )
    if df_clean["Date"].min() < pd.Timestamp(HISTORICAL_START_TS) or df_clean["Date"].max() > pd.Timestamp(HISTORICAL_END_TS):
        raise ValueError(
            f"Cleaned data violates historical bounds [{HISTORICAL_START_TS}, {HISTORICAL_END_TS}]."
        )
    if not df_clean["Date"].is_monotonic_increasing:
        raise ValueError("Cleaned dataset timestamps are not chronologically sorted.")

    valid_both = df_clean[["Total", "East", "West"]].notna().all(axis=1)
    mismatches = int(
        (df_clean.loc[valid_both, "Total"] != (df_clean.loc[valid_both, "East"] + df_clean.loc[valid_both, "West"])).sum()
    )
    if mismatches != 0:
        raise ValueError(f"Detected {mismatches} rows where Total != East + West.")

    if dq_summary["duplicates"]["duplicate_extra_rows"] != 0:
        raise ValueError("Unexpected unresolved duplicate timestamps in historical window.")
    if dq_summary["invalid_counts"]["total_invalid_observations"] != 0:
        raise ValueError("Unexpected invalid/negative bicycle counts detected.")

    print(
        f"      Validated {len(df_clean):,} rows, strict date bounds, Total==East+West (0 mismatches), "
        f"and leak-free Total-only schema ({int(df_total['Total'].isna().sum())} NaNs preserved)."
    )


def verify_eda_and_report_outputs(eda_summary: dict, report_path: Path) -> int:
    """Verify all EDA metrics, 10 figures, and PDF page limit (<= 2 pages)."""
    expected_metrics = [
        EDA_METRICS_PATH,
        MONTHLY_STATS_PATH,
        WEEKDAY_STATS_PATH,
        HOURLY_STATS_PATH,
        YEARLY_STATS_PATH,
        ANOMALY_SUMMARY_PATH,
        OVERNIGHT_STATS_PATH,
    ]
    missing_metrics = [str(p) for p in expected_metrics if not p.is_file()]
    if missing_metrics:
        raise FileNotFoundError(f"Missing expected EDA metric file(s): {missing_metrics}")

    expected_figures = [
        "01_monthly_traffic_trend.png",
        "02_year_over_year_comparison.png",
        "03_weekday_weekend_comparison.png",
        "04_hourly_traffic_patterns.png",
        "05_weekday_hour_heatmap.png",
        "06_east_west_comparison.png",
        "07_anomaly_analysis.png",
        "08_daily_autocorrelation.png",
        "09_missing_value_impact.png",
        "10_overnight_traffic_analysis.png",
    ]
    missing_figs = [f for f in expected_figures if not (FIGURES_DIR / f).is_file()]
    if missing_figs:
        raise FileNotFoundError(f"Missing expected figure(s): {missing_figs}")

    if not report_path.is_file():
        raise FileNotFoundError(f"Task 1 PDF report was not generated: {report_path}")

    reader = PdfReader(str(report_path))
    num_pages = len(reader.pages)
    if num_pages < 1 or num_pages > 2:
        raise ValueError(
            f"Task 1 PDF report must be 1–2 pages; generated {num_pages} pages."
        )

    # Cross-file consistency check between data_quality_summary.json and eda_summary.json
    with DATA_QUALITY_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        dq = json.load(f)
    if dq["date_coverage"]["daily_coverage_rule"]["valid_days_count"] != eda_summary["overview"]["valid_daily_observations"]:
        raise ValueError("Valid day count mismatch between data_quality_summary.json and eda_summary.json.")
    if dq["directional_regimes"]["detected_break_dates"] != eda_summary["directional_analysis"]["detected_break_dates"]:
        raise ValueError("Directional break date mismatch between preprocessing and EDA summaries.")

    return num_pages


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 74)
    print("FREMONTFLOW — TASK 1 END-TO-END PIPELINE")
    print("=" * 74)

    # Stage 1: Data preprocessing
    try:
        print("\n[Stage 1/4] Running data preprocessing...")
        dq_summary = run_preprocessing()
        _print_summary(dq_summary)
    except Exception as exc:
        print(f"[ERROR] Stage 1 (Data Preprocessing) failed: {exc}", file=sys.stderr)
        return 1

    # Stage 2: Data validation
    try:
        print("\n[Stage 2/4] Running data validation checks...")
        validate_preprocessed_outputs(dq_summary)
    except Exception as exc:
        print(f"[ERROR] Stage 2 (Data Validation) failed: {exc}", file=sys.stderr)
        return 1

    # Stage 3: Exploratory data analysis
    try:
        print("\n[Stage 3/4] Running exploratory data analysis & figure generation...")
        eda_summary = run_eda()
        _print_eda_summary(eda_summary)
    except Exception as exc:
        print(f"[ERROR] Stage 3 (Exploratory Data Analysis) failed: {exc}", file=sys.stderr)
        return 1

    # Stage 4: Data insights PDF report generation
    try:
        print("\n[Stage 4/4] Generating Task 1 Data Insights PDF report...")
        report_path = generate_task1_report()
        num_pages = verify_eda_and_report_outputs(eda_summary, report_path)
        print(f"      Generated PDF report : {report_path} ({num_pages} pages, verified <= 2 pages)")
    except Exception as exc:
        print(f"[ERROR] Stage 4 (PDF Report Generation) failed: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 74)
    print(f"TASK 1 PIPELINE COMPLETED SUCCESSFULLY in {elapsed:.1f}s")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
