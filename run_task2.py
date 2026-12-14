"""End-to-end Task 2 pipeline runner for FremontFlow (daily forecasting, Dec 1-7, 2026).

Stages:
  1. Daily Total-only preprocessing        -> data/daily_crossings.csv
  2. Chronological backtesting & selection -> outputs/metrics/daily_*.csv/json
     (13 folds x 13 candidates; reused if outputs already exist, unless
     `--rerun-backtest` is passed)
  3. Final refit & 7-day forecast           -> outputs/daily_predictions.csv,
                                               outputs/metrics/daily_forecast_summary.json
  4. Figures 11-16                          -> outputs/figures/
  5. Technical PDF report (<= 2 pages)      -> reports/Task_2_Technical_Forecast_Report.pdf
  6. Output validation

Usage:
    python run_task2.py                  # reuse existing backtest results
    python run_task2.py --rerun-backtest # recompute all backtests (slower)
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from pypdf import PdfReader

from src.config import (
    DAILY_BACKTEST_PREDICTIONS_PATH,
    DAILY_CROSSINGS_PATH,
    DAILY_FORECAST_SUMMARY_PATH,
    DAILY_MODEL_COMPARISON_PATH,
    DAILY_MODEL_SELECTION_PATH,
    DAILY_PREDICTIONS_CSV_PATH,
    FIGURES_DIR,
    FORECAST_END_DATE,
    FORECAST_START_DATE,
    HISTORICAL_END_DATE,
    TRAINING_WINDOW_COMPARISON_PATH,
)

BACKTEST_OUTPUTS = (
    DAILY_MODEL_COMPARISON_PATH,
    TRAINING_WINDOW_COMPARISON_PATH,
    DAILY_BACKTEST_PREDICTIONS_PATH,
    DAILY_MODEL_SELECTION_PATH,
)
TASK2_FIGURES = (
    "11_daily_model_comparison.png",
    "12_training_window_comparison.png",
    "13_daily_backtest.png",
    "14_daily_forecast.png",
    "15_daily_residual_analysis.png",
)


def validate_task2_outputs(report_path) -> None:
    """Stage 6: exactly seven valid predictions, consistent outputs, 1-2 page report."""
    daily = pd.read_csv(DAILY_CROSSINGS_PATH, parse_dates=["Date"])
    if daily["Date"].max() > pd.Timestamp(HISTORICAL_END_DATE):
        raise ValueError("daily_crossings.csv contains observations after the historical cutoff.")
    if {"East", "West"} & set(daily.columns):
        raise ValueError("Directional columns found in the Task 2 dataset.")

    preds = pd.read_csv(DAILY_PREDICTIONS_CSV_PATH)
    expected = pd.date_range(FORECAST_START_DATE, FORECAST_END_DATE, freq="D").strftime("%Y-%m-%d").tolist()
    if len(preds) != 7 or preds["Date"].tolist() != expected:
        raise ValueError(f"Expected exactly 7 predictions for {expected}, got {preds['Date'].tolist()}")
    value_cols = [c for c in ("Seasonal_Naive", "Selected_Model_Prediction", "Lower_Bound", "Upper_Bound") if c in preds]
    vals = preds[value_cols].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals < 0).any():
        raise ValueError("Predictions must be finite and nonnegative.")
    if not (preds["Difference"] == preds["Selected_Model_Prediction"] - preds["Seasonal_Naive"]).all():
        raise ValueError("Difference column is inconsistent.")

    # Seasonal Naive must equal the observed Nov 24-30 totals
    ref = daily.set_index("Date")["Total"].reindex(pd.to_datetime(expected) - pd.Timedelta(days=7))
    if not np.allclose(ref.to_numpy(dtype=float), preds["Seasonal_Naive"].to_numpy(dtype=float)):
        raise ValueError("Seasonal Naive values do not match the Nov 24-30 observed totals.")

    with DAILY_FORECAST_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    with DAILY_MODEL_SELECTION_PATH.open("r", encoding="utf-8") as f:
        selection = json.load(f)
    if summary["selected_model"] != selection["selected_model"]["model_id"]:
        raise ValueError("Selected model differs between selection JSON and forecast summary.")
    json_preds = [r["selected_prediction_rounded"] for r in summary["seven_day_forecasts"]]
    if json_preds != preds["Selected_Model_Prediction"].tolist():
        raise ValueError("Forecast summary JSON and predictions CSV disagree.")
    cmp_df = pd.read_csv(DAILY_MODEL_COMPARISON_PATH)
    sel_all = cmp_df[(cmp_df["evaluation_split"] == "all_folds") & (cmp_df["model_id"] == summary["selected_model"])].iloc[0]
    if abs(sel_all["mae"] - summary["actual_evaluation_metrics"]["all_13_folds_combined"]["selected_mae"]) > 1e-6:
        raise ValueError("MAE mismatch between model comparison CSV and forecast summary.")

    missing = [f for f in TASK2_FIGURES if not (FIGURES_DIR / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Task 2 figure(s): {missing}")

    pages = len(PdfReader(str(report_path)).pages)
    if not 1 <= pages <= 2:
        raise ValueError(f"Task 2 report must be 1-2 pages; got {pages}.")
    print(f"      Validated 7 predictions ({expected[0]} .. {expected[-1]}), cross-file consistency, "
          f"{len(TASK2_FIGURES)}+ figures and a {pages}-page report.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rerun-backtest", action="store_true", help="Recompute all 13-fold backtests and model selection.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    print("=" * 74)
    print("FREMONTFLOW — TASK 2 DAILY FORECASTING PIPELINE")
    print("=" * 74)
    stages = [
        "Daily Total-only preprocessing",
        "Chronological backtesting & model selection",
        "Final refit & December 1-7 forecast",
        "Figures 11-16",
        "Technical PDF report",
        "Output validation",
    ]
    n = len(stages)
    report_path = None
    for i, name in enumerate(stages, start=1):
        print(f"\n[Stage {i}/{n}] {name}...")
        try:
            if i == 1:
                from src.daily_preprocessing import run_daily_preprocessing
                run_daily_preprocessing()
            elif i == 2:
                if args.rerun_backtest or not all(p.is_file() for p in BACKTEST_OUTPUTS):
                    from src.model_selection import run_backtesting_and_selection
                    run_backtesting_and_selection()
                else:
                    print("      Reusing existing backtest outputs (pass --rerun-backtest to recompute).")
            elif i == 3:
                from src.daily_forecast import _print_final_forecast, generate_final_december_forecast
                _print_final_forecast(generate_final_december_forecast())
            elif i == 4:
                from src.task2_visualization import generate_task2_figures
                for p in generate_task2_figures():
                    print(f"      Saved {p.name}")
            elif i == 5:
                from src.task2_report import generate_task2_report
                report_path = generate_task2_report()
                print(f"      Generated {report_path}")
            else:
                validate_task2_outputs(report_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Stage {i} ({name}) failed: {exc}", file=sys.stderr)
            return 1

    print("\n" + "=" * 74)
    print(f"TASK 2 PIPELINE COMPLETED SUCCESSFULLY in {time.perf_counter() - t0:.1f}s")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
