"""Comprehensive validation tests for the FremontFlow preprocessing pipeline."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    CLEANED_DATA_PATH,
    DATA_CLEANING_LOG_PATH,
    DATA_QUALITY_SUMMARY_PATH,
    HISTORICAL_END_TS,
    HISTORICAL_START_TS,
    MISSING_VALUE_SUMMARY_PATH,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    STANDARD_COLUMNS,
    TOTAL_ONLY_DATA_PATH,
)
from src.preprocessing import (
    aggregate_daily_totals,
    detect_invalid_counts,
    detect_suspected_zero_outages,
    filter_historical_period,
    get_valid_backtest_days_mask,
    impute_total_only_past_only,
    investigate_and_handle_duplicates,
    load_raw_data,
    load_total_only_for_task2,
    preprocess_historical_data,
    run_preprocessing,
)


def test_config_paths_are_relative_and_raw_exists() -> None:
    assert PROJECT_ROOT.exists()
    assert RAW_DATA_PATH == PROJECT_ROOT / "data" / "fremont_bridge_raw.csv"
    assert RAW_DATA_PATH.is_file()


def test_duplicate_timestamp_dst_aware_handling() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2024-11-03 00:00:00",
                    "2024-11-03 01:00:00",  # DST fall-back 1st hour
                    "2024-11-03 01:00:00",  # DST fall-back 2nd hour (distinct counts)
                    "2024-11-03 02:00:00",
                    "2024-11-03 02:00:00",  # Exact non-DST duplicate
                ]
            ),
            "Total": [10.0, 12.0, 8.0, 5.0, 5.0],
            "East": [4.0, 5.0, 3.0, 2.0, 2.0],
            "West": [6.0, 7.0, 5.0, 3.0, 3.0],
        }
    )
    resolved, report, logs = investigate_and_handle_duplicates(df)
    assert len(resolved) == 3
    assert report["dst_related_duplicate_timestamps"] == 1
    assert report["non_dst_duplicate_timestamps"] == 1
    dst_row = resolved.loc[resolved["Date"] == pd.Timestamp("2024-11-03 01:00:00")].iloc[0]
    assert dst_row["Total"] == 20.0
    non_dst_row = resolved.loc[resolved["Date"] == pd.Timestamp("2024-11-03 02:00:00")].iloc[0]
    assert non_dst_row["Total"] == 5.0
    assert len(logs) == 2


def test_invalid_counts_and_zero_outage_detection() -> None:
    ts = pd.date_range("2025-01-01 00:00:00", periods=48, freq="h")
    df = pd.DataFrame({"Date": ts, "Total": 10.0, "East": 4.0, "West": 6.0})
    df.loc[0, "East"] = -1.0
    df.loc[1:3, ["Total", "East", "West"]] = 0.0  # 3h genuine overnight zeros
    df.loc[10:34, ["Total", "East", "West"]] = 0.0  # 25h suspected zero outage

    invalid = detect_invalid_counts(df)
    assert invalid["East"]["negative_count"] == 1
    assert invalid["total_invalid_observations"] == 1

    outage_flags = detect_suspected_zero_outages(df, min_consecutive_hours=24)
    assert int(outage_flags.sum()) == 25
    assert not outage_flags.iloc[1:4].any()


def test_imputation_policy_outage_boundary_and_total_only_no_leakage() -> None:
    ts = pd.date_range("2025-01-01 00:00:00", periods=24 * 21, freq="h")
    east = (ts.hour * 2 + 10).astype(float)
    west = (ts.hour * 3 + 5).astype(float)
    df = pd.DataFrame({"Date": ts, "Total": east + west, "East": east, "West": west})

    # Case 1: Only Total missing -> EDA reconstructs from East+West; Total-only keeps NaN
    df.loc[100, "Total"] = np.nan
    # Case 2: Short 2-hour gap -> time interpolation
    df.loc[150:151, ["Total", "East", "West"]] = np.nan
    # Case 3: Medium 6-hour gap -> same-weekday, same-hour median
    df.loc[200:205, ["Total", "East", "West"]] = np.nan
    # Case 4: Contiguous 26-hour all-zero outage -> outage + 1h boundaries set to NaN, NOT imputed
    df.loc[300:325, ["Total", "East", "West"]] = 0.0

    df_clean, df_total_only, _, _, _ = preprocess_historical_data(df)

    # Case 1
    assert df_clean.loc[100, "imputation_method"] == "reconstructed_from_east_west"
    assert pd.isna(df_total_only.loc[100, "Total"])
    # Case 2
    assert (df_clean.loc[150:151, "imputation_method"] == "time_interpolation").all()
    # Case 3
    assert (df_clean.loc[200:205, "imputation_method"] == "same_weekday_hour_median").all()
    # Case 4: 26 outage + 2 boundary = 28 hours -> NaN in both cleaned & total_only
    assert int(df_clean["is_suspected_zero_outage"].sum()) == 26
    assert int(df_clean["is_outage_boundary"].sum()) == 2
    assert df_clean.loc[299:326, "Total"].isna().all()
    assert df_total_only.loc[299:326, "Total"].isna().all()
    assert (df_clean.loc[299:326, "imputation_method"] == "not_imputed_large_gap").all()


def test_task2_guards_and_past_only_imputation() -> None:
    # Guard must reject cleaned file (contains East/West and wrong filename)
    with pytest.raises(AssertionError):
        load_total_only_for_task2(CLEANED_DATA_PATH)

    # Past-only fold imputation must NEVER use future observations
    ts = pd.date_range("2025-01-01 00:00:00", periods=24 * 21, freq="h")
    vals = np.full(len(ts), 100.0)
    # Put a distinctive future value (9999.0) after the gap to detect any future leakage
    gap_idx = 24 * 14 + 8  # Week 3, hour 8
    vals[gap_idx] = np.nan
    vals[gap_idx + 24 * 7 - 24 :] = 9999.0
    train_df = pd.DataFrame({"Date": ts, "Total": vals})
    filled = impute_total_only_past_only(train_df, lookback_weeks=4)
    assert filled.loc[gap_idx, "Total"] == 100.0

    # Backtest mask excludes NaN/outage days
    daily_df = pd.DataFrame(
        {
            "Date": pd.date_range("2026-11-11", periods=3, freq="D"),
            "Total": [2000.0, np.nan, 2100.0],
            "is_valid_day": [True, False, True],
        }
    )
    mask = get_valid_backtest_days_mask(daily_df)
    assert mask.tolist() == [True, False, True]


def test_end_to_end_actual_dataset_preprocessing() -> None:
    df_raw, parse_diag = load_raw_data(RAW_DATA_PATH)
    assert list(df_raw.columns) == list(STANDARD_COLUMNS)
    assert df_raw["Date"].is_monotonic_increasing
    assert parse_diag["raw_unparseable_dates"] == 0
    assert parse_diag["comma_formatted_values"]["Total"] == 4

    df_hist, filter_counts = filter_historical_period(df_raw)
    assert df_hist["Date"].min() == pd.Timestamp(HISTORICAL_START_TS)
    assert df_hist["Date"].max() <= pd.Timestamp(HISTORICAL_END_TS)
    assert filter_counts["rows_after_historical_window_excluded"] == 0
    assert len(df_hist) == 34_320

    summary = run_preprocessing()

    for p in (
        CLEANED_DATA_PATH,
        TOTAL_ONLY_DATA_PATH,
        DATA_QUALITY_SUMMARY_PATH,
        MISSING_VALUE_SUMMARY_PATH,
        DATA_CLEANING_LOG_PATH,
    ):
        assert p.is_file(), f"Expected output file missing: {p}"

    df_cleaned = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["Date"])
    df_total_only = load_total_only_for_task2(TOTAL_ONLY_DATA_PATH)
    with DATA_QUALITY_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        saved_summary = json.load(f)

    assert len(df_cleaned) == 34_320
    assert len(df_total_only) == 34_320
    assert "direction_regime" in df_cleaned.columns
    assert "is_outage_boundary" in df_cleaned.columns
    assert "is_outage_boundary" in df_total_only.columns
    assert "East" not in df_total_only.columns and "West" not in df_total_only.columns

    # Outage (133) + 2 boundary hours = 135 set to NaN; + 4 DST spring NaN = 139 NaN in EDA cleaned
    assert summary["zeros_and_outage_analysis"]["suspected_zero_outage_rows"] == 133
    assert summary["zeros_and_outage_analysis"]["outage_boundary_rows"] == 2
    assert summary["zeros_and_outage_analysis"]["outage_combined_nan_rows"] == 135
    assert summary["imputation_summary"]["total_imputed_rows_eda"] == 11
    assert summary["imputation_summary"]["remaining_nan_rows_eda"] == 139
    assert summary["imputation_summary"]["total_only_nan_rows_preserved"] == 150
    assert int(df_total_only["Total"].isna().sum()) == 150

    # Daily coverage rule: 7 incomplete/outage days (Nov 12-18, 2026) excluded
    daily_cov = summary["date_coverage"]["daily_coverage_rule"]
    assert daily_cov["excluded_days_count"] == 7
    assert daily_cov["valid_days_count"] == daily_cov["total_calendar_days"] - 7

    # Fall-back evidence populated for all 4 fall-back dates
    fb_ev = summary["timestamp_and_dst_handling"]["fall_back_evidence"]
    assert len(fb_ev) == 4
    assert all(e["ratio_to_neighbor_median"] is not None for e in fb_ev)

    # Directional regime breaks dynamically detected with 28-day persistence
    reg = saved_summary["directional_regimes"]
    assert reg["persistence_days"] == 28
    assert "sensitivity_check_threshold_015" in reg
    assert len(reg["detected_break_dates"]) == len(reg["breaks"])
    # No false-positive breaks in 2023 under 28-day persistence
    assert all(not d.startswith("2023-") for d in reg["detected_break_dates"])
    # Seasonally adjusted YoY ratio-of-ratios computed for breaks with prior-year data
    for b in reg["breaks"]:
        if b["yoy_comparison_available"]:
            assert b["ratio_of_yoy_ratios_mean"] is not None
            assert b["seasonally_adjusted_step_pct_mean"] is not None

    # Outlier stats excluded outage rows & deleted 0 extreme values
    assert summary["extreme_values"]["excluded_outage_rows_from_stats"] == 135
    assert summary["extreme_values"]["deleted_extreme_values"] == 0
