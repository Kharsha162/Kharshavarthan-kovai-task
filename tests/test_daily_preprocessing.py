"""Validation tests for Task 2 daily data preprocessing and origin-safe imputation."""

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
    DAILY_CROSSINGS_PATH,
    DAILY_DATA_QUALITY_PATH,
    DAILY_MISSING_OBS_PATH,
    DST_SPRING_FORWARD_DATES,
    EDA_METRICS_PATH,
    HISTORICAL_END_DATE,
    HISTORICAL_START_DATE,
    TASK1_REPORT_PATH,
)
from src.daily_preprocessing import (
    build_daily_crossings_dataset,
    build_fold_holiday_set,
    clean_lag7_at_date,
    prepare_fold_daily_inputs,
    run_daily_preprocessing,
)


def test_daily_preprocessing_rejects_directional_dataset() -> None:
    with pytest.raises(AssertionError):
        build_daily_crossings_dataset(CLEANED_DATA_PATH)


def test_daily_crossings_calendar_dst_and_completeness_rules() -> None:
    report = run_daily_preprocessing()

    for p in (DAILY_CROSSINGS_PATH, DAILY_DATA_QUALITY_PATH, DAILY_MISSING_OBS_PATH):
        assert p.is_file(), f"Missing expected daily preprocessing output: {p}"

    df = pd.read_csv(DAILY_CROSSINGS_PATH, parse_dates=["Date"])
    with DAILY_DATA_QUALITY_PATH.open("r", encoding="utf-8") as f:
        saved_report = json.load(f)

    # 1. Exact 1,430 calendar days, 1 row per day, no East/West
    expected_dates = pd.date_range(HISTORICAL_START_DATE, HISTORICAL_END_DATE, freq="D")
    assert len(df) == len(expected_dates) == 1_430
    assert (df["Date"].to_numpy() == expected_dates.to_numpy()).all()
    assert "East" not in df.columns and "West" not in df.columns

    # 2. Structural spring-forward 02:00 NaNs ignored -> all 4 spring-forward Sundays complete
    spring_rows = df.loc[df["Date"].isin(pd.to_datetime(list(DST_SPRING_FORWARD_DATES)))]
    assert len(spring_rows) == 4
    assert (spring_rows["expected_hours"] == 23).all()
    assert (spring_rows["observed_hours"] == 23).all()
    assert (spring_rows["structural_dst_na_hours"] == 1).all()
    assert spring_rows["is_complete_day"].all()
    assert spring_rows["Total"].notna().all()

    # 3. Incomplete days (2023-04-18 + Nov 12-18, 2026 = 8 days) have Total = NaN
    incomplete = df.loc[~df["is_complete_day"]]
    assert len(incomplete) == 8
    assert incomplete["Total"].isna().all()
    assert (~incomplete["is_valid_eval_target"]).all()
    # Partial observed sums exist on Apr 18, Nov 12, Nov 18, proving we did NOT use partial sums as Total
    apr18 = df.loc[df["Date"] == pd.Timestamp("2023-04-18")].iloc[0]
    assert apr18["partial_observed_sum"] == 1215.0
    assert pd.isna(apr18["Total"])

    # 4. Empirical holiday data check results
    hcheck = saved_report["holiday_data_check"]
    assert hcheck["Veterans Day"]["added_to_holiday_table"] is False
    assert hcheck["Wednesday Before Thanksgiving"]["added_to_holiday_table"] is True
    assert report["historical_period"]["complete_days_count"] == 1_422


def test_fold_local_clean_lag7_has_zero_future_leakage_and_skips_holidays_and_nans() -> None:
    df = pd.read_csv(DAILY_CROSSINGS_PATH, parse_dates=["Date"])

    origin = pd.Timestamp("2026-11-20")
    fold_a = prepare_fold_daily_inputs(df, origin)

    # Corrupt every observation strictly AFTER origin -> fold outputs must be 100% identical
    df_mutated = df.copy()
    df_mutated.loc[df_mutated["Date"] > origin, "Total"] = 999_999.0
    fold_b = prepare_fold_daily_inputs(df_mutated, origin)

    pd.testing.assert_frame_equal(fold_a, fold_b)

    # Incomplete outage days stay NaN in observed_total, but are filled in model_input_total
    nov15_row = fold_a.loc[fold_a["Date"] == pd.Timestamp("2026-11-15")].iloc[0]
    assert pd.isna(nov15_row["observed_total"])
    assert pd.notna(nov15_row["model_input_total"])
    # Nov 15 (Sun) clean_lag7 must equal Nov 8 (Sun) = 2064.0
    assert nov15_row["model_input_total"] == 2064.0

    # At final origin 2026-11-30, verify clean_lag7 for Dec 2 & Dec 3 forecast dates
    final_origin = pd.Timestamp("2026-11-30")
    fold_final = prepare_fold_daily_inputs(df, final_origin)
    obs_series = fold_final.set_index("Date")["observed_total"]
    holidays_final = build_fold_holiday_set(fold_final, final_origin)

    # Dec 2 (Wed): t-7 is Nov 25 (Wed before TG -> holiday), t-14 is Nov 18 (outage -> NaN), t-21 is Nov 11 (3702.0)
    assert clean_lag7_at_date(pd.Timestamp("2026-12-02"), obs_series, holidays_final) == 3702.0
    # Dec 3 (Thu): t-7 is Nov 26 (Thanksgiving -> holiday), t-14 is Nov 19 (3766.0)
    assert clean_lag7_at_date(pd.Timestamp("2026-12-03"), obs_series, holidays_final) == 3766.0


def test_task1_outputs_preserved() -> None:
    assert TASK1_REPORT_PATH.is_file()
    assert CLEANED_DATA_PATH.is_file()
    assert EDA_METRICS_PATH.is_file()
