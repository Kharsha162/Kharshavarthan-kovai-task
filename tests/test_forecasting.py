"""Unit and smoke tests for Task 2 daily forecasting models and evaluation."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    DAILY_BACKTEST_PREDICTIONS_PATH,
    DAILY_FOLD_METRICS_PATH,
    DAILY_FORECAST_SUMMARY_PATH,
    DAILY_MODEL_COMPARISON_PATH,
    DAILY_MODEL_SELECTION_PATH,
    DAILY_PREDICTIONS_CSV_PATH,
    TASK1_REPORT_PATH,
    TRAINING_WINDOW_COMPARISON_PATH,
)
from src.daily_forecast import (
    TRAINING_WINDOWS,
    fit_predict_holt_winters,
    fit_predict_xgboost,
    generate_final_december_forecast,
    predict_seasonal_naive,
)
from src.evaluation import (
    build_sept_nov_2026_validation_folds,
    compute_empirical_log_ratio_intervals,
    compute_error_metrics,
    compute_fold_level_metrics,
    summarize_split_metrics,
)
from src.feature_engineering import load_daily_crossings
from src.model_selection import build_candidate_specs, execute_validation_folds


def test_seasonal_naive_exact_lag7_and_missing_fallback_flag() -> None:
    df = load_daily_crossings()

    # 1. Final origin 2026-11-30 -> Nov 24..30 are all observed complete days (no fallback)
    fc_dec = predict_seasonal_naive(df, origin_date="2026-11-30", horizon=7)
    expected_dates = pd.date_range("2026-12-01", "2026-12-07", freq="D")
    assert (fc_dec["Date"].to_numpy() == expected_dates.to_numpy()).all()
    assert (~fc_dec["used_fallback"]).all()

    nov_ref = df.loc[df["Date"].between("2026-11-24", "2026-11-30"), "Total"].to_numpy(dtype=float)
    assert np.allclose(fc_dec["predicted_total"].to_numpy(), nov_ref)

    # 2. Origin 2026-11-18 -> target days Nov 19..25 have t-7 in Nov 12..18 (all 7 are NaN outage days!)
    fc_outage = predict_seasonal_naive(df, origin_date="2026-11-18", horizon=7)
    assert fc_outage["used_fallback"].all()
    assert np.all(np.isfinite(fc_outage["predicted_total"]))
    assert (fc_outage["predicted_total"] >= 0.0).all()
    # Nov 19 (Thu) fallback must come from Nov 5 (Thu, 3904.0), strictly <= origin
    assert fc_outage.loc[0, "predicted_total"] == 3904.0
    assert fc_outage.loc[0, "reference_date"] == "2026-11-05"


def test_holt_winters_and_xgboost_windows_finite_nonnegative_and_dates() -> None:
    df = load_daily_crossings()
    origin = "2026-11-30"
    expected_dates = pd.date_range("2026-12-01", "2026-12-07", freq="D")

    for win in TRAINING_WINDOWS:
        for trend_cfg in ("none", "damped_add"):
            hw_fc = fit_predict_holt_winters(
                df, origin_date=origin, horizon=7, training_window=win, trend_config=trend_cfg
            )
            assert len(hw_fc) == 7
            assert (hw_fc["Date"].to_numpy() == expected_dates.to_numpy()).all()
            assert np.all(np.isfinite(hw_fc["predicted_total"]))
            assert (hw_fc["predicted_total"] >= 0.0).all()

        xgb_fc1 = fit_predict_xgboost(df, origin_date=origin, horizon=7, training_window=win)
        assert len(xgb_fc1) == 7
        assert (xgb_fc1["Date"].to_numpy() == expected_dates.to_numpy()).all()
        assert np.all(np.isfinite(xgb_fc1["predicted_total"]))
        assert (xgb_fc1["predicted_total"] >= 0.0).all()

    # Determinism check with fixed random seed
    xgb_repeat_a = fit_predict_xgboost(df, origin_date=origin, horizon=7, training_window="prev_180d")
    xgb_repeat_b = fit_predict_xgboost(df, origin_date=origin, horizon=7, training_window="prev_180d")
    assert np.allclose(xgb_repeat_a["predicted_total"], xgb_repeat_b["predicted_total"], atol=1e-12)


def test_strict_forecast_origin_isolation_and_december_cutoff_guard() -> None:
    df = load_daily_crossings()
    origin = pd.Timestamp("2026-10-19")

    df_corrupted = df.copy()
    df_corrupted.loc[df_corrupted["Date"] > origin, "Total"] = 777_777.0

    sn_a = predict_seasonal_naive(df, origin_date=origin, horizon=7)
    sn_b = predict_seasonal_naive(df_corrupted, origin_date=origin, horizon=7)
    pd.testing.assert_frame_equal(sn_a, sn_b)

    hw_a = fit_predict_holt_winters(df, origin_date=origin, horizon=7, training_window="prev_180d")
    hw_b = fit_predict_holt_winters(df_corrupted, origin_date=origin, horizon=7, training_window="prev_180d")
    pd.testing.assert_frame_equal(hw_a, hw_b)

    xgb_a = fit_predict_xgboost(df, origin_date=origin, horizon=7, training_window="prev_365d")
    xgb_b = fit_predict_xgboost(df_corrupted, origin_date=origin, horizon=7, training_window="prev_365d")
    pd.testing.assert_frame_equal(xgb_a, xgb_b)

    # Reject December 2026 origins and directional columns
    with pytest.raises(ValueError):
        predict_seasonal_naive(df, origin_date="2026-12-01", horizon=7)

    df_bad = df.copy()
    df_bad["West"] = 10.0
    with pytest.raises(AssertionError):
        fit_predict_xgboost(df_bad, origin_date="2026-11-30")


def test_evaluation_excludes_incomplete_days_and_rolling_backtest_smoke() -> None:
    # Incomplete / outage day (valid_mask=False) must never affect MAE/RMSE
    actual = np.array([1000.0, np.nan, 2000.0])
    pred = np.array([1100.0, 99999.0, 1900.0])
    valid = np.array([True, False, True])
    m = compute_error_metrics(actual, pred, valid_mask=valid)
    assert m["scored_days"] == 2
    assert np.isclose(m["mae"], 100.0)
    assert np.isclose(m["rmse"], 100.0)

    # Negative prediction rejected
    with pytest.raises(ValueError):
        compute_error_metrics(np.array([100.0]), np.array([-1.0]))

    # Empirical intervals nonnegative and ordered
    low, high = compute_empirical_log_ratio_intervals(
        point_forecasts=np.array([1500.0, 2500.0]),
        backtest_actual=np.array([1000.0, 1200.0, 1800.0, 2200.0, 2600.0, 3000.0]),
        backtest_predicted=np.array([1050.0, 1150.0, 1750.0, 2300.0, 2500.0, 2900.0]),
        level=0.80,
    )
    assert (low >= 0.0).all() and (high >= low).all()

    # Verify mandatory November 2026 folds are present and reserved for holdout evaluation
    all_folds = build_sept_nov_2026_validation_folds()
    assert len(all_folds) == 13
    reserved_windows = [
        (str(f["window_start"].date()), str(f["window_end"].date()))
        for f in all_folds
        if f["evaluation_split"] == "reserved_evaluation"
    ]
    assert reserved_windows == [
        ("2026-11-03", "2026-11-09"),
        ("2026-11-10", "2026-11-16"),
        ("2026-11-17", "2026-11-23"),
        ("2026-11-24", "2026-11-30"),
    ]

    # 2-fold smoke check including an outage-overlapping fold (Nov 17-23 -> Nov 17 & 18 excluded)
    df = load_daily_crossings()
    smoke_folds = [f for f in all_folds if f["fold_id"] in ("fold_08", "fold_12")]
    preds_df = execute_validation_folds(
        daily_df=df,
        folds=smoke_folds,
        specs=build_candidate_specs(),
        horizon=7,
    )
    fold_m = compute_fold_level_metrics(preds_df)
    summary_df = summarize_split_metrics(preds_df, fold_m, "all_folds")

    assert len(summary_df) == len(build_candidate_specs())
    assert summary_df["mae"].notna().all()
    assert (summary_df["excluded_outage_days"] == 2).all()  # Nov 17 & Nov 18 excluded
    assert TASK1_REPORT_PATH.is_file()


def test_generated_backtest_files_exist_when_pipeline_executed() -> None:
    if DAILY_MODEL_SELECTION_PATH.is_file():
        for p in (
            DAILY_MODEL_COMPARISON_PATH,
            TRAINING_WINDOW_COMPARISON_PATH,
            DAILY_BACKTEST_PREDICTIONS_PATH,
            DAILY_FOLD_METRICS_PATH,
            DAILY_MODEL_SELECTION_PATH,
        ):
            assert p.is_file()


def test_final_december_1_7_forecast_generation() -> None:
    summary = generate_final_december_forecast()
    assert DAILY_PREDICTIONS_CSV_PATH.is_file()
    assert DAILY_FORECAST_SUMMARY_PATH.is_file()

    preds_df = pd.read_csv(DAILY_PREDICTIONS_CSV_PATH)
    expected_dates = [f"2026-12-0{d}" for d in range(1, 8)]
    assert preds_df["Date"].tolist() == expected_dates
    assert list(preds_df.columns) == [
        "Date",
        "Day_of_week",
        "Seasonal_Naive",
        "Selected_Model_Prediction",
        "Difference",
        "Lower_Bound",
        "Upper_Bound",
    ]
    assert preds_df["Seasonal_Naive"].tolist() == [2417, 1577, 765, 1047, 1987, 1202, 1777]

    for col in ("Seasonal_Naive", "Selected_Model_Prediction", "Lower_Bound", "Upper_Bound"):
        assert np.all(np.isfinite(preds_df[col]))
        assert (preds_df[col] >= 0).all()

    assert (preds_df["Difference"] == preds_df["Selected_Model_Prediction"] - preds_df["Seasonal_Naive"]).all()
    assert (preds_df["Lower_Bound"] <= preds_df["Selected_Model_Prediction"]).all()
    assert (preds_df["Selected_Model_Prediction"] <= preds_df["Upper_Bound"]).all()

    # December 3 must rebound materially above Thanksgiving's 765 baseline
    dec3_row = preds_df.loc[preds_df["Date"] == "2026-12-03"].iloc[0]
    assert dec3_row["Seasonal_Naive"] == 765
    assert dec3_row["Selected_Model_Prediction"] > 1500

    assert summary["historical_cutoff"]["last_training_date"] == "2026-11-30"
    assert summary["historical_cutoff"]["december_2026_observations_accessed"] is False
    assert summary["historical_cutoff"]["december_2026_accuracy_reported"] is False
