"""Unit tests for Task 2 leakage-free daily feature engineering."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.feature_engineering import (
    ALL_ENGINEERED_COLUMNS,
    DEFAULT_FEATURE_COLUMNS,
    DIRECT_LAG7_FEATURE_COLUMNS,
    build_single_date_features,
    build_training_features,
    load_daily_crossings,
    prepare_causal_history_series,
    recursive_multistep_forecast,
)


def _make_synthetic_daily_df(n_days: int = 60) -> pd.DataFrame:
    dates = pd.date_range("2025-03-01", periods=n_days, freq="D")
    totals = np.arange(100.0, 100.0 + n_days * 10.0, 10.0)
    return pd.DataFrame(
        {
            "Date": dates,
            "Total": totals,
            "is_complete_day": True,
        }
    )


def test_lag_calculations_exact() -> None:
    df = _make_synthetic_daily_df(50)
    feats = build_training_features(
        df,
        feature_columns=ALL_ENGINEERED_COLUMNS,
        drop_incomplete_rows=False,
    )
    idx = 40  # Date = 2025-04-10, Total = 500.0
    assert feats.loc[idx, "Total"] == 500.0
    assert feats.loc[idx, "lag_1"] == 490.0
    assert feats.loc[idx, "lag_7"] == 430.0
    assert feats.loc[idx, "lag_14"] == 360.0
    assert feats.loc[idx, "lag_21"] == 290.0
    assert feats.loc[idx, "lag_28"] == 220.0


def test_shifted_rolling_statistics_exclude_current_target() -> None:
    df = _make_synthetic_daily_df(50)
    feats = build_training_features(df, drop_incomplete_rows=False)

    idx = 35
    # Exact check against y[idx-w : idx] (strictly prior days, excluding idx)
    y = df["Total"].to_numpy()
    assert np.isclose(feats.loc[idx, "rolling_mean_7"], np.mean(y[idx - 7 : idx]))
    assert np.isclose(feats.loc[idx, "rolling_mean_14"], np.mean(y[idx - 14 : idx]))
    assert np.isclose(feats.loc[idx, "rolling_mean_28"], np.mean(y[idx - 28 : idx]))
    assert np.isclose(feats.loc[idx, "rolling_std_7"], np.std(y[idx - 7 : idx], ddof=1))
    assert np.isclose(feats.loc[idx, "rolling_std_28"], np.std(y[idx - 28 : idx], ddof=1))

    # Mutate current day's target y[idx] -> day idx's features MUST NOT change at all
    df_perturbed = df.copy()
    df_perturbed.loc[idx, "Total"] = 999_999.0
    feats_perturbed = build_training_features(df_perturbed, drop_incomplete_rows=False)

    for col in DEFAULT_FEATURE_COLUMNS:
        assert np.isclose(feats.loc[idx, col], feats_perturbed.loc[idx, col], atol=1e-12), (
            f"Feature {col} leaked current target y[t]!"
        )


def test_forecast_origin_isolation_on_real_dataset() -> None:
    df_real = load_daily_crossings()
    origin = pd.Timestamp("2026-10-15")

    train_a = build_training_features(df_real, origin_date=origin)
    hist_a, obs_a, hol_a = prepare_causal_history_series(df_real, origin)
    next_a = build_single_date_features(
        origin + pd.Timedelta(days=1),
        history_series=hist_a,
        observed_history_series=obs_a,
        holiday_dates=hol_a,
    )

    # Corrupt every observation strictly after origin
    df_corrupted = df_real.copy()
    df_corrupted.loc[df_corrupted["Date"] > origin, "Total"] = 888_888.0

    train_b = build_training_features(df_corrupted, origin_date=origin)
    hist_b, obs_b, hol_b = prepare_causal_history_series(df_corrupted, origin)
    next_b = build_single_date_features(
        origin + pd.Timedelta(days=1),
        history_series=hist_b,
        observed_history_series=obs_b,
        holiday_dates=hol_b,
    )

    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(next_a, next_b)


def test_recursive_multistep_feature_generation() -> None:
    df = _make_synthetic_daily_df(45)
    origin = df["Date"].max()

    step_counter = {"k": 0}

    def dummy_predict(x_df: pd.DataFrame) -> float:
        assert list(x_df.columns) == list(DEFAULT_FEATURE_COLUMNS)
        step_counter["k"] += 1
        return 5000.0 + step_counter["k"]  # 5001.0, 5002.0, ..., 5008.0

    rec_df = recursive_multistep_forecast(
        predict_fn=dummy_predict,
        daily_df=df,
        origin_date=origin,
        horizon=8,
        feature_columns=DEFAULT_FEATURE_COLUMNS,
    )

    assert len(rec_df) == 8
    # Step 1 uses last observed value (100 + 44*10 = 540.0) as lag_1
    assert rec_df.loc[0, "lag_1"] == 540.0
    assert rec_df.loc[0, "predicted_total"] == 5001.0

    # Step 2 must use Step 1's prediction (5001.0) as lag_1
    assert rec_df.loc[1, "lag_1"] == 5001.0
    # Step 2 rolling_mean_7 includes 6 historical values (490..540) + 1 prediction (5001.0)
    expected_rm7_step2 = (490.0 + 500.0 + 510.0 + 520.0 + 530.0 + 540.0 + 5001.0) / 7.0
    assert np.isclose(rec_df.loc[1, "rolling_mean_7"], expected_rm7_step2, atol=1e-10)

    # Step 8 (horizon_step=8) must use Step 1's prediction (5001.0) as lag_7!
    assert rec_df.loc[7, "lag_7"] == 5001.0


def test_feature_column_consistency_and_anti_directional_guard() -> None:
    df_real = load_daily_crossings()

    for col_set in (DEFAULT_FEATURE_COLUMNS, DIRECT_LAG7_FEATURE_COLUMNS):
        train_df = build_training_features(
            df_real,
            origin_date="2026-11-30",
            feature_columns=col_set,
        )
        feat_cols_train = [c for c in train_df.columns if c not in ("Date", "Total", "is_valid_target")]
        assert tuple(feat_cols_train) == col_set

        # Pick an arbitrary historical date and verify exact equivalence with build_single_date_features
        check_date = pd.Timestamp("2026-11-24")
        hist_s, obs_s, hol_s = prepare_causal_history_series(df_real, origin_date="2026-11-30")
        single_row = build_single_date_features(
            target_date=check_date,
            history_series=hist_s,
            observed_history_series=obs_s,
            holiday_dates=hol_s,
            feature_columns=col_set,
        )
        assert tuple(single_row.columns) == col_set

        train_row = train_df.loc[train_df["Date"] == check_date, list(col_set)].reset_index(drop=True)
        pd.testing.assert_frame_equal(train_row, single_row, atol=1e-12)

        # Also check recursive output contains exact feature columns
        rec_out = recursive_multistep_forecast(
            predict_fn=lambda x: np.full(len(x), 2000.0),
            daily_df=df_real,
            origin_date="2026-11-30",
            horizon=7,
            feature_columns=col_set,
        )
        assert tuple(rec_out.columns[3:]) == col_set

    # Reject any DataFrame sneaking in East or West columns
    df_bad = df_real.copy()
    df_bad["East"] = 100.0
    with pytest.raises(AssertionError):
        build_training_features(df_bad)
