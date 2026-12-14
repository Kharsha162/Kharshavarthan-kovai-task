"""Task 2 daily forecasting models: Seasonal Naive, Holt-Winters, and XGBoost.

All models:
- Consume ONLY `Total`-derived historical counts and timestamp-derived calendar
  features (zero `East`/`West` usage).
- Enforce strict forecast-origin isolation (`Date <= origin_date`; zero access
  to December 2026 observations).
- Produce guaranteed finite, nonnegative daily forecasts across a 7-day horizon.
- Support comparison across training windows (`full_history`, `prev_365d`,
  `prev_180d`, `prev_90d`) motivated by the suspected 2026 structural shift.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:  # pragma: no cover - fallback only if xgboost unavailable
    XGBRegressor = None  # type: ignore[assignment]
    HAS_XGBOOST = False

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    DAILY_BACKTEST_PREDICTIONS_PATH,
    DAILY_CROSSINGS_PATH,
    DAILY_FORECAST_SUMMARY_PATH,
    DAILY_MODEL_SELECTION_PATH,
    DAILY_PREDICTIONS_CSV_PATH,
    FORECAST_END_DATE,
    FORECAST_START_DATE,
    HISTORICAL_END_DATE,
    ensure_directories,
)
from src.daily_preprocessing import (
    build_fold_holiday_set,
    clean_lag7_at_date,
    prepare_fold_daily_inputs,
)
from src.evaluation import compute_empirical_log_ratio_intervals
from src.feature_engineering import (
    DEFAULT_FEATURE_COLUMNS,
    build_training_features,
    load_daily_crossings,
    prepare_causal_history_series,
    recursive_multistep_forecast,
)

RANDOM_SEED: int = 42

TRAINING_WINDOWS: dict[str, int | None] = {
    "full_history": None,
    "prev_365d": 365,
    "prev_180d": 180,
    "prev_90d": 90,
}

XGB_FEATURE_COLUMNS: tuple[str, ...] = DEFAULT_FEATURE_COLUMNS + (
    "clean_lag7",
    "is_holiday",
    "is_holiday_adjacent",
    "lag7_was_holiday",
    "regime_2026",
)


def _validate_origin_and_columns(daily_df: pd.DataFrame, origin_date: str | pd.Timestamp) -> pd.Timestamp:
    """Assert zero directional columns and enforce strict historical cutoff <= 2026-11-30."""
    forbidden = {"East", "West", "east", "west"}
    overlap = forbidden.intersection(daily_df.columns)
    assert not overlap, f"Directional columns forbidden in Task 2 models: {sorted(overlap)}"

    origin = pd.Timestamp(origin_date)
    cutoff = pd.Timestamp(HISTORICAL_END_DATE)
    if origin > cutoff:
        raise ValueError(
            f"origin_date ({origin.date()}) exceeds historical cutoff ({cutoff.date()}); "
            "December 2026 observations must never be accessed."
        )
    return origin


def _ensure_finite_nonnegative(preds: np.ndarray | pd.Series, model_label: str) -> np.ndarray:
    arr = np.asarray(preds, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{model_label} produced non-finite predictions: {arr}")
    return np.maximum(0.0, arr)


def resolve_window_start(
    available_min_date: pd.Timestamp,
    origin_date: pd.Timestamp,
    training_window: str,
) -> pd.Timestamp:
    """Resolve inclusive window start date for a named training window."""
    if training_window not in TRAINING_WINDOWS:
        raise ValueError(
            f"Unknown training_window={training_window!r}. Expected one of {list(TRAINING_WINDOWS)}"
        )
    win_days = TRAINING_WINDOWS[training_window]
    if win_days is None:
        return available_min_date
    candidate_start = origin_date - pd.Timedelta(days=win_days - 1)
    return max(available_min_date, candidate_start)


# ===========================================================================
# Model 1: Mandatory Seasonal Naive Baseline (+ Holiday-Adjusted Variant)
# ===========================================================================

def predict_seasonal_naive(
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
) -> pd.DataFrame:
    """Mandatory Seasonal Naive baseline: predict y_hat(t) = y(t - 7).

    Preserves the exact 7-day seasonal naive definition whenever y(t - 7) is
    observed (`<= origin_date`). If y(t - 7) is missing (`NaN`, e.g., during the
    Nov 12-18 sensor outage), falls back strictly within training data (`<= origin`)
    to the most recent observed complete same-weekday reading (t-14, t-21, ...)
    and flags `used_fallback = True`.
    """
    origin = _validate_origin_and_columns(daily_df, origin_date)
    fold = prepare_fold_daily_inputs(daily_df, origin)
    obs_by_date = fold.set_index("Date")["observed_total"]

    rows: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        target_dt = origin + pd.Timedelta(days=step)
        ref_dt = target_dt - pd.Timedelta(days=7)
        ref_val = obs_by_date.at[ref_dt] if ref_dt in obs_by_date.index else np.nan

        if pd.notna(ref_val):
            pred = float(ref_val)
            used_fallback = False
            source_dt = ref_dt
        else:
            # Documented training-only fallback: step back by 7-day multiples <= origin
            pred = float("nan")
            source_dt = pd.NaT
            for k in range(2, 53):
                cand_dt = target_dt - pd.Timedelta(days=7 * k)
                if cand_dt in obs_by_date.index and pd.notna(obs_by_date.at[cand_dt]):
                    pred = float(obs_by_date.at[cand_dt])
                    source_dt = cand_dt
                    break
            if not np.isfinite(pred):
                # Final safety fallback: trailing median of observed training days
                pred = float(obs_by_date.dropna().median())
            used_fallback = True

        pred_clean = float(_ensure_finite_nonnegative(np.array([pred]), "seasonal_naive")[0])
        rows.append(
            {
                "Date": target_dt,
                "horizon_step": step,
                "predicted_total": pred_clean,
                "used_fallback": used_fallback,
                "reference_date": str(source_dt.date()) if pd.notna(source_dt) else "trailing_median",
            }
        )

    return pd.DataFrame(rows)


def predict_holiday_adjusted_naive(
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
) -> pd.DataFrame:
    """Diagnostic variant (NOT mandatory baseline): clean_lag7 skipping holidays & NaNs."""
    origin = _validate_origin_and_columns(daily_df, origin_date)
    fold = prepare_fold_daily_inputs(daily_df, origin)
    obs_by_date = fold.set_index("Date")["observed_total"]
    holiday_dates = build_fold_holiday_set(fold, origin)

    rows: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        target_dt = origin + pd.Timedelta(days=step)
        val = clean_lag7_at_date(target_dt, obs_by_date, holiday_dates)
        if not np.isfinite(val):
            val = float(obs_by_date.dropna().median())
        pred_clean = float(_ensure_finite_nonnegative(np.array([val]), "holiday_adjusted_naive")[0])
        rows.append(
            {
                "Date": target_dt,
                "horizon_step": step,
                "predicted_total": pred_clean,
                "used_fallback": bool((target_dt - pd.Timedelta(days=7)) in holiday_dates or pd.isna(obs_by_date.get(target_dt - pd.Timedelta(days=7), np.nan))),
            }
        )
    return pd.DataFrame(rows)


# ===========================================================================
# Model 2: Holt-Winters Exponential Smoothing (7-Day Weekly Seasonality)
# ===========================================================================

@dataclass
class FittedHoltWinters:
    origin_date: pd.Timestamp
    training_window: str
    trend_config: str
    train_days: int
    fitted_result: Any


def fit_holt_winters(
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    training_window: str = "prev_180d",
    trend_config: str = "damped_add",
) -> FittedHoltWinters:
    """Fit ExponentialSmoothing (seasonal='add', period=7) on log1p(model_input_total)."""
    origin = _validate_origin_and_columns(daily_df, origin_date)
    fold = prepare_fold_daily_inputs(daily_df, origin)

    min_dt = pd.Timestamp(fold["Date"].min())
    win_start = resolve_window_start(min_dt, origin, training_window)
    sub = fold.loc[fold["Date"] >= win_start].copy().reset_index(drop=True)

    if len(sub) < 21:
        raise ValueError(
            f"Holt-Winters requires >= 21 daily observations, got {len(sub)} for window={training_window}"
        )

    y_series = pd.Series(
        sub["model_input_total"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(sub["Date"], freq="D"),
    )
    # Fill any leading NaN at very beginning of series if ever present
    if y_series.isna().any():
        y_series = y_series.ffill().bfill()

    y_log = np.log1p(np.maximum(0.0, y_series))

    if trend_config == "none":
        trend_arg = None
        damped_arg = False
    elif trend_config == "damped_add":
        trend_arg = "add"
        damped_arg = True
    elif trend_config == "add":
        trend_arg = "add"
        damped_arg = False
    else:
        raise ValueError(f"Unsupported trend_config={trend_config!r}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            y_log,
            trend=trend_arg,
            damped_trend=damped_arg,
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        )
        res = model.fit(optimized=True)

        # Fallback to trend=None if numerical optimization failed to converge cleanly
        if not np.all(np.isfinite(res.fittedvalues)):
            fallback_model = ExponentialSmoothing(
                y_log,
                trend=None,
                damped_trend=False,
                seasonal="add",
                seasonal_periods=7,
                initialization_method="heuristic",
            )
            res = fallback_model.fit(optimized=True)

    return FittedHoltWinters(
        origin_date=origin,
        training_window=training_window,
        trend_config=trend_config,
        train_days=len(sub),
        fitted_result=res,
    )


def predict_holt_winters(
    fitted_hw: FittedHoltWinters,
    horizon: int = 7,
) -> pd.DataFrame:
    """Forecast `horizon` days ahead from a fitted Holt-Winters model."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred_log = fitted_hw.fitted_result.forecast(steps=horizon)

    raw_preds = np.expm1(np.asarray(pred_log, dtype=float))
    preds = _ensure_finite_nonnegative(raw_preds, f"holt_winters_{fitted_hw.trend_config}")

    dates = pd.date_range(
        fitted_hw.origin_date + pd.Timedelta(days=1),
        periods=horizon,
        freq="D",
    )
    return pd.DataFrame(
        {
            "Date": dates,
            "horizon_step": np.arange(1, horizon + 1, dtype=int),
            "predicted_total": preds,
            "used_fallback": False,
        }
    )


def fit_predict_holt_winters(
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
    training_window: str = "prev_180d",
    trend_config: str = "damped_add",
) -> pd.DataFrame:
    """Convenience wrapper to fit and forecast 7 days with Holt-Winters."""
    fitted = fit_holt_winters(
        daily_df=daily_df,
        origin_date=origin_date,
        training_window=training_window,
        trend_config=trend_config,
    )
    return predict_holt_winters(fitted, horizon=horizon)


# ===========================================================================
# Model 3: XGBoost Recursive 7-Day Forecaster (Fallback: HistGradientBoosting)
# ===========================================================================

@dataclass
class FittedTreeForecaster:
    origin_date: pd.Timestamp
    training_window: str
    backend: str
    feature_columns: tuple[str, ...]
    train_rows: int
    estimator: Any


def _build_tree_estimator(random_seed: int = RANDOM_SEED) -> tuple[Any, str]:
    """Instantiate conservative regularized XGBoost (or HistGradientBoosting fallback)."""
    if HAS_XGBOOST and XGBRegressor is not None:
        est = XGBRegressor(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.80,
            colsample_bytree=0.80,
            min_child_weight=5,
            reg_alpha=0.5,
            reg_lambda=2.0,
            objective="reg:squarederror",
            random_state=random_seed,
            n_jobs=1,
        )
        return est, "xgboost"

    est = HistGradientBoostingRegressor(
        max_iter=250,
        max_depth=4,
        learning_rate=0.04,
        min_samples_leaf=10,
        l2_regularization=2.0,
        random_state=random_seed,
    )
    return est, "hist_gradient_boosting_fallback"


def fit_xgboost_forecaster(
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    training_window: str = "full_history",
    feature_columns: tuple[str, ...] = XGB_FEATURE_COLUMNS,
    random_seed: int = RANDOM_SEED,
) -> FittedTreeForecaster:
    """Fit regularized XGBoost on log1p(Total) strictly using features <= origin_date."""
    origin = _validate_origin_and_columns(daily_df, origin_date)

    # Build leakage-free causal features strictly <= origin
    full_train_df = build_training_features(
        daily_df=daily_df,
        origin_date=origin,
        feature_columns=feature_columns,
        drop_incomplete_rows=True,
    )
    if full_train_df.empty:
        raise ValueError(f"No valid training rows available up to origin={origin.date()}")

    avail_min = pd.Timestamp(pd.to_datetime(daily_df["Date"]).min())
    win_start = resolve_window_start(avail_min, origin, training_window)
    train_sub = full_train_df.loc[full_train_df["Date"] >= win_start].copy().reset_index(drop=True)

    if len(train_sub) < 25:
        raise ValueError(
            f"Insufficient complete training rows ({len(train_sub)}) for window={training_window} at origin={origin.date()}"
        )

    x_train = train_sub[list(feature_columns)]
    y_train_log = np.log1p(np.maximum(0.0, train_sub["Total"].to_numpy(dtype=float)))

    estimator, backend_name = _build_tree_estimator(random_seed=random_seed)
    estimator.fit(x_train, y_train_log)

    return FittedTreeForecaster(
        origin_date=origin,
        training_window=training_window,
        backend=backend_name,
        feature_columns=feature_columns,
        train_rows=len(train_sub),
        estimator=estimator,
    )


def predict_xgboost_recursive(
    fitted_tree: FittedTreeForecaster,
    daily_df: pd.DataFrame,
    horizon: int = 7,
) -> pd.DataFrame:
    """Generate 7-day recursive multi-step forecasts from a fitted XGBoost model."""
    _validate_origin_and_columns(daily_df, fitted_tree.origin_date)

    def _predict_step(x_step: pd.DataFrame) -> float:
        pred_log = float(np.asarray(fitted_tree.estimator.predict(x_step)).ravel()[0])
        pred_val = float(np.expm1(pred_log))
        return float(_ensure_finite_nonnegative(np.array([pred_val]), fitted_tree.backend)[0])

    rec_df = recursive_multistep_forecast(
        predict_fn=_predict_step,
        daily_df=daily_df,
        origin_date=fitted_tree.origin_date,
        horizon=horizon,
        feature_columns=fitted_tree.feature_columns,
        clip_zero=True,
    )
    rec_df["predicted_total"] = _ensure_finite_nonnegative(
        rec_df["predicted_total"], fitted_tree.backend
    )
    rec_df["used_fallback"] = False
    return rec_df[["Date", "horizon_step", "predicted_total", "used_fallback"]].copy()


def fit_predict_xgboost(
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
    training_window: str = "full_history",
    feature_columns: tuple[str, ...] = XGB_FEATURE_COLUMNS,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Convenience wrapper to fit and recursively forecast 7 days with XGBoost."""
    fitted = fit_xgboost_forecaster(
        daily_df=daily_df,
        origin_date=origin_date,
        training_window=training_window,
        feature_columns=feature_columns,
        random_seed=random_seed,
    )
    return predict_xgboost_recursive(fitted, daily_df=daily_df, horizon=horizon)


# ===========================================================================
# Final December 1-7, 2026 Forecast Generation
# ===========================================================================

MIN_RESIDUALS_FOR_EMPIRICAL_INTERVALS: int = 30
EMPIRICAL_INTERVAL_LEVEL: float = 0.80


def generate_final_december_forecast(
    daily_path: Path = DAILY_CROSSINGS_PATH,
    selection_json_path: Path = DAILY_MODEL_SELECTION_PATH,
    backtest_preds_path: Path = DAILY_BACKTEST_PREDICTIONS_PATH,
    predictions_csv_path: Path = DAILY_PREDICTIONS_CSV_PATH,
    forecast_summary_path: Path = DAILY_FORECAST_SUMMARY_PATH,
) -> dict[str, Any]:
    """Refit the backtest-selected model through 2026-11-30 and forecast 2026-12-01..07."""
    ensure_directories()

    if not selection_json_path.is_file() or not backtest_preds_path.is_file():
        from src.model_selection import run_backtesting_and_selection
        run_backtesting_and_selection(
            daily_path=daily_path,
            backtest_predictions_path=backtest_preds_path,
            selection_json_path=selection_json_path,
        )

    with selection_json_path.open("r", encoding="utf-8") as f:
        selection_data = json.load(f)

    daily_df = load_daily_crossings(daily_path)
    final_origin = _validate_origin_and_columns(daily_df, HISTORICAL_END_DATE)
    # Enforce strict cutoff: zero rows > 2026-11-30
    hist_df = daily_df.loc[daily_df["Date"] <= final_origin].copy().reset_index(drop=True)

    sel_info = selection_data["selected_model"]
    selected_id = str(sel_info["model_id"])
    sel_family = str(sel_info["model_family"])
    sel_variant = str(sel_info["model_variant"])
    sel_window = str(sel_info["training_window"])

    expected_fc_dates = pd.date_range(FORECAST_START_DATE, FORECAST_END_DATE, freq="D")
    horizon = len(expected_fc_dates)
    assert horizon == 7

    # 1. Mandatory Seasonal Naive baseline (references Nov 24-30, 2026)
    naive_fc = predict_seasonal_naive(hist_df, origin_date=final_origin, horizon=horizon)
    assert (pd.to_datetime(naive_fc["Date"]).to_numpy() == expected_fc_dates.to_numpy()).all()
    assert (~naive_fc["used_fallback"]).all(), "Nov 24-30 references should all be observed without fallback."

    # 2. Refit selected model on historical observations <= 2026-11-30 and forecast recursively
    model_params: dict[str, Any] = {}
    train_obs_used = 0

    if sel_family == "seasonal_naive":
        sel_fc = naive_fc.copy()
        train_obs_used = int(hist_df["is_complete_day"].sum())
        model_params = {"method": "y_hat(t) = y(t - 7)", "horizon": horizon}
    elif sel_family == "holt_winters":
        trend_cfg = "none" if "none" in sel_variant else "damped_add"
        fitted_hw = fit_holt_winters(
            daily_df=hist_df,
            origin_date=final_origin,
            training_window=sel_window,
            trend_config=trend_cfg,
        )
        sel_fc = predict_holt_winters(fitted_hw, horizon=horizon)
        train_obs_used = fitted_hw.train_days
        model_params = {
            "seasonal": "add",
            "seasonal_periods": 7,
            "trend_config": trend_cfg,
            "target_transform": "log1p",
            "train_days": fitted_hw.train_days,
        }
    elif sel_family in ("xgboost", "hist_gradient_boosting_fallback"):
        fitted_xgb = fit_xgboost_forecaster(
            daily_df=hist_df,
            origin_date=final_origin,
            training_window=sel_window,
            feature_columns=XGB_FEATURE_COLUMNS,
            random_seed=RANDOM_SEED,
        )
        sel_fc = predict_xgboost_recursive(fitted_xgb, daily_df=hist_df, horizon=horizon)
        train_obs_used = fitted_xgb.train_rows
        if fitted_xgb.backend == "xgboost":
            est_params = fitted_xgb.estimator.get_params()
            model_params = {
                "backend": fitted_xgb.backend,
                "target_transform": "log1p",
                "forecasting_strategy": "recursive_7_day",
                "n_estimators": est_params.get("n_estimators"),
                "max_depth": est_params.get("max_depth"),
                "learning_rate": est_params.get("learning_rate"),
                "subsample": est_params.get("subsample"),
                "colsample_bytree": est_params.get("colsample_bytree"),
                "min_child_weight": est_params.get("min_child_weight"),
                "reg_alpha": est_params.get("reg_alpha"),
                "reg_lambda": est_params.get("reg_lambda"),
                "random_state": est_params.get("random_state"),
                "num_features": len(fitted_xgb.feature_columns),
                "features": list(fitted_xgb.feature_columns),
                "complete_training_rows_used": fitted_xgb.train_rows,
            }
        else:
            model_params = {
                "backend": fitted_xgb.backend,
                "target_transform": "log1p",
                "forecasting_strategy": "recursive_7_day",
                "num_features": len(fitted_xgb.feature_columns),
                "complete_training_rows_used": fitted_xgb.train_rows,
            }
    else:
        raise ValueError(f"Unsupported selected model family: {sel_family!r}")

    assert (pd.to_datetime(sel_fc["Date"]).to_numpy() == expected_fc_dates.to_numpy()).all()

    # Preserve full numerical precision internally
    naive_exact = _ensure_finite_nonnegative(naive_fc["predicted_total"].to_numpy(dtype=float), "seasonal_naive")
    sel_exact = _ensure_finite_nonnegative(sel_fc["predicted_total"].to_numpy(dtype=float), selected_id)
    diff_exact = sel_exact - naive_exact

    # 3. Empirical prediction intervals from independent out-of-sample backtest errors
    bt_preds = pd.read_csv(backtest_preds_path)
    sel_bt = bt_preds.loc[
        (bt_preds["model_id"] == selected_id)
        & bt_preds["is_valid_eval_target"].eq(True)
        & bt_preds["actual_count"].notna()
    ].copy()
    n_independent_errors = int(len(sel_bt))
    intervals_included = n_independent_errors >= MIN_RESIDUALS_FOR_EMPIRICAL_INTERVALS

    interval_info: dict[str, Any]
    if intervals_included:
        low_exact, high_exact = compute_empirical_log_ratio_intervals(
            point_forecasts=sel_exact,
            backtest_actual=sel_bt["actual_count"],
            backtest_predicted=sel_bt["predicted_count"],
            level=EMPIRICAL_INTERVAL_LEVEL,
        )
        log_ratios = np.log1p(sel_bt["actual_count"].to_numpy(dtype=float)) - np.log1p(
            sel_bt["predicted_count"].to_numpy(dtype=float)
        )
        q_low, q_high = np.quantile(
            log_ratios,
            [(1.0 - EMPIRICAL_INTERVAL_LEVEL) / 2.0, 1.0 - (1.0 - EMPIRICAL_INTERVAL_LEVEL) / 2.0],
        )
        interval_info = {
            "included": True,
            "nominal_coverage": EMPIRICAL_INTERVAL_LEVEL,
            "method": "Empirical log-ratio residual quantiles log((y+1)/(y_hat+1)) from out-of-sample 7-day validation folds",
            "independent_backtest_errors_n": n_independent_errors,
            "log_ratio_q10": round(float(q_low), 4),
            "log_ratio_q90": round(float(q_high), 4),
            "approx_multiplicative_lower_factor": round(float(np.exp(q_low)), 4),
            "approx_multiplicative_upper_factor": round(float(np.exp(q_high)), 4),
            "limitations": (
                f"Estimated from n={n_independent_errors} non-overlapping out-of-sample daily errors across "
                "13 Sep-Nov 2026 weekly folds (pooled across steps h=1..7). Intervals are approximate and assume "
                "early-December weather volatility matches Sep-Nov autumn error dispersion; multi-step recursive "
                "uncertainty at h=5..7 may slightly exceed pooled quantiles."
            ),
        }
    else:
        low_exact = np.full(horizon, np.nan)
        high_exact = np.full(horizon, np.nan)
        interval_info = {
            "included": False,
            "independent_backtest_errors_n": n_independent_errors,
            "reason": f"Fewer than {MIN_RESIDUALS_FOR_EMPIRICAL_INTERVALS} independent errors; omitted.",
        }

    # Rounded integer bicycle counts for presentation CSV
    naive_rounded = np.rint(naive_exact).astype(int)
    sel_rounded = np.rint(sel_exact).astype(int)
    diff_rounded = sel_rounded - naive_rounded

    csv_dict: dict[str, Any] = {
        "Date": expected_fc_dates.strftime("%Y-%m-%d"),
        "Day_of_week": expected_fc_dates.day_name(),
        "Seasonal_Naive": naive_rounded,
        "Selected_Model_Prediction": sel_rounded,
        "Difference": diff_rounded,
    }
    if intervals_included:
        low_rounded = np.minimum(sel_rounded, np.rint(low_exact).astype(int))
        high_rounded = np.maximum(sel_rounded, np.rint(high_exact).astype(int))
        low_rounded = np.maximum(0, low_rounded)
        csv_dict["Lower_Bound"] = low_rounded
        csv_dict["Upper_Bound"] = high_rounded

    predictions_df = pd.DataFrame(csv_dict)
    predictions_df.to_csv(predictions_csv_path, index=False)

    # 4. Quantify Thanksgiving reference-week effect on December 3 (and adjacent days)
    nov_lookup = hist_df.set_index("Date")["Total"]
    tg_date = pd.Timestamp("2026-11-26")
    tg_count = float(nov_lookup.at[tg_date])
    other_nov26_thurs = hist_df.loc[
        (hist_df["Date"].dt.year == 2026)
        & (hist_df["Date"].dt.month == 11)
        & (hist_df["Date"].dt.dayofweek == 3)
        & (hist_df["Date"] != tg_date)
        & hist_df["is_complete_day"]
    ]
    normal_nov_thu_mean = float(other_nov26_thurs["Total"].mean())
    tg_drop_pct = round(100.0 * (tg_count - normal_nov_thu_mean) / normal_nov_thu_mean, 2)

    dec3_idx = 2  # 2026-12-03 (Thursday)
    dec3_naive = float(naive_exact[dec3_idx])
    dec3_selected = float(sel_exact[dec3_idx])
    dec3_uplift_pct = round(100.0 * (dec3_selected - dec3_naive) / dec3_naive, 2) if dec3_naive > 0 else None

    highest_idx = int(np.argmax(sel_exact))
    lowest_idx = int(np.argmin(sel_exact))

    daily_records: list[dict[str, Any]] = []
    for i, dt in enumerate(expected_fc_dates):
        ref_dt = dt - pd.Timedelta(days=7)
        rec: dict[str, Any] = {
            "Date": str(dt.date()),
            "Day_of_week": dt.day_name(),
            "baseline_reference_date": str(ref_dt.date()),
            "seasonal_naive_exact": round(float(naive_exact[i]), 4),
            "seasonal_naive_rounded": int(naive_rounded[i]),
            "selected_prediction_exact": round(float(sel_exact[i]), 4),
            "selected_prediction_rounded": int(sel_rounded[i]),
            "difference_exact": round(float(diff_exact[i]), 4),
            "difference_rounded": int(diff_rounded[i]),
        }
        if intervals_included:
            rec["lower_bound_80_exact"] = round(float(low_exact[i]), 4)
            rec["upper_bound_80_exact"] = round(float(high_exact[i]), 4)
            rec["lower_bound_80_rounded"] = int(predictions_df.at[i, "Lower_Bound"])
            rec["upper_bound_80_rounded"] = int(predictions_df.at[i, "Upper_Bound"])
        daily_records.append(rec)

    sel_metrics = sel_info["selection_split_metrics"]
    res_metrics = sel_info["reserved_evaluation_metrics"]
    all_metrics = sel_info["all_13_folds_metrics"]
    naive_metrics = selection_data["seasonal_naive_baseline"]

    summary_payload: dict[str, Any] = {
        "selected_model": selected_id,
        "selected_model_family": sel_family,
        "selected_model_variant": sel_variant,
        "selected_training_window": sel_window,
        "model_parameters": model_params,
        "historical_cutoff": {
            "last_training_date": str(final_origin.date()),
            "complete_training_observations_used": train_obs_used,
            "december_2026_observations_accessed": False,
            "december_2026_accuracy_reported": False,
            "note": "Actual December 2026 observations are strictly excluded and forecast accuracy on Dec 1-7 is intentionally unreported.",
        },
        "validation_methodology": selection_data["validation_design"],
        "actual_evaluation_metrics": {
            "selection_split_folds_01_09": {
                "selected_mae": float(sel_metrics["mae"]),
                "selected_rmse": float(sel_metrics["rmse"]),
                "selected_wape_pct": float(sel_metrics["wape_pct"]),
                "seasonal_naive_mae": float(naive_metrics["selection_split"]["mae"]),
                "pct_mae_improvement_vs_naive": float(sel_metrics["pct_mae_improvement_vs_naive"]),
            },
            "reserved_november_holdout_folds_10_13": {
                "selected_mae": float(res_metrics["mae"]),
                "selected_rmse": float(res_metrics["rmse"]),
                "selected_wape_pct": float(res_metrics["wape_pct"]),
                "seasonal_naive_mae": float(naive_metrics["reserved_evaluation_split"]["mae"]),
                "pct_mae_improvement_vs_naive": float(res_metrics["pct_mae_improvement_vs_naive"]),
            },
            "all_13_folds_combined": {
                "selected_mae": float(all_metrics["mae"]),
                "selected_rmse": float(all_metrics["rmse"]),
                "selected_wape_pct": float(all_metrics["wape_pct"]),
                "seasonal_naive_mae": float(naive_metrics["all_13_folds"]["mae"]),
                "pct_mae_improvement_vs_naive": float(all_metrics["pct_mae_improvement_vs_naive"]),
            },
        },
        "prediction_intervals": interval_info,
        "forecast_period_summary": {
            "forecast_start_date": FORECAST_START_DATE,
            "forecast_end_date": FORECAST_END_DATE,
            "num_forecast_days": horizon,
            "total_predicted_crossings_exact": round(float(np.sum(sel_exact)), 4),
            "total_predicted_crossings_rounded_sum": int(np.sum(sel_rounded)),
            "mean_daily_predicted_exact": round(float(np.mean(sel_exact)), 2),
            "seasonal_naive_total_crossings": int(np.sum(naive_rounded)),
            "total_difference_vs_seasonal_naive_rounded": int(np.sum(diff_rounded)),
            "total_pct_difference_vs_seasonal_naive": round(
                100.0 * (float(np.sum(sel_exact)) - float(np.sum(naive_exact))) / float(np.sum(naive_exact)),
                2,
            ),
            "highest_predicted_traffic_day": {
                "Date": str(expected_fc_dates[highest_idx].date()),
                "Day_of_week": expected_fc_dates[highest_idx].day_name(),
                "predicted_exact": round(float(sel_exact[highest_idx]), 2),
                "predicted_rounded": int(sel_rounded[highest_idx]),
            },
            "lowest_predicted_traffic_day": {
                "Date": str(expected_fc_dates[lowest_idx].date()),
                "Day_of_week": expected_fc_dates[lowest_idx].day_name(),
                "predicted_exact": round(float(sel_exact[lowest_idx]), 2),
                "predicted_rounded": int(sel_rounded[lowest_idx]),
            },
        },
        "seven_day_forecasts": daily_records,
        "thanksgiving_baseline_interpretation": {
            "reference_holiday_date": "2026-11-26",
            "thanksgiving_observed_count": tg_count,
            "non_holiday_nov_2026_thursdays_mean": round(normal_nov_thu_mean, 1),
            "thanksgiving_pct_drop_vs_normal_nov_thursdays": tg_drop_pct,
            "december_3_seasonal_naive_baseline": int(naive_rounded[dec3_idx]),
            "december_3_selected_model_prediction": int(sel_rounded[dec3_idx]),
            "december_3_selected_vs_naive_pct_uplift": dec3_uplift_pct,
            "explanation": (
                f"Seasonal Naive predicts December 1-7 directly from November 24-30. Because Thursday "
                f"2026-11-26 was Thanksgiving ({tg_count:,.0f} crossings, {tg_drop_pct:.1f}% vs. non-holiday "
                f"November 2026 Thursdays averaging {normal_nov_thu_mean:,.1f}), Seasonal Naive projects an "
                f"artificially depressed {int(naive_rounded[dec3_idx]):,} crossings onto normal workday Thursday "
                f"December 3 (and similarly projects holiday-depressed Nov 25={int(naive_rounded[1]):,} and "
                f"Black Friday Nov 27={int(naive_rounded[3]):,} onto Dec 2 and Dec 4). The selected model instead "
                f"relies mainly on `clean_lag7`, which skips holiday reference days and uses the previous "
                f"non-holiday same weekday (for Dec 3: Nov 19={int(nov_lookup.at[pd.Timestamp('2026-11-19')]):,}), "
                f"plus `lag_1`, rolling means and calendar features; the explicit `lag7_was_holiday` flag receives "
                f"~0% of gain in the final fit. As a result `{selected_id}` rebounds to "
                f"{int(sel_rounded[dec3_idx]):,} on December 3 ({dec3_uplift_pct:+.1f}% above Seasonal Naive)."
            ),
        },
        "structural_change_interpretation": (
            "Task 1 identified an unconfirmed measurement/level shift starting around 2026-01-17 (+22.5% YoY "
            "Jan-Nov daily volume and a 2.99x 2026-vs-2025 rise in mean 01:00-04:00 overnight hourly counts). Rather than treating the measurement "
            "change as confirmed or applying an ad-hoc multiplier, chronological backtesting compared full_history, "
            "365d, 180d, and 90d windows. Full-history XGBoost won both Selection and Reserved November splits "
            "because recent causal lags/rolling means and `regime_2026` anchor predictions to late-2026 traffic "
            "levels while 2023-2025 history provides essential autumn-to-December curvature and holiday recovery patterns."
        ),
        "forecast_limitations": [
            "No weather covariates: heavy early-December Seattle rain, wind, or freezing events could push actual daily crossings toward or below the 80% lower bound.",
            "November 12-18 sensor outage proximity: lag_14 for Dec 1-2 (Nov 17-18) falls inside the 7-day November outage, and the 14- and 28-day rolling-window features span it; these outage days are replaced by causal clean_lag7 fallback values rather than observed counts.",
            "Recursive multi-step accumulation: errors in early steps (Dec 1-2) propagate partially into lag_1 and 7-day rolling features for Dec 3-7, slightly widening true uncertainty at longer horizons.",
            "Unconfirmed 2026 counter regime: forecasts assume the counter configuration operating through November 30, 2026 remains unchanged during December 1-7, 2026.",
        ],
    }

    with forecast_summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload


def _print_final_forecast(summary: dict[str, Any], csv_path: Path = DAILY_PREDICTIONS_CSV_PATH) -> None:
    fps = summary["forecast_period_summary"]
    tg = summary["thanksgiving_baseline_interpretation"]
    df_out = pd.read_csv(csv_path)

    print("=" * 84)
    print("FREMONTFLOW TASK 2 — FINAL DECEMBER 1-7, 2026 DAILY BICYCLE TRAFFIC FORECAST")
    print("=" * 84)
    print(f"Selected Model    : {summary['selected_model']} (window={summary['selected_training_window']})")
    print(f"Historical Cutoff : {summary['historical_cutoff']['last_training_date']} (Dec 2026 accessed: {summary['historical_cutoff']['december_2026_observations_accessed']})")
    print(f"80% Intervals     : {summary['prediction_intervals']['method']} (n={summary['prediction_intervals']['independent_backtest_errors_n']})")
    print("\n--- Daily Predictions Table (outputs/daily_predictions.csv) ---")
    print(df_out.to_string(index=False))
    print("\n--- Seven-Day Summary ---")
    print(
        f"Total 7-Day Crossings : Selected={fps['total_predicted_crossings_rounded_sum']:,} "
        f"(exact {fps['total_predicted_crossings_exact']:,.1f}) vs. Seasonal Naive={fps['seasonal_naive_total_crossings']:,} "
        f"({fps['total_difference_vs_seasonal_naive_rounded']:+,}, {fps['total_pct_difference_vs_seasonal_naive']:+.1f}%)"
    )
    print(
        f"Highest Predicted Day : {fps['highest_predicted_traffic_day']['Date']} "
        f"({fps['highest_predicted_traffic_day']['Day_of_week']}) = {fps['highest_predicted_traffic_day']['predicted_rounded']:,}"
    )
    print(
        f"Lowest Predicted Day  : {fps['lowest_predicted_traffic_day']['Date']} "
        f"({fps['lowest_predicted_traffic_day']['Day_of_week']}) = {fps['lowest_predicted_traffic_day']['predicted_rounded']:,}"
    )
    print(
        f"Dec 3 Thanksgiving Fix: Seasonal Naive={tg['december_3_seasonal_naive_baseline']:,} (from Nov 26 TG) -> "
        f"Selected={tg['december_3_selected_model_prediction']:,} ({tg['december_3_selected_vs_naive_pct_uplift']:+.1f}%)"
    )
    print("=" * 84)


if __name__ == "__main__":
    final_summary = generate_final_december_forecast()
    _print_final_forecast(final_summary)
