"""Reusable, leakage-free daily feature engineering for FremontFlow Task 2.

Uses ONLY historical `Total` bicycle counts (from `data/daily_crossings.csv` /
`data/fremont_bridge_total_only.csv`) and deterministic timestamp-derived
calendar features. All rolling statistics are strictly shifted by at least 1 day
so the current day's target is never included in its own features.

Provides three consistent entry points sharing identical feature definitions:
1. `build_training_features`: historical feature matrix strictly `<= origin_date`.
2. `build_single_date_features`: feature vector for an individual future date.
3. `recursive_multistep_forecast`: multi-step recursive forecasting feeding
   prior predictions into subsequent lags and rolling windows.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    DAILY_CROSSINGS_PATH,
    HISTORICAL_START_DATE,
    REGIME_2026_START_DATE,
)
from src.daily_preprocessing import (
    build_fold_holiday_set,
    clean_lag7_at_date,
)

# Standard feature set (all Prompt 3 required lag, shifted rolling, calendar & cyclical features)
DEFAULT_FEATURE_COLUMNS: tuple[str, ...] = (
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_28",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
)

# Direct 7-day-horizon feature set (lags >= 7 only, no recursion required, with holiday/regime terms)
DIRECT_LAG7_FEATURE_COLUMNS: tuple[str, ...] = (
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_holiday",
    "is_holiday_adjacent",
    "clean_lag7",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "lag7_was_holiday",
    "rolling_mean_28_lag7",
    "regime_2026",
)

ALL_ENGINEERED_COLUMNS: tuple[str, ...] = (
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "clean_lag7",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_28",
    "rolling_mean_28_lag7",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_holiday",
    "is_holiday_adjacent",
    "lag7_was_holiday",
    "regime_2026",
)


def load_daily_crossings(path: Path = DAILY_CROSSINGS_PATH) -> pd.DataFrame:
    """Load daily_crossings.csv with strict assertions excluding East/West columns."""
    resolved = Path(path).resolve()
    assert resolved.name == DAILY_CROSSINGS_PATH.name, (
        f"Expected {DAILY_CROSSINGS_PATH.name}, got {resolved.name}"
    )
    df = pd.read_csv(resolved, parse_dates=["Date"])
    forbidden = {"East", "West", "east", "west"}
    overlap = forbidden.intersection(df.columns)
    assert not overlap, f"Directional columns forbidden in Task 2 features: {sorted(overlap)}"
    assert "Date" in df.columns and "Total" in df.columns
    return df.sort_values("Date").reset_index(drop=True)


def _assert_no_directional_columns(df: pd.DataFrame) -> None:
    forbidden = {"East", "West", "east", "west"}
    overlap = forbidden.intersection(df.columns)
    assert not overlap, f"Directional columns forbidden in Task 2 features: {sorted(overlap)}"


def compute_calendar_features(
    dates: pd.Series | pd.DatetimeIndex,
    holiday_dates: set[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Compute deterministic calendar, cyclical, holiday, and regime features."""
    dt_idx = pd.DatetimeIndex(pd.to_datetime(dates))
    dow = dt_idx.dayofweek.to_numpy(dtype=float)
    dom = dt_idx.day.to_numpy(dtype=float)
    month = dt_idx.month.to_numpy(dtype=float)
    doy = dt_idx.dayofyear.to_numpy(dtype=float)
    is_wknd = (dow >= 5).astype(float)

    dow_angle = 2.0 * np.pi * dow / 7.0
    doy_angle = 2.0 * np.pi * doy / 365.25

    hset = holiday_dates or set()
    adj_set = (
        {d - pd.Timedelta(days=1) for d in hset}
        | {d + pd.Timedelta(days=1) for d in hset}
    ) - hset

    is_hol = np.array([1.0 if d in hset else 0.0 for d in dt_idx], dtype=float)
    is_adj = np.array([1.0 if d in adj_set else 0.0 for d in dt_idx], dtype=float)
    lag7_hol = np.array(
        [1.0 if (d - pd.Timedelta(days=7)) in hset else 0.0 for d in dt_idx],
        dtype=float,
    )
    reg_2026 = (dt_idx >= pd.Timestamp(REGIME_2026_START_DATE)).astype(float)

    return pd.DataFrame(
        {
            "day_of_week": dow,
            "day_of_month": dom,
            "month": month,
            "is_weekend": is_wknd,
            "dow_sin": np.sin(dow_angle),
            "dow_cos": np.cos(dow_angle),
            "doy_sin": np.sin(doy_angle),
            "doy_cos": np.cos(doy_angle),
            "is_holiday": is_hol,
            "is_holiday_adjacent": is_adj,
            "lag7_was_holiday": lag7_hol,
            "regime_2026": reg_2026,
        }
    )


def prepare_causal_history_series(
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
) -> tuple[pd.Series, pd.Series, set[pd.Timestamp]]:
    """Prepare complete daily calendar series strictly `<= origin_date`.

    Returns:
      - `filled_input_series`: complete daily series (`<= origin_date`) where
        observed days keep their exact `Total` and ONLY missing (`NaN`) days are
        filled causally via past `clean_lag7` (so lags/rolling features do not
        break across sensor outages while preserving observed holiday values).
      - `observed_target_series`: untouched observed `Total` (`NaN` on incomplete
        days, never used as a fabricated target).
      - `holiday_dates`: fold-isolated set of holiday timestamps learned strictly
        from data `<= origin_date`.
    """
    _assert_no_directional_columns(daily_df)
    origin = pd.Timestamp(origin_date)
    df_sub = daily_df.loc[pd.to_datetime(daily_df["Date"]) <= origin].copy()
    if df_sub.empty:
        raise ValueError(f"No historical rows available at or before origin_date={origin}")

    start = pd.Timestamp(pd.to_datetime(df_sub["Date"]).min())
    grid = pd.date_range(start, origin, freq="D")

    reindexed = (
        df_sub.set_index("Date")
        .reindex(grid)
        .reset_index()
        .rename(columns={"index": "Date"})
    )
    if "is_complete_day" not in reindexed.columns:
        reindexed["is_complete_day"] = reindexed["Total"].notna()
    else:
        reindexed["is_complete_day"] = reindexed["is_complete_day"].eq(True)

    holiday_dates = build_fold_holiday_set(reindexed, origin)

    observed_series = reindexed.set_index("Date")["Total"].astype(float)
    filled_series = observed_series.copy()

    # Causally fill ONLY NaN (incomplete/outage) days for feature input continuity
    for dt in filled_series.index[filled_series.isna()]:
        c_val = clean_lag7_at_date(dt, observed_series.loc[:dt], holiday_dates)
        if pd.isna(c_val):
            # Fallback to already-filled causal history if multiple prior weeks were NaN
            c_val = clean_lag7_at_date(dt, filled_series.loc[:dt], holiday_dates)
        filled_series.at[dt] = c_val

    return filled_series, observed_series, holiday_dates


def build_training_features(
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp | None = None,
    feature_columns: tuple[str, ...] = DEFAULT_FEATURE_COLUMNS,
    drop_incomplete_rows: bool = True,
) -> pd.DataFrame:
    """Generate historical training features strictly isolated up to `origin_date`.

    All rolling statistics are shifted by at least 1 day (`s.shift(1).rolling(...)`)
    so day `t`'s target is never included in day `t`'s features.
    When `drop_incomplete_rows=True`, rows with missing warm-up lags/rolling stats
    or missing observed target (`Total` is `NaN`, e.g., outage days) are excluded
    so models train strictly on genuinely observed complete targets.
    """
    _assert_no_directional_columns(daily_df)
    max_dt = pd.Timestamp(pd.to_datetime(daily_df["Date"]).max())
    origin = pd.Timestamp(origin_date) if origin_date is not None else max_dt

    filled_s, observed_s, holiday_dates = prepare_causal_history_series(daily_df, origin)
    dates = filled_s.index

    # Strictly causal shifted series (excludes current day t)
    prev_1 = filled_s.shift(1)
    prev_7 = filled_s.shift(7)

    lag_df = pd.DataFrame(
        {
            "Date": dates,
            "Total": observed_s.to_numpy(dtype=float),
            "is_valid_target": observed_s.notna().to_numpy(dtype=bool),
            "lag_1": prev_1.to_numpy(dtype=float),
            "lag_7": prev_7.to_numpy(dtype=float),
            "lag_14": filled_s.shift(14).to_numpy(dtype=float),
            "lag_21": filled_s.shift(21).to_numpy(dtype=float),
            "lag_28": filled_s.shift(28).to_numpy(dtype=float),
            "clean_lag7": [
                clean_lag7_at_date(dt, observed_s.loc[:dt], holiday_dates) for dt in dates
            ],
            "rolling_mean_7": prev_1.rolling(7, min_periods=7).mean().to_numpy(dtype=float),
            "rolling_mean_14": prev_1.rolling(14, min_periods=14).mean().to_numpy(dtype=float),
            "rolling_mean_28": prev_1.rolling(28, min_periods=28).mean().to_numpy(dtype=float),
            "rolling_std_7": prev_1.rolling(7, min_periods=7).std(ddof=1).to_numpy(dtype=float),
            "rolling_std_28": prev_1.rolling(28, min_periods=28).std(ddof=1).to_numpy(dtype=float),
            "rolling_mean_28_lag7": prev_7.rolling(28, min_periods=28).mean().to_numpy(dtype=float),
        }
    )

    cal_df = compute_calendar_features(dates, holiday_dates=holiday_dates)
    full_df = pd.concat([lag_df, cal_df], axis=1)

    ordered_cols = ["Date", "Total", "is_valid_target"] + list(feature_columns)
    out = full_df[ordered_cols].copy()

    if drop_incomplete_rows:
        valid_feat = out[list(feature_columns)].notna().all(axis=1)
        out = out.loc[out["is_valid_target"] & valid_feat].reset_index(drop=True)

    return out


def build_single_date_features(
    target_date: str | pd.Timestamp,
    history_series: pd.Series,
    observed_history_series: pd.Series | None = None,
    holiday_dates: set[pd.Timestamp] | None = None,
    feature_columns: tuple[str, ...] = DEFAULT_FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Generate a 1-row feature DataFrame for an individual date `target_date`.

    Uses ONLY values in `history_series` with timestamps strictly `< target_date`,
    guaranteeing exact mathematical equivalence with `build_training_features`
    and strict forecast-origin isolation.
    """
    t = pd.Timestamp(target_date)
    hist = history_series.loc[history_series.index < t].sort_index().astype(float)
    obs_hist = (
        observed_history_series.loc[observed_history_series.index < t].sort_index().astype(float)
        if observed_history_series is not None
        else hist
    )
    hset = holiday_dates or set()

    def _lag_val(days_back: int) -> float:
        dt_lag = t - pd.Timedelta(days=days_back)
        return float(hist.at[dt_lag]) if dt_lag in hist.index else float("nan")

    def _window_vals(start_back: int, end_back: int) -> np.ndarray:
        idx_win = pd.date_range(
            t - pd.Timedelta(days=start_back),
            t - pd.Timedelta(days=end_back),
            freq="D",
        )
        reindexed = hist.reindex(idx_win)
        if reindexed.isna().any():
            return np.array([], dtype=float)
        return reindexed.to_numpy(dtype=float)

    w7 = _window_vals(7, 1)
    w14 = _window_vals(14, 1)
    w28 = _window_vals(28, 1)
    w28_lag7 = _window_vals(34, 7)

    lag_dict = {
        "lag_1": _lag_val(1),
        "lag_7": _lag_val(7),
        "lag_14": _lag_val(14),
        "lag_21": _lag_val(21),
        "lag_28": _lag_val(28),
        "clean_lag7": clean_lag7_at_date(t, obs_hist, hset),
        "rolling_mean_7": float(np.mean(w7)) if len(w7) == 7 else float("nan"),
        "rolling_mean_14": float(np.mean(w14)) if len(w14) == 14 else float("nan"),
        "rolling_mean_28": float(np.mean(w28)) if len(w28) == 28 else float("nan"),
        "rolling_std_7": float(np.std(w7, ddof=1)) if len(w7) == 7 else float("nan"),
        "rolling_std_28": float(np.std(w28, ddof=1)) if len(w28) == 28 else float("nan"),
        "rolling_mean_28_lag7": float(np.mean(w28_lag7)) if len(w28_lag7) == 28 else float("nan"),
    }
    cal_df = compute_calendar_features(pd.DatetimeIndex([t]), holiday_dates=hset)

    combined = {**lag_dict, **{c: float(cal_df.at[0, c]) for c in cal_df.columns}}
    row_df = pd.DataFrame([{col: combined[col] for col in feature_columns}])
    return row_df


def recursive_multistep_forecast(
    predict_fn: Callable[[pd.DataFrame], np.ndarray | float],
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
    feature_columns: tuple[str, ...] = DEFAULT_FEATURE_COLUMNS,
    clip_zero: bool = True,
) -> pd.DataFrame:
    """Generate multi-step forecasts recursively from `origin_date + 1d` to `origin_date + horizon`.

    At each step `h = 1..horizon`, computes features strictly from actual/filled
    observations `<= origin_date` plus prior predicted values `origin_date + 1 .. origin_date + h - 1`,
    invokes `predict_fn(X_step)` (where `X_step` has exact `feature_columns`), and
    appends the prediction into the working history for subsequent steps.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    origin = pd.Timestamp(origin_date)
    working_hist, obs_hist, holiday_dates = prepare_causal_history_series(daily_df, origin)
    working_obs = obs_hist.copy()

    records: list[dict[str, float | int | pd.Timestamp]] = []
    for step in range(1, horizon + 1):
        target_dt = origin + pd.Timedelta(days=step)
        x_step = build_single_date_features(
            target_date=target_dt,
            history_series=working_hist,
            observed_history_series=working_obs,
            holiday_dates=holiday_dates,
            feature_columns=feature_columns,
        )
        if x_step.isna().any(axis=None):
            missing_cols = x_step.columns[x_step.isna().any(axis=0)].tolist()
            raise ValueError(
                f"Missing feature(s) at recursive step {step} ({target_dt.date()}): {missing_cols}"
            )

        raw_pred = float(np.asarray(predict_fn(x_step)).ravel()[0])
        pred = max(0.0, raw_pred) if clip_zero else raw_pred

        # Feed prediction into working history for subsequent steps
        working_hist.loc[target_dt] = pred
        working_obs.loc[target_dt] = pred

        rec: dict[str, float | int | pd.Timestamp] = {
            "Date": target_dt,
            "horizon_step": step,
            "predicted_total": pred,
        }
        for col in feature_columns:
            rec[col] = float(x_step.at[0, col])
        records.append(rec)

    return pd.DataFrame(records)


if __name__ == "__main__":
    df_daily = load_daily_crossings()
    train_feats = build_training_features(df_daily, origin_date="2026-11-30")
    hist_s, obs_s, h_dates = prepare_causal_history_series(df_daily, origin_date="2026-11-30")
    dec1_feats = build_single_date_features(
        "2026-12-01",
        history_series=hist_s,
        observed_history_series=obs_s,
        holiday_dates=h_dates,
    )
    print("=" * 74)
    print("FREMONTFLOW TASK 2 — FEATURE ENGINEERING VERIFICATION")
    print("=" * 74)
    print(f"Training rows (complete targets & warm-up): {len(train_feats):,}")
    print(f"Feature columns ({len(DEFAULT_FEATURE_COLUMNS)}): {list(DEFAULT_FEATURE_COLUMNS)}")
    print(f"Training date span : {train_feats['Date'].min().date()} -> {train_feats['Date'].max().date()}")
    print(f"2026-12-01 preview : lag_1={dec1_feats.at[0, 'lag_1']:.1f}, lag_7={dec1_feats.at[0, 'lag_7']:.1f}, rolling_mean_7={dec1_feats.at[0, 'rolling_mean_7']:.1f}")
    print("=" * 74)
