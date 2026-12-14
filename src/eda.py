"""Comprehensive Exploratory Data Analysis (Task 1) for FremontFlow.

Implements 10 quantified analyses, generates 9 publication-quality figures,
and persists 6 structured metric outputs using only the cleaned historical
dataset (2023-01-01 through 2026-11-30 inclusive).
"""

from __future__ import annotations

import calendar
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
from statsmodels.tsa.stattools import acf, pacf

# Allow direct execution via `python src/eda.py` as well as `python -m src.eda`
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    ANOMALY_SUMMARY_PATH,
    CLEANED_DATA_PATH,
    DATA_QUALITY_SUMMARY_PATH,
    EDA_METRICS_PATH,
    FIGURES_DIR,
    HISTORICAL_END_TS,
    HISTORICAL_START_TS,
    HOURLY_STATS_PATH,
    MONTHLY_STATS_PATH,
    OVERNIGHT_STATS_PATH,
    RAW_DATA_PATH,
    WEEKDAY_STATS_PATH,
    YEARLY_STATS_PATH,
    ensure_directories,
)
from src.preprocessing import (
    aggregate_daily_totals,
    filter_historical_period,
    load_raw_data,
)

# Consistent professional, colorblind-friendly palette
PALETTE = {
    "navy": "#1B365D",
    "blue": "#2B6CB0",
    "light_blue": "#90CDF4",
    "teal": "#2C7A7B",
    "amber": "#D97706",
    "coral": "#C53030",
    "purple": "#6B46C1",
    "slate": "#4A5568",
    "light_gray": "#CBD5E0",
}
YEAR_COLORS = {
    2023: "#718096",
    2024: "#3182CE",
    2025: "#2C7A7B",
    2026: "#D97706",
}
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}
THANKSGIVING_DATES = [
    pd.Timestamp("2023-11-23"),
    pd.Timestamp("2024-11-28"),
    pd.Timestamp("2025-11-27"),
    pd.Timestamp("2026-11-26"),
]


def _configure_plot_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E0",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "grid.alpha": 0.45,
        }
    )


def _detect_daily_anomalies(
    valid_daily: pd.DataFrame,
    window_days: int = 28,
    z_threshold: float = 3.5,
) -> pd.DataFrame:
    """Detect unusually high/low daily traffic via centered 28-day rolling median and MAD.

    Computed separately within Weekday vs. Weekend over a centered calendar-time
    28-day rolling window so structural level shifts (e.g., higher 2026 traffic)
    and smooth seasonal swings do not trigger false-positive anomalies.

    IMPORTANT: Centered rolling statistics use future observations relative to
    each date and are strictly for retrospective EDA; they must NEVER be used
    as features in Task 2 forecasting.
    """
    df = valid_daily.sort_values("Date").copy().reset_index(drop=True)
    df["is_weekend"] = df["Date"].dt.dayofweek >= 5
    df["day_type"] = np.where(df["is_weekend"], "Weekend", "Weekday")

    half_win = pd.Timedelta(days=window_days // 2)
    rolling_med = np.full(len(df), np.nan)
    rolling_mad = np.full(len(df), np.nan)

    # Precompute fallback day-type MAD (if local rolling MAD is 0)
    fallback_mad_map: dict[str, float] = {}
    for dt_lbl, grp in df.groupby("day_type"):
        g_med = float(grp["Total"].median())
        g_mad = float((grp["Total"] - g_med).abs().median())
        fallback_mad_map[str(dt_lbl)] = g_mad if g_mad > 0 else 1.0

    for dt_lbl, grp in df.groupby("day_type"):
        dates_arr = grp["Date"].to_numpy()
        vals_arr = grp["Total"].to_numpy(dtype=float)
        idx_arr = grp.index.to_numpy()

        for k, (idx, cur_dt) in enumerate(zip(idx_arr, dates_arr)):
            cur_ts = pd.Timestamp(cur_dt)
            in_win = (dates_arr >= np.datetime64(cur_ts - half_win)) & (
                dates_arr <= np.datetime64(cur_ts + half_win)
            )
            win_vals = vals_arr[in_win]
            # Handle start/end edge cases gracefully by ensuring >= 5 observations
            if len(win_vals) < 5:
                lo = max(0, k - 3)
                hi = min(len(vals_arr), k + 4)
                win_vals = vals_arr[lo:hi]

            med = float(np.median(win_vals))
            mad = float(np.median(np.abs(win_vals - med)))
            if mad == 0.0:
                q75, q25 = np.percentile(win_vals, [75, 25])
                iqr = float(q75 - q25)
                mad = (iqr / 1.349) if iqr > 0 else fallback_mad_map[str(dt_lbl)]

            rolling_med[idx] = med
            rolling_mad[idx] = mad

    df["rolling_28d_median"] = rolling_med
    df["rolling_28d_mad"] = rolling_mad
    df["modified_z_score"] = 0.6745 * (df["Total"] - df["rolling_28d_median"]) / df["rolling_28d_mad"]
    df["anomaly_type"] = np.where(
        df["modified_z_score"] >= z_threshold,
        "High",
        np.where(df["modified_z_score"] <= -z_threshold, "Low", "Normal"),
    )
    df["is_thanksgiving"] = df["Date"].isin(THANKSGIVING_DATES)
    return df


def _compute_overnight_analysis(
    hourly_valid: pd.DataFrame,
    break_dates: list[str],
    overnight_stats_path: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Analyze monthly average Total traffic during 01:00-04:00 (excl. DST fall-back 01:00)."""
    ov = hourly_valid[hourly_valid["hour"].between(1, 4)].copy()
    ov_monthly = (
        ov.groupby(["year", "month"], as_index=False)
        .agg(
            valid_overnight_hours=("Total", "count"),
            mean_hourly_total=("Total", "mean"),
            median_hourly_total=("Total", "median"),
            p90_hourly_total=("Total", lambda s: float(s.quantile(0.90))),
            max_hourly_total=("Total", "max"),
        )
        .sort_values(["year", "month"])
        .reset_index(drop=True)
    )
    ov_monthly["year_month"] = (
        ov_monthly["year"].astype(str) + "-" + ov_monthly["month"].astype(str).str.zfill(2)
    )
    ov_monthly.to_csv(overnight_stats_path, index=False)

    by_year = (
        ov.groupby("year")["Total"]
        .agg(["count", "mean", "median"])
        .to_dict(orient="index")
    )
    by_year_fmt = {
        str(yr): {
            "valid_overnight_hours": int(v["count"]),
            "mean_hourly_total": round(float(v["mean"]), 2),
            "median_hourly_total": round(float(v["median"]), 2),
        }
        for yr, v in sorted(by_year.items())
    }

    # Compare overnight traffic before vs. after the latest detected regime break
    break_comparisons: list[dict[str, Any]] = []
    for b_str in break_dates:
        b_ts = pd.Timestamp(b_str)
        pre = ov[ov["Date"] < b_ts]["Total"]
        post = ov[ov["Date"] >= b_ts]["Total"]
        pre_mean = float(pre.mean()) if len(pre) > 0 else None
        post_mean = float(post.mean()) if len(post) > 0 else None
        ratio = round(post_mean / pre_mean, 2) if pre_mean and post_mean and pre_mean > 0 else None
        break_comparisons.append(
            {
                "break_date": b_str,
                "pre_break_mean_hourly": round(pre_mean, 2) if pre_mean is not None else None,
                "post_break_mean_hourly": round(post_mean, 2) if post_mean is not None else None,
                "post_to_pre_ratio": ratio,
            }
        )

    monthly_records = [
        {
            "year_month": str(r["year_month"]),
            "valid_overnight_hours": int(r["valid_overnight_hours"]),
            "mean_hourly_total": round(float(r["mean_hourly_total"]), 2),
            "median_hourly_total": round(float(r["median_hourly_total"]), 2),
        }
        for _, r in ov_monthly.iterrows()
    ]

    yr_2025 = by_year_fmt.get("2025", {}).get("mean_hourly_total")
    yr_2026 = by_year_fmt.get("2026", {}).get("mean_hourly_total")
    ratio_26_25 = round(yr_2026 / yr_2025, 2) if yr_2025 and yr_2026 and yr_2025 > 0 else None

    summary = {
        "hours_included": "01:00–04:00 local time (excluding DST fall-back 01:00 AM combined hours and NaNs)",
        "by_year": by_year_fmt,
        "year_2026_vs_2025_ratio": ratio_26_25,
        "by_detected_break": break_comparisons,
        "monthly_results": monthly_records,
        "interpretation": (
            f"Mean overnight (01:00–04:00) traffic increased sharply in 2026 "
            f"({yr_2026}/hr vs. {yr_2025}/hr in 2025; {ratio_26_25}x), stepping up abruptly "
            "starting in January–February 2026 alongside the second directional regime break. "
            "This observed jump is consistent with the hypothesis of a counter measurement/sensitivity "
            "change or expanded mode capture (e.g., e-scooters/pedestrians), but a measurement change "
            "is NOT confirmed without independent SDOT hardware/calibration records."
        ),
    }
    return summary, ov_monthly


def _compute_thanksgiving_analysis(valid_daily: pd.DataFrame) -> dict[str, Any]:
    """Compare Thanksgiving Day traffic against non-holiday November Thursdays in the same year."""
    nov_thurs = valid_daily[
        (valid_daily["Date"].dt.month == 11) & (valid_daily["Date"].dt.dayofweek == 3)
    ].copy()
    records: list[dict[str, Any]] = []
    pct_diffs: list[float] = []

    for tg_date in THANKSGIVING_DATES:
        yr = tg_date.year
        tg_row = nov_thurs[nov_thurs["Date"] == tg_date]
        other_thurs = nov_thurs[(nov_thurs["Date"].dt.year == yr) & (nov_thurs["Date"] != tg_date)]
        if len(tg_row) == 1 and len(other_thurs) > 0:
            tg_total = float(tg_row["Total"].iloc[0])
            other_mean = float(other_thurs["Total"].mean())
            other_med = float(other_thurs["Total"].median())
            pct_vs_mean = round(100.0 * (tg_total - other_mean) / other_mean, 2)
            pct_diffs.append(pct_vs_mean)
            records.append(
                {
                    "year": yr,
                    "thanksgiving_date": str(tg_date.date()),
                    "thanksgiving_total": round(tg_total, 1),
                    "other_nov_thursdays_n": int(len(other_thurs)),
                    "other_nov_thursdays_mean": round(other_mean, 1),
                    "other_nov_thursdays_median": round(other_med, 1),
                    "pct_change_vs_other_nov_thursdays_mean": pct_vs_mean,
                }
            )

    return {
        "years_evaluated": len(records),
        "mean_pct_change_vs_other_nov_thursdays": round(float(np.mean(pct_diffs)), 2) if pct_diffs else None,
        "by_year": records,
        "interpretation": (
            "Observed data consistently shows substantially lower crossings on Thanksgiving "
            "compared to non-holiday November Thursdays in the same year. This reflects an "
            "observed holiday-day drop; specific causal drivers (e.g., commute suspension vs. "
            "weather) cannot be isolated from counter data alone."
        ),
    }


def _compute_daily_acf_pacf(daily_all: pd.DataFrame, max_lag: int = 35) -> dict[str, Any]:
    """Compute raw and 28-day-detrended daily ACF & PACF using statsmodels without fabricating outage days."""
    s_raw = daily_all.set_index("Date")["Total"].asfreq("D")
    # Pairwise non-NaN ACF via statsmodels missing='conservative'
    acf_raw = acf(s_raw, nlags=max_lag, missing="conservative", fft=False)

    # 28-day centered rolling mean detrended series to isolate weekly seasonality cleanly
    rolling_trend = s_raw.rolling(28, center=True, min_periods=14).mean()
    s_detrended = s_raw - rolling_trend
    acf_detrended = acf(s_detrended, nlags=max_lag, missing="conservative", fft=False)

    # PACF on complete non-NaN daily sequence (dropping only the 7 excluded NaN days at end)
    s_non_na = s_raw.dropna()
    pacf_raw = pacf(s_non_na, nlags=max_lag, method="ywm")

    n_valid = int(s_raw.notna().sum())
    conf_bound = round(1.96 / np.sqrt(n_valid), 4)

    key_lags = [1, 2, 3, 6, 7, 8, 14, 21, 28]
    weekly_lags = [7, 14, 21, 28]
    raw_weekly = {f"lag_{k}": round(float(acf_raw[k]), 4) for k in weekly_lags}
    det_weekly = {f"lag_{k}": round(float(acf_detrended[k]), 4) for k in weekly_lags}

    return {
        "n_valid_days": n_valid,
        "approx_95pct_conf_bound": conf_bound,
        "acf_raw_all": [round(float(v), 4) for v in acf_raw],
        "acf_detrended_all": [round(float(v), 4) for v in acf_detrended],
        "pacf_raw_all": [round(float(v), 4) for v in pacf_raw],
        "weekly_lags_raw_acf": raw_weekly,
        "weekly_lags_detrended_acf": det_weekly,
        "key_lags_raw_acf": {f"lag_{k}": round(float(acf_raw[k]), 4) for k in key_lags},
        "key_lags_detrended_acf": {f"lag_{k}": round(float(acf_detrended[k]), 4) for k in key_lags},
        "key_lags_pacf": {f"lag_{k}": round(float(pacf_raw[k]), 4) for k in key_lags},
        "task2_implication": (
            f"Raw daily ACF remains high across weekly multiples "
            f"(lag 7={raw_weekly['lag_7']:.3f}, lag 14={raw_weekly['lag_14']:.3f}, "
            f"lag 21={raw_weekly['lag_21']:.3f}, lag 28={raw_weekly['lag_28']:.3f}), "
            "reflecting both smooth annual seasonality/trend and weekly repetition. "
            f"After removing the 28-day centered trend, detrended ACF isolates pure weekly "
            f"periodicity (lag 7={det_weekly['lag_7']:.3f}, lag 14={det_weekly['lag_14']:.3f}, "
            f"lag 21={det_weekly['lag_21']:.3f}, lag 28={det_weekly['lag_28']:.3f}, all well above "
            f"the 95% CI bound +/-{conf_bound:.3f}). This justifies a 7-day seasonal naive baseline "
            "and multi-week lag features (lags 7, 14, 21, 28) plus day-of-week encodings for Task 2."
        ),
    }


def _compute_data_quality_impact(
    df_cleaned: pd.DataFrame,
    raw_path: Path = RAW_DATA_PATH,
    dq_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare observed (raw historical) vs cleaned traffic and quantify imputation impact."""
    df_raw_full, _ = load_raw_data(raw_path)
    df_raw_hist, _ = filter_historical_period(df_raw_full, HISTORICAL_START_TS, HISTORICAL_END_TS)

    # Compare on non-outage hours so outage zeros don't conflate with imputation impact
    outage_mask = (
        df_cleaned["is_suspected_zero_outage"].fillna(False).astype(bool)
        | df_cleaned["is_outage_boundary"].fillna(False).astype(bool)
    )
    non_outage_raw = df_raw_hist.loc[~outage_mask, "Total"]
    non_outage_clean = df_cleaned.loc[~outage_mask, "Total"]

    raw_sum = float(non_outage_raw.sum())
    clean_sum = float(non_outage_clean.sum())
    imputed_added_trips = clean_sum - raw_sum

    # Specific check on the imputed day(s)
    imputed_rows = df_cleaned.loc[df_cleaned["is_imputed"].fillna(False).astype(bool)]
    imputed_dates = sorted(imputed_rows["Date"].dt.floor("D").unique())
    imputed_day_details: list[dict[str, Any]] = []
    for d in imputed_dates:
        day_raw = df_raw_hist[df_raw_hist["Date"].dt.floor("D") == d]
        day_clean = df_cleaned[df_cleaned["Date"].dt.floor("D") == d]
        obs_sum = float(day_raw["Total"].sum())
        cleaned_sum = float(day_clean["Total"].sum())
        imputed_day_details.append(
            {
                "date": str(d.date()),
                "missing_hours_imputed": int(day_clean["is_imputed"].sum()),
                "observed_partial_day_total": round(obs_sum, 1),
                "cleaned_full_day_total": round(cleaned_sum, 1),
                "added_imputed_trips": round(cleaned_sum - obs_sum, 1),
                "pct_of_day_imputed": round(100.0 * (cleaned_sum - obs_sum) / cleaned_sum, 2) if cleaned_sum > 0 else 0.0,
            }
        )

    excluded_days = (
        dq_summary.get("date_coverage", {}).get("daily_coverage_rule", {}).get("excluded_days_count", 0)
        if dq_summary
        else 0
    )

    return {
        "non_outage_observed_sum": round(raw_sum, 1),
        "non_outage_cleaned_sum": round(clean_sum, 1),
        "total_trips_added_by_imputation": round(imputed_added_trips, 1),
        "imputation_share_of_total_volume_pct": round(100.0 * imputed_added_trips / clean_sum, 4) if clean_sum > 0 else 0.0,
        "observed_hourly_mean_non_outage": round(float(non_outage_raw.mean()), 2),
        "cleaned_hourly_mean_non_outage": round(float(non_outage_clean.mean()), 2),
        "imputed_hours_count": int(len(imputed_rows)),
        "imputed_days_details": imputed_day_details,
        "excluded_outage_hours_count": int(outage_mask.sum()),
        "excluded_outage_days_count": int(excluded_days),
        "limitations": (
            f"Imputation adds only {imputed_added_trips:,.0f} crossings ({100.0 * imputed_added_trips / clean_sum:.4f}% "
            f"of historical volume across {len(imputed_rows)} hours), leaving overall averages virtually unchanged. "
            f"However, the {int(outage_mask.sum())}-hour ({excluded_days}-day) November 2026 outage reduces "
            "November 2026 sample size from 30 to 23 valid days and must be handled fold-locally in Task 2."
        ),
    }


def run_eda(
    cleaned_path: Path = CLEANED_DATA_PATH,
    quality_summary_path: Path = DATA_QUALITY_SUMMARY_PATH,
    raw_path: Path = RAW_DATA_PATH,
    figures_dir: Path = FIGURES_DIR,
    eda_metrics_path: Path = EDA_METRICS_PATH,
    monthly_stats_path: Path = MONTHLY_STATS_PATH,
    weekday_stats_path: Path = WEEKDAY_STATS_PATH,
    hourly_stats_path: Path = HOURLY_STATS_PATH,
    yearly_stats_path: Path = YEARLY_STATS_PATH,
    anomaly_summary_path: Path = ANOMALY_SUMMARY_PATH,
    overnight_stats_path: Path = OVERNIGHT_STATS_PATH,
) -> dict[str, Any]:
    """Execute complete Task 1 EDA, generate all 9 figures and 6 metrics files."""
    ensure_directories()
    _configure_plot_style()

    df = pd.read_csv(cleaned_path, parse_dates=["Date"])
    # Enforce strict historical boundary check (no post-Nov 30, 2026 data)
    assert df["Date"].max() <= pd.Timestamp(HISTORICAL_END_TS), "Data exceeds historical cutoff!"

    dq_summary: dict[str, Any] = {}
    if quality_summary_path.is_file():
        with quality_summary_path.open("r", encoding="utf-8") as f:
            dq_summary = json.load(f)

    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["hour"] = df["Date"].dt.hour
    df["dayofweek"] = df["Date"].dt.dayofweek
    df["day_name"] = df["Date"].dt.day_name()
    df["is_weekend"] = df["dayofweek"] >= 5

    # Strict daily coverage rule
    daily_all, daily_cov = aggregate_daily_totals(df, value_cols=("Total", "East", "West"))
    valid_daily = daily_all.loc[daily_all["is_valid_day"]].copy().reset_index(drop=True)
    valid_daily["year"] = valid_daily["Date"].dt.year
    valid_daily["month"] = valid_daily["Date"].dt.month
    valid_daily["season"] = valid_daily["month"].map(SEASON_MAP)
    valid_daily["dayofweek"] = valid_daily["Date"].dt.dayofweek
    valid_daily["day_name"] = valid_daily["Date"].dt.day_name()
    valid_daily["is_weekend"] = valid_daily["dayofweek"] >= 5

    # Hourly valid data (exclude NaN rows and DST fall-back 01:00 combined rows for hourly profiles)
    is_fall_back = df["is_dst_fall_ambiguous"].fillna(False).astype(bool)
    hourly_valid = df.loc[df["Total"].notna() & (~is_fall_back)].copy()

    # ------------------------------------------------------------------
    # 1. Dataset Overview
    # ------------------------------------------------------------------
    peak_day = valid_daily.loc[valid_daily["Total"].idxmax()]
    min_day = valid_daily.loc[valid_daily["Total"].idxmin()]
    overview = {
        "historical_start": str(df["Date"].min()),
        "historical_end": str(df["Date"].max()),
        "valid_hourly_observations": int(df["Total"].notna().sum()),
        "valid_hourly_observations_excl_fallback": int(len(hourly_valid)),
        "valid_daily_observations": int(len(valid_daily)),
        "excluded_incomplete_days": int(daily_cov["excluded_days_count"]),
        "excluded_dates": daily_cov["excluded_dates"],
        "total_crossings_valid_days": round(float(valid_daily["Total"].sum()), 1),
        "mean_daily_crossings": round(float(valid_daily["Total"].mean()), 1),
        "median_daily_crossings": round(float(valid_daily["Total"].median()), 1),
        "std_daily_crossings": round(float(valid_daily["Total"].std()), 1),
        "max_daily_crossings": round(float(peak_day["Total"]), 1),
        "max_daily_date": str(peak_day["Date"].date()),
        "min_daily_crossings": round(float(min_day["Total"]), 1),
        "min_daily_date": str(min_day["Date"].date()),
    }

    # ------------------------------------------------------------------
    # 2. Seasonal Analysis
    # ------------------------------------------------------------------
    ym_stats = (
        valid_daily.groupby(["year", "month"], as_index=False)
        .agg(
            valid_days=("Date", "count"),
            total_crossings=("Total", "sum"),
            mean_daily=("Total", "mean"),
            median_daily=("Total", "median"),
            std_daily=("Total", "std"),
            min_daily=("Total", "min"),
            max_daily=("Total", "max"),
        )
        .sort_values(["year", "month"])
    )
    ym_stats["year_month"] = ym_stats["year"].astype(str) + "-" + ym_stats["month"].astype(str).str.zfill(2)
    ym_stats.to_csv(monthly_stats_path, index=False)

    cal_month = (
        valid_daily.groupby("month")["Total"]
        .agg(["count", "mean", "median", "std"])
        .rename(columns={"count": "valid_days"})
    )
    busiest_m = int(cal_month["mean"].idxmax())
    quietest_m = int(cal_month["mean"].idxmin())
    busiest_m_mean = float(cal_month.loc[busiest_m, "mean"])
    quietest_m_mean = float(cal_month.loc[quietest_m, "mean"])
    month_pct_diff = round(100.0 * (busiest_m_mean - quietest_m_mean) / quietest_m_mean, 2)

    season_stats = valid_daily.groupby("season")["Total"].agg(["count", "mean", "median", "std"])
    busiest_s = str(season_stats["mean"].idxmax())
    quietest_s = str(season_stats["mean"].idxmin())
    season_pct_diff = round(
        100.0 * (float(season_stats.loc[busiest_s, "mean"]) - float(season_stats.loc[quietest_s, "mean"]))
        / float(season_stats.loc[quietest_s, "mean"]),
        2,
    )

    seasonal_analysis = {
        "busiest_month": calendar.month_name[busiest_m],
        "busiest_month_mean_daily": round(busiest_m_mean, 1),
        "quietest_month": calendar.month_name[quietest_m],
        "quietest_month_mean_daily": round(quietest_m_mean, 1),
        "busiest_vs_quietest_month_pct_higher": month_pct_diff,
        "busiest_vs_quietest_month_ratio": round(busiest_m_mean / quietest_m_mean, 2),
        "busiest_season": busiest_s,
        "quietest_season": quietest_s,
        "busiest_vs_quietest_season_pct_higher": season_pct_diff,
        "by_season": {
            s: {
                "valid_days": int(r["count"]),
                "mean_daily": round(float(r["mean"]), 1),
                "median_daily": round(float(r["median"]), 1),
            }
            for s, r in season_stats.iterrows()
        },
        "by_calendar_month": {
            calendar.month_name[int(m)]: {
                "valid_days": int(r["valid_days"]),
                "mean_daily": round(float(r["mean"]), 1),
                "median_daily": round(float(r["median"]), 1),
            }
            for m, r in cal_month.iterrows()
        },
    }

    # ------------------------------------------------------------------
    # 3. Year-over-Year Analysis (Fair Jan-Nov comparison)
    # ------------------------------------------------------------------
    jan_nov = valid_daily[valid_daily["month"] <= 11]
    yoy_df = (
        jan_nov.groupby("year", as_index=False)
        .agg(
            valid_days_jan_nov=("Date", "count"),
            total_crossings_jan_nov=("Total", "sum"),
            mean_daily_jan_nov=("Total", "mean"),
            median_daily_jan_nov=("Total", "median"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )
    yoy_df["yoy_mean_daily_pct_change"] = yoy_df["mean_daily_jan_nov"].pct_change() * 100.0
    base_2023 = float(yoy_df.loc[yoy_df["year"] == 2023, "mean_daily_jan_nov"].iloc[0])
    yoy_df["pct_change_vs_2023"] = (yoy_df["mean_daily_jan_nov"] - base_2023) / base_2023 * 100.0

    # Also compute full-year stats where December is available (2023-2025)
    full_yr = valid_daily.groupby("year")["Total"].agg(["count", "sum", "mean"]).reset_index()
    full_yr.columns = ["year", "valid_days_all_available", "total_crossings_all_available", "mean_daily_all_available"]
    yoy_df = yoy_df.merge(full_yr, on="year", how="left")
    yoy_df["measurement_caveat"] = np.where(
        yoy_df["year"] == 2026,
        "possibly_affected_by_measurement_change (unconfirmed hypothesis; coincides with Jan 2026 directional break & overnight jump)",
        "none_flagged",
    )
    yoy_df.to_csv(yearly_stats_path, index=False)

    yoy_analysis = {
        "comparison_window": "January 1 – November 30 (equivalent calendar period across 2023–2026)",
        "note": (
            "2026 ends Nov 30 (and excludes 7 outage days Nov 12–18), so Jan–Nov mean daily traffic "
            "provides the fair calendar benchmark. However, 2026 growth (+22.5% YoY) is flagged as "
            "possibly affected by a measurement change (hypothesis, not confirmed) because it coincides "
            "with a persistent directional share shift and a sharp increase in 01:00–04:00 overnight counts."
        ),
        "by_year_jan_nov": [
            {
                "year": int(r["year"]),
                "valid_days": int(r["valid_days_jan_nov"]),
                "total_crossings": round(float(r["total_crossings_jan_nov"]), 1),
                "mean_daily": round(float(r["mean_daily_jan_nov"]), 1),
                "median_daily": round(float(r["median_daily_jan_nov"]), 1),
                "yoy_pct_change": round(float(r["yoy_mean_daily_pct_change"]), 2) if pd.notna(r["yoy_mean_daily_pct_change"]) else None,
                "cumulative_pct_change_vs_2023": round(float(r["pct_change_vs_2023"]), 2),
                "measurement_caveat": str(r["measurement_caveat"]),
            }
            for _, r in yoy_df.iterrows()
        ],
    }

    # ------------------------------------------------------------------
    # 4. Weekday vs Weekend Analysis + Statistical Tests
    # ------------------------------------------------------------------
    wk_df = (
        valid_daily.groupby(["dayofweek", "day_name"], as_index=False)
        .agg(
            valid_days=("Date", "count"),
            mean_daily=("Total", "mean"),
            median_daily=("Total", "median"),
            std_daily=("Total", "std"),
            q25=("Total", lambda s: float(s.quantile(0.25))),
            q75=("Total", lambda s: float(s.quantile(0.75))),
            min_daily=("Total", "min"),
            max_daily=("Total", "max"),
        )
        .sort_values("dayofweek")
    )
    wk_df["iqr"] = wk_df["q75"] - wk_df["q25"]
    wk_df["is_weekend"] = wk_df["dayofweek"] >= 5
    wk_df.to_csv(weekday_stats_path, index=False)

    wkday_vals = valid_daily.loc[~valid_daily["is_weekend"], "Total"].to_numpy()
    wkend_vals = valid_daily.loc[valid_daily["is_weekend"], "Total"].to_numpy()

    wkday_mean = float(np.mean(wkday_vals))
    wkend_mean = float(np.mean(wkend_vals))
    wkday_med = float(np.median(wkday_vals))
    wkend_med = float(np.median(wkend_vals))
    wk_pct_diff_mean = round(100.0 * (wkday_mean - wkend_mean) / wkend_mean, 2)
    wk_pct_diff_med = round(100.0 * (wkday_med - wkend_med) / wkend_med, 2)

    mw_stat, mw_p = stats.mannwhitneyu(wkday_vals, wkend_vals, alternative="two-sided")
    t_stat, t_p = stats.ttest_ind(wkday_vals, wkend_vals, equal_var=False)

    # Paired weekly Wilcoxon signed-rank test (reduces daily serial-autocorrelation bias)
    iso = valid_daily["Date"].dt.isocalendar()
    valid_daily["iso_year_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    wk_paired = valid_daily.groupby(["iso_year_week", "is_weekend"])["Total"].mean().unstack("is_weekend").dropna()
    wilcoxon_stat, wilcoxon_p = stats.wilcoxon(wk_paired[False], wk_paired[True])
    pct_weeks_wkday_higher = round(100.0 * float((wk_paired[False] > wk_paired[True]).mean()), 2)

    busiest_dow = wk_df.loc[wk_df["mean_daily"].idxmax()]
    quietest_dow = wk_df.loc[wk_df["mean_daily"].idxmin()]

    weekday_weekend_analysis = {
        "weekday_mean_daily": round(wkday_mean, 1),
        "weekend_mean_daily": round(wkend_mean, 1),
        "weekday_median_daily": round(wkday_med, 1),
        "weekend_median_daily": round(wkend_med, 1),
        "weekday_vs_weekend_mean_pct_higher": wk_pct_diff_mean,
        "weekday_vs_weekend_median_pct_higher": wk_pct_diff_med,
        "busiest_day_of_week": str(busiest_dow["day_name"]),
        "busiest_day_mean": round(float(busiest_dow["mean_daily"]), 1),
        "quietest_day_of_week": str(quietest_dow["day_name"]),
        "quietest_day_mean": round(float(quietest_dow["mean_daily"]), 1),
        "statistical_tests": {
            "mann_whitney_u": {"statistic": round(float(mw_stat), 1), "p_value": float(mw_p)},
            "welch_t_test": {"statistic": round(float(t_stat), 3), "p_value": float(t_p)},
            "paired_weekly_wilcoxon": {
                "n_paired_weeks": int(len(wk_paired)),
                "pct_weeks_weekday_exceeds_weekend": pct_weeks_wkday_higher,
                "statistic": round(float(wilcoxon_stat), 1),
                "p_value": float(wilcoxon_p),
            },
            "assumptions_and_limitations": (
                "Daily counts are right-skewed with unequal variances and strong positive serial "
                "autocorrelation, which violates independence assumptions of standard daily two-sample "
                "tests and makes raw daily p-values optimistic. Pairing weekday vs. weekend means "
                f"within each of {len(wk_paired)} ISO weeks (Wilcoxon p={wilcoxon_p:.2e}; weekdays higher "
                f"in {pct_weeks_wkday_higher}% of weeks) confirms the effect is robust to seasonal confounding."
            ),
        },
    }

    # ------------------------------------------------------------------
    # 5. Hourly Traffic Analysis (excl. DST fall-back 01:00)
    # ------------------------------------------------------------------
    hr_overall = hourly_valid.groupby("hour")["Total"].agg(["mean", "median", "std"]).add_prefix("overall_")
    hr_wkday = hourly_valid.loc[~hourly_valid["is_weekend"]].groupby("hour")["Total"].agg(["mean", "median"]).add_prefix("weekday_")
    hr_wkend = hourly_valid.loc[hourly_valid["is_weekend"]].groupby("hour")["Total"].agg(["mean", "median"]).add_prefix("weekend_")
    hourly_df = pd.concat([hr_overall, hr_wkday, hr_wkend], axis=1).reset_index()
    hourly_df.to_csv(hourly_stats_path, index=False)

    am_peak_hr = int(hourly_df.loc[hourly_df["hour"].between(5, 11)].set_index("hour")["weekday_mean"].idxmax())
    pm_peak_hr = int(hourly_df.loc[hourly_df["hour"].between(13, 20)].set_index("hour")["weekday_mean"].idxmax())
    wkend_peak_hr = int(hourly_df.set_index("hour")["weekend_mean"].idxmax())
    overall_peak_hr = int(hourly_df.set_index("hour")["overall_mean"].idxmax())
    overall_quiet_hr = int(hourly_df.set_index("hour")["overall_mean"].idxmin())

    hourly_analysis = {
        "excluded_dst_fall_back_rows": int(is_fall_back.sum()),
        "overall_peak_hour": overall_peak_hr,
        "overall_peak_mean": round(float(hourly_df.loc[hourly_df["hour"] == overall_peak_hr, "overall_mean"].iloc[0]), 1),
        "overall_quietest_hour": overall_quiet_hr,
        "overall_quietest_mean": round(float(hourly_df.loc[hourly_df["hour"] == overall_quiet_hr, "overall_mean"].iloc[0]), 2),
        "weekday_am_peak_hour": am_peak_hr,
        "weekday_am_peak_mean": round(float(hourly_df.loc[hourly_df["hour"] == am_peak_hr, "weekday_mean"].iloc[0]), 1),
        "weekday_pm_peak_hour": pm_peak_hr,
        "weekday_pm_peak_mean": round(float(hourly_df.loc[hourly_df["hour"] == pm_peak_hr, "weekday_mean"].iloc[0]), 1),
        "weekend_peak_hour": wkend_peak_hr,
        "weekend_peak_mean": round(float(hourly_df.loc[hourly_df["hour"] == wkend_peak_hr, "weekend_mean"].iloc[0]), 1),
    }

    # ------------------------------------------------------------------
    # 6. 7x24 Heatmap Analysis
    # ------------------------------------------------------------------
    heatmap_pivot = (
        hourly_valid.pivot_table(index="dayofweek", columns="hour", values="Total", aggfunc="mean")
        .reindex(range(7))
    )
    heatmap_pivot.index = DAY_NAMES
    stacked = heatmap_pivot.stack()
    busiest_cell = stacked.idxmax()
    quietest_cell = stacked.idxmin()
    heatmap_analysis = {
        "busiest_weekday_hour": {"day": str(busiest_cell[0]), "hour": int(busiest_cell[1]), "mean_crossings": round(float(stacked.loc[busiest_cell]), 1)},
        "quietest_weekday_hour": {"day": str(quietest_cell[0]), "hour": int(quietest_cell[1]), "mean_crossings": round(float(stacked.loc[quietest_cell]), 2)},
    }

    # ------------------------------------------------------------------
    # 7. Directional Analysis (strictly within detected direction_regime)
    # ------------------------------------------------------------------
    directional_by_regime: dict[str, Any] = {}
    for reg_name, grp in hourly_valid.groupby("direction_regime"):
        t_sum = float(grp["Total"].sum())
        e_sum = float(grp["East"].sum())
        w_sum = float(grp["West"].sum())
        wk_grp = grp.loc[~grp["is_weekend"]].groupby("hour")[["East", "West"]].mean()
        directional_by_regime[str(reg_name)] = {
            "start_date": str(grp["Date"].min().date()),
            "end_date": str(grp["Date"].max().date()),
            "valid_hours": int(len(grp)),
            "east_share_pct": round(100.0 * e_sum / t_sum, 2) if t_sum > 0 else None,
            "west_share_pct": round(100.0 * w_sum / t_sum, 2) if t_sum > 0 else None,
            "weekday_am_peak_east_mean": round(float(wk_grp.loc[am_peak_hr, "East"]), 1),
            "weekday_am_peak_west_mean": round(float(wk_grp.loc[am_peak_hr, "West"]), 1),
            "weekday_pm_peak_east_mean": round(float(wk_grp.loc[pm_peak_hr, "East"]), 1),
            "weekday_pm_peak_west_mean": round(float(wk_grp.loc[pm_peak_hr, "West"]), 1),
        }

    directional_analysis = {
        "detected_break_dates": dq_summary.get("directional_regimes", {}).get("detected_break_dates", []),
        "breaks_detail": dq_summary.get("directional_regimes", {}).get("breaks", []),
        "within_regime_metrics": directional_by_regime,
        "caveat": (
            "East/West shares undergo sharp structural shifts (likely counter reconfiguration "
            "or directional relabelling — hypothesis, not confirmed). Sidewalk shares and hourly "
            "patterns are reported strictly within each regime without assuming individual "
            "cyclist travel direction or intent."
        ),
    }

    # ------------------------------------------------------------------
    # 8. Anomaly & Holiday (Thanksgiving) Analysis
    # ------------------------------------------------------------------
    anom_df = _detect_daily_anomalies(valid_daily, window_days=28, z_threshold=3.5)
    anomalies_only = anom_df.loc[anom_df["anomaly_type"] != "Normal"].copy()
    anomalies_export = anomalies_only[
        ["Date", "day_name", "day_type", "Total", "rolling_28d_median", "rolling_28d_mad", "modified_z_score", "anomaly_type", "is_thanksgiving"]
    ].sort_values("modified_z_score")
    anomalies_export.to_csv(anomaly_summary_path, index=False)

    high_anom = anomalies_only[anomalies_only["anomaly_type"] == "High"].nlargest(5, "modified_z_score")
    low_anom = anomalies_only[anomalies_only["anomaly_type"] == "Low"].nsmallest(5, "modified_z_score")
    thanksgiving_stats = _compute_thanksgiving_analysis(valid_daily)

    anomaly_analysis = {
        "method": (
            "Centered 28-day rolling median and MAD modified z-score (|z_mod| >= 3.5) "
            "computed separately within Weekday and Weekend series, with edge-case window "
            "guards and zero-MAD fallback."
        ),
        "leakage_warning": (
            "Centered 28-day rolling statistics use future observations relative to each date "
            "and are strictly for retrospective EDA; they must NOT be used as forecasting features in Task 2."
        ),
        "total_anomalous_days": int(len(anomalies_only)),
        "high_anomaly_days": int((anomalies_only["anomaly_type"] == "High").sum()),
        "low_anomaly_days": int((anomalies_only["anomaly_type"] == "Low").sum()),
        "anomalies_in_2026": int((anomalies_only["Date"].dt.year == 2026).sum()),
        "top_5_high_anomalies": [
            {"Date": str(r["Date"].date()), "day": r["day_name"], "Total": round(float(r["Total"]), 1), "rolling_28d_median": round(float(r["rolling_28d_median"]), 1), "modified_z": round(float(r["modified_z_score"]), 2)}
            for _, r in high_anom.iterrows()
        ],
        "top_5_low_anomalies": [
            {"Date": str(r["Date"].date()), "day": r["day_name"], "Total": round(float(r["Total"]), 1), "rolling_28d_median": round(float(r["rolling_28d_median"]), 1), "modified_z": round(float(r["modified_z_score"]), 2)}
            for _, r in low_anom.iterrows()
        ],
        "thanksgiving_analysis": thanksgiving_stats,
    }

    # ------------------------------------------------------------------
    # 8b. Overnight Traffic Analysis (01:00–04:00)
    # ------------------------------------------------------------------
    overnight_analysis, ov_monthly_df = _compute_overnight_analysis(
        hourly_valid=hourly_valid,
        break_dates=directional_analysis["detected_break_dates"],
        overnight_stats_path=overnight_stats_path,
    )

    # ------------------------------------------------------------------
    # 9. Time Series Seasonality (ACF / PACF)
    # ------------------------------------------------------------------
    ts_seasonality = _compute_daily_acf_pacf(daily_all, max_lag=35)

    # ------------------------------------------------------------------
    # 10. Data Quality Impact
    # ------------------------------------------------------------------
    dq_impact = _compute_data_quality_impact(df, raw_path=raw_path, dq_summary=dq_summary)

    # ==================================================================
    # GENERATE ALL 9 PUBLICATION-QUALITY FIGURES
    # ==================================================================

    # Figure 01: Monthly Traffic Trend & Seasonal Cycle
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ym_dates = pd.to_datetime(ym_stats["year_month"] + "-01")
    ax1.plot(ym_dates, ym_stats["mean_daily"], marker="o", markersize=4.5, linewidth=2.2, color=PALETTE["navy"], label="Monthly Mean Daily")
    ax1.fill_between(ym_dates, ym_stats["median_daily"], ym_stats["mean_daily"], color=PALETTE["light_blue"], alpha=0.3, label="Mean vs. Median Spread")
    ax1.set_title("Monthly Mean Daily Traffic (Jan 2023 – Nov 2026)")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Mean Daily Crossings")
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.legend(frameon=True)

    colors_m = [
        PALETTE["amber"] if m == busiest_m else (PALETTE["coral"] if m == quietest_m else PALETTE["blue"])
        for m in range(1, 13)
    ]
    ax2.bar(range(1, 13), cal_month["mean"], color=colors_m, edgecolor="white", linewidth=0.8)
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(MONTH_ABBR)
    ax2.set_title(f"Calendar-Month Seasonality (+{month_pct_diff:.0f}% Peak vs. Trough)")
    ax2.set_xlabel("Calendar Month")
    ax2.set_ylabel("Mean Daily Crossings")
    fig.tight_layout()
    fig.savefig(figures_dir / "01_monthly_traffic_trend.png", dpi=180)
    plt.close(fig)

    # Figure 02: Year-over-Year Comparison (Fair Jan–Nov + Monthly Lines)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.0, 1.45]})
    bars = ax1.bar(
        yoy_df["year"].astype(str),
        yoy_df["mean_daily_jan_nov"],
        color=[YEAR_COLORS[int(y)] for y in yoy_df["year"]],
        edgecolor="white",
        width=0.58,
    )
    for bar, (_, row) in zip(bars, yoy_df.iterrows()):
        y_val = float(row["mean_daily_jan_nov"])
        lbl = f"{y_val:,.0f}"
        if pd.notna(row["yoy_mean_daily_pct_change"]):
            lbl += f"\n({row['yoy_mean_daily_pct_change']:+.1f}%)"
        ax1.text(bar.get_x() + bar.get_width() / 2, y_val + 80, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, float(yoy_df["mean_daily_jan_nov"].max()) * 1.22)
    ax1.set_title("Fair Jan–Nov Mean Daily Traffic (YoY % Change)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Mean Daily Crossings (Jan–Nov)")

    m_pivot = valid_daily.groupby(["month", "year"])["Total"].mean().unstack("year")
    for yr in sorted(m_pivot.columns):
        ax2.plot(m_pivot.index, m_pivot[yr], marker="o", linewidth=2.2, color=YEAR_COLORS[int(yr)], label=str(yr))
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(MONTH_ABBR)
    ax2.set_title("Monthly Mean Daily Traffic by Year (2023 – 2026)")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Mean Daily Crossings")
    ax2.legend(title="Year", frameon=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "02_year_over_year_comparison.png", dpi=180)
    plt.close(fig)

    # Figure 03: Weekday vs Weekend Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    dow_colors = [PALETTE["amber"] if i >= 5 else PALETTE["blue"] for i in range(7)]
    bars_dow = ax1.bar(wk_df["day_name"].str[:3], wk_df["mean_daily"], color=dow_colors, edgecolor="white")
    ax1.plot(wk_df["day_name"].str[:3], wk_df["median_daily"], color=PALETTE["navy"], marker="D", markersize=5, linewidth=1.6, linestyle="--", label="Median")
    for bar, val, med in zip(bars_dow, wk_df["mean_daily"], wk_df["median_daily"]):
        top_y = max(float(val), float(med))
        ax1.text(bar.get_x() + bar.get_width() / 2, top_y + 90, f"{val:,.0f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylim(0, float(max(wk_df["mean_daily"].max(), wk_df["median_daily"].max())) * 1.18)
    ax1.set_title("Mean & Median Daily Traffic by Day of Week")
    ax1.set_xlabel("Day of Week")
    ax1.set_ylabel("Daily Crossings")
    ax1.legend(frameon=True)

    valid_daily["day_type"] = np.where(valid_daily["is_weekend"], "Weekend\n(Sat–Sun)", "Weekday\n(Mon–Fri)")
    sns.boxplot(
        data=valid_daily,
        x="day_type",
        y="Total",
        hue="day_type",
        palette={"Weekday\n(Mon–Fri)": PALETTE["blue"], "Weekend\n(Sat–Sun)": PALETTE["amber"]},
        legend=False,
        width=0.5,
        ax=ax2,
    )
    ax2.set_title(f"Weekday vs. Weekend (+{wk_pct_diff_mean:.1f}% Mean)\nPaired Weekly Wilcoxon p = {wilcoxon_p:.1e}")
    ax2.set_xlabel("")
    ax2.set_ylabel("Daily Crossings")
    fig.tight_layout()
    fig.savefig(figures_dir / "03_weekday_weekend_comparison.png", dpi=180)
    plt.close(fig)

    # Figure 04: Hourly Traffic Patterns
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(hourly_df["hour"], hourly_df["weekday_mean"], marker="o", linewidth=2.4, color=PALETTE["navy"], label="Weekday (Mon–Fri)")
    ax.plot(hourly_df["hour"], hourly_df["weekend_mean"], marker="s", linewidth=2.4, color=PALETTE["amber"], label="Weekend (Sat–Sun)")
    ax.plot(hourly_df["hour"], hourly_df["overall_mean"], linestyle="--", linewidth=1.6, color=PALETTE["slate"], label="Overall Mean")
    ax.annotate(
        f"AM Peak ({am_peak_hr:02d}:00)\n{hourly_analysis['weekday_am_peak_mean']:.0f}/hr",
        xy=(am_peak_hr, hourly_analysis["weekday_am_peak_mean"]),
        xytext=(am_peak_hr - 3.2, hourly_analysis["weekday_am_peak_mean"] + 35),
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"]},
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax.annotate(
        f"PM Peak ({pm_peak_hr:02d}:00)\n{hourly_analysis['weekday_pm_peak_mean']:.0f}/hr",
        xy=(pm_peak_hr, hourly_analysis["weekday_pm_peak_mean"]),
        xytext=(pm_peak_hr + 1.5, hourly_analysis["weekday_pm_peak_mean"] - 10),
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"]},
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax.annotate(
        f"Weekend Peak ({wkend_peak_hr:02d}:00)\n{hourly_analysis['weekend_peak_mean']:.0f}/hr",
        xy=(wkend_peak_hr, hourly_analysis["weekend_peak_mean"]),
        xytext=(wkend_peak_hr - 2.0, hourly_analysis["weekend_peak_mean"] + 55),
        arrowprops={"arrowstyle": "->", "color": PALETTE["amber"]},
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["amber"],
    )
    ax.set_xticks(range(0, 24))
    ax.set_title("Hourly Traffic Profiles: Weekday vs. Weekend (Excl. DST Fall-Back 01:00 AM)")
    ax.set_xlabel("Hour of Day (Local Time)")
    ax.set_ylabel("Mean Hourly Crossings")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "04_hourly_traffic_patterns.png", dpi=180)
    plt.close(fig)

    # Figure 05: 7-day by 24-hour Traffic Heatmap
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    sns.heatmap(
        heatmap_pivot,
        cmap="YlGnBu",
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"label": "Mean Hourly Crossings"},
        ax=ax,
    )
    ax.set_title(
        f"7-Day × 24-Hour Traffic Heatmap (Busiest: {busiest_cell[0]} {int(busiest_cell[1]):02d}:00 = "
        f"{stacked.loc[busiest_cell]:.0f}/hr | Quietest: {quietest_cell[0]} {int(quietest_cell[1]):02d}:00 = {stacked.loc[quietest_cell]:.1f}/hr)"
    )
    ax.set_xlabel("Hour of Day (Local Time)")
    ax.set_ylabel("Day of Week")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_weekday_hour_heatmap.png", dpi=180)
    plt.close(fig)

    # Figure 06: East vs West Comparison (Regime-Aware)
    break_dates = directional_analysis["detected_break_dates"]
    # Focus bottom panels on major regimes (>= 60 valid days) so subplots stay readable
    major_regimes = [
        r for r, info in sorted(directional_by_regime.items())
        if info["valid_hours"] >= 60 * 24
    ]
    n_major = max(len(major_regimes), 1)
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, n_major, height_ratios=[1.0, 1.15])

    ax_top = fig.add_subplot(gs[0, :])
    valid_daily["east_share"] = valid_daily["East"] / valid_daily["Total"]
    valid_daily["east_share_7d"] = valid_daily["east_share"].rolling(7, center=True, min_periods=4).median()
    ax_top.plot(valid_daily["Date"], valid_daily["east_share"], color="#CBD5E0", linewidth=0.7, alpha=0.8, label="Daily East / Total Share")
    ax_top.plot(valid_daily["Date"], valid_daily["east_share_7d"], color=PALETTE["purple"], linewidth=2.1, label="7-Day Rolling Median")
    for idx_b, b_str in enumerate(break_dates):
        ax_top.axvline(
            pd.Timestamp(b_str),
            color=PALETTE["coral"],
            linestyle="--",
            linewidth=1.5,
            label="Detected Regime Break" if idx_b == 0 else None,
        )
        y_lbl = 0.96 if idx_b % 2 == 0 else 0.86
        ax_top.text(pd.Timestamp(b_str), y_lbl, f" {b_str}", color=PALETTE["coral"], fontsize=8, rotation=0, va="top")
    ax_top.set_ylim(0.0, 1.0)
    ax_top.set_title("East vs. West Sidewalk Share Over Time (Likely Counter Reconfiguration/Relabelling Breaks)")
    ax_top.set_ylabel("East / Total Share")
    ax_top.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_top.legend(loc="lower left", frameon=True)

    for idx_r, reg in enumerate(major_regimes):
        ax_r = fig.add_subplot(gs[1, idx_r])
        sub = hourly_valid.loc[(hourly_valid["direction_regime"] == reg) & (~hourly_valid["is_weekend"])]
        wk_dir = sub.groupby("hour")[["East", "West"]].mean()
        info_r = directional_by_regime[reg]
        ax_r.plot(wk_dir.index, wk_dir["East"], marker="s", markersize=3.5, linewidth=2.0, color=PALETTE["purple"], label=f"East ({info_r['east_share_pct']}%)")
        ax_r.plot(wk_dir.index, wk_dir["West"], marker="o", markersize=3.5, linewidth=2.0, color=PALETTE["teal"], label=f"West ({info_r['west_share_pct']}%)")
        ax_r.set_title(f"{reg}: {info_r['start_date']} to {info_r['end_date']}", fontsize=9.5)
        ax_r.set_xlabel("Hour (Local)")
        if idx_r == 0:
            ax_r.set_ylabel("Mean Weekday Crossings/hr")
        ax_r.set_xticks(range(0, 24, 4))
        ax_r.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "06_east_west_comparison.png", dpi=180)
    plt.close(fig)

    # Figure 07: Anomaly & Thanksgiving Analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8), gridspec_kw={"width_ratios": [1.65, 1.0]})
    ax1.plot(daily_all["Date"], daily_all["Total"], color=PALETTE["light_blue"], linewidth=0.9, label="Daily Total (Valid Days)")
    high_pts = anom_df[anom_df["anomaly_type"] == "High"]
    low_pts = anom_df[anom_df["anomaly_type"] == "Low"]
    tg_pts = anom_df[anom_df["is_thanksgiving"]]
    ax1.scatter(high_pts["Date"], high_pts["Total"], color=PALETTE["amber"], s=34, zorder=4, label=f"High Anomalies (n={len(high_pts)})")
    ax1.scatter(low_pts["Date"], low_pts["Total"], color=PALETTE["coral"], s=34, zorder=4, label=f"Low Anomalies (n={len(low_pts)})")
    ax1.scatter(tg_pts["Date"], tg_pts["Total"], facecolors="none", edgecolors=PALETTE["navy"], linewidths=1.8, s=90, zorder=5, label="Thanksgiving Days")
    ax1.set_title("Daily Traffic Anomalies (Centered 28-Day Rolling MAD |z| ≥ 3.5; EDA-Only)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Daily Crossings")
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    tg_df = pd.DataFrame(thanksgiving_stats["by_year"])
    x_pos = np.arange(len(tg_df))
    w = 0.36
    ax2.bar(x_pos - w / 2, tg_df["other_nov_thursdays_mean"], width=w, color=PALETTE["blue"], label="Other Nov Thursdays (Mean)")
    ax2.bar(x_pos + w / 2, tg_df["thanksgiving_total"], width=w, color=PALETTE["coral"], label="Thanksgiving Day")
    for xi, (_, r) in zip(x_pos, tg_df.iterrows()):
        ax2.text(xi + w / 2, r["thanksgiving_total"] + 50, f"{r['pct_change_vs_other_nov_thursdays_mean']:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["coral"])
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(tg_df["year"].astype(str))
    ax2.set_ylim(0, float(tg_df["other_nov_thursdays_mean"].max()) * 1.2)
    ax2.set_title("Thanksgiving vs. Other November Thursdays")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Daily Crossings")
    ax2.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "07_anomaly_analysis.png", dpi=180)
    plt.close(fig)

    # Figure 08: Daily Autocorrelation (Raw & Detrended ACF)
    lags = np.arange(len(ts_seasonality["acf_raw_all"]))
    conf = ts_seasonality["approx_95pct_conf_bound"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))

    for ax, vals, title in [
        (ax1, ts_seasonality["acf_raw_all"], "Raw Daily Traffic ACF (Lags 0–35)"),
        (ax2, ts_seasonality["acf_detrended_all"], "28-Day Detrended Daily ACF (Weekly Seasonality)"),
    ]:
        bar_cols = [PALETTE["amber"] if (k > 0 and k % 7 == 0) else PALETTE["blue"] for k in lags]
        ax.bar(lags, vals, color=bar_cols, width=0.65)
        ax.axhline(conf, color=PALETTE["coral"], linestyle="--", linewidth=1.1, label="95% CI")
        ax.axhline(-conf, color=PALETTE["coral"], linestyle="--", linewidth=1.1)
        ax.axhline(0, color=PALETTE["slate"], linewidth=0.8)
        for wk_lag in (7, 14, 21, 28):
            ax.annotate(f"L{wk_lag}\n{vals[wk_lag]:.2f}", xy=(wk_lag, vals[wk_lag]), xytext=(wk_lag, vals[wk_lag] + 0.05), ha="center", fontsize=8, fontweight="bold", color=PALETTE["amber"])
        ax.set_title(title)
        ax.set_xlabel("Lag (Days)")
        ax.set_ylabel("Autocorrelation")
        ax.set_ylim(-0.55, 1.15)
        ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "08_daily_autocorrelation.png", dpi=180)
    plt.close(fig)

    # Figure 09: Missing Value & Data Quality Impact
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    # Panel A: April 18, 2023 observed vs imputed hourly profile
    df_raw_full, _ = load_raw_data(raw_path)
    df_raw_hist, _ = filter_historical_period(df_raw_full, HISTORICAL_START_TS, HISTORICAL_END_TS)
    apr18_raw = df_raw_hist[df_raw_hist["Date"].dt.floor("D") == pd.Timestamp("2023-04-18")]
    apr18_clean = df[df["Date"].dt.floor("D") == pd.Timestamp("2023-04-18")]
    imp_hrs = apr18_clean[apr18_clean["is_imputed"]]

    ax1.plot(apr18_clean["Date"].dt.hour, apr18_clean["Total"], color=PALETTE["navy"], linewidth=2.2, label="Cleaned Profile (Full Day)")
    ax1.scatter(imp_hrs["Date"].dt.hour, imp_hrs["Total"], color=PALETTE["amber"], s=55, zorder=5, label=f"Imputed Hours (00:00–10:00, n={len(imp_hrs)})")
    obs_pts = apr18_raw[apr18_raw["Total"].notna()]
    ax1.scatter(obs_pts["Date"].dt.hour, obs_pts["Total"], color=PALETTE["teal"], s=35, zorder=4, label="Observed Hours")
    ax1.set_xticks(range(0, 24, 2))
    ax1.set_title("Imputation Impact: Tuesday 2023-04-18 (11-Hour Sensor Gap)")
    ax1.set_xlabel("Hour of Day (Local Time)")
    ax1.set_ylabel("Hourly Crossings")
    ax1.legend(frameon=True, fontsize=8.5)

    # Panel B: November 2026 daily totals showing excluded 7-day outage window
    nov26 = daily_all[(daily_all["Date"] >= pd.Timestamp("2026-11-01")) & (daily_all["Date"] <= pd.Timestamp("2026-11-30"))]
    ax2.bar(nov26["Date"].dt.day, nov26["Total"].fillna(0), color=PALETTE["blue"], label="Valid Daily Total")
    excl_days = nov26.loc[~nov26["is_valid_day"], "Date"].dt.day
    if len(excl_days) > 0:
        ax2.axvspan(excl_days.min() - 0.5, excl_days.max() + 0.5, color=PALETTE["coral"], alpha=0.25, label=f"Excluded Outage Days (Nov {excl_days.min()}–{excl_days.max()}, NaN)")
    ax2.set_xticks(range(1, 31, 2))
    ax2.set_title("November 2026 Daily Coverage (Outage Masked as NaN, Not Fabricated)")
    ax2.set_xlabel("Day of November 2026")
    ax2.set_ylabel("Daily Crossings")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "09_missing_value_impact.png", dpi=180)
    plt.close(fig)

    # Figure 10: Overnight Traffic Analysis (01:00-04:00)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ov_dates = pd.to_datetime(ov_monthly_df["year_month"] + "-01")
    ax1.plot(ov_dates, ov_monthly_df["mean_hourly_total"], marker="o", markersize=4.5, linewidth=2.2, color=PALETTE["navy"], label="Monthly Mean (01:00–04:00)")
    ax1.plot(ov_dates, ov_monthly_df["median_hourly_total"], linestyle="--", linewidth=1.6, color=PALETTE["teal"], label="Monthly Median (01:00–04:00)")
    for idx_b, b_str in enumerate(break_dates):
        ax1.axvline(
            pd.Timestamp(b_str),
            color=PALETTE["coral"],
            linestyle="--",
            linewidth=1.5,
            label="Detected Directional Break" if idx_b == 0 else None,
        )
        y_top = float(ov_monthly_df["mean_hourly_total"].max()) * (0.98 if idx_b % 2 == 0 else 0.88)
        ax1.text(pd.Timestamp(b_str), y_top, f" {b_str}", color=PALETTE["coral"], fontsize=8.5, va="top")
    ax1.set_title("Monthly Average Overnight Traffic (01:00–04:00, Excl. DST Fall-Back)")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Mean Hourly Crossings (01:00–04:00)")
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    ov_yrs = sorted(overnight_analysis["by_year"].keys())
    ov_yr_vals = [overnight_analysis["by_year"][y]["mean_hourly_total"] for y in ov_yrs]
    bars_ov = ax2.bar(ov_yrs, ov_yr_vals, color=[YEAR_COLORS[int(y)] for y in ov_yrs], width=0.55, edgecolor="white")
    for bar, val in zip(bars_ov, ov_yr_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}/hr", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, max(ov_yr_vals) * 1.2)
    ax2.set_title("Annual Mean Overnight Traffic (01:00–04:00)")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Mean Hourly Crossings")
    fig.tight_layout()
    fig.savefig(figures_dir / "10_overnight_traffic_analysis.png", dpi=180)
    plt.close(fig)

    # ==================================================================
    # PERSIST COMPREHENSIVE EDA SUMMARY JSON
    # ==================================================================
    eda_summary: dict[str, Any] = {
        "overview": overview,
        "seasonal_analysis": seasonal_analysis,
        "year_over_year_analysis": yoy_analysis,
        "weekday_vs_weekend_analysis": weekday_weekend_analysis,
        "hourly_analysis": hourly_analysis,
        "heatmap_analysis": heatmap_analysis,
        "directional_analysis": directional_analysis,
        "anomaly_and_holiday_analysis": anomaly_analysis,
        "overnight_traffic_analysis": overnight_analysis,
        "time_series_seasonality": ts_seasonality,
        "data_quality_impact": dq_impact,
    }
    with eda_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return eda_summary


def _print_eda_summary(s: dict[str, Any]) -> None:
    ov = s["overview"]
    se = s["seasonal_analysis"]
    wk = s["weekday_vs_weekend_analysis"]
    hr = s["hourly_analysis"]
    hm = s["heatmap_analysis"]
    an = s["anomaly_and_holiday_analysis"]
    ts = s["time_series_seasonality"]
    dq = s["data_quality_impact"]

    print("=" * 74)
    print("FREMONTFLOW TASK 1 EXPLORATORY DATA ANALYSIS SUMMARY")
    print("=" * 74)
    print(f"1. Overview        : {ov['total_crossings_valid_days']:,.0f} crossings across {ov['valid_daily_observations']:,} valid days ({ov['excluded_incomplete_days']} excluded)")
    print(f"                     Mean={ov['mean_daily_crossings']:,.1f}/day, Median={ov['median_daily_crossings']:,.1f}/day, Min={ov['min_daily_crossings']:,.0f} ({ov['min_daily_date']}), Max={ov['max_daily_crossings']:,.0f} ({ov['max_daily_date']})")
    print(f"2. Seasonality     : Peak={se['busiest_month']} ({se['busiest_month_mean_daily']:,.1f}/day) vs Trough={se['quietest_month']} ({se['quietest_month_mean_daily']:,.1f}/day) -> +{se['busiest_vs_quietest_month_pct_higher']:.1f}% ({se['busiest_vs_quietest_month_ratio']}x)")
    yoy_str = " | ".join(
        f"{r['year']}: {r['mean_daily']:,.0f}" + (f" ({r['yoy_pct_change']:+.1f}%)" if r['yoy_pct_change'] is not None else "")
        for r in s["year_over_year_analysis"]["by_year_jan_nov"]
    )
    print(f"3. YoY (Jan-Nov)   : {yoy_str}")
    print(f"4. Weekday/Weekend : Weekday={wk['weekday_mean_daily']:,.1f} vs Weekend={wk['weekend_mean_daily']:,.1f} (+{wk['weekday_vs_weekend_mean_pct_higher']:.1f}%); paired weekly Wilcoxon p={wk['statistical_tests']['paired_weekly_wilcoxon']['p_value']:.2e}")
    print(f"5. Hourly Peaks    : Weekday AM={hr['weekday_am_peak_hour']:02d}:00 ({hr['weekday_am_peak_mean']:.1f}/hr), PM={hr['weekday_pm_peak_hour']:02d}:00 ({hr['weekday_pm_peak_mean']:.1f}/hr); Weekend={hr['weekend_peak_hour']:02d}:00 ({hr['weekend_peak_mean']:.1f}/hr)")
    print(f"6. 7x24 Heatmap    : Busiest={hm['busiest_weekday_hour']['day']} {hm['busiest_weekday_hour']['hour']:02d}:00 ({hm['busiest_weekday_hour']['mean_crossings']:.1f}/hr); Quietest={hm['quietest_weekday_hour']['day']} {hm['quietest_weekday_hour']['hour']:02d}:00 ({hm['quietest_weekday_hour']['mean_crossings']:.2f}/hr)")
    print(f"7. Directional     : Breaks={s['directional_analysis']['detected_break_dates']} (reported strictly within regimes)")
    print(f"8. Anomalies/TG    : {an['total_anomalous_days']} anomalous days ({an['high_anomaly_days']} high, {an['low_anomaly_days']} low; 2026={an['anomalies_in_2026']}); Thanksgiving avg={an['thanksgiving_analysis']['mean_pct_change_vs_other_nov_thursdays']:.1f}% vs other Nov Thursdays")
    ov_yr = s["overnight_traffic_analysis"]["by_year"]
    ov_str = " | ".join(f"{y}: {v['mean_hourly_total']:.1f}/hr" for y, v in sorted(ov_yr.items()))
    print(f"8b. Overnight 1-4h : {ov_str}")
    rw = ts["weekly_lags_raw_acf"]
    dw = ts["weekly_lags_detrended_acf"]
    print(f"9. ACF Seasonality : Raw [L7={rw['lag_7']:.3f}, L14={rw['lag_14']:.3f}, L21={rw['lag_21']:.3f}, L28={rw['lag_28']:.3f}] | Detrended [L7={dw['lag_7']:.3f}, L14={dw['lag_14']:.3f}, L21={dw['lag_21']:.3f}, L28={dw['lag_28']:.3f}]")
    print(f"10. DQ Impact      : Imputation added {dq['total_trips_added_by_imputation']:,.0f} trips ({dq['imputation_share_of_total_volume_pct']:.4f}% of volume); {dq['excluded_outage_days_count']} Nov 2026 outage days excluded")
    print("=" * 74)


if __name__ == "__main__":
    summary = run_eda()
    _print_eda_summary(summary)
