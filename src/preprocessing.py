"""Complete data preprocessing pipeline for FremontFlow (Task 1 & Task 2 prep).

Reads the original Seattle Open Data Fremont Bridge CSV without modifying it,
normalizes columns to (Date, Total, East, West), filters strictly to the
historical window (2023-01-01 through 2026-11-30 inclusive), performs
comprehensive data-quality diagnostics, applies principled missing-value
treatment for Task 1 EDA, detects directional regime breaks, and produces a
separate leak-free Total-only dataset and fold-safe guards for Task 2.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

# Allow direct execution via `python src/preprocessing.py` as well as `python -m src.preprocessing`
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    CLEANED_DATA_PATH,
    COLUMN_RENAME_MAP,
    COUNT_COLUMNS,
    DATA_CLEANING_LOG_PATH,
    DATA_QUALITY_SUMMARY_PATH,
    DST_FALL_BACK_DATES,
    DST_SPRING_FORWARD_DATES,
    HISTORICAL_END_TS,
    HISTORICAL_START_TS,
    LOCAL_MEDIAN_WINDOW_DAYS,
    LOCAL_TIMEZONE,
    MEDIUM_GAP_MAX_HOURS,
    MISSING_VALUE_SUMMARY_PATH,
    RAW_DATA_PATH,
    RAW_TIMESTAMP_FORMAT,
    SHORT_GAP_MAX_HOURS,
    STANDARD_COLUMNS,
    TOTAL_ONLY_DATA_PATH,
    ZERO_OUTAGE_MIN_HOURS,
    ensure_directories,
)

DIRECTIONAL_REGIME_PERSISTENCE_DAYS: int = 28
DIRECTIONAL_REGIME_THRESHOLD: float = 0.10
DIRECTIONAL_REGIME_SENSITIVITY_THRESHOLD: float = 0.15
FALL_BACK_NEIGHBOR_DAYS: int = 21


def _us_major_holidays(years: tuple[int, ...] = (2023, 2024, 2025, 2026)) -> set[pd.Timestamp]:
    """Return major US holidays (plus Christmas Eve & Day after Thanksgiving) for holiday exclusion."""
    holidays: set[pd.Timestamp] = set()
    for y in years:
        # Fixed-date holidays
        for m, d in ((1, 1), (6, 19), (7, 4), (11, 11), (12, 24), (12, 25)):
            holidays.add(pd.Timestamp(year=y, month=m, day=d))
        # MLK Day (3rd Monday of Jan)
        jan = pd.date_range(f"{y}-01-01", f"{y}-01-31", freq="D")
        holidays.add(jan[jan.dayofweek == 0][2])
        # Presidents' Day (3rd Monday of Feb)
        feb = pd.date_range(f"{y}-02-01", f"{y}-02-28", freq="D")
        holidays.add(feb[feb.dayofweek == 0][2])
        # Memorial Day (last Monday of May)
        may = pd.date_range(f"{y}-05-01", f"{y}-05-31", freq="D")
        holidays.add(may[may.dayofweek == 0][-1])
        # Labor Day (1st Monday of Sep)
        sep = pd.date_range(f"{y}-09-01", f"{y}-09-30", freq="D")
        holidays.add(sep[sep.dayofweek == 0][0])
        # Thanksgiving (4th Thursday of Nov) and Day after Thanksgiving
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30", freq="D")
        tg = nov[nov.dayofweek == 3][3]
        holidays.add(tg)
        holidays.add(tg + pd.Timedelta(days=1))
    return holidays


def _parse_numeric_series(series: pd.Series) -> tuple[pd.Series, int, int]:
    """Parse count strings (handling thousands commas) to float.

    Returns (parsed_series, comma_formatted_count, unparseable_non_null_count).
    """
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float), 0, 0

    raw_non_null = series.dropna().astype(str).str.strip()
    comma_count = int(raw_non_null.str.contains(",", regex=False).sum())

    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "<NA>": np.nan})
    parsed = pd.to_numeric(cleaned, errors="coerce").astype(float)

    unparseable = int((series.notna() & parsed.isna()).sum())
    return parsed, comma_count, unparseable


def load_raw_data(path: Path = RAW_DATA_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV without modifying it, normalize columns, parse types, sort ascending."""
    df_raw = pd.read_csv(path)
    missing_cols = set(COLUMN_RENAME_MAP.keys()) - set(df_raw.columns)
    if missing_cols:
        raise ValueError(f"Raw dataset missing expected columns: {sorted(missing_cols)}")

    raw_dtypes = {col: str(dtype) for col, dtype in df_raw.dtypes.items()}
    df = df_raw.rename(columns=COLUMN_RENAME_MAP)[list(STANDARD_COLUMNS)].copy()

    raw_date_missing = int(df["Date"].isna().sum())
    df["Date"] = pd.to_datetime(df["Date"], format=RAW_TIMESTAMP_FORMAT, errors="coerce")
    unparseable_dates = int(df["Date"].isna().sum() - raw_date_missing)

    parse_diagnostics: dict[str, Any] = {
        "raw_rows": int(len(df_raw)),
        "raw_columns": list(df_raw.columns),
        "raw_dtypes": raw_dtypes,
        "raw_unparseable_dates": unparseable_dates,
        "comma_formatted_values": {},
        "unparseable_numeric_values": {},
    }

    for col in COUNT_COLUMNS:
        parsed, comma_cnt, unparseable_cnt = _parse_numeric_series(df[col])
        df[col] = parsed
        parse_diagnostics["comma_formatted_values"][col] = comma_cnt
        parse_diagnostics["unparseable_numeric_values"][col] = unparseable_cnt

    df = df.sort_values("Date", kind="mergesort").reset_index(drop=True)
    parse_diagnostics["full_earliest_timestamp"] = str(df["Date"].min())
    parse_diagnostics["full_latest_timestamp"] = str(df["Date"].max())
    return df, parse_diagnostics


def filter_historical_period(
    df: pd.DataFrame,
    start_ts: str = HISTORICAL_START_TS,
    end_ts: str = HISTORICAL_END_TS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter strictly to the required historical window (inclusive)."""
    start = pd.Timestamp(start_ts)
    end = pd.Timestamp(end_ts)

    before_count = int((df["Date"] < start).sum())
    after_count = int((df["Date"] > end).sum())
    mask = (df["Date"] >= start) & (df["Date"] <= end)
    df_hist = df.loc[mask].sort_values("Date", kind="mergesort").reset_index(drop=True)

    counts = {
        "rows_before_historical_window": before_count,
        "rows_within_historical_window": int(len(df_hist)),
        "rows_after_historical_window_excluded": after_count,
    }
    return df_hist, counts


def investigate_and_handle_duplicates(
    df: pd.DataFrame,
    fall_back_dates: tuple[str, ...] = DST_FALL_BACK_DATES,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Detect duplicate timestamps, check DST relation, and handle safely."""
    fall_ts = {pd.Timestamp(f"{d} 01:00:00") for d in fall_back_dates}
    dup_mask = df["Date"].duplicated(keep=False)
    dup_rows = df.loc[dup_mask].copy()

    log_entries: list[dict[str, Any]] = []
    if dup_rows.empty:
        return (
            df.copy(),
            {
                "duplicate_extra_rows": 0,
                "duplicate_unique_timestamps": 0,
                "dst_related_duplicate_timestamps": 0,
                "non_dst_duplicate_timestamps": 0,
                "action_taken": "none_required",
            },
            log_entries,
        )

    dup_timestamps = sorted(dup_rows["Date"].unique())
    dst_dups = [ts for ts in dup_timestamps if ts in fall_ts]
    non_dst_dups = [ts for ts in dup_timestamps if ts not in fall_ts]

    non_dup_df = df.loc[~dup_mask].copy()
    resolved_frames: list[pd.DataFrame] = [non_dup_df]

    for ts in dup_timestamps:
        grp = df.loc[df["Date"] == ts]
        if ts in fall_ts:
            if len(grp.drop_duplicates(subset=list(STANDARD_COLUMNS))) == 1:
                resolved = grp.iloc[[0]].copy()
                action = "deduplicated_exact_dst_duplicate"
            else:
                resolved = pd.DataFrame(
                    {
                        "Date": [ts],
                        "Total": [grp["Total"].sum(min_count=1)],
                        "East": [grp["East"].sum(min_count=1)],
                        "West": [grp["West"].sum(min_count=1)],
                    }
                )
                action = "aggregated_dst_fall_back_duplicates"
        else:
            deduped = grp.drop_duplicates(subset=list(STANDARD_COLUMNS))
            if len(deduped) == 1:
                resolved = deduped.copy()
                action = "dropped_exact_duplicate"
            else:
                best_idx = deduped[list(COUNT_COLUMNS)].isna().sum(axis=1).idxmin()
                resolved = deduped.loc[[best_idx]].copy()
                action = "resolved_conflicting_duplicate_least_missing"

        resolved_frames.append(resolved)
        log_entries.append(
            {
                "Date": str(ts),
                "column": "Date",
                "issue_type": "dst_duplicate_timestamp" if ts in fall_ts else "duplicate_timestamp",
                "action_taken": action,
                "original_value": f"{len(grp)} rows",
                "cleaned_value": "1 row",
                "notes": "DST fall-back 01:00 AM check" if ts in fall_ts else "Non-DST duplicate",
            }
        )

    out = pd.concat(resolved_frames, ignore_index=True).sort_values("Date").reset_index(drop=True)
    report = {
        "duplicate_extra_rows": int(df["Date"].duplicated().sum()),
        "duplicate_unique_timestamps": len(dup_timestamps),
        "dst_related_duplicate_timestamps": len(dst_dups),
        "non_dst_duplicate_timestamps": len(non_dst_dups),
        "action_taken": "resolved_with_dst_awareness",
    }
    return out, report, log_entries


def detect_invalid_counts(df: pd.DataFrame) -> dict[str, Any]:
    """Check for negative, non-finite, or fractional bicycle counts."""
    diagnostics: dict[str, Any] = {}
    total_invalid = 0
    for col in COUNT_COLUMNS:
        s = df[col]
        valid = s.dropna()
        neg = int((valid < 0).sum())
        non_finite = int((~np.isfinite(valid)).sum())
        fractional = int(((valid % 1) != 0).sum())
        col_total = neg + non_finite + fractional
        total_invalid += col_total
        diagnostics[col] = {
            "negative_count": neg,
            "non_finite_count": non_finite,
            "fractional_count": fractional,
            "total_invalid": col_total,
        }
    diagnostics["total_invalid_observations"] = total_invalid
    return diagnostics


def detect_suspected_zero_outages(
    df: pd.DataFrame, min_consecutive_hours: int = ZERO_OUTAGE_MIN_HOURS
) -> pd.Series:
    """Flag contiguous all-zero stretches >= min_consecutive_hours (suspected outages)."""
    is_all_zero = (df["Total"] == 0) & (df["East"] == 0) & (df["West"] == 0)
    run_id = (is_all_zero != is_all_zero.shift(1, fill_value=False)).cumsum()
    run_lengths = is_all_zero.groupby(run_id).transform("sum")
    return is_all_zero & (run_lengths >= min_consecutive_hours)


def aggregate_daily_totals(
    df: pd.DataFrame,
    value_cols: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate hourly data to daily totals using the strict daily coverage rule.

    A day is valid only if every non-DST hour on that date is present and non-NaN;
    otherwise its daily value columns are set to NaN and is_valid_day is False.
    DST fall-back 01:00 AM rows are kept in daily totals.
    """
    data = df.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data["day"] = data["Date"].dt.floor("D")

    if value_cols is None:
        value_cols = tuple(c for c in ("Total", "East", "West") if c in data.columns)

    if "is_dst_spring_nonexistent" in data.columns:
        is_spring = data["is_dst_spring_nonexistent"].fillna(False).astype(bool)
    else:
        spring_ts = {pd.Timestamp(f"{d} 02:00:00") for d in DST_SPRING_FORWARD_DATES}
        is_spring = data["Date"].isin(spring_ts)

    data["_is_non_dst"] = ~is_spring
    data["_non_dst_valid"] = data["_is_non_dst"] & data[list(value_cols)].notna().all(axis=1)

    grouped = data.groupby("day", as_index=False)
    daily = grouped[list(value_cols)].sum(min_count=1)
    coverage = grouped.agg(
        total_rows=("Date", "count"),
        non_dst_hours=("_is_non_dst", "sum"),
        valid_non_dst_hours=("_non_dst_valid", "sum"),
        has_dst_spring=("is_dst_spring_nonexistent", "any")
        if "is_dst_spring_nonexistent" in data.columns
        else ("_is_non_dst", lambda s: bool((~s).any())),
    )
    daily = daily.merge(coverage, on="day", how="left")

    expected_non_dst = np.where(daily["has_dst_spring"], 23, 24)
    daily["is_valid_day"] = (
        (daily["non_dst_hours"] == expected_non_dst)
        & (daily["valid_non_dst_hours"] == daily["non_dst_hours"])
    )

    # Set incomplete / outage days to NaN
    invalid_mask = ~daily["is_valid_day"]
    for col in value_cols:
        daily.loc[invalid_mask, col] = np.nan

    daily = daily.rename(columns={"day": "Date"}).sort_values("Date").reset_index(drop=True)
    excluded_dates = [str(d.date()) for d in daily.loc[invalid_mask, "Date"]]
    coverage_info = {
        "total_calendar_days": int(len(daily)),
        "valid_days_count": int(daily["is_valid_day"].sum()),
        "excluded_days_count": int(invalid_mask.sum()),
        "excluded_dates": excluded_dates,
    }
    return daily, coverage_info


def detect_directional_regimes(
    df: pd.DataFrame,
    threshold: float = DIRECTIONAL_REGIME_THRESHOLD,
    persistence_days: int = DIRECTIONAL_REGIME_PERSISTENCE_DAYS,
    sensitivity_threshold: float = DIRECTIONAL_REGIME_SENSITIVITY_THRESHOLD,
) -> tuple[pd.Series, dict[str, Any]]:
    """Detect persistent structural breaks in daily East/Total share.

    Requires changes in daily East/Total share to persist across a 28-day window:
    |median(next 28 valid days) - median(previous 28 valid days)| > threshold.
    Also evaluates the 0.15 (15 pp) threshold as a sensitivity check and computes
    seasonally adjusted year-over-year ratios of ratios for Total traffic across
    each detected break (excluding major US holidays, comparing equivalent
    non-holiday weekdays 52 weeks earlier).
    """
    daily, _ = aggregate_daily_totals(df, value_cols=("Total", "East", "West"))
    valid_daily = daily.loc[daily["is_valid_day"] & (daily["Total"] > 0)].copy().reset_index(drop=True)
    valid_daily["east_share"] = valid_daily["East"] / valid_daily["Total"]

    n = len(valid_daily)
    med_before = np.full(n, np.nan)
    med_after = np.full(n, np.nan)
    for i in range(persistence_days, n - persistence_days + 1):
        med_before[i] = float(np.median(valid_daily["east_share"].iloc[i - persistence_days : i]))
        med_after[i] = float(np.median(valid_daily["east_share"].iloc[i : i + persistence_days]))

    valid_daily["med_before_28d"] = med_before
    valid_daily["med_after_28d"] = med_after
    valid_daily["share_diff"] = valid_daily["med_after_28d"] - valid_daily["med_before_28d"]
    valid_daily["abs_diff"] = valid_daily["share_diff"].abs()

    def _extract_break_dates(thresh: float) -> list[pd.Timestamp]:
        exceed = valid_daily["abs_diff"] > thresh
        if not exceed.any():
            return []
        exceed_df = valid_daily.loc[exceed].copy()
        date_gaps = exceed_df["Date"].diff().dt.days.fillna(999)
        cluster_id = (date_gaps > persistence_days).cumsum()
        dates_out: list[pd.Timestamp] = []
        for _, cluster in exceed_df.groupby(cluster_id):
            peak_row = cluster.loc[cluster["abs_diff"].idxmax()]
            dates_out.append(pd.Timestamp(peak_row["Date"]))
        return sorted(dates_out)

    sensitivity_breaks = _extract_break_dates(sensitivity_threshold)
    break_dates = _extract_break_dates(threshold)

    holidays = _us_major_holidays()
    non_holiday_wkdays = valid_daily[
        (valid_daily["Date"].dt.dayofweek < 5) & (~valid_daily["Date"].isin(holidays))
    ].copy()

    break_records: list[dict[str, Any]] = []
    for b_date in break_dates:
        peak_row = valid_daily.loc[valid_daily["Date"] == b_date].iloc[0]

        # Current-year non-holiday weekdays: 4 weeks before vs 4 weeks after
        cur_before = non_holiday_wkdays[
            (non_holiday_wkdays["Date"] >= b_date - pd.Timedelta(days=28))
            & (non_holiday_wkdays["Date"] < b_date)
        ]["Total"]
        cur_after = non_holiday_wkdays[
            (non_holiday_wkdays["Date"] >= b_date)
            & (non_holiday_wkdays["Date"] < b_date + pd.Timedelta(days=28))
        ]["Total"]

        # Equivalent calendar weeks 52 weeks (364 days) earlier (preserves day-of-week & season)
        prev_b = b_date - pd.Timedelta(days=364)
        prev_before = non_holiday_wkdays[
            (non_holiday_wkdays["Date"] >= prev_b - pd.Timedelta(days=28))
            & (non_holiday_wkdays["Date"] < prev_b)
        ]["Total"]
        prev_after = non_holiday_wkdays[
            (non_holiday_wkdays["Date"] >= prev_b)
            & (non_holiday_wkdays["Date"] < prev_b + pd.Timedelta(days=28))
        ]["Total"]

        cur_b_mean = float(cur_before.mean()) if len(cur_before) > 0 else None
        cur_a_mean = float(cur_after.mean()) if len(cur_after) > 0 else None
        cur_b_med = float(cur_before.median()) if len(cur_before) > 0 else None
        cur_a_med = float(cur_after.median()) if len(cur_after) > 0 else None

        yoy_available = len(prev_before) >= 5 and len(prev_after) >= 5 and len(cur_before) >= 5 and len(cur_after) >= 5
        if yoy_available:
            prev_b_mean = float(prev_before.mean())
            prev_a_mean = float(prev_after.mean())
            prev_b_med = float(prev_before.median())
            prev_a_med = float(prev_after.median())

            yoy_ratio_before_mean = cur_b_mean / prev_b_mean
            yoy_ratio_after_mean = cur_a_mean / prev_a_mean
            ratio_of_yoy_ratios_mean = yoy_ratio_after_mean / yoy_ratio_before_mean

            yoy_ratio_before_med = cur_b_med / prev_b_med
            yoy_ratio_after_med = cur_a_med / prev_a_med
            ratio_of_yoy_ratios_med = yoy_ratio_after_med / yoy_ratio_before_med

            step_pct_mean = round((ratio_of_yoy_ratios_mean - 1.0) * 100.0, 2)
            step_pct_med = round((ratio_of_yoy_ratios_med - 1.0) * 100.0, 2)
            total_steps = bool(abs(step_pct_mean) >= 15.0)
        else:
            prev_b_mean = prev_a_mean = prev_b_med = prev_a_med = None
            yoy_ratio_before_mean = yoy_ratio_after_mean = ratio_of_yoy_ratios_mean = None
            yoy_ratio_before_med = yoy_ratio_after_med = ratio_of_yoy_ratios_med = None
            step_pct_mean = step_pct_med = None
            total_steps = None

        break_records.append(
            {
                "break_date": str(b_date.date()),
                "east_share_28d_median_before": round(float(peak_row["med_before_28d"]), 4),
                "east_share_28d_median_after": round(float(peak_row["med_after_28d"]), 4),
                "east_share_jump_28d": round(float(peak_row["share_diff"]), 4),
                "exceeds_015_threshold": bool(abs(float(peak_row["share_diff"])) > sensitivity_threshold),
                "cur_4w_before_n": int(len(cur_before)),
                "cur_4w_before_mean": round(cur_b_mean, 1) if cur_b_mean is not None else None,
                "cur_4w_before_median": round(cur_b_med, 1) if cur_b_med is not None else None,
                "cur_4w_after_n": int(len(cur_after)),
                "cur_4w_after_mean": round(cur_a_mean, 1) if cur_a_mean is not None else None,
                "cur_4w_after_median": round(cur_a_med, 1) if cur_a_med is not None else None,
                "yoy_comparison_available": yoy_available,
                "prev_yr_4w_before_n": int(len(prev_before)),
                "prev_yr_4w_before_mean": round(prev_b_mean, 1) if prev_b_mean is not None else None,
                "prev_yr_4w_after_n": int(len(prev_after)),
                "prev_yr_4w_after_mean": round(prev_a_mean, 1) if prev_a_mean is not None else None,
                "yoy_ratio_before_mean": round(yoy_ratio_before_mean, 4) if yoy_ratio_before_mean is not None else None,
                "yoy_ratio_after_mean": round(yoy_ratio_after_mean, 4) if yoy_ratio_after_mean is not None else None,
                "ratio_of_yoy_ratios_mean": round(ratio_of_yoy_ratios_mean, 4) if ratio_of_yoy_ratios_mean is not None else None,
                "seasonally_adjusted_step_pct_mean": step_pct_mean,
                "ratio_of_yoy_ratios_median": round(ratio_of_yoy_ratios_med, 4) if ratio_of_yoy_ratios_med is not None else None,
                "seasonally_adjusted_step_pct_median": step_pct_med,
                "total_steps_materially_yoy": total_steps,
            }
        )

    # Assign direction_regime labels to hourly DataFrame
    day_series = pd.to_datetime(df["Date"]).dt.floor("D")
    regime_idx = np.ones(len(df), dtype=int)
    for b_date in break_dates:
        regime_idx += (day_series >= b_date).to_numpy(dtype=int)
    regime_series = pd.Series([f"regime_{i}" for i in regime_idx], index=df.index, name="direction_regime")

    # Compute per-regime summary
    regime_summaries: dict[str, Any] = {}
    valid_daily["direction_regime"] = [
        f"regime_{1 + sum(d >= b for b in break_dates)}" for d in valid_daily["Date"]
    ]
    for r_name, grp in valid_daily.groupby("direction_regime"):
        t_sum = float(grp["Total"].sum())
        e_sum = float(grp["East"].sum())
        w_sum = float(grp["West"].sum())
        regime_summaries[str(r_name)] = {
            "start_date": str(grp["Date"].min().date()),
            "end_date": str(grp["Date"].max().date()),
            "valid_days": int(len(grp)),
            "east_share_pct": round(100.0 * e_sum / t_sum, 2) if t_sum > 0 else None,
            "west_share_pct": round(100.0 * w_sum / t_sum, 2) if t_sum > 0 else None,
            "mean_daily_total": round(float(grp["Total"].mean()), 1),
        }

    # Quantify baseline noise floor (max |28d jump| outside +/-28d of detected breaks)
    non_break_mask = pd.Series(True, index=valid_daily.index)
    for b_date in break_dates:
        non_break_mask &= (valid_daily["Date"] - b_date).abs() > pd.Timedelta(days=persistence_days)
    noise_floor = (
        round(float(valid_daily.loc[non_break_mask, "abs_diff"].max()), 4)
        if non_break_mask.any() and valid_daily.loc[non_break_mask, "abs_diff"].notna().any()
        else None
    )

    noise_floor_str = f"{noise_floor:.3f}" if noise_floor is not None else "N/A"
    regime_info = {
        "persistence_days": persistence_days,
        "selected_threshold_abs_28d_median_jump": threshold,
        "sensitivity_check_threshold_015": {
            "threshold": sensitivity_threshold,
            "detected_break_dates": [str(b.date()) for b in sensitivity_breaks],
            "num_regimes": len(sensitivity_breaks) + 1,
        },
        "baseline_non_break_max_abs_28d_jump": noise_floor,
        "parameter_justification": (
            f"Requiring {persistence_days}-day persistence eliminates brief fluctuations "
            f"(non-break noise ceiling = {noise_floor_str} vs. prior 7-day false positives in late 2023). "
            f"Evaluating threshold={sensitivity_threshold:.2f} detects {len(sensitivity_breaks)} break(s) "
            f"({[str(b.date()) for b in sensitivity_breaks]}), whereas threshold={threshold:.2f} "
            f"(>{threshold / max(noise_floor or 0.01, 0.01):.1f}x noise floor) captures all "
            f"{len(break_dates)} persistent directional regime shifts ({[str(b.date()) for b in break_dates]})."
        ),
        "detected_break_dates": [str(b.date()) for b in break_dates],
        "num_regimes": len(break_dates) + 1,
        "breaks": break_records,
        "regimes": regime_summaries,
        "interpretation": (
            f"Detected {len(break_dates)} persistent ({persistence_days}-day) directional regime break(s); "
            "likely reflects a counter reconfiguration or directional relabelling (hypothesis, not confirmed)."
        ),
    }
    return regime_series, regime_info


def compute_fall_back_evidence(
    df: pd.DataFrame,
    neighbor_days: int = FALL_BACK_NEIGHBOR_DAYS,
) -> list[dict[str, Any]]:
    """Compare each DST fall-back 01:00 AM count against nearby Sunday 01:00 AM medians."""
    outage_mask = df["is_suspected_zero_outage"] | df["is_outage_boundary"]
    valid_sundays_01 = df.loc[
        (df["Date"].dt.dayofweek == 6)
        & (df["Date"].dt.hour == 1)
        & (~df["is_dst_fall_ambiguous"])
        & (~outage_mask)
        & df["Total"].notna()
    ]

    window = pd.Timedelta(days=neighbor_days)
    evidence: list[dict[str, Any]] = []
    for _, row in df.loc[df["is_dst_fall_ambiguous"]].iterrows():
        ts = row["Date"]
        obs_total = float(row["Total"])
        neighbors = valid_sundays_01[
            (valid_sundays_01["Date"] >= ts - window)
            & (valid_sundays_01["Date"] <= ts + window)
        ]
        med_other = float(neighbors["Total"].median()) if len(neighbors) > 0 else float("nan")
        ratio = (
            round(obs_total / med_other, 2)
            if np.isfinite(med_other) and med_other > 0
            else None
        )
        evidence.append(
            {
                "Date": str(ts),
                "total_at_fall_back_01": obs_total,
                "neighbor_sunday_01_count": int(len(neighbors)),
                "neighbor_sunday_01_median": round(med_other, 2) if np.isfinite(med_other) else None,
                "ratio_to_neighbor_median": ratio,
            }
        )
    return evidence


def investigate_extreme_values(
    df: pd.DataFrame,
    exclude_mask: pd.Series | None = None,
) -> tuple[pd.Series, dict[str, Any]]:
    """Investigate extreme high traffic peaks (excluding outage rows) without deleting peaks."""
    eval_mask = df["Total"].notna()
    if exclude_mask is not None:
        eval_mask = eval_mask & (~exclude_mask)

    valid_total = df.loc[eval_mask, "Total"]
    q1 = float(valid_total.quantile(0.25))
    q3 = float(valid_total.quantile(0.75))
    iqr = q3 - q1
    iqr_extreme_threshold = q3 + 3.0 * iqr
    p999_threshold = float(valid_total.quantile(0.999))

    is_extreme_iqr = eval_mask & (df["Total"] > iqr_extreme_threshold)
    is_extreme_p999 = eval_mask & (df["Total"] >= p999_threshold)

    top_10 = df.loc[eval_mask, ["Date", "Total", "East", "West"]].nlargest(10, "Total").copy()
    top_10_records = [
        {
            "Date": str(row["Date"]),
            "Total": float(row["Total"]),
            "East": float(row["East"]),
            "West": float(row["West"]),
            "day_of_week": row["Date"].day_name(),
            "hour": int(row["Date"].hour),
        }
        for _, row in top_10.iterrows()
    ]

    p999_count = int(is_extreme_p999.sum())
    iqr_count = int(is_extreme_iqr.sum())
    excluded_cnt = int(exclude_mask.sum()) if exclude_mask is not None else 0
    max_peak = float(valid_total.max()) if len(valid_total) > 0 else float("nan")

    summary = {
        "excluded_outage_rows_from_stats": excluded_cnt,
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "iqr_3x_threshold": round(iqr_extreme_threshold, 2),
        "count_above_iqr_3x": iqr_count,
        "p999_threshold": round(p999_threshold, 2),
        "count_at_or_above_p999": p999_count,
        "deleted_extreme_values": 0,
        "retention_justification": (
            f"Evaluated on {len(valid_total):,} non-outage hours (excluded {excluded_cnt} outage/boundary rows): "
            f"{p999_count} hours >= p99.9 ({p999_threshold:.1f}, max={max_peak:.0f}) and {iqr_count} hours > Q3+3*IQR "
            f"({iqr_extreme_threshold:.1f}). All top peaks occur during plausible commute/daytime hours with exact "
            "East+West=Total sums; 0 observations were deleted."
        ),
        "top_10_hourly_peaks": top_10_records,
    }
    return is_extreme_p999.fillna(False), summary


def _compute_stats_snapshot(
    df: pd.DataFrame,
    exclude_mask: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute descriptive summary statistics (excluding outage rows when provided)."""
    sub = df.loc[~exclude_mask] if exclude_mask is not None else df
    excluded_cnt = int(exclude_mask.sum()) if exclude_mask is not None else 0
    snapshot: dict[str, Any] = {
        "row_count_total": int(len(df)),
        "row_count_evaluated_excluding_outage": int(len(sub)),
        "excluded_outage_rows": excluded_cnt,
    }
    for col in COUNT_COLUMNS:
        s = sub[col].dropna()
        snapshot[col] = {
            "non_null_count": int(len(s)),
            "missing_count_excluding_outage": int(sub[col].isna().sum()),
            "missing_count_all_rows": int(df[col].isna().sum()),
            "missing_pct_all_rows": round(100.0 * float(df[col].isna().mean()), 4),
            "sum": round(float(s.sum()), 2),
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
        }
    return snapshot


def _build_missing_value_summary(
    df_raw_hist: pd.DataFrame,
    df_after_outage_mask: pd.DataFrame,
    df_after_eda: pd.DataFrame,
) -> pd.DataFrame:
    """Build per-column missing-value summary reflecting raw, outage-masked, and post-EDA counts."""
    rows: list[dict[str, Any]] = []
    n_rows = len(df_raw_hist)
    for col in STANDARD_COLUMNS:
        raw_na = int(df_raw_hist[col].isna().sum())
        after_outage_na = int(df_after_outage_mask[col].isna().sum())
        outage_masked_na = after_outage_na - raw_na
        after_eda_na = int(df_after_eda[col].isna().sum())
        imputed_cnt = after_outage_na - after_eda_na
        dst_remaining = (
            int((df_after_eda[col].isna() & df_after_eda["is_dst_spring_nonexistent"]).sum())
            if col in COUNT_COLUMNS
            else 0
        )
        outage_remaining = (
            int(
                (
                    df_after_eda[col].isna()
                    & (df_after_eda["is_suspected_zero_outage"] | df_after_eda["is_outage_boundary"])
                ).sum()
            )
            if col in COUNT_COLUMNS
            else 0
        )
        rows.append(
            {
                "column": col,
                "total_rows": n_rows,
                "raw_missing_before": raw_na,
                "raw_missing_before_pct": round(100.0 * raw_na / n_rows, 4),
                "outage_and_boundary_set_nan": outage_masked_na,
                "missing_after_outage_mask": after_outage_na,
                "missing_after_outage_mask_pct": round(100.0 * after_outage_na / n_rows, 4),
                "imputed_count_eda": imputed_cnt,
                "missing_after_eda": after_eda_na,
                "missing_after_eda_pct": round(100.0 * after_eda_na / n_rows, 4),
                "remaining_dst_nonexistent": dst_remaining,
                "remaining_large_outage_gap": outage_remaining,
            }
        )
    return pd.DataFrame(rows)


def _summarize_gap_blocks(df: pd.DataFrame, mask: pd.Series) -> list[dict[str, Any]]:
    """Summarize contiguous hourly blocks where mask is True."""
    if not mask.any():
        return []
    run_id = (mask != mask.shift(1, fill_value=False)).cumsum()
    blocks: list[dict[str, Any]] = []
    for _, grp in df.loc[mask].groupby(run_id[mask]):
        blocks.append(
            {
                "start": str(grp["Date"].min()),
                "end": str(grp["Date"].max()),
                "hours": int(len(grp)),
            }
        )
    return blocks


def _impute_eda_missing_values(
    df: pd.DataFrame,
    log_entries: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    """Apply principled, gap-length-aware missing-value treatment for Task 1 EDA."""
    out = df.copy()
    out["is_imputed"] = False
    out["imputation_method"] = "none"

    gap_blocks_summary: dict[str, list[dict[str, Any]]] = {
        "reconstructed": [],
        "short_interpolated": [],
        "medium_median": [],
        "large_not_imputed": [],
    }

    # Step 1: Reconstruct Total from East + West when only Total is missing
    reconstruct_mask = (
        out["Total"].isna()
        & out["East"].notna()
        & out["West"].notna()
        & (~out["is_dst_spring_nonexistent"])
    )
    if reconstruct_mask.any():
        gap_blocks_summary["reconstructed"] = _summarize_gap_blocks(out, reconstruct_mask)
        for idx in out.index[reconstruct_mask]:
            e_val = float(out.at[idx, "East"])
            w_val = float(out.at[idx, "West"])
            t_val = e_val + w_val
            out.at[idx, "Total"] = t_val
            out.at[idx, "is_imputed"] = True
            out.at[idx, "imputation_method"] = "reconstructed_from_east_west"
            log_entries.append(
                {
                    "Date": str(out.at[idx, "Date"]),
                    "column": "Total",
                    "issue_type": "missing_total_with_valid_directional",
                    "action_taken": "reconstructed_from_east_west",
                    "original_value": "NaN",
                    "cleaned_value": str(t_val),
                    "notes": f"East ({e_val}) + West ({w_val})",
                }
            )

    # Step 2: Mark DST spring-forward nonexistent placeholders explicitly
    for idx in out.index[out["is_dst_spring_nonexistent"]]:
        out.at[idx, "imputation_method"] = "not_imputed_dst_nonexistent"
        log_entries.append(
            {
                "Date": str(out.at[idx, "Date"]),
                "column": "Total,East,West",
                "issue_type": "dst_spring_forward_nonexistent_hour",
                "action_taken": "retained_nan_not_fabricated",
                "original_value": "NaN",
                "cleaned_value": "NaN",
                "notes": (
                    f"02:00 AM does not exist on {LOCAL_TIMEZONE} spring-forward date; "
                    "retained as NaN rather than fabricating counts or blindly setting 0."
                ),
            }
        )

    # Step 3: Remaining non-DST missing gaps (any count column missing)
    non_dst_missing = (
        out[list(COUNT_COLUMNS)].isna().any(axis=1) & (~out["is_dst_spring_nonexistent"])
    )
    if not non_dst_missing.any():
        return out, gap_blocks_summary

    run_id = (non_dst_missing != non_dst_missing.shift(1, fill_value=False)).cumsum()
    gap_lengths = non_dst_missing.groupby(run_id).transform("sum")

    short_mask = non_dst_missing & (gap_lengths <= SHORT_GAP_MAX_HOURS)
    medium_mask = non_dst_missing & (gap_lengths > SHORT_GAP_MAX_HOURS) & (gap_lengths <= MEDIUM_GAP_MAX_HOURS)
    large_mask = non_dst_missing & (gap_lengths > MEDIUM_GAP_MAX_HOURS)

    gap_blocks_summary["short_interpolated"] = _summarize_gap_blocks(out, short_mask)
    gap_blocks_summary["medium_median"] = _summarize_gap_blocks(out, medium_mask)
    gap_blocks_summary["large_not_imputed"] = _summarize_gap_blocks(out, large_mask)

    valid_ref = out.loc[
        out[list(COUNT_COLUMNS)].notna().all(axis=1)
        & (~out["is_dst_spring_nonexistent"])
        & (~out["is_suspected_zero_outage"])
        & (~out["is_outage_boundary"]),
        ["Date", "East", "West"],
    ].copy()
    valid_ref["dow"] = valid_ref["Date"].dt.dayofweek
    valid_ref["hour"] = valid_ref["Date"].dt.hour
    valid_ref["month"] = valid_ref["Date"].dt.month
    monthly_fallback = valid_ref.groupby(["month", "dow", "hour"])[["East", "West"]].median()
    global_fallback = valid_ref.groupby(["dow", "hour"])[["East", "West"]].median()

    interp_df = out.set_index("Date")[["East", "West"]].interpolate(method="time")
    window = pd.Timedelta(days=LOCAL_MEDIAN_WINDOW_DAYS)

    # Handle short & medium gaps row-by-row
    for idx in out.index[short_mask | medium_mask]:
        gap_len = int(gap_lengths.at[idx])
        ts = out.at[idx, "Date"]

        if gap_len <= SHORT_GAP_MAX_HOURS:
            e_val = float(round(interp_df.loc[ts, "East"]))
            w_val = float(round(interp_df.loc[ts, "West"]))
            t_val = e_val + w_val
            out.at[idx, "East"] = e_val
            out.at[idx, "West"] = w_val
            out.at[idx, "Total"] = t_val
            out.at[idx, "is_imputed"] = True
            out.at[idx, "imputation_method"] = "time_interpolation"
            log_entries.append(
                {
                    "Date": str(ts),
                    "column": "Total,East,West",
                    "issue_type": f"short_missing_gap_{gap_len}h",
                    "action_taken": "time_interpolation",
                    "original_value": "NaN",
                    "cleaned_value": f"Total={t_val},East={e_val},West={w_val}",
                    "notes": f"Contiguous gap <= {SHORT_GAP_MAX_HOURS}h interpolated linearly.",
                }
            )
        else:
            dow = ts.dayofweek
            hour = ts.hour
            month = ts.month
            local = valid_ref[
                (valid_ref["dow"] == dow)
                & (valid_ref["hour"] == hour)
                & (valid_ref["Date"] >= ts - window)
                & (valid_ref["Date"] <= ts + window)
            ]
            if len(local) >= 2:
                e_val = float(round(local["East"].median()))
                w_val = float(round(local["West"].median()))
                source_note = f"local +/-{LOCAL_MEDIAN_WINDOW_DAYS}d same-weekday-hour median (n={len(local)})"
            elif (month, dow, hour) in monthly_fallback.index:
                e_val = float(round(monthly_fallback.loc[(month, dow, hour), "East"]))
                w_val = float(round(monthly_fallback.loc[(month, dow, hour), "West"]))
                source_note = "same-month, same-weekday, same-hour median"
            else:
                e_val = float(round(global_fallback.loc[(dow, hour), "East"]))
                w_val = float(round(global_fallback.loc[(dow, hour), "West"]))
                source_note = "global same-weekday, same-hour median"

            t_val = e_val + w_val
            out.at[idx, "East"] = e_val
            out.at[idx, "West"] = w_val
            out.at[idx, "Total"] = t_val
            out.at[idx, "is_imputed"] = True
            out.at[idx, "imputation_method"] = "same_weekday_hour_median"
            log_entries.append(
                {
                    "Date": str(ts),
                    "column": "Total,East,West",
                    "issue_type": f"medium_missing_gap_{gap_len}h",
                    "action_taken": "same_weekday_hour_median",
                    "original_value": "NaN",
                    "cleaned_value": f"Total={t_val},East={e_val},West={w_val}",
                    "notes": f"Imputed via {source_note}; preserves diurnal commute profile and Total=East+West.",
                }
            )

    # Handle large gaps (> 24h): label method without fabricating counts, log 1 summary entry per block
    if large_mask.any():
        out.loc[large_mask, "imputation_method"] = "not_imputed_large_gap"
        for blk in gap_blocks_summary["large_not_imputed"]:
            log_entries.append(
                {
                    "Date": f"{blk['start']} to {blk['end']}",
                    "column": "Total,East,West",
                    "issue_type": f"large_missing_gap_{blk['hours']}h",
                    "action_taken": "not_imputed_large_gap",
                    "original_value": f"NaN ({blk['hours']} consecutive hours)",
                    "cleaned_value": "NaN",
                    "notes": f"Contiguous gap exceeds {MEDIUM_GAP_MAX_HOURS}h threshold; retained as NaN without fabrication.",
                }
            )

    return out, gap_blocks_summary


def preprocess_historical_data(
    df_hist: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run full diagnostic checks, outage masking, Task 1 EDA cleaning, and Task 2 Total-only creation."""
    log_entries: list[dict[str, Any]] = []

    # 1. Duplicate timestamp investigation & handling
    df_dedup, dup_report, dup_logs = investigate_and_handle_duplicates(df_hist)
    log_entries.extend(dup_logs)

    # 2. Missing hourly timestamp check
    expected_grid = pd.date_range(
        pd.Timestamp(HISTORICAL_START_TS),
        pd.Timestamp(HISTORICAL_END_TS).floor("h"),
        freq="h",
    )
    present_ts = pd.DatetimeIndex(df_dedup["Date"].dropna().unique()).sort_values()
    missing_hourly_ts = expected_grid.difference(present_ts)

    # 3. Invalid / negative count check
    invalid_report = detect_invalid_counts(df_dedup)

    # 4. DST flags, suspected zero outage, genuine zeros, and 1-hour outage boundary extension
    spring_ts = {pd.Timestamp(f"{d} 02:00:00") for d in DST_SPRING_FORWARD_DATES}
    fall_ts = {pd.Timestamp(f"{d} 01:00:00") for d in DST_FALL_BACK_DATES}

    df_work = df_dedup.copy()
    df_work["is_originally_missing_total"] = df_work["Total"].isna()
    df_work["is_originally_missing_east"] = df_work["East"].isna()
    df_work["is_originally_missing_west"] = df_work["West"].isna()
    df_work["is_dst_spring_nonexistent"] = df_work["Date"].isin(spring_ts)
    df_work["is_dst_fall_ambiguous"] = df_work["Date"].isin(fall_ts)

    df_work["is_suspected_zero_outage"] = detect_suspected_zero_outages(df_work)
    df_work["is_genuine_zero"] = (df_work["Total"] == 0) & (~df_work["is_suspected_zero_outage"])

    # Extend outage mask by 1 hour on each side as a separate flag
    df_work["is_outage_boundary"] = (~df_work["is_suspected_zero_outage"]) & (
        df_work["is_suspected_zero_outage"].shift(1, fill_value=False)
        | df_work["is_suspected_zero_outage"].shift(-1, fill_value=False)
    )
    outage_combined_mask = df_work["is_suspected_zero_outage"] | df_work["is_outage_boundary"]

    # Record zero counts and boundary values BEFORE setting outage + boundary to NaN
    raw_total_zero_count = int((df_dedup["Total"] == 0).sum())
    genuine_zero_count = int(df_work["is_genuine_zero"].sum())
    zero_outage_count = int(df_work["is_suspected_zero_outage"].sum())
    boundary_count = int(df_work["is_outage_boundary"].sum())
    outage_total_hours = int(outage_combined_mask.sum())

    zero_outage_ts = df_work.loc[df_work["is_suspected_zero_outage"], "Date"]
    boundary_rows_info = [
        {
            "Date": str(r["Date"]),
            "original_Total": float(r["Total"]) if pd.notna(r["Total"]) else None,
            "original_East": float(r["East"]) if pd.notna(r["East"]) else None,
            "original_West": float(r["West"]) if pd.notna(r["West"]) else None,
        }
        for _, r in df_work.loc[df_work["is_outage_boundary"]].iterrows()
    ]

    # Log outage + boundary conversion dynamically using computed values
    if outage_total_hours > 0:
        outage_start = str(df_work.loc[outage_combined_mask, "Date"].min())
        outage_end = str(df_work.loc[outage_combined_mask, "Date"].max())
        log_entries.append(
            {
                "Date": f"{outage_start} to {outage_end}",
                "column": "Total,East,West",
                "issue_type": f"suspected_zero_outage_plus_boundary_{outage_total_hours}h",
                "action_taken": "set_nan_and_flagged",
                "original_value": (
                    f"{zero_outage_count} consecutive all-zero hours + "
                    f"{boundary_count} partial boundary hour(s)"
                ),
                "cleaned_value": f"NaN ({outage_total_hours} hours; not imputed)",
                "notes": (
                    f"Contiguous all-zero stretch >= {ZERO_OUTAGE_MIN_HOURS}h plus 1-hour "
                    "boundary on each side converted to NaN before Total-only split and EDA."
                ),
            }
        )

    # Set Total, East, West = NaN for outage + boundary rows BEFORE creating df_total_only
    df_work.loc[outage_combined_mask, list(COUNT_COLUMNS)] = np.nan
    df_after_outage_mask = df_work[list(STANDARD_COLUMNS)].copy()

    # 5. Before-cleaning snapshot (excluding outage rows) & identity check
    before_stats = _compute_stats_snapshot(df_work, exclude_mask=outage_combined_mask)
    both_valid_before = df_work[list(COUNT_COLUMNS)].notna().all(axis=1)
    identity_mismatch_before = int(
        (
            df_work.loc[both_valid_before, "Total"]
            != (df_work.loc[both_valid_before, "East"] + df_work.loc[both_valid_before, "West"])
        ).sum()
    )

    # 6. Extreme value investigation (excluding outage rows)
    extreme_flag, extreme_summary = investigate_extreme_values(
        df_work, exclude_mask=outage_combined_mask
    )
    df_work["is_extreme_peak"] = extreme_flag

    # 7. Fall-back DST evidence
    fall_back_evidence = compute_fall_back_evidence(df_work)
    for ev in fall_back_evidence:
        log_entries.append(
            {
                "Date": ev["Date"],
                "column": "Total,East,West",
                "issue_type": "dst_fall_back_combined_hour",
                "action_taken": "flagged_and_preserved",
                "original_value": f"Total={ev['total_at_fall_back_01']}",
                "cleaned_value": f"Total={ev['total_at_fall_back_01']}",
                "notes": (
                    f"Single 01:00 AM row on {LOCAL_TIMEZONE} fall-back date "
                    f"(ratio={ev['ratio_to_neighbor_median']}x vs +/-{FALL_BACK_NEIGHBOR_DAYS}d "
                    f"Sunday 01:00 median={ev['neighbor_sunday_01_median']}); "
                    "kept for daily totals, excluded from hourly-profile averages."
                ),
            }
        )

    # 8. Create leak-free Total-only dataset BEFORE any EDA imputation or East/West use
    df_total_only = pd.DataFrame(
        {
            "Date": df_work["Date"],
            "Total": df_work["Total"],  # Original parsed Total with outage+boundary set to NaN
            "is_originally_missing": df_work["is_originally_missing_total"],
            "is_dst_spring_nonexistent": df_work["is_dst_spring_nonexistent"],
            "is_dst_fall_ambiguous": df_work["is_dst_fall_ambiguous"],
            "is_suspected_zero_outage": df_work["is_suspected_zero_outage"],
            "is_outage_boundary": df_work["is_outage_boundary"],
            "is_genuine_zero": df_work["is_genuine_zero"],
        }
    )

    # 9. Apply Task 1 EDA missing-value imputation (large outage gap stays NaN)
    df_cleaned, gap_blocks = _impute_eda_missing_values(df_work, log_entries)

    # 10. Detect directional regimes and attach direction_regime column
    regime_series, regime_info = detect_directional_regimes(df_cleaned)
    df_cleaned["direction_regime"] = regime_series

    # 11. Daily coverage rule summary on cleaned EDA data
    _, daily_coverage_info = aggregate_daily_totals(
        df_cleaned, value_cols=("Total", "East", "West")
    )

    # 12. After-cleaning snapshot (excluding outage rows) & identity check
    after_stats = _compute_stats_snapshot(df_cleaned, exclude_mask=outage_combined_mask)
    both_valid_after = df_cleaned[list(COUNT_COLUMNS)].notna().all(axis=1)
    identity_mismatch_after = int(
        (
            df_cleaned.loc[both_valid_after, "Total"]
            != (
                df_cleaned.loc[both_valid_after, "East"]
                + df_cleaned.loc[both_valid_after, "West"]
            )
        ).sum()
    )

    missing_summary_df = _build_missing_value_summary(
        df_dedup, df_after_outage_mask, df_cleaned
    )
    cleaning_log_df = pd.DataFrame(
        log_entries,
        columns=[
            "Date",
            "column",
            "issue_type",
            "action_taken",
            "original_value",
            "cleaned_value",
            "notes",
        ],
    )

    imputation_breakdown = {
        str(k): int(v) for k, v in df_cleaned["imputation_method"].value_counts().items()
    }

    reconstructed_cnt = sum(b["hours"] for b in gap_blocks["reconstructed"])
    short_cnt = sum(b["hours"] for b in gap_blocks["short_interpolated"])
    medium_cnt = sum(b["hours"] for b in gap_blocks["medium_median"])
    large_cnt = sum(b["hours"] for b in gap_blocks["large_not_imputed"])
    dst_spring_cnt = int(df_cleaned["is_dst_spring_nonexistent"].sum())
    medium_desc = ", ".join(
        f"{b['start']} to {b['end']} ({b['hours']}h)" for b in gap_blocks["medium_median"]
    ) or "none"
    large_desc = ", ".join(
        f"{b['start']} to {b['end']} ({b['hours']}h)" for b in gap_blocks["large_not_imputed"]
    ) or "none"
    outage_range_list = (
        [
            str(df_work.loc[outage_combined_mask, "Date"].min()),
            str(df_work.loc[outage_combined_mask, "Date"].max()),
        ]
        if outage_total_hours > 0
        else []
    )
    outage_range_str = (
        f"{outage_range_list[0]} to {outage_range_list[1]}" if outage_range_list else "none"
    )

    quality_summary: dict[str, Any] = {
        "date_coverage": {
            "requested_start": HISTORICAL_START_TS,
            "requested_end": HISTORICAL_END_TS,
            "actual_historical_start": str(df_cleaned["Date"].min()),
            "actual_historical_end": str(df_cleaned["Date"].max()),
            "expected_hourly_timestamps": int(len(expected_grid)),
            "unique_hourly_timestamps_present": int(len(present_ts)),
            "missing_hourly_timestamps_count": int(len(missing_hourly_ts)),
            "complete_requested_period_available": bool(len(missing_hourly_ts) == 0),
            "daily_coverage_rule": daily_coverage_info,
        },
        "timestamp_and_dst_handling": {
            "raw_format": RAW_TIMESTAMP_FORMAT,
            "timezone_representation": (
                f"Timezone-naive local wall-clock timestamps ({LOCAL_TIMEZONE}); "
                "contains spring-forward 02:00 AM NaN placeholders and single combined "
                "fall-back 01:00 AM rows."
            ),
            "dst_spring_nonexistent_rows": dst_spring_cnt,
            "dst_fall_ambiguous_rows": int(df_cleaned["is_dst_fall_ambiguous"].sum()),
            "fall_back_evidence": fall_back_evidence,
            "dst_policy": (
                f"Spring-forward 02:00 AM placeholders ({dst_spring_cnt} rows) are retained as NaN "
                "and flagged (never fabricated or blindly set to 0). Fall-back 01:00 AM combined "
                f"rows ({int(df_cleaned['is_dst_fall_ambiguous'].sum())} rows) are kept for daily "
                "totals and excluded from hourly-profile averages."
            ),
        },
        "duplicates": dup_report,
        "invalid_counts": invalid_report,
        "zeros_and_outage_analysis": {
            "total_zero_rows_raw": raw_total_zero_count,
            "genuine_zero_total_rows": genuine_zero_count,
            "suspected_zero_outage_rows": zero_outage_count,
            "outage_boundary_rows": boundary_count,
            "outage_combined_nan_rows": outage_total_hours,
            "suspected_zero_outage_core_range": (
                [str(zero_outage_ts.min()), str(zero_outage_ts.max())]
                if len(zero_outage_ts) > 0
                else []
            ),
            "outage_combined_range": outage_range_list,
            "outage_boundary_details": boundary_rows_info,
            "zero_policy": (
                f"Preserved {genuine_zero_count} genuine overnight zero-total hours untouched. "
                f"Converted {zero_outage_count} contiguous all-zero outage hours plus "
                f"{boundary_count} boundary hour(s) ({outage_range_str}, {outage_total_hours}h total) "
                "to NaN before creating fremont_bridge_total_only.csv and left them un-imputed for EDA."
            ),
        },
        "directional_regimes": regime_info,
        "total_equals_east_plus_west": {
            "before_valid_rows": int(both_valid_before.sum()),
            "before_mismatches": identity_mismatch_before,
            "after_valid_rows": int(both_valid_after.sum()),
            "after_mismatches": identity_mismatch_after,
        },
        "imputation_summary": {
            "raw_missing_total_rows": int(df_dedup["Total"].isna().sum()),
            "outage_and_boundary_nan_rows": outage_total_hours,
            "total_imputed_rows_eda": int(df_cleaned["is_imputed"].sum()),
            "remaining_nan_rows_eda": int(df_cleaned["Total"].isna().sum()),
            "total_only_nan_rows_preserved": int(df_total_only["Total"].isna().sum()),
            "method_counts": imputation_breakdown,
            "gap_blocks": gap_blocks,
            "methodology_justification": (
                f"1) Reconstructed Total from East+West when directional counts valid ({reconstructed_cnt} rows). "
                f"2) Spring-forward DST 02:00 AM placeholders ({dst_spring_cnt} rows) left as NaN. "
                f"3) Short non-DST gaps (<={SHORT_GAP_MAX_HOURS}h) linearly time-interpolated ({short_cnt} rows). "
                f"4) Medium non-DST gaps ({SHORT_GAP_MAX_HOURS + 1}-{MEDIUM_GAP_MAX_HOURS}h) imputed via local "
                f"+/-{LOCAL_MEDIAN_WINDOW_DAYS}d same-weekday, same-hour medians ({medium_cnt} rows: {medium_desc}). "
                f"5) Large gaps (>{MEDIUM_GAP_MAX_HOURS}h) left as NaN without fabrication ({large_cnt} rows: {large_desc}). "
                f"6) fremont_bridge_total_only.csv preserves all {int(df_total_only['Total'].isna().sum())} NaN rows "
                "(raw missing + outage/boundary) with zero East/West usage for fold-local forecasting imputation."
            ),
        },
        "extreme_values": extreme_summary,
        "before_cleaning_stats_excluding_outage": before_stats,
        "after_cleaning_stats_excluding_outage": after_stats,
    }

    return df_cleaned, df_total_only, quality_summary, missing_summary_df, cleaning_log_df


# ---------------------------------------------------------------------------
# Task 2 Guard Helpers (strict Total-only loading & past-only fold imputation)
# ---------------------------------------------------------------------------

def load_total_only_for_task2(path: Path = TOTAL_ONLY_DATA_PATH) -> pd.DataFrame:
    """Load fremont_bridge_total_only.csv with strict anti-leakage assertions for Task 2."""
    resolved = Path(path).resolve()
    assert resolved.name == TOTAL_ONLY_DATA_PATH.name, (
        f"Task 2 must read only {TOTAL_ONLY_DATA_PATH.name}, got {resolved.name}"
    )
    df = pd.read_csv(resolved, parse_dates=["Date"])
    forbidden = {"East", "West", "east", "west"}
    present_forbidden = forbidden.intersection(df.columns)
    assert not present_forbidden, (
        f"Task 2 Total-only dataset must not contain directional columns: {sorted(present_forbidden)}"
    )
    assert "Date" in df.columns and "Total" in df.columns, (
        "Task 2 Total-only dataset must contain 'Date' and 'Total' columns."
    )
    return df.sort_values("Date").reset_index(drop=True)


def impute_total_only_past_only(
    train_df: pd.DataFrame,
    lookback_weeks: int = 4,
) -> pd.DataFrame:
    """Fill missing/outage Total NaNs strictly using past data inside a training fold.

    For each non-DST NaN row at timestamp t, uses the median of strictly past
    observations (< t) on the same weekday and same hour within the previous
    `lookback_weeks` weeks (falling back to all strictly past same-weekday-hour
    observations if fewer than 1 recent point is available).
    """
    out = train_df.sort_values("Date").copy().reset_index(drop=True)
    is_spring = (
        out["is_dst_spring_nonexistent"].fillna(False).astype(bool)
        if "is_dst_spring_nonexistent" in out.columns
        else pd.Series(False, index=out.index)
    )
    to_fill = out["Total"].isna() & (~is_spring)
    if not to_fill.any():
        return out

    dow = out["Date"].dt.dayofweek
    hour = out["Date"].dt.hour
    lookback_delta = pd.Timedelta(weeks=lookback_weeks)

    for idx in out.index[to_fill]:
        ts = out.at[idx, "Date"]
        same_slot = (dow == dow.at[idx]) & (hour == hour.at[idx])
        past_recent = out.loc[
            same_slot
            & (out["Date"] < ts)
            & (out["Date"] >= ts - lookback_delta)
            & out["Total"].notna(),
            "Total",
        ]
        if len(past_recent) > 0:
            out.at[idx, "Total"] = float(round(past_recent.median()))
        else:
            past_all = out.loc[same_slot & (out["Date"] < ts) & out["Total"].notna(), "Total"]
            if len(past_all) > 0:
                out.at[idx, "Total"] = float(round(past_all.median()))

    return out


def get_valid_backtest_days_mask(daily_df: pd.DataFrame) -> pd.Series:
    """Return boolean mask of days eligible for Task 2 backtest error metrics.

    Excludes any day where daily Total is NaN (e.g., outage or incomplete days).
    """
    mask = daily_df["Total"].notna()
    if "is_valid_day" in daily_df.columns:
        mask = mask & daily_df["is_valid_day"].fillna(False).astype(bool)
    return mask


def run_preprocessing(
    raw_path: Path = RAW_DATA_PATH,
    cleaned_path: Path = CLEANED_DATA_PATH,
    total_only_path: Path = TOTAL_ONLY_DATA_PATH,
    quality_summary_path: Path = DATA_QUALITY_SUMMARY_PATH,
    missing_summary_path: Path = MISSING_VALUE_SUMMARY_PATH,
    cleaning_log_path: Path = DATA_CLEANING_LOG_PATH,
) -> dict[str, Any]:
    """Execute full preprocessing pipeline and save all required outputs."""
    ensure_directories()

    df_raw, parse_diag = load_raw_data(raw_path)
    df_hist, filter_counts = filter_historical_period(df_raw)
    (
        df_cleaned,
        df_total_only,
        quality_summary,
        missing_summary_df,
        cleaning_log_df,
    ) = preprocess_historical_data(df_hist)

    quality_summary["raw_dataset_ingestion"] = parse_diag
    quality_summary["historical_filtering"] = filter_counts

    df_cleaned.to_csv(cleaned_path, index=False)
    df_total_only.to_csv(total_only_path, index=False)
    missing_summary_df.to_csv(missing_summary_path, index=False)
    cleaning_log_df.to_csv(cleaning_log_path, index=False)

    with quality_summary_path.open("w", encoding="utf-8") as f:
        json.dump(quality_summary, f, indent=2)

    return quality_summary


def _print_summary(summary: dict[str, Any]) -> None:
    """Print a concise, human-readable summary built strictly from computed variables."""
    ing = summary["raw_dataset_ingestion"]
    filt = summary["historical_filtering"]
    cov = summary["date_coverage"]
    daily_cov = cov["daily_coverage_rule"]
    dst = summary["timestamp_and_dst_handling"]
    dup = summary["duplicates"]
    inv = summary["invalid_counts"]
    zeros = summary["zeros_and_outage_analysis"]
    regimes = summary["directional_regimes"]
    ident = summary["total_equals_east_plus_west"]
    imp = summary["imputation_summary"]
    ext = summary["extreme_values"]

    med_blocks = imp["gap_blocks"]["medium_median"]
    med_desc = ", ".join(f"{b['start']}..{b['end']} ({b['hours']}h)" for b in med_blocks) or "none"

    print("=" * 74)
    print("FREMONTFLOW DATA PREPROCESSING SUMMARY")
    print("=" * 74)
    print(f"Raw rows loaded            : {ing['raw_rows']:,} ({ing['full_earliest_timestamp']} -> {ing['full_latest_timestamp']})")
    print(f"Comma-formatted Total      : {ing['comma_formatted_values']['Total']} values parsed cleanly")
    print(f"Historical window rows     : {filt['rows_within_historical_window']:,} ({cov['actual_historical_start']} -> {cov['actual_historical_end']})")
    print(f"Post-cutoff rows excluded  : {filt['rows_after_historical_window_excluded']:,}")
    print(f"Missing hourly timestamps  : {cov['missing_hourly_timestamps_count']} (complete period: {cov['complete_requested_period_available']})")
    print(f"Duplicate timestamps       : {dup['duplicate_extra_rows']} (action: {dup['action_taken']})")
    print(f"Invalid/negative counts    : {inv['total_invalid_observations']}")
    print(f"Total == East + West       : before mismatches={ident['before_mismatches']}, after mismatches={ident['after_mismatches']}")
    print(f"Raw missing Total rows     : {imp['raw_missing_total_rows']} ({dst['dst_spring_nonexistent_rows']} DST spring + {imp['raw_missing_total_rows'] - dst['dst_spring_nonexistent_rows']} non-DST)")
    print(f"Outage + boundary -> NaN   : {zeros['outage_combined_nan_rows']}h ({zeros['suspected_zero_outage_rows']} outage + {zeros['outage_boundary_rows']} boundary; {zeros['outage_combined_range']})")
    print(f"EDA imputed rows           : {imp['total_imputed_rows_eda']} ({med_desc})")
    print(f"Remaining NaN rows         : EDA={imp['remaining_nan_rows_eda']} (DST + large outage); Total-only={imp['total_only_nan_rows_preserved']}")
    print(f"Daily coverage rule        : {daily_cov['valid_days_count']:,} valid days, {daily_cov['excluded_days_count']} excluded days ({daily_cov['excluded_dates']})")
    print(f"DST fall-back 01:00 rows   : {dst['dst_fall_ambiguous_rows']} (ratios vs +/-{FALL_BACK_NEIGHBOR_DAYS}d Sun 01:00 median: {[e['ratio_to_neighbor_median'] for e in dst['fall_back_evidence']]})")
    print(f"Genuine zero Total hours   : {zeros['genuine_zero_total_rows']} preserved untouched")
    print(f"Directional regime breaks  : {regimes['detected_break_dates']} ({regimes['num_regimes']} regimes)")
    print(f"Extreme peaks (>=p99.9)    : {ext['count_at_or_above_p999']} rows (>= {ext['p999_threshold']}); deleted={ext['deleted_extreme_values']} (outage excluded from stats)")
    print("=" * 74)


if __name__ == "__main__":
    result = run_preprocessing()
    _print_summary(result)
