"""Task 2 daily data preprocessing and leak-free fold-imputation helpers.

Reads ONLY `data/fremont_bridge_total_only.csv` (asserting zero East/West
columns), restricts observations strictly to 2023-01-01 through 2026-11-30,
accounts for America/Los_Angeles daylight-saving time, aggregates hourly Total
observations onto a complete daily calendar (one row per calendar day BEFORE
any shift()), enforces the strict daily coverage rule (incomplete daily sums
are never treated as valid daily totals), empirically evaluates candidate
holidays, and provides origin-safe `clean_lag7` helpers for fold-local Task 2
model input preparation.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    DAILY_CROSSINGS_PATH,
    DAILY_DATA_QUALITY_PATH,
    DAILY_MISSING_OBS_PATH,
    DST_FALL_BACK_DATES,
    DST_SPRING_FORWARD_DATES,
    HISTORICAL_END_DATE,
    HISTORICAL_END_TS,
    HISTORICAL_START_DATE,
    HISTORICAL_START_TS,
    LOCAL_TIMEZONE,
    REGIME_2026_START_DATE,
    TOTAL_ONLY_DATA_PATH,
    ensure_directories,
)
from src.preprocessing import load_total_only_for_task2

CANDIDATE_HOLIDAY_DROP_THRESHOLD_PCT: float = -25.0


def build_base_us_holiday_map(years: tuple[int, ...] = (2023, 2024, 2025, 2026, 2027)) -> dict[pd.Timestamp, str]:
    """Build deterministic base US holiday table specified for Task 2.

    Includes: New Year's Day, MLK Day, Presidents' Day, Memorial Day,
    Independence Day (July 4), Labor Day, Thanksgiving, Day after Thanksgiving,
    and Christmas Day.
    """
    hmap: dict[pd.Timestamp, str] = {}
    for y in years:
        hmap[pd.Timestamp(year=y, month=1, day=1)] = "New Year's Day"
        hmap[pd.Timestamp(year=y, month=7, day=4)] = "Independence Day"
        hmap[pd.Timestamp(year=y, month=12, day=25)] = "Christmas Day"

        jan = pd.date_range(f"{y}-01-01", f"{y}-01-31", freq="D")
        hmap[jan[jan.dayofweek == 0][2]] = "MLK Day"

        feb = pd.date_range(f"{y}-02-01", f"{y}-02-28", freq="D")
        hmap[feb[feb.dayofweek == 0][2]] = "Presidents' Day"

        may = pd.date_range(f"{y}-05-01", f"{y}-05-31", freq="D")
        hmap[may[may.dayofweek == 0][-1]] = "Memorial Day"

        sep = pd.date_range(f"{y}-09-01", f"{y}-09-30", freq="D")
        hmap[sep[sep.dayofweek == 0][0]] = "Labor Day"

        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30", freq="D")
        tg = nov[nov.dayofweek == 3][3]
        hmap[tg] = "Thanksgiving"
        hmap[tg + pd.Timedelta(days=1)] = "Day After Thanksgiving"
    return hmap


def _candidate_holiday_dates(years: tuple[int, ...] = (2023, 2024, 2025, 2026, 2027)) -> dict[str, dict[int, pd.Timestamp]]:
    """Return candidate dates for Veterans Day (Nov 11) and Wednesday before Thanksgiving."""
    veterans: dict[int, pd.Timestamp] = {}
    wed_before_tg: dict[int, pd.Timestamp] = {}
    for y in years:
        veterans[y] = pd.Timestamp(year=y, month=11, day=11)
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30", freq="D")
        tg = nov[nov.dayofweek == 3][3]
        wed_before_tg[y] = tg - pd.Timedelta(days=1)
    return {
        "Veterans Day": veterans,
        "Wednesday Before Thanksgiving": wed_before_tg,
    }


def evaluate_candidate_holidays(
    daily_df: pd.DataFrame,
    cutoff_date: pd.Timestamp | None = None,
    drop_threshold_pct: float = CANDIDATE_HOLIDAY_DROP_THRESHOLD_PCT,
) -> tuple[dict[pd.Timestamp, str], dict[str, Any]]:
    """Empirically check Veterans Day and Wednesday before Thanksgiving on complete observed days.

    Compares each observed complete occurrence (<= cutoff_date if provided) against
    the median of other complete non-base-holiday occurrences of the same weekday
    within +/- 28 days (also <= cutoff_date). A candidate is added to the holiday
    table only if its median relative change is <= drop_threshold_pct (-25%) and at
    least 75% of observed weekday occurrences drop by <= drop_threshold_pct.
    """
    sub = daily_df.copy()
    if cutoff_date is not None:
        sub = sub.loc[sub["Date"] <= pd.Timestamp(cutoff_date)].copy()

    base_map = build_base_us_holiday_map()
    candidates = _candidate_holiday_dates()
    all_candidate_ts = {ts for cmap in candidates.values() for ts in cmap.values()}

    valid = sub.loc[sub["is_complete_day"] & sub["Total"].notna()].copy()
    valid["dow"] = valid["Date"].dt.dayofweek

    approved_additions: dict[pd.Timestamp, str] = {}
    check_report: dict[str, Any] = {}

    for cand_name, year_map in candidates.items():
        records: list[dict[str, Any]] = []
        weekday_pct_changes: list[float] = []

        for yr, dt in sorted(year_map.items()):
            row = valid.loc[valid["Date"] == dt]
            if row.empty:
                continue
            obs_total = float(row["Total"].iloc[0])
            dow = int(dt.dayofweek)
            is_wkday = dow < 5

            ref = valid.loc[
                (valid["dow"] == dow)
                & (valid["Date"] >= dt - pd.Timedelta(days=28))
                & (valid["Date"] <= dt + pd.Timedelta(days=28))
                & (valid["Date"] != dt)
                & (~valid["Date"].isin(base_map.keys()))
                & (~valid["Date"].isin(all_candidate_ts))
            ]["Total"]

            if len(ref) == 0:
                continue
            ref_med = float(ref.median())
            pct_chg = round(100.0 * (obs_total - ref_med) / ref_med, 2) if ref_med > 0 else 0.0
            if is_wkday:
                weekday_pct_changes.append(pct_chg)

            records.append(
                {
                    "year": yr,
                    "date": str(dt.date()),
                    "day_of_week": dt.day_name(),
                    "is_weekday": is_wkday,
                    "observed_total": round(obs_total, 1),
                    "reference_same_weekday_median": round(ref_med, 1),
                    "reference_days_n": int(len(ref)),
                    "pct_change_vs_reference": pct_chg,
                }
            )

        if len(weekday_pct_changes) > 0:
            med_drop = round(float(np.median(weekday_pct_changes)), 2)
            mean_drop = round(float(np.mean(weekday_pct_changes)), 2)
            share_exceeding = float(np.mean([p <= drop_threshold_pct for p in weekday_pct_changes]))
            include = bool(med_drop <= drop_threshold_pct and share_exceeding >= 0.75)
        else:
            med_drop = None
            mean_drop = None
            share_exceeding = 0.0
            include = False

        if include:
            for dt in year_map.values():
                approved_additions[dt] = cand_name

        check_report[cand_name] = {
            "threshold_pct": drop_threshold_pct,
            "evaluated_occurrences": len(records),
            "weekday_occurrences": len(weekday_pct_changes),
            "weekday_median_pct_change": med_drop,
            "weekday_mean_pct_change": mean_drop,
            "share_weekdays_exceeding_threshold": round(share_exceeding, 2),
            "added_to_holiday_table": include,
            "by_year": records,
        }

    return approved_additions, check_report


def build_daily_crossings_dataset(
    total_only_path: Path = TOTAL_ONLY_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Build complete daily crossings dataset (2023-01-01..2026-11-30) from Total-only CSV."""
    df_hourly = load_total_only_for_task2(total_only_path)

    # Restrict strictly to required historical window (2023-01-01 00:00:00 .. 2026-11-30 23:59:59)
    start_ts = pd.Timestamp(HISTORICAL_START_TS)
    end_ts = pd.Timestamp(HISTORICAL_END_TS)
    df_hourly = df_hourly.loc[(df_hourly["Date"] >= start_ts) & (df_hourly["Date"] <= end_ts)].copy()
    df_hourly = df_hourly.sort_values("Date").reset_index(drop=True)

    # Reindex to complete hourly calendar first to detect any missing hourly timestamps
    expected_hourly_idx = pd.date_range(start_ts, pd.Timestamp(f"{HISTORICAL_END_DATE} 23:00:00"), freq="h")
    duplicate_hourly_count = int(df_hourly["Date"].duplicated().sum())
    if duplicate_hourly_count > 0:
        raise ValueError(f"Unexpected duplicate hourly timestamps in Total-only dataset: {duplicate_hourly_count}")

    present_hourly_idx = pd.DatetimeIndex(df_hourly["Date"])
    missing_hourly_timestamps = int(len(expected_hourly_idx.difference(present_hourly_idx)))

    df_hourly = df_hourly.set_index("Date").reindex(expected_hourly_idx).reset_index().rename(columns={"index": "Date"})

    spring_ts = {pd.Timestamp(f"{d} 02:00:00") for d in DST_SPRING_FORWARD_DATES}
    fall_ts = {pd.Timestamp(f"{d} 01:00:00") for d in DST_FALL_BACK_DATES}

    df_hourly["is_dst_spring_nonexistent"] = (
        df_hourly["is_dst_spring_nonexistent"].fillna(df_hourly["Date"].isin(spring_ts)).astype(bool)
    )
    df_hourly["is_dst_fall_ambiguous"] = (
        df_hourly["is_dst_fall_ambiguous"].fillna(df_hourly["Date"].isin(fall_ts)).astype(bool)
    )
    df_hourly["is_originally_missing"] = df_hourly["is_originally_missing"].fillna(False).astype(bool)
    df_hourly["is_suspected_zero_outage"] = df_hourly["is_suspected_zero_outage"].fillna(False).astype(bool)
    df_hourly["is_outage_boundary"] = df_hourly["is_outage_boundary"].fillna(False).astype(bool)

    df_hourly["calendar_date"] = df_hourly["Date"].dt.floor("D")
    df_hourly["_is_expected_hour"] = ~df_hourly["is_dst_spring_nonexistent"]
    df_hourly["_is_observed_valid_hour"] = df_hourly["_is_expected_hour"] & df_hourly["Total"].notna()
    df_hourly["_is_missing_valid_hour"] = df_hourly["_is_expected_hour"] & df_hourly["Total"].isna()
    df_hourly["_non_dst_orig_missing"] = df_hourly["_is_expected_hour"] & df_hourly["is_originally_missing"]

    grouped = df_hourly.groupby("calendar_date", as_index=False).agg(
        partial_observed_sum=("Total", lambda s: float(s.sum(min_count=1)) if s.notna().any() else 0.0),
        expected_hours=("_is_expected_hour", "sum"),
        observed_hours=("_is_observed_valid_hour", "sum"),
        missing_hours=("_is_missing_valid_hour", "sum"),
        structural_dst_na_hours=("is_dst_spring_nonexistent", "sum"),
        has_originally_missing_hours=("_non_dst_orig_missing", "any"),
        has_suspected_outage_hours=("is_suspected_zero_outage", "any"),
        has_outage_boundary_hours=("is_outage_boundary", "any"),
        has_dst_spring_forward=("is_dst_spring_nonexistent", "any"),
        has_dst_fall_back=("is_dst_fall_ambiguous", "any"),
    )
    grouped = grouped.rename(columns={"calendar_date": "Date"})

    # Reindex explicitly onto complete daily calendar 2023-01-01..2026-11-30 BEFORE any shift()
    complete_daily_grid = pd.date_range(HISTORICAL_START_DATE, HISTORICAL_END_DATE, freq="D")
    daily = grouped.set_index("Date").reindex(complete_daily_grid).reset_index().rename(columns={"index": "Date"})

    for int_col in ("expected_hours", "observed_hours", "missing_hours", "structural_dst_na_hours"):
        daily[int_col] = daily[int_col].fillna(0).astype(int)
    for bool_col in (
        "has_originally_missing_hours",
        "has_suspected_outage_hours",
        "has_outage_boundary_hours",
        "has_dst_spring_forward",
        "has_dst_fall_back",
    ):
        daily[bool_col] = daily[bool_col].fillna(False).astype(bool)

    daily["daily_coverage_ratio"] = np.where(
        daily["expected_hours"] > 0,
        (daily["observed_hours"] / daily["expected_hours"]).round(4),
        0.0,
    )

    # Strict Task 1 & Task 2 coverage rule: complete ONLY if every non-DST hour is observed
    daily["is_complete_day"] = (daily["expected_hours"] > 0) & (daily["missing_hours"] == 0)
    daily["is_valid_eval_target"] = daily["is_complete_day"]

    # Do NOT treat incomplete daily sums as observed daily totals
    daily["Total"] = np.where(daily["is_complete_day"], daily["partial_observed_sum"], np.nan)

    def _classify_missing_reason(row: pd.Series) -> str:
        if bool(row["is_complete_day"]):
            return "none"
        if bool(row["has_suspected_outage_hours"]) or bool(row["has_outage_boundary_hours"]):
            return "suspected_zero_outage_or_boundary"
        if bool(row["has_originally_missing_hours"]):
            return "raw_sensor_missing_gap"
        return "missing_hourly_timestamps"

    daily["missing_reason"] = daily.apply(_classify_missing_reason, axis=1)

    # Holiday table + programmatic empirical check on Veterans Day & Wednesday before Thanksgiving
    base_holidays = build_base_us_holiday_map()
    approved_candidates, candidate_check_report = evaluate_candidate_holidays(daily)
    full_holiday_map = {**base_holidays, **approved_candidates}

    daily["is_base_holiday"] = daily["Date"].isin(base_holidays.keys())
    daily["holiday_name"] = daily["Date"].map(full_holiday_map).fillna("none")
    daily["is_holiday"] = daily["Date"].isin(full_holiday_map.keys())

    holiday_dates_set = set(full_holiday_map.keys())
    adj_dates = (
        {d - pd.Timedelta(days=1) for d in holiday_dates_set}
        | {d + pd.Timedelta(days=1) for d in holiday_dates_set}
    ) - holiday_dates_set
    daily["is_holiday_adjacent"] = daily["Date"].isin(adj_dates)
    daily["regime_2026"] = daily["Date"] >= pd.Timestamp(REGIME_2026_START_DATE)

    # Reorder columns cleanly
    col_order = [
        "Date",
        "Total",
        "partial_observed_sum",
        "expected_hours",
        "observed_hours",
        "missing_hours",
        "structural_dst_na_hours",
        "daily_coverage_ratio",
        "is_complete_day",
        "is_valid_eval_target",
        "has_originally_missing_hours",
        "has_suspected_outage_hours",
        "has_outage_boundary_hours",
        "has_dst_spring_forward",
        "has_dst_fall_back",
        "missing_reason",
        "holiday_name",
        "is_base_holiday",
        "is_holiday",
        "is_holiday_adjacent",
        "regime_2026",
    ]
    daily = daily[col_order].sort_values("Date").reset_index(drop=True)

    # Build daily_missing_observations.csv (all incomplete days + structural DST days for full auditability)
    missing_obs_df = daily.loc[(~daily["is_complete_day"]) | (daily["structural_dst_na_hours"] > 0)].copy()
    missing_obs_df.insert(1, "day_of_week", missing_obs_df["Date"].dt.day_name())
    missing_obs_cols = [
        "Date",
        "day_of_week",
        "Total",
        "partial_observed_sum",
        "expected_hours",
        "observed_hours",
        "missing_hours",
        "structural_dst_na_hours",
        "daily_coverage_ratio",
        "is_complete_day",
        "missing_reason",
    ]
    missing_obs_df = missing_obs_df[missing_obs_cols].reset_index(drop=True)

    valid_totals = daily.loc[daily["is_complete_day"], "Total"]
    incomplete_df = daily.loc[~daily["is_complete_day"]]
    partial_examples = [
        f"{r['partial_observed_sum']:,.0f} on {r['Date'].date()}"
        for _, r in incomplete_df.loc[incomplete_df["partial_observed_sum"] > 0].iterrows()
    ]
    partial_ex_str = ", ".join(partial_examples) if partial_examples else "partial-day readings"
    inc_dates_str = ", ".join(str(r["Date"].date()) for _, r in incomplete_df.iterrows())

    quality_report: dict[str, Any] = {
        "source_dataset": str(total_only_path.name),
        "directional_columns_excluded": True,
        "historical_period": {
            "start_date": str(daily["Date"].min().date()),
            "end_date": str(daily["Date"].max().date()),
            "total_calendar_days": int(len(daily)),
            "one_row_per_calendar_day": bool(len(daily) == len(complete_daily_grid)),
            "complete_days_count": int(daily["is_complete_day"].sum()),
            "incomplete_days_count": int((~daily["is_complete_day"]).sum()),
            "daily_completeness_pct": round(100.0 * float(daily["is_complete_day"].mean()), 4),
        },
        "hourly_coverage_accounting": {
            "expected_hourly_rows_in_grid": int(len(expected_hourly_idx)),
            "missing_hourly_timestamps": missing_hourly_timestamps,
            "duplicate_hourly_timestamps": duplicate_hourly_count,
            "expected_valid_non_dst_hours": int(daily["expected_hours"].sum()),
            "observed_valid_non_dst_hours": int(daily["observed_hours"].sum()),
            "missing_non_dst_hours": int(daily["missing_hours"].sum()),
            "structural_dst_spring_forward_na_hours": int(daily["structural_dst_na_hours"].sum()),
            "dst_fall_back_combined_days": int(daily["has_dst_fall_back"].sum()),
            "timezone_and_dst_representation": (
                f"Timezone-naive {LOCAL_TIMEZONE} local clock timestamps. Spring-forward 02:00 AM "
                f"placeholders ({int(daily['structural_dst_na_hours'].sum())} hours across "
                f"{int(daily['has_dst_spring_forward'].sum())} Sundays) are ignored by setting "
                "expected_hours=23 so valid spring-forward days remain complete. Fall-back 01:00 AM "
                f"single combined rows ({int(daily['has_dst_fall_back'].sum())} Sundays) are included in daily sums."
            ),
        },
        "incomplete_days_breakdown": [
            {
                "Date": str(r["Date"].date()),
                "day_of_week": r["Date"].day_name(),
                "expected_hours": int(r["expected_hours"]),
                "observed_hours": int(r["observed_hours"]),
                "missing_hours": int(r["missing_hours"]),
                "daily_coverage_ratio": float(r["daily_coverage_ratio"]),
                "partial_observed_sum_excluded": float(r["partial_observed_sum"]),
                "missing_reason": str(r["missing_reason"]),
            }
            for _, r in incomplete_df.iterrows()
        ],
        "complete_daily_total_summary": {
            "count": int(len(valid_totals)),
            "sum": round(float(valid_totals.sum()), 1),
            "mean": round(float(valid_totals.mean()), 2),
            "median": round(float(valid_totals.median()), 2),
            "std": round(float(valid_totals.std()), 2),
            "min": round(float(valid_totals.min()), 1),
            "max": round(float(valid_totals.max()), 1),
        },
        "holiday_data_check": candidate_check_report,
        "missing_value_methodology_and_limitations": {
            "daily_target_rule": (
                "A calendar day receives a valid daily Total only when 100% of expected non-DST hours "
                "are observed (23 hours on spring-forward dates, 24 hours otherwise). Incomplete days "
                f"have Total=NaN so partial sums ({partial_ex_str}) are never mistaken for complete observed targets."
            ),
            "fold_specific_imputation_rule": (
                "No global EDA interpolation, directional East+West reconstruction, or centered rolling "
                "statistics are used. Inside each forecasting fold (data <= origin), missing (NaN) and "
                "holiday days in MODEL INPUTS ONLY are filled via clean_lag7(t): y(t-7), falling back to "
                "t-14, t-21, ... when the lag day is a holiday or NaN. Validation and backtest metrics "
                "are evaluated strictly on genuinely observed complete days (is_valid_eval_target=True)."
            ),
            "limitations": (
                f"{len(incomplete_df)} historical days are incomplete ({inc_dates_str}). Because "
                "Nov 12-18 falls 13-19 days before Dec 1, 2026, lag-14 for Dec 1-2 and lag-21 for Dec 3-7 "
                "rely on fold-local clean_lag7 fallback values rather than direct readings."
            ),
        },
    }

    return daily, quality_report, missing_obs_df


# ---------------------------------------------------------------------------
# Origin-Safe Fold Imputation Helpers (strictly causal <= origin_date)
# ---------------------------------------------------------------------------

def build_fold_holiday_set(daily_df: pd.DataFrame, origin_date: pd.Timestamp) -> set[pd.Timestamp]:
    """Return holiday dates active for a fold ending at `origin_date` without future leakage."""
    base_map = build_base_us_holiday_map()
    approved_candidates, _ = evaluate_candidate_holidays(daily_df, cutoff_date=pd.Timestamp(origin_date))
    return set(base_map.keys()) | set(approved_candidates.keys())


def clean_lag7_at_date(
    target_date: pd.Timestamp,
    observed_by_date: pd.Series,
    holiday_dates: set[pd.Timestamp],
    max_weeks_back: int = 52,
) -> float:
    """Compute clean_lag7(t): y(t-7), falling back to t-14, t-21... if holiday or NaN.

    `observed_by_date` must be indexed by `Date` and restricted to `<= origin_date`
    so future observations after the forecast origin can never be accessed.
    """
    t = pd.Timestamp(target_date)
    for k in range(1, max_weeks_back + 1):
        lag_dt = t - pd.Timedelta(days=7 * k)
        if lag_dt not in observed_by_date.index:
            continue
        if lag_dt in holiday_dates:
            continue
        val = observed_by_date.at[lag_dt]
        if pd.notna(val):
            return float(val)
    return float("nan")


def prepare_fold_daily_inputs(
    daily_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Prepare complete daily calendar up to `origin_date` with fold-local `clean_lag7` inputs.

    - Reindexes strictly to `2023-01-01 .. origin_date` BEFORE any shift.
    - Preserves `Total` (`NaN` on incomplete days) as `observed_total` for target scoring.
    - Builds `model_input_total` by replacing holiday or `NaN` days in MODEL INPUTS ONLY
      with `clean_lag7(t)` computed strictly from observations `< t` (`<= origin_date`).
    """
    origin = pd.Timestamp(origin_date)
    start = pd.Timestamp(HISTORICAL_START_DATE)
    grid = pd.date_range(start, origin, freq="D")

    fold = (
        daily_df.loc[daily_df["Date"] <= origin]
        .set_index("Date")
        .reindex(grid)
        .reset_index()
        .rename(columns={"index": "Date"})
    )

    holiday_dates = build_fold_holiday_set(fold, origin)
    adj_dates = (
        {d - pd.Timedelta(days=1) for d in holiday_dates}
        | {d + pd.Timedelta(days=1) for d in holiday_dates}
    ) - holiday_dates

    fold["is_fold_holiday"] = fold["Date"].isin(holiday_dates)
    fold["is_fold_holiday_adjacent"] = fold["Date"].isin(adj_dates)
    fold["observed_total"] = fold["Total"]

    obs_series = fold.set_index("Date")["observed_total"]

    clean_l7_vals: list[float] = []
    model_inputs: list[float] = []
    for _, row in fold.iterrows():
        dt = row["Date"]
        c_l7 = clean_lag7_at_date(dt, obs_series, holiday_dates)
        clean_l7_vals.append(c_l7)

        obs_val = row["observed_total"]
        if pd.isna(obs_val) or bool(row["is_fold_holiday"]):
            model_inputs.append(c_l7 if pd.notna(c_l7) else obs_val)
        else:
            model_inputs.append(float(obs_val))

    fold["clean_lag7"] = clean_l7_vals
    fold["model_input_total"] = model_inputs
    return fold


def run_daily_preprocessing(
    total_only_path: Path = TOTAL_ONLY_DATA_PATH,
    daily_output_path: Path = DAILY_CROSSINGS_PATH,
    quality_output_path: Path = DAILY_DATA_QUALITY_PATH,
    missing_output_path: Path = DAILY_MISSING_OBS_PATH,
) -> dict[str, Any]:
    """Execute Task 2 daily preprocessing and persist daily dataset & quality metrics."""
    ensure_directories()
    daily_df, quality_report, missing_obs_df = build_daily_crossings_dataset(total_only_path)

    daily_df.to_csv(daily_output_path, index=False)
    missing_obs_df.to_csv(missing_output_path, index=False)
    with quality_output_path.open("w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    return quality_report


def _print_daily_summary(report: dict[str, Any]) -> None:
    hp = report["historical_period"]
    hc = report["hourly_coverage_accounting"]
    cs = report["complete_daily_total_summary"]
    hd = report["holiday_data_check"]

    print("=" * 74)
    print("FREMONTFLOW TASK 2 — DAILY DATA PREPROCESSING SUMMARY")
    print("=" * 74)
    print(f"Source dataset             : {report['source_dataset']} (East/West excluded: {report['directional_columns_excluded']})")
    print(f"Calendar span              : {hp['start_date']} -> {hp['end_date']} ({hp['total_calendar_days']:,} calendar days; 1 row/day: {hp['one_row_per_calendar_day']})")
    print(f"Complete observed days     : {hp['complete_days_count']:,} ({hp['daily_completeness_pct']}%)")
    print(f"Incomplete days (Total=NaN): {hp['incomplete_days_count']} ({[r['Date'] for r in report['incomplete_days_breakdown']]})")
    print(f"Hourly accounting          : {hc['observed_valid_non_dst_hours']:,}/{hc['expected_valid_non_dst_hours']:,} non-DST hours observed ({hc['missing_non_dst_hours']} missing; {hc['structural_dst_spring_forward_na_hours']} structural DST spring 02:00 NaNs ignored)")
    print(f"Complete daily Total stats : sum={cs['sum']:,.0f}, mean={cs['mean']:,.1f}, median={cs['median']:,.1f}, min={cs['min']:,.0f}, max={cs['max']:,.0f}")
    for hname, hinfo in hd.items():
        print(f"Holiday check ({hname}): median weekday change={hinfo['weekday_median_pct_change']}% -> added={hinfo['added_to_holiday_table']}")
    print("=" * 74)


if __name__ == "__main__":
    summary = run_daily_preprocessing()
    _print_daily_summary(summary)
