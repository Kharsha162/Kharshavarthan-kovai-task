"""Chronological backtesting and model/window selection for FremontFlow Task 2.

Executes 13 weekly 7-day validation folds across September-November 2026:
  - Selection Split (Folds 01-09, Sep 1 - Nov 2, 2026; 63 valid days): used
    exclusively to select the best model configuration and training window.
  - Reserved Evaluation Split (Folds 10-13, Nov 3-9, Nov 10-16, Nov 17-23,
    Nov 24-30, 2026; 21 valid days + 7 excluded outage days): strictly held out
    from selection decisions to provide an unbiased out-of-sample assessment.

Generates:
  - outputs/metrics/daily_model_comparison.csv
  - outputs/metrics/training_window_comparison.csv
  - outputs/metrics/daily_backtest_predictions.csv
  - outputs/metrics/daily_fold_metrics.csv
  - outputs/metrics/daily_model_selection.json
"""

from __future__ import annotations

from dataclasses import dataclass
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
    DAILY_BACKTEST_PREDICTIONS_PATH,
    DAILY_CROSSINGS_PATH,
    DAILY_FOLD_METRICS_PATH,
    DAILY_MODEL_COMPARISON_PATH,
    DAILY_MODEL_SELECTION_PATH,
    TRAINING_WINDOW_COMPARISON_PATH,
    ensure_directories,
)
from src.daily_forecast import (
    HAS_XGBOOST,
    TRAINING_WINDOWS,
    fit_predict_holt_winters,
    fit_predict_xgboost,
    predict_seasonal_naive,
)
from src.evaluation import (
    build_sept_nov_2026_validation_folds,
    compute_fold_level_metrics,
    summarize_split_metrics,
)
from src.feature_engineering import load_daily_crossings

BASELINE_MODEL_ID: str = "seasonal_naive__full_history"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    model_family: str
    model_variant: str
    training_window: str


def build_candidate_specs() -> list[ModelSpec]:
    """Build catalog of Seasonal Naive, Holt-Winters, and XGBoost specifications."""
    xgb_family = "xgboost" if HAS_XGBOOST else "hist_gradient_boosting_fallback"
    specs: list[ModelSpec] = [
        ModelSpec(
            model_id=BASELINE_MODEL_ID,
            model_family="seasonal_naive",
            model_variant="mandatory_baseline_lag7",
            training_window="full_history",
        )
    ]

    for win in TRAINING_WINDOWS:
        specs.append(
            ModelSpec(
                model_id=f"holt_winters_none__{win}",
                model_family="holt_winters",
                model_variant="seasonal_add_trend_none",
                training_window=win,
            )
        )
        specs.append(
            ModelSpec(
                model_id=f"holt_winters_damped__{win}",
                model_family="holt_winters",
                model_variant="seasonal_add_trend_damped_add",
                training_window=win,
            )
        )
        specs.append(
            ModelSpec(
                model_id=f"xgboost_recursive__{win}",
                model_family=xgb_family,
                model_variant="recursive_7d_log1p",
                training_window=win,
            )
        )
    return specs


def run_spec_at_origin(
    spec: ModelSpec,
    train_daily_df: pd.DataFrame,
    origin_date: pd.Timestamp,
    horizon: int = 7,
) -> pd.DataFrame:
    """Fit and generate `horizon` predictions strictly from `train_daily_df <= origin_date`."""
    if spec.model_family == "seasonal_naive":
        return predict_seasonal_naive(train_daily_df, origin_date=origin_date, horizon=horizon)
    if spec.model_family == "holt_winters":
        trend_cfg = "none" if "none" in spec.model_variant else "damped_add"
        return fit_predict_holt_winters(
            daily_df=train_daily_df,
            origin_date=origin_date,
            horizon=horizon,
            training_window=spec.training_window,
            trend_config=trend_cfg,
        )
    if spec.model_family in ("xgboost", "hist_gradient_boosting_fallback"):
        return fit_predict_xgboost(
            daily_df=train_daily_df,
            origin_date=origin_date,
            horizon=horizon,
            training_window=spec.training_window,
        )
    raise ValueError(f"Unsupported model_family={spec.model_family!r}")


def execute_validation_folds(
    daily_df: pd.DataFrame,
    folds: list[dict[str, Any]] | None = None,
    specs: list[ModelSpec] | None = None,
    horizon: int = 7,
) -> pd.DataFrame:
    """Execute chronological 7-day rolling validation folds across all candidate specs.

    Enforces:
    - Training data restricted strictly to `Date <= origin_date`.
    - Fold-specific missing-value handling inside each model fit.
    - All 7 predictions generated without accessing actual counts in validation window.
    - Identical target evaluation dates across every candidate model.
    """
    fold_list = folds if folds is not None else build_sept_nov_2026_validation_folds()
    spec_list = specs if specs is not None else build_candidate_specs()

    lookup_cols = ["Total", "is_valid_eval_target", "is_holiday", "holiday_name"]
    for col in lookup_cols:
        if col not in daily_df.columns:
            raise ValueError(f"daily_df missing expected column {col!r}")
    actual_lookup = daily_df.set_index("Date")[lookup_cols].copy()

    records: list[pd.DataFrame] = []
    for fold in fold_list:
        origin_ts = pd.Timestamp(fold["origin_date"])
        # Strictly isolate observations available at or before forecast origin
        train_slice = daily_df.loc[daily_df["Date"] <= origin_ts].copy()
        avail_days = len(train_slice)

        for spec in spec_list:
            req_days = TRAINING_WINDOWS.get(spec.training_window)
            if req_days is not None and avail_days < req_days:
                raise ValueError(
                    f"Insufficient history ({avail_days}d) for {spec.training_window} at origin={origin_ts.date()}"
                )

            fc = run_spec_at_origin(spec, train_slice, origin_ts, horizon=horizon).copy()
            target_dates = pd.to_datetime(fc["Date"])

            actual_vals = [
                float(actual_lookup.at[d, "Total"])
                if d in actual_lookup.index and pd.notna(actual_lookup.at[d, "Total"])
                else np.nan
                for d in target_dates
            ]
            valid_flags = [
                bool(actual_lookup.at[d, "is_valid_eval_target"])
                if d in actual_lookup.index
                else False
                for d in target_dates
            ]
            hol_flags = [
                bool(actual_lookup.at[d, "is_holiday"])
                if d in actual_lookup.index
                else False
                for d in target_dates
            ]
            hol_names = [
                str(actual_lookup.at[d, "holiday_name"])
                if d in actual_lookup.index
                else "none"
                for d in target_dates
            ]

            pred_vals = fc["predicted_total"].to_numpy(dtype=float)
            actual_arr = np.asarray(actual_vals, dtype=float)
            err_arr = np.where(np.isfinite(actual_arr), pred_vals - actual_arr, np.nan)
            abs_err_arr = np.abs(err_arr)

            out_fold = pd.DataFrame(
                {
                    "fold_id": str(fold["fold_id"]),
                    "evaluation_split": str(fold["evaluation_split"]),
                    "model_id": spec.model_id,
                    "model_family": spec.model_family,
                    "model_variant": spec.model_variant,
                    "training_window": spec.training_window,
                    "origin_date": str(origin_ts.date()),
                    "target_date": target_dates.dt.strftime("%Y-%m-%d"),
                    "horizon_step": fc["horizon_step"].to_numpy(dtype=int),
                    "day_of_week": target_dates.dt.day_name(),
                    "is_holiday": hol_flags,
                    "holiday_name": hol_names,
                    "is_valid_eval_target": valid_flags,
                    "actual_count": actual_arr,
                    "predicted_count": np.round(pred_vals, 2),
                    "error": np.round(err_arr, 2),
                    "abs_error": np.round(abs_err_arr, 2),
                    "used_fallback": fc["used_fallback"].to_numpy(dtype=bool),
                }
            )
            records.append(out_fold)

    all_preds = pd.concat(records, ignore_index=True)

    # Verify identical evaluation dates and validity masks across every candidate model
    ref_model = spec_list[0].model_id
    ref_sub = (
        all_preds.loc[all_preds["model_id"] == ref_model, ["target_date", "is_valid_eval_target"]]
        .sort_values("target_date")
        .reset_index(drop=True)
    )
    for spec in spec_list[1:]:
        m_sub = (
            all_preds.loc[all_preds["model_id"] == spec.model_id, ["target_date", "is_valid_eval_target"]]
            .sort_values("target_date")
            .reset_index(drop=True)
        )
        if not ref_sub.equals(m_sub):
            raise AssertionError(
                f"Evaluation dates/validity mismatch between {ref_model} and {spec.model_id}"
            )

    return all_preds


def _build_training_window_comparison(combined_comparison: pd.DataFrame) -> pd.DataFrame:
    """Build structured training-window comparison across trainable model variants."""
    trainable = combined_comparison.loc[
        combined_comparison["model_family"] != "seasonal_naive"
    ].copy()
    trainable["window_rank_within_variant"] = (
        trainable.groupby(["evaluation_split", "model_family", "model_variant"])["mae"]
        .rank(method="min")
        .astype(int)
    )
    cols = [
        "evaluation_split",
        "model_family",
        "model_variant",
        "training_window",
        "window_rank_within_variant",
        "evaluated_folds",
        "scored_days",
        "mae",
        "rmse",
        "wape_pct",
        "bias",
        "pct_mae_improvement_vs_naive",
        "pct_folds_won_vs_naive",
        "fold_mae_std",
        "model_id",
    ]
    return (
        trainable[cols]
        .sort_values(["evaluation_split", "model_family", "model_variant", "window_rank_within_variant"])
        .reset_index(drop=True)
    )


def run_backtesting_and_selection(
    daily_path: Path = DAILY_CROSSINGS_PATH,
    model_comparison_path: Path = DAILY_MODEL_COMPARISON_PATH,
    window_comparison_path: Path = TRAINING_WINDOW_COMPARISON_PATH,
    backtest_predictions_path: Path = DAILY_BACKTEST_PREDICTIONS_PATH,
    fold_metrics_path: Path = DAILY_FOLD_METRICS_PATH,
    selection_json_path: Path = DAILY_MODEL_SELECTION_PATH,
) -> dict[str, Any]:
    """Execute 13-fold Sep-Nov 2026 backtest, select winner on selection split, and persist outputs."""
    ensure_directories()
    daily_df = load_daily_crossings(daily_path)
    folds = build_sept_nov_2026_validation_folds()
    specs = build_candidate_specs()

    backtest_preds = execute_validation_folds(daily_df=daily_df, folds=folds, specs=specs, horizon=7)
    fold_metrics = compute_fold_level_metrics(backtest_preds, baseline_model_id=BASELINE_MODEL_ID)

    sel_summary = summarize_split_metrics(backtest_preds, fold_metrics, "selection", BASELINE_MODEL_ID)
    res_summary = summarize_split_metrics(backtest_preds, fold_metrics, "reserved_evaluation", BASELINE_MODEL_ID)
    all_summary = summarize_split_metrics(backtest_preds, fold_metrics, "all_folds", BASELINE_MODEL_ID)

    # STRICT SELECTION RULE: Choose lowest MAE strictly on the `selection` split (Folds 01-09).
    # Do NOT touch `reserved_evaluation` results during model/window selection!
    # If Seasonal Naive has the lowest selection MAE, select Seasonal Naive honestly.
    winner_sel_row = sel_summary.sort_values(["mae", "rmse", "wape_pct"]).iloc[0]
    selected_model_id = str(winner_sel_row["model_id"])

    for df_s in (sel_summary, res_summary, all_summary):
        df_s["rank_in_split"] = np.arange(1, len(df_s) + 1, dtype=int)
        df_s["is_selected_model"] = df_s["model_id"] == selected_model_id

    combined_comparison = pd.concat([sel_summary, res_summary, all_summary], ignore_index=True)
    window_comparison = _build_training_window_comparison(combined_comparison)

    # Persist all 4 CSV outputs
    combined_comparison.to_csv(model_comparison_path, index=False)
    window_comparison.to_csv(window_comparison_path, index=False)
    backtest_preds.to_csv(backtest_predictions_path, index=False)
    fold_metrics.to_csv(fold_metrics_path, index=False)

    # Extract key comparisons for summary JSON
    naive_sel = sel_summary.loc[sel_summary["model_id"] == BASELINE_MODEL_ID].iloc[0].to_dict()
    naive_res = res_summary.loc[res_summary["model_id"] == BASELINE_MODEL_ID].iloc[0].to_dict()
    naive_all = all_summary.loc[all_summary["model_id"] == BASELINE_MODEL_ID].iloc[0].to_dict()

    winner_res_row = res_summary.loc[res_summary["model_id"] == selected_model_id].iloc[0].to_dict()
    winner_all_row = all_summary.loc[all_summary["model_id"] == selected_model_id].iloc[0].to_dict()

    # Best model per family on selection split (and its corresponding reserved & all-folds performance)
    family_champions: list[dict[str, Any]] = []
    for fam in sel_summary["model_family"].unique():
        f_sel = sel_summary.loc[sel_summary["model_family"] == fam].sort_values("mae").iloc[0]
        mid = str(f_sel["model_id"])
        f_res = res_summary.loc[res_summary["model_id"] == mid].iloc[0]
        f_all = all_summary.loc[all_summary["model_id"] == mid].iloc[0]
        family_champions.append(
            {
                "model_family": str(fam),
                "best_on_selection_model_id": mid,
                "model_variant": str(f_sel["model_variant"]),
                "training_window": str(f_sel["training_window"]),
                "selection_mae": float(f_sel["mae"]),
                "selection_rmse": float(f_sel["rmse"]),
                "selection_wape_pct": float(f_sel["wape_pct"]),
                "selection_pct_impr_vs_naive": float(f_sel["pct_mae_improvement_vs_naive"]),
                "reserved_eval_mae": float(f_res["mae"]),
                "reserved_eval_rmse": float(f_res["rmse"]),
                "reserved_eval_wape_pct": float(f_res["wape_pct"]),
                "reserved_eval_pct_impr_vs_naive": float(f_res["pct_mae_improvement_vs_naive"]),
                "all_13_folds_mae": float(f_all["mae"]),
                "all_13_folds_pct_impr_vs_naive": float(f_all["pct_mae_improvement_vs_naive"]),
            }
        )
    family_champions = sorted(family_champions, key=lambda r: r["selection_mae"])

    # Thanksgiving week (Fold 13: 2026-11-24..2026-11-30) & post-outage week (Fold 12: 2026-11-17..2026-11-23)
    tg_fold_df = (
        fold_metrics.loc[fold_metrics["contains_thanksgiving"]]
        .sort_values("mae")
        [["fold_id", "window_start", "window_end", "model_id", "training_window", "mae", "rmse", "wape_pct", "bias", "pct_mae_improvement_vs_naive"]]
    )
    post_outage_df = (
        fold_metrics.loc[fold_metrics["fold_id"] == "fold_12"]
        .sort_values("mae")
        [["fold_id", "window_start", "window_end", "scored_days", "excluded_outage_days", "model_id", "training_window", "mae", "pct_mae_improvement_vs_naive"]]
    )

    if selected_model_id == BASELINE_MODEL_ID:
        decision_rationale = (
            f"Seasonal Naive achieved the lowest Selection Split MAE ({winner_sel_row['mae']:.2f}) "
            "across Folds 01-09 and is selected honestly without forcing a complex model."
        )
    else:
        decision_rationale = (
            f"Selected `{selected_model_id}` strictly on Selection Split (Folds 01-09, Sep 1 - Nov 2, 2026) "
            f"where it achieved the lowest MAE = {float(winner_sel_row['mae']):.2f} "
            f"(+{float(winner_sel_row['pct_mae_improvement_vs_naive']):.2f}% improvement over Seasonal Naive "
            f"MAE = {float(naive_sel['mae']):.2f}, winning {float(winner_sel_row['pct_folds_won_vs_naive']):.1f}% of selection folds). "
            f"On the untouched Reserved November Evaluation Split (Folds 10-13, Nov 3-30, 2026), it achieved "
            f"MAE = {float(winner_res_row['mae']):.2f} ({float(winner_res_row['pct_mae_improvement_vs_naive']):+.2f}% vs. Seasonal Naive "
            f"MAE = {float(naive_res['mae']):.2f}), and across all 13 folds combined it achieved "
            f"MAE = {float(winner_all_row['mae']):.2f} ({float(winner_all_row['pct_mae_improvement_vs_naive']):+.2f}% vs. Seasonal Naive "
            f"MAE = {float(naive_all['mae']):.2f})."
        )

    selection_payload: dict[str, Any] = {
        "validation_design": {
            "horizon_days": 7,
            "weekday_alignment": "Tuesday through Monday (matches Dec 1-7, 2026 target window)",
            "total_folds": len(folds),
            "selection_folds": {
                "fold_ids": [f["fold_id"] for f in folds if f["evaluation_split"] == "selection"],
                "date_span": "2026-09-01 to 2026-11-02",
                "num_folds": int(sum(f["evaluation_split"] == "selection" for f in folds)),
                "scored_complete_days": int(winner_sel_row["scored_days"]),
                "excluded_outage_days": int(winner_sel_row["excluded_outage_days"]),
            },
            "reserved_evaluation_folds": {
                "fold_ids": [f["fold_id"] for f in folds if f["evaluation_split"] == "reserved_evaluation"],
                "windows": [
                    f"{f['window_start'].date()} to {f['window_end'].date()}"
                    for f in folds
                    if f["evaluation_split"] == "reserved_evaluation"
                ],
                "num_folds": int(sum(f["evaluation_split"] == "reserved_evaluation" for f in folds)),
                "scored_complete_days": int(winner_res_row["scored_days"]),
                "excluded_outage_days": int(winner_res_row["excluded_outage_days"]),
            },
        },
        "selected_model": {
            "model_id": selected_model_id,
            "model_family": str(winner_sel_row["model_family"]),
            "model_variant": str(winner_sel_row["model_variant"]),
            "training_window": str(winner_sel_row["training_window"]),
            "decision_rationale": decision_rationale,
            "selection_split_metrics": winner_sel_row.to_dict(),
            "reserved_evaluation_metrics": winner_res_row,
            "all_13_folds_metrics": winner_all_row,
        },
        "seasonal_naive_baseline": {
            "selection_split": naive_sel,
            "reserved_evaluation_split": naive_res,
            "all_13_folds": naive_all,
        },
        "family_champions_ranked_by_selection_mae": family_champions,
        "selection_split_full_ranking": sel_summary.to_dict(orient="records"),
        "reserved_evaluation_full_ranking": res_summary.to_dict(orient="records"),
        "all_13_folds_full_ranking": all_summary.to_dict(orient="records"),
        "stability_and_special_weeks": {
            "thanksgiving_week_fold_13_2026_11_24_to_11_30": tg_fold_df.to_dict(orient="records"),
            "post_outage_fold_12_2026_11_17_to_11_23": post_outage_df.to_dict(orient="records"),
        },
        "evaluation_limitations": [
            (
                f"Reserved November holdout sample size: reserving the 4 November 2026 folds prevents "
                f"selection bias, but the 7-day sensor outage (Nov 12-18) leaves {int(winner_res_row['scored_days'])} "
                "complete scored days across those 4 folds (7 days in Nov 3-9, 2 days in Nov 10-16, "
                "5 days in Nov 17-23, and 7 days in Thanksgiving week Nov 24-30)."
            ),
            (
                "Weather & holiday volatility: Fremont Bridge daily cycling volume is sensitive to Pacific "
                "Northwest rainstorms and sharp autumn temperature shifts, which are unobserved in a "
                "univariate Total-only setup and drive fold-to-fold MAE dispersion."
            ),
            (
                "Thanksgiving-to-December transition: Fold 13 (Nov 24-30) tests forecasting INTO Thanksgiving "
                "week, whereas the final Task 2 target (Dec 1-7, 2026) forecasts the week AFTER Thanksgiving, "
                "where raw Seasonal Naive suffers a direct lag-7 holiday distortion from Nov 25-27."
            ),
            (
                "Suspected 2026 measurement regime: all 13 Sep-Nov 2026 folds reside within the post-Jan-2026 "
                "elevated traffic regime; comparing 90d/180d/365d/full_history windows empirically balances "
                "regime adaptation against multi-year holiday and seasonal sample depth without assuming the "
                "measurement change is confirmed."
            ),
        ],
    }

    with selection_json_path.open("w", encoding="utf-8") as f:
        json.dump(selection_payload, f, indent=2)

    return selection_payload


def print_backtest_report(payload: dict[str, Any]) -> None:
    """Print clear model rankings, window rankings, baseline improvement, and limitations."""
    sel = payload["selected_model"]
    vd = payload["validation_design"]

    print("=" * 84)
    print("FREMONTFLOW TASK 2 — CHRONOLOGICAL BACKTESTING & MODEL SELECTION RESULTS")
    print("=" * 84)
    print(
        f"Validation Folds : {vd['total_folds']} weekly 7-day folds (Tue-Mon) | "
        f"Selection: {vd['selection_folds']['num_folds']} folds ({vd['selection_folds']['scored_complete_days']} valid days) | "
        f"Reserved Nov Holdout: {vd['reserved_evaluation_folds']['num_folds']} folds "
        f"({vd['reserved_evaluation_folds']['scored_complete_days']} valid days, {vd['reserved_evaluation_folds']['excluded_outage_days']} outage days excluded)"
    )

    print("\n--- 1. SELECTION SPLIT RANKING (Folds 01-09: Sep 1 - Nov 2, 2026; Used for Selection) ---")
    sel_df = pd.DataFrame(payload["selection_split_full_ranking"])[
        ["rank_in_split", "model_id", "training_window", "mae", "rmse", "wape_pct", "pct_mae_improvement_vs_naive", "pct_folds_won_vs_naive", "fold_mae_std"]
    ]
    print(sel_df.to_string(index=False))

    print("\n--- 2. RESERVED NOVEMBER EVALUATION SPLIT (Folds 10-13: Nov 3-30, 2026; Strictly Held Out) ---")
    res_df = pd.DataFrame(payload["reserved_evaluation_full_ranking"])[
        ["rank_in_split", "model_id", "training_window", "mae", "rmse", "wape_pct", "pct_mae_improvement_vs_naive", "pct_folds_won_vs_naive"]
    ]
    print(res_df.to_string(index=False))

    print("\n--- 3. ALL 13 FOLDS COMBINED (Sep 1 - Nov 30, 2026; 84 Valid Days) ---")
    all_df = pd.DataFrame(payload["all_13_folds_full_ranking"])[
        ["rank_in_split", "model_id", "training_window", "mae", "rmse", "wape_pct", "pct_mae_improvement_vs_naive", "pct_folds_won_vs_naive", "fold_mae_std"]
    ]
    print(all_df.to_string(index=False))

    print("\n--- 4. BEST CONFIGURATION PER MODEL FAMILY (Selected on Folds 01-09) ---")
    fam_df = pd.DataFrame(payload["family_champions_ranked_by_selection_mae"])[
        ["model_family", "best_on_selection_model_id", "training_window", "selection_mae", "selection_pct_impr_vs_naive", "reserved_eval_mae", "reserved_eval_pct_impr_vs_naive", "all_13_folds_mae", "all_13_folds_pct_impr_vs_naive"]
    ]
    print(fam_df.to_string(index=False))

    print("\n--- 5. THANKSGIVING WEEK STABILITY (Fold 13: Nov 24-30, 2026) ---")
    tg_df = pd.DataFrame(payload["stability_and_special_weeks"]["thanksgiving_week_fold_13_2026_11_24_to_11_30"])
    print(tg_df.head(6).to_string(index=False))

    print("\n--- 6. SELECTED MODEL DECISION ---")
    print(f"Winner    : {sel['model_id']}")
    print(f"Rationale : {sel['decision_rationale']}")

    print("\n--- 7. EVALUATION LIMITATIONS ---")
    for idx, lim in enumerate(payload["evaluation_limitations"], start=1):
        print(f"  [{idx}] {lim}")
    print("=" * 84)


if __name__ == "__main__":
    results = run_backtesting_and_selection()
    print_backtest_report(results)
