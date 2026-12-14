"""Forecasting evaluation metrics, rolling-origin fold builders, and intervals.

All accuracy metrics are computed strictly on genuinely observed complete daily
targets (`is_valid_eval_target == True` and `actual_count` non-null). Incomplete
or sensor-outage days are never scored.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_error_metrics(
    actual: np.ndarray | pd.Series,
    predicted: np.ndarray | pd.Series,
    valid_mask: np.ndarray | pd.Series | None = None,
) -> dict[str, float | int]:
    """Compute MAE, RMSE, MAPE, sMAPE, WAPE, and signed Bias on valid observed days."""
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: actual {y_true.shape} vs predicted {y_pred.shape}")

    if not np.all(np.isfinite(y_pred)):
        raise ValueError("Predicted values contain non-finite entries (NaN or Inf).")
    if np.any(y_pred < 0.0):
        raise ValueError("Predicted values contain negative bicycle counts.")

    mask = np.isfinite(y_true)
    if valid_mask is not None:
        mask = mask & np.asarray(valid_mask, dtype=bool)

    n_scored = int(np.sum(mask))
    if n_scored == 0:
        return {
            "scored_days": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "mape_pct": float("nan"),
            "smape_pct": float("nan"),
            "wape_pct": float("nan"),
            "bias": float("nan"),
        }

    yt = y_true[mask]
    yp = y_pred[mask]
    err = yp - yt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))

    pos_mask = yt > 0
    mape = float(100.0 * np.mean(abs_err[pos_mask] / yt[pos_mask])) if np.any(pos_mask) else float("nan")

    denom_smape = np.abs(yt) + np.abs(yp)
    nz_smape = denom_smape > 0
    smape = (
        float(100.0 * np.mean(2.0 * abs_err[nz_smape] / denom_smape[nz_smape]))
        if np.any(nz_smape)
        else 0.0
    )

    total_actual = float(np.sum(yt))
    wape = float(100.0 * np.sum(abs_err) / total_actual) if total_actual > 0 else float("nan")

    return {
        "scored_days": n_scored,
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "smape_pct": smape,
        "wape_pct": wape,
        "bias": bias,
    }


def build_sept_nov_2026_validation_folds() -> list[dict[str, Any]]:
    """Build 13 weekly 7-day validation folds covering Sep 1 - Nov 30, 2026.

    Every fold forecasts Tuesday through Monday (matching the exact weekday
    structure of December 1-7, 2026):
      - Folds 01-09 (`2026-09-01` .. `2026-11-02`): `selection` split used to
        choose model family, variant, and training window.
      - Folds 10-13 (`2026-11-03` .. `2026-11-30`): `reserved_evaluation` split
        covering the four mandatory November 2026 validation windows
        (`Nov 3-9`, `Nov 10-16`, `Nov 17-23`, `Nov 24-30`), strictly held out
        from model/window selection decisions.
    """
    first_origin = pd.Timestamp("2026-08-31")  # forecasts 2026-09-01 .. 2026-09-07
    last_origin = pd.Timestamp("2026-11-23")   # forecasts 2026-11-24 .. 2026-11-30
    reserved_start_origin = pd.Timestamp("2026-11-02")  # Nov 3-9 onward

    origins = pd.date_range(first_origin, last_origin, freq="7D")
    folds: list[dict[str, Any]] = []
    for idx, origin in enumerate(origins, start=1):
        win_start = origin + pd.Timedelta(days=1)
        win_end = origin + pd.Timedelta(days=7)
        split = "reserved_evaluation" if origin >= reserved_start_origin else "selection"
        folds.append(
            {
                "fold_id": f"fold_{idx:02d}",
                "fold_number": idx,
                "evaluation_split": split,
                "origin_date": origin,
                "window_start": win_start,
                "window_end": win_end,
            }
        )
    return folds


def compute_fold_level_metrics(
    backtest_preds_df: pd.DataFrame,
    baseline_model_id: str = "seasonal_naive__full_history",
) -> pd.DataFrame:
    """Compute per-fold MAE, RMSE, WAPE, Bias, and % MAE improvement vs. Seasonal Naive."""
    actual_col = "actual_count" if "actual_count" in backtest_preds_df.columns else "actual_total"
    pred_col = "predicted_count" if "predicted_count" in backtest_preds_df.columns else "predicted_total"

    rows: list[dict[str, Any]] = []
    group_cols = [
        "fold_id",
        "evaluation_split",
        "origin_date",
        "model_id",
        "model_family",
        "model_variant",
        "training_window",
    ]
    for keys, grp in backtest_preds_df.groupby(group_cols, sort=False):
        fold_id, split, origin_str, model_id, fam, var, win = keys
        m = compute_error_metrics(
            grp[actual_col],
            grp[pred_col],
            valid_mask=grp["is_valid_eval_target"],
        )
        valid_flag = grp["is_valid_eval_target"].eq(True) & grp[actual_col].notna()
        has_tg = bool((pd.to_datetime(grp["target_date"]) == pd.Timestamp("2026-11-26")).any()) if "target_date" in grp.columns else False
        has_outage = bool((~valid_flag).any())
        rows.append(
            {
                "fold_id": str(fold_id),
                "evaluation_split": str(split),
                "origin_date": str(origin_str),
                "window_start": str(pd.to_datetime(grp["target_date"]).min().date()) if "target_date" in grp.columns else "",
                "window_end": str(pd.to_datetime(grp["target_date"]).max().date()) if "target_date" in grp.columns else "",
                "contains_thanksgiving": has_tg,
                "contains_outage": has_outage,
                "model_id": str(model_id),
                "model_family": str(fam),
                "model_variant": str(var),
                "training_window": str(win),
                "scored_days": int(m["scored_days"]),
                "excluded_outage_days": int((~valid_flag).sum()),
                "mae": round(float(m["mae"]), 2) if np.isfinite(m["mae"]) else float("nan"),
                "rmse": round(float(m["rmse"]), 2) if np.isfinite(m["rmse"]) else float("nan"),
                "wape_pct": round(float(m["wape_pct"]), 2) if np.isfinite(m["wape_pct"]) else float("nan"),
                "bias": round(float(m["bias"]), 2) if np.isfinite(m["bias"]) else float("nan"),
            }
        )

    fold_df = pd.DataFrame(rows)
    if fold_df.empty:
        return fold_df

    base_map = (
        fold_df.loc[fold_df["model_id"] == baseline_model_id]
        .set_index("fold_id")["mae"]
        .to_dict()
    )
    fold_df["naive_fold_mae"] = fold_df["fold_id"].map(base_map)
    fold_df["pct_mae_improvement_vs_naive"] = np.where(
        fold_df["naive_fold_mae"] > 0,
        np.round(100.0 * (fold_df["naive_fold_mae"] - fold_df["mae"]) / fold_df["naive_fold_mae"], 2),
        np.nan,
    )
    return fold_df


def summarize_split_metrics(
    backtest_preds_df: pd.DataFrame,
    fold_metrics_df: pd.DataFrame,
    split_label: str,
    baseline_model_id: str = "seasonal_naive__full_history",
) -> pd.DataFrame:
    """Aggregate pooled and fold-distribution metrics for a given evaluation split."""
    actual_col = "actual_count" if "actual_count" in backtest_preds_df.columns else "actual_total"
    pred_col = "predicted_count" if "predicted_count" in backtest_preds_df.columns else "predicted_total"

    if split_label == "all_folds":
        preds_sub = backtest_preds_df
        folds_sub = fold_metrics_df
    else:
        preds_sub = backtest_preds_df.loc[backtest_preds_df["evaluation_split"] == split_label]
        folds_sub = fold_metrics_df.loc[fold_metrics_df["evaluation_split"] == split_label]

    base_pooled_mae = float("nan")
    if (preds_sub["model_id"] == baseline_model_id).any():
        b_grp = preds_sub.loc[preds_sub["model_id"] == baseline_model_id]
        base_pooled_mae = float(
            compute_error_metrics(
                b_grp[actual_col],
                b_grp[pred_col],
                valid_mask=b_grp["is_valid_eval_target"],
            )["mae"]
        )

    base_fold_mae = (
        folds_sub.loc[folds_sub["model_id"] == baseline_model_id]
        .set_index("fold_id")["mae"]
        .to_dict()
    )

    records: list[dict[str, Any]] = []
    for model_id, grp in preds_sub.groupby("model_id", sort=False):
        pooled = compute_error_metrics(
            grp[actual_col],
            grp[pred_col],
            valid_mask=grp["is_valid_eval_target"],
        )
        valid_flag = grp["is_valid_eval_target"].eq(True) & grp[actual_col].notna()
        m_folds = folds_sub.loc[folds_sub["model_id"] == model_id]

        mean_fmae = float(m_folds["mae"].mean()) if not m_folds.empty else float("nan")
        std_fmae = float(m_folds["mae"].std(ddof=1)) if len(m_folds) > 1 else 0.0
        max_fmae = float(m_folds["mae"].max()) if not m_folds.empty else float("nan")

        wins = 0
        compared = 0
        for _, fr in m_folds.iterrows():
            fid = str(fr["fold_id"])
            if fid in base_fold_mae and np.isfinite(base_fold_mae[fid]):
                compared += 1
                if str(model_id) != baseline_model_id and float(fr["mae"]) < base_fold_mae[fid] - 1e-9:
                    wins += 1

        pct_won = (
            round(100.0 * wins / compared, 2)
            if compared > 0 and str(model_id) != baseline_model_id
            else (0.0 if str(model_id) == baseline_model_id else float("nan"))
        )
        pct_impr = (
            round(100.0 * (base_pooled_mae - float(pooled["mae"])) / base_pooled_mae, 2)
            if np.isfinite(base_pooled_mae) and base_pooled_mae > 0
            else float("nan")
        )
        skill = (
            round(1.0 - float(pooled["mae"]) / base_pooled_mae, 4)
            if np.isfinite(base_pooled_mae) and base_pooled_mae > 0
            else float("nan")
        )

        first = grp.iloc[0]
        records.append(
            {
                "evaluation_split": split_label,
                "model_id": str(model_id),
                "model_family": str(first["model_family"]),
                "model_variant": str(first["model_variant"]),
                "training_window": str(first["training_window"]),
                "evaluated_folds": int(len(m_folds)),
                "scored_days": int(pooled["scored_days"]),
                "excluded_outage_days": int((~valid_flag).sum()),
                "mae": round(float(pooled["mae"]), 2),
                "mean_fold_mae": round(mean_fmae, 2),
                "fold_mae_std": round(std_fmae, 2),
                "worst_fold_mae": round(max_fmae, 2),
                "rmse": round(float(pooled["rmse"]), 2),
                "wape_pct": round(float(pooled["wape_pct"]), 2),
                "mape_pct": round(float(pooled["mape_pct"]), 2),
                "smape_pct": round(float(pooled["smape_pct"]), 2),
                "bias": round(float(pooled["bias"]), 2),
                "pct_mae_improvement_vs_naive": pct_impr,
                "skill_vs_naive": skill,
                "pct_folds_won_vs_naive": pct_won,
            }
        )

    return pd.DataFrame(records).sort_values("mae").reset_index(drop=True)


def compute_empirical_log_ratio_intervals(
    point_forecasts: np.ndarray | pd.Series,
    backtest_actual: np.ndarray | pd.Series,
    backtest_predicted: np.ndarray | pd.Series,
    backtest_valid_mask: np.ndarray | pd.Series | None = None,
    level: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute nonnegative empirical prediction intervals from backtest log-ratio residuals."""
    preds = np.asarray(point_forecasts, dtype=float)
    yt = np.asarray(backtest_actual, dtype=float)
    yp = np.asarray(backtest_predicted, dtype=float)

    mask = np.isfinite(yt) & np.isfinite(yp) & (yt >= 0.0) & (yp >= 0.0)
    if backtest_valid_mask is not None:
        mask = mask & np.asarray(backtest_valid_mask, dtype=bool)

    if int(np.sum(mask)) < 5:
        lower = np.maximum(0.0, preds * 0.75)
        upper = np.maximum(0.0, preds * 1.25)
        return lower, upper

    log_ratios = np.log1p(yt[mask]) - np.log1p(yp[mask])
    alpha = 1.0 - level
    q_low, q_high = np.quantile(log_ratios, [alpha / 2.0, 1.0 - alpha / 2.0])

    lower = np.maximum(0.0, np.expm1(np.log1p(preds) + q_low))
    upper = np.maximum(lower, np.expm1(np.log1p(preds) + q_high))
    return lower, upper
