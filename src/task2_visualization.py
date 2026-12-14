"""Task 2 figures (11-16) built strictly from generated forecasting outputs.

Every value plotted is read from the Task 2 output files
(`daily_model_comparison.csv`, `training_window_comparison.csv`,
`daily_backtest_predictions.csv`, `daily_predictions.csv`,
`daily_forecast_summary.json`) or from `data/daily_crossings.csv`. Figure 16
refits the selected model on data through 2026-11-30 (the same deterministic fit
used for the final forecast) only to read its feature importances.

Colour convention used across figures 13-14:
  * Navy solid line      -> actual observed daily Total
  * Teal markers/line    -> historical out-of-sample backtest predictions (selected model)
  * Coral line + band    -> final December 1-7, 2026 forecast (80% empirical interval)
  * Amber dashed         -> Seasonal Naive (same weekday, previous week)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    DAILY_BACKTEST_PREDICTIONS_PATH,
    DAILY_CROSSINGS_PATH,
    DAILY_FORECAST_SUMMARY_PATH,
    DAILY_MODEL_COMPARISON_PATH,
    DAILY_PREDICTIONS_CSV_PATH,
    FIGURES_DIR,
    HISTORICAL_END_DATE,
    TRAINING_WINDOW_COMPARISON_PATH,
    ensure_directories,
)
from src.eda import PALETTE, _configure_plot_style

BASELINE_ID = "seasonal_naive__full_history"
OUTAGE_START = pd.Timestamp("2026-11-12")
OUTAGE_END = pd.Timestamp("2026-11-18")
THANKSGIVING_2026 = pd.Timestamp("2026-11-26")

FAMILY_COLORS = {
    "xgboost": PALETTE["teal"],
    "holt_winters": PALETTE["blue"],
    "seasonal_naive": PALETTE["amber"],
}
WINDOW_ORDER = ["full_history", "prev_365d", "prev_180d", "prev_90d"]
WINDOW_LABELS = {
    "full_history": "Full history",
    "prev_365d": "365 days",
    "prev_180d": "180 days",
    "prev_90d": "90 days",
}
VARIANT_LABELS = {
    "recursive_7d_log1p": "XGBoost (recursive)",
    "seasonal_add_trend_damped_add": "Holt-Winters (damped trend)",
    "seasonal_add_trend_none": "Holt-Winters (no trend)",
}
VARIANT_COLORS = {
    "recursive_7d_log1p": PALETTE["teal"],
    "seasonal_add_trend_damped_add": PALETTE["blue"],
    "seasonal_add_trend_none": PALETTE["light_blue"],
}

ACTUAL_STYLE = {"color": PALETTE["navy"], "linewidth": 1.8}
NAIVE_STYLE = {"color": PALETTE["amber"], "linewidth": 1.6, "linestyle": "--"}
BACKTEST_COLOR = PALETTE["teal"]
FORECAST_COLOR = PALETTE["coral"]


def _pretty_model(model_id: str) -> str:
    family_variant, window = model_id.split("__")
    name = {
        "xgboost_recursive": "XGBoost",
        "holt_winters_damped": "HW damped",
        "holt_winters_none": "HW no-trend",
        "seasonal_naive": "Seasonal Naive",
    }.get(family_variant, family_variant)
    if family_variant == "seasonal_naive":
        return name
    return f"{name} · {WINDOW_LABELS.get(window, window)}"


def _load_inputs() -> dict[str, Any]:
    daily = pd.read_csv(DAILY_CROSSINGS_PATH, parse_dates=["Date"])
    assert daily["Date"].max() <= pd.Timestamp(HISTORICAL_END_DATE)
    bt = pd.read_csv(DAILY_BACKTEST_PREDICTIONS_PATH, parse_dates=["origin_date", "target_date"])
    with DAILY_FORECAST_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    return {
        "daily": daily,
        "bt": bt,
        "comparison": pd.read_csv(DAILY_MODEL_COMPARISON_PATH),
        "windows": pd.read_csv(TRAINING_WINDOW_COMPARISON_PATH),
        "preds": pd.read_csv(DAILY_PREDICTIONS_CSV_PATH, parse_dates=["Date"]),
        "summary": summary,
    }


def _shade_outage(ax: plt.Axes, label: bool = True) -> None:
    ax.axvspan(
        OUTAGE_START - pd.Timedelta(hours=12),
        OUTAGE_END + pd.Timedelta(hours=12),
        color=PALETTE["light_gray"],
        alpha=0.55,
        zorder=0,
        label="Sensor outage (Nov 12–18, excluded)" if label else None,
    )


# ---------------------------------------------------------------------------
# Figure 11 — model comparison
# ---------------------------------------------------------------------------

def plot_model_comparison(comparison: pd.DataFrame, selected_id: str, out: Path) -> Path:
    sel = comparison[comparison["evaluation_split"] == "selection"].set_index("model_id")
    res = comparison[comparison["evaluation_split"] == "reserved_evaluation"].set_index("model_id")
    order = sel.sort_values("mae", ascending=False).index.tolist()  # best at top
    y = np.arange(len(order))
    h = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    fam_colors = [FAMILY_COLORS[sel.at[m, "model_family"]] for m in order]
    ax.barh(y + h / 2, sel.loc[order, "mae"], height=h, color=fam_colors, label="Selection folds 1–9 (Sep 1 – Nov 2)")
    ax.barh(y - h / 2, res.loc[order, "mae"], height=h, color=fam_colors, alpha=0.45, hatch="//", edgecolor="white",
            label="Reserved November folds 10–13")
    for yi, m in zip(y, order):
        ax.text(sel.at[m, "mae"] + 6, yi + h / 2, f"{sel.at[m, 'mae']:.0f}", va="center", fontsize=7.5)
        ax.text(res.at[m, "mae"] + 6, yi - h / 2, f"{res.at[m, 'mae']:.0f}", va="center", fontsize=7.5, color=PALETTE["slate"])
    ax.set_yticks(y)
    ax.set_yticklabels(
        [("[selected] " if m == selected_id else "") + _pretty_model(m) for m in order], fontsize=8.5
    )
    for lbl, m in zip(ax.get_yticklabels(), order):
        if m == selected_id:
            lbl.set_fontweight("bold")
    naive_sel = sel.at[BASELINE_ID, "mae"]
    ax.axvline(naive_sel, color=PALETTE["amber"], linestyle="--", linewidth=1.3)
    ax.set_xlabel("MAE (daily crossings) — lower is better")
    ax.set_title("Backtest MAE by Model & Training Window")
    handles = [
        Patch(facecolor=PALETTE["slate"], label="Selection folds 1–9 (used to choose)"),
        Patch(facecolor=PALETTE["slate"], alpha=0.45, hatch="//", edgecolor="white", label="Reserved Nov folds 10–13 (held out)"),
        Patch(facecolor=FAMILY_COLORS["xgboost"], label="XGBoost"),
        Patch(facecolor=FAMILY_COLORS["holt_winters"], label="Holt-Winters"),
        Patch(facecolor=FAMILY_COLORS["seasonal_naive"], label="Seasonal Naive (baseline)"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7.8, frameon=True)
    ax.set_xlim(0, max(sel["mae"].max(), res["mae"].max()) * 1.62)

    # Right panel: three metrics on all 13 folds, selected vs baseline vs best of each other family
    allf = comparison[comparison["evaluation_split"] == "all_folds"].set_index("model_id")
    hw_best = allf[allf["model_family"] == "holt_winters"]["mae"].idxmin()
    show = [selected_id, hw_best, BASELINE_ID]
    metrics = [("mae", "MAE"), ("rmse", "RMSE"), ("wape_pct", "WAPE (%)")]
    ax2 = axes[1]
    x = np.arange(len(metrics))
    w = 0.26
    for i, m in enumerate(show):
        vals = [allf.at[m, k] for k, _ in metrics]
        col = FAMILY_COLORS[allf.at[m, "model_family"]]
        bars = ax2.bar(x[:2] + (i - 1) * w, vals[:2], width=w, color=col, label=_pretty_model(m))
        for b, v in zip(bars, vals[:2]):
            ax2.text(b.get_x() + b.get_width() / 2, v + 10, f"{v:.0f}", ha="center", fontsize=7.5)
    ax2.set_xticks(x[:2])
    ax2.set_xticklabels([lbl for _, lbl in metrics[:2]])
    ax2.set_ylabel("Daily crossings")
    ax2.set_xlim(-0.5, 2.5)
    twin = ax2.twinx()
    for i, m in enumerate(show):
        v = allf.at[m, "wape_pct"]
        col = FAMILY_COLORS[allf.at[m, "model_family"]]
        twin.bar(2 + (i - 1) * w, v, width=w, color=col)
        twin.text(2 + (i - 1) * w, v + 0.3, f"{v:.1f}%", ha="center", fontsize=7.5)
    twin.set_ylabel("WAPE (%)")
    twin.set_ylim(0, allf.loc[show, "wape_pct"].max() * 1.25)
    twin.grid(False)
    ax2.set_ylim(0, allf.loc[show, "rmse"].max() * 1.18)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["MAE", "RMSE", "WAPE (%) →"])
    ax2.set_title("All 13 Folds (84 scored days): Selected vs. Best HW vs. Naive")
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.suptitle("Figure 11 — Daily Model Comparison (chronological 7-day backtests, Sep–Nov 2026)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 12 — training window comparison
# ---------------------------------------------------------------------------

def plot_training_window_comparison(windows: pd.DataFrame, comparison: pd.DataFrame, selected_id: str, out: Path) -> Path:
    splits = [("selection", "Selection folds 1–9 (choice made here)"), ("reserved_evaluation", "Reserved November folds 10–13 (held out)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
    variants = list(VARIANT_LABELS.keys())
    x = np.arange(len(WINDOW_ORDER))
    w = 0.26
    sel_family_variant, sel_window = selected_id.split("__")
    for ax, (split, title) in zip(axes, splits):
        sub = windows[windows["evaluation_split"] == split]
        for i, var in enumerate(variants):
            vs = sub[sub["model_variant"] == var].set_index("training_window").reindex(WINDOW_ORDER)
            bars = ax.bar(x + (i - 1) * w, vs["mae"], width=w, color=VARIANT_COLORS[var], label=VARIANT_LABELS[var])
            for j, (b, v) in enumerate(zip(bars, vs["mae"])):
                is_sel = vs.index[j] == sel_window and vs["model_id"].iloc[j] == selected_id
                ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.0f}", ha="center", fontsize=7.3,
                        fontweight="bold" if is_sel else "normal")
                if is_sel:
                    b.set_edgecolor(PALETTE["navy"])
                    b.set_linewidth(2.0)
        naive = comparison[(comparison["evaluation_split"] == split) & (comparison["model_id"] == BASELINE_ID)]["mae"].iloc[0]
        ax.axhline(naive, **NAIVE_STYLE, label=f"Seasonal Naive MAE = {naive:.0f}")
        ax.set_xticks(x)
        ax.set_xticklabels([WINDOW_LABELS[wi] for wi in WINDOW_ORDER])
        ax.set_xlabel("Training window (ending at each fold origin)")
        ax.set_title(title)
        ax.legend(fontsize=7.8, loc="upper right")
    axes[0].set_ylabel("MAE (daily crossings)")
    top = windows["mae"].max()
    axes[0].set_ylim(0, max(top, comparison["mae"].max()) * 1.38)
    fig.suptitle("Figure 12 — Training-Window Comparison (selected: XGBoost · full history, outlined)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 13 — backtest
# ---------------------------------------------------------------------------

def plot_backtest(daily: pd.DataFrame, bt: pd.DataFrame, selected_id: str, out: Path) -> Path:
    start = bt["target_date"].min() - pd.Timedelta(days=7)
    end = bt["target_date"].max()
    hist = daily[(daily["Date"] >= start) & (daily["Date"] <= end)]
    sel = bt[bt["model_id"] == selected_id].sort_values("target_date")
    nv = bt[bt["model_id"] == BASELINE_ID].sort_values("target_date")
    reserved_start = bt.loc[bt["evaluation_split"] == "reserved_evaluation", "target_date"].min()

    fig, (ax, axe) = plt.subplots(2, 1, figsize=(13, 7.0), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    ax.axvspan(reserved_start - pd.Timedelta(hours=12), end + pd.Timedelta(hours=12), color=PALETTE["light_blue"], alpha=0.12, zorder=0,
               label="Reserved November folds (held out from selection)")
    _shade_outage(ax)
    ax.plot(hist["Date"], hist["Total"], **ACTUAL_STYLE, marker="o", markersize=2.8, label="Actual daily Total (observed)")
    for i, (fid, g) in enumerate(nv.groupby("fold_id")):
        ax.plot(g["target_date"], g["predicted_count"], **NAIVE_STYLE, label="Seasonal Naive backtest" if i == 0 else None)
    for i, (fid, g) in enumerate(sel.groupby("fold_id")):
        ax.plot(g["target_date"], g["predicted_count"], color=BACKTEST_COLOR, linewidth=1.8, marker="s", markersize=3.2,
                label="Selected model backtest (XGBoost · full history)" if i == 0 else None)
    for o in sorted(sel["origin_date"].unique()):
        ax.axvline(pd.Timestamp(o) + pd.Timedelta(hours=12), color=PALETTE["light_gray"], linewidth=0.7, zorder=0)
    ax.annotate("Thanksgiving\nNov 26", xy=(THANKSGIVING_2026, hist.set_index("Date").at[THANKSGIVING_2026, "Total"]),
                xytext=(THANKSGIVING_2026 - pd.Timedelta(days=9), 900), fontsize=8, color=PALETTE["navy"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["navy"]})
    ax.set_ylabel("Daily bicycle crossings")
    ax.set_title("13 Weekly Tuesday–Monday Forecast Folds: Actual vs. Out-of-Sample Predictions")
    ax.legend(loc="upper right", fontsize=7.8, ncol=2)
    ax.set_ylim(0, hist["Total"].max() * 1.22)

    valid_sel = sel[sel["is_valid_eval_target"].eq(True)]
    valid_nv = nv[nv["is_valid_eval_target"].eq(True)]
    axe.axhline(0, color=PALETTE["slate"], linewidth=0.8)
    _shade_outage(axe, label=False)
    axe.bar(valid_nv["target_date"] - pd.Timedelta(hours=4), valid_nv["error"], width=0.38, color=PALETTE["amber"], alpha=0.75, label="Seasonal Naive error")
    axe.bar(valid_sel["target_date"] + pd.Timedelta(hours=4), valid_sel["error"], width=0.38, color=BACKTEST_COLOR, label="Selected model error")
    axe.set_ylabel("Error (pred − actual)")
    axe.legend(loc="lower left", fontsize=7.5, ncol=2)
    axe.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.TU, interval=1))
    axe.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.setp(axe.get_xticklabels(), rotation=45, ha="right")
    fig.suptitle("Figure 13 — Chronological 7-Day Backtesting (Sep 1 – Nov 30, 2026; each fold refit using data ≤ origin)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 14 — final forecast
# ---------------------------------------------------------------------------

def plot_final_forecast(daily: pd.DataFrame, preds: pd.DataFrame, summary: dict[str, Any], out: Path) -> Path:
    hist = daily[(daily["Date"] >= pd.Timestamp("2026-11-01")) & (daily["Date"] <= pd.Timestamp(HISTORICAL_END_DATE))]
    ref = hist[hist["Date"] >= pd.Timestamp("2026-11-24")]
    fc = pd.DataFrame(summary["seven_day_forecasts"])
    fc["Date"] = pd.to_datetime(fc["Date"])
    has_pi = bool(summary["prediction_intervals"]["included"])

    fig, ax = plt.subplots(figsize=(13, 5.4))
    _shade_outage(ax)
    ax.axvspan(pd.Timestamp("2026-11-24") - pd.Timedelta(hours=12), pd.Timestamp("2026-11-30") + pd.Timedelta(hours=12),
               color=PALETTE["amber"], alpha=0.08, zorder=0, label="Baseline reference week (Nov 24–30)")
    ax.axvline(pd.Timestamp(HISTORICAL_END_DATE) + pd.Timedelta(hours=12), color=PALETTE["slate"], linewidth=1.1, linestyle=":")
    ax.text(pd.Timestamp(HISTORICAL_END_DATE) + pd.Timedelta(hours=16), hist["Total"].max() * 1.12, "Historical cutoff\nNov 30, 2026",
            fontsize=8, color=PALETTE["slate"], va="top")
    ax.plot(hist["Date"], hist["Total"], **ACTUAL_STYLE, marker="o", markersize=3, label="Actual daily Total (Nov 1 – Nov 30)")
    if has_pi:
        lo = summary["prediction_intervals"]["nominal_coverage"]
        ax.fill_between(fc["Date"], fc["lower_bound_80_exact"], fc["upper_bound_80_exact"], color=FORECAST_COLOR, alpha=0.15,
                        label=f"Approx. {lo:.0%} empirical interval")
    # connect last actual to first forecast for readability
    ax.plot([hist["Date"].iloc[-1], fc["Date"].iloc[0]], [hist["Total"].iloc[-1], fc["selected_prediction_exact"].iloc[0]],
            color=FORECAST_COLOR, linewidth=1.0, linestyle=":")
    ax.plot(fc["Date"], fc["selected_prediction_exact"], color=FORECAST_COLOR, linewidth=2.4, marker="o", markersize=6,
            label="Final forecast — XGBoost · full history")
    ax.plot(fc["Date"], fc["seasonal_naive_exact"], **NAIVE_STYLE, marker="D", markersize=5, label="Seasonal Naive forecast (= Nov 24–30)")
    for _, r in fc.iterrows():
        top = r["upper_bound_80_exact"] if has_pi else r["selected_prediction_exact"]
        ax.text(r["Date"], top + 90, f"{r['selected_prediction_rounded']:,}", ha="center", fontsize=7.6,
                color=FORECAST_COLOR, fontweight="bold")
    dec3 = fc.loc[fc["Date"] == pd.Timestamp("2026-12-03")].iloc[0]
    ax.annotate(f"Dec 3 naive = {dec3['seasonal_naive_rounded']:,}\n(copies Thanksgiving)",
                xy=(dec3["Date"], dec3["seasonal_naive_exact"]), xytext=(dec3["Date"] + pd.Timedelta(days=1.2), 300),
                fontsize=8, color=PALETTE["amber"], arrowprops={"arrowstyle": "->", "color": PALETTE["amber"]})
    ax.annotate("Thanksgiving", xy=(THANKSGIVING_2026, ref.set_index("Date").at[THANKSGIVING_2026, "Total"]),
                xytext=(THANKSGIVING_2026 - pd.Timedelta(days=6), 400), fontsize=8, color=PALETTE["navy"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["navy"]})
    ax.set_ylim(0, hist["Total"].max() * 1.18)
    ax.set_xlim(pd.Timestamp("2026-10-31"), pd.Timestamp("2026-12-09"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_ylabel("Daily bicycle crossings")
    ax.legend(loc="upper left", fontsize=7.8, ncol=2)
    fig.suptitle("Figure 14 — December 1–7, 2026 Daily Forecast vs. Seasonal Naive (no December actuals used)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 15 — residual analysis
# ---------------------------------------------------------------------------

def plot_residual_analysis(bt: pd.DataFrame, selected_id: str, out: Path) -> Path:
    v = bt[bt["is_valid_eval_target"].eq(True)]
    sel = v[v["model_id"] == selected_id]
    nv = v[v["model_id"] == BASELINE_ID]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))

    ax = axes[0]
    steps = sorted(sel["horizon_step"].unique())
    mae_sel = sel.groupby("horizon_step")["abs_error"].mean().reindex(steps)
    mae_nv = nv.groupby("horizon_step")["abs_error"].mean().reindex(steps)
    x = np.arange(len(steps))
    ax.bar(x - 0.2, mae_nv, width=0.4, color=PALETTE["amber"], label="Seasonal Naive")
    ax.bar(x + 0.2, mae_sel, width=0.4, color=BACKTEST_COLOR, label="Selected model")
    dow_lbl = sel.groupby("horizon_step")["day_of_week"].first().reindex(steps).str[:3]
    ax.set_xticks(x)
    ax.set_xticklabels([f"h={s}\n{d}" for s, d in zip(steps, dow_lbl)], fontsize=8)
    ax.set_ylabel("MAE (daily crossings)")
    ax.set_title("MAE by Forecast Horizon")
    ax.legend(fontsize=7.8)

    ax = axes[1]
    lim = max(sel["actual_count"].max(), sel["predicted_count"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color=PALETTE["slate"], linestyle=":", linewidth=1)
    ax.scatter(nv["actual_count"], nv["predicted_count"], s=16, color=PALETTE["amber"], alpha=0.55, label="Seasonal Naive")
    ax.scatter(sel["actual_count"], sel["predicted_count"], s=18, color=BACKTEST_COLOR, alpha=0.85, label="Selected model")
    hol = sel[sel["is_holiday"].eq(True)]
    if len(hol):
        ax.scatter(hol["actual_count"], hol["predicted_count"], s=70, facecolors="none", edgecolors=PALETTE["coral"], linewidths=1.4,
                   label="Holiday target days")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Actual daily crossings")
    ax.set_ylabel("Predicted daily crossings")
    ax.set_title("Predicted vs. Actual (84 scored days)")
    ax.legend(fontsize=7.6, loc="upper left")

    ax = axes[2]
    ratios = np.log1p(sel["actual_count"].to_numpy(float)) - np.log1p(sel["predicted_count"].to_numpy(float))
    ax.hist(ratios, bins=18, color=BACKTEST_COLOR, alpha=0.8, edgecolor="white")
    q10, q90 = np.quantile(ratios, [0.1, 0.9])
    for q, lbl in [(q10, "10th pct"), (q90, "90th pct")]:
        ax.axvline(q, color=PALETTE["coral"], linestyle="--", linewidth=1.3)
        ax.text(q, ax.get_ylim()[1] * 0.92, f" {lbl}\n {q:+.3f}", fontsize=7.6, color=PALETTE["coral"])
    ax.axvline(0, color=PALETTE["slate"], linewidth=0.8)
    ax.set_xlabel("log((actual+1)/(pred+1))")
    ax.set_ylabel("Count of days")
    ax.set_title("Selected-Model Log-Ratio Residuals")

    fig.suptitle("Figure 15 — Backtest Residual Analysis (valid observed days only; outage days excluded)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 16 — feature importance (selected tree model only)
# ---------------------------------------------------------------------------

def plot_feature_importance(daily: pd.DataFrame, summary: dict[str, Any], out: Path) -> Path | None:
    if summary["selected_model_family"] not in ("xgboost", "hist_gradient_boosting_fallback"):
        return None
    from src.daily_forecast import XGB_FEATURE_COLUMNS, fit_xgboost_forecaster

    hist = daily[daily["Date"] <= pd.Timestamp(HISTORICAL_END_DATE)].reset_index(drop=True)
    fitted = fit_xgboost_forecaster(hist, HISTORICAL_END_DATE, training_window=summary["selected_training_window"],
                                    feature_columns=XGB_FEATURE_COLUMNS)
    if fitted.backend != "xgboost":
        return None
    gain = fitted.estimator.get_booster().get_score(importance_type="gain")
    imp = pd.Series({f: gain.get(f, 0.0) for f in fitted.feature_columns})
    imp = (imp / imp.sum() * 100.0).sort_values()

    fig, ax = plt.subplots(figsize=(10, 6.2))
    lag_like = ("lag", "rolling", "clean")
    cols = [PALETTE["teal"] if k.startswith(lag_like) else (PALETTE["coral"] if "holiday" in k else PALETTE["blue"]) for k in imp.index]
    ax.barh(imp.index, imp.values, color=cols)
    for i, v in enumerate(imp.values):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=7.6)
    ax.set_xlabel("Share of total gain (%)")
    ax.legend(handles=[
        Patch(facecolor=PALETTE["teal"], label="Lagged / rolling Total (shifted, causal)"),
        Patch(facecolor=PALETTE["blue"], label="Calendar / regime (timestamp-derived)"),
        Patch(facecolor=PALETTE["coral"], label="Holiday flags (calendar)"),
    ], loc="lower right", fontsize=8)
    ax.set_title(f"Final model refit on {fitted.train_rows:,} complete days through Nov 30, 2026")
    fig.suptitle("Figure 16 — XGBoost Feature Importance (gain)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def generate_task2_figures(figures_dir: Path = FIGURES_DIR) -> list[Path]:
    ensure_directories()
    _configure_plot_style()
    d = _load_inputs()
    selected_id = d["summary"]["selected_model"]
    paths = [
        plot_model_comparison(d["comparison"], selected_id, figures_dir / "11_daily_model_comparison.png"),
        plot_training_window_comparison(d["windows"], d["comparison"], selected_id, figures_dir / "12_training_window_comparison.png"),
        plot_backtest(d["daily"], d["bt"], selected_id, figures_dir / "13_daily_backtest.png"),
        plot_final_forecast(d["daily"], d["preds"], d["summary"], figures_dir / "14_daily_forecast.png"),
        plot_residual_analysis(d["bt"], selected_id, figures_dir / "15_daily_residual_analysis.png"),
    ]
    fi = plot_feature_importance(d["daily"], d["summary"], figures_dir / "16_feature_importance.png")
    if fi is not None:
        paths.append(fi)
    return paths


if __name__ == "__main__":
    for p in generate_task2_figures():
        print(f"Saved {p}")
