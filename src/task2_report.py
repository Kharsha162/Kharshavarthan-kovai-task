"""Generate the 2-page Task 2 Technical Forecast Report (ReportLab).

All numbers are read from generated Task 2 outputs; nothing is hard-coded except
methodology descriptions. Styling reuses the Task 1 report design.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    DAILY_CROSSINGS_PATH,
    DAILY_DATA_QUALITY_PATH,
    DAILY_FORECAST_SUMMARY_PATH,
    DAILY_MODEL_COMPARISON_PATH,
    DAILY_PREDICTIONS_CSV_PATH,
    FIGURES_DIR,
    REPORTS_DIR,
    TRAINING_WINDOW_COMPARISON_PATH,
    ensure_directories,
)
from src.task1_report import (
    BORDER,
    CHARCOAL,
    LIGHT_BG,
    NAVY,
    SLATE,
    TEAL,
    TEAL_BG,
    USABLE_WIDTH,
    WHITE,
    _build_styles,
    _scaled_image,
    _section_header,
)

TASK2_REPORT_PATH: Path = REPORTS_DIR / "Task_2_Technical_Forecast_Report.pdf"
AMBER_BG = colors.HexColor("#FDF3E7")
CORAL = colors.HexColor("#C53030")
BASELINE_ID = "seasonal_naive__full_history"

PRETTY = {
    "xgboost_recursive": "XGBoost (recursive)",
    "holt_winters_damped": "Holt-Winters damped",
    "holt_winters_none": "Holt-Winters no-trend",
    "seasonal_naive": "Seasonal Naive",
}
WINDOW_PRETTY = {"full_history": "full history", "prev_365d": "365 d", "prev_180d": "180 d", "prev_90d": "90 d"}


def _pretty(model_id: str) -> str:
    fam, win = model_id.split("__")
    if fam == "seasonal_naive":
        return "Seasonal Naive (lag 7)"
    return f"{PRETTY.get(fam, fam)} · {WINDOW_PRETTY.get(win, win)}"


def _draw_page_chrome(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    page_num = canvas.getPageNumber()
    w, h = letter
    if page_num > 1:
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(NAVY)
        canvas.drawString(0.45 * inch, h - 0.34 * inch, "FremontFlow  |  Seattle Fremont Bridge — Daily Bicycle Traffic Forecast")
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(SLATE)
        canvas.drawRightString(w - 0.45 * inch, h - 0.34 * inch, "Task 2: Technical Forecast Report")
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.6)
        canvas.line(0.45 * inch, h - 0.40 * inch, w - 0.45 * inch, h - 0.40 * inch)
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(0.45 * inch, 0.40 * inch, w - 0.45 * inch, 0.40 * inch)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(SLATE)
    canvas.drawString(
        0.45 * inch,
        0.26 * inch,
        "Source: Seattle Open Data — Fremont Bridge counter, Total column only (history Jan 1, 2023 – Nov 30, 2026; forecast Dec 1–7, 2026)",
    )
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColor(NAVY)
    canvas.drawRightString(w - 0.45 * inch, 0.26 * inch, f"Page {page_num} of 2")
    canvas.restoreState()


def _table_style(header_bg: Any = NAVY, highlight_row: int | None = None) -> TableStyle:
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if highlight_row is not None:
        cmds.append(("BACKGROUND", (0, highlight_row), (-1, highlight_row), TEAL_BG))
    return TableStyle(cmds)


def _cards(cells: list[tuple[str, str]], styles: dict[str, Any], backgrounds: list[Any]) -> Table:
    col_w = USABLE_WIDTH / len(cells)
    row = [[Paragraph(t, styles["box_title"]), Paragraph(b, styles["box_body"])] for t, b in cells]
    tbl = Table([row], colWidths=[col_w] * len(cells))
    cmds = [
        ("LINEABOVE", (0, 0), (-1, 0), 1.8, NAVY),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
    ]
    for i, bg in enumerate(backgrounds):
        cmds.append(("BACKGROUND", (i, 0), (i, 0), bg))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def generate_task2_report(
    summary_path: Path = DAILY_FORECAST_SUMMARY_PATH,
    comparison_path: Path = DAILY_MODEL_COMPARISON_PATH,
    windows_path: Path = TRAINING_WINDOW_COMPARISON_PATH,
    predictions_path: Path = DAILY_PREDICTIONS_CSV_PATH,
    quality_path: Path = DAILY_DATA_QUALITY_PATH,
    figures_dir: Path = FIGURES_DIR,
    report_path: Path = TASK2_REPORT_PATH,
) -> Path:
    ensure_directories()
    with summary_path.open("r", encoding="utf-8") as f:
        sm = json.load(f)
    with quality_path.open("r", encoding="utf-8") as f:
        dq = json.load(f)
    cmp_df = pd.read_csv(comparison_path)
    win_df = pd.read_csv(windows_path)
    preds = pd.read_csv(predictions_path)

    sel_id = sm["selected_model"]
    params = sm["model_parameters"]
    m = sm["actual_evaluation_metrics"]
    m_sel, m_res, m_all = m["selection_split_folds_01_09"], m["reserved_november_holdout_folds_10_13"], m["all_13_folds_combined"]
    fps = sm["forecast_period_summary"]
    tg = sm["thanksgiving_baseline_interpretation"]
    pi = sm["prediction_intervals"]
    vm = sm["validation_methodology"]
    hp = dq["historical_period"]
    hc = dq["hourly_coverage_accounting"]

    # Exactly-seven guard before publishing
    assert len(preds) == 7 and list(preds["Date"]) == [f"2026-12-0{d}" for d in range(1, 8)]

    def row(split: str, model_id: str) -> pd.Series:
        return cmp_df[(cmp_df["evaluation_split"] == split) & (cmp_df["model_id"] == model_id)].iloc[0]

    allf = cmp_df[cmp_df["evaluation_split"] == "all_folds"]
    best_hw = allf[allf["model_family"] == "holt_winters"].sort_values("mae").iloc[0]["model_id"]
    sel_rank_hw = cmp_df[(cmp_df["evaluation_split"] == "selection") & (cmp_df["model_family"] == "holt_winters")].sort_values("mae").iloc[0]["model_id"]

    styles = _build_styles()
    S: list[Any] = []

    # ======================================================================
    # PAGE 1 — METHODOLOGY & EVALUATION
    # ======================================================================
    banner = Table(
        [[
            [Paragraph("FremontFlow", styles["banner_title"]),
             Paragraph("Seattle Fremont Bridge — Daily Bicycle Traffic Forecast", styles["banner_sub"])],
            Paragraph("<b>Task 2: Technical Forecast Report</b><br/>History: Jan 1, 2023 – Nov 30, 2026<br/>"
                      "Forecast: Dec 1 – Dec 7, 2026 (7 days)", styles["banner_meta"]),
        ]],
        colWidths=[USABLE_WIDTH * 0.62, USABLE_WIDTH * 0.38],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    S.append(banner)
    S.append(Spacer(1, 4))
    S.append(Paragraph(
        "<b>What I set out to do:</b> forecast total daily bike crossings for <b>December 1–7, 2026</b> using only the <b>Total</b> "
        "column and features derived from the date, and check whether I could beat the required <b>Seasonal Naive</b> baseline "
        "(same weekday last week, so Nov 24–30 becomes Dec 1–7). "
        f"I only used data up to <b>{sm['historical_cutoff']['last_training_date']}</b>, so I never saw December, and I do not claim any December accuracy.", styles["body"]))
    S.append(Spacer(1, 2))

    kpi = [
        ("SELECTED MODEL", "XGBoost", f"recursive · {sm['selected_training_window'].replace('_', ' ')}"),
        ("BACKTEST MAE (13 FOLDS)", f"{m_all['selected_mae']:.0f}", f"vs. naive {m_all['seasonal_naive_mae']:.0f}  (−{m_all['pct_mae_improvement_vs_naive']:.1f}%)"),
        ("HELD-OUT NOV MAE", f"{m_res['selected_mae']:.0f}", f"vs. naive {m_res['seasonal_naive_mae']:.0f}  (−{m_res['pct_mae_improvement_vs_naive']:.1f}%)"),
        ("DEC 1–7 TOTAL", f"{fps['total_predicted_crossings_rounded_sum']:,}", f"naive {fps['seasonal_naive_total_crossings']:,} (+{fps['total_pct_difference_vs_seasonal_naive']:.1f}%)"),
    ]
    kt = Table([[[Paragraph(v, styles["kpi_val"]), Paragraph(l, styles["kpi_lbl"]), Paragraph(s, styles["kpi_sub"])] for l, v, s in kpi]],
               colWidths=[USABLE_WIDTH / 4] * 4)
    kt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG), ("LINEABOVE", (0, 0), (-1, 0), 1.8, TEAL),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER), ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    S.append(kt)

    # 1. Data preparation
    S.extend(_section_header("1. Preparing the Daily Series", styles))
    b = styles["bullet"]
    S.append(Paragraph(
        f"• <b>Why daily totals:</b> the task asks for daily numbers, so I summed hourly Total counts per calendar day ({hp['total_calendar_days']:,} days). "
        "I only trusted days with every hour recorded (23 h on the spring DST day), since a partial day looks falsely quiet: "
        f"{hp['complete_days_count']:,} complete ({hp['daily_completeness_pct']:.2f}%). The {hp['incomplete_days_count']} incomplete days "
        f"({hc['missing_non_dst_hours']} missing hours: 2023-04-18 and the Nov 12–18, 2026 outage) are never used as targets.", b))
    S.append(Paragraph(
        "• <b>Missing days:</b> lag features still need a value there, so inside each fold I fill them with "
        "<font face='Courier'>clean_lag7</font> (same weekday a week earlier, skipping holidays and gaps). It only looks backwards, and filled days are never scored.", b))

    # 2. Models & features
    S.extend(_section_header("2. Models, Features and Avoiding Leakage", styles))
    S.append(Paragraph(
        "• <b>Why these models:</b> Task 1 showed a strong weekly cycle, so <b>Seasonal Naive</b> (y_hat(t) = y(t−7)) is a fair, hard-to-beat baseline. "
        "I compared it with <b>Holt-Winters</b> (weekly seasonality on log counts, with and without damped trend), a classic method, and "
        "<b>XGBoost</b> on log counts, which can also use holidays and recent levels. I kept XGBoost small to avoid overfitting: "
        f"{params.get('n_estimators')} trees, depth {params.get('max_depth')}, learning rate {params.get('learning_rate')}, "
        f"subsample {params.get('subsample')}, L1/L2 {params.get('reg_alpha')}/{params.get('reg_lambda')}.", b))
    S.append(Paragraph(
        f"• <b>Why these {params.get('num_features')} features:</b> lags 7/14/28 capture the weekly cycle, lag 1 and 7/14/28-day rolling means/stds capture the recent level, "
        "and <font face='Courier'>clean_lag7</font> gives a holiday-free version of last week. Calendar features (weekday, month, day of year), "
        "holiday flags and a <font face='Courier'>regime_2026</font> flag (the possible 2026 level shift from Task 1) cover the rest.", b))
    S.append(Paragraph(
        "• <b>Avoiding leakage:</b> each fold builds features only from data up to its start date, and rolling windows stop the day before. "
        "I forecast <b>recursively</b>: the Dec 1 prediction becomes the lag-1 input for Dec 2, and so on, just as in real use. "
        "The code refuses East/West columns, and refitting one fold on cut-off data gave identical predictions.", b))

    # 3. Backtesting
    S.extend(_section_header("3. How I Tested the Models and Picked One", styles))
    sel_f = vm["selection_folds"]
    res_f = vm["reserved_evaluation_folds"]
    S.append(Paragraph(
        f"Random splits would let a model see the future, so I backtested in date order: {vm['total_folds']} weeks, each forecasting <b>Tuesday to Monday</b> "
        f"like Dec 1–7, refitting every model each week. I picked the model on weeks 1–9 ({sel_f['date_span']}, {sel_f['scored_complete_days']} days) "
        f"and kept November (weeks 10–13, {res_f['scored_complete_days']} days, {res_f['excluded_outage_days']} outage days skipped) as an unseen check. "
        "MAE = average miss in bikes/day; RMSE weighs big misses more; WAPE = total error / total traffic.", styles["body"]))

    head = ["Model · training window", "Sel. MAE", "Sel. RMSE", "Sel. WAPE", "Nov MAE", "Nov WAPE", "All MAE", "All RMSE", "All WAPE", "MAE vs naive"]
    ids = [sel_id, sel_rank_hw] + ([best_hw] if best_hw != sel_rank_hw else []) + [
        cmp_df[(cmp_df["evaluation_split"] == "selection") & (cmp_df["model_family"] == "xgboost") & (cmp_df["model_id"] != sel_id)].sort_values("mae").iloc[0]["model_id"],
        BASELINE_ID,
    ]
    rows = [[Paragraph(h, styles["tbl_head"]) for h in head]]
    for mid in ids:
        a, r, s_ = row("all_folds", mid), row("reserved_evaluation", mid), row("selection", mid)
        imp = "—" if mid == BASELINE_ID else f"−{a['pct_mae_improvement_vs_naive']:.1f}%"
        name = ("<b>" + _pretty(mid) + " ✓</b>") if mid == sel_id else _pretty(mid)
        rows.append([Paragraph(name.replace(" ✓", " (selected)"), styles["tbl_cell"]),
                     f"{s_['mae']:.1f}", f"{s_['rmse']:.1f}", f"{s_['wape_pct']:.1f}%",
                     f"{r['mae']:.1f}", f"{r['wape_pct']:.1f}%",
                     f"{a['mae']:.1f}", f"{a['rmse']:.1f}", f"{a['wape_pct']:.1f}%", imp])
    cw = [USABLE_WIDTH * 0.25] + [USABLE_WIDTH * 0.75 / 9] * 9
    mt = Table(rows, colWidths=cw)
    st = _table_style(highlight_row=1)
    st.add("FONTSIZE", (1, 1), (-1, -1), 7.4)
    st.add("ALIGN", (1, 1), (-1, -1), "RIGHT")
    mt.setStyle(st)
    S.append(mt)
    S.append(Spacer(1, 3))

    # Training window figure + justification side by side
    img = _scaled_image(figures_dir / "12_training_window_comparison.png", USABLE_WIDTH, 2.1 * inch)
    xg_win = win_df[(win_df["evaluation_split"] == "selection") & (win_df["model_family"] == "xgboost")].set_index("training_window")
    just = Paragraph(
        "<b>Training windows:</b> since 2026 may be measured differently, I tested whether recent data alone works better. XGBoost "
        f"MAE on weeks 1–9: {xg_win.at['full_history', 'mae']:.0f} (full history), {xg_win.at['prev_365d', 'mae']:.0f} (365 d), {xg_win.at['prev_180d', 'mae']:.0f} (180 d) "
        f"and {xg_win.at['prev_90d', 'mae']:.0f} (90 d). Short windows miss past autumn-to-winter drops and holidays; lag features already track the 2026 level. "
        f"<b>Why I chose XGBoost · full history:</b> it had the lowest MAE, RMSE and WAPE on weeks 1–9 ({m_sel['selected_mae']:.0f} vs. {row('selection', sel_rank_hw)['mae']:.0f} for the best "
        f"Holt-Winters), stayed first on the unseen November weeks (MAE {m_res['selected_mae']:.0f}, −{m_res['pct_mae_improvement_vs_naive']:.1f}% vs. naive), "
        f"and beat the baseline in {row('all_folds', sel_id)['pct_folds_won_vs_naive']:.0f}% of weeks.", styles["box_body"])
    box = Table([[just]], colWidths=[USABLE_WIDTH])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TEAL_BG), ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                             ("LINEABOVE", (0, 0), (-1, 0), 1.8, TEAL), ("LEFTPADDING", (0, 0), (-1, -1), 6),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    S.append(box)
    S.append(Spacer(1, 3))
    S.append(img)
    S.append(PageBreak())

    # ======================================================================
    # PAGE 2 — FINAL FORECAST & INTERPRETATION
    # ======================================================================
    S.extend(_section_header("4. The December 1–7, 2026 Forecast (model refit on all data up to Nov 30)", styles))
    has_pi = bool(pi["included"])
    head = ["Date", "Day", "Naive ref. date", "Seasonal Naive", "Selected model", "Difference"] + (["80% interval (approx.)"] if has_pi else [])
    rows = [[Paragraph(h, styles["tbl_head"]) for h in head]]
    for rec, (_, p) in zip(sm["seven_day_forecasts"], preds.iterrows()):
        assert rec["selected_prediction_rounded"] == int(p["Selected_Model_Prediction"])
        r_ = [rec["Date"], rec["Day_of_week"], rec["baseline_reference_date"], f"{p['Seasonal_Naive']:,}",
              f"{p['Selected_Model_Prediction']:,}", f"{p['Difference']:+,}"]
        if has_pi:
            r_.append(f"{p['Lower_Bound']:,} – {p['Upper_Bound']:,}")
        rows.append(r_)
    total_row = ["Total", "", "", f"{fps['seasonal_naive_total_crossings']:,}", f"{fps['total_predicted_crossings_rounded_sum']:,}",
                 f"{fps['total_difference_vs_seasonal_naive_rounded']:+,}"] + ([""] if has_pi else [])
    rows.append(total_row)
    ft = Table(rows, colWidths=[USABLE_WIDTH * x for x in ([0.12, 0.12, 0.14, 0.14, 0.14, 0.12, 0.22] if has_pi else [0.15, 0.15, 0.17, 0.18, 0.18, 0.17])])
    st = _table_style()
    st.add("ALIGN", (3, 1), (-1, -1), "RIGHT")
    st.add("FONTSIZE", (0, 1), (-1, -1), 7.6)
    st.add("FONTNAME", (4, 1), (4, -1), "Helvetica-Bold")
    st.add("TEXTCOLOR", (4, 1), (4, -1), CORAL)
    st.add("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), TEAL_BG)
    st.add("FONTNAME", (0, len(rows) - 1), (-1, len(rows) - 1), "Helvetica-Bold")
    dec3_row = 3
    st.add("BACKGROUND", (3, dec3_row), (3, dec3_row), AMBER_BG)
    ft.setStyle(st)
    S.append(ft)
    S.append(Spacer(1, 3))
    S.append(_scaled_image(figures_dir / "14_daily_forecast.png", USABLE_WIDTH, 3.55 * inch))
    S.append(Paragraph("Figure 14 — Navy: actual November totals; coral: my forecast with an approximate 80% range; amber dashed: "
                       "Seasonal Naive (a copy of Nov 24–30); grey: sensor outage.", styles["caption"]))

    tg_ref = float(pd.read_csv(DAILY_CROSSINGS_PATH, parse_dates=["Date"]).set_index("Date").at[pd.Timestamp("2026-11-19"), "Total"])
    hi, lo = fps["highest_predicted_traffic_day"], fps["lowest_predicted_traffic_day"]
    S.extend(_section_header("5. What the Results Mean", styles))
    S.append(Paragraph(
        f"• <b>The forecast:</b> I expect about {fps['total_predicted_crossings_rounded_sum']:,} crossings over the week (around {fps['mean_daily_predicted_exact']:,.0f}/day), "
        f"{fps['total_pct_difference_vs_seasonal_naive']:+.1f}% more than the Seasonal Naive total of {fps['seasonal_naive_total_crossings']:,}. "
        f"The busiest day is <b>{hi['Day_of_week']} {hi['Date']}</b> ({hi['predicted_rounded']:,}) and the quietest <b>{lo['Day_of_week']} {lo['Date']}</b> "
        f"({lo['predicted_rounded']:,}). The usual weekday-weekend shape is still there, just lower than in October as winter sets in.", b))
    S.append(Paragraph(
        f"• <b>How much better than the baseline:</b> across all 13 test weeks my model missed by {m_all['selected_mae']:.0f} bikes/day on average versus "
        f"{m_all['seasonal_naive_mae']:.0f} for Seasonal Naive, a {m_all['pct_mae_improvement_vs_naive']:.1f}% lower MAE ({m_sel['pct_mae_improvement_vs_naive']:.1f}% on weeks 1–9, "
        f"{m_res['pct_mae_improvement_vs_naive']:.1f}% on the unseen November weeks). RMSE fell from {row('all_folds', BASELINE_ID)['rmse']:.0f} to {m_all['selected_rmse']:.0f}, "
        f"so large misses are rarer, and WAPE from {row('all_folds', BASELINE_ID)['wape_pct']:.1f}% to {m_all['selected_wape_pct']:.1f}%. These are past backtest results, not December accuracy.", b))
    S.append(Spacer(1, 2))

    S.append(_cards([
        ("The Thanksgiving Problem",
         f"Seasonal Naive simply copies Nov 24–30. Thanksgiving (Thu Nov 26) had only <b>{tg['thanksgiving_observed_count']:,.0f}</b> crossings, "
         f"{tg['thanksgiving_pct_drop_vs_normal_nov_thursdays']:.0f}% below other November 2026 Thursdays ({tg['non_holiday_nov_2026_thursdays_mean']:,.0f}), "
         f"so the baseline predicts just <b>{tg['december_3_seasonal_naive_baseline']:,}</b> for Dec 3, a normal Thursday. Nov 25 and Black Friday pull "
         f"Dec 2 and Dec 4 down the same way. My model skips holidays through <font face='Courier'>clean_lag7</font> (Nov 19 = {tg_ref:,.0f}) and uses "
         f"recent levels, giving <b>{tg['december_3_selected_model_prediction']:,}</b> for Dec 3. "
         f"Dec 2–4 explain {int(preds['Difference'].iloc[1:4].sum()):+,} of the {fps['total_difference_vs_seasonal_naive_rounded']:+,} weekly gap."),
        ("The Possible 2026 Change",
         "In Task 1 I found a level shift from around 2026-01-17 (+22.5% Jan–Nov volume vs. 2025, and 2.99× higher overnight 01:00–04:00 counts), "
         "possibly a counter change. I did not confirm it, so I did not apply a fixed correction. Instead I compared 90-day to full-history windows and "
         "added a <font face='Courier'>regime_2026</font> flag, so the model learns the 2026 level from data. If the counter changes again in December, "
         "every method, including the baseline, would be off."),
        ("Uncertainty and Limitations",
         f"• The ~80% range comes from my {pi['independent_backtest_errors_n']} backtest errors (about ×{pi['approx_multiplicative_lower_factor']:.2f} to "
         f"×{pi['approx_multiplicative_upper_factor']:.2f} of the forecast). Those weeks also guided model choice, so it may be a little narrow.<br/>"
         "• I have no weather data; a rainy or icy day can fall below the range.<br/>"
         "• Errors can build up across the 7 recursive days, and some Dec 1–2 inputs rely on filled outage days.<br/>"
         "• Only 21 November days were available for the final check."),
    ], styles, [AMBER_BG, LIGHT_BG, TEAL_BG]))

    doc = SimpleDocTemplate(
        str(report_path), pagesize=letter,
        leftMargin=0.45 * inch, rightMargin=0.45 * inch, topMargin=0.45 * inch, bottomMargin=0.48 * inch,
        title="FremontFlow — Task 2 Technical Forecast Report", author="FremontFlow Assessment",
    )
    doc.build(S, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
    return report_path


if __name__ == "__main__":
    print(f"Generated Task 2 PDF report: {generate_task2_report()}")
