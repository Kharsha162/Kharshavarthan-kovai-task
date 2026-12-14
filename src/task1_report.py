"""Generate the mandatory 2-page Task 1 Data Insights PDF Report using ReportLab."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Allow direct execution via `python src/task1_report.py` or `python -m src.task1_report`
PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from src.config import (
    DATA_QUALITY_SUMMARY_PATH,
    EDA_METRICS_PATH,
    FIGURES_DIR,
    TASK1_REPORT_PATH,
    ensure_directories,
)

# Editorial color palette: Navy, Teal, and Neutral Slate
NAVY = colors.HexColor("#1B365D")
TEAL = colors.HexColor("#2C7A7B")
CHARCOAL = colors.HexColor("#1A202C")
SLATE = colors.HexColor("#4A5568")
LIGHT_BG = colors.HexColor("#F4F7FA")
TEAL_BG = colors.HexColor("#EBF5F5")
BORDER = colors.HexColor("#CBD5E0")
WHITE = colors.white

USABLE_WIDTH = letter[0] - 0.9 * inch  # 7.6 in (0.45 in left/right margins)


def _scaled_image(path: Path, max_width: float, max_height: float) -> Image:
    """Create a ReportLab Image preserving exact aspect ratio within bounds."""
    with PILImage.open(path) as im:
        w_px, h_px = im.size
    aspect = w_px / h_px
    width = max_width
    height = width / aspect
    if height > max_height:
        height = max_height
        width = height * aspect
    return Image(str(path), width=width, height=height)


def _draw_page_chrome(canvas: Any, doc: Any) -> None:
    """Draw subtle header rule on page 2 and consistent footer with page numbers."""
    canvas.saveState()
    page_num = canvas.getPageNumber()
    w, h = letter

    # Subtle running header on Page 2
    if page_num > 1:
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(NAVY)
        canvas.drawString(0.45 * inch, h - 0.34 * inch, "FremontFlow  |  Seattle Fremont Bridge — Bicycle Traffic Insights")
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(SLATE)
        canvas.drawRightString(w - 0.45 * inch, h - 0.34 * inch, "Task 1: Data Insights Report")
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.6)
        canvas.line(0.45 * inch, h - 0.40 * inch, w - 0.45 * inch, h - 0.40 * inch)

    # Footer on every page
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(0.45 * inch, 0.40 * inch, w - 0.45 * inch, 0.40 * inch)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(SLATE)
    canvas.drawString(
        0.45 * inch,
        0.26 * inch,
        "Source: Seattle Open Data — Fremont Bridge Bicycle & Scooter Counter (Historical Window: Jan 1, 2023 – Nov 30, 2026)",
    )
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColor(NAVY)
    canvas.drawRightString(w - 0.45 * inch, 0.26 * inch, f"Page {page_num} of 2")
    canvas.restoreState()


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "banner_title": ParagraphStyle(
            "banner_title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=16.5,
            leading=19,
            textColor=WHITE,
            alignment=TA_LEFT,
            spaceAfter=2,
        ),
        "banner_sub": ParagraphStyle(
            "banner_sub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=12,
            textColor=colors.HexColor("#DCE8F5"),
            alignment=TA_LEFT,
        ),
        "banner_meta": ParagraphStyle(
            "banner_meta",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.5,
            textColor=colors.HexColor("#DCE8F5"),
            alignment=TA_RIGHT,
        ),
        "sec_head": ParagraphStyle(
            "sec_head",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.2,
            leading=12.5,
            textColor=NAVY,
            spaceBefore=6,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=10.8,
            textColor=CHARCOAL,
            spaceAfter=3,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.1,
            leading=10.6,
            textColor=CHARCOAL,
            leftIndent=9,
            firstLineIndent=-9,
            spaceAfter=2.2,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=14.5,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "kpi_lbl": ParagraphStyle(
            "kpi_lbl",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.2,
            leading=9.0,
            textColor=TEAL,
            alignment=TA_CENTER,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.0,
            leading=8.8,
            textColor=SLATE,
            alignment=TA_CENTER,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=7.3,
            leading=9.2,
            textColor=SLATE,
            alignment=TA_CENTER,
            spaceBefore=1.5,
            spaceAfter=4,
        ),
        "tbl_head": ParagraphStyle(
            "tbl_head",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9.2,
            textColor=WHITE,
        ),
        "tbl_cell": ParagraphStyle(
            "tbl_cell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.4,
            leading=9.3,
            textColor=CHARCOAL,
        ),
        "box_title": ParagraphStyle(
            "box_title",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10.0,
            textColor=NAVY,
            spaceAfter=2,
        ),
        "box_body": ParagraphStyle(
            "box_body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=9.7,
            textColor=CHARCOAL,
        ),
    }


def _section_header(title: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    return [
        Paragraph(title, styles["sec_head"]),
        HRFlowable(width="100%", thickness=0.9, color=TEAL, spaceBefore=0, spaceAfter=4),
    ]


def generate_task1_report(
    quality_summary_path: Path = DATA_QUALITY_SUMMARY_PATH,
    eda_metrics_path: Path = EDA_METRICS_PATH,
    figures_dir: Path = FIGURES_DIR,
    report_path: Path = TASK1_REPORT_PATH,
) -> Path:
    """Build the 2-page Task 1 Data Insights PDF Report from actual computed outputs."""
    ensure_directories()

    with quality_summary_path.open("r", encoding="utf-8") as f:
        dq = json.load(f)
    with eda_metrics_path.open("r", encoding="utf-8") as f:
        eda = json.load(f)

    ov = eda["overview"]
    se = eda["seasonal_analysis"]
    yoy = eda["year_over_year_analysis"]["by_year_jan_nov"]
    wk = eda["weekday_vs_weekend_analysis"]
    hr = eda["hourly_analysis"]
    hm = eda["heatmap_analysis"]
    an = eda["anomaly_and_holiday_analysis"]
    tg = an["thanksgiving_analysis"]
    overnight = eda["overnight_traffic_analysis"]
    ts = eda["time_series_seasonality"]
    dqi = eda["data_quality_impact"]

    cov = dq["date_coverage"]
    dcov = cov["daily_coverage_rule"]
    dst = dq["timestamp_and_dst_handling"]
    zeros = dq["zeros_and_outage_analysis"]
    imp = dq["imputation_summary"]
    reg = dq["directional_regimes"]

    styles = _build_styles()
    story: list[Any] = []

    # =========================================================================
    # PAGE 1: DATASET, DATA QUALITY AND SEASONAL INSIGHTS
    # =========================================================================

    # Banner
    banner_table = Table(
        [
            [
                [
                    Paragraph("FremontFlow", styles["banner_title"]),
                    Paragraph("Seattle Fremont Bridge — Bicycle Traffic Insights", styles["banner_sub"]),
                ],
                Paragraph(
                    "<b>Task 1: Data Insights Report</b><br/>"
                    "Period: Jan 1, 2023 – Nov 30, 2026<br/>"
                    "Source: Seattle Open Data (SDOT)",
                    styles["banner_meta"],
                ),
            ]
        ],
        colWidths=[USABLE_WIDTH * 0.65, USABLE_WIDTH * 0.35],
    )
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 5))

    # Objective & Dataset Scope
    story.append(
        Paragraph(
            "<b>Objective &amp; Scope:</b> Quantify historical bicycle and scooter traffic patterns across Seattle's Fremont Bridge "
            "(Seattle Open Data Combined Bicycle &amp; Scooter Counter, unmodified raw archive of "
            f"{dq['raw_dataset_ingestion']['raw_rows']:,} hourly rows) over the required historical window "
            f"<b>January 1, 2023 – November 30, 2026</b> ({cov['unique_hourly_timestamps_present']:,} hourly records; "
            "0 post-cutoff records used), establishing rigorous data-quality foundations for December 1–7, 2026 forecasting.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 3))

    # 4-Column KPI Strip
    kpi_data = [
        [
            [
                Paragraph("TOTAL CROSSINGS (VALID DAYS)", styles["kpi_lbl"]),
                Paragraph(f"{ov['total_crossings_valid_days']:,.0f}", styles["kpi_val"]),
                Paragraph(f"{ov['valid_daily_observations']:,} valid days ({ov['excluded_incomplete_days']} excl.)", styles["kpi_sub"]),
            ],
            [
                Paragraph("DAILY MEAN / MEDIAN", styles["kpi_lbl"]),
                Paragraph(f"{ov['mean_daily_crossings']:,.0f} / {ov['median_daily_crossings']:,.0f}", styles["kpi_val"]),
                Paragraph(f"Min {ov['min_daily_crossings']:,.0f} ({ov['min_daily_date']}) | Max {ov['max_daily_crossings']:,.0f}", styles["kpi_sub"]),
            ],
            [
                Paragraph("SEASONAL SWING", styles["kpi_lbl"]),
                Paragraph(f"+{se['busiest_vs_quietest_month_pct_higher']:.1f}% ({se['busiest_vs_quietest_month_ratio']}x)", styles["kpi_val"]),
                Paragraph(f"{se['busiest_month']} {se['busiest_month_mean_daily']:,.0f} vs. {se['quietest_month']} {se['quietest_month_mean_daily']:,.0f}/day", styles["kpi_sub"]),
            ],
            [
                Paragraph("HOURLY COMPLETENESS", styles["kpi_lbl"]),
                Paragraph(f"{100.0 * (1 - imp['raw_missing_total_rows'] / cov['expected_hourly_timestamps']):.2f}%", styles["kpi_val"]),
                Paragraph(f"0 missing timestamps | {imp['total_imputed_rows_eda']} hrs imputed", styles["kpi_sub"]),
            ],
        ]
    ]
    kpi_table = Table(kpi_data, colWidths=[USABLE_WIDTH / 4.0] * 4)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("LINEABOVE", (0, 0), (-1, 0), 2.0, TEAL),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(kpi_table)

    # Section 1: Data Quality & Cleaning Impact
    story.extend(_section_header("1. Data Coverage, Quality Audit & Cleaning Impact", styles))

    dq_rows = [
        [
            Paragraph("Audit Dimension", styles["tbl_head"]),
            Paragraph("Observed Finding", styles["tbl_head"]),
            Paragraph("Treatment &amp; Justification", styles["tbl_head"]),
        ],
        [
            Paragraph("<b>Coverage &amp; Schema</b>", styles["tbl_cell"]),
            Paragraph(
                f"{cov['unique_hourly_timestamps_present']:,}/{cov['expected_hourly_timestamps']:,} hours; "
                f"{dq['duplicates']['duplicate_extra_rows']} duplicates; {dq['invalid_counts']['total_invalid_observations']} negative/invalid; "
                f"{dq['total_equals_east_plus_west']['before_mismatches']} East+West≠Total mismatches.",
                styles["tbl_cell"],
            ),
            Paragraph(
                "Normalized to Date/Total/East/West; stripped commas from 4 Total strings (&gt;999); sorted chronologically ascending.",
                styles["tbl_cell"],
            ),
        ],
        [
            Paragraph("<b>Raw Missing &amp; DST</b>", styles["tbl_cell"]),
            Paragraph(
                f"{imp['raw_missing_total_rows']} raw NaNs ({100*imp['raw_missing_total_rows']/cov['expected_hourly_timestamps']:.4f}%): "
                f"{dst['dst_spring_nonexistent_rows']} spring-forward 02:00 AM + {imp['total_imputed_rows_eda']}h gap (2023-04-18 00:00–10:00). "
                f"{dst['dst_fall_ambiguous_rows']} fall-back 01:00 rows (1.65x–3.87x nearby Sun medians).",
                styles["tbl_cell"],
            ),
            Paragraph(
                "Spring 02:00 retained as NaN (nonexistent local hour). Apr 18 gap imputed via ±28d same-weekday-hour median "
                f"(+{dqi['total_trips_added_by_imputation']:,.0f} trips = {dqi['imputation_share_of_total_volume_pct']:.4f}% of volume). Fall-back kept in daily totals, excluded from hourly averages.",
                styles["tbl_cell"],
            ),
        ],
        [
            Paragraph("<b>Outage &amp; Zeros</b>", styles["tbl_cell"]),
            Paragraph(
                f"{zeros['genuine_zero_total_rows']} genuine overnight zeros; {zeros['suspected_zero_outage_rows']}h contiguous all-zero outage + "
                f"{zeros['outage_boundary_rows']} boundary hrs (2026-11-12 23:00 – 11-18 13:00).",
                styles["tbl_cell"],
            ),
            Paragraph(
                f"Genuine zeros preserved. {zeros['outage_combined_nan_rows']} outage+boundary hrs set to NaN (not fabricated). "
                f"Strict daily coverage rule excludes {dcov['excluded_days_count']} incomplete days (Nov 12–18). Total-only preserves all {imp['total_only_nan_rows_preserved']} NaNs.",
                styles["tbl_cell"],
            ),
        ],
    ]
    dq_tbl = Table(dq_rows, colWidths=[USABLE_WIDTH * 0.19, USABLE_WIDTH * 0.39, USABLE_WIDTH * 0.42])
    dq_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(dq_tbl)

    # Section 2: Seasonal & Year-over-Year Insights
    story.extend(_section_header("2. Seasonal Dynamics & Year-over-Year Trajectory (Jan–Nov Equivalent Window)", styles))

    y23, y24, y25, y26 = yoy[0], yoy[1], yoy[2], yoy[3]
    story.append(
        Paragraph(
            f"• <b>Strong Annual Seasonality:</b> Daily crossings peak in <b>{se['busiest_month']}</b> ({se['busiest_month_mean_daily']:,.1f}/day) "
            f"and trough in <b>{se['quietest_month']}</b> ({se['quietest_month_mean_daily']:,.1f}/day), a <b>+{se['busiest_vs_quietest_month_pct_higher']:.1f}%</b> "
            f"({se['busiest_vs_quietest_month_ratio']}x) swing. Summer averages {se['by_season']['Summer']['mean_daily']:,.0f}/day vs. Winter {se['by_season']['Winter']['mean_daily']:,.0f}/day.",
            styles["bullet"],
        )
    )
    story.append(
        Paragraph(
            f"• <b>Multi-Year Growth &amp; 2026 Measurement Caveat:</b> On a fair Jan–Nov basis, mean daily traffic grew from "
            f"<b>{y23['mean_daily']:,.0f}</b> (2023) → <b>{y24['mean_daily']:,.0f}</b> ({y24['yoy_pct_change']:+.1f}%) → "
            f"<b>{y25['mean_daily']:,.0f}</b> ({y25['yoy_pct_change']:+.1f}%) → <b>{y26['mean_daily']:,.0f}</b> ({y26['yoy_pct_change']:+.1f}% YoY, "
            f"{y26['cumulative_pct_change_vs_2023']:+.1f}% vs. 2023). However, 2026 growth coincides with a <b>3.0x overnight (01:00–04:00) surge</b> "
            f"({overnight['by_year']['2025']['mean_hourly_total']}/hr in 2025 → {overnight['by_year']['2026']['mean_hourly_total']}/hr in 2026) and a "
            "January 2026 directional shift — consistent with an <i>unconfirmed</i> counter measurement/sensitivity change hypothesis.",
            styles["bullet"],
        )
    )
    story.append(Spacer(1, 2))

    # Page 1 Visualizations (2 high-value charts)
    fig1 = _scaled_image(figures_dir / "01_monthly_traffic_trend.png", USABLE_WIDTH, 2.05 * inch)
    story.append(fig1)
    story.append(
        Paragraph(
            "Figure 1: Monthly mean daily crossings (Jan 2023 – Nov 2026, left) and calendar-month seasonality highlighting July peak vs. December trough (right).",
            styles["caption"],
        )
    )

    fig2 = _scaled_image(figures_dir / "02_year_over_year_comparison.png", USABLE_WIDTH, 1.98 * inch)
    story.append(fig2)
    story.append(
        Paragraph(
            "Figure 2: Equivalent Jan–Nov mean daily traffic by year (left) and monthly YoY curves (right); 2026 elevation is flagged as possibly affected by a measurement change.",
            styles["caption"],
        )
    )

    # =========================================================================
    # PAGE 2: TRAFFIC PATTERNS AND ACTIONABLE INSIGHTS
    # =========================================================================
    story.append(PageBreak())

    # Section 3: Weekday vs. Weekend & Hourly Commute Patterns
    story.extend(_section_header("3. Weekday vs. Weekend & Hourly Traffic Patterns", styles))
    story.append(
        Paragraph(
            f"• <b>Weekday Commuter Premium:</b> Weekdays average <b>{wk['weekday_mean_daily']:,.1f}</b> crossings/day (median {wk['weekday_median_daily']:,.0f}) "
            f"vs. weekends at <b>{wk['weekend_mean_daily']:,.1f}</b>/day — <b>+{wk['weekday_vs_weekend_mean_pct_higher']:.1f}%</b> higher. "
            f"Midweek peaks on <b>{wk['busiest_day_of_week']}</b> ({wk['busiest_day_mean']:,.0f}/day) vs. <b>{wk['quietest_day_of_week']}</b> ({wk['quietest_day_mean']:,.0f}/day). "
            f"Because daily autocorrelation inflates naive daily tests, pairing weekday vs. weekend means across {wk['statistical_tests']['paired_weekly_wilcoxon']['n_paired_weeks']} ISO weeks "
            f"(Wilcoxon <i>p</i> = {wk['statistical_tests']['paired_weekly_wilcoxon']['p_value']:.1e}; weekdays higher in {wk['statistical_tests']['paired_weekly_wilcoxon']['pct_weeks_weekday_exceeds_weekend']:.1f}% of weeks) confirms robustness.",
            styles["bullet"],
        )
    )
    story.append(
        Paragraph(
            f"• <b>Distinct Diurnal Profiles:</b> Excluding {hr['excluded_dst_fall_back_rows']} DST fall-back 01:00 rows, weekdays display sharp bimodal peaks at "
            f"<b>{hr['weekday_am_peak_hour']:02d}:00</b> ({hr['weekday_am_peak_mean']:.1f}/hr) and <b>{hr['weekday_pm_peak_hour']:02d}:00</b> ({hr['weekday_pm_peak_mean']:.1f}/hr), "
            f"whereas weekends peak unimodally at <b>{hr['weekend_peak_hour']:02d}:00</b> ({hr['weekend_peak_mean']:.1f}/hr). "
            f"Busiest 7×24 slot: <b>{hm['busiest_weekday_hour']['day']} {hm['busiest_weekday_hour']['hour']:02d}:00</b> ({hm['busiest_weekday_hour']['mean_crossings']:.1f}/hr); "
            f"quietest: <b>{hm['quietest_weekday_hour']['day']} {hm['quietest_weekday_hour']['hour']:02d}:00</b> ({hm['quietest_weekday_hour']['mean_crossings']:.2f}/hr).",
            styles["bullet"],
        )
    )

    fig3 = _scaled_image(figures_dir / "05_weekday_hour_heatmap.png", USABLE_WIDTH, 2.38 * inch)
    story.append(fig3)
    story.append(
        Paragraph(
            "Figure 3: 7-day × 24-hour mean crossing heatmap (excluding DST fall-back 01:00 AM), showing concentrated Tue–Thu commute corridors vs. midday weekend usage.",
            styles["caption"],
        )
    )

    # Section 4: Directional Regimes, Anomalies & Holidays
    story.extend(_section_header("4. Directional Regimes, Anomalies & Holiday Effects", styles))

    r1, r2, r3 = reg["regimes"]["regime_1"], reg["regimes"]["regime_2"], reg["regimes"]["regime_3"]
    b1, b2 = reg["breaks"][0], reg["breaks"][1]
    story.append(
        Paragraph(
            f"• <b>Three Persistent Directional Regimes (28-Day Persistence, Δ &gt; 0.10):</b> Daily East/Total shares step sharply on "
            f"<b>{b1['break_date']}</b> ({b1['east_share_jump_28d']:+.3f}; seasonally adjusted YoY Total ratio-of-ratios = {b1['ratio_of_yoy_ratios_mean']:.2f}, "
            f"{b1['seasonally_adjusted_step_pct_mean']:+.1f}%) and <b>{b2['break_date']}</b> ({b2['east_share_jump_28d']:+.3f}; YoY ratio-of-ratios = "
            f"{b2['ratio_of_yoy_ratios_mean']:.2f}, {b2['seasonally_adjusted_step_pct_mean']:+.1f}%). "
            f"Within-regime East/West splits: <b>Regime 1</b> ({r1['start_date']}–{r1['end_date']}): {r1['east_share_pct']}%/{r1['west_share_pct']}%; "
            f"<b>Regime 2</b> ({r2['start_date']}–{r2['end_date']}): {r2['east_share_pct']}%/{r2['west_share_pct']}%; "
            f"<b>Regime 3</b> ({r3['start_date']}–{r3['end_date']}): {r3['east_share_pct']}%/{r3['west_share_pct']}%. "
            "Breaks likely reflect counter reconfiguration or relabelling (hypothesis, not confirmed); East/West must not be pooled across breaks.",
            styles["bullet"],
        )
    )
    story.append(
        Paragraph(
            f"• <b>Robust Anomalies &amp; Thanksgiving Drop:</b> Retrospective centered 28-day rolling MAD (|z| ≥ 3.5 within weekday/weekend; EDA-only) "
            f"flags <b>{an['total_anomalous_days']} anomalous days</b> ({an['high_anomaly_days']} high, {an['low_anomaly_days']} low; only {an['anomalies_in_2026']} in 2026). "
            f"<b>Thanksgiving Day</b> consistently drops <b>{tg['mean_pct_change_vs_other_nov_thursdays']:.1f}%</b> below other November Thursdays "
            f"(2023: {tg['by_year'][0]['pct_change_vs_other_nov_thursdays_mean']:.0f}%, 2024: {tg['by_year'][1]['pct_change_vs_other_nov_thursdays_mean']:.0f}%, "
            f"2025: {tg['by_year'][2]['pct_change_vs_other_nov_thursdays_mean']:.0f}%, 2026: {tg['by_year'][3]['pct_change_vs_other_nov_thursdays_mean']:.0f}%). "
            "Counter data alone cannot separate holiday commute suspension from weather.",
            styles["bullet"],
        )
    )

    fig4 = _scaled_image(figures_dir / "07_anomaly_analysis.png", USABLE_WIDTH, 2.25 * inch)
    story.append(fig4)
    story.append(
        Paragraph(
            "Figure 4: Retrospective centered 28-day rolling MAD anomalies (left; EDA-only, not for forecasting) and consistent Thanksgiving drops vs. other November Thursdays (right).",
            styles["caption"],
        )
    )

    # Section 5: Actionable Recommendations, Forecasting Implications & Limitations (3-column cards)
    story.extend(_section_header("5. Recommendations, Forecasting Implications & Limitations", styles))

    rw = ts["weekly_lags_raw_acf"]
    dw = ts["weekly_lags_detrended_acf"]
    col_w = USABLE_WIDTH / 3.0
    cards = Table(
        [
            [
                [
                    Paragraph("Infrastructure &amp; Operations", styles["box_title"]),
                    Paragraph(
                        "• Schedule bridge/sidewalk maintenance during 01:00–05:00 or winter weekends; avoid Tue–Thu 07:00–09:00 and 16:00–18:00 peaks (&gt;490/hr avg).<br/>"
                        "• Audit counter hardware/calibration logs around 2025-07-01, 2026-01-17, and the Nov 12–18, 2026 outage.<br/>"
                        "• Plan summer midweek PM capacity for surges up to 951/hr.",
                        styles["box_body"],
                    ),
                ],
                [
                    Paragraph("Forecasting Implications (Task 2)", styles["box_title"]),
                    Paragraph(
                        f"• Raw ACF (L7={rw['lag_7']:.2f}, L14={rw['lag_14']:.2f}, L21={rw['lag_21']:.2f}, L28={rw['lag_28']:.2f}) &amp; "
                        f"detrended ACF (L7={dw['lag_7']:.2f}, L14={dw['lag_14']:.2f}, L21={dw['lag_21']:.2f}, L28={dw['lag_28']:.2f}) justify 7-day seasonal naive &amp; multi-week lag features.<br/>"
                        "• <b>Holiday trap:</b> Thanksgiving (Nov 26, -80%) is lag-7 for Dec 3.<br/>"
                        "• Use Total-only CSV; fold-local past-only outage fill; add hour×weekend for hourly stretch.",
                        styles["box_body"],
                    ),
                ],
                [
                    Paragraph("Key Limitations", styles["box_title"]),
                    Paragraph(
                        "• Counter lacks weather, bicycle-vs-scooter split, and SDOT maintenance metadata; 2026 measurement-change hypothesis remains unconfirmed.<br/>"
                        "• Nov 12–18, 2026 outage reduces Nov 2026 to 23 valid days and must be excluded from backtest metrics.<br/>"
                        "• Centered rolling MAD is retrospective EDA-only (leakage if used in forecasting).",
                        styles["box_body"],
                    ),
                ],
            ]
        ],
        colWidths=[col_w, col_w, col_w],
    )
    cards.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), LIGHT_BG),
                ("BACKGROUND", (1, 0), (1, 0), TEAL_BG),
                ("BACKGROUND", (2, 0), (2, 0), LIGHT_BG),
                ("LINEABOVE", (0, 0), (-1, 0), 1.8, NAVY),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    story.append(cards)

    doc = SimpleDocTemplate(
        str(report_path),
        pagesize=letter,
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.48 * inch,
        title="FremontFlow — Seattle Fremont Bridge Bicycle Traffic Insights",
        author="FremontFlow Assessment",
    )
    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
    return report_path


if __name__ == "__main__":
    out_path = generate_task1_report()
    print(f"Generated Task 1 PDF report: {out_path}")
