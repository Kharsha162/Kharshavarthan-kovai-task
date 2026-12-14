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
            "<b>What I wanted to find out:</b> how Fremont Bridge bike traffic changes by season, weekday and hour, how reliable the counter is, "
            f"and what that means for forecasting December 2026. From the raw file ({dq['raw_dataset_ingestion']['raw_rows']:,} hourly rows, unmodified) I kept "
            f"<b>Jan 1, 2023 – Nov 30, 2026</b> ({cov['unique_hourly_timestamps_present']:,} hours), checked quality first, then explored the patterns.",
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
    story.extend(_section_header("1. Checking the Data and Handling Missing Values", styles))

    dq_rows = [
        [
            Paragraph("What I checked", styles["tbl_head"]),
            Paragraph("What I found", styles["tbl_head"]),
            Paragraph("What I did and why", styles["tbl_head"]),
        ],
        [
            Paragraph("<b>Coverage &amp; format</b>", styles["tbl_cell"]),
            Paragraph(
                f"{cov['unique_hourly_timestamps_present']:,}/{cov['expected_hourly_timestamps']:,} hours; "
                f"{dq['duplicates']['duplicate_extra_rows']} duplicates; {dq['invalid_counts']['total_invalid_observations']} negative/invalid; "
                f"{dq['total_equals_east_plus_west']['before_mismatches']} East+West≠Total mismatches.",
                styles["tbl_cell"],
            ),
            Paragraph(
                "The file was clean. I renamed columns, removed commas from 4 Total values and sorted by time.",
                styles["tbl_cell"],
            ),
        ],
        [
            Paragraph("<b>Missing hours &amp; daylight saving</b>", styles["tbl_cell"]),
            Paragraph(
                f"{imp['raw_missing_total_rows']} raw NaNs ({100*imp['raw_missing_total_rows']/cov['expected_hourly_timestamps']:.4f}%): "
                f"{dst['dst_spring_nonexistent_rows']} spring-forward 02:00 AM + {imp['total_imputed_rows_eda']}h gap (2023-04-18 00:00–10:00). "
                f"{dst['dst_fall_ambiguous_rows']} fall-back 01:00 rows (1.65x–3.87x nearby Sun medians).",
                styles["tbl_cell"],
            ),
            Paragraph(
                "Spring 02:00 does not exist locally, so I left it empty. I filled the Apr 18 gap with the same weekday-hour median within ±28 days "
                f"(+{dqi['total_trips_added_by_imputation']:,.0f} trips, {dqi['imputation_share_of_total_volume_pct']:.4f}%). The doubled fall-back hour counts in daily totals only.",
                styles["tbl_cell"],
            ),
        ],
        [
            Paragraph("<b>Zeros &amp; sensor outage</b>", styles["tbl_cell"]),
            Paragraph(
                f"{zeros['genuine_zero_total_rows']} genuine overnight zeros; {zeros['suspected_zero_outage_rows']}h contiguous all-zero outage + "
                f"{zeros['outage_boundary_rows']} boundary hrs (2026-11-12 23:00 – 11-18 13:00).",
                styles["tbl_cell"],
            ),
            Paragraph(
                f"Real overnight zeros stay. A week of zeros is a broken sensor, so I set those {zeros['outage_combined_nan_rows']} hours to missing rather than invent values, "
                f"and left the {dcov['excluded_days_count']} incomplete days (Nov 12–18) out of daily statistics.",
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
    story.extend(_section_header("2. Seasonal Pattern and Year-over-Year Growth", styles))

    y23, y24, y25, y26 = yoy[0], yoy[1], yoy[2], yoy[3]
    story.append(
        Paragraph(
            f"• <b>Season matters a lot:</b> the busiest month is <b>{se['busiest_month']}</b> ({se['busiest_month_mean_daily']:,.1f}/day) and the quietest is "
            f"<b>{se['quietest_month']}</b> ({se['quietest_month_mean_daily']:,.1f}/day), about {se['busiest_vs_quietest_month_ratio']}x apart "
            f"(+{se['busiest_vs_quietest_month_pct_higher']:.1f}%). Summer averages {se['by_season']['Summer']['mean_daily']:,.0f}/day and winter {se['by_season']['Winter']['mean_daily']:,.0f}/day, "
            "so December should be one of the quietest periods.",
            styles["bullet"],
        )
    )
    story.append(
        Paragraph(
            f"• <b>Growth, with a question mark over 2026:</b> comparing Jan–Nov of each year, mean daily traffic went from "
            f"<b>{y23['mean_daily']:,.0f}</b> (2023) → <b>{y24['mean_daily']:,.0f}</b> ({y24['yoy_pct_change']:+.1f}%) → "
            f"<b>{y25['mean_daily']:,.0f}</b> ({y25['yoy_pct_change']:+.1f}%) → <b>{y26['mean_daily']:,.0f}</b> ({y26['yoy_pct_change']:+.1f}% YoY, "
            f"{y26['cumulative_pct_change_vs_2023']:+.1f}% vs. 2023). I am cautious about 2026: overnight (01:00–04:00) counts also rose about <b>3x</b> "
            f"({overnight['by_year']['2025']['mean_hourly_total']} → {overnight['by_year']['2026']['mean_hourly_total']}/hr) and the East/West split shifted in January. "
            "A counter measurement change could explain this, but I could not confirm it.",
            styles["bullet"],
        )
    )
    story.append(Spacer(1, 2))

    # Page 1 Visualizations (2 high-value charts)
    fig1 = _scaled_image(figures_dir / "01_monthly_traffic_trend.png", USABLE_WIDTH, 2.05 * inch)
    story.append(fig1)
    story.append(
        Paragraph(
            "Figure 1: Mean daily crossings by month (left) and by calendar month across all years (right). July is the peak and December the low point.",
            styles["caption"],
        )
    )

    fig2 = _scaled_image(figures_dir / "02_year_over_year_comparison.png", USABLE_WIDTH, 1.98 * inch)
    story.append(fig2)
    story.append(
        Paragraph(
            "Figure 2: Jan–Nov mean daily traffic by year (left) and monthly curves per year (right). The 2026 level may be partly a measurement effect.",
            styles["caption"],
        )
    )

    # =========================================================================
    # PAGE 2: TRAFFIC PATTERNS AND ACTIONABLE INSIGHTS
    # =========================================================================
    story.append(PageBreak())

    # Section 3: Weekday vs. Weekend & Hourly Commute Patterns
    story.extend(_section_header("3. Weekday, Weekend and Hourly Patterns", styles))
    story.append(
        Paragraph(
            f"• <b>Mainly a commuter bridge:</b> weekdays average <b>{wk['weekday_mean_daily']:,.1f}</b> crossings/day vs. "
            f"<b>{wk['weekend_mean_daily']:,.1f}</b> on weekends (<b>+{wk['weekday_vs_weekend_mean_pct_higher']:.1f}%</b>). "
            f"<b>{wk['busiest_day_of_week']}</b> is the busiest day ({wk['busiest_day_mean']:,.0f}/day) and <b>{wk['quietest_day_of_week']}</b> the quietest ({wk['quietest_day_mean']:,.0f}/day). "
            f"Because nearby days are correlated, I paired weekday and weekend means within each of {wk['statistical_tests']['paired_weekly_wilcoxon']['n_paired_weeks']} weeks "
            f"(Wilcoxon <i>p</i> = {wk['statistical_tests']['paired_weekly_wilcoxon']['p_value']:.1e}); weekdays were higher in {wk['statistical_tests']['paired_weekly_wilcoxon']['pct_weeks_weekday_exceeds_weekend']:.1f}% of weeks.",
            styles["bullet"],
        )
    )
    story.append(
        Paragraph(
            f"• <b>Different daily shapes:</b> weekdays have two rush-hour peaks, at "
            f"<b>{hr['weekday_am_peak_hour']:02d}:00</b> ({hr['weekday_am_peak_mean']:.1f}/hr) and <b>{hr['weekday_pm_peak_hour']:02d}:00</b> ({hr['weekday_pm_peak_mean']:.1f}/hr), "
            f"while weekends have one leisure-style peak at <b>{hr['weekend_peak_hour']:02d}:00</b> ({hr['weekend_peak_mean']:.1f}/hr). "
            f"Busiest hour of the week: <b>{hm['busiest_weekday_hour']['day']} {hm['busiest_weekday_hour']['hour']:02d}:00</b> ({hm['busiest_weekday_hour']['mean_crossings']:.1f}/hr); quietest: "
            f"<b>{hm['quietest_weekday_hour']['day']} {hm['quietest_weekday_hour']['hour']:02d}:00</b> ({hm['quietest_weekday_hour']['mean_crossings']:.2f}/hr).",
            styles["bullet"],
        )
    )

    fig3 = _scaled_image(figures_dir / "05_weekday_hour_heatmap.png", USABLE_WIDTH, 2.38 * inch)
    story.append(fig3)
    story.append(
        Paragraph(
            "Figure 3: Mean crossings by weekday and hour. Commute peaks are strongest Tuesday to Thursday; weekend traffic is spread around midday.",
            styles["caption"],
        )
    )

    # Section 4: Directional Regimes, Anomalies & Holidays
    story.extend(_section_header("4. Possible Measurement Changes, Unusual Days and Holidays", styles))

    r1, r2, r3 = reg["regimes"]["regime_1"], reg["regimes"]["regime_2"], reg["regimes"]["regime_3"]
    b1, b2 = reg["breaks"][0], reg["breaks"][1]
    story.append(
        Paragraph(
            f"• <b>The East/West split jumps twice:</b> looking for East-share shifts above 0.10 lasting 28+ days, I found breaks on "
            f"<b>{b1['break_date']}</b> ({b1['east_share_jump_28d']:+.3f}; seasonally adjusted YoY Total ratio-of-ratios = {b1['ratio_of_yoy_ratios_mean']:.2f}, "
            f"{b1['seasonally_adjusted_step_pct_mean']:+.1f}%) and <b>{b2['break_date']}</b> ({b2['east_share_jump_28d']:+.3f}; YoY ratio-of-ratios = "
            f"{b2['ratio_of_yoy_ratios_mean']:.2f}, {b2['seasonally_adjusted_step_pct_mean']:+.1f}%). "
            f"East/West shares in each period: <b>Period 1</b> ({r1['start_date']}–{r1['end_date']}): {r1['east_share_pct']}%/{r1['west_share_pct']}%; "
            f"<b>Period 2</b> ({r2['start_date']}–{r2['end_date']}): {r2['east_share_pct']}%/{r2['west_share_pct']}%; "
            f"<b>Period 3</b> ({r3['start_date']}–{r3['end_date']}): {r3['east_share_pct']}%/{r3['west_share_pct']}%. "
            "Riders rarely change direction overnight, so I suspect a counter reconfiguration (not confirmed); East/West should not be compared across these dates.",
            styles["bullet"],
        )
    )
    story.append(
        Paragraph(
            f"• <b>Unusual days and Thanksgiving:</b> comparing each day with a 28-day rolling median (|z| ≥ 3.5) "
            f"flags <b>{an['total_anomalous_days']} unusual days</b> ({an['high_anomaly_days']} high, {an['low_anomaly_days']} low; {an['anomalies_in_2026']} in 2026). "
            f"The clearest repeat is <b>Thanksgiving</b>, on average <b>{tg['mean_pct_change_vs_other_nov_thursdays']:.1f}%</b> below other November Thursdays "
            f"(2023: {tg['by_year'][0]['pct_change_vs_other_nov_thursdays_mean']:.0f}%, 2024: {tg['by_year'][1]['pct_change_vs_other_nov_thursdays_mean']:.0f}%, "
            f"2025: {tg['by_year'][2]['pct_change_vs_other_nov_thursdays_mean']:.0f}%, 2026: {tg['by_year'][3]['pct_change_vs_other_nov_thursdays_mean']:.0f}%). "
            "Without weather data I cannot separate holiday and rain effects.",
            styles["bullet"],
        )
    )

    fig4 = _scaled_image(figures_dir / "07_anomaly_analysis.png", USABLE_WIDTH, 2.25 * inch)
    story.append(fig4)
    story.append(
        Paragraph(
            "Figure 4: Unusual days from a centred 28-day rolling median (left; exploration only) and Thanksgiving vs. other November Thursdays (right).",
            styles["caption"],
        )
    )

    # Section 5: Actionable Recommendations, Forecasting Implications & Limitations (3-column cards)
    story.extend(_section_header("5. What This Means for Forecasting, and Limitations", styles))

    rw = ts["weekly_lags_raw_acf"]
    dw = ts["weekly_lags_detrended_acf"]
    col_w = USABLE_WIDTH / 3.0
    cards = Table(
        [
            [
                [
                    Paragraph("Practical Takeaways", styles["box_title"]),
                    Paragraph(
                        "• Maintenance fits best at 01:00–05:00 or winter weekends, away from Tue–Thu 07:00–09:00 and 16:00–18:00 peaks (&gt;490/hr).<br/>"
                        "• Counter logs should be checked for 2025-07-01, 2026-01-17 and the Nov 12–18 outage.<br/>"
                        "• Summer weekday evenings reach 951/hr.",
                        styles["box_body"],
                    ),
                ],
                [
                    Paragraph("How This Shaped My Forecasting", styles["box_title"]),
                    Paragraph(
                        f"• Strong weekly autocorrelation (raw L7={rw['lag_7']:.2f}, L14={rw['lag_14']:.2f}, L21={rw['lag_21']:.2f}, L28={rw['lag_28']:.2f}; "
                        f"detrended L7={dw['lag_7']:.2f}, L14={dw['lag_14']:.2f}, L21={dw['lag_21']:.2f}, L28={dw['lag_28']:.2f}) is why I used weekly lags and a same-weekday baseline.<br/>"
                        "• <b>Holiday trap:</b> Thanksgiving (Nov 26, -80%) is exactly 7 days before Dec 3.<br/>"
                        "• I forecast from Total only and fill the outage with past data inside each fold.",
                        styles["box_body"],
                    ),
                ],
                [
                    Paragraph("Limitations", styles["box_title"]),
                    Paragraph(
                        "• No weather, bike/scooter split or maintenance logs, so the 2026 measurement change stays a hypothesis.<br/>"
                        "• The Nov 12–18 outage leaves 23 valid November days; outage days cannot score forecasts.<br/>"
                        "• The centred anomaly method looks ahead, so I used it for exploration only.",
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
