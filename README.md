# FremontFlow — Seattle Bicycle Traffic Analysis & Forecasting

Modular Python data science project for the **FremontFlow** assessment, analyzing historical bicycle and scooter traffic across Seattle's Fremont Bridge (**Task 1 complete**; Task 2 daily forecasting and hourly stretch task intentionally deferred).

---

## Project Overview

FremontFlow provides a reproducible, leak-free data pipeline for:

1. **Task 1 (Completed):** Data preprocessing, quality auditing, comprehensive exploratory data analysis (EDA), publication-grade visualizations, and an executive 2-page PDF Data Insights Report.
2. **Task 2 (Planned):** Daily bicycle traffic forecasting for December 1–7, 2026 using only the `Total` column against a 7-day seasonal naive baseline.
3. **Stretch Task (Planned):** Hourly traffic forecasting for December 1–7, 2026.

### Official Dataset Source & Historical Window

- **Source:** Seattle Open Data (SDOT) — *Fremont Bridge Combined Bicycle and Scooter Counter* (`data/fremont_bridge_raw.csv`, unmodified byte-for-byte copy of the original raw CSV containing 124,139 hourly records from `2012-10-02 13:00:00` through `2026-11-30 23:00:00`).
- **Required Historical Date Range:** **January 1, 2023 through November 30, 2026**, inclusive (`34,320` hourly records; `0` post-cutoff observations used).

---

## Folder Structure

```text
FremontFlow/
├── data/
│   ├── fremont_bridge_raw.csv               # Unmodified copy of original Seattle Open Data CSV
│   ├── fremont_bridge_cleaned.csv           # Cleaned historical hourly data (Date, Total, East, West + audit flags)
│   └── fremont_bridge_total_only.csv        # Leak-free Total-only historical series for Task 2 (no East/West)
├── src/
│   ├── __init__.py
│   ├── config.py                            # Centralized relative paths, date bounds, and schema mappings
│   ├── preprocessing.py                     # Ingestion, validation, DST/outage handling, regime detection, Task 2 guards
│   ├── eda.py                               # 10 quantified EDA analyses and 10 high-resolution figures
│   └── task1_report.py                      # ReportLab 2-page executive PDF report generator
├── outputs/
│   ├── figures/                             # 10 publication-quality PNG charts (180 dpi)
│   └── metrics/                             # JSON & CSV data-quality and EDA statistics
├── reports/
│   └── Task_1_Data_Insights_Report.pdf      # Mandatory 2-page Task 1 Data Insights PDF report
├── tests/
│   └── test_preprocessing.py                # Automated preprocessing, regime, and anti-leakage tests
├── run_task1.py                             # 4-stage Task 1 pipeline entry point
├── requirements.txt                         # Pinned working dependency versions
├── .gitignore
└── README.md
```

All file paths are resolved dynamically relative to the project root in `src/config.py`.

---

## Installation & Execution

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Complete Task 1 Pipeline

Executes (1) Data preprocessing, (2) Data validation, (3) Exploratory data analysis, and (4) PDF report generation in sequence:

```bash
python run_task1.py
```

### 3. Run Validation Tests

```bash
pytest -v
```

---

## Missing-Value & Data-Quality Methodology

- **Completeness & Schema:** All `34,320` expected hourly timestamps are present (`0` missing timestamps, `0` duplicates, `0` negative/invalid counts, `0` `Total != East + West` mismatches). Thousands-separator commas in `4` raw `Total` strings (`> 999`) are parsed cleanly.
- **Daylight-Saving Time (`America/Los_Angeles`):**
  - `4` spring-forward `02:00 AM` placeholders (`2023-03-12`, `2024-03-10`, `2025-03-09`, `2026-03-08`) are retained as `NaN` and flagged (`is_dst_spring_nonexistent`) rather than fabricated or blindly set to `0`.
  - `4` fall-back `01:00 AM` combined rows (`1.65×–3.87×` nearby ±21-day Sunday `01:00` medians) are kept in daily totals and excluded from hourly-profile averages.
- **Sensor Gap Imputation (Task 1 EDA):** Only the `11`-hour non-DST sensor gap (`2023-04-18 00:00–10:00`) is imputed for EDA using local ±28-day same-weekday, same-hour medians (`East` and `West` separately, `Total = East + West`), adding `1,086` crossings (`0.0268%` of non-outage volume).
- **Outage Masking & Daily Coverage Rule:** `133` contiguous all-zero outage hours (`2026-11-13 00:00` – `2026-11-18 12:00`) plus `2` partial boundary hours (`2026-11-12 23:00`, `2026-11-18 13:00`) are converted to `NaN` (`135` hours total) and **not fabricated** (`not_imputed_large_gap`), while `352` genuine overnight zero hours are preserved untouched. Days are valid only if every non-DST hour is non-`NaN`, excluding `7` incomplete days (`2026-11-12` – `2026-11-18`).
- **Leak-Free Task 2 Dataset:** `data/fremont_bridge_total_only.csv` contains no `East`/`West` columns and preserves all `150` `NaN` rows (`15` raw + `135` outage/boundary) so forecasting imputation occurs strictly inside each chronological training fold.

---

## Actual Key Findings (Task 1)

- **Volume & Distribution:** **4,044,285** crossings across **1,423 valid days** (mean **2,842.1**/day, median **2,726.0**/day, min **105** on `2023-12-25`, max **6,755** on `2026-07-06`).
- **Seasonality:** **July** (`4,062.0`/day) is **+188.5%** (**2.89×**) higher than **December** (`1,407.9`/day).
- **Year-over-Year (Fair Jan–Nov Window):** `2023`: **2,589**/day → `2024`: **2,657** (`+2.6%`) → `2025`: **2,939** (`+10.6%`) → `2026`: **3,600** (`+22.5%` YoY, `+39.0%` vs. 2023). *Note: 2026 growth is flagged as possibly affected by an unconfirmed measurement change.*
- **Weekday vs. Weekend:** Weekdays average **3,158.7**/day vs. weekends **2,051.7**/day (**+54.0%**; paired weekly Wilcoxon `p = 2.00e-34` across 203 ISO weeks). Weekdays peak bimodally at **08:00** (`370.6`/hr) and **17:00** (`420.8`/hr); weekends peak at **14:00** (`190.2`/hr). Busiest 7×24 slot: **Tuesday 17:00** (`494.6`/hr).
- **Directional Regimes & Overnight Jump:** 28-day persistent break detection (`Δ > 0.10`) identifies **3 regimes** with breaks on **`2025-07-01`** (`East/Total` `+0.353`; seasonally adjusted YoY Total ratio-of-ratios `0.85`, `-15.2%`) and **`2026-01-17`** (`East/Total` `-0.127`; YoY Total ratio-of-ratios `1.57`, `+57.3%`). Overnight (`01:00–04:00`) mean hourly counts simultaneously surged **3.02×** from `6.2`/hr (2025) to `18.7`/hr (2026).
- **Anomalies, Thanksgiving & Autocorrelation:** Centered 28-day rolling MAD (EDA-only) flags **29** anomalous days. **Thanksgiving** drops **-75.2%** on average vs. other November Thursdays (`-80%` on `2026-11-26`, which sits at lag 7 for `2026-12-03`). Raw daily ACF (`L7=0.754, L14=0.738, L21=0.714, L28=0.682`) and 28-day detrended ACF (`L7=0.436, L14=0.475, L21=0.511, L28=0.484`) confirm strong weekly periodicity.

---

## Generated Reports & Visualizations

- **Mandatory Task 1 PDF Report (2 pages):** [reports/Task_1_Data_Insights_Report.pdf](reports/Task_1_Data_Insights_Report.pdf)
- **Generated Charts (`outputs/figures/`):**
  1. [01_monthly_traffic_trend.png](outputs/figures/01_monthly_traffic_trend.png) — Monthly mean daily traffic & calendar-month seasonality
  2. [02_year_over_year_comparison.png](outputs/figures/02_year_over_year_comparison.png) — Equivalent Jan–Nov YoY comparison (2023–2026)
  3. [03_weekday_weekend_comparison.png](outputs/figures/03_weekday_weekend_comparison.png) — Day-of-week & weekday vs. weekend distributions
  4. [04_hourly_traffic_patterns.png](outputs/figures/04_hourly_traffic_patterns.png) — Hourly weekday vs. weekend profiles
  5. [05_weekday_hour_heatmap.png](outputs/figures/05_weekday_hour_heatmap.png) — 7-day × 24-hour traffic heatmap
  6. [06_east_west_comparison.png](outputs/figures/06_east_west_comparison.png) — Directional regime check & within-regime East/West profiles
  7. [07_anomaly_analysis.png](outputs/figures/07_anomaly_analysis.png) — Centered 28-day rolling MAD anomalies & Thanksgiving drops
  8. [08_daily_autocorrelation.png](outputs/figures/08_daily_autocorrelation.png) — Raw & 28-day detrended daily ACF (lags 0–35)
  9. [09_missing_value_impact.png](outputs/figures/09_missing_value_impact.png) — Imputation impact (`2023-04-18`) & Nov 2026 outage coverage
  10. [10_overnight_traffic_analysis.png](outputs/figures/10_overnight_traffic_analysis.png) — Monthly & annual overnight (`01:00–04:00`) traffic analysis

---

## Limitations

- **No External Metadata:** Counter records do not include weather, bicycle-vs-scooter mode split, or SDOT sensor maintenance/recalibration logs; therefore, the 2026 measurement-change and directional relabelling explanations remain **hypotheses, not confirmed facts**.
- **November 2026 Outage:** The 135-hour outage (`2026-11-12 23:00` – `2026-11-18 13:00`) leaves 23 valid days in November 2026 and must be imputed strictly with past data inside Task 2 training folds and excluded from backtest error metrics.
- **Retrospective EDA Statistics:** Centered 28-day rolling MAD anomaly detection uses future observations relative to each date and is strictly limited to retrospective EDA (never used as a forecasting feature).
