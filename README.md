# FremontFlow — Seattle Bicycle Traffic Analysis & Forecasting

Modular Python data science project for the **FremontFlow** assessment, analyzing historical bicycle and scooter traffic across Seattle's Fremont Bridge (**Task 1 and Task 2 complete**; the optional hourly stretch task is not yet implemented).

---

## Project Overview

FremontFlow provides a reproducible, leak-free data pipeline for:

1. **Task 1 (Completed):** Data preprocessing, quality auditing, comprehensive exploratory data analysis (EDA), publication-grade visualizations, and an executive 2-page PDF Data Insights Report.
2. **Task 2 (Completed):** Daily bicycle traffic forecasting for December 1–7, 2026 using only the `Total` column, benchmarked against the mandatory Seasonal Naive (same weekday, previous week) baseline, with a 2-page technical PDF report.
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
│   ├── fremont_bridge_total_only.csv        # Leak-free Total-only historical series for Task 2 (no East/West)
│   └── daily_crossings.csv                  # Task 2 daily Total series (complete-day rule, holiday & regime flags)
├── src/
│   ├── __init__.py
│   ├── config.py                            # Centralized relative paths, date bounds, and schema mappings
│   ├── preprocessing.py                     # Ingestion, validation, DST/outage handling, regime detection, Task 2 guards
│   ├── eda.py                               # 10 quantified EDA analyses and 10 high-resolution figures
│   ├── task1_report.py                      # ReportLab 2-page executive PDF report generator
│   ├── daily_preprocessing.py               # Task 2 daily aggregation, completeness rule, holidays, causal clean_lag7
│   ├── feature_engineering.py               # Shifted lag/rolling/calendar features & recursive multi-step forecasting
│   ├── daily_forecast.py                    # Seasonal Naive, Holt-Winters, XGBoost; final Dec 1-7 forecast
│   ├── evaluation.py                        # MAE/RMSE/WAPE, 13 weekly folds, empirical intervals
│   ├── model_selection.py                   # Chronological backtesting, training-window comparison, selection
│   ├── task2_visualization.py               # Task 2 figures 11-16
│   └── task2_report.py                      # ReportLab 2-page Task 2 technical PDF report
├── outputs/
│   ├── daily_predictions.csv                # Final 7-row Dec 1-7, 2026 forecast table
│   ├── figures/                             # 16 PNG charts (Task 1: 01-10, Task 2: 11-16; 180 dpi)
│   └── metrics/                             # JSON & CSV data-quality, EDA, backtest and forecast outputs
├── reports/
│   ├── Task_1_Data_Insights_Report.pdf      # Mandatory 2-page Task 1 Data Insights PDF report
│   └── Task_2_Technical_Forecast_Report.pdf # Mandatory 2-page Task 2 Technical Forecast PDF report
├── tests/
│   ├── test_preprocessing.py                # Automated preprocessing, regime, and anti-leakage tests
│   ├── test_daily_preprocessing.py          # Daily aggregation & completeness tests
│   ├── test_feature_engineering.py          # Shifted/causal feature tests
│   └── test_forecasting.py                  # Forecast, cutoff and leakage tests
├── run_task1.py                             # 4-stage Task 1 pipeline entry point
├── run_task2.py                             # 6-stage Task 2 pipeline entry point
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

### 3. Run the Task 2 Forecasting Pipeline

Runs daily preprocessing, backtesting/model selection (reused if already computed), the final December 1–7 forecast, figures 11–16, the PDF report, and output validation:

```bash
python run_task2.py                  # reuses existing backtest outputs (~10 s)
python run_task2.py --rerun-backtest # recomputes all 13 folds x 13 candidate models
```

### 4. Run Validation Tests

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

---

## Task 2 — Daily Forecasting (December 1–7, 2026)

### Methodology

- **Data:** only the `Total` column (East/West rejected by assertion) and timestamp-derived features, history **2023-01-01 → 2026-11-30**. No December 2026 observations are used.
- **Daily aggregation & missing values:** hourly Totals are summed per local calendar day. A day is a valid target only if all expected hours are observed (24 h; 23 h on DST spring-forward days). **1,422** of **1,430** days are complete; the **8** incomplete days (2023-04-18 and the Nov 12–18, 2026 outage) are `NaN` targets and never scored.
- **Training-only, causal imputation:** inside each fold, `NaN` days in model *inputs only* are filled with `clean_lag7` (same weekday one week earlier, stepping further back past holidays/gaps), using data ≤ the fold origin.
- **Models:** Seasonal Naive `y_hat(t) = y(t−7)` (baseline); Holt-Winters (additive weekly seasonality on log1p, no-trend and damped-trend); XGBoost on log1p with 22 features (lags 1/7/14/28, `clean_lag7`, shift(1) rolling means/stds, calendar & cyclical terms, US-holiday flags, `regime_2026`), forecast **recursively** over 7 days.
- **Training windows compared:** full history, 365, 180 and 90 days.
- **Backtesting:** 13 non-overlapping weekly Tuesday→Monday folds (Sep 1 – Nov 30, 2026), each refit at its origin. Folds 1–9 choose the model and window; folds 10–13 (November) are held out. All candidates are scored on the same 84 valid days with MAE, RMSE and WAPE.

### Results (actual backtest metrics)

| Split | Selected MAE | RMSE | WAPE | Seasonal Naive MAE | MAE improvement |
|---|---|---|---|---|---|
| Selection folds 1–9 (63 days) | 551.26 | 689.77 | 14.39% | 733.03 | 24.8% |
| Held-out November folds 10–13 (21 days) | 392.87 | 497.59 | 16.30% | 671.90 | 41.5% |
| All 13 folds (84 days) | 511.66 | 647.10 | 14.72% | 717.75 | 28.7% |

**Selected model:** XGBoost (recursive, log1p) trained on the **full history** — lowest selection-fold MAE, and first again on the held-out November folds. Full ranking: `outputs/metrics/daily_model_comparison.csv`; windows: `outputs/metrics/training_window_comparison.csv`.

### Final predictions (`outputs/daily_predictions.csv`)

| Date | Day | Seasonal Naive | Selected model | Difference | Approx. 80% interval |
|---|---|---|---|---|---|
| 2026-12-01 | Tuesday | 2,417 | 2,244 | −173 | 1,657 – 2,747 |
| 2026-12-02 | Wednesday | 1,577 | 2,756 | +1,179 | 2,035 – 3,374 |
| 2026-12-03 | Thursday | 765 | 2,756 | +1,991 | 2,035 – 3,373 |
| 2026-12-04 | Friday | 1,047 | 2,049 | +1,002 | 1,513 – 2,508 |
| 2026-12-05 | Saturday | 1,987 | 1,542 | −445 | 1,138 – 1,887 |
| 2026-12-06 | Sunday | 1,202 | 1,135 | −67 | 838 – 1,390 |
| 2026-12-07 | Monday | 1,777 | 2,068 | +291 | 1,527 – 2,532 |
| **Total** | | **10,772** | **14,550** | **+3,778** | |

Highest forecast day: Wednesday Dec 2 (2,756); lowest: Sunday Dec 6 (1,135). Intervals are empirical log-ratio quantiles of 84 out-of-sample backtest errors and are approximate.

### Interpretation & limitations

- **Thanksgiving effect:** Seasonal Naive copies Thanksgiving (Nov 26: 765 crossings, −80% vs. other November 2026 Thursdays) onto an ordinary Thursday Dec 3; Nov 25 and Black Friday depress Dec 2 and Dec 4 similarly. Dec 2–4 account for +4,172 of the +3,778 weekly difference.
- **Structural change:** the 2026 level shift found in Task 1 (from ~2026-01-17) remains unconfirmed; it is handled through training-window comparison and a `regime_2026` flag, not a fixed multiplier.
- **Limitations:** no weather covariates; recursive errors compound over 7 days; lag_14 (Dec 1–2) and 14/28-day rolling inputs use imputed outage days; only 21 held-out November days; the intervals reuse folds that informed model choice. Backtest metrics are historical — December accuracy is not claimed.

### Task 2 deliverables

- **Report (2 pages):** [reports/Task_2_Technical_Forecast_Report.pdf](reports/Task_2_Technical_Forecast_Report.pdf)
- **Predictions:** [outputs/daily_predictions.csv](outputs/daily_predictions.csv) · **Summary:** [outputs/metrics/daily_forecast_summary.json](outputs/metrics/daily_forecast_summary.json)
- **Figures:** [11 model comparison](outputs/figures/11_daily_model_comparison.png) · [12 training windows](outputs/figures/12_training_window_comparison.png) · [13 backtest](outputs/figures/13_daily_backtest.png) · [14 forecast](outputs/figures/14_daily_forecast.png) · [15 residuals](outputs/figures/15_daily_residual_analysis.png) · [16 feature importance](outputs/figures/16_feature_importance.png)
