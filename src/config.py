"""Centralized configuration for the FremontFlow assessment."""

from pathlib import Path

# Project root resolved relative to this file (no hardcoded user paths)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "fremont_bridge_raw.csv"
CLEANED_DATA_PATH: Path = DATA_DIR / "fremont_bridge_cleaned.csv"
TOTAL_ONLY_DATA_PATH: Path = DATA_DIR / "fremont_bridge_total_only.csv"
DAILY_CROSSINGS_PATH: Path = DATA_DIR / "daily_crossings.csv"

# Output and report paths
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

DATA_QUALITY_SUMMARY_PATH: Path = METRICS_DIR / "data_quality_summary.json"
MISSING_VALUE_SUMMARY_PATH: Path = METRICS_DIR / "missing_value_summary.csv"
DATA_CLEANING_LOG_PATH: Path = METRICS_DIR / "data_cleaning_log.csv"
EDA_METRICS_PATH: Path = METRICS_DIR / "eda_summary.json"
MONTHLY_STATS_PATH: Path = METRICS_DIR / "monthly_statistics.csv"
WEEKDAY_STATS_PATH: Path = METRICS_DIR / "weekday_statistics.csv"
HOURLY_STATS_PATH: Path = METRICS_DIR / "hourly_statistics.csv"
YEARLY_STATS_PATH: Path = METRICS_DIR / "yearly_statistics.csv"
ANOMALY_SUMMARY_PATH: Path = METRICS_DIR / "anomaly_summary.csv"
OVERNIGHT_STATS_PATH: Path = METRICS_DIR / "overnight_statistics.csv"
DAILY_DATA_QUALITY_PATH: Path = METRICS_DIR / "daily_data_quality.json"
DAILY_MISSING_OBS_PATH: Path = METRICS_DIR / "daily_missing_observations.csv"
DAILY_MODEL_COMPARISON_PATH: Path = METRICS_DIR / "daily_model_comparison.csv"
TRAINING_WINDOW_COMPARISON_PATH: Path = METRICS_DIR / "training_window_comparison.csv"
DAILY_BACKTEST_PREDICTIONS_PATH: Path = METRICS_DIR / "daily_backtest_predictions.csv"
DAILY_FOLD_METRICS_PATH: Path = METRICS_DIR / "daily_fold_metrics.csv"
DAILY_MODEL_SELECTION_PATH: Path = METRICS_DIR / "daily_model_selection.json"
DAILY_PREDICTIONS_CSV_PATH: Path = OUTPUTS_DIR / "daily_predictions.csv"
DAILY_FORECAST_SUMMARY_PATH: Path = METRICS_DIR / "daily_forecast_summary.json"
TASK1_REPORT_PATH: Path = REPORTS_DIR / "Task_1_Data_Insights_Report.pdf"

# Required historical analysis period (inclusive) & Task 2 forecast window
HISTORICAL_START_DATE: str = "2023-01-01"
HISTORICAL_END_DATE: str = "2026-11-30"
HISTORICAL_START_TS: str = f"{HISTORICAL_START_DATE} 00:00:00"
HISTORICAL_END_TS: str = f"{HISTORICAL_END_DATE} 23:59:59"
REGIME_2026_START_DATE: str = "2026-01-17"
FORECAST_START_DATE: str = "2026-12-01"
FORECAST_END_DATE: str = "2026-12-07"

# Raw timestamp format in the Seattle Open Data export (local clock time, naive)
RAW_TIMESTAMP_FORMAT: str = "%m/%d/%Y %I:%M:%S %p"
LOCAL_TIMEZONE: str = "America/Los_Angeles"

# Raw-to-normalized column name mapping
RAW_DATE_COL: str = "Date"
RAW_TOTAL_COL: str = "Fremont Bridge Sidewalks, south of N 34th St Total"
RAW_EAST_COL: str = "Fremont Bridge Sidewalks, south of N 34th St Cyclist East Sidewalk"
RAW_WEST_COL: str = "Fremont Bridge Sidewalks, south of N 34th St Cyclist West Sidewalk"

COLUMN_RENAME_MAP: dict[str, str] = {
    RAW_DATE_COL: "Date",
    RAW_TOTAL_COL: "Total",
    RAW_EAST_COL: "East",
    RAW_WEST_COL: "West",
}

STANDARD_COLUMNS: tuple[str, ...] = ("Date", "Total", "East", "West")
COUNT_COLUMNS: tuple[str, ...] = ("Total", "East", "West")

# Daylight-saving time transition dates in America/Los_Angeles (2023-2026)
DST_SPRING_FORWARD_DATES: tuple[str, ...] = (
    "2023-03-12",
    "2024-03-10",
    "2025-03-09",
    "2026-03-08",
)
DST_FALL_BACK_DATES: tuple[str, ...] = (
    "2023-11-05",
    "2024-11-03",
    "2025-11-02",
    "2026-11-01",
)

# Imputation & anomaly thresholds
SHORT_GAP_MAX_HOURS: int = 3
MEDIUM_GAP_MAX_HOURS: int = 24
ZERO_OUTAGE_MIN_HOURS: int = 24
LOCAL_MEDIAN_WINDOW_DAYS: int = 28


def ensure_directories() -> None:
    """Create all project directories if they do not exist."""
    for directory in (DATA_DIR, FIGURES_DIR, METRICS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
