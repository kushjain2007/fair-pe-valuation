"""Project settings shared by every script."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SAMPLE_DIR = RAW_DIR / "sample"
STOCKS_DIR = RAW_DIR / "stocks"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = PROJECT_ROOT / "plots"

NIFTY500_FILE = RAW_DIR / "nifty500_list.csv"
PANEL_FILE = PROCESSED_DIR / "panel.csv"
FAILED_TICKERS_FILE = RESULTS_DIR / "failed_tickers.csv"
PREDICTIONS_FILE = RESULTS_DIR / "predictions.csv"
MODEL_FILE = RESULTS_DIR / "fair_pe_model.joblib"
MODEL_COMPARISON_FILE = RESULTS_DIR / "model_comparison.csv"
SIGNALS_FILE = RESULTS_DIR / "signals.csv"
BACKTEST_FILE = RESULTS_DIR / "backtest.csv"
METRICS_FILE = RESULTS_DIR / "performance_metrics.csv"

# Downloads
NIFTY500_URLS = [
    "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
]
PRICE_START = "2015-01-01"
NIFTY50_TICKER = "^NSEI"
PAUSE_SECONDS = 2
RETRY_WAITS = [5, 20, 60]

# Trial sample from the data check
SAMPLE_SIZE = 25
RANDOM_SEED = 42

# Timing: annual results are assumed public this many days after the year ends
RESULTS_LAG_DAYS = 90
FISCAL_YEAR_END_MONTH = 3  # keep only companies whose year ends in March

# Universe filters
EXCLUDED_SERIES = ["RR", "IV"]  # NSE series codes for REITs and InvITs
MIN_PRICED_YEARS = 2
FINANCIAL_SECTOR = "Financial Services"

# P/E cleaning: keep 1 <= P/E <= 150
PE_MIN = 1
PE_MAX = 150

# Features are clipped to these cross-sectional percentiles on each signal date
WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99

# Model
CROSS_FIT_FOLDS = 5
FOREST_PARAMS = {
    "n_estimators": 300,
    "min_samples_leaf": 5,
    "max_features": 0.5,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# Backtest
HORIZONS_MONTHS = [3, 6, 12]
DEFAULT_HORIZON_MONTHS = 12
GAP_THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50]
DEFAULT_GAP_THRESHOLD = 0.30
START_VALUE = 100
RISK_FREE_RATE = 0.065  # rough Indian T-bill yield, per year
TRADING_DAYS_PER_YEAR = 252
RANDOM_PORTFOLIO_DRAWS = 200
