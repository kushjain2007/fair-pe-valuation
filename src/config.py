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
FISCAL_YEAR_END_MONTH = 3  # keep only fiscal years that end in March
MAX_PRICE_GAP_DAYS = 5  # the signal-date price may be at most this many days old

# Universe filters
EXCLUDED_SERIES = ["RR", "IV"]  # NSE series codes for REITs and InvITs
MIN_PRICED_YEARS = 2
FINANCIAL_SECTOR = "Financial Services"

# P/E cleaning: keep 1 <= P/E <= 150
PE_MIN = 1
PE_MAX = 150

# Validation: flag companies whose computed P/E differs from Yahoo's by more than this
PE_CHECK_TOLERANCE = 0.15
PE_CHECK_FILE = RESULTS_DIR / "pe_check.csv"

# Features
INTEREST_COVERAGE_CAP = 100  # companies with no interest cost are set to this cap
# Names or name parts that must never appear in the feature list (they contain the price)
FORBIDDEN_FEATURE_WORDS = ["price", "market", "yield", "dividend", "pe_", "p_e", "pb", "book"]
CORRELATION_PLOT = PLOTS_DIR / "feature_correlation.png"
PE_HISTOGRAM_PLOT = PLOTS_DIR / "pe_histogram.png"

# Features are clipped to these cross-sectional percentiles on each signal date
WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99

# Model
CROSS_FIT_FOLDS = 5
FOREST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "min_samples_leaf": 5,
    "max_features": 0.5,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# Model outputs
ACTUAL_VS_FAIR_PLOT = PLOTS_DIR / "actual_vs_fair_pe.png"
GAP_HISTOGRAM_PLOT = PLOTS_DIR / "valuation_gap_histogram.png"
FEATURE_IMPORTANCE_PLOT = PLOTS_DIR / "model_feature_importance.png"
OVERFIT_R2_GAP = 0.3  # warn if train R2 beats test R2 by more than this
PE_FLOOR = PE_MIN  # fair P/E below this is raised to it (a P/E cannot be negative)

# Backtest
HORIZONS_MONTHS = [3, 6, 12]
DEFAULT_HORIZON_MONTHS = 12
GAP_THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50]
DEFAULT_GAP_THRESHOLD = 0.30
START_VALUE = 100
RISK_FREE_RATE = 0.06  # assumption: annual risk-free rate, change as needed
TRADING_DAYS_PER_YEAR = 252
RANDOM_PORTFOLIO_DRAWS = 200

# Signals
TOP_FRACTION = 0.20  # the main rule buys the top 20% of valuation gaps in each year
FUTURE_PRICE_MAX_WAIT_DAYS = 7  # the future price must be within this many days after the target date

# Portfolio simulation
EXECUTION_LAG = 1  # buy at the Close this many trading days after the signal date
TRANSACTION_COST = 0.005  # rough assumption: 0.5% round trip on the whole portfolio at each rebalance
DAILY_VALUES_FILE = RESULTS_DIR / "daily_values.csv"
EQUITY_CURVE_PLOT = PLOTS_DIR / "equity_curves.png"
DRAWDOWN_PLOT = PLOTS_DIR / "drawdown_top20_vs_nifty.png"
STOCK_STRATEGIES = ["Signal_top20", "Signal_lowPE20", "Signal_30", "All_stocks"]

# Metrics and robustness
N_RANDOM_PORTFOLIOS = 1000
METRICS_SEED = 42
PERFORMANCE_ALL_FILE = RESULTS_DIR / "performance_all.csv"
BEST_WORST_FILE = RESULTS_DIR / "best_worst_picks.csv"
THRESHOLD_PLOT = PLOTS_DIR / "threshold_robustness.png"
RANDOM_PORTFOLIO_PLOT = PLOTS_DIR / "random_portfolios.png"
BEST_WORST_PLOT = PLOTS_DIR / "best_worst_picks.png"
TRIM_BEST_STOCKS = 5
