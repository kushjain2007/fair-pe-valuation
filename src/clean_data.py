"""Clean the raw Yahoo data and build the company-year panel with fundamental features."""

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    FAILED_TICKERS_FILE, FINANCIAL_SECTOR, FISCAL_YEAR_END_MONTH, FORBIDDEN_FEATURE_WORDS,
    INTEREST_COVERAGE_CAP, MAX_PRICE_GAP_DAYS, MIN_PRICED_YEARS, NIFTY50_TICKER, NIFTY500_FILE,
    PANEL_FILE, PE_CHECK_FILE, PE_CHECK_TOLERANCE, PE_HISTOGRAM_PLOT, PE_MAX, PE_MIN,
    CORRELATION_PLOT, EXCLUDED_SERIES, PLOTS_DIR, PROCESSED_DIR, RESULTS_LAG_DAYS, STOCKS_DIR,
    WINSOR_LOWER, WINSOR_UPPER,
)

NUMERIC_FEATURES = [
    "roe", "roce", "net_margin", "operating_margin", "sales_growth", "profit_growth",
    "eps_growth", "debt_to_equity", "interest_coverage", "asset_turnover", "size",
]
# Items taken from the statements: output name -> (statement file, Yahoo row name)
STATEMENT_ITEMS = {
    "net_income": ("income_statement", "Net Income"),
    "revenue": ("income_statement", "Total Revenue"),
    "operating_income": ("income_statement", "Operating Income"),
    "ebit": ("income_statement", "EBIT"),
    "interest_expense": ("income_statement", "Interest Expense"),
    "shares": ("balance_sheet", "Ordinary Shares Number"),
    "equity": ("balance_sheet", "Stockholders Equity"),
    "total_assets": ("balance_sheet", "Total Assets"),
    "total_debt": ("balance_sheet", "Total Debt"),
    "current_liabilities": ("balance_sheet", "Current Liabilities"),
}


def folder_for(ticker):
    return STOCKS_DIR / ticker.replace("^", "INDEX_")


def read_prices(ticker):
    """Daily prices indexed by calendar date (the time-zone part of the stamp is dropped)."""
    prices = pd.read_csv(folder_for(ticker) / "prices.csv")
    prices.index = pd.to_datetime(prices["Date"].str[:10])
    return prices.drop(columns="Date")


# ---------- 1. Universe ----------

def choose_universe():
    """Return the companies to use, plus a table of everything removed and why."""
    companies = pd.read_csv(NIFTY500_FILE)
    companies["yahoo_ticker"] = companies["Symbol"].str.strip() + ".NS"
    removed = []

    def remove(mask, reason):
        for row in companies[mask].itertuples():
            removed.append((row.yahoo_ticker, row._1, reason))
        return companies[~mask]

    # REITs and InvITs: NSE series code, or the name says so
    name_says_trust = companies["Company Name"].str.contains(r"\b(?:REIT|InvIT)\b|Real Estate Trust|Infrastructure Trust",
                                                             case=False, regex=True)
    companies = remove(companies["Series"].isin(EXCLUDED_SERIES) | name_says_trust, "REIT / InvIT")

    failed = set(pd.read_csv(FAILED_TICKERS_FILE)["ticker"])
    companies = remove(companies["yahoo_ticker"].isin(failed), "failed download")

    has_data = companies["yahoo_ticker"].map(
        lambda ticker: (folder_for(ticker) / "info.json").exists()
        and (folder_for(ticker) / "prices.csv").exists()
    )
    companies = remove(~has_data, "no saved data")

    removed = pd.DataFrame(removed, columns=["ticker", "company", "reason"])
    return companies.reset_index(drop=True), removed


# ---------- 2-3. Fiscal years, signal dates, EPS ----------

def read_statements(ticker):
    """One row per fiscal year end with the statement items we need."""
    folder = folder_for(ticker)
    tables = {
        name: pd.read_csv(folder / f"{name}.csv", index_col=0)
        for name in ["income_statement", "balance_sheet"]
    }
    columns = {}
    for item, (table_name, row_name) in STATEMENT_ITEMS.items():
        table = tables[table_name]
        columns[item] = table.loc[row_name] if row_name in table.index else pd.Series(dtype=float)
    frame = pd.DataFrame(columns)
    frame.index = pd.to_datetime(frame.index)
    return frame.dropna(how="all").sort_index()


def split_factor_after(prices, date):
    """Product of all stock splits (and bonus issues) that happened after the given date."""
    splits = prices.loc[prices["Stock Splits"] > 0, "Stock Splits"]
    return splits[splits.index > date].prod()  # an empty product is 1.0


def build_company_years(row, trading_days):
    """Build one row per fiscal year for a company, with EPS, signal date and price."""
    ticker = row.yahoo_ticker
    statements = read_statements(ticker)
    prices = read_prices(ticker)
    info = json.loads((folder_for(ticker) / "info.json").read_text())

    if info.get("financialCurrency") not in (None, "INR"):
        return pd.DataFrame()

    years = statements.copy()
    years.index.name = "fiscal_year_end"
    years = years.reset_index()
    years["fiscal_year"] = years["fiscal_year_end"].dt.year
    years["ticker"] = ticker
    years["company"] = row._1
    years["sector"] = row.Industry
    years["fiscal_year_end_month"] = years["fiscal_year_end"].dt.month

    # Share counts become comparable with today's split-adjusted prices
    years["split_factor"] = years["fiscal_year_end"].map(lambda date: split_factor_after(prices, date))
    years["shares_adjusted"] = years["shares"] * years["split_factor"]
    years["eps"] = years["net_income"] / years["shares_adjusted"]

    # Results are assumed public 90 days after year end; use the next trading day
    due = years["fiscal_year_end"] + pd.Timedelta(days=RESULTS_LAG_DAYS)
    position = trading_days.searchsorted(due)
    years["signal_date"] = [
        trading_days[p] if p < len(trading_days) else pd.NaT for p in position
    ]

    # Price on the signal date: last close at or before it, if recent enough
    closes = prices["Close"].dropna()
    prices_on_signal = []
    for signal_date in years["signal_date"]:
        if pd.isna(signal_date) or closes.empty or closes.index[0] > signal_date:
            prices_on_signal.append(np.nan)
            continue
        last_date = closes.index[closes.index <= signal_date][-1]
        too_old = (signal_date - last_date).days > MAX_PRICE_GAP_DAYS
        prices_on_signal.append(np.nan if too_old else closes[last_date])
    years["current_price"] = prices_on_signal
    years["current_pe"] = years["current_price"] / years["eps"]
    return years


def validate_against_yahoo(all_years):
    """Compare each company's latest-year P/E (at today's price) with Yahoo's trailing P/E."""
    rows = []
    latest = all_years.sort_values("fiscal_year_end").groupby("ticker").tail(1)
    for row in latest.itertuples():
        info = json.loads((folder_for(row.ticker) / "info.json").read_text())
        prices = read_prices(row.ticker)
        last_close = prices["Close"].dropna().iloc[-1]
        my_pe = last_close / row.eps if row.eps and row.eps > 0 else np.nan
        yahoo_pe = info.get("trailingPE")
        yahoo_eps = info.get("trailingEps")
        try:
            yahoo_pe = float(yahoo_pe)
            yahoo_eps = float(yahoo_eps)
        except (TypeError, ValueError):
            yahoo_pe, yahoo_eps = np.nan, np.nan
        yahoo_shares = info.get("sharesOutstanding") or np.nan
        rows.append((row.ticker, row.fiscal_year, last_close, row.eps, yahoo_eps, my_pe, yahoo_pe,
                     row.shares_adjusted / yahoo_shares))
    check = pd.DataFrame(rows, columns=["ticker", "latest_fy", "last_close", "my_eps",
                                        "yahoo_trailing_eps", "my_pe", "yahoo_pe", "share_ratio"])
    check["pe_difference"] = check["my_pe"] / check["yahoo_pe"] - 1
    check["eps_difference"] = check["my_eps"] / check["yahoo_trailing_eps"] - 1

    comparable = check.dropna(subset=["pe_difference"])
    differs = comparable[comparable["pe_difference"].abs() > PE_CHECK_TOLERANCE].copy()
    eps_off = differs["eps_difference"].abs() > PE_CHECK_TOLERANCE
    shares_off = (differs["share_ratio"] - 1).abs() > PE_CHECK_TOLERANCE
    differs["likely_cause"] = np.select(
        [eps_off & shares_off, eps_off, shares_off],
        ["share count differs from Yahoo's (split or issue problem?)",
         "earnings differ (Yahoo uses last 12 months, we use the fiscal year)",
         "share count differs, EPS similar"],
        default="EPS similar (price or rounding)",
    )
    differs.to_csv(PE_CHECK_FILE.with_name("pe_check_differences.csv"), index=False)
    check.to_csv(PE_CHECK_FILE, index=False)

    print("\n--- Check against Yahoo trailing P/E (latest fiscal year, today's price) ---")
    print(f"companies checked:            {len(check)}")
    print(f"no comparable P/E (loss or missing): {len(check) - len(comparable)}")
    print(f"comparable:                   {len(comparable)}")
    print(f"within {PE_CHECK_TOLERANCE:.0%}:                    {len(comparable) - len(differs)}")
    print(f"differ by more than {PE_CHECK_TOLERANCE:.0%}:      {len(differs)}")
    print(differs["likely_cause"].value_counts().to_string())
    print("median absolute P/E difference: "
          f"{comparable['pe_difference'].abs().median():.1%}")
    print("largest differences:")
    print(differs.reindex(differs["pe_difference"].abs().sort_values(ascending=False).index)
          .head(8)[["ticker", "latest_fy", "my_pe", "yahoo_pe", "my_eps", "yahoo_trailing_eps", "share_ratio"]]
          .round(2).to_string(index=False))
    return check


# ---------- 6. P/E cleaning ----------

def clean_pe(panel):
    """Drop rows without a usable P/E and print how many each rule removes."""
    print("\n--- P/E cleaning ---")
    pe = panel["current_pe"]
    rules = [
        ("missing P/E (no price or no EPS)", pe.isna()),
        ("zero or negative P/E (loss-making)", pe <= 0),
        (f"P/E below {PE_MIN}", (pe > 0) & (pe < PE_MIN)),
        (f"P/E above {PE_MAX}", pe > PE_MAX),
    ]
    keep = pd.Series(True, index=panel.index)
    for label, mask in rules:
        print(f"  {label:40} {int(mask.sum()):5d}")
        keep &= ~mask
    print(f"  rows before {len(panel)}, after {int(keep.sum())}")
    return panel[keep].copy()


# ---------- 7-8. Features ----------

def safe_ratio(top, bottom):
    return (top / bottom).where(bottom != 0).replace([np.inf, -np.inf], np.nan)


def growth(current, previous):
    """Growth rate; the absolute value of the base keeps the sign meaningful for losses."""
    return ((current - previous) / previous.abs()).where(previous != 0)


def add_features(years):
    """Add the fundamental features. Needs the previous fiscal year for the growth columns."""
    years = years.sort_values(["ticker", "fiscal_year"]).copy()

    # Previous year's values, only when it is exactly the year before
    for column in ["revenue", "net_income", "eps"]:
        previous = years.groupby("ticker")[column].shift(1)
        previous_year = years.groupby("ticker")["fiscal_year"].shift(1)
        years[f"previous_{column}"] = previous.where(previous_year == years["fiscal_year"] - 1)
    years["has_previous_year"] = (
        years.groupby("ticker")["fiscal_year"].shift(1) == years["fiscal_year"] - 1
    )

    equity = years["equity"].where(years["equity"] > 0)
    capital_employed = years["total_assets"] - years["current_liabilities"]
    years["roe"] = safe_ratio(years["net_income"], equity)
    years["roce"] = safe_ratio(years["ebit"], capital_employed.where(capital_employed > 0))
    years["net_margin"] = safe_ratio(years["net_income"], years["revenue"])
    years["operating_margin"] = safe_ratio(years["operating_income"], years["revenue"])
    years["sales_growth"] = growth(years["revenue"], years["previous_revenue"])
    years["profit_growth"] = growth(years["net_income"], years["previous_net_income"])
    years["eps_growth"] = growth(years["eps"], years["previous_eps"])
    years["debt_to_equity"] = safe_ratio(years["total_debt"], equity)
    interest = years["interest_expense"].fillna(0)
    coverage = safe_ratio(years["ebit"], interest.where(interest > 0))
    coverage = coverage.where(interest > 0, INTEREST_COVERAGE_CAP)
    years["interest_coverage"] = coverage.clip(-INTEREST_COVERAGE_CAP, INTEREST_COVERAGE_CAP)
    years["asset_turnover"] = safe_ratio(years["revenue"], years["total_assets"])
    years["size"] = np.log(years["revenue"].where(years["revenue"] > 0))
    years["is_financial"] = (years["sector"] == FINANCIAL_SECTOR).astype(int)
    return years


def fill_and_winsorize(panel, feature_columns):
    """Fill gaps with the median of the same sector and signal year, then clip the extremes."""
    panel = panel.copy()
    for column in feature_columns:
        sector_median = panel.groupby(["sector", "signal_year"])[column].transform("median")
        year_median = panel.groupby("signal_year")[column].transform("median")
        fill_value = sector_median.fillna(year_median)
        gaps = panel[column].isna()
        if column == "operating_margin":
            gaps &= panel["is_financial"] == 0  # banks keep a missing value
        panel.loc[gaps, column] = fill_value[gaps]

    # Clip each feature at the 1st and 99th percentile of its own signal date
    for column in feature_columns:
        grouped = panel.groupby("signal_year")[column]
        lower = grouped.transform(lambda values: values.quantile(WINSOR_LOWER))
        upper = grouped.transform(lambda values: values.quantile(WINSOR_UPPER))
        panel[column] = panel[column].clip(lower, upper)
    return panel


def check_no_price_features(feature_columns):
    for name in feature_columns:
        lowered = name.lower()
        assert not any(word in lowered for word in FORBIDDEN_FEATURE_WORDS), (
            f"feature {name} looks like it uses the price"
        )
    assert "current_price" not in feature_columns and "current_pe" not in feature_columns


# ---------- Main ----------

def make_plots(panel, feature_columns):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    correlation = panel[NUMERIC_FEATURES + ["is_financial"]].corr()
    figure, axis = plt.subplots(figsize=(9, 7.5))
    image = axis.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(range(len(correlation)), correlation.columns, rotation=60, ha="right")
    axis.set_yticks(range(len(correlation)), correlation.columns)
    for i in range(len(correlation)):
        for j in range(len(correlation)):
            axis.text(j, i, f"{correlation.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
    figure.colorbar(image, ax=axis, label="correlation")
    axis.set_title("Correlation between features")
    figure.tight_layout()
    figure.savefig(CORRELATION_PLOT, dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(panel["current_pe"], bins=50, color="#3b7ea1")
    axis.axvline(panel["current_pe"].median(), color="black", linestyle="--",
                 label=f"median {panel['current_pe'].median():.1f}")
    axis.set_xlabel("P/E at signal date")
    axis.set_ylabel("company-years")
    axis.set_title("Distribution of P/E after cleaning")
    axis.legend()
    figure.tight_layout()
    figure.savefig(PE_HISTOGRAM_PLOT, dpi=150)
    plt.close(figure)


def main():
    companies, removed = choose_universe()
    trading_days = read_prices(NIFTY50_TICKER).index

    # Build every company-year, then keep March year ends only
    pieces = []
    for row in companies.itertuples():
        try:
            pieces.append(build_company_years(row, trading_days))
        except Exception as error:
            removed.loc[len(removed)] = (row.yahoo_ticker, row._1, f"could not read data: {error}")
    all_years = pd.concat([piece for piece in pieces if len(piece)], ignore_index=True)

    march_only = all_years["fiscal_year_end_month"] == FISCAL_YEAR_END_MONTH
    print(f"\nFiscal years not ending in March (dropped): {int((~march_only).sum())}")
    panel = all_years[march_only].copy()

    # Companies need at least 2 years with a price on the signal date
    priced_years = panel.groupby("ticker")["current_price"].transform(lambda s: s.notna().sum())
    few_priced = panel.loc[priced_years < MIN_PRICED_YEARS, ["ticker", "company"]].drop_duplicates()
    removed = pd.concat([removed, few_priced.assign(
        reason=f"fewer than {MIN_PRICED_YEARS} priced years")], ignore_index=True)
    panel = panel[priced_years >= MIN_PRICED_YEARS].copy()

    print("\n--- Removed from the universe ---")
    print(removed.groupby("reason").size().to_string())
    print(removed.to_string(index=False))

    validate_against_yahoo(panel)

    # Features first, so growth can use last year's accounts even if that year is dropped later
    panel = add_features(panel)
    panel = clean_pe(panel)

    # The first year of each company has no previous year, so no growth
    no_previous = ~panel["has_previous_year"]
    print(f"\nRows without a previous fiscal year (dropped for growth features): {int(no_previous.sum())}")
    print(panel.loc[no_previous].groupby("fiscal_year").size().rename("rows lost").to_string())
    panel = panel[~no_previous].copy()

    panel["signal_year"] = panel["signal_date"].dt.year
    sector_dummies = pd.get_dummies(panel["sector"], prefix="sector").astype(int)
    feature_columns = NUMERIC_FEATURES + ["is_financial"] + list(sector_dummies.columns)
    check_no_price_features(feature_columns)

    panel = pd.concat([panel, sector_dummies], axis=1)
    missing_before = panel[NUMERIC_FEATURES].isna().sum()
    panel = fill_and_winsorize(panel, NUMERIC_FEATURES)

    # A few rows stay empty when their whole signal year has no value to copy from
    must_have = [name for name in NUMERIC_FEATURES if name != "operating_margin"]
    still_missing = panel[must_have].isna().any(axis=1)
    print(f"\nRows still missing a feature after filling (dropped): {int(still_missing.sum())}")
    panel = panel[~still_missing].copy()

    keep_columns = (
        ["ticker", "company", "sector", "fiscal_year", "fiscal_year_end", "signal_date",
         "shares_adjusted", "eps", "current_price", "current_pe"] + feature_columns
    )
    panel = panel[keep_columns].sort_values(["signal_date", "ticker"]).reset_index(drop=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_FILE, index=False)
    make_plots(panel, feature_columns)

    print("\n=== Final panel ===")
    print(f"shape: {panel.shape}  ({panel['ticker'].nunique()} companies)")
    print("\nrows per signal year:")
    print(panel.groupby(panel["signal_date"].dt.year).size().to_string())
    print("\nmissing values per feature (before filling -> in final panel):")
    print(pd.DataFrame({"before": missing_before,
                        "after": panel[NUMERIC_FEATURES].isna().sum()}).to_string())
    print("(operating_margin stays missing for banks and finance companies on purpose)")
    pd.set_option("display.width", 200)
    print("\nsummary statistics:")
    print(panel[NUMERIC_FEATURES + ["current_pe"]].describe().round(2).T.to_string())
    print(f"\nP/E range: {panel['current_pe'].min():.2f} to {panel['current_pe'].max():.2f}, "
          f"median {panel['current_pe'].median():.2f}")
    print(f"\nfeature list ({len(feature_columns)}): {feature_columns}")
    print(f"saved {PANEL_FILE}, {CORRELATION_PLOT.name}, {PE_HISTOGRAM_PLOT.name}")


if __name__ == "__main__":
    main()
