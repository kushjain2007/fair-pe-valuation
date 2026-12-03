"""Check how much usable data the sample download gave us, and what that means for a backtest."""

import json
import unicodedata
from datetime import date

import pandas as pd

from config import NIFTY50_TICKER, SAMPLE_DIR
from download_data import load_company_list, safe_folder_name

# Field we want -> rows that can supply it, and which statement they live in
FIELDS = {
    "net_income": ("income", ["Net Income"]),
    "total_revenue": ("income", ["Total Revenue"]),
    "operating_income": ("income", ["Operating Income"]),
    "interest_expense": ("income", ["Interest Expense"]),
    "total_debt": ("balance", ["Total Debt"]),
    "stockholders_equity": ("balance", ["Stockholders Equity"]),
    "total_assets": ("balance", ["Total Assets"]),
    "eps_basic_or_diluted": ("income", ["Basic EPS", "Diluted EPS"]),
    "shares_outstanding": ("balance", ["Ordinary Shares Number", "Share Issued"]),
}

RESULTS_DELAY_DAYS = 90
FORWARD_MONTHS = [3, 6, 12]
BIG_GAP_DAYS = 7


def read_statement(folder, name):
    path = folder / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame()
    table = pd.read_csv(path, index_col=0)
    table.columns = pd.to_datetime(table.columns)
    return table


def read_prices(folder):
    prices = pd.read_csv(folder / "prices.csv", index_col=0)
    # Dates carry the India time zone; keep just the calendar date
    prices.index = pd.to_datetime(prices.index.str[:10])
    return prices


def fiscal_label(period_end):
    # Name each year by the year it ends: March 2026 is FY2026, December 2021 is FY2021
    return f"FY{period_end.year}"


def plain_text(text):
    # Drop accents so "Nestlé" and "Nestle" compare equal
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def field_value(statements, field, period_end):
    statement_name, row_names = FIELDS[field]
    table = statements[statement_name]
    if period_end not in table.columns:
        return None
    for row in row_names:
        if row in table.index and pd.notna(table.at[row, period_end]):
            return table.at[row, period_end]
    return None


def check_company(ticker, nse_name):
    folder = SAMPLE_DIR / safe_folder_name(ticker)
    statements = {
        "income": read_statement(folder, "income_statement"),
        "balance": read_statement(folder, "balance_sheet"),
    }
    info = json.loads((folder / "info.json").read_text())
    prices = read_prices(folder)

    # A year counts as usable only if it actually reports net income
    all_periods = sorted(set(statements["income"].columns) | set(statements["balance"].columns))
    usable_periods = [p for p in all_periods if field_value(statements, "net_income", p) is not None]

    field_rows = []
    for period_end in all_periods:
        row = {"ticker": ticker, "period_end": period_end}
        for field in FIELDS:
            row[field] = field_value(statements, field, period_end) is not None
        field_rows.append(row)

    close = prices["Close"]
    calendar_gaps = close.index.to_series().diff().dt.days
    latest_close = close.iloc[-1]

    # Sanity checks: price x shares should match Yahoo's market cap, and the
    # P/E implied by the latest annual profit should be a believable number
    market_cap_ratio = None
    if info.get("sharesOutstanding") and info.get("marketCap"):
        market_cap_ratio = latest_close * info["sharesOutstanding"] / info["marketCap"]

    # A company-year is only usable if the stock was trading when results came out
    priced_periods = [
        p for p in usable_periods if close.index[0] <= p + pd.Timedelta(days=RESULTS_DELAY_DAYS)
    ]

    implied_pe = None
    if usable_periods:
        latest = usable_periods[-1]
        profit = field_value(statements, "net_income", latest)
        shares = field_value(statements, "shares_outstanding", latest) or info.get("sharesOutstanding")
        if profit and shares and profit > 0:
            implied_pe = latest_close / (profit / shares)

    nse_first_word = plain_text(nse_name.split()[0]).strip(".,")
    yahoo_name = info.get("longName") or info.get("shortName") or ""
    name_matches = nse_first_word in plain_text(yahoo_name)

    summary = {
        "ticker": ticker,
        "fy_count": len(usable_periods),
        "year_end": usable_periods[-1].strftime("%b") if usable_periods else None,
        "fiscal_years": (
            f"{fiscal_label(usable_periods[0])}-{fiscal_label(usable_periods[-1])}" if usable_periods else "none"
        ),
        "empty_cols": len(all_periods) - len(usable_periods),
        "priced_fy": len(priced_periods),
        "price_from": close.index[0].date(),
        "price_years": round((close.index[-1] - close.index[0]).days / 365.25, 1),
        "max_gap_days": int(calendar_gaps.max()) if len(close) > 1 else None,
        "big_gaps": int((calendar_gaps > BIG_GAP_DAYS).sum()),
        "zero_prices": int((close <= 0).sum() + close.isna().sum()),
        "currency": f"{info.get('currency')}/{info.get('financialCurrency')}",
        "name_ok": name_matches,
        "mcap_check": round(market_cap_ratio, 2) if market_cap_ratio else None,
        "implied_pe": round(implied_pe, 1) if implied_pe else None,
        "yahoo_pe": round(info["trailingPE"], 1) if info.get("trailingPE") else None,
    }
    return summary, field_rows, usable_periods, close.index[-1]


def signal_date_table(fiscal_year_ends, last_price_date):
    rows = []
    for year_end in fiscal_year_ends:
        signal = year_end + pd.Timedelta(days=RESULTS_DELAY_DAYS)
        row = {"fiscal_year": fiscal_label(year_end), "signal_date": signal.date()}
        for months in FORWARD_MONTHS:
            row[f"fwd_{months}m"] = "yes" if signal + pd.DateOffset(months=months) <= last_price_date else "no"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    sample = pd.read_csv(SAMPLE_DIR / "sample_companies.csv")
    summaries, field_rows, period_counts = [], [], {}
    last_price_dates = []

    for _, company in sample.iterrows():
        ticker = company["yahoo_ticker"]
        try:
            summary, rows, usable_periods, last_date = check_company(ticker, company["Company Name"])
        except Exception as error:
            print(f"Could not check {ticker}: {error}")
            continue
        summary["sector"] = company["Industry"][:22]
        summaries.append(summary)
        field_rows.extend(rows)
        last_price_dates.append(last_date)
        for period_end in usable_periods:
            period_counts[period_end] = period_counts.get(period_end, 0) + 1

    summary_table = pd.DataFrame(summaries).set_index("ticker")
    print("\n=== Per company ===")
    print(summary_table.to_string())

    # Field coverage across every company-year column Yahoo returned
    fields_table = pd.DataFrame(field_rows)
    usable = fields_table[fields_table["net_income"]]
    coverage = pd.DataFrame({
        "present_all_cols": fields_table[list(FIELDS)].sum(),
        "missing_all_cols": (~fields_table[list(FIELDS)]).sum(),
        "present_usable_years": usable[list(FIELDS)].sum(),
        "missing_usable_years": (~usable[list(FIELDS)]).sum(),
    })
    coverage["pct_missing_usable"] = (100 * coverage["missing_usable_years"] / len(usable)).round(0)
    print(f"\n=== Field coverage ({len(fields_table)} company-year columns, {len(usable)} with net income) ===")
    print(coverage.to_string())

    companies_missing = usable.groupby("ticker")[list(FIELDS)].apply(lambda g: (~g).any())
    print("\nCompanies missing each field in at least one usable year:")
    for field in FIELDS:
        names = companies_missing.index[companies_missing[field]].tolist()
        print(f"  {field:22} {len(names):2}  {', '.join(names)}")

    # Nifty 50 index prices
    index_prices = read_prices(SAMPLE_DIR / safe_folder_name(NIFTY50_TICKER))["Close"]
    print(
        f"\nNifty 50 ({NIFTY50_TICKER}): {index_prices.index[0].date()} to {index_prices.index[-1].date()}, "
        f"{len(index_prices)} trading days, longest gap {index_prices.index.to_series().diff().dt.days.max()} days"
    )

    # Which fiscal years do most companies have?
    year_counts = (
        pd.Series(period_counts).sort_index().rename(lambda p: f"{fiscal_label(p)} ({p.date()})")
    )
    print("\n=== Companies with usable statements per fiscal year ===")
    print(year_counts.to_string())

    common_years = [p for p, count in sorted(period_counts.items()) if count >= len(summaries) / 2]
    last_price_date = min(max(last_price_dates), index_prices.index[-1])
    print(f"\n=== Signal dates (results assumed public {RESULTS_DELAY_DAYS} days after year end) ===")
    print(f"Last price date available: {last_price_date.date()}")
    print(signal_date_table(common_years, last_price_date).to_string(index=False))

    full_list = load_company_list()
    rows_per_company = len(usable) / len(summaries)
    priced_per_company = summary_table["priced_fy"].sum() / len(summaries)
    print("\n=== Scaling up ===")
    print(f"Average fiscal years with statements per company: {rows_per_company:.1f}")
    print(f"Average fiscal years that also have a price on the signal date: {priced_per_company:.1f}")
    print(f"Estimated company-year rows for the full Nifty 500: about {rows_per_company * len(full_list):.0f} "
          f"with statements, about {priced_per_company * len(full_list):.0f} usable with prices")
    print(f"Today: {date.today()}")


if __name__ == "__main__":
    main()
