"""Download the Nifty 500 company list and raw price and fundamentals data from Yahoo Finance."""

import json
import ssl
import time
import urllib.request
from datetime import date
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SAMPLE_DIR = RAW_DIR / "sample"
NIFTY500_FILE = RAW_DIR / "nifty500_list.csv"

NIFTY500_URLS = [
    "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
]
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
    ),
    "Accept": "text/csv,*/*",
}

PRICE_START = "2015-01-01"
NIFTY50_TICKER = "^NSEI"
PAUSE_SECONDS = 2


def download_nifty500_list(force=False):
    """Save the official Nifty 500 constituents CSV exactly as NSE publishes it."""
    if NIFTY500_FILE.exists() and not force:
        return NIFTY500_FILE

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for url in NIFTY500_URLS:
        try:
            request = urllib.request.Request(url, headers=BROWSER_HEADERS)
            # certifi supplies trusted certificates that the macOS python.org build lacks
            context = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(request, timeout=30, context=context) as response:
                content = response.read()
        except Exception as error:
            print(f"Could not download from {url}: {error}")
            continue

        # A blocked request often returns an HTML page instead of the CSV
        if content.startswith(b"Company Name"):
            NIFTY500_FILE.write_bytes(content)
            return NIFTY500_FILE
        print(f"{url} did not return the expected CSV")

    raise RuntimeError(
        "The Nifty 500 list could not be downloaded automatically.\n"
        f"Open {NIFTY500_URLS[0]} in your browser, save the file, and put it at:\n"
        f"{NIFTY500_FILE}"
    )


def load_company_list():
    """Read the Nifty 500 list and add the Yahoo Finance ticker for each company."""
    companies = pd.read_csv(NIFTY500_FILE)
    companies["yahoo_ticker"] = companies["Symbol"].str.strip() + ".NS"
    return companies


def pick_sample(companies, sample_size=25, seed=42):
    """Pick a random sample that covers as many sectors as possible.

    One company is drawn from each sector in random order, then the rest
    are drawn at random from the remaining companies.
    """
    rng = np.random.default_rng(seed)
    sectors = companies["Industry"].unique()
    sectors = sectors[rng.permutation(len(sectors))]

    chosen = []
    for sector in sectors[:sample_size]:
        sector_rows = companies.index[companies["Industry"] == sector]
        chosen.append(rng.choice(sector_rows))

    still_needed = sample_size - len(chosen)
    if still_needed > 0:
        remaining = companies.index.difference(chosen)
        chosen.extend(rng.choice(remaining, size=still_needed, replace=False))

    return companies.loc[sorted(chosen)].reset_index(drop=True)


def with_retry(task, attempts=3, wait_seconds=5):
    """Run a download task, trying again a few times if it fails."""
    for attempt in range(1, attempts + 1):
        try:
            return task()
        except Exception as error:
            if attempt == attempts:
                raise
            print(f"    attempt {attempt} failed ({error}), retrying in {wait_seconds}s")
            time.sleep(wait_seconds)


def safe_folder_name(ticker):
    return ticker.replace("^", "INDEX_")


def download_prices(ticker, folder, end_date=None):
    """Save daily prices (unadjusted close and adjusted close) from 2015 onwards."""
    price_file = folder / "prices.csv"
    if price_file.exists():
        return "cached"

    end_date = end_date or date.today().isoformat()

    def fetch():
        prices = yf.Ticker(ticker).history(
            start=PRICE_START, end=end_date, auto_adjust=False, actions=True
        )
        if prices.empty:
            raise ValueError("no price rows returned")
        return prices

    prices = with_retry(fetch)
    folder.mkdir(parents=True, exist_ok=True)
    prices.to_csv(price_file)
    return "downloaded"


def download_fundamentals(ticker, folder):
    """Save the annual income statement, balance sheet, share count history and basic info."""
    done_marker = folder / "info.json"
    if done_marker.exists():
        return "cached"

    stock = yf.Ticker(ticker)
    folder.mkdir(parents=True, exist_ok=True)

    income = with_retry(lambda: stock.income_stmt)
    balance = with_retry(lambda: stock.balance_sheet)
    income.to_csv(folder / "income_statement.csv")
    balance.to_csv(folder / "balance_sheet.csv")

    try:
        shares = with_retry(lambda: stock.get_shares_full(start=PRICE_START))
        if shares is not None and len(shares) > 0:
            shares.rename("shares_outstanding").to_csv(folder / "shares_history.csv")
    except Exception as error:
        print(f"    share count history unavailable: {error}")

    info = with_retry(lambda: stock.info) or {}
    keep = [
        "longName", "shortName", "symbol", "currency", "financialCurrency",
        "exchange", "sector", "industry", "sharesOutstanding", "marketCap",
        "trailingPE", "trailingEps",
    ]
    (folder / "info.json").write_text(
        json.dumps({key: info.get(key) for key in keep}, indent=2, default=str)
    )
    return "downloaded"


def download_sample(sample):
    """Download prices and fundamentals for each sampled company plus the Nifty 50 index."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_DIR / "sample_companies.csv", index=False)

    failed = []

    print(f"Nifty 50 index ({NIFTY50_TICKER})")
    try:
        status = download_prices(NIFTY50_TICKER, SAMPLE_DIR / safe_folder_name(NIFTY50_TICKER))
        print(f"    prices: {status}")
    except Exception as error:
        print(f"    FAILED: {error}")
        failed.append((NIFTY50_TICKER, "prices", str(error)))

    for row in sample.itertuples():
        ticker = row.yahoo_ticker
        folder = SAMPLE_DIR / safe_folder_name(ticker)
        print(f"{ticker} ({row.Industry})")
        made_request = False

        for part, task in [("prices", download_prices), ("fundamentals", download_fundamentals)]:
            try:
                status = task(ticker, folder)
                made_request = made_request or status == "downloaded"
                print(f"    {part}: {status}")
            except Exception as error:
                made_request = True
                print(f"    {part} FAILED: {error}")
                failed.append((ticker, part, str(error)))

        if made_request:
            time.sleep(PAUSE_SECONDS)

    return failed


def main():
    download_nifty500_list()
    companies = load_company_list()
    print(f"Nifty 500 list: {len(companies)} companies, {companies['Industry'].nunique()} sectors\n")

    sample = pick_sample(companies)
    failed = download_sample(sample)

    print("\nFailed downloads:")
    if failed:
        for ticker, part, reason in failed:
            print(f"  {ticker:15} {part:12} {reason}")
    else:
        print("  none")


if __name__ == "__main__":
    main()
