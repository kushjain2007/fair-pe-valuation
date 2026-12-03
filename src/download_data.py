"""Download the Nifty 500 company list and raw price and fundamentals data from Yahoo Finance."""

import json
import shutil
import ssl
import time
import urllib.request
from datetime import date

import certifi
import pandas as pd
import yfinance as yf

from config import (
    FAILED_TICKERS_FILE, NIFTY50_TICKER, NIFTY500_FILE, NIFTY500_URLS, PAUSE_SECONDS,
    PRICE_START, RAW_DIR, RETRY_WAITS, SAMPLE_DIR, STOCKS_DIR,
)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
    ),
    "Accept": "text/csv,*/*",
}
PROGRESS_EVERY = 25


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


def with_retry(task):
    """Run a download task; on failure retry up to 3 times, waiting longer each time."""
    for wait_seconds in RETRY_WAITS:
        try:
            return task()
        except Exception as error:
            print(f"    failed ({error}), retrying in {wait_seconds}s")
            time.sleep(wait_seconds)
    return task()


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


def require_rows(table, name):
    """Yahoo sometimes returns an empty table instead of an error, so treat that as a failure."""
    if table is None or table.empty:
        raise ValueError(f"empty {name}")
    return table


def download_fundamentals(ticker, folder):
    """Save the annual income statement, balance sheet, share count history and basic info."""
    done_marker = folder / "info.json"
    if done_marker.exists():
        return "cached"

    stock = yf.Ticker(ticker)
    folder.mkdir(parents=True, exist_ok=True)

    income = with_retry(lambda: require_rows(stock.income_stmt, "income statement"))
    balance = with_retry(lambda: require_rows(stock.balance_sheet, "balance sheet"))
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


def reuse_sample_data(ticker):
    """Copy a company already downloaded for the sample, so it is not fetched again."""
    sample_folder = SAMPLE_DIR / safe_folder_name(ticker)
    stock_folder = STOCKS_DIR / safe_folder_name(ticker)
    if (sample_folder / "info.json").exists() and not stock_folder.exists():
        shutil.copytree(sample_folder, stock_folder)


def save_failures(failed):
    FAILED_TICKERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(failed, columns=["ticker", "part", "reason"]).to_csv(
        FAILED_TICKERS_FILE, index=False
    )


def download_all(companies):
    """Download the index and every company, skipping whatever is already saved."""
    STOCKS_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    downloaded = 0

    print(f"Nifty 50 index ({NIFTY50_TICKER})")
    reuse_sample_data(NIFTY50_TICKER)
    try:
        download_prices(NIFTY50_TICKER, STOCKS_DIR / safe_folder_name(NIFTY50_TICKER))
    except Exception as error:
        print(f"    FAILED: {error}")
        failed.append((NIFTY50_TICKER, "prices", str(error)))

    total = len(companies)
    try:
        for number, row in enumerate(companies.itertuples(), start=1):
            ticker = row.yahoo_ticker
            reuse_sample_data(ticker)
            folder = STOCKS_DIR / safe_folder_name(ticker)
            made_request = False
            company_ok = True

            for part, task in [("prices", download_prices), ("fundamentals", download_fundamentals)]:
                try:
                    made_request = (task(ticker, folder) == "downloaded") or made_request
                except Exception as error:
                    made_request = True
                    company_ok = False
                    print(f"{ticker} {part} FAILED: {error}")
                    failed.append((ticker, part, str(error)))

            if made_request:
                downloaded += company_ok
                time.sleep(PAUSE_SECONDS)
            if number % PROGRESS_EVERY == 0 or number == total:
                print(f"[{number}/{total}] done so far, {len(failed)} failures")
    finally:
        # Written even if the run is interrupted, so the log is never stale
        save_failures(failed)

    return downloaded, failed


def main():
    started = time.time()
    download_nifty500_list()
    companies = load_company_list()
    print(f"Nifty 500 list: {len(companies)} companies\n")

    downloaded, failed = download_all(companies)

    failed_companies = len({ticker for ticker, _, _ in failed})
    saved = sum(
        1 for ticker in companies["yahoo_ticker"]
        if (STOCKS_DIR / safe_folder_name(ticker) / "info.json").exists()
    )
    minutes = (time.time() - started) / 60
    print("\nSummary")
    print(f"  companies in list:        {len(companies)}")
    print(f"  fully saved in total:     {saved}")
    print(f"  newly downloaded now:     {downloaded}")
    print(f"  failed (see {FAILED_TICKERS_FILE.name}): {failed_companies}")
    print(f"  time taken:               {minutes:.1f} minutes")


if __name__ == "__main__":
    main()
