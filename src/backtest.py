"""Attach forward returns to the predictions and build the buy signals."""

import numpy as np
import pandas as pd

from config import (
    FUTURE_PRICE_MAX_WAIT_DAYS, GAP_THRESHOLDS, HORIZONS_MONTHS, NIFTY50_TICKER,
    PREDICTIONS_FILE, SIGNALS_FILE, STOCKS_DIR, TOP_FRACTION,
)


def load_close_prices(ticker):
    """Close prices indexed by calendar date (split-adjusted, no dividends)."""
    folder = STOCKS_DIR / ticker.replace("^", "INDEX_")
    prices = pd.read_csv(folder / "prices.csv", usecols=["Date", "Close"])
    prices["Date"] = pd.to_datetime(prices["Date"].str[:10])
    return prices.dropna().drop_duplicates("Date").set_index("Date")["Close"].sort_index()


def price_on_or_after(prices, target_date):
    """First trading close on or after target_date, or (NaT, NaN) if none is close enough."""
    position = prices.index.searchsorted(target_date)
    if position >= len(prices):
        return pd.NaT, np.nan
    found_date = prices.index[position]
    if (found_date - target_date).days > FUTURE_PRICE_MAX_WAIT_DAYS:
        return pd.NaT, np.nan
    return found_date, prices.iloc[position]


def add_forward_returns(predictions, price_by_ticker, nifty_prices):
    """Add Forward_Return_<n>m and Nifty_Return_<n>m columns. Missing future data stays NaN."""
    data_end = nifty_prices.index[-1]
    result = predictions.copy()
    result["Date"] = pd.to_datetime(result["Date"])
    for months in HORIZONS_MONTHS:
        stock_returns, nifty_returns, status = [], [], []
        for _, row in result.iterrows():
            target_date = row["Date"] + pd.DateOffset(months=months)
            if target_date > data_end:
                stock_returns.append(np.nan)
                nifty_returns.append(np.nan)
                status.append("too_recent")
                continue
            future_date, future_price = price_on_or_after(price_by_ticker[row["Ticker"]], target_date)
            if pd.isna(future_date):
                stock_returns.append(np.nan)
                nifty_returns.append(np.nan)
                status.append("no_price")
                continue
            assert future_date > row["Date"], "future date must be after the signal date"
            stock_returns.append(future_price / row["Current_Price"] - 1)
            # Nifty over the same two dates (the close on or before the signal date)
            start_level = nifty_prices.loc[:row["Date"]].iloc[-1]
            nifty_returns.append(nifty_prices.loc[:future_date].iloc[-1] / start_level - 1)
            status.append("ok")
        result[f"Forward_Return_{months}m"] = stock_returns
        result[f"Nifty_Return_{months}m"] = nifty_returns
        result[f"Status_{months}m"] = status
    return result


def add_signals(data):
    """Signals use only the signal-date columns, ranked within each signal year."""
    result = data.copy()
    for threshold in GAP_THRESHOLDS:
        result[f"Signal_{int(round(threshold * 100))}"] = (result["Valuation_Gap"] > threshold).astype(int)
    gap_percentile = result.groupby("Signal_Year")["Valuation_Gap"].rank(pct=True)
    result["Signal_top20"] = (gap_percentile > 1 - TOP_FRACTION).astype(int)
    pe_percentile = result.groupby("Signal_Year")["Current_PE"].rank(pct=True)
    result["Signal_lowPE20"] = (pe_percentile <= TOP_FRACTION).astype(int)
    return result


def print_availability(data):
    print("\nRows with a forward return, per signal year and horizon")
    rows = []
    for year, group in data.groupby("Signal_Year"):
        row = {"Signal_Year": year, "Total": len(group)}
        for months in HORIZONS_MONTHS:
            counts = group[f"Status_{months}m"].value_counts()
            row[f"{months}m ok"] = counts.get("ok", 0)
            row[f"{months}m too recent"] = counts.get("too_recent", 0)
            row[f"{months}m no price"] = counts.get("no_price", 0)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print("('no price' = the stock has no close near the target date, e.g. delisted or suspended."
          " Dropping these flatters the results.)")


def print_preview(data):
    signal_columns = [c for c in data.columns if c.startswith("Signal_") and c != "Signal_Year"]
    print("\nPREVIEW ONLY - this is not the backtest. All returns are price returns without dividends,"
          " for both the stocks and the Nifty 50.")
    rows = []
    for months in HORIZONS_MONTHS:
        return_column = f"Forward_Return_{months}m"
        for year, group in data.groupby("Signal_Year"):
            group = group.dropna(subset=[return_column])
            if group.empty:
                continue
            base = {"Horizon": f"{months}m", "Year": year, "All stocks": len(group),
                    "Universe avg %": group[return_column].mean() * 100,
                    "Nifty %": group[f"Nifty_Return_{months}m"].iloc[0] * 100}
            for signal in signal_columns:
                picked = group[group[signal] == 1][return_column]
                rows.append({**base, "Signal": signal, "Picked": len(picked),
                             "Avg %": picked.mean() * 100, "Median %": picked.median() * 100})
    table = pd.DataFrame(rows)
    print(table.round(1).to_string(index=False))


def main():
    predictions = pd.read_csv(PREDICTIONS_FILE).rename(columns={"Date": "Date"})
    price_by_ticker = {ticker: load_close_prices(ticker) for ticker in predictions["Ticker"].unique()}
    nifty_prices = load_close_prices(NIFTY50_TICKER)
    print(f"Prices run until {nifty_prices.index[-1].date()}")

    data = add_forward_returns(predictions, price_by_ticker, nifty_prices)
    data = add_signals(data)
    print_availability(data)
    print_preview(data)

    return_columns = [f"Forward_Return_{m}m" for m in HORIZONS_MONTHS]
    signal_columns = [c for c in data.columns if c.startswith("Signal_") and c != "Signal_Year"]
    keep = ["Date", "Company", "Current_PE", "Fair_PE", "Valuation_Gap", "Signal_Year"] + signal_columns + return_columns
    data[keep].to_csv(SIGNALS_FILE, index=False)
    print(f"\nSaved {SIGNALS_FILE}")


if __name__ == "__main__":
    main()
