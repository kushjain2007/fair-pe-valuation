"""Attach forward returns to the predictions and build the buy signals."""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    BACKTEST_FILE, DAILY_VALUES_FILE, DRAWDOWN_PLOT, EQUITY_CURVE_PLOT, EXECUTION_LAG,
    FUTURE_PRICE_MAX_WAIT_DAYS, GAP_THRESHOLDS, HORIZONS_MONTHS, NIFTY50_TICKER,
    PREDICTIONS_FILE, SIGNALS_FILE, START_VALUE, STOCK_STRATEGIES, STOCKS_DIR,
    TOP_FRACTION, TRANSACTION_COST,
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


def build_signals():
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




# ---------------------------------------------------------------------------
# Stage 7: portfolio simulation
# ---------------------------------------------------------------------------

def get_periods(signal_dates, trading_days):
    """One period per signal date: entry = trading day after the signal, end = next entry."""
    entries = []
    for signal_date in signal_dates:
        position = trading_days.searchsorted(signal_date, side="right") + EXECUTION_LAG - 1
        entries.append(trading_days[position])
    periods = []
    for index, signal_date in enumerate(signal_dates):
        complete = index + 1 < len(signal_dates)
        end = entries[index + 1] if complete else trading_days[-1]
        assert entries[index] > signal_date, "entry date must be after the signal date"
        periods.append({"signal": signal_date, "entry": entries[index], "end": end, "complete": complete})
    return periods


def build_price_table(tickers, trading_days):
    """Close prices on every trading day; a missing day carries the last price forward."""
    columns = {ticker: load_close_prices(ticker) for ticker in tickers}
    table = pd.DataFrame(columns).reindex(trading_days.union(pd.DatetimeIndex(
        sorted({d for prices in columns.values() for d in prices.index})))).sort_index()
    return table.ffill().reindex(trading_days)


def basket_growth(price_table, tickers, period):
    """Daily growth factor (1.0 at entry) of an equal-weighted, buy-and-hold basket."""
    window = price_table.loc[period["entry"]:period["end"], tickers]
    assert window.index.max() <= period["end"], "no price after the period end may be used"
    entry_prices = window.iloc[0]
    held = entry_prices.dropna().index  # stocks that have a price at entry
    growth = (window[held] / entry_prices[held]).mean(axis=1)
    return growth, len(held)


def simulate(signals, price_table, nifty_prices, periods, cost):
    """Chain the periods for every strategy. Returns daily values and per-period rows."""
    trading_days = price_table.index
    start_day = trading_days[trading_days.searchsorted(periods[0]["signal"], side="right") - 1]
    curve_days = trading_days[trading_days >= start_day]
    daily = pd.DataFrame(index=curve_days, columns=STOCK_STRATEGIES + ["Nifty_50"], dtype=float)
    rows = []
    nifty_table = nifty_prices.to_frame("Nifty_50").reindex(trading_days).ffill()
    for strategy in STOCK_STRATEGIES + ["Nifty_50"]:
        value = float(START_VALUE)
        daily.loc[start_day, strategy] = value
        for number, period in enumerate(periods):
            window_days = trading_days[(trading_days >= period["entry"]) & (trading_days <= period["end"])]
            if strategy == "Nifty_50":
                members = ["Nifty_50"]
                growth, count = basket_growth(nifty_table, members, period)
                charged = number == 0  # one purchase, held through every period
                count = 1
            else:
                year_rows = signals[signals["Date"] == period["signal"]]
                members = year_rows["Ticker"].tolist() if strategy == "All_stocks" else \
                    year_rows.loc[year_rows[strategy] == 1, "Ticker"].tolist()
                charged = True
                if members:
                    growth, count = basket_growth(price_table, members, period)
                else:
                    growth, count = pd.Series(1.0, index=window_days), 0  # no stocks: stay in cash
            if strategy != "Nifty_50":
                charged = charged and count > 0
            value_before = value
            entry_value = value * (1 - cost) if charged else value
            values = entry_value * growth
            # the entry day overwrites the previous period's end day: sell and rebuy at the same Close
            daily.loc[values.index, strategy] = values.values
            value = float(values.iloc[-1])  # value at the end, before the next rebalance cost
            rows.append({"Strategy": strategy, "Costs": cost > 0, "Signal_Date": period["signal"],
                         "Entry_Date": period["entry"], "End_Date": period["end"],
                         "Number_of_Stocks": count, "Portfolio_Return": value / value_before - 1,
                         "Portfolio_Value": value, "Period_complete": period["complete"],
                         "Tickers": members if strategy != "Nifty_50" else []})
        assert daily[strategy].notna().all(), "equity curve has gaps"
        assert daily[strategy].iloc[0] == START_VALUE, "equity curve must start at 100"
    return daily, pd.DataFrame(rows)


def add_nifty_columns(table, nifty_prices):
    """Nifty return over the same entry-to-end dates as each period, plus its chained value."""
    result = table.copy()
    result["Nifty_Return"] = [nifty_prices.loc[row.End_Date] / nifty_prices.loc[row.Entry_Date] - 1
                              for row in result.itertuples()]
    nifty_rows = result[result["Strategy"] == "Nifty_50"].set_index(["Costs", "Signal_Date"])["Portfolio_Value"]
    result["Nifty_Value"] = [nifty_rows[(row.Costs, row.Signal_Date)] for row in result.itertuples()]
    return result


def overlap_with_previous(signals, periods):
    """Share of Signal_top20 stocks that were also in the previous year's top 20."""
    result = {}
    previous = None
    for period in periods:
        year_rows = signals[signals["Date"] == period["signal"]]
        current = set(year_rows.loc[year_rows["Signal_top20"] == 1, "Ticker"])
        result[period["signal"]] = len(current & previous) / len(current) if previous else np.nan
        previous = current
    return result


def print_period_table(table, overlap):
    free = table[~table["Costs"]]
    print("\nPer period (price returns, no costs, entry to next entry)")
    rows = []
    for signal_date, group in free.groupby("Signal_Date"):
        by_name = group.set_index("Strategy")
        row = {"Signal": signal_date.date(), "Entry": by_name["Entry_Date"].iloc[0].date(),
               "End": by_name["End_Date"].iloc[0].date(),
               "Complete": "yes" if by_name["Period_complete"].iloc[0] else "NO"}
        for name in STOCK_STRATEGIES:
            row[f"{name} n"] = by_name.loc[name, "Number_of_Stocks"]
            row[f"{name} %"] = round(by_name.loc[name, "Portfolio_Return"] * 100, 1)
        row["Nifty %"] = round(by_name.loc["Nifty_50", "Portfolio_Return"] * 100, 1)
        row["Top20 overlap %"] = round(overlap[signal_date] * 100) if not np.isnan(overlap[signal_date]) else "n/a"
        rows.append(row)
    print(pd.DataFrame(rows).T.to_string(header=False))


def print_final_values(daily_free, daily_cost):
    print("\nFinal value of 100 (price returns, last date " + str(daily_free.index[-1].date()) + ")")
    summary = pd.DataFrame({"No costs": daily_free.iloc[-1], f"With {TRANSACTION_COST:.1%} costs": daily_cost.iloc[-1]})
    print(summary.round(1).to_string())


def draw_plots(daily_free, last_entry):
    colors = {"Signal_top20": "#1f77b4", "Signal_lowPE20": "#2ca02c", "Signal_30": "#9467bd",
              "All_stocks": "#7f7f7f", "Nifty_50": "#d62728"}
    fig, axis = plt.subplots(figsize=(11, 6))
    for name in daily_free.columns:
        axis.plot(daily_free.index, daily_free[name], label=name, color=colors[name],
                  linewidth=2.2 if name == "Signal_top20" else 1.4)
    axis.axvspan(last_entry, daily_free.index[-1], color="orange", alpha=0.15)
    axis.axvline(last_entry, color="orange", linestyle="--")
    axis.text(last_entry, axis.get_ylim()[1], " incomplete last period", va="top", color="darkorange")
    axis.set_title("Growth of 100 (price returns, no costs, equal weight, buy and hold)")
    axis.set_ylabel("Value")
    axis.legend(loc="upper left")
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(EQUITY_CURVE_PLOT, dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(11, 4.5))
    for name in ["Signal_top20", "Nifty_50"]:
        drawdown = daily_free[name] / daily_free[name].cummax() - 1
        axis.plot(drawdown.index, drawdown * 100, label=name, color=colors[name])
    axis.axvline(last_entry, color="orange", linestyle="--", label="incomplete last period starts")
    axis.set_title("Drawdown from the previous peak (no costs)")
    axis.set_ylabel("%")
    axis.legend(loc="lower left")
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(DRAWDOWN_PLOT, dpi=150)
    plt.close(fig)


def run_backtest():
    signals = pd.read_csv(SIGNALS_FILE, parse_dates=["Date"])
    # signals.csv has no ticker column; the company name plus date is unique and matches predictions.csv
    tickers = pd.read_csv(PREDICTIONS_FILE, parse_dates=["Date"])[["Date", "Company", "Ticker"]]
    signals = signals.merge(tickers, on=["Date", "Company"], how="left", validate="one_to_one")
    assert signals["Ticker"].notna().all(), "every signal row needs a ticker"

    nifty_prices = load_close_prices(NIFTY50_TICKER)
    trading_days = nifty_prices.index
    price_table = build_price_table(signals["Ticker"].unique(), trading_days)
    print(f"{len(trading_days)} trading days, prices end {trading_days[-1].date()}")

    signal_dates = sorted(signals["Date"].unique())
    periods = get_periods([pd.Timestamp(d) for d in signal_dates], trading_days)
    daily_free, table_free = simulate(signals, price_table, nifty_prices, periods, 0.0)
    daily_cost, table_cost = simulate(signals, price_table, nifty_prices, periods, TRANSACTION_COST)

    table = add_nifty_columns(pd.concat([table_free, table_cost], ignore_index=True), nifty_prices)
    overlap = overlap_with_previous(signals, periods)
    print_period_table(table, overlap)
    print_final_values(daily_free, daily_cost)

    # Saved files
    saved = table.rename(columns={"Signal_Date": "Date"})
    saved = saved[["Strategy", "Costs", "Date", "Entry_Date", "End_Date", "Number_of_Stocks", "Portfolio_Return",
                   "Nifty_Return", "Portfolio_Value", "Nifty_Value", "Period_complete"]]
    saved.to_csv(BACKTEST_FILE, index=False)
    daily_free.columns = [f"{name}_no_costs" for name in daily_free.columns]
    daily_cost.columns = [f"{name}_with_costs" for name in daily_cost.columns]
    daily_out = pd.concat([daily_free, daily_cost], axis=1)
    daily_out.index.name = "Date"
    daily_out.to_csv(DAILY_VALUES_FILE)
    draw_plots(daily_free.rename(columns=lambda c: c.replace("_no_costs", "")), periods[-1]["entry"])
    print(f"\nSaved {BACKTEST_FILE}, {DAILY_VALUES_FILE} and the plots")

    completed = sum(p["complete"] for p in periods)
    print(f"""
Notes
- Completed periods: {completed}. The last period ({periods[-1]['entry'].date()} to {periods[-1]['end'].date()}) is
  incomplete: it is only a few months long, so its return says very little.
- Two completed periods are far too few to say whether the strategy works. No conclusion is drawn here.
- Survivorship bias: the stock list is today's Nifty 500. Companies that were delisted, merged or dropped
  from the index are missing, and past winners are over-represented. This flatters every stock strategy
  (and the equal-weight portfolio) compared with the Nifty 50.
- Costs of {TRANSACTION_COST:.1%} round trip per rebalance are a rough assumption (the Nifty is charged once,
  at its single purchase). Real costs depend on size, liquidity and taxes.
- All returns are price returns without dividends, for stocks and the Nifty.""")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "signals":
        build_signals()
    else:
        run_backtest()


if __name__ == "__main__":
    main()
