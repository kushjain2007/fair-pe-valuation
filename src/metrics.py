"""Performance metrics and robustness checks for the backtest."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from backtest import build_price_table, get_periods, load_close_prices
from config import (
    BEST_WORST_FILE, BEST_WORST_PLOT, DAILY_VALUES_FILE, GAP_THRESHOLDS, HORIZONS_MONTHS,
    METRICS_FILE, METRICS_SEED, N_RANDOM_PORTFOLIOS, NIFTY50_TICKER, PANEL_FILE,
    PERFORMANCE_ALL_FILE, PREDICTIONS_FILE, RANDOM_PORTFOLIO_PLOT, RISK_FREE_RATE, SIGNALS_FILE,
    STOCK_STRATEGIES, THRESHOLD_PLOT, TRADING_DAYS_PER_YEAR, TRANSACTION_COST, TRIM_BEST_STOCKS,
)

STRATEGIES = STOCK_STRATEGIES + ["Nifty_50"]
THRESHOLD_SIGNALS = [f"Signal_{int(round(t * 100))}" for t in GAP_THRESHOLDS] + ["Signal_top20"]


def main_horizon(year):
    """12 months where it exists, otherwise 3 months (the 2026 signals are too recent)."""
    return 12 if year < 2026 else 3


# ---------------------------------------------------------------------------
# 1. Performance of the daily equity curves
# ---------------------------------------------------------------------------

def curve_metrics(values):
    """Metrics for one equity curve (a Series indexed by date)."""
    daily_returns = values.pct_change().dropna()
    years = (values.index[-1] - values.index[0]).days / 365.25
    total_return = values.iloc[-1] / values.iloc[0] - 1
    volatility = daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    cagr = (1 + total_return) ** (1 / years) - 1
    drawdown = values / values.cummax() - 1

    def sharpe(risk_free):
        excess = daily_returns - risk_free / TRADING_DAYS_PER_YEAR
        return excess.mean() * TRADING_DAYS_PER_YEAR / volatility

    return {"Years covered": years, "Total return %": total_return * 100, "CAGR %": cagr * 100,
            "Volatility %": volatility * 100, f"Sharpe (rf {RISK_FREE_RATE:.0%})": sharpe(RISK_FREE_RATE),
            "Sharpe (rf 0%)": sharpe(0.0), "Max drawdown %": drawdown.min() * 100,
            "Mean daily return %": daily_returns.mean() * 100, "Median daily return %": daily_returns.median() * 100}


def performance_tables(daily):
    rows = []
    for strategy in STRATEGIES:
        for costs, suffix in [("no costs", "no_costs"), (f"{TRANSACTION_COST:.1%} costs", "with_costs")]:
            rows.append({"Strategy": strategy, "Costs": costs, **curve_metrics(daily[f"{strategy}_{suffix}"])})
    return pd.DataFrame(rows)


def save_performance(all_metrics, win_rates):
    all_metrics = all_metrics.merge(win_rates, on="Strategy", how="left")
    all_metrics.round(3).to_csv(PERFORMANCE_ALL_FILE, index=False)
    metric_names = [c for c in all_metrics.columns if c not in ("Strategy", "Costs")]
    pieces = []
    for costs, group in all_metrics.groupby("Costs", sort=False):
        group = group.set_index("Strategy")
        for metric in metric_names:
            pieces.append({"Costs": costs, "Metric": metric, "Strategy": group.loc["Signal_top20", metric],
                           "Nifty": group.loc["Nifty_50", metric]})
    side_by_side = pd.DataFrame(pieces)
    side_by_side.round(3).to_csv(METRICS_FILE, index=False)
    return side_by_side


# ---------------------------------------------------------------------------
# Per-stock returns over the backtest periods (entry to next entry)
# ---------------------------------------------------------------------------

def period_returns(signals, price_table, periods):
    """One row per stock and signal year with the return from entry Close to period end Close."""
    pieces = []
    for period in periods:
        year_rows = signals[signals["Date"] == period["signal"]].copy()
        entry_prices = price_table.loc[period["entry"], year_rows["Ticker"]].to_numpy()
        end_prices = price_table.loc[period["end"], year_rows["Ticker"]].to_numpy()
        year_rows["Period_Return"] = end_prices / entry_prices - 1
        year_rows["Period_complete"] = period["complete"]
        pieces.append(year_rows)
    return pd.concat(pieces, ignore_index=True)


def win_rate_table(stock_returns):
    """Share of stocks with a positive return in each period, per strategy."""
    rows, print_rows = [], []
    for year, group in stock_returns.groupby("Signal_Year"):
        row = {"Signal_Year": year}
        for strategy in STOCK_STRATEGIES:
            picked = group if strategy == "All_stocks" else group[group[strategy] == 1]
            row[strategy] = (picked["Period_Return"] > 0).mean() * 100
        print_rows.append(row)
    table = pd.DataFrame(print_rows)
    overall = {s: table[s].mean() for s in STOCK_STRATEGIES}
    # average of the per-period win rates, saved with the performance table
    rows = [{"Strategy": s, "Win rate % (avg of periods)": overall[s]} for s in STOCK_STRATEGIES]
    return table, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2-3. Thresholds and holding periods
# ---------------------------------------------------------------------------

def threshold_table(signals):
    rows = []
    for year, group in signals.groupby("Signal_Year"):
        months = main_horizon(year)
        column = f"Forward_Return_{months}m"
        valid = group.dropna(subset=[column])
        for name in THRESHOLD_SIGNALS:
            picked = valid[valid[name] == 1]
            rows.append({"Signal_Year": year, "Horizon": f"{months}m", "Signal": name, "Stocks": len(picked),
                         "Avg return %": picked[column].mean() * 100 if len(picked) else np.nan,
                         "All stocks %": valid[column].mean() * 100})
    return pd.DataFrame(rows)


def holding_period_table(signals):
    rows = []
    for year, group in signals.groupby("Signal_Year"):
        for months in HORIZONS_MONTHS:
            column = f"Forward_Return_{months}m"
            valid = group.dropna(subset=[column])
            if valid.empty:
                continue
            picked = valid[valid["Signal_top20"] == 1][column]
            rows.append({"Signal_Year": year, "Horizon": f"{months}m", "Top20 avg %": picked.mean() * 100,
                         "All stocks avg %": valid[column].mean() * 100,
                         "Difference (pts)": (picked.mean() - valid[column].mean()) * 100})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Random portfolios
# ---------------------------------------------------------------------------

def random_portfolio_check(signals):
    rng = np.random.default_rng(METRICS_SEED)
    rows, draws_by_key = [], {}
    for year, group in signals.groupby("Signal_Year"):
        for months in HORIZONS_MONTHS:
            column = f"Forward_Return_{months}m"
            valid = group.dropna(subset=[column])
            if valid.empty:
                continue
            returns = valid[column].to_numpy()
            size = int(valid["Signal_top20"].sum())
            actual = valid.loc[valid["Signal_top20"] == 1, column].mean()
            random_means = np.array([rng.choice(returns, size=size, replace=False).mean()
                                     for _ in range(N_RANDOM_PORTFOLIOS)])
            draws_by_key[(year, months)] = (random_means, actual)
            rows.append({"Signal_Year": year, "Horizon": f"{months}m", "Stocks": size,
                         "Top20 avg %": actual * 100, "Random avg %": random_means.mean() * 100,
                         "All stocks avg %": returns.mean() * 100,
                         "Percentile of top20": (random_means < actual).mean() * 100})
    return pd.DataFrame(rows), draws_by_key


# ---------------------------------------------------------------------------
# 5. Noise checks
# ---------------------------------------------------------------------------

def noise_table(signals):
    rows = []
    for year, group in signals.groupby("Signal_Year"):
        months = main_horizon(year)
        column = f"Forward_Return_{months}m"
        valid = group.dropna(subset=[column])
        picked = valid.loc[valid["Signal_top20"] == 1, column].sort_values(ascending=False)
        rest = valid.loc[valid["Signal_top20"] == 0, column]
        t_stat, p_value = stats.ttest_ind(picked, rest, equal_var=False)
        rows.append({"Signal_Year": year, "Horizon": f"{months}m", "Top20 avg %": picked.mean() * 100,
                     "Rest avg %": rest.mean() * 100, "t-stat": t_stat, "p-value": p_value,
                     f"Avg without best {TRIM_BEST_STOCKS} %": picked.iloc[TRIM_BEST_STOCKS:].mean() * 100,
                     "Top20 median %": picked.median() * 100})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Sector concentration
# ---------------------------------------------------------------------------

def sector_table(signals):
    rows = []
    for year, group in signals.groupby("Signal_Year"):
        all_share = group["Sector"].value_counts(normalize=True) * 100
        top_share = group.loc[group["Signal_top20"] == 1, "Sector"].value_counts(normalize=True) * 100
        for sector in all_share.index:
            rows.append({"Signal_Year": year, "Sector": sector, "Top20 share %": top_share.get(sector, 0.0),
                         "All stocks share %": all_share[sector],
                         "Over-representation (pts)": top_share.get(sector, 0.0) - all_share[sector]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 7. Plots and best / worst picks
# ---------------------------------------------------------------------------

def plot_thresholds(table):
    years = sorted(table["Signal_Year"].unique())
    fig, axes = plt.subplots(1, len(years), figsize=(14, 4.5), sharey=True)
    for axis, year in zip(axes, years):
        part = table[table["Signal_Year"] == year]
        axis.bar(part["Signal"], part["Avg return %"], color="#1f77b4")
        axis.axhline(part["All stocks %"].iloc[0], color="#d62728", linestyle="--", label="all stocks")
        axis.set_title(f"{year} signals ({part['Horizon'].iloc[0]} return)")
        axis.tick_params(axis="x", rotation=45)
        for position, count in enumerate(part["Stocks"]):
            axis.text(position, 0.3, f"n={count}", ha="center", fontsize=8, color="white")
        axis.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Average return %")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(THRESHOLD_PLOT, dpi=150)
    plt.close(fig)


def plot_random(draws_by_key):
    keys = [(year, main_horizon(year)) for year in sorted({k[0] for k in draws_by_key})]
    fig, axes = plt.subplots(1, len(keys), figsize=(14, 4.2))
    for axis, key in zip(axes, keys):
        random_means, actual = draws_by_key[key]
        axis.hist(random_means * 100, bins=40, color="#9aa5b1")
        axis.axvline(actual * 100, color="#1f77b4", linewidth=2.5, label="Signal_top20")
        axis.set_title(f"{key[0]} signals, {key[1]}m return")
        axis.set_xlabel("Average return % of a random portfolio")
        axis.legend()
    fig.tight_layout()
    fig.savefig(RANDOM_PORTFOLIO_PLOT, dpi=150)
    plt.close(fig)


def best_and_worst(stock_returns):
    picked = stock_returns[stock_returns["Signal_top20"] == 1].sort_values("Period_Return")
    picks = pd.concat([picked.tail(10).iloc[::-1].assign(Group="Best 10"), picked.head(10).assign(Group="Worst 10")])
    picks = picks[["Group", "Signal_Year", "Company", "Sector", "Valuation_Gap", "Period_Return", "Period_complete"]]
    picks.round(4).to_csv(BEST_WORST_FILE, index=False)
    fig, axis = plt.subplots(figsize=(10, 8))
    labels = [f"{r.Company[:28]} ({r.Signal_Year})" for r in picks.itertuples()]
    colors = ["#2ca02c" if g == "Best 10" else "#d62728" for g in picks["Group"]]
    axis.barh(labels[::-1], picks["Period_Return"].to_numpy()[::-1] * 100, color=colors[::-1])
    axis.set_xlabel("Return % from entry to period end (2026 picks: incomplete period)")
    axis.set_title("Signal_top20: best and worst 10 picks across all years")
    axis.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(BEST_WORST_PLOT, dpi=150)
    plt.close(fig)
    return picks


# ---------------------------------------------------------------------------

def show(title, table, digits=1):
    print(f"\n{title}")
    print(table.round(digits).to_string(index=False))


def main():
    daily = pd.read_csv(DAILY_VALUES_FILE, index_col="Date", parse_dates=True)
    signals = pd.read_csv(SIGNALS_FILE, parse_dates=["Date"])
    predictions = pd.read_csv(PREDICTIONS_FILE, parse_dates=["Date"])[["Date", "Company", "Ticker"]]
    signals = signals.merge(predictions, on=["Date", "Company"], how="left", validate="one_to_one")
    sectors = pd.read_csv(PANEL_FILE, usecols=["ticker", "sector"]).drop_duplicates("ticker")
    signals = signals.merge(sectors.rename(columns={"ticker": "Ticker", "sector": "Sector"}), on="Ticker", how="left")
    assert signals["Ticker"].notna().all() and signals["Sector"].notna().all()

    # Per-stock period returns, recomputed with the same timing as the backtest
    nifty_prices = load_close_prices(NIFTY50_TICKER)
    price_table = build_price_table(signals["Ticker"].unique(), nifty_prices.index)
    periods = get_periods([pd.Timestamp(d) for d in sorted(signals["Date"].unique())], nifty_prices.index)
    stock_returns = period_returns(signals, price_table, periods)

    # 1. Performance
    all_metrics = performance_tables(daily)
    win_by_year, win_summary = win_rate_table(stock_returns)
    side_by_side = save_performance(all_metrics, win_summary)
    years = all_metrics["Years covered"].iloc[0]
    print(f"The daily curve covers only about {years:.1f} years ({daily.index[0].date()} to {daily.index[-1].date()}),"
          " so every ratio below is very rough.")
    show("Signal_top20 vs Nifty 50", side_by_side, 2)
    show("All strategies", all_metrics, 2)
    show("Win rate: % of stocks with a positive return in each period (2026 is incomplete)", win_by_year, 1)

    # 2-3. Thresholds and holding periods
    thresholds = threshold_table(signals)
    show("Threshold robustness (12m return; 3m for the 2026 signals)", thresholds, 1)
    plot_thresholds(thresholds)
    show("Holding periods: Signal_top20 vs all stocks, per signal year (not chained)", holding_period_table(signals), 1)

    # 4. Random portfolios
    random_table, draws = random_portfolio_check(signals)
    show(f"Random portfolios ({N_RANDOM_PORTFOLIOS} draws, same size as Signal_top20)", random_table, 1)
    plot_random(draws)

    # 5. Noise checks
    noise = noise_table(signals)
    show("Noise checks (Welch t-test of top20 vs the rest)", noise, 3)

    # 6. Sector concentration
    sector_rows = sector_table(signals)
    biggest = sector_rows.sort_values("Over-representation (pts)", ascending=False).groupby("Signal_Year").head(3)
    show("Most over-represented sectors in Signal_top20", biggest.sort_values(["Signal_Year", "Over-representation (pts)"],
                                                                              ascending=[True, False]), 1)
    biggest_share = sector_rows.groupby("Signal_Year")["Top20 share %"].max()
    print("\nLargest single-sector share of Signal_top20 by year (%):", biggest_share.round(1).to_dict())

    # 7. Best and worst picks
    picks = best_and_worst(stock_returns)
    show("Best and worst 10 picks", picks[["Group", "Signal_Year", "Company", "Period_Return"]].assign(
        Period_Return=lambda t: t["Period_Return"] * 100), 1)

    print_verdict(random_table, noise, sector_rows)


def print_verdict(random_table, noise, sector_rows):
    main_rows = random_table[random_table["Horizon"].isin(["12m", "3m"])]
    beats = int((noise["p-value"] < 0.05).sum())
    trimmed = ", ".join(f"{v:.1f}%" for v in noise[f"Avg without best {TRIM_BEST_STOCKS} %"])
    full = ", ".join(f"{v:.1f}%" for v in noise["Top20 avg %"])
    fin_2024 = sector_rows[(sector_rows["Signal_Year"] == 2024) & (sector_rows["Sector"] == "Financial Services")][
        "Top20 share %"].iloc[0]
    print(f"""
VERDICT (read with care)
- Only two complete 12-month periods exist (2024 and 2025 signals). The 2026 portfolio is incomplete.
- Survivorship bias: the stocks are today's Nifty 500, so failed or removed companies are missing. That
  flatters every stock strategy.
- The market was mostly mixed over this window, and one market phase says little about other phases.
- Noise checks: Signal_top20 differs from the rest at the 5% level in {beats} of {len(noise)} years.
  Without its best {TRIM_BEST_STOCKS} stocks the average return falls to {trimmed} (from {full}) for the signal years
  shown, and the median is far below the average in 2024. A few big winners drive the result.
- Random portfolios: percentiles of Signal_top20 are {', '.join(f'{p:.0f}' for p in random_table['Percentile of top20'])}
  for the rows above (50 would mean no better than luck). A high percentile in one or two periods is
  not enough evidence by itself.
- Sector tilt: Signal_top20 leans on Financial Services in 2024 ({fin_2024:.0f}% of picks) and on Oil & Gas and
  Metals in later years, so part of the result may be a sector bet and not stock picking.
- The edge is NOT shown to be real. A genuine backtest needs 10 or more years of as-published accounts
  (not restated ones) and historical index membership, so delisted companies are included.
- The risk-free rate of {RISK_FREE_RATE:.0%} and the {TRANSACTION_COST:.1%} cost are assumptions.""")


if __name__ == "__main__":
    main()
