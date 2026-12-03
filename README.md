# Fair P/E Valuation of Indian Listed Stocks

I estimate a fair P/E ratio for Nifty 500 companies from their fundamentals (profitability, growth, debt, size and sector), compare it with the P/E the market actually pays, and backtest buying the stocks that look cheapest against the Nifty 50. The pipeline works from download to backtest, but the data is thin: the result is a prototype, and the edge is not shown to be real.

## The question

If a company trades at a lower P/E than similar companies with similar fundamentals, does buying it beat the market? I define the valuation gap as (fair P/E - market P/E) / market P/E, so a positive gap means the stock looks cheap.

## Data

- **NSE Nifty 500 list** (niftyindices.com): the 501 companies and their sectors. Used as the stock universe.
- **Yahoo Finance, through yfinance**:
  - daily prices from 2015 (stocks and the Nifty 50 index, `^NSEI`), used for the market P/E and for all returns;
  - annual income statements and balance sheets, used for EPS and the fundamental features;
  - share count history, used to keep EPS on the same footing as split-adjusted prices.

Yahoo only gives four fiscal years of accounts (FY2023 to FY2026), which limits everything below. Raw files are saved in `data/raw/` and never edited.

## Method

1. **Cleaning.** I remove REITs and InvITs, failed downloads, recently listed companies with fewer than two priced years, and fiscal years that do not end in March. Rows with a missing, negative, below 1 or above 150 P/E are dropped.
2. **EPS and P/E.** EPS is net income divided by shares, with the share count adjusted for later splits and bonus issues. The signal date is the fiscal year end plus 90 days (moved to the next trading day), which is when I assume the results are public. P/E is the price on the signal date divided by EPS. I compared my P/E with Yahoo's trailing P/E as a check.
3. **Features.** ROE, ROCE, net and operating margin, sales, profit and EPS growth, debt to equity, interest coverage, asset turnover, size, a financial-company flag and sector dummies. They use accounts only, never the price. Gaps are filled with the sector median of the same signal year, and extremes are clipped at the 1st and 99th percentile of that year.
4. **Models.** Linear Regression and Random Forest, compared with a baseline that always predicts the average training P/E. The Random Forest had the lowest error on both test years, about 17 to 20% below the baseline, with a test R2 of about 0.3. So most of the P/E differences between companies are not explained by these features.
5. **Walk-forward training.** Models are trained on earlier years only and tested on the next year (train 2024, test 2025; train 2024 and 2025, test 2026). The 2024 scores come from 5-fold cross-fitting, so no company is scored by a model that saw it. Time-series data is never split randomly.
6. **Signals.** `Signal_top20` buys the 20% of stocks with the largest valuation gap in each signal year (the main rule). `Signal_lowPE20` buys the 20% with the lowest market P/E. `Signal_30` buys every stock with a gap above 30%. Gaps are ranked within a year because the whole market's P/E level moves from year to year.
7. **Backtest.** Each year's portfolio is equal weighted and bought at the first Close after the signal date, then held until the next year's purchase date (no daily rebalancing). The periods are chained into one curve starting at 100, valued daily. A missing price is carried forward. I also run it with a 0.5% round-trip cost on the whole portfolio at each rebalance.

## How to run

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/download_data.py       # about an hour, resumes if interrupted
python src/clean_data.py
python src/fair_pe_model.py
python src/backtest.py signals    # forward returns and buy signals
python src/backtest.py            # portfolio simulation
python src/metrics.py             # performance and robustness checks
```

Settings (dates, lags, costs, risk-free rate, random seeds) are in `src/config.py`. The Random Forest runs on several threads, so re-running it can change the last digits of the fair P/E (differences around 1e-14); the signals and all portfolio results stay the same.

## Results

All returns are price returns without dividends, for the stocks and for the Nifty 50. The daily curve covers only about 2.4 years (1 July 2024 to 2 December 2026).

### Performance

| Strategy | Costs | Total return | CAGR | Volatility | Sharpe (6%) | Sharpe (0%) | Max drawdown |
|---|---|---|---|---|---|---|---|
| Signal_top20 | none | 17.9% | 7.0% | 19.4% | 0.14 | 0.45 | -23.1% |
| Signal_top20 | 0.5% | 16.1% | 6.4% | 19.4% | 0.11 | 0.42 | -23.1% |
| Signal_lowPE20 | none | 12.7% | 5.1% | 18.7% | 0.04 | 0.36 | -23.0% |
| Signal_lowPE20 | 0.5% | 11.0% | 4.4% | 18.7% | 0.01 | 0.33 | -23.0% |
| Signal_30 | none | 15.0% | 6.0% | 18.0% | 0.08 | 0.42 | -22.1% |
| Signal_30 | 0.5% | 13.3% | 5.3% | 18.0% | 0.05 | 0.38 | -22.1% |
| All stocks | none | 15.1% | 6.0% | 17.4% | 0.08 | 0.43 | -22.2% |
| All stocks | 0.5% | 13.4% | 5.3% | 17.4% | 0.05 | 0.39 | -22.2% |
| Nifty 50 | none | 6.4% | 2.6% | 13.4% | -0.19 | 0.26 | -15.8% |
| Nifty 50 | 0.5% | 5.9% | 2.4% | 13.4% | -0.20 | 0.25 | -15.8% |

By period (no costs), Signal_top20 returned 13.0% (July 2024 to July 2025), 8.3% (July 2025 to June 2026) and -3.7% (June to December 2026, incomplete). The Nifty 50 returned 5.9%, -6.6% and 7.6%. Only about half of the Signal_top20 stocks went up in each period.

![Equity curves](plots/equity_curves.png)
![Drawdown](plots/drawdown_top20_vs_nifty.png)

### Threshold robustness

Average return of the stocks picked, per signal year (12-month return; 3-month for 2026 because it is too recent).

| Signal | 2024 | 2025 | 2026 (3m) |
|---|---|---|---|
| Gap above 10% | 9.1% | 7.4% | -2.6% |
| Gap above 20% | 9.3% | 7.2% | -2.8% |
| Gap above 30% | 10.0% | 6.5% | -2.7% |
| Gap above 40% | 10.3% | 7.4% | -3.3% |
| Gap above 50% | 10.9% | 6.2% | -3.0% |
| Top 20% (Signal_top20) | 12.8% | 8.2% | -4.7% |
| All stocks | 7.1% | 7.3% | -2.0% |

Only 2024 shows a tidy pattern where a larger gap means a higher return. 2025 and 2026 do not.

![Threshold robustness](plots/threshold_robustness.png)

### Random-portfolio check

For each signal year and horizon I drew 1,000 random portfolios of the same size as Signal_top20 and found where the Signal_top20 average falls among them (50 means no better than luck). The random portfolios average out to the all-stock average, as they should.

| Signal year | 3 months | 6 months | 12 months |
|---|---|---|---|
| 2024 | 96 | 55 | 94 |
| 2025 | 69 | 87 | 60 |
| 2026 | 4 | not available | not available |

![Random portfolios](plots/random_portfolios.png)

### Noise checks

Welch t-test of Signal_top20 returns against the other stocks in the same year.

| Signal year | Top20 average | Rest average | p-value | Top20 without its best 5 | Top20 median |
|---|---|---|---|---|---|
| 2024 (12m) | 12.8% | 5.7% | 0.13 | 6.1% | 1.5% |
| 2025 (12m) | 8.2% | 7.1% | 0.83 | 2.0% | 5.9% |
| 2026 (3m) | -4.7% | -1.4% | 0.06 | -6.9% | -6.8% |

No year is significant at the 5% level. Without the five best picks the average falls sharply, so a few big winners drive it.

### Sector concentration

Share of Signal_top20 picks against the share of all stocks, for the most over-represented sectors.

| Signal year | Sector | Top20 | All stocks |
|---|---|---|---|
| 2024 | Financial Services | 39.2% | 22.5% |
| 2024 | Oil, Gas and Consumable Fuels | 12.2% | 4.1% |
| 2025 | Oil, Gas and Consumable Fuels | 12.2% | 3.7% |
| 2025 | Metals and Mining | 9.8% | 3.9% |
| 2026 | Oil, Gas and Consumable Fuels | 11.9% | 3.8% |
| 2026 | Metals and Mining | 8.3% | 3.8% |

The picks lean on a few sectors, so part of the result may be a sector bet and not stock selection. The best and worst picks are in `results/best_worst_picks.csv`.

![Best and worst picks](plots/best_worst_picks.png)

### Honest summary

Signal_top20 ended ahead of the Nifty 50 and slightly ahead of buying every stock, but the checks do not support calling this an edge. It was clearly better than random only in 2024, it was behind in the latest period, no difference is statistically significant, and the average depends on a handful of winners. The edge is not shown to be real.

## Limitations

- **Only two completed 12-month periods.** The third period is incomplete (about five months), so its result says very little.
- **Survivorship bias.** The universe is today's Nifty 500. Companies that were delisted, merged or dropped from the index are missing, which flatters every stock strategy against the Nifty 50.
- **Restated accounts.** Yahoo shows accounts as later corrected, not as first published, which is a small look-ahead risk. The 90-day publication lag is an assumption.
- **Price returns only.** No dividends are included, for the stocks and the Nifty alike.
- **Assumptions.** The 0.5% round-trip cost and the 6% risk-free rate are rough guesses, and the Sharpe ratios from 2.4 years of data are very noisy.
- **Thin training data.** The model learns from one or two years of about 400 companies in one market phase, and its test R2 is only about 0.3. Most stocks look cheap, so the gap is useful only for ranking within a year.
- **One mostly mixed market.** One market phase says little about others.

## What I would do next with better data

I would use 10 or more years of as-published annual accounts (for example from screener.in exports or a database such as CMIE Prowess) and the historical Nifty 500 membership, so that delisted and removed companies are included. That would allow many more walk-forward test years across several market cycles, dividends in the returns, and a proper significance test of the strategy.

## Project structure

```
data/raw/          original downloaded data (never edited)
data/processed/    cleaned panel
src/
  config.py          all settings
  download_data.py   download the list, prices and accounts
  clean_data.py      clean the data and build features
  fair_pe_model.py   fair P/E model and valuation gaps
  backtest.py        signals and portfolio simulation
  metrics.py         performance and robustness checks
results/           tables and model outputs
plots/             charts
```
