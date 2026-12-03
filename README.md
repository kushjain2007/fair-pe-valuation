# Fair P/E Valuation of Indian Listed Stocks

In this project I estimate a fair P/E ratio for Indian listed companies from their fundamentals, such as growth, profitability and risk. I then compare that fair P/E with the P/E the market actually gives each stock, to see which stocks look cheap and which look expensive. Finally, I backtest a simple strategy of buying the cheap stocks and compare its returns against the Nifty 50.

## Project structure

```
data/raw/          original downloaded data (never edited by hand)
data/processed/    cleaned data ready for modelling
src/
  download_data.py   download prices and fundamentals
  clean_data.py      clean and merge the raw data
  fair_pe_model.py   estimate the fair P/E for each stock
  backtest.py        test the buy-cheap strategy over time
  metrics.py         return, risk and performance measures
results/           tables and model outputs
plots/             charts
requirements.txt   Python packages used
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Results

