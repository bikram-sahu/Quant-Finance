# Quant Research Notebooks

Quantitative research on Indian equities.

## Betting against beta on the Nifty 50

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://betting-against-beta-nifty.streamlit.app)

Tests the low-beta anomaly: do the least volatile Nifty 50 stocks deliver better risk-adjusted returns than the index?

**Method**
- At the start of each month from 2011 to 2020, take the stocks in the Nifty 50 on that date (point-in-time membership, so no survivorship bias).
- Estimate each stock's beta against the Nifty 50 over the previous 12 months of daily returns.
- Buy the 10 lowest-beta stocks in equal amounts at the start of the month and hold them to month end.
- Assumes zero transaction costs and execution at the closing price.

**Outputs:** cumulative returns against the Nifty 50 and an equal-weighted Nifty 50, plus CAGR, volatility, Sharpe ratio and maximum drawdown.

| File | Contents |
|---|---|
| `Betting-against-beta-strategy/Betting-against-beta.ipynb` | Full analysis with the derivation of beta |
| `Betting-against-beta-strategy/app.py` | Interactive Streamlit version: choose the number of stocks and the period |
| `nifty_constituents.csv` | Daily Nifty 50 membership matrix (1 = in the index), 2010–2020 |
| `nifty_constituents_prices.csv` | Daily closing prices of all historical constituents |
| `NIFTY 50_Data.csv` | Daily Nifty 50 index OHLC |

The data files sit both at the top level and inside the strategy folder, so the app runs from either location.

## Running it

```bash
pip install -r requirements.txt
streamlit run Betting-against-beta-strategy/app.py
```
