# MBS Valuation Model

Streamlit app for the SMIF Fixed Income ETF pitch. It answers: is agency MBS cheap or rich versus its own history, how does it
behave under rate and curve-shape shocks (including negative convexity), and which passive ETF is the best way to own it under the
fund's liquidity and cost rules.

Tabs: **Summary** · **Valuation** (z-score, percentile, MOVE-adjusted spread, MBS vs IG) · **PCA** (level / slope / curvature of the
Treasury curve) · **Scenarios** (parallel shocks with duration and convexity; PCA curve-shape shocks) · **ETF screen** (MBB, VMBS,
SPMB, GNMA) · **Method & limits**.

It is the Python version of `MBS_Valuation_Model.xlsx`; the tests assert that both give the same numbers.

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

The app tries live FRED + Yahoo Finance data first and falls back to the CSV snapshot in `data/` if the download fails
(a banner at the top says which one you are looking at).

## Put it on the web (Streamlit Community Cloud, free)

1. Create a new GitHub repository and push this folder to it.
2. Go to <https://share.streamlit.io>, sign in with GitHub, choose **Create app**.
3. Pick the repository, branch `main`, main file `app.py`, then **Deploy**. You get a public `*.streamlit.app` link.

GitHub Pages cannot host this app: Pages only serves static files, and this app runs Python and downloads data on the server.

## Data

| Source | Series |
|---|---|
| FRED (no key needed) | Treasury yields 2/3/5/7/10/30Y, 30-yr mortgage rate (weekly), ICE BofA IG OAS |
| Yahoo Finance | MOVE index, adjusted closes for MBB, VMBS, SPMB, GNMA, LQD, IEF |
| Bloomberg (optional) | MBS index OAS: upload a CSV with columns `Date, OAS` (bps) in the sidebar and choose **OAS** |
| Fund pages (typed in `mbs/funds.py`) | expense, AUM, volume, bid/ask, duration, convexity, OAS, yield, with sources and as-of dates |

`python scripts/fetch_data.py` refreshes the snapshot. `.github/workflows/refresh-data.yml` does it weekly (untested until it
first runs in your repo: trigger it once from the Actions tab).

## Limits

- The default spread is **mortgage rate minus 10-year Treasury**, a proxy. It includes lender margin, so its level is not comparable to
  an index OAS; every comparison is against the series' own history.
- Vendor convexity is **assumed** to be quoted per 100 (Bloomberg convention). VMBS and SPMB do not publish convexity and are set
  equal to MBB. The "convexity multiplier when rates fall" (default 3x) is an assumption, not a measurement.
- Fund-page inputs are typed by hand with different as-of dates. VMBS and SPMB liquidity inputs are weak (flagged `LOW`); verify on
  Bloomberg before the pitch.
- IG OAS history on FRED is about 3 years.
- Not investment advice.

## Tests

```bash
pytest -q
```

`tests/test_analytics.py` checks the numbers against the Excel model, using a frozen copy of the data in `tests/fixtures/` so weekly data refreshes never break it (z-score, percentiles, regression, PCA eigenvalues, scenario
price effects, ETF statistics, screen). `tests/test_app.py` renders every tab headlessly, including the live-download-failure path.

## What's in the app

| Tab | What it does |
|---|---|
| Dashboard | Z-score / percentile tables across 3M-All windows (colour shaded), percentile and z bars, spread history with bands, rolling z, histogram, spread vs MOVE, spread model, PCA |
| Scenario lab | Sliders for level / slope / curvature (std devs of the horizon move), MOVE, spread add-on, convexity override, rally multiplier, spread duration and pass-through. Curve, price attribution, asymmetry, rate x spread heatmap, PCA scenarios all redraw live |
| Position P&L | Pick a fund and buy date: P&L, drawdown, rate attribution, spread z/percentile at entry (no look-ahead), forward scenarios |
| Rates context | Curve evolution (compare dates or scrub/play through time), 2s10s / 5s30s / 2-5-10 butterfly with z-scores, real yields and breakevens, MOVE vs slope, AGG vs 10Y, economic profile, Fed balance sheet, GARCH(1,1) and rolling vol by tenor, Fed balance sheet correlations (full / QE / QT) |
| Fund analytics | Sharpe, info ratio, tracking error, beta, alpha, drawdown, win rate, skew, kurtosis vs a benchmark; cumulative and calendar-year returns; AGG sector weights; net carry and carry per unit of risk; duration vs volatility regression |
| ETF library | 39 securitized ETFs (agency MBS, CMBS, ABS, CLO) with editable inputs and price-based stats |
| Data & Bloomberg | Upload and map Bloomberg columns, upload ETF prices, edit fund inputs |

## Data refresh

`python scripts/fetch_data.py` writes `data/mbs_data.csv`, `data/etf_prices.csv` (every library ticker Yahoo knows) and
`data/rates_extra.csv` (real yields, breakevens, Fed funds, CPI, unemployment, GDPNow, Fed balance sheet, M2, HY OAS, VIX, 3M/1Y/20Y yields).
Live mode on Streamlit Cloud downloads the same series automatically. Rates-context charts that need the extra series show a note until
they are loaded.
