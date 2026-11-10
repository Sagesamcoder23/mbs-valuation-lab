"""Download fresh FRED + Yahoo data and overwrite the bundled snapshot CSVs.

    python scripts/fetch_data.py

Run locally, or let .github/workflows/refresh-data.yml do it weekly.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mbs.data import DATA_DIR, fetch_extra, fetch_live  # noqa: E402

macro, etf = fetch_live()
macro.to_csv(DATA_DIR / "mbs_data.csv", index=False)
etf.to_csv(DATA_DIR / "etf_prices.csv", index=False)
print(f"Wrote {len(macro)} macro rows (to {macro['Date'].max():%Y-%m-%d}) and {len(etf)} ETF rows.")

extra = fetch_extra()
extra.to_csv(DATA_DIR / "rates_extra.csv", index=False)
print(f"Wrote {len(extra)} rows of extra rates series ({', '.join(c for c in extra.columns if c != 'Date')}).")
