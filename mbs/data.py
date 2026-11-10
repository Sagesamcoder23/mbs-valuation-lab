"""Data loading: live FRED + Yahoo Finance, with a bundled CSV snapshot as fallback."""
from __future__ import annotations

import io
import pathlib
from dataclasses import dataclass

import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

START = "2010-01-01"
FRED_SERIES = {
    "UST2": "DGS2",
    "UST3": "DGS3",
    "UST5": "DGS5",
    "UST7": "DGS7",
    "UST10": "DGS10",
    "UST30": "DGS30",
    "Mortgage30": "MORTGAGE30US",  # weekly (Thursday)
    "IG_OAS": "BAMLC0A0CM",        # percent; converted to bps
}
# Extra FRED series for the Rates context tab (kept out of the core model so a failure never breaks it).
# value transforms applied in fetch_extra: none (all already in percent / index levels / $mm)
EXTRA_FRED = {
    "UST3M": "DGS3MO", "UST1": "DGS1", "UST20": "DGS20",
    "REAL5": "DFII5", "REAL10": "DFII10", "BE5": "T5YIE", "BE10": "T10YIE",
    "FEDFUNDS": "DFF", "CORECPI": "CPILFESL", "UNRATE": "UNRATE", "GDPNOW": "GDPNOW",
    "WALCL": "WALCL", "M2": "M2SL", "HY_OAS": "BAMLH0A0HYM2", "VIX": "VIXCLS",
}
MACRO_COLS = ["UST2", "UST3", "UST5", "UST7", "UST10", "UST30", "Mortgage30", "MBS_OAS", "IG_OAS", "MOVE"]
from .library import ALL_FUND_TICKERS  # noqa: E402
ETF_TICKERS = ALL_FUND_TICKERS


@dataclass
class Loaded:
    macro: pd.DataFrame   # Date + MACRO_COLS
    etf: pd.DataFrame     # Date + one column per ticker
    source: str           # "live" or "snapshot"
    note: str


def _fred_series(series_id: str, timeout: int = 20) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["Date", "value"]
    df["Date"] = pd.to_datetime(df["Date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # FRED uses "." on holidays
    return df.set_index("Date")["value"]


def fetch_live() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pull everything free. Raises on any network failure so the caller can fall back."""
    frames = {name: _fred_series(sid) for name, sid in FRED_SERIES.items()}
    macro = pd.DataFrame(frames)
    macro["IG_OAS"] = macro["IG_OAS"] * 100

    import yfinance as yf  # imported here so the snapshot path works without it

    move = yf.download("^MOVE", start=START, auto_adjust=False, progress=False)["Close"].squeeze()
    move.name = "MOVE"
    macro = macro.join(move, how="outer")
    macro["MBS_OAS"] = float("nan")  # Bloomberg only
    macro = macro.loc[START:].dropna(subset=["UST10"])
    macro.index.name = "Date"
    macro = macro[MACRO_COLS].reset_index()

    px = yf.download(ETF_TICKERS, start=START, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, how="all")   # tickers Yahoo does not know come back empty
    px.index.name = "Date"
    etf = px.reset_index()
    if len(macro) < 1000 or len(etf) < 1000:
        raise RuntimeError("live download returned too few rows")
    return macro, etf


def load_snapshot() -> Loaded:
    macro = pd.read_csv(DATA_DIR / "mbs_data.csv", parse_dates=["Date"])
    etf = pd.read_csv(DATA_DIR / "etf_prices.csv", parse_dates=["Date"])
    asof = macro["Date"].max().strftime("%b %d, %Y")
    return Loaded(macro, etf, "snapshot", f"Bundled snapshot, data through {asof}.")


def load(prefer_live: bool = True) -> Loaded:
    if prefer_live:
        try:
            macro, etf = fetch_live()
            asof = macro["Date"].max().strftime("%b %d, %Y")
            return Loaded(macro, etf, "live", f"Live FRED + Yahoo Finance, data through {asof}.")
        except Exception as exc:  # network blocked, rate limit, schema change
            snap = load_snapshot()
            snap.note += f" Live download failed ({type(exc).__name__}); showing the snapshot instead."
            return snap
    return load_snapshot()


def read_oas_upload(file) -> pd.Series:
    """Parse an uploaded CSV with columns Date, OAS (bps). Returns a Date-indexed series."""
    df = pd.read_csv(file)
    df.columns = [str(c).strip() for c in df.columns]
    date_col = next(c for c in df.columns if c.lower().startswith("date"))
    val_col = next(c for c in df.columns if c != date_col)
    df[date_col] = pd.to_datetime(df[date_col])
    s = pd.to_numeric(df[val_col], errors="coerce")
    s.index = df[date_col]
    return s.dropna().sort_index()


def fetch_extra() -> pd.DataFrame:
    """Pull the extra rates-context series. Series that fail are skipped, so partial data is fine."""
    out, failed = {}, []
    for name, sid in EXTRA_FRED.items():
        try:
            out[name] = _fred_series(sid)
        except Exception:
            failed.append(name)
    if not out:
        raise RuntimeError("no extra series could be downloaded")
    df = pd.DataFrame(out).loc[START:]
    df.index.name = "Date"
    df.attrs["failed"] = failed
    return df.reset_index()


def load_extra(prefer_live: bool = True) -> tuple[pd.DataFrame | None, str]:
    """Extra series for the Rates context tab: live download, else data/rates_extra.csv, else None."""
    if prefer_live:
        try:
            df = fetch_extra()
            return df, "live"
        except Exception:
            pass
    f = DATA_DIR / "rates_extra.csv"
    if f.exists():
        return pd.read_csv(f, parse_dates=["Date"]), "snapshot"
    return None, "missing"
