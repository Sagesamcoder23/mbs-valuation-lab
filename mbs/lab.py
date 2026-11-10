"""Interactive analytics: multi-window z/percentile tables, a spread-shock model, the scenario lab and
entry-date position P&L. Built on mbs.analytics (same conventions).

Honest limits (also shown in the app):
- The spread model is a LEVELS regression of the spread on MOVE, the 10Y yield and the 10Y-2Y slope. It
  describes how the spread has co-moved with those drivers; it is not a causal forecast.
- The spread-to-price link is an ASSUMPTION (spread duration = multiplier x effective duration, times a
  pass-through). Weekly ETF returns in the data did not show a statistically usable spread sensitivity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analytics import (TENOR_LABELS, YCOLS, Settings, interp_shock, pctl_rank, price_effect)

WINDOWS = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504, "3Y": 756, "5Y": 1260, "All": None}


# ------------------------------------------------------------ z / percentile tables
def _signal(z: float, p: float, s: Settings) -> str:
    if z >= s.z_threshold and p >= s.pctl_threshold:
        return "CHEAP"
    if z <= -s.z_threshold and p <= 1 - s.pctl_threshold:
        return "RICH"
    return "NEUTRAL"


def zp_table(series: pd.Series, s: Settings, windows=WINDOWS) -> pd.DataFrame:
    """Current value vs each lookback window: average, std dev, z-score, percentile, min/max, signal."""
    ser = series.dropna()
    cur = float(ser.iloc[-1])
    rows = []
    for name, n in windows.items():
        w = ser if n is None else ser.iloc[-n:]
        if len(w) < 30 or (n is not None and len(ser) < n * 0.9):
            continue
        sd = float(w.std(ddof=1))
        z = 0.0 if sd == 0 else (cur - float(w.mean())) / sd
        p = pctl_rank(w, cur)
        rows.append(dict(Window=name, Obs=len(w), Average=float(w.mean()), StdDev=sd, Min=float(w.min()),
                         Max=float(w.max()), Current=cur, Z=z, Percentile=p, Signal=_signal(z, p, s)))
    return pd.DataFrame(rows).set_index("Window")


def rolling_z(series: pd.Series, window: int) -> pd.DataFrame:
    ser = series.dropna()
    r = ser.rolling(window)
    z = (ser - r.mean()) / r.std(ddof=1)
    p = ser.rolling(window).apply(lambda a: (a[:-1] < a[-1]).sum() / (len(a) - 1) if len(a) > 1 else np.nan, raw=True)
    return pd.DataFrame({"value": ser, "z": z, "pctl": p}).dropna()


# ------------------------------------------------------------ spread model
def _drivers(m: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({"y": m["spread"], "move": m["move"], "lvl": m["UST10"] * 100.0,
                      "slope": (m["UST10"] - m["UST2"]) * 100.0})
    return d.dropna()


def spread_model(m: pd.DataFrame, window: int = 756) -> dict:
    """OLS of spread (bps) on [MOVE, 10Y level (bp), 10Y-2Y slope (bp)] over the last `window` days."""
    d = _drivers(m).iloc[-window:]
    X = np.column_stack([np.ones(len(d)), d["move"], d["lvl"], d["slope"]])
    y = d["y"].values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    k = X.shape[1]
    dof = len(y) - k
    sig2 = e @ e / dof
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * sig2)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    names = ["const", "MOVE (bps per pt)", "10Y level (bps per bp)", "10Y-2Y slope (bps per bp)"]
    cur = d.iloc[-1]
    fitted = float(beta @ np.array([1, cur["move"], cur["lvl"], cur["slope"]]))
    return dict(beta=dict(zip(names, beta)), se=dict(zip(names, se)), r2=float(r2),
                resid_sd=float(np.sqrt(sig2)), n=len(d), current=cur, fitted=fitted,
                residual=float(cur["y"] - fitted), start=d.index[0], end=d.index[-1],
                coef=dict(move=beta[1], lvl=beta[2], slope=beta[3]))


def predict_dspread(model: dict, d10_bp: float, dslope_bp: float, dmove: float, manual_bp: float = 0.0) -> dict:
    c = model["coef"]
    rate_part = c["lvl"] * d10_bp + c["slope"] * dslope_bp
    vol_part = c["move"] * dmove
    return dict(vol=vol_part, rates=rate_part, manual=manual_bp, total=vol_part + rate_part + manual_bp,
                band=model["resid_sd"])


# ------------------------------------------------------------ curve shocks
def curve_shock(p: dict, k_level: float, k_slope: float, k_curv: float) -> np.ndarray:
    """bp shock at each tenor from PCA factor shocks expressed in horizon std devs."""
    return sum(k * p["horizon_vol"][i] * p["loadings"][:, i] for i, k in enumerate((k_level, k_slope, k_curv)))


# ------------------------------------------------------------ price decomposition
def decompose(params: pd.DataFrame, shock_bp: np.ndarray, dspread_bp: float, *, conv_override: float | None,
              rally_mult: float, spread_dur_mult: float, passthrough: float, include_carry: bool = True,
              tickers=None) -> pd.DataFrame:
    """Per-ETF price change split into rate, convexity, spread and carry. Fractions of price."""
    rows = {}
    for t in (tickers or params.index):
        r = params.loc[t]
        eff = interp_shock(shock_bp, r.duration)
        dy = eff / 10000.0
        cvx = r.cvx if conv_override is None or t == "IEF" else conv_override * 100.0
        rally = cvx * rally_mult if t != "IEF" else 0.0
        c = rally if dy < 0 else cvx
        rate = -r.duration * dy
        conv = 0.5 * c * dy ** 2
        spread = 0.0 if t == "IEF" else -spread_dur_mult * r.duration * (dspread_bp * passthrough) / 10000.0
        carry = float(r.carry) if include_carry else 0.0
        rows[t] = dict(eff_shock_bp=eff, rate=rate + 0.0, convexity=conv, spread=spread + 0.0, carry=carry,
                       total=rate + conv + spread + carry + 0.0)
    return pd.DataFrame(rows).T


# ------------------------------------------------------------ positions
def position(etf: pd.DataFrame, ticker: str, entry: pd.Timestamp, notional: float, m: pd.DataFrame,
             s: Settings, params: pd.DataFrame) -> dict:
    """Actual P&L from `entry` (first trading day on/after) to the last price. Prices are adjusted closes,
    so returns include distributions. Conditions at entry use only data available on that date."""
    px = etf.sort_values("Date").set_index("Date")[ticker].dropna()
    px = px.loc[px.index >= pd.Timestamp(entry)]
    if len(px) < 2:
        raise ValueError("entry date is on/after the last available price")
    e_date, e_px, last = px.index[0], float(px.iloc[0]), float(px.iloc[-1])
    value = notional * px / e_px
    dd = value / value.cummax() - 1.0
    ret = last / e_px - 1.0
    yrs = (px.index[-1] - e_date).days / 365.25
    out = dict(entry_date=e_date, last_date=px.index[-1], entry_px=e_px, last_px=last, ret=ret,
               pnl=notional * ret, ann=(1 + ret) ** (1 / yrs) - 1 if yrs >= 1 else None, years=yrs,
               max_dd=float(dd.min()), value=value, drawdown=dd)
    # point-in-time valuation at entry (no look-ahead)
    sp = m["spread"].dropna()
    sp_e = sp.loc[:e_date]
    if len(sp_e) > 60:
        w = sp_e.iloc[-s.lookback:]
        sd = float(w.std(ddof=1))
        z = 0.0 if sd == 0 else (float(sp_e.iloc[-1]) - float(w.mean())) / sd
        out["entry_conditions"] = dict(spread=float(sp_e.iloc[-1]), z=z, pctl=pctl_rank(w, float(sp_e.iloc[-1])),
                                       window_obs=len(w))
    else:
        out["entry_conditions"] = None
    # rate attribution: duration x change in the curve at the fund's duration (constant-duration approx.)
    if ticker in params.index:
        d = params.loc[ticker, "duration"]
        y0 = m[YCOLS].loc[:e_date].iloc[-1].values * 100.0
        y1 = m[YCOLS].iloc[-1].values * 100.0
        dy = interp_shock(y1 - y0, d) / 10000.0
        rate_only = float(price_effect(dy * 10000.0, d, params.loc[ticker, "cvx"], params.loc[ticker, "cvx_rally"]))
        out["attrib"] = dict(eff_yield_change_bp=dy * 10000.0, rate_effect=rate_only, residual=ret - rate_only)
    return out


def position_grid(pos: dict, params: pd.DataFrame, ticker: str, shocks, notional: float, s: Settings,
                  dspread_bp: float = 0.0, spread_dur_mult: float = 1.0, passthrough: float = 1.0,
                  conv_override=None) -> pd.DataFrame:
    """Value of the position today after an instantaneous parallel shock (plus optional spread move)."""
    rows = []
    for sh in shocks:
        d = decompose(params, np.full(6, float(sh)), dspread_bp, conv_override=conv_override,
                      rally_mult=s.convexity_multiplier, spread_dur_mult=spread_dur_mult,
                      passthrough=passthrough, include_carry=False, tickers=[ticker]).loc[ticker]
        value_now = notional * pos["last_px"] / pos["entry_px"] * (1 + d["total"])
        rows.append(dict(shock_bp=sh, price_change=d["total"], value=value_now,
                         pnl_vs_cost=value_now - notional,
                         ret_vs_cost=value_now / notional - 1))
    return pd.DataFrame(rows).set_index("shock_bp")


# ------------------------------------------------------------ library stats from prices
def library_stats(etf: pd.DataFrame, m: pd.DataFrame, tickers, days: int = 252, min_obs: int = 120) -> pd.DataFrame:
    """Price-based stats for every ticker with enough history. Rate beta = slope of daily returns on the
    negative change in the 10Y yield (per 1.00 = 100 bp), i.e. an empirical 10Y-yield duration; it is NOT the
    fund's effective duration and is low-R2 for credit-heavy funds."""
    px = etf.sort_values("Date").set_index("Date")
    ret = px.pct_change(fill_method=None)
    d10 = (-m["UST10"].diff() / 100.0).reindex(px.index)
    mbb = ret["MBB"] if "MBB" in ret else None
    rows = {}
    for t in tickers:
        if t not in px:
            continue
        p = px[t].dropna()
        if len(p) < min_obs:
            continue
        r = ret[t].dropna().iloc[-days:]
        w = p.iloc[-days:]
        dd = (w / w.cummax() - 1.0).min()
        row = dict(obs=len(p), first=p.index[0], last_price=float(p.iloc[-1]),
                   ret_3m=float(p.iloc[-1] / p.iloc[-64] - 1) if len(p) > 64 else np.nan,
                   ret_1y=float(p.iloc[-1] / p.iloc[-1 - days] - 1) if len(p) > days else np.nan,
                   vol_1y=float(r.std(ddof=1) * np.sqrt(252)), max_dd_1y=float(dd))
        n3 = 3 * days
        row["ret_3y_ann"] = float((p.iloc[-1] / p.iloc[-1 - n3]) ** (1 / 3) - 1) if len(p) > n3 else np.nan
        row["sharpe_like"] = row["ret_1y"] / row["vol_1y"] if row["vol_1y"] else np.nan
        j = pd.concat([ret[t], d10], axis=1, keys=["r", "x"]).dropna().iloc[-days:]
        if len(j) > 60 and j["x"].std() > 0:
            b = np.polyfit(j["x"], j["r"], 1)[0]
            row["rate_beta"] = float(b)
            row["rate_r2"] = float(j["r"].corr(j["x"]) ** 2)
        if mbb is not None and t != "MBB":
            jj = pd.concat([ret[t], mbb], axis=1).dropna().iloc[-days:]
            row["corr_mbb"] = float(jj.iloc[:, 0].corr(jj.iloc[:, 1])) if len(jj) > 60 else np.nan
        rows[t] = row
    return pd.DataFrame(rows).T
