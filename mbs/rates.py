"""Rates-context and fund-analytics calculations (curve evolution, butterflies, GARCH, Fed balance sheet
correlations, performance metrics vs a benchmark, calendar returns, carry ratios). Pure functions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# tenor columns in preference order -> label and maturity in years
CURVE_COLS = {"UST3M": ("3M", 0.25), "UST1": ("1Y", 1), "UST2": ("2Y", 2), "UST3": ("3Y", 3), "UST5": ("5Y", 5),
              "UST7": ("7Y", 7), "UST10": ("10Y", 10), "UST20": ("20Y", 20), "UST30": ("30Y", 30)}

# QE / QT windows used for the Fed balance-sheet correlations. These are OUR assumption (editable in the UI).
QE_DEFAULT = [("2010-11-03", "2014-10-29"), ("2020-03-15", "2022-03-16")]
QT_DEFAULT = [("2017-10-01", "2019-07-31"), ("2022-06-01", "2025-11-30")]


def merge_curve(macro: pd.DataFrame, extra: pd.DataFrame | None) -> pd.DataFrame:
    """Daily curve frame (percent) indexed by date, with whichever tenors are available."""
    m = macro.copy()
    m["Date"] = pd.to_datetime(m["Date"])
    m = m.set_index("Date")
    cols = {c: m[c] for c in CURVE_COLS if c in m}
    if extra is not None:
        e = extra.copy()
        e["Date"] = pd.to_datetime(e["Date"])
        e = e.set_index("Date")
        for c in CURVE_COLS:
            if c in e and c not in cols:
                cols[c] = e[c]
    df = pd.DataFrame(cols).sort_index().dropna(how="all")
    return df[[c for c in CURVE_COLS if c in df]]


def curve_on(curve: pd.DataFrame, date) -> pd.Series:
    """Curve on the last available date on/before `date`."""
    sub = curve.loc[:pd.Timestamp(date)].dropna(how="all")
    return sub.iloc[-1].dropna()


def spreads(curve: pd.DataFrame) -> pd.DataFrame:
    """2s10s, 5s30s and the 2-5-10 butterfly (2*5Y - 2Y - 10Y), in bps. 5s30s needs the 30Y column."""
    out = pd.DataFrame(index=curve.index)
    out["2s10s"] = (curve["UST10"] - curve["UST2"]) * 100
    out["5s30s"] = (curve["UST30"] - curve["UST5"]) * 100
    out["2s5s10s fly"] = (2 * curve["UST5"] - curve["UST2"] - curve["UST10"]) * 100
    if "UST3M" in curve:
        out["10Y-3M"] = (curve["UST10"] - curve["UST3M"]) * 100
    return out.dropna(how="all")


# ------------------------------------------------------------ GARCH(1,1)
def garch11(r: np.ndarray) -> dict:
    """Gaussian quasi-ML GARCH(1,1) with zero mean on a series of changes (bps). Returns params and the
    conditional-vol path. Pure numpy/scipy so there is no extra dependency."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    v0 = r.var()

    def path(p):
        w, a, b = p
        h = np.empty(len(r))
        h[0] = v0
        for t in range(1, len(r)):
            h[t] = w + a * r[t - 1] ** 2 + b * h[t - 1]
        return h

    def nll(p):
        w, a, b = p
        if w <= 0 or a < 0 or b < 0 or a + b >= 0.9999:
            return 1e12
        h = path(p)
        if np.any(h <= 0):
            return 1e12
        return 0.5 * np.sum(np.log(h) + r ** 2 / h)

    best = None
    for a0, b0 in ((0.05, 0.90), (0.10, 0.80), (0.03, 0.95)):
        x0 = [v0 * (1 - a0 - b0), a0, b0]
        res = minimize(nll, x0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000))
        if best is None or res.fun < best.fun:
            best = res
    w, a, b = best.x
    h = path(best.x)
    return dict(omega=w, alpha=a, beta=b, persistence=a + b, cond_var=h, loglik=-best.fun)


def garch_by_tenor(curve: pd.DataFrame, tenors=("UST3M", "UST2", "UST5", "UST10", "UST30"), days_per_year: int = 252) -> dict:
    """Current GARCH(1,1) vol (bp/yr) by tenor with percentile versus its own history and the all-time mean."""
    rows, paths = {}, {}
    for c in tenors:
        if c not in curve:
            continue
        s = (curve[c].diff() * 100).dropna()
        if len(s) < 500:
            continue
        g = garch11(s.values)
        vol = pd.Series(np.sqrt(g["cond_var"] * days_per_year), index=s.index)
        paths[CURVE_COLS[c][0]] = vol
        rows[CURVE_COLS[c][0]] = dict(current=float(vol.iloc[-1]), percentile=float((vol < vol.iloc[-1]).mean()),
                                      mean=float(vol.mean()), alpha=g["alpha"], beta=g["beta"], persistence=g["persistence"])
    return dict(table=pd.DataFrame(rows).T, paths=pd.DataFrame(paths))


def rolling_vol(curve: pd.DataFrame, window: int = 63, tenors=("UST3M", "UST2", "UST5", "UST10", "UST30")) -> pd.DataFrame:
    out = {}
    for c in tenors:
        if c in curve:
            out[CURVE_COLS[c][0]] = (curve[c].diff() * 100).rolling(window).std() * np.sqrt(252)
    return pd.DataFrame(out).dropna(how="all")


# ------------------------------------------------------------ Fed balance sheet correlations
def fed_corr(daily: pd.DataFrame, walcl: pd.Series, qe=QE_DEFAULT, qt=QT_DEFAULT, how: str = "weekly") -> pd.DataFrame:
    """Correlation of first differences of each variable with first differences of the Fed balance sheet,
    for the full period, QE windows and QT windows. Weekly (Wednesday) sampling matches WALCL's frequency."""
    w = walcl.dropna()
    w.index = pd.to_datetime(w.index)
    d = daily.copy()
    d.index = pd.to_datetime(d.index)
    d = d.ffill()
    wk = d.reindex(w.index, method="ffill")
    wk["_bs"] = w
    diffs = wk.diff().dropna(how="any")

    def sel(windows):
        mask = pd.Series(False, index=diffs.index)
        for a, b in windows:
            mask |= (diffs.index >= pd.Timestamp(a)) & (diffs.index <= pd.Timestamp(b))
        return diffs[mask]

    out = {}
    for name, frame in (("Full period", diffs), ("QE periods", sel(qe)), ("QT periods", sel(qt))):
        out[name] = {c: (frame[c].corr(frame["_bs"]) if len(frame) > 20 else np.nan) for c in diffs.columns if c != "_bs"}
    res = pd.DataFrame(out)
    res.attrs["n"] = {"Full period": len(diffs), "QE periods": len(sel(qe)), "QT periods": len(sel(qt))}
    return res


# ------------------------------------------------------------ fund performance metrics
def perf_metrics(px: pd.DataFrame, bench: str, rf_annual: float = 0.0, window: int | None = None, days: int = 252) -> pd.DataFrame:
    """Annual return/vol, Sharpe, info ratio, active return, tracking error, beta, alpha, drawdown, win rate, skew, kurtosis.
    Prices are adjusted closes. Alpha is Jensen's alpha vs the benchmark (annualized)."""
    p = px.dropna(how="any")
    if window:
        p = p.iloc[-window:]
    r = p.pct_change().dropna()
    rf = rf_annual / days
    rb = r[bench]
    rows = {}
    for t in r.columns:
        x = r[t]
        yrs = len(x) / days
        ann = (p[t].iloc[-1] / p[t].iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else np.nan
        vol = x.std(ddof=1) * np.sqrt(days)
        dd = p[t] / p[t].cummax() - 1
        under = (dd < 0).astype(int)
        # longest run of days below a prior peak
        runs = under.groupby((under != under.shift()).cumsum()).cumsum()
        row = dict(annual_return=ann, annual_vol=vol, sharpe=(ann - rf_annual) / vol if vol else np.nan,
                   max_drawdown=dd.min(), max_dd_days=int(runs.max()), win_rate=float((x > 0).mean()),
                   skew=float(x.skew()), kurtosis=float(x.kurt() + 3))
        if t == bench:
            row.update(beta=1.0)
        else:
            act = x - rb
            te = act.std(ddof=1) * np.sqrt(days)
            cov = np.cov(x, rb, ddof=1)
            beta = cov[0, 1] / cov[1, 1]
            row.update(active_return=ann - ((p[bench].iloc[-1] / p[bench].iloc[0]) ** (1 / yrs) - 1), tracking_error=te,
                       info_ratio=(act.mean() * days) / te if te else np.nan, beta=beta,
                       alpha=(x.mean() - rf - beta * (rb.mean() - rf)) * days)
        rows[t] = row
    return pd.DataFrame(rows).T


def calendar_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Calendar-year total returns (partial first and last years are included and labelled by year)."""
    p = px.dropna(how="all").ffill()
    ye = p.groupby(p.index.year).last()
    prev = ye.shift(1)
    first = p.groupby(p.index.year).first()
    prev.iloc[0] = first.iloc[0]
    return ye / prev - 1


def carry_table(funds: pd.DataFrame, vol: pd.Series) -> pd.DataFrame:
    """Net carry = yield - expense (in %), and carry per unit of duration and per unit of volatility."""
    t = pd.DataFrame(index=funds.index)
    t["yield_pct"] = funds["yield_pct"]
    t["expense_pct"] = funds["expense"] * 100
    t["net_carry"] = t["yield_pct"] - t["expense_pct"]
    t["duration"] = funds["duration"]
    t["vol_pct"] = vol.reindex(t.index) * 100
    t["carry_per_dur"] = t["net_carry"] / t["duration"].where(t["duration"] >= 0.5)   # near-zero durations (floaters) make the ratio meaningless
    t["carry_per_vol"] = t["net_carry"] / t["vol_pct"]
    return t


def duration_vol_regression(duration: pd.Series, vol: pd.Series) -> dict | None:
    d = pd.concat([pd.to_numeric(duration, errors="coerce"), pd.to_numeric(vol, errors="coerce")], axis=1, keys=["x", "y"]).dropna()
    if len(d) < 4 or d["x"].std() == 0:
        return None
    slope, icpt = np.polyfit(d["x"], d["y"], 1)
    r2 = float(np.corrcoef(d["x"], d["y"])[0, 1] ** 2)
    return dict(slope=float(slope), intercept=float(icpt), r2=r2, n=len(d))
