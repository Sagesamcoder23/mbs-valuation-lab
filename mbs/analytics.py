"""Model logic. Mirrors the Excel workbook formula-for-formula so the two can be cross-checked.

Conventions (identical to the workbook):
- std dev is the sample std dev (ddof=1); percentile rank = share of other observations below the value
  (Excel PERCENTRANK); covariance for the PCA is the population covariance (Excel COVAR).
- Vendor convexity is assumed to be quoted per 100, so model convexity = vendor x 100.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TENORS = np.array([2, 3, 5, 7, 10, 30], dtype=float)
TENOR_LABELS = ["2Y", "3Y", "5Y", "7Y", "10Y", "30Y"]
YCOLS = ["UST2", "UST3", "UST5", "UST7", "UST10", "UST30"]
DEFAULT_SHOCKS = [-200, -150, -100, -75, -50, -25, 0, 25, 50, 75, 100, 150, 200]


@dataclass
class Settings:
    spread_source: str = "PROXY"      # PROXY or OAS
    lookback: int = 756
    lookback_1m: int = 21
    z_threshold: float = 1.0
    pctl_threshold: float = 0.8
    horizon: int = 63
    pca_lookback: int = 756
    pca_k_a: float = 1.0
    pca_k_b: float = 2.0
    convexity_multiplier: float = 3.0
    days_per_year: int = 252
    min_aum_b: float = 1.0
    min_dollar_vol_mm: float = 25.0
    max_bid_ask: float = 0.0005
    max_expense: float = 0.001
    ief_duration: float = 6.85


# ---------------------------------------------------------------- series prep
def prepare(macro: pd.DataFrame, s: Settings, oas_override: pd.Series | None = None) -> pd.DataFrame:
    """Daily working frame indexed by date: spread (bps), IG OAS, MOVE and yields. Starts at the first
    30-yr mortgage reading, with the weekly mortgage rate forward-filled to daily."""
    m = macro.copy()
    m["Date"] = pd.to_datetime(m["Date"])
    m = m.sort_values("Date").set_index("Date")
    if oas_override is not None and len(oas_override):
        m["MBS_OAS"] = oas_override.reindex(m.index)
    first = m["Mortgage30"].first_valid_index()
    m = m.loc[first:].copy()
    m["mort"] = m["Mortgage30"].ffill()
    m["proxy"] = (m["mort"] - m["UST10"]) * 100.0
    oas = m["MBS_OAS"].ffill() if m["MBS_OAS"].notna().any() else pd.Series(np.nan, index=m.index)
    m["oas"] = oas
    use_oas = s.spread_source == "OAS" and m["oas"].notna().any()
    m["spread"] = m["oas"] if use_oas else m["proxy"]
    m["ig"] = m["IG_OAS"].ffill()
    m["move"] = m["MOVE"].ffill()
    m.attrs["using_oas"] = bool(use_oas)
    return m


def pctl_rank(arr: pd.Series, x: float) -> float:
    n = len(arr)
    return float((arr < x).sum() / (n - 1)) if n > 1 else float("nan")


def series_stats(series: pd.Series, lookback: int, s: Settings) -> dict:
    ser = series.dropna()
    w = ser.iloc[-lookback:]
    cur = float(ser.iloc[-1])
    avg, sd = float(w.mean()), float(w.std(ddof=1))
    z = 0.0 if sd == 0 else (cur - avg) / sd
    pw, pa = pctl_rank(w, cur), pctl_rank(ser, cur)
    chg = cur - float(ser.iloc[-1 - s.lookback_1m])
    if z >= s.z_threshold and pw >= s.pctl_threshold:
        sig = "CHEAP"
    elif z <= -s.z_threshold and pw <= 1 - s.pctl_threshold:
        sig = "RICH"
    else:
        sig = "NEUTRAL"
    mom = "steady" if abs(chg) < 0.5 * sd else ("widening" if chg > 0 else "tightening")
    return dict(current=cur, avg=avg, sd=sd, z=z, pctl_window=pw, pctl_all=pa, chg_1m=chg,
                signal=sig, momentum=mom, window_start=w.index[0], n_window=len(w))


def valuation(m: pd.DataFrame, s: Settings) -> dict:
    spread, ig, move = m["spread"].dropna(), m["ig"].dropna(), m["move"].dropna()
    out = {"spread": series_stats(spread, s.lookback, s)}
    n_ig = len(ig)
    lb_ig = min(s.lookback, n_ig)
    out["ig"] = series_stats(ig, lb_ig, s)
    out["spread_ig_window"] = series_stats(spread.loc[ig.index[0]:], lb_ig, s) if n_ig else None
    out["move"] = series_stats(move, s.lookback, s)

    # volatility adjustment: regress spread on MOVE over the lookback window
    both = pd.concat([spread, move], axis=1, keys=["y", "x"]).dropna().iloc[-s.lookback:]
    slope, intercept = np.polyfit(both["x"], both["y"], 1)
    resid = both["y"] - (intercept + slope * both["x"])
    r2 = float(np.corrcoef(both["x"], both["y"])[0, 1] ** 2)
    se = float(np.sqrt((resid ** 2).sum() / (len(both) - 2)))
    cur_move = float(move.iloc[-1])
    implied = float(intercept + slope * cur_move)
    cur_spread = float(spread.iloc[-1])
    cur_res = cur_spread - implied
    rs = float(resid.std(ddof=1))
    out["reg"] = dict(slope=float(slope), intercept=float(intercept), r2=r2, se=se, move=cur_move,
                      implied=implied, richness=cur_res, resid_z=(cur_res - float(resid.mean())) / rs,
                      resid_pctl=pctl_rank(resid, cur_res), resid_series=resid)
    zd = out["spread_ig_window"]["z"] - out["ig"]["z"] if out["spread_ig_window"] else float("nan")
    out["relative"] = dict(
        z_diff=zd,
        pctl_diff=(out["spread_ig_window"]["pctl_window"] - out["ig"]["pctl_window"]) if out["spread_ig_window"] else float("nan"),
        reading=("MBS looks cheaper than IG relative to each one's own history" if zd >= 0.5 else
                 "MBS looks richer than IG relative to each one's own history" if zd <= -0.5 else
                 "MBS and IG look similarly valued versus their own history"),
    )
    return out


# ---------------------------------------------------------------- PCA
def pca(m: pd.DataFrame, s: Settings) -> dict:
    dy = (m[YCOLS].diff() * 100.0).dropna().iloc[-s.pca_lookback:]
    cov = np.cov(dy.values.T, ddof=0)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    v = vecs[:, :3].copy()
    # sign convention: level up; slope = 30Y up vs 2Y; curvature = wings up, belly down
    if v[:, 0].sum() < 0: v[:, 0] *= -1
    if v[5, 1] - v[0, 1] < 0: v[:, 1] *= -1
    if v[0, 2] + v[5, 2] - v[2, 2] - v[3, 2] < 0: v[:, 2] *= -1
    daily = np.sqrt(vals[:3])
    return dict(cov=cov, eigvals=vals, loadings=v, explained=vals[:3] / vals.sum(),
                cumulative=np.cumsum(vals[:3] / vals.sum()), daily_vol=daily,
                horizon_vol=daily * np.sqrt(s.horizon), n_obs=len(dy),
                start=dy.index[0], end=dy.index[-1])


# ---------------------------------------------------------------- scenarios
def etf_params(funds: pd.DataFrame, s: Settings) -> pd.DataFrame:
    p = funds[["duration", "convexity", "yield_pct"]].astype(float).copy()
    p.loc["IEF"] = [s.ief_duration, 0.0, 0.0]          # IEF: duration-only reference, no carry
    p["cvx"] = p["convexity"] * 100.0
    p["cvx_rally"] = p["cvx"] * s.convexity_multiplier
    p["carry"] = p["yield_pct"] / 100.0 * s.horizon / s.days_per_year
    return p


def price_effect(dy_bp, duration: float, cvx: float, cvx_rally: float):
    dy = np.asarray(dy_bp, dtype=float) / 10000.0
    c = np.where(dy < 0, cvx_rally, cvx)
    return -duration * dy + 0.5 * c * dy ** 2 + 0.0  # + 0.0 turns IEEE -0.0 into 0.0


def parallel_grid(params: pd.DataFrame, shocks=DEFAULT_SHOCKS) -> dict:
    price = pd.DataFrame({t: price_effect(shocks, r.duration, r.cvx, r.cvx_rally) for t, r in params.iterrows()},
                         index=shocks).T
    total = price.add(params["carry"], axis=0)
    dur_only = pd.Series(-params.loc["MBB", "duration"] * np.array(shocks) / 10000.0, index=shocks)
    asym = pd.DataFrame({
        "gain_at_-100": price[-100], "loss_at_+100": price[100],
        "gain_over_loss": price[-100] / price[100].abs()})
    return dict(price=price, total=total, duration_only_mbb=dur_only, asymmetry=asym)


def interp_shock(shock_by_tenor: np.ndarray, duration: float) -> float:
    d = max(duration, TENORS[0])
    i = min(int(np.searchsorted(TENORS, d, side="right") - 1), len(TENORS) - 2)
    w = (d - TENORS[i]) / (TENORS[i + 1] - TENORS[i])
    return float(shock_by_tenor[i] + w * (shock_by_tenor[i + 1] - shock_by_tenor[i]))


def pca_scenarios(p: dict, params: pd.DataFrame, s: Settings) -> pd.DataFrame:
    names = ["Level", "Slope", "Curvature"]
    rows = []
    for f in range(3):
        for k in (-s.pca_k_b, -s.pca_k_a, s.pca_k_a, s.pca_k_b):
            shock = k * p["horizon_vol"][f] * p["loadings"][:, f]     # bp at each tenor
            row = {"Scenario": f"{names[f]} {k:+.1f}σ", "Factor": names[f], "σ": k}
            row.update({f"{lab} (bp)": shock[i] for i, lab in enumerate(TENOR_LABELS)})
            for t, r in params.iterrows():
                eff = interp_shock(shock, r.duration)
                row[f"{t} eff. shock (bp)"] = eff
                row[f"{t} price"] = float(price_effect(eff, r.duration, r.cvx, r.cvx_rally))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ETF stats and screen
def etf_stats(etf: pd.DataFrame, tickers: list[str], s: Settings) -> pd.DataFrame:
    px = etf.sort_values("Date").set_index("Date")
    ret = px.pct_change(fill_method=None)
    n3 = 3 * s.days_per_year
    rm = ret["MBB"].iloc[-n3:]
    rows = {}
    for t in tickers:
        p, ra = px[t], ret[t].iloc[-n3:]
        rows[t] = dict(
            last_price=float(p.iloc[-1]),
            ret_1y=float(p.iloc[-1] / p.iloc[-1 - s.days_per_year] - 1),
            ret_3y_ann=float((p.iloc[-1] / p.iloc[-1 - n3]) ** (1 / 3) - 1),
            vol_3y=float(ra.std(ddof=1) * np.sqrt(s.days_per_year)),
            corr_mbb=float(ra.corr(rm)),
            tracking_diff=float(np.sqrt((ra - rm).var(ddof=0) * s.days_per_year)),
        )
    return pd.DataFrame(rows).T


def screen(funds: pd.DataFrame, last_prices: pd.Series, s: Settings) -> pd.DataFrame:
    f = funds.copy()
    f["dollar_vol_mm"] = f["adv_shares"].astype(float) * last_prices.reindex(f.index) / 1e6

    def test(val, ok):
        return "n/a" if pd.isna(val) else ("PASS" if ok(val) else "FAIL")

    f["AUM test"] = [test(v, lambda x: x >= s.min_aum_b) for v in f["aum_b"].astype(float)]
    f["$ volume test"] = [test(v, lambda x: x >= s.min_dollar_vol_mm) for v in f["dollar_vol_mm"]]
    f["Bid/ask test"] = [test(v, lambda x: x <= s.max_bid_ask) for v in pd.to_numeric(f["bid_ask"])]
    f["Expense test"] = [test(v, lambda x: x <= s.max_expense + 1e-12) for v in f["expense"].astype(float)]
    tests = f[["AUM test", "$ volume test", "Bid/ask test", "Expense test"]]
    overall = []
    for t, row in tests.iterrows():
        if (row == "FAIL").any():
            overall.append("VERIFY" if f.loc[t, "quality"] == "LOW" else "FAIL")
        elif (row == "n/a").any():
            overall.append("VERIFY")
        else:
            overall.append("PASS")
    f["Screen"] = overall
    passers = f[f["Screen"] == "PASS"]
    f.attrs["pick"] = passers["expense"].astype(float).idxmin() if len(passers) else "None"
    return f
