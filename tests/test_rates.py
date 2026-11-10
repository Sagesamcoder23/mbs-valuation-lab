import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mbs import rates as R

FX = Path(__file__).parent / "fixtures"
macro = pd.read_csv(FX / "mbs_data.csv", parse_dates=["Date"])
etf = pd.read_csv(FX / "etf_prices.csv", parse_dates=["Date"])
CURVE = R.merge_curve(macro, None)


def test_garch_recovers_known_parameters():
    rng = np.random.default_rng(1)
    n, w, a, b = 6000, 0.05, 0.08, 0.90
    h, r = np.empty(n), np.empty(n)
    h[0] = w / (1 - a - b)
    r[0] = np.sqrt(h[0]) * rng.standard_normal()
    for t in range(1, n):
        h[t] = w + a * r[t - 1] ** 2 + b * h[t - 1]
        r[t] = np.sqrt(h[t]) * rng.standard_normal()
    g = R.garch11(r)
    assert g["alpha"] == pytest.approx(a, abs=0.03) and g["beta"] == pytest.approx(b, abs=0.04)
    assert 0.93 < g["persistence"] < 1.0


def test_spreads_match_definitions():
    sp = R.spreads(CURVE)
    last = CURVE.iloc[-1]
    assert sp["2s10s"].iloc[-1] == pytest.approx((last.UST10 - last.UST2) * 100)
    assert sp["2s5s10s fly"].iloc[-1] == pytest.approx((2 * last.UST5 - last.UST2 - last.UST10) * 100)


def test_curve_on_uses_last_available_date():
    d = CURVE.index[100]
    assert R.curve_on(CURVE, d + pd.Timedelta(hours=5)).equals(CURVE.loc[d].dropna())


def test_perf_metrics_invariants():
    px = etf.set_index("Date")[["MBB", "IEF"]].dropna()
    pm = R.perf_metrics(px, "IEF", rf_annual=0.0, window=756)
    assert pm.loc["IEF", "beta"] == 1.0
    r = px.iloc[-756:].pct_change().dropna()
    assert pm.loc["MBB", "annual_vol"] == pytest.approx(r["MBB"].std(ddof=1) * np.sqrt(252))
    assert pm.loc["MBB", "tracking_error"] == pytest.approx((r["MBB"] - r["IEF"]).std(ddof=1) * np.sqrt(252))
    assert pm.loc["MBB", "max_drawdown"] <= 0


def test_calendar_returns_compound_to_total():
    px = etf.set_index("Date")[["MBB"]].dropna().loc["2020":"2024"]
    cr = R.calendar_returns(px)
    assert (1 + cr["MBB"]).prod() - 1 == pytest.approx(px["MBB"].iloc[-1] / px["MBB"].iloc[0] - 1)


def test_fed_corr_finds_planted_relationship():
    idx = pd.date_range("2010-01-06", "2025-12-31", freq="W-WED")
    rng = np.random.default_rng(0)
    bs = pd.Series(np.cumsum(rng.standard_normal(len(idx))), index=idx)
    d = pd.DataFrame({"x": bs.diff().fillna(0).cumsum() * 2 + rng.standard_normal(len(idx)) * 0.1}, index=idx)
    fc = R.fed_corr(d, bs)
    assert fc.loc["x", "Full period"] > 0.9


def test_carry_table_math():
    f = pd.DataFrame({"yield_pct": [4.0], "expense": [0.0004], "duration": [5.0]}, index=["X"])
    t = R.carry_table(f, pd.Series({"X": 0.05}))
    assert t.loc["X", "net_carry"] == pytest.approx(3.96) and t.loc["X", "carry_per_dur"] == pytest.approx(3.96 / 5)
    assert t.loc["X", "carry_per_vol"] == pytest.approx(3.96 / 5.0)


def test_rates_tab_renders_extra_series(tmp_path, monkeypatch):
    """Exercise the FRED-extra branches with synthetic series (the sandbox cannot download real ones)."""
    import mbs.data as data
    from streamlit.testing.v1 import AppTest
    for f in ("mbs_data.csv", "etf_prices.csv"):
        shutil.copy(FX / f, tmp_path / f)
    d = macro["Date"]
    rng = np.random.default_rng(2)
    ex = pd.DataFrame({"Date": d})
    ex["UST3M"] = 4.0 + 0.2 * np.sin(np.arange(len(d)) / 400)
    ex["UST1"] = ex["UST3M"] + 0.1
    ex["UST20"] = macro["UST30"] - 0.1
    for c, base in (("REAL5", 1.5), ("REAL10", 1.8), ("BE5", 2.4), ("BE10", 2.3), ("FEDFUNDS", 4.0), ("UNRATE", 4.2), ("HY_OAS", 300.0), ("VIX", 18.0)):
        ex[c] = base + np.cumsum(rng.standard_normal(len(d))) * 0.01
    ex["CORECPI"] = 250 * (1.0025 ** (np.arange(len(d)) / 21))
    ex["GDPNOW"] = 2 + np.cumsum(rng.standard_normal(len(d))) * 0.02
    walcl = pd.Series(np.nan, index=d)
    walcl.iloc[::5] = 4e6 + np.cumsum(rng.standard_normal(len(d[::5])) * 1e4)
    ex["WALCL"] = walcl.values
    ex["M2"] = 15000 + np.arange(len(d)) * 2.0
    ex.to_csv(tmp_path / "rates_extra.csv", index=False)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    app = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app, default_timeout=180).run()
    at.sidebar.radio[0].set_value("Bundled snapshot").run()
    assert not at.exception, [e.value for e in at.exception]
