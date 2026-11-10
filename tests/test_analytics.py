"""Regression tests: every expected value below was produced by the Excel model (LibreOffice recalculation)
and independently reproduced with pandas/numpy on the same bundled snapshot."""
import numpy as np
import pytest

import pathlib

import pandas as pd

from mbs import analytics as an
from mbs.data import Loaded
from mbs.funds import FUNDS

# Frozen copy of the data the Excel model was built on (data/ is refreshed weekly; this is not).
FIX = pathlib.Path(__file__).resolve().parent / "fixtures"
L = Loaded(pd.read_csv(FIX / "mbs_data.csv", parse_dates=["Date"]),
           pd.read_csv(FIX / "etf_prices.csv", parse_dates=["Date"]), "snapshot", "fixture")
S = an.Settings()
M = an.prepare(L.macro, S)
V = an.valuation(M, S)


def test_data_shape():
    assert len(M) == 4213
    assert str(M.index[0].date()) == "2010-01-07"
    assert str(M.index[-1].date()) == "2026-11-09"


def test_spread_stats():
    st = V["spread"]
    assert st["current"] == pytest.approx(230.0)
    assert st["avg"] == pytest.approx(231.8175, abs=1e-3)
    assert st["sd"] == pytest.approx(30.104, abs=1e-2)
    assert st["z"] == pytest.approx(-0.0604, abs=1e-3)
    assert st["pctl_window"] == pytest.approx(0.452, abs=1e-3)
    assert st["pctl_all"] == pytest.approx(0.791, abs=1e-3)
    assert st["signal"] == "NEUTRAL"


def test_ig_and_relative():
    assert V["ig"]["current"] == pytest.approx(91.0)
    assert V["ig"]["z"] == pytest.approx(0.334, abs=1e-3)
    assert V["spread_ig_window"]["z"] == pytest.approx(-0.032, abs=1e-3)
    assert V["relative"]["z_diff"] == pytest.approx(-0.365, abs=2e-3)


def test_regression():
    r = V["reg"]
    assert r["slope"] == pytest.approx(1.12836, abs=1e-4)
    assert r["intercept"] == pytest.approx(128.093, abs=1e-2)
    assert r["r2"] == pytest.approx(0.448, abs=1e-3)
    assert r["se"] == pytest.approx(22.380, abs=1e-2)
    assert r["richness"] == pytest.approx(4.891, abs=1e-2)
    assert r["resid_z"] == pytest.approx(0.2187, abs=1e-3)


def test_pca():
    p = an.pca(M, S)
    assert p["eigvals"][:3] == pytest.approx([169.42055, 14.01327, 1.81711], rel=1e-4)
    assert p["explained"] == pytest.approx([0.9064, 0.07497, 0.00972], abs=1e-4)
    assert p["horizon_vol"] == pytest.approx([103.3126, 29.7126, 10.6994], abs=1e-3)
    assert p["loadings"][:, 0] == pytest.approx([0.4086, 0.4305, 0.4443, 0.4354, 0.395, 0.3236], abs=1e-3)
    assert p["loadings"][5, 1] > p["loadings"][0, 1]            # slope sign convention
    assert p["loadings"][0, 2] > 0 and p["loadings"][2, 2] < 0  # curvature: wings up, belly down


def test_parallel_scenarios():
    params = an.etf_params(FUNDS, S)
    g = an.parallel_grid(params)
    assert g["price"].loc["MBB", -100] == pytest.approx(0.05495, abs=1e-5)
    assert g["price"].loc["MBB", 100] == pytest.approx(-0.05715, abs=1e-5)
    assert g["asymmetry"].loc["MBB", "gain_over_loss"] == pytest.approx(0.9615, abs=1e-3)
    assert g["asymmetry"].loc["GNMA", "gain_over_loss"] == pytest.approx(0.8067, abs=1e-3)
    assert g["asymmetry"].loc["IEF", "gain_over_loss"] == pytest.approx(1.0)
    assert g["total"].loc["MBB", 0] == pytest.approx(0.0111, abs=1e-4)


def test_pca_scenarios_worst_case():
    p = an.pca(M, S)
    sc = an.pca_scenarios(p, an.etf_params(FUNDS, S), S)
    worst = sc.loc[sc["MBB price"].idxmin()]
    assert worst["Scenario"] == "Level +2.0σ"
    assert worst["MBB price"] == pytest.approx(-0.0521, abs=5e-4)


def test_interpolation():
    shock = np.array([2, 3, 5, 7, 10, 30.0])
    assert an.interp_shock(shock, 5.66) == pytest.approx(5 + 0.33 * 2, abs=1e-9)
    assert an.interp_shock(shock, 6.85) == pytest.approx(5 + 0.925 * 2, abs=1e-9)


def test_etf_stats_and_screen():
    st = an.etf_stats(L.etf, ["MBB", "VMBS", "SPMB", "GNMA"], S)
    assert st.loc["MBB", "ret_1y"] == pytest.approx(-0.0051, abs=1e-4)
    assert st.loc["VMBS", "tracking_diff"] == pytest.approx(0.01121, abs=1e-4)
    assert st.loc["GNMA", "corr_mbb"] == pytest.approx(0.9227, abs=1e-3)
    sc = an.screen(FUNDS, st["last_price"], S)
    assert sc["Screen"].to_dict() == {"MBB": "PASS", "VMBS": "VERIFY", "SPMB": "VERIFY", "GNMA": "FAIL"}
    assert sc.attrs["pick"] == "MBB"


def test_oas_override_switches_source():
    import pandas as pd
    oas = pd.Series(30.0 + np.arange(len(M)) * 0.0, index=M.index)
    s2 = an.Settings(spread_source="OAS")
    m2 = an.prepare(L.macro, s2, oas_override=oas)
    assert m2.attrs["using_oas"] is True
    assert m2["spread"].iloc[-1] == pytest.approx(30.0)
    assert an.prepare(L.macro, S).attrs["using_oas"] is False
