import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mbs import analytics as an, bloomberg as bb, lab
from mbs.funds import FUNDS

FX = Path(__file__).parent / "fixtures"
macro = pd.read_csv(FX / "mbs_data.csv", parse_dates=["Date"])
etf = pd.read_csv(FX / "etf_prices.csv", parse_dates=["Date"])
S = an.Settings()
M = an.prepare(macro, S)
F = an.etf_params(FUNDS, S)
P = an.pca(M, S)


def test_zp_table_matches_series_stats():
    t = lab.zp_table(M["spread"], S)
    st = an.series_stats(M["spread"], 756, S)
    assert t.loc["3Y", "Z"] == pytest.approx(st["z"])
    assert t.loc["3Y", "Percentile"] == pytest.approx(st["pctl_window"])


def test_spread_model_fit_and_zero_shock():
    m = lab.spread_model(M)
    assert 0.6 < m["r2"] < 0.75
    assert m["coef"]["move"] > 0 and m["coef"]["slope"] < 0
    assert lab.predict_dspread(m, 0, 0, 0, 0)["total"] == 0
    assert lab.predict_dspread(m, 0, 0, 10, 5)["total"] == pytest.approx(m["coef"]["move"] * 10 + 5)


def test_zero_shock_is_zero_price_change_ex_carry():
    d = lab.decompose(F, np.zeros(6), 0.0, conv_override=None, rally_mult=3, spread_dur_mult=1, passthrough=1,
                      include_carry=False)
    assert (d["total"].abs() < 1e-12).all()


def test_decompose_sums_and_signs():
    d = lab.decompose(F, np.full(6, 100.0), 20.0, conv_override=None, rally_mult=3, spread_dur_mult=1,
                      passthrough=1, include_carry=False)
    assert d["total"].eq(d[["rate", "convexity", "spread"]].sum(axis=1)).all()
    assert (d.loc["MBB", ["rate", "spread"]] < 0).all()        # yields and spreads up -> price down
    assert d.loc["IEF", "spread"] == 0
    z = lab.decompose(F, np.full(6, 100.0), 20.0, conv_override=None, rally_mult=3, spread_dur_mult=1,
                      passthrough=0, include_carry=False)
    assert (z["spread"] == 0).all()


def test_convexity_override_changes_only_convexity():
    a = lab.decompose(F, np.full(6, -100.0), 0, conv_override=None, rally_mult=3, spread_dur_mult=1, passthrough=1)
    b = lab.decompose(F, np.full(6, -100.0), 0, conv_override=-1.0, rally_mult=3, spread_dur_mult=1, passthrough=1)
    assert (a["rate"] == b["rate"]).all() and a.loc["MBB", "convexity"] != b.loc["MBB", "convexity"]


def test_curve_shock_level_is_same_sign_everywhere():
    sh = lab.curve_shock(P, 1, 0, 0)
    assert (sh > 0).all()


def test_position_pnl_is_price_ratio():
    pos = lab.position(etf, "MBB", pd.Timestamp("2024-01-02"), 100_000, M, S, F)
    px = etf.set_index("Date")["MBB"]
    assert pos["pnl"] == pytest.approx(100_000 * (px.iloc[-1] / px.loc[pos["entry_date"]] - 1))
    assert pos["attrib"]["rate_effect"] + pos["attrib"]["residual"] == pytest.approx(pos["ret"])
    g = lab.position_grid(pos, F, "MBB", [0], 100_000, S)
    assert g.loc[0, "pnl_vs_cost"] == pytest.approx(pos["pnl"])


def test_entry_conditions_have_no_lookahead():
    cut = M.loc[:"2024-01-02"].copy()
    a = lab.position(etf, "MBB", pd.Timestamp("2024-01-02"), 1, M, S, F)["entry_conditions"]
    b = lab.position(etf, "MBB", pd.Timestamp("2024-01-02"), 1, cut, S, F)["entry_conditions"]
    assert a["z"] == pytest.approx(b["z"])


def test_bloomberg_mapping_and_merge():
    csv = "Trade Date,LUMSOAS,Corp OAS,MOVE Index\n2026-11-06,0.31,0.93,90\n2026-11-12,0.33,0.95,88\n"
    df = bb.read_table(io.StringIO(csv))
    mp = bb.guess_mapping(list(df.columns))
    assert mp["MOVE Index"] == "MOVE"
    mp.update({"Trade Date": "Date", "LUMSOAS": "MBS_OAS", "Corp OAS": "IG_OAS"})
    up = bb.apply_mapping(df, mp, "Trade Date", oas_units="percent")
    assert up.loc["2026-11-06", "MBS_OAS"] == pytest.approx(31.0)
    out = bb.merge_macro(macro, up)
    assert out["Date"].max() == pd.Timestamp("2026-11-12")
    assert out.set_index("Date").loc["2026-11-06", "MOVE"] == 90         # override
    assert out.set_index("Date").loc["2026-11-06", "UST10"] == macro.set_index("Date").loc["2026-11-06", "UST10"]
    with pytest.raises(ValueError):
        bb.apply_mapping(df, {"LUMSOAS": "MBS_OAS", "Corp OAS": "MBS_OAS"}, "Trade Date")
