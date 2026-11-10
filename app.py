"""Streamlit app: interactive MBS valuation dashboard, scenario lab, position P&L, securitized ETF library."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mbs import analytics as an
from mbs import bloomberg as bb
from mbs import lab
from mbs.data import Loaded, load, load_extra
from mbs import rates as R, ui_funds, ui_rates
from mbs.funds import FUNDS, NOTES, SOURCES
from mbs.library import LIBRARY, SEGMENTS, SOURCES as LIB_SOURCES

NAVY, ORANGE, GREY, LIGHT, TEAL = "#1A1A1A", "#E0A300", "#7F7F7F", "#BFBFBF", "#8C2D19"
SIG_BG = {"CHEAP": "#C6EFCE", "RICH": "#FFC7CE", "NEUTRAL": "#EDEDED", "PASS": "#C6EFCE", "FAIL": "#FFC7CE",
          "VERIFY": "#FFEB9C"}

st.set_page_config(page_title="MBS Valuation Lab", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ helpers
def shade_z(v):
    """Blue (tight/rich) to orange (wide/cheap) shading for z-scores, no matplotlib needed."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    a = min(abs(v) / 2.5, 1.0)
    r, g, b = (224, 163, 0) if v > 0 else (40, 40, 40)
    mix = lambda c: int(255 + (c - 255) * a * 0.65)
    return f"background-color: rgb({mix(r)},{mix(g)},{mix(b)}); color: {'white' if a > 0.75 else 'black'}"


def shade_p(v):
    return shade_z((v - 0.5) * 5.0) if v == v else ""


def sig_color(v):
    return f"background-color:{SIG_BG[v]}" if v in SIG_BG else ""


def style_zp(df: pd.DataFrame):
    return (df.style.format({"Obs": "{:,.0f}", "Average": "{:.1f}", "StdDev": "{:.1f}", "Min": "{:.0f}", "Max": "{:.0f}",
                             "Current": "{:.1f}", "Z": "{:+.2f}", "Percentile": "{:.0%}"})
            .map(shade_z, subset=["Z"]).map(shade_p, subset=["Percentile"]).map(sig_color, subset=["Signal"]))


def layout(fig, h=340, **kw):
    fig.update_layout(height=h, margin=dict(t=44, b=30, l=10, r=10), legend=dict(orientation="h", y=-0.22), **kw)
    return fig


@st.cache_data(ttl=6 * 3600, show_spinner="Loading data from FRED and Yahoo Finance...")
def get_data(prefer_live: bool) -> Loaded:
    return load(prefer_live)


PRESETS = {  # level σ, slope σ, curvature σ, ΔMOVE, manual spread bp
    "Custom": (0.0, 0.0, 0.0, 0.0, 0.0),
    "Rally (level -1σ)": (-1.0, 0.0, 0.0, 0.0, 0.0),
    "Selloff (level +1σ)": (1.0, 0.0, 0.0, 0.0, 0.0),
    "Bull steepener": (-1.0, 1.0, 0.0, 5.0, 0.0),
    "Bear flattener": (1.0, -1.0, 0.0, 5.0, 0.0),
    "Vol spike, rates flat": (0.0, 0.0, 0.0, 30.0, 0.0),
    "Rally + vol crush": (-1.5, 0.0, 0.0, -15.0, 0.0),
}


def preset_cb():
    p = PRESETS[st.session_state["preset"]]
    for k, v in zip(("k_lvl", "k_slope", "k_curv", "d_move", "d_manual"), p):
        st.session_state[k] = v


# ------------------------------------------------------------------ sidebar
ss = st.session_state
st.sidebar.title("Model settings")
mode = st.sidebar.radio("Data", ["Live (FRED + Yahoo)", "Bundled snapshot"], index=0,
                        help="Live falls back to the snapshot automatically if the download fails.")
if st.sidebar.button("Refresh data now"):
    get_data.clear()
has_oas = "bb_up" in ss and "MBS_OAS" in ss["bb_up"].columns
spread_source = st.sidebar.radio("Spread measure", ["PROXY", "OAS"], index=1 if has_oas else 0,
                                 help="PROXY = 30-yr mortgage rate minus 10-yr Treasury. OAS needs imported Bloomberg data.")
with st.sidebar.expander("Valuation", expanded=False):
    lookback = st.number_input("Lookback window (trading days)", 120, 3000, 756, 21)
    z_thr = st.number_input("Z-score threshold", 0.25, 3.0, 1.0, 0.25)
    p_thr = st.slider("Percentile threshold", 0.5, 0.99, 0.80, 0.01)
with st.sidebar.expander("Horizon and PCA", expanded=False):
    horizon = st.number_input("Horizon (trading days)", 5, 252, 63, 1)
    pca_lb = st.number_input("PCA lookback (trading days)", 120, 3000, 756, 21)
    ief_dur = st.number_input("IEF effective duration", 1.0, 12.0, 6.85, 0.05)
with st.sidebar.expander("ETF screen", expanded=False):
    min_aum = st.number_input("Min AUM ($B)", 0.0, 100.0, 1.0, 0.5)
    min_dv = st.number_input("Min avg daily $ volume ($mm)", 0.0, 5000.0, 25.0, 5.0)
    max_ba = st.number_input("Max bid/ask (%)", 0.0, 2.0, 0.05, 0.01) / 100
    max_er = st.number_input("Max expense ratio (%)", 0.0, 2.0, 0.10, 0.01) / 100

S = an.Settings(spread_source=spread_source, lookback=int(lookback), z_threshold=z_thr, pctl_threshold=p_thr,
                horizon=int(horizon), pca_lookback=int(pca_lb), min_aum_b=min_aum, min_dollar_vol_mm=min_dv,
                max_bid_ask=max_ba, max_expense=max_er, ief_duration=ief_dur)

loaded = get_data(mode.startswith("Live"))


@st.cache_data(ttl=6 * 3600, show_spinner="Loading extra FRED series...")
def get_extra(prefer_live: bool):
    return load_extra(prefer_live)


EXTRA, EXTRA_SRC = get_extra(mode.startswith("Live"))

st.markdown("<h1 style=\"border-bottom:4px solid #FDBB30;padding-bottom:6px\">MBS Valuation Lab <span style=\"font-size:0.45em;color:#7F7F7F\">KSU SMIF Fixed Income</span></h1>", unsafe_allow_html=True)
tabs = st.tabs(["Dashboard", "Scenario lab", "Position P&L", "Rates context", "Fund analytics", "ETF library", "Data & Bloomberg",
                "Method & limits"])
t_dash, t_lab, t_pos, t_rates, t_funds, t_lib, t_data, t_meth = tabs

# ------------------------------------------------------------------ Data & Bloomberg (runs first: feeds everything)
with t_data:
    st.markdown("Bring Bloomberg (or any vendor) data in here. Everything on the other tabs recomputes from it. "
                "Uploads stay in this browser session only and are never written to disk.")
    st.warning("Bloomberg data is licensed. Do not commit it to a public GitHub repo; keep it in the session, or in a private repo.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Macro / spread series")
        st.download_button("Download CSV template", bb.TEMPLATE_CSV, "bloomberg_template.csv", "text/csv")
        up = st.file_uploader("CSV with a date column and any of: MBS OAS, IG OAS, MOVE, Treasury yields, 30Y mortgage rate",
                              type="csv", key="bb_file")
        if up is not None:
            try:
                raw = bb.read_table(up)
                guess = bb.guess_mapping(list(raw.columns))
                date_col = st.selectbox("Date column", list(raw.columns),
                                        index=next((i for i, c in enumerate(raw.columns) if guess[c] == "Date"), 0))
                mapping = {}
                for c in raw.columns:
                    if c == date_col:
                        continue
                    g = guess[c] if guess[c] in bb.TARGETS else "(ignore)"
                    mapping[c] = st.selectbox(f"Map column '{c}' to", bb.TARGETS, index=bb.TARGETS.index(g), key=f"map_{c}")
                units = st.radio("OAS units in the file", ["bps", "percent"], horizontal=True,
                                 help="Percent values (0.31) are multiplied by 100 to get bps.")
                if st.button("Apply to model", type="primary"):
                    ss["bb_up"] = bb.apply_mapping(raw, mapping, date_col, units)
                    st.rerun()
            except Exception as exc:
                st.error(f"Could not read that file: {exc}")
        if "bb_up" in ss:
            u = ss["bb_up"]
            st.success(f"Applied: {', '.join(u.columns)} · {len(u)} rows · {u.index.min():%Y-%m-%d} to {u.index.max():%Y-%m-%d}")
            if st.button("Remove uploaded data"):
                ss.pop("bb_up")
                st.rerun()
    with c2:
        st.subheader("2. ETF prices (optional)")
        st.caption("Columns: Date plus one column per ticker (adjusted/total-return closes), e.g. a Bloomberg export for funds "
                   "not on Yahoo.")
        pf = st.file_uploader("ETF price CSV", type="csv", key="px_file")
        if pf is not None:
            try:
                p = bb.read_table(pf)
                dc = next(c for c in p.columns if c.lower().startswith("date"))
                p.index = pd.to_datetime(p[dc], errors="coerce")
                p = p.drop(columns=[dc]).apply(pd.to_numeric, errors="coerce")
                if st.button("Apply prices", type="primary"):
                    ss["bb_px"] = p[p.index.notna()].sort_index().dropna(how="all")
                    st.rerun()
            except Exception as exc:
                st.error(f"Could not read that file: {exc}")
        if "bb_px" in ss:
            st.success(f"Applied prices for: {', '.join(ss['bb_px'].columns)}")
            if st.button("Remove uploaded prices"):
                ss.pop("bb_px")
                st.rerun()

    st.subheader("3. Fund inputs for the four-fund screen (edit in place)")
    st.caption("Duration, convexity, yield, expense, AUM, volume and bid/ask feed the scenario lab and screen. "
               "Replace the typed values with Bloomberg's and every table updates.")
    fund_cols = ["name", "expense", "aum_b", "adv_shares", "bid_ask", "duration", "convexity", "oas", "yield_pct", "quality"]
    base = ss.get("funds_edit", FUNDS[fund_cols].copy())
    for c in ("expense", "aum_b", "adv_shares", "bid_ask", "duration", "convexity", "oas", "yield_pct"):
        base[c] = pd.to_numeric(base[c], errors="coerce")
    ed = st.data_editor(base, key="funds_editor", width="stretch",
                        column_config={"expense": st.column_config.NumberColumn(format="%.4f", help="fraction: 0.0004 = 0.04%"),
                                       "bid_ask": st.column_config.NumberColumn(format="%.4f", help="fraction"),
                                       "quality": st.column_config.SelectboxColumn(options=["HIGH", "MED", "LOW"])})
    ss["funds_edit"] = ed
    if st.button("Reset fund inputs to defaults"):
        ss.pop("funds_edit", None)
        ss.pop("funds_editor", None)
        st.rerun()

# ------------------------------------------------------------------ compute
FUNDS_USED = FUNDS.copy()
for col in ss["funds_edit"].columns:
    FUNDS_USED[col] = ss["funds_edit"][col]
macro = loaded.macro
if "bb_up" in ss:
    macro = bb.merge_macro(macro, ss["bb_up"][[c for c in ss["bb_up"].columns if c in bb.MACRO_COLS]])
etf = loaded.etf
if "bb_px" in ss:
    etf = bb.merge_prices(etf, ss["bb_px"])
M = an.prepare(macro, S)
if spread_source == "OAS" and not M.attrs["using_oas"]:
    st.sidebar.warning("No OAS data available: using the mortgage-rate proxy.")
V = an.valuation(M, S)
P = an.pca(M, S)
PARAMS = an.etf_params(FUNDS_USED, S)
ESTATS = an.etf_stats(etf, list(FUNDS_USED.index), S)
SCR = an.screen(FUNDS_USED, ESTATS["last_price"], S)
MODEL = lab.spread_model(M, S.lookback)
asof = M.index[-1]
unit = "OAS" if M.attrs["using_oas"] else "mortgage-rate proxy"
spread_ser = M["spread"].dropna()
sp, reg = V["spread"], V["reg"]
pct = lambda x: f"{x:.0%}"

# ------------------------------------------------------------------ Dashboard
with t_dash:
    st.caption(f"SMIF Fixed Income · data through {asof:%b %d, %Y} · spread: {unit} · window {S.lookback}d")
    (st.success if loaded.source == "live" else st.info)(loaded.note)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("MBS spread (bps)", f"{sp['current']:.0f}", f"{sp['chg_1m']:+.0f} vs 1M ago", delta_color="off")
    k2.metric("Z-score", f"{sp['z']:+.2f}", sp["signal"], delta_color="off", delta_arrow="off")
    k3.metric(f"Percentile ({S.lookback}d)", pct(sp["pctl_window"]), f"{pct(sp['pctl_all'])} all history", delta_color="off", delta_arrow="off")
    k4.metric("Vs spread model (bps)", f"{MODEL['residual']:+.1f}", f"R² {MODEL['r2']:.2f}", delta_color="off", delta_arrow="off")
    k5.metric("ETF screen pick", SCR.attrs["pick"], "lowest-cost passer", delta_color="off", delta_arrow="off")

    st.subheader("Z-scores and percentiles across lookback windows")
    series = {"MBS spread (bps)": M["spread"], "IG OAS (bps)": M["ig"], "MOVE index": M["move"]}
    zps = {k: lab.zp_table(v, S) for k, v in series.items() if v.dropna().shape[0] > 100}
    pick_series = st.radio("Series", list(zps), horizontal=True, label_visibility="collapsed")
    zt = zps[pick_series]
    st.dataframe(style_zp(zt), width="stretch")
    st.caption("Percentile = share of days in the window below today's value (100% = widest). Gold = wide/high, dark grey = tight/low. "
               "A CHEAP/RICH signal needs both thresholds in the sidebar. Short windows say 'wide versus the last year'; "
               "long windows say 'wide versus the cycle'. Disagreement between them is information.")
    c1, c2 = st.columns(2)
    with c1:
        f = go.Figure(go.Bar(x=zt.index, y=zt["Percentile"], marker_color=NAVY, text=[f"{v:.0%}" for v in zt["Percentile"]],
                             textposition="outside"))
        f.add_hline(y=S.pctl_threshold, line=dict(color=ORANGE, dash="dash"), annotation_text="cheap threshold")
        f.add_hline(y=1 - S.pctl_threshold, line=dict(color=ORANGE, dash="dash"), annotation_text="rich threshold")
        f.update_layout(title=f"Percentile by window: {pick_series}", yaxis_tickformat=".0%", yaxis_range=[0, 1.1])
        st.plotly_chart(layout(f, showlegend=False), width="stretch", key="d_pbar")
    with c2:
        f = go.Figure(go.Bar(x=zt.index, y=zt["Z"], marker_color=[ORANGE if v > 0 else NAVY for v in zt["Z"]],
                             text=[f"{v:+.2f}" for v in zt["Z"]], textposition="outside"))
        f.add_hline(y=S.z_threshold, line=dict(color=GREY, dash="dash"))
        f.add_hline(y=-S.z_threshold, line=dict(color=GREY, dash="dash"))
        f.update_layout(title=f"Z-score by window: {pick_series}")
        st.plotly_chart(layout(f, showlegend=False), width="stretch", key="d_zbar")

    c1, c2 = st.columns(2)
    with c1:
        yrs = st.select_slider("History shown", options=["1Y", "2Y", "3Y", "5Y", "All"], value="3Y")
        n = {"1Y": 252, "2Y": 504, "3Y": 756, "5Y": 1260, "All": None}[yrs]
        s_ = spread_ser if n is None else spread_ser.iloc[-n:]
        f = go.Figure()
        f.add_scatter(x=s_.index, y=s_, name="Spread", line=dict(color=NAVY, width=2))
        for k, lab_ in ((1, "+1σ"), (-1, "-1σ")):
            f.add_hline(y=sp["avg"] + k * sp["sd"], line=dict(color=LIGHT, dash="dot"), annotation_text=lab_)
        f.add_hline(y=sp["avg"], line=dict(color=GREY, dash="dash"), annotation_text="window avg")
        f.update_layout(title="MBS spread (bps) with window bands", yaxis_title="bps", showlegend=False)
        st.plotly_chart(layout(f), width="stretch", key="d_hist")
    with c2:
        win = st.select_slider("Rolling window for z-score", options=[63, 126, 252, 504], value=252)
        rz = lab.rolling_z(spread_ser, win)
        f = go.Figure()
        f.add_scatter(x=rz.index, y=rz["z"], name=f"Rolling {win}d z", line=dict(color=ORANGE, width=2))
        f.add_hline(y=S.z_threshold, line=dict(color=GREY, dash="dash"))
        f.add_hline(y=-S.z_threshold, line=dict(color=GREY, dash="dash"))
        f.update_layout(title=f"Rolling {win}-day z-score of the spread", showlegend=False)
        st.plotly_chart(layout(f), width="stretch", key="d_rz")

    c1, c2 = st.columns(2)
    with c1:
        w = spread_ser.iloc[-S.lookback:]
        f = go.Figure(go.Histogram(x=w, nbinsx=30, marker_color=LIGHT, name="window"))
        f.add_vline(x=sp["current"], line=dict(color=ORANGE, width=3), annotation_text="today")
        f.update_layout(title=f"Distribution of the spread, last {S.lookback} days", xaxis_title="bps", showlegend=False)
        st.plotly_chart(layout(f), width="stretch", key="d_histo")
    with c2:
        d = lab._drivers(M).iloc[-S.lookback:]
        f = go.Figure()
        f.add_scatter(x=d["move"], y=d["y"], mode="markers", marker=dict(color=LIGHT, size=5), name="daily")
        f.add_scatter(x=[MODEL["current"]["move"]], y=[sp["current"]], mode="markers", marker=dict(color=ORANGE, size=12), name="today")
        f.add_scatter(x=[MODEL["current"]["move"]], y=[MODEL["fitted"]], mode="markers",
                      marker=dict(color=NAVY, size=12, symbol="diamond"), name="model-fitted")
        f.update_layout(title="Spread vs MOVE (volatility)", xaxis_title="MOVE", yaxis_title="bps")
        st.plotly_chart(layout(f), width="stretch", key="d_scat")

    st.subheader("Spread model (levels regression on MOVE, 10Y level, 10Y-2Y slope)")
    mt = pd.DataFrame({"Coefficient": MODEL["beta"], "Std error": MODEL["se"]})
    st.dataframe(mt.style.format("{:.3f}"), width="stretch")
    st.markdown(f"R² **{MODEL['r2']:.2f}**, residual std **{MODEL['resid_sd']:.0f} bps**, {MODEL['n']} daily observations "
                f"({MODEL['start']:%b %Y} to {MODEL['end']:%b %Y}). Today's spread is **{MODEL['residual']:+.0f} bps** versus the "
                f"model-fitted {MODEL['fitted']:.0f} bps. Read it as how the spread has co-moved with these drivers, not as a "
                f"causal forecast.")

    c1, c2 = st.columns(2)
    with c1:
        f = go.Figure(go.Bar(x=["PC1 Level", "PC2 Slope", "PC3 Curvature", "Other"],
                             y=list(P["explained"]) + [1 - P["cumulative"][-1]], marker_color=[NAVY, ORANGE, GREY, LIGHT]))
        f.update_layout(title="Treasury curve variance explained (PCA)", yaxis_tickformat=".0%")
        st.plotly_chart(layout(f, showlegend=False), width="stretch", key="d_pca")
    with c2:
        f = go.Figure()
        for i, (nm, col) in enumerate([("Level", NAVY), ("Slope", ORANGE), ("Curvature", GREY)]):
            f.add_scatter(x=an.TENOR_LABELS, y=P["loadings"][:, i], mode="lines+markers", name=nm, line=dict(color=col))
        f.update_layout(title="PCA loadings by tenor")
        st.plotly_chart(layout(f), width="stretch", key="d_load")

# ------------------------------------------------------------------ Scenario lab
with t_lab:
    left, right = st.columns([1, 2.3])
    with left:
        st.selectbox("Preset", list(PRESETS), key="preset", on_change=preset_cb)
        st.markdown("**Curve (factor shocks, in std devs of the horizon move)**")
        k_lvl = st.slider("Level", -3.0, 3.0, 0.0, 0.1, key="k_lvl")
        k_slope = st.slider("Slope (+ = steepening)", -3.0, 3.0, 0.0, 0.1, key="k_slope")
        k_curv = st.slider("Curvature (+ = wings up, belly down)", -3.0, 3.0, 0.0, 0.1, key="k_curv")
        SHOCK = lab.curve_shock(P, k_lvl, k_slope, k_curv)
        d10, dsl = float(SHOCK[4]), float(SHOCK[4] - SHOCK[0])
        st.caption(f"Implied: 2Y {SHOCK[0]:+.0f} bp · 5Y {SHOCK[2]:+.0f} · 10Y {d10:+.0f} · 30Y {SHOCK[5]:+.0f} · 2s10s {dsl:+.0f} bp")
        st.markdown("**Spreads**")
        d_move = st.slider("Change in MOVE (pts)", -40.0, 60.0, 0.0, 1.0, key="d_move")
        d_manual = st.slider("Manual spread add-on (bps)", -50.0, 100.0, 0.0, 1.0, key="d_manual")
        use_model = st.checkbox("Let the spread model move spreads with rates and MOVE", True,
                                help="Adds the regression's predicted spread change for this curve and MOVE shock.")
        sd_mult = st.slider("Spread duration / effective duration", 0.0, 1.5, 1.0, 0.05,
                            help="ASSUMPTION. The data did not support an empirical spread-to-price sensitivity.")
        passthru = st.slider("Share of spread move hitting price", 0.0, 1.0, 1.0, 0.05, help="ASSUMPTION.")
        st.markdown("**Convexity**")
        ov = st.checkbox("Override convexity (all MBS funds)", False)
        cvx_ov = st.slider("Convexity (vendor units, per 100)", -3.0, 0.5, -0.11, 0.01, disabled=not ov)
        rally = st.slider("Convexity multiplier when rates fall", 1.0, 10.0, 3.0, 0.5,
                          help="ASSUMPTION: negative convexity deepens in rallies (prepayments speed up).")
        incl_carry = st.checkbox("Include carry over the horizon", True)
        chosen = st.multiselect("Funds", list(PARAMS.index), default=["MBB", "GNMA", "IEF"])
        notional = st.number_input("Notional ($)", 1000, 100_000_000, 1_000_000, 10_000)
    pred = lab.predict_dspread(MODEL, d10, dsl, d_move, d_manual) if use_model else \
        dict(vol=0.0, rates=0.0, manual=d_manual, total=d_manual, band=MODEL["resid_sd"])
    dsp = pred["total"]
    S2 = an.Settings(**{**S.__dict__, "convexity_multiplier": rally})
    PAR2 = an.etf_params(FUNDS_USED, S2)
    DEC = lab.decompose(PAR2, SHOCK, dsp, conv_override=cvx_ov if ov else None, rally_mult=rally, spread_dur_mult=sd_mult,
                        passthrough=passthru, include_carry=incl_carry)
    with right:
        new_sp = sp["current"] + dsp
        w = spread_ser.iloc[-S.lookback:]
        zn = (new_sp - sp["avg"]) / sp["sd"]
        pn = float((w < new_sp).sum() / (len(w) - 1))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Spread change (bps)", f"{dsp:+.1f}", f"±{pred['band']:.0f} model band", delta_color="off", delta_arrow="off")
        m2.metric("New spread (bps)", f"{new_sp:.0f}", f"was {sp['current']:.0f}", delta_color="off", delta_arrow="off")
        m3.metric("New z-score", f"{zn:+.2f}", f"was {sp['z']:+.2f}", delta_color="off", delta_arrow="off")
        m4.metric("New percentile", pct(min(pn, 1.0)), f"was {pct(sp['pctl_window'])}", delta_color="off", delta_arrow="off")
        st.caption(f"Spread change = volatility {pred['vol']:+.1f} + rates {pred['rates']:+.1f} + manual {pred['manual']:+.1f} bps. "
                   f"The ± band is the model's residual std dev; relationships can break in stress.")

        f = go.Figure()
        f.add_scatter(x=an.TENOR_LABELS, y=M[an.YCOLS].iloc[-1].values, name="Today", line=dict(color=NAVY, width=3), mode="lines+markers")
        f.add_scatter(x=an.TENOR_LABELS, y=M[an.YCOLS].iloc[-1].values + SHOCK / 100, name="Shocked", mode="lines+markers",
                      line=dict(color=ORANGE, width=3, dash="dash"))
        f.update_layout(title=f"Treasury curve, shocked over {S.horizon} trading days", yaxis_title="yield (%)")
        st.plotly_chart(layout(f, 300), width="stretch", key="l_curve")

        sel = [t for t in chosen if t in DEC.index]
        if sel:
            comp = DEC.loc[sel]
            f = go.Figure()
            for col, nm, c in (("rate", "Rate (duration)", NAVY), ("convexity", "Convexity", GREY), ("spread", "Spread", ORANGE),
                               ("carry", "Carry", TEAL)):
                f.add_bar(x=sel, y=comp[col], name=nm, marker_color=c)
            f.add_scatter(x=sel, y=comp["total"], mode="markers", name="Total", marker=dict(color="black", size=11, symbol="diamond"))
            f.update_layout(title="Price change by source", barmode="relative", yaxis_tickformat=".1%")
            st.plotly_chart(layout(f, 360), width="stretch", key="l_attr")
            tbl = comp.copy()
            tbl["$ P&L"] = tbl["total"] * notional
            tbl.columns = ["Eff. yield shock (bp)", "Rate", "Convexity", "Spread", "Carry", "Total", "$ P&L"]
            st.dataframe(tbl.style.format({"Eff. yield shock (bp)": "{:+.1f}", "Rate": "{:+.2%}", "Convexity": "{:+.2%}",
                                           "Spread": "{:+.2%}", "Carry": "{:+.2%}", "Total": "{:+.2%}", "$ P&L": "{:+,.0f}"}),
                         width="stretch")

        st.subheader("Asymmetry: parallel shocks")
        grid = np.arange(-200, 201, 10)
        f = go.Figure()
        cols = [NAVY, ORANGE, TEAL, GREY]
        for i, t in enumerate(sel):
            r = PAR2.loc[t]
            cv = r.cvx if (not ov or t == "IEF") else cvx_ov * 100
            ry = cv * rally if t != "IEF" else 0.0
            f.add_scatter(x=grid, y=an.price_effect(grid, r.duration, cv, ry), name=t, line=dict(color=cols[i % 4], width=3))
            f.add_scatter(x=grid, y=-r.duration * grid / 1e4, name=f"{t} duration-only", line=dict(color=cols[i % 4], width=1, dash="dot"))
        f.update_layout(title="Price change vs parallel yield shock (curved = convexity; dotted = duration only)",
                        xaxis_title="Parallel shock (bp)", yaxis_tickformat=".0%")
        st.plotly_chart(layout(f, 380), width="stretch", key="l_asym")
        if sel:
            rows = []
            for t in sel:
                r = PAR2.loc[t]
                cv = r.cvx if (not ov or t == "IEF") else cvx_ov * 100
                ry = cv * rally if t != "IEF" else 0.0
                for sh in (50, 100, 200):
                    g, l_ = float(an.price_effect(-sh, r.duration, cv, ry)), float(an.price_effect(sh, r.duration, cv, ry))
                    rows.append({"Fund": t, "Shock (bp)": sh, "Gain if rates fall": g, "Loss if rates rise": l_, "Gain / |loss|": g / abs(l_)})
            st.dataframe(pd.DataFrame(rows).set_index(["Fund", "Shock (bp)"]).style.format(
                {"Gain if rates fall": "{:+.2%}", "Loss if rates rise": "{:+.2%}", "Gain / |loss|": "{:.3f}"}), width="stretch")
            st.caption("Gain/|loss| below 1.0 is negative convexity: a fall in yields helps less than the same rise hurts. "
                       "Reported convexity is assumed per 100; the rally multiplier is an assumption.")

            hm_t = st.selectbox("Heatmap fund", sel, key="hm_t")
            xs, ys = list(range(-150, 151, 25)), list(range(-50, 76, 25))
            z = [[lab.decompose(PAR2, np.full(6, float(x)), float(y), conv_override=cvx_ov if ov else None, rally_mult=rally,
                                spread_dur_mult=sd_mult, passthrough=passthru, include_carry=False, tickers=[hm_t]).loc[hm_t, "total"]
                  for x in xs] for y in ys]
            f = go.Figure(go.Heatmap(x=xs, y=ys, z=z, colorscale=[[0, NAVY], [0.5, "#F2F2F2"], [1, ORANGE]], zmid=0,
                                     colorbar=dict(tickformat=".0%"), hovertemplate="rates %{x}bp, spread %{y}bp: %{z:.2%}<extra></extra>"))
            f.update_layout(title=f"{hm_t}: price change, parallel rate shock x spread change", xaxis_title="Parallel yield shock (bp)",
                            yaxis_title="Spread change (bps)")
            st.plotly_chart(layout(f, 380), width="stretch", key="l_heat")

        st.subheader("Curve-shape scenarios (PCA)")
        psc = an.pca_scenarios(P, PAR2, S2)
        show = ["Scenario"] + [f"{t} (bp)" for t in an.TENOR_LABELS] + [f"{t} price" for t in PAR2.index]
        st.dataframe(psc[show].set_index("Scenario").style.format({c: "{:+.1f}" for c in show if "(bp)" in c}
                                                                  | {c: "{:+.2%}" for c in show if "price" in c}), width="stretch")
        st.download_button("Download PCA scenarios (CSV)", psc.to_csv(index=False), "pca_scenarios.csv", "text/csv")

# ------------------------------------------------------------------ Position P&L
with t_pos:
    avail = [t for t in PARAMS.index if t in etf.columns]
    c1, c2, c3 = st.columns(3)
    tk = c1.selectbox("Fund", avail, index=avail.index("MBB") if "MBB" in avail else 0)
    px_t = etf.set_index("Date")[tk].dropna()
    entry = c2.date_input("Buy date", value=max(px_t.index[0], pd.Timestamp("2024-01-02")).date(),
                          min_value=px_t.index[0].date(), max_value=px_t.index[-30].date())
    amt = c3.number_input("Amount invested ($)", 1000, 100_000_000, 100_000, 5_000)
    pos = lab.position(etf, tk, pd.Timestamp(entry), float(amt), M, S, PARAMS)
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("P&L to date", f"${pos['pnl']:+,.0f}", f"{pos['ret']:+.1%} since {pos['entry_date']:%b %d, %Y}", delta_color="off", delta_arrow="off")
    a2.metric("Annualized", f"{pos['ann']:+.1%}" if pos["ann"] is not None else "n/a (< 1 year)")
    a3.metric("Max drawdown", f"{pos['max_dd']:.1%}")
    ec = pos["entry_conditions"]
    a4.metric("Spread z at entry", f"{ec['z']:+.2f}" if ec else "n/a", f"{pct(ec['pctl'])} pctl, {ec['spread']:.0f} bps" if ec else "", delta_color="off", delta_arrow="off")
    f = go.Figure()
    f.add_scatter(x=pos["value"].index, y=pos["value"], name=tk, line=dict(color=NAVY, width=2))
    if "IEF" in etf.columns and tk != "IEF":
        ief = etf.set_index("Date")["IEF"].dropna()
        ief = ief.loc[ief.index >= pos["entry_date"]]
        f.add_scatter(x=ief.index, y=amt * ief / ief.iloc[0], name="IEF (Treasuries)", line=dict(color=GREY, width=2, dash="dash"))
    f.add_hline(y=amt, line=dict(color=LIGHT, dash="dot"))
    f.update_layout(title="Value of the investment (total return, adjusted closes)", yaxis_title="$")
    st.plotly_chart(layout(f, 340), width="stretch", key="p_val")
    c1, c2 = st.columns(2)
    with c1:
        f = go.Figure(go.Scatter(x=pos["drawdown"].index, y=pos["drawdown"], fill="tozeroy", line=dict(color=ORANGE, width=1.5)))
        f.update_layout(title="Drawdown from peak", yaxis_tickformat=".0%")
        st.plotly_chart(layout(f, 300), width="stretch", key="p_dd")
    with c2:
        at = pos.get("attrib")
        if at:
            f = go.Figure(go.Bar(x=["Rate effect (duration, convexity)", "Everything else (carry, spread, tracking)", "Total"],
                                 y=[at["rate_effect"], at["residual"], pos["ret"]], marker_color=[NAVY, TEAL, GREY],
                                 text=[f"{v:+.1%}" for v in (at["rate_effect"], at["residual"], pos["ret"])], textposition="outside"))
            f.update_layout(title=f"Where the return came from (curve moved {at['eff_yield_change_bp']:+.0f} bp at this duration)",
                            yaxis_tickformat=".0%")
            st.plotly_chart(layout(f, 300, showlegend=False), width="stretch", key="p_attr")
    st.caption("Rate effect uses the fund's current effective duration and convexity for the whole period (an approximation). "
               "'Everything else' is a residual: it mixes distributions, spread change and tracking, so do not read it as pure carry.")

    st.subheader("What happens to this position from here")
    st.markdown("**Using the Scenario lab settings** (curve, MOVE, spread, convexity as set on that tab):")
    if tk in DEC.index:
        tot = float(DEC.loc[tk, "total"])
        now_val = float(pos["value"].iloc[-1])
        b1, b2, b3 = st.columns(3)
        b1.metric("Value today", f"${now_val:,.0f}")
        b2.metric("Value after scenario", f"${now_val * (1 + tot):,.0f}", f"{tot:+.2%}", delta_color="off")
        b3.metric("P&L vs amount invested", f"${now_val * (1 + tot) - amt:+,.0f}", f"{now_val * (1 + tot) / amt - 1:+.1%}", delta_color="off", delta_arrow="off")
    gs = st.slider("Parallel shock range (bp)", 50, 300, 150, 25)
    gd = st.slider("Spread change applied to every column (bps)", -50, 100, 0, 5)
    shocks = list(range(-gs, gs + 1, 25))
    grid = lab.position_grid(pos, PARAMS, tk, shocks, float(amt), S2, dspread_bp=gd, spread_dur_mult=sd_mult, passthrough=passthru,
                             conv_override=cvx_ov if ov else None)
    f = go.Figure(go.Bar(x=grid.index, y=grid["pnl_vs_cost"], marker_color=[ORANGE if v < 0 else NAVY for v in grid["pnl_vs_cost"]]))
    f.add_hline(y=0, line=dict(color=GREY))
    f.update_layout(title=f"P&L vs amount invested after an instant parallel shock (spread {gd:+d} bps)", xaxis_title="Parallel shock (bp)",
                    yaxis_title="$")
    st.plotly_chart(layout(f, 340, showlegend=False), width="stretch", key="p_grid")
    st.dataframe(grid.style.format({"price_change": "{:+.2%}", "value": "${:,.0f}", "pnl_vs_cost": "${:+,.0f}", "ret_vs_cost": "{:+.1%}"}),
                 width="stretch")

# ------------------------------------------------------------------ Rates context and fund analytics
CURVE = R.merge_curve(macro, EXTRA)
with t_rates:
    ui_rates.render(CURVE, EXTRA, EXTRA_SRC, macro, etf, M, S, shade_z, sig_color)
with t_funds:
    ui_funds.render(etf, M, S, FUNDS_USED, ss.get("lib_edit", LIBRARY.drop(columns=["note"])), CURVE, EXTRA)

# ------------------------------------------------------------------ ETF library
with t_lib:
    st.markdown(f"**{len(LIBRARY)} securitized ETFs.** Static fields are from public pages read in Nov 2026 (as-of dates differ, "
                "some sources disagree; blanks = not found). Edit any cell and the stats table and charts recompute. "
                "Price stats need price history: live mode loads every ticker Yahoo knows; the bundled snapshot only carries a few.")
    f1, f2, f3, f4 = st.columns(4)
    segs = f1.multiselect("Segment", SEGMENTS, default=[])
    style = f2.multiselect("Style", ["Index", "Active"], default=[])
    max_exp = f3.slider("Max expense ratio (%)", 0.0, 1.5, 1.5, 0.01)
    min_aum_l = f4.number_input("Min AUM ($B)", 0.0, 50.0, 0.0, 0.1, key="lib_min_aum")
    lib = st.data_editor(ss.get("lib_edit", LIBRARY.drop(columns=["note"])), key="lib_editor", width="stretch", height=330,
                         column_config={"expense": st.column_config.NumberColumn(format="%.4f", help="fraction: 0.0004 = 0.04%"),
                                        "aum_b": st.column_config.NumberColumn("AUM ($B)"),
                                        "yield_pct": st.column_config.NumberColumn("Yield (%)")})
    ss["lib_edit"] = lib
    view = lib.copy()
    if segs:
        view = view[view["segment"].isin(segs)]
    if style:
        view = view[view["style"].isin(style)]
    view = view[(view["expense"].isna() | (view["expense"] * 100 <= max_exp)) & (view["aum_b"].fillna(0) >= min_aum_l)]
    stats = lab.library_stats(etf, M, list(view.index))
    full = view.join(stats, how="left")
    st.caption(f"{len(view)} funds after filters · price stats for {len(stats)}.")
    for c in ("ret_1y", "ret_3y_ann", "vol_1y", "max_dd_1y", "rate_beta", "corr_mbb"):
        if c not in full:
            full[c] = np.nan
    show = full[["name", "segment", "style", "expense", "aum_b", "yield_pct", "duration", "ret_1y", "ret_3y_ann", "vol_1y", "max_dd_1y",
                 "rate_beta", "corr_mbb", "quality"]].copy()
    show.columns = ["Fund", "Segment", "Style", "Expense", "AUM ($B)", "Yield (%)", "Eff. duration", "1Y return", "3Y ann.", "1Y vol",
                    "1Y max DD", "10Y rate beta", "Corr to MBB", "Quality"]
    fm = {"Expense": "{:.2%}", "AUM ($B)": "{:.2f}", "Yield (%)": "{:.2f}", "Eff. duration": "{:.2f}", "1Y return": "{:.1%}",
          "3Y ann.": "{:.1%}", "1Y vol": "{:.1%}", "1Y max DD": "{:.1%}", "10Y rate beta": "{:.2f}", "Corr to MBB": "{:.2f}"}
    st.dataframe(show.style.format(fm, na_rep="n/a"), width="stretch", height=420)
    st.download_button("Download library with stats (CSV)", full.to_csv(), "securitized_etf_library.csv", "text/csv")
    palette = [NAVY, ORANGE, TEAL, GREY, "#8064A2", "#9BBB59", "#4BACC6", "#F79646", "#7F6000", "#C0504D", "#4F6228", "#984807",
               "#31859C", "#5F497A"] * 3
    segcol = dict(zip(SEGMENTS, palette))
    c1, c2 = st.columns(2)
    with c1:
        d = full.dropna(subset=["expense", "aum_b"])
        f = go.Figure()
        for s_, g in d.groupby("segment"):
            f.add_scatter(x=g["expense"] * 100, y=g["aum_b"], mode="markers+text", text=g.index, textposition="top center", name=s_,
                          marker=dict(size=10, color=segcol[s_]))
        f.update_layout(title="Cost vs size", xaxis_title="Expense ratio (%)", yaxis_title="AUM ($B, log)", yaxis_type="log")
        st.plotly_chart(layout(f, 420), width="stretch", key="lib_cost")
    with c2:
        d = full.dropna(subset=["ret_1y", "vol_1y"])
        if len(d):
            f = go.Figure()
            for s_, g in d.groupby("segment"):
                f.add_scatter(x=g["vol_1y"], y=g["ret_1y"], mode="markers+text", text=g.index, textposition="top center", name=s_,
                              marker=dict(size=10, color=segcol[s_]))
            f.update_layout(title="1Y return vs 1Y volatility", xaxis_title="Volatility", yaxis_title="Return", xaxis_tickformat=".0%",
                            yaxis_tickformat=".0%")
            st.plotly_chart(layout(f, 420), width="stretch", key="lib_rr")
        else:
            st.info("No price history loaded for the filtered funds. Switch to Live data or upload prices on the Data tab.")
    d = full.dropna(subset=["rate_beta"]).sort_values("rate_beta")
    if len(d):
        f = go.Figure(go.Bar(x=d["rate_beta"], y=d.index, orientation="h", marker_color=NAVY))
        f.update_layout(title="Empirical rate sensitivity: % price change per 1.00 (100 bp) fall in the 10Y yield, last year")
        st.plotly_chart(layout(f, max(260, 22 * len(d) + 80), showlegend=False), width="stretch", key="lib_beta")
        st.caption("A regression slope, not the fund's effective duration. It understates duration for credit funds because spreads and "
                   "rates move separately, and CLOs (floating rate) sit near zero by design.")
    st.markdown("**Sources**")
    for name, url in LIB_SOURCES:
        st.markdown(f"- [{name}]({url})")
    st.caption("Notes by fund: " + "; ".join(f"{t}: {n}" for t, n in LIBRARY["note"].items() if n))

    st.subheader("Four-fund liquidity and cost screen")
    sc = SCR[["aum_b", "dollar_vol_mm", "bid_ask", "expense", "duration", "AUM test", "$ volume test", "Bid/ask test", "Expense test", "Screen"]].copy()
    st.dataframe(sc.style.format({"aum_b": "{:.2f}", "dollar_vol_mm": "{:,.1f}", "bid_ask": "{:.2%}", "expense": "{:.2%}", "duration": "{:.2f}"},
                                 na_rep="n/a").map(sig_color, subset=["AUM test", "$ volume test", "Bid/ask test", "Expense test", "Screen"]),
                 width="stretch")
    st.info(f"Screen pick (lowest-cost fund that passes every test): **{SCR.attrs['pick']}**. VERIFY = an input is missing or unreliable.")
    for v in NOTES.values():
        st.caption(f"• {v}")
    st.dataframe(SOURCES, hide_index=True, width="stretch", column_config={"Source": st.column_config.LinkColumn("Source")})

# ------------------------------------------------------------------ Method
with t_meth:
    st.markdown("""
### What this does
Is agency MBS cheap or rich versus its own history, what happens to price under rate, curve-shape, volatility and spread shocks
(including negative convexity), what would a position bought on any date have earned, and which passive funds are worth owning.

### Method
- **Spread.** FRED has no MBS index OAS, so the default is the 30-yr mortgage rate minus the 10-yr Treasury (weekly, forward-filled). It
  includes lender margin, so its level is not comparable to an index OAS; every comparison is against the series' own history. Import
  Bloomberg MBS OAS on the Data tab to use the real thing.
- **Z-score and percentile.** Sample std dev; percentile = share of other days below today's value. Tables show 3M to All windows.
- **Spread model.** Levels regression of the spread on MOVE, the 10Y yield and the 10Y-2Y slope. A scenario's curve and MOVE shock feed
  it to predict a spread change; the ± band is its residual std dev. It describes co-movement, not causation.
- **PCA.** Eigenvectors of daily 2Y-30Y yield changes. Slider units are std devs of the horizon move; each fund's yield shock is read off
  the shocked curve at its effective duration.
- **Price change** = -D·Δy + ½·C·Δy² (convexity assumed quoted per 100, multiplied up in rallies) - spread duration × Δspread × pass-through
  + carry. Spread duration = multiplier × effective duration.
- **Position P&L.** Adjusted closes (distributions included). Entry z/percentile use only data available at the buy date.

### Assumptions to challenge
1. The spread-to-price link (spread duration multiplier and pass-through) is assumed. Weekly ETF returns in this data did not show a
   statistically usable spread sensitivity, so it is not estimated.
2. Convexity units (per 100) and the rally multiplier (3x default) are assumptions.
3. The proxy spread is not an OAS. Reported fund inputs are typed from public pages with different as-of dates; the library is
   aggregator-sourced and unaudited.
4. Instant shocks, constant duration. No flows, tracking error or liquidity stress. Not investment advice.
""")
