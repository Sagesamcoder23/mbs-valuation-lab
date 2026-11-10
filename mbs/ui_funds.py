"""Fund analytics tab: benchmark stats, cumulative and calendar returns, AGG composition, carry, duration vs vol."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import lab, rates as R
from .library import AGG_SECTORS, REFERENCE

NAVY, ORANGE, GREY, LIGHT, TEAL = "#1A1A1A", "#E0A300", "#7F7F7F", "#BFBFBF", "#8C2D19"
LINE_COLS = [NAVY, ORANGE, TEAL, GREY, "#8064A2", "#9BBB59", "#4BACC6", "#F79646"]


def _layout(fig, h=340, **kw):
    fig.update_layout(height=h, margin=dict(t=44, b=30, l=10, r=10), legend=dict(orientation="h", y=-0.22), **kw)
    return fig


METRIC_ROWS = [("annual_return", "Annual return", "{:.2%}"), ("annual_vol", "Annual volatility", "{:.2%}"), ("sharpe", "Sharpe ratio", "{:.3f}"),
               ("active_return", "Active return", "{:.2%}"), ("tracking_error", "Tracking error", "{:.2%}"), ("info_ratio", "Information ratio", "{:.3f}"),
               ("beta", "Beta", "{:.3f}"), ("alpha", "Alpha (annualized)", "{:.2%}"), ("max_drawdown", "Max drawdown", "{:.2%}"),
               ("max_dd_days", "Longest drawdown (days)", "{:,.0f}"), ("win_rate", "Win rate (daily)", "{:.1%}"), ("skew", "Skew", "{:.3f}"),
               ("kurtosis", "Kurtosis", "{:.2f}")]


def render(etf: pd.DataFrame, M: pd.DataFrame, S, funds_used: pd.DataFrame, lib: pd.DataFrame, curve: pd.DataFrame, extra):
    px = etf.sort_values("Date").set_index("Date")
    have = [c for c in px.columns if px[c].notna().sum() > 250]
    if "MBB" not in have:
        st.info("No fund price history is loaded.")
        return
    bench_opts = [t for t in ("AGG", "IEF", "MBB", "TLT", "TIP") if t in have]
    st.caption("Total-return (adjusted close) based. Funds without 250 days of history are hidden. Live data loads every ticker in the "
               "library; the bundled snapshot carries only a handful.")

    # ---------------------------------------------------------------- stats vs benchmark
    st.subheader("Performance and risk vs a benchmark")
    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1])
    pool = [t for t in have if t not in ("LQD",)] or have
    default = [t for t in ("MBB", "VMBS", "GNMA", "JMBS") if t in have][:3]
    chosen = c1.multiselect("Funds", pool, default=default)
    bench = c2.selectbox("Benchmark", bench_opts, index=0)
    win = c3.selectbox("Window", ["1Y", "3Y", "5Y", "All"], index=1)
    rf_mode = c4.selectbox("Risk-free rate", ["0%", "3M T-bill avg", "Manual"], index=0,
                           help="3M T-bill needs the extra FRED series.")
    rf = 0.0
    if rf_mode == "Manual":
        rf = st.number_input("Risk-free (% per year)", 0.0, 10.0, 2.0, 0.25) / 100
    elif rf_mode == "3M T-bill avg":
        if "UST3M" in curve:
            rf = float(curve["UST3M"].iloc[-({"1Y": 252, "3Y": 756, "5Y": 1260, "All": len(curve)}[win]):].mean()) / 100
        else:
            st.warning("3M T-bill not loaded; using 0%.")
    cols = [t for t in dict.fromkeys(chosen + [bench]) if t in have]
    n = {"1Y": 252, "3Y": 756, "5Y": 1260, "All": None}[win]
    if len(cols) >= 2:
        pm = R.perf_metrics(px[cols], bench, rf, n)
        tbl = pd.DataFrame({lab_: [pm.loc[t, k] if k in pm.columns else np.nan for t in cols] for k, lab_, _ in METRIC_ROWS}, index=cols).T
        fmt = {lab_: f for _, lab_, f in METRIC_ROWS}
        tbl = tbl.astype(float)
        sty = tbl.style.format(na_rep="-")
        for rowlab, f in fmt.items():
            sty = sty.format(f, subset=pd.IndexSlice[[rowlab], :], na_rep="-")
        st.dataframe(sty, width="stretch", height=36 * (len(METRIC_ROWS) + 1))
        st.caption(f"{win} window, benchmark {bench}, risk-free {rf:.2%}. Sharpe = (annual return - risk-free) / volatility. Alpha is Jensen's "
                   "alpha vs the benchmark. Win rate = share of days with a positive return. Kurtosis is not excess (normal = 3).")
    else:
        st.info("Pick at least one fund.")

    # ---------------------------------------------------------------- cumulative and calendar returns
    c1, c2 = st.columns(2)
    with c1:
        d0 = st.date_input("Cumulative return from", value=max(px[cols].dropna().index[0], pd.Timestamp("2021-04-28")).date(),
                           min_value=px[cols].dropna().index[0].date(), key="f_cum")
        p = px[cols].dropna().loc[pd.Timestamp(d0):]
        f = go.Figure()
        for i, t in enumerate(cols):
            f.add_scatter(x=p.index, y=p[t] / p[t].iloc[0] - 1, name=t + (" (benchmark)" if t == bench else ""),
                          line=dict(color=GREY if t == bench else LINE_COLS[i % 8], width=2, dash="dash" if t == bench else "solid"))
        f.update_layout(title="Cumulative total return", yaxis_tickformat=".0%")
        st.plotly_chart(_layout(f, 380), width="stretch", key="f_cumfig")
    with c2:
        cr = R.calendar_returns(px[cols].dropna())
        f = go.Figure()
        for i, t in enumerate(cols):
            f.add_bar(x=[str(y) for y in cr.index], y=cr[t], name=t, marker_color=GREY if t == bench else LINE_COLS[i % 8])
        f.update_layout(title="Calendar-year total returns (first and last years are partial)", barmode="group", yaxis_tickformat=".0%", xaxis=dict(type="category"))
        st.plotly_chart(_layout(f, 380), width="stretch", key="f_cal")

    # ---------------------------------------------------------------- AGG composition
    st.subheader("What the benchmark owns: iShares AGG sector weights")
    c1, c2 = st.columns([1, 1.15])
    with c1:
        a = AGG_SECTORS.sort_values("Weight (%)")
        f = go.Figure(go.Bar(x=a["Weight (%)"], y=a.index, orientation="h",
                             marker_color=[ORANGE if s == "MBS passthrough" else NAVY for s in a.index],
                             text=[f"{v:.1f}%" for v in a["Weight (%)"]], textposition="outside"))
        f.update_layout(title="AGG sector weights (%), MBS highlighted", xaxis_range=[0, 55])
        st.plotly_chart(_layout(f, 400, showlegend=False), width="stretch", key="f_agg")
    with c2:
        st.dataframe(AGG_SECTORS.style.format({"Weight (%)": "{:.2f}", "YTM (%)": "{:.2f}", "Mkt value ($B)": "{:,.1f}"}), width="stretch")
        st.caption("Source: SMIF Treasury Allocation report (4/20/2026), p.14, iShares AGG. The index is market-weighted, so agency MBS "
                   "(about a quarter of AGG) brings negative convexity into the benchmark: limited upside when yields fall, more downside when they rise.")

    # ---------------------------------------------------------------- reference table, carry, duration vs vol
    st.subheader("Carry and duration versus risk")
    base = lib[["name", "segment", "duration", "expense", "yield_pct"]].copy()
    ref = REFERENCE[["name", "segment", "duration", "expense"]].copy()
    ref["yield_pct"] = np.nan
    allf = pd.concat([base, ref[~ref.index.isin(base.index)]])
    allf["convexity"] = pd.concat([funds_used["convexity"], REFERENCE["convexity"]])[~pd.concat([funds_used["convexity"], REFERENCE["convexity"]]).index.duplicated()].reindex(allf.index)
    stats = lab.library_stats(etf, M, list(allf.index))
    vol = stats["vol_1y"] if "vol_1y" in stats else pd.Series(dtype=float)
    ct = R.carry_table(allf, vol)
    ct["segment"] = allf["segment"]
    show = ct.dropna(subset=["net_carry"])
    c1, c2, c3 = st.columns(3)
    for col_, key_, title_, ctr in ((c1, "net_carry", "Net carry: yield minus expense (%)", "f_carry"),
                                    (c2, "carry_per_dur", "Net carry per year of duration", "f_cpd"),
                                    (c3, "carry_per_vol", "Net carry per point of 1Y volatility", "f_cpv")):
        d_ = show.dropna(subset=[key_])
        with col_:
            if len(d_):
                f = go.Figure(go.Bar(x=d_.index, y=d_[key_], marker_color=NAVY))
                f.update_layout(title=title_)
                st.plotly_chart(_layout(f, 320, showlegend=False), width="stretch", key=ctr)
            else:
                st.info(f"{title_}: no data yet (needs yield, and for the ratios a duration or price history).")
    cshow = ct[["segment", "yield_pct", "expense_pct", "net_carry", "duration", "vol_pct", "carry_per_dur", "carry_per_vol"]].copy()
    cshow["convexity"] = allf["convexity"]
    cshow.columns = ["Segment", "Yield (%)", "Expense (%)", "Net carry (%)", "Eff. duration", "1Y vol (%)", "Carry / duration", "Carry / vol", "Convexity"]
    st.dataframe(cshow.style.format({"Yield (%)": "{:.2f}", "Expense (%)": "{:.2f}", "Net carry (%)": "{:.2f}", "Eff. duration": "{:.2f}",
                                     "1Y vol (%)": "{:.2f}", "Carry / duration": "{:.2f}", "Carry / vol": "{:.2f}", "Convexity": "{:.2f}"}, na_rep="n/a"),
                 width="stretch", height=380)
    st.caption("Net carry = reported yield minus expense ratio, in %. Yields are typed from different dates and sources (library tab), so treat "
               "the ranking as indicative. Duration and convexity for the Treasury and AGG reference funds come from the SMIF report (p.14).")

    allf["duration"] = pd.to_numeric(allf["duration"], errors="coerce")
    xs = allf["duration"]
    reg = R.duration_vol_regression(xs, vol)
    d = pd.concat([xs, pd.to_numeric(vol, errors="coerce") * 100, allf["segment"]], axis=1, keys=["dur", "vol", "seg"]).dropna()
    if len(d) >= 3:
        f = go.Figure()
        segs = list(dict.fromkeys(d["seg"]))
        for i, s_ in enumerate(segs):
            g = d[d["seg"] == s_]
            f.add_scatter(x=g["dur"], y=g["vol"], mode="markers+text", text=g.index, textposition="top center", name=s_,
                          marker=dict(size=10, color=LINE_COLS[i % 8]))
        if reg:
            xx = np.array([d["dur"].min(), d["dur"].max()])
            f.add_scatter(x=xx, y=reg["intercept"] + reg["slope"] * xx, mode="lines", line=dict(color=GREY, dash="dash"), name="fit")
        f.update_layout(title=(f"Duration vs 1Y volatility (fit: vol = {reg['slope']:.2f} x duration + {reg['intercept']:.2f}, R² = {reg['r2']:.2f}, "
                               f"n = {reg['n']})" if reg else "Duration vs 1Y volatility"), xaxis_title="Effective duration (years)", yaxis_title="1Y volatility (%)")
        st.plotly_chart(_layout(f, 440), width="stretch", key="f_dv")
        st.caption("Funds above the line carry more volatility than their duration alone explains (credit or convexity risk); funds below carry less "
                   "(floating-rate CLOs, short duration). Funds without a typed duration are not plotted.")
    else:
        st.info("Not enough funds with both a duration and price history to fit duration vs volatility yet. Live data loads more.")
