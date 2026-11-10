"""Rates context tab: curve evolution, spreads, real yields, MOVE, GARCH, Fed balance sheet."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from . import lab, rates as R

NAVY, ORANGE, GREY, LIGHT, TEAL = "#1A1A1A", "#E0A300", "#7F7F7F", "#BFBFBF", "#8C2D19"
LINE_COLS = [NAVY, ORANGE, TEAL, GREY, "#8064A2"]


def _layout(fig, h=340, **kw):
    fig.update_layout(height=h, margin=dict(t=44, b=30, l=10, r=10), legend=dict(orientation="h", y=-0.22), **kw)
    return fig


@st.cache_data(show_spinner="Fitting GARCH(1,1) by tenor...")
def _garch(curve: pd.DataFrame):
    return R.garch_by_tenor(curve)


def _need(extra, cols, what):
    if extra is None or not all(c in extra.columns for c in cols):
        st.info(f"{what} needs FRED series that are not loaded ({', '.join(cols)}). Use Live data, or run "
                "`python scripts/fetch_data.py` once and commit `data/rates_extra.csv`.")
        return False
    return True


def render(curve: pd.DataFrame, extra: pd.DataFrame | None, extra_src: str, macro: pd.DataFrame, etf: pd.DataFrame,
           M: pd.DataFrame, S, shade_z, sig_color):
    ex = None
    if extra is not None:
        ex = extra.copy()
        ex["Date"] = pd.to_datetime(ex["Date"])
        ex = ex.set_index("Date").sort_index()
    labels = {c: R.CURVE_COLS[c][0] for c in curve.columns}
    last = curve.index[-1]
    st.caption(f"Treasury data through {last:%b %d, %Y}. Extra FRED series: "
               f"{'live' if extra_src == 'live' else 'bundled snapshot' if extra_src == 'snapshot' else 'not loaded'}.")

    # ---------------------------------------------------------------- curve evolution
    st.subheader("Treasury curve evolution")
    mode = st.radio("View", ["Compare dates", "Scrub through time"], horizontal=True, label_visibility="collapsed")
    xlab = [labels[c] for c in curve.columns]
    if mode == "Compare dates":
        defaults = [last, last - pd.DateOffset(months=6), last - pd.DateOffset(years=1), last - pd.DateOffset(months=18)]
        cols = st.columns(4)
        dates = [cols[i].date_input(f"Date {i + 1}", value=defaults[i].date(), min_value=curve.index[0].date(),
                                    max_value=last.date(), key=f"ce_d{i}") for i in range(4)]
        f = go.Figure()
        rows = {}
        for i, d in enumerate(dates):
            cv = R.curve_on(curve, d)
            rows[f"{pd.Timestamp(d):%b %d, %Y}"] = cv.reindex(curve.columns).values
            f.add_scatter(x=xlab, y=cv.reindex(curve.columns).values, mode="lines+markers", name=f"{pd.Timestamp(d):%b %d, %Y}",
                          line=dict(color=LINE_COLS[i], width=3 if i == 0 else 2, dash="solid" if i == 0 else "dash"), connectgaps=True)
        f.update_layout(title="Treasury yield curve on four dates", yaxis_title="yield (%)", xaxis=dict(type="category"))
        c1, c2 = st.columns([1.4, 1])
        c1.plotly_chart(_layout(f, 380), width="stretch", key="r_ce")
        tbl = pd.DataFrame(rows, index=xlab)
        chg = (tbl.iloc[:, 0:1].values - tbl.iloc[:, 1:].values) * 100
        f2 = go.Figure()
        for j in range(chg.shape[1]):
            f2.add_bar(x=xlab, y=chg[:, j], name=f"vs {tbl.columns[j + 1]}", marker_color=LINE_COLS[j + 1])
        f2.update_layout(title=f"Change from each date to {tbl.columns[0]} (bp)", barmode="group", xaxis=dict(type="category"))
        c2.plotly_chart(_layout(f2, 380), width="stretch", key="r_cechg")
        st.dataframe(tbl.T.style.format("{:.2f}", na_rep="n/a"), width="stretch")
    else:
        step = st.selectbox("Step", ["Monthly", "Weekly"], index=0)
        idx = curve.dropna(subset=["UST10"]).resample("ME" if step == "Monthly" else "W-FRI").last().dropna(how="all").index
        idx = idx[idx >= curve.index[0]]
        ymin, ymax = float(curve.min().min()) - 0.2, float(curve.max().max()) + 0.2
        trail = st.slider("Faded trail (prior curves shown)", 0, 12, 6)
        frames, k0 = [], len(idx) - 1
        for k, d in enumerate(idx):
            data = [go.Scatter(x=xlab, y=curve.loc[:d].iloc[-1].reindex(curve.columns).values, mode="lines+markers",
                               line=dict(color=ORANGE, width=3), name=f"{d:%b %Y}")]
            for j in range(1, trail + 1):
                if k - j >= 0:
                    data.append(go.Scatter(x=xlab, y=curve.loc[:idx[k - j]].iloc[-1].reindex(curve.columns).values, mode="lines",
                                           line=dict(color=NAVY, width=1), opacity=max(0.08, 0.5 - j * 0.04), showlegend=False))
            frames.append(go.Frame(data=data, name=f"{d:%Y-%m-%d}", traces=list(range(len(data)))))
        f = go.Figure(data=frames[k0].data, frames=frames)
        f.update_layout(
            title="Yield curve through time (drag the slider or press play)", yaxis=dict(range=[ymin, ymax], title="yield (%)"),
            xaxis=dict(type="category"), height=470, margin=dict(t=44, b=70, l=10, r=10), showlegend=False,
            updatemenus=[dict(type="buttons", x=0.0, y=-0.12, direction="left",
                              buttons=[dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=140, redraw=True), fromcurrent=True)]),
                                       dict(label="Pause", method="animate", args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
            sliders=[dict(active=k0, x=0.12, len=0.88, y=-0.05, currentvalue=dict(prefix="Date: "),
                          steps=[dict(label=fr.name, method="animate", args=[[fr.name], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                                 for fr in frames])])
        st.plotly_chart(f, width="stretch", key="r_scrub")

    # ---------------------------------------------------------------- spreads and yield history
    st.subheader("Curve spreads and yield history")
    sp = R.spreads(curve)
    c1, c2 = st.columns(2)
    with c1:
        yrs = st.select_slider("History", ["1Y", "2Y", "3Y", "5Y", "All"], value="3Y", key="r_hist")
        n = {"1Y": 252, "2Y": 504, "3Y": 756, "5Y": 1260, "All": None}[yrs]
        sc = sp if n is None else sp.iloc[-n:]
        f = go.Figure()
        for i, c in enumerate([c for c in ("2s10s", "5s30s", "2s5s10s fly") if c in sc]):
            f.add_scatter(x=sc.index, y=sc[c], name=c, line=dict(color=LINE_COLS[i], width=2))
        f.add_hline(y=0, line=dict(color=LIGHT, dash="dot"))
        f.update_layout(title="Curve spreads and 2-5-10 butterfly (bps)", yaxis_title="bps")
        st.plotly_chart(_layout(f), width="stretch", key="r_spr")
    with c2:
        f = go.Figure()
        yc = curve if n is None else curve.iloc[-n:]
        for i, c in enumerate([c for c in ("UST2", "UST5", "UST10") if c in yc]):
            f.add_scatter(x=yc.index, y=yc[c], name=labels[c], line=dict(color=LINE_COLS[i], width=2))
        f.update_layout(title="2Y, 5Y and 10Y yields (%)", yaxis_title="%")
        st.plotly_chart(_layout(f), width="stretch", key="r_y")
    pick = st.radio("Spread z-score and percentile", list(sp.columns), horizontal=True, key="r_sp_pick")
    zt = lab.zp_table(sp[pick], S)
    st.dataframe(zt.style.format({"Obs": "{:,.0f}", "Average": "{:.1f}", "StdDev": "{:.1f}", "Min": "{:.0f}", "Max": "{:.0f}", "Current": "{:.1f}",
                                  "Z": "{:+.2f}", "Percentile": "{:.0%}"}).map(shade_z, subset=["Z"]).map(sig_color, subset=["Signal"]),
                 width="stretch")
    st.caption("Butterfly = 2 x 5Y - 2Y - 10Y. A negative butterfly means the 5Y belly yields less than the average of the wings (rich belly).")

    # ---------------------------------------------------------------- MOVE vs slope, AGG vs 10Y
    c1, c2 = st.columns(2)
    with c1:
        slope = (curve["UST10"] - curve["UST3M"]) * 100 if "UST3M" in curve else (curve["UST10"] - curve["UST2"]) * 100
        slope_name = "10Y-3M (bps)" if "UST3M" in curve else "10Y-2Y (bps)"
        mv = M["move"].dropna()
        start = st.date_input("MOVE vs slope: start", value=(last - pd.DateOffset(years=1)).date(), key="r_mv_start")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("MOVE index", slope_name))
        mm, ss_ = mv.loc[pd.Timestamp(start):], slope.loc[pd.Timestamp(start):]
        fig.add_scatter(x=mm.index, y=mm, line=dict(color=ORANGE, width=2), name="MOVE", row=1, col=1)
        fig.add_scatter(x=ss_.index, y=ss_, line=dict(color=NAVY, width=2), name=slope_name, row=2, col=1)
        fig.update_layout(title="MOVE index vs curve slope (two panels, one axis each)", showlegend=False)
        st.plotly_chart(_layout(fig, 420), width="stretch", key="r_move")
    with c2:
        if "AGG" in etf.columns:
            a = etf.set_index("Date")["AGG"].dropna()
            a0 = st.date_input("AGG vs 10Y: start", value=pd.Timestamp("2021-01-04").date(), min_value=a.index[0].date(), key="r_agg_start")
            a = a.loc[pd.Timestamp(a0):]
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("AGG cumulative return", "10Y yield (%)"))
            fig.add_scatter(x=a.index, y=a / a.iloc[0] - 1, line=dict(color=NAVY, width=2), name="AGG", row=1, col=1)
            y10 = curve["UST10"].loc[pd.Timestamp(a0):]
            fig.add_scatter(x=y10.index, y=y10, line=dict(color=ORANGE, width=2), name="10Y", row=2, col=1)
            fig.update_yaxes(tickformat=".0%", row=1, col=1)
            fig.update_layout(title="AGG total return vs the 10Y yield", showlegend=False)
            st.plotly_chart(_layout(fig, 420), width="stretch", key="r_agg")
        else:
            st.info("AGG prices are not in the bundled snapshot. Use Live data (or run scripts/fetch_data.py) to load AGG.")

    # ---------------------------------------------------------------- real yields, breakevens, economy
    st.subheader("Real yields, inflation and the economy")
    c1, c2 = st.columns(2)
    with c1:
        if _need(extra, ["REAL5", "REAL10"], "Real yields"):
            e = ex.loc[pd.Timestamp(last - pd.DateOffset(years=3)):]
            f = go.Figure()
            for i, (c, nm) in enumerate((("REAL5", "5Y real"), ("REAL10", "10Y real"), ("BE5", "5Y breakeven"), ("BE10", "10Y breakeven"))):
                if c in e:
                    f.add_scatter(x=e.index, y=e[c], name=nm, line=dict(color=LINE_COLS[i], width=2, dash="dot" if "BE" in c else "solid"))
            f.update_layout(title="TIPS real yields and breakeven inflation (%)", yaxis_title="%")
            st.plotly_chart(_layout(f), width="stretch", key="r_real")
    with c2:
        if _need(extra, ["CORECPI", "UNRATE", "FEDFUNDS"], "The economic profile"):
            e = ex.copy()
            cpi = e["CORECPI"].dropna()
            cpi_yoy = (cpi / cpi.shift(12) - 1) * 100
            f = go.Figure()
            f.add_scatter(x=cpi_yoy.index, y=cpi_yoy, name="Core CPI YoY", line=dict(color=ORANGE, width=2))
            u = e["UNRATE"].dropna()
            f.add_scatter(x=u.index, y=u, name="Unemployment", line=dict(color=NAVY, width=2))
            ff = e["FEDFUNDS"].dropna()
            f.add_scatter(x=ff.index, y=ff, name="Fed funds", line=dict(color=TEAL, width=2))
            f.update_xaxes(range=[last - pd.DateOffset(years=5), last])
            f.update_layout(title="Core CPI YoY, unemployment and Fed funds (%)", yaxis_title="%")
            st.plotly_chart(_layout(f), width="stretch", key="r_econ")
    c1, c2 = st.columns(2)
    with c1:
        if _need(extra, ["WALCL"], "The Fed balance sheet"):
            w = ex["WALCL"].dropna() / 1e6
            w = w.loc[pd.Timestamp(last - pd.DateOffset(years=3)):]
            f = go.Figure(go.Scatter(x=w.index, y=w, line=dict(color=NAVY, width=2)))
            f.update_layout(title="Fed balance sheet (trillions USD)", yaxis_title="$T")
            st.plotly_chart(_layout(f, 300), width="stretch", key="r_bs")
    with c2:
        if _need(extra, ["GDPNOW"], "GDPNow"):
            g = ex["GDPNOW"].dropna()
            g = g.loc[pd.Timestamp(last - pd.DateOffset(years=2)):]
            f = go.Figure(go.Scatter(x=g.index, y=g, line=dict(color=ORANGE, width=2)))
            f.update_layout(title="Atlanta Fed GDPNow estimate (% annualized)", yaxis_title="%")
            st.plotly_chart(_layout(f, 300), width="stretch", key="r_gdp")

    # ---------------------------------------------------------------- volatility
    st.subheader("Rate volatility by tenor")
    g = _garch(curve)
    c1, c2 = st.columns(2)
    with c1:
        t = g["table"]
        f = go.Figure()
        f.add_bar(x=t.index, y=t["current"], name="GARCH vol now (bp/yr)", marker_color=NAVY)
        f.add_scatter(x=t.index, y=t["mean"], name="All-time mean", mode="markers", marker=dict(color=ORANGE, size=11, symbol="diamond"))
        f.update_layout(title="Current GARCH(1,1) volatility by tenor (bp/yr)", yaxis_title="bp/yr")
        st.plotly_chart(_layout(f, 340), width="stretch", key="r_garch")
    with c2:
        st.dataframe(t.rename(columns={"current": "Vol now (bp/yr)", "percentile": "Percentile vs history", "mean": "All-time mean",
                                       "alpha": "α", "beta": "β", "persistence": "α+β"})
                     .style.format({"Vol now (bp/yr)": "{:.1f}", "Percentile vs history": "{:.0%}", "All-time mean": "{:.1f}",
                                    "α": "{:.3f}", "β": "{:.3f}", "α+β": "{:.3f}"}), width="stretch")
        st.caption("Zero-mean Gaussian GARCH(1,1) on daily yield changes (bp), fitted by quasi-maximum likelihood over all history. "
                   "α+β near 1 means volatility shocks fade slowly.")
    c1, c2 = st.columns(2)
    with c1:
        p = g["paths"].loc[pd.Timestamp(last - pd.DateOffset(years=2)):]
        f = go.Figure()
        for i, c in enumerate(p.columns):
            f.add_scatter(x=p.index, y=p[c], name=c, line=dict(color=LINE_COLS[i % 5], width=2))
        f.update_layout(title="GARCH conditional volatility, last 2 years (bp/yr)", yaxis_title="bp/yr")
        st.plotly_chart(_layout(f), width="stretch", key="r_gpath")
    with c2:
        win = st.select_slider("Rolling window (trading days)", [21, 42, 63, 126], value=63, key="r_rv")
        rv = R.rolling_vol(curve, win).loc[pd.Timestamp(last - pd.DateOffset(years=2)):]
        f = go.Figure()
        for i, c in enumerate(rv.columns):
            f.add_scatter(x=rv.index, y=rv[c], name=c, line=dict(color=LINE_COLS[i % 5], width=2))
        f.update_layout(title=f"Rolling {win}-day realized volatility by tenor (bp/yr)", yaxis_title="bp/yr")
        st.plotly_chart(_layout(f), width="stretch", key="r_rvol")

    # ---------------------------------------------------------------- Fed balance sheet correlations
    st.subheader("Macro variables vs the Fed balance sheet")
    if _need(extra, ["WALCL"], "The Fed correlation table"):
        daily = pd.DataFrame({"10Y yield": curve["UST10"], "2s10s": (curve["UST10"] - curve["UST2"]) * 100})
        for c, nm in (("HY_OAS", "HY spread"), ("VIX", "VIX"), ("BE10", "10Y breakeven")):
            if c in ex:
                daily[nm] = ex[c]
        if "M2" in ex:
            daily["M2"] = ex["M2"]
        fc = R.fed_corr(daily, ex["WALCL"])
        st.dataframe(fc.style.format("{:+.2f}", na_rep="n/a").map(shade_z), width="stretch")
        n = fc.attrs["n"]
        st.caption("Correlation of weekly first differences with the change in Fed total assets. QE windows (assumed): Nov 2010 to Oct 2014 and "
                   "Mar 2020 to Mar 2022. QT windows (assumed): Oct 2017 to Jul 2019 and Jun 2022 to Nov 2025. Weekly observations: "
                   f"full {n['Full period']}, QE {n['QE periods']}, QT {n['QT periods']}. Correlation is not causation, and slow-moving "
                   "series such as M2 mechanically correlate with a trending balance sheet.")
