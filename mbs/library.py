"""Securitized ETF library: agency MBS (passive and active), CMBS, multi-sector securitized/ABS, CLOs.

Static fields come from public aggregator pages (etfbeacon, ETFdb, PortfoliosLab, etfcentral, DividendVision,
iShares product brief) read in Nov 2026; as-of dates differ by row and some sources disagree. Nothing here is
vendor-grade: verify on Bloomberg or the issuer page before relying on a number. `None` = not found.
Edit values live in the app (Library tab) or in this file. Price-based stats (returns, vol, drawdown, rate beta)
are computed from price history, not typed.

quality: MED = one recent aggregator figure; LOW = stale, conflicting, or partial; HIGH = issuer page (core four only,
see funds.py).
"""
from __future__ import annotations

import pandas as pd

_COLS = ["name", "issuer", "segment", "style", "expense", "aum_b", "yield_pct", "duration", "inception", "quality", "note"]


def _r(*a):
    return dict(zip(_COLS, a))


_ROWS = {
    # ---- Agency MBS, passive
    "MBB": _r("iShares MBS ETF", "iShares", "Agency MBS", "Index", 0.0004, 35.98, 4.43, 5.66, "2007-03", "HIGH", "Core four: see funds.py"),
    "VMBS": _r("Vanguard Mortgage-Backed Securities ETF", "Vanguard", "Agency MBS", "Index", 0.0003, 15.50, 4.15, 5.66, "2009-11", "LOW", "Duration assumed = MBB (no current figure)"),
    "SPMB": _r("SPDR Portfolio Mortgage Backed Bond ETF", "State Street", "Agency MBS", "Index", 0.0004, 6.99, 4.16, 5.71, "2009-01", "LOW", "Core four: see funds.py"),
    "SMBS": _r("Schwab Mortgage-Backed Securities ETF", "Schwab", "Agency MBS", "Index", 0.0003, None, None, None, "2024-11", "LOW", "AUM not found; launched Nov 2024"),
    "GNMA": _r("iShares GNMA Bond ETF", "iShares", "Agency MBS (GNMA)", "Index", 0.0010, 0.432, 4.38, 5.71, "2012-02", "HIGH", "Net 0.10%, gross 0.11%"),
    "MBSD": _r("FlexShares Disciplined Duration MBS Index Fund", "Northern Trust", "Agency MBS", "Index", 0.0020, 0.093, 4.25, None, "2014-09", "MED", "Duration-managed; small"),
    # ---- Agency MBS, active
    "JMBS": _r("Janus Henderson Mortgage-Backed Securities ETF", "Janus Henderson", "Agency MBS", "Active", 0.0021, 6.33, 5.14, None, "2018-09", "MED", ""),
    "JMTG": _r("JPMorgan Mortgage-Backed Securities ETF", "J.P. Morgan", "Agency MBS", "Active", 0.0037, 6.83, 4.23, None, "2025-06", "MED", "Fast-growing 2026 inflows"),
    "MTBA": _r("Simplify MBS ETF", "Simplify", "Agency MBS", "Active", 0.0028, 0.896, None, None, "2023-11", "MED", "Older pages show 0.15% expense"),
    "MBBA": _r("iShares Mortgage-Backed Securities Active ETF", "iShares", "Agency MBS", "Active", 0.0026, 0.771, None, 6.08, "2026-01", "LOW", "AUM conflicts ($156mm on one page); duration Mar 2025 brief"),
    "DMBS": _r("DoubleLine Mortgage ETF", "DoubleLine", "Agency + non-agency MBS", "Active", 0.0039, 0.690, None, None, None, "MED", ""),
    "JHMB": _r("John Hancock Mortgage-Backed Securities ETF", "John Hancock", "Agency MBS", "Active", 0.0039, 0.195, None, None, None, "MED", ""),
    "PMBS": _r("PIMCO Mortgage-Backed Securities Active ETF", "PIMCO", "Agency MBS", "Active", None, 1.39, 4.94, None, None, "LOW", "AUM/yield from an older page; expense not found"),
    "LMBS": _r("First Trust Low Duration Opportunities ETF", "First Trust", "MBS (low duration)", "Active", None, 6.3, 4.10, None, "2014-11", "LOW", "Expense not found"),
    "MBSF": _r("Regan Floating Rate MBS ETF", "Regan", "Floating-rate MBS", "Active", 0.0049, 0.265, None, None, None, "MED", ""),
    "MBS": _r("Angel Oak Mortgage-Backed Securities ETF", "Angel Oak", "MBS (incl. non-agency)", "Active", 0.0079, 0.193, None, None, None, "MED", ""),
    "OWNS": _r("CCM Affordable Housing MBS ETF", "CCM", "Agency MBS (affordable housing)", "Active", None, 0.111, None, None, None, "LOW", "Expense not found"),
    "FSEC": _r("Fidelity Investment Grade Securitized ETF", "Fidelity", "IG securitized", "Active", None, 4.68, 4.31, None, None, "LOW", "Expense not found; AUM older page"),
    # ---- CMBS / commercial real estate debt
    "CMBS": _r("iShares CMBS ETF", "iShares", "CMBS", "Index", 0.0025, 0.446, None, 3.77, "2012-02", "MED", "Duration Mar 2025 brief"),
    "DCRE": _r("DoubleLine Commercial Real Estate ETF", "DoubleLine", "CRE debt (CLO/CMBS)", "Active", 0.0039, 0.433, None, None, None, "MED", ""),
    # ---- Multi-sector securitized and ABS
    "SECU": _r("iShares Securitized Income Active ETF", "iShares", "Multi-sector securitized", "Active", 0.0040, 0.719, 6.27, 3.38, "2026-01", "LOW", "AUM/yield from an older page"),
    "DSCO": _r("DoubleLine Securitized Credit ETF", "DoubleLine", "Multi-sector securitized", "Active", 0.0050, 0.239, 5.47, None, "2026-02", "MED", "Converted from mutual fund Feb 2026"),
    "JSI": _r("Janus Henderson Securitized Income ETF", "Janus Henderson", "Multi-sector securitized", "Active", 0.0051, 1.54, None, None, None, "MED", ""),
    "SECR": _r("NYLI MacKay Securitized Income ETF", "New York Life", "Multi-sector securitized", "Active", 0.0040, 0.164, None, None, None, "MED", ""),
    "VABS": _r("Virtus Newfleet Securitized Income ETF", "Virtus", "ABS / MBS", "Active", 0.0039, 0.114, 5.06, None, "2021-02", "MED", ""),
    "JABS": _r("Janus Henderson Asset-Backed Securities ETF", "Janus Henderson", "ABS", "Active", None, 0.178, None, None, None, "LOW", "Expense not found"),
    "PRAB": _r("State Street IG Public & Private ABS ETF", "State Street", "ABS", "Active", 0.0039, 0.025, None, None, "2026-03", "LOW", "Very new and small"),
    "OOSP": _r("Obra Opportunistic Structured Products ETF", "Obra", "Structured products", "Active", 0.0138, 0.150, None, None, None, "MED", "High cost"),
    # ---- CLO, AAA
    "JAAA": _r("Janus Henderson AAA CLO ETF", "Janus Henderson", "CLO AAA", "Active", 0.0021, 29.1, 4.74, None, None, "MED", "AUM $26.7-29.1B by source"),
    "PAAA": _r("PGIM AAA CLO ETF", "PGIM", "CLO AAA", "Active", 0.0019, 10.7, 4.75, None, None, "MED", ""),
    "CLOA": _r("iShares AAA CLO Active ETF", "iShares", "CLO AAA", "Active", 0.0020, 2.77, 4.53, 0.07, "2023-01", "MED", "Duration Mar 2025 brief"),
    "ACLO": _r("TCW AAA CLO ETF", "TCW", "CLO AAA", "Active", 0.0020, 0.516, 4.52, None, None, "MED", ""),
    "RAAR": _r("Reckoner Yield Enhanced AAA CLO Reinvesting ETF", "Reckoner", "CLO AAA", "Active", 0.0040, None, None, None, None, "LOW", "Net expense; new fund"),
    "RAAY": _r("Reckoner Yield Enhanced AAA CLO Annual ETF", "Reckoner", "CLO AAA", "Active", 0.0035, None, None, None, None, "LOW", "Net expense; new fund"),
    # ---- CLO, mezzanine
    "JBBB": _r("Janus Henderson B-BBB CLO ETF", "Janus Henderson", "CLO BBB-B", "Active", None, 1.73, None, None, None, "LOW", "AUM Apr 2025; expense not found"),
    "CLOZ": _r("Eldridge BBB-B CLO ETF", "Eldridge", "CLO BBB-B", "Active", 0.0051, 0.778, 6.32, None, None, "MED", ""),
    "BCLO": _r("iShares BBB-B CLO Active ETF", "iShares", "CLO BBB-B", "Active", 0.0045, None, None, 0.04, None, "MED", "Duration Mar 2025 brief"),
    "RCLR": _r("Reckoner BBB-B CLO Reinvesting ETF", "Reckoner", "CLO BBB-B", "Active", 0.0060, None, None, None, None, "LOW", "Net expense; new fund"),
    "RCLY": _r("Reckoner BBB-B CLO Annual ETF", "Reckoner", "CLO BBB-B", "Active", 0.0055, None, None, None, None, "LOW", "Net expense; new fund"),
}

LIBRARY = pd.DataFrame(_ROWS).T
for c in ("expense", "aum_b", "yield_pct", "duration"):
    LIBRARY[c] = pd.to_numeric(LIBRARY[c], errors="coerce")
LIBRARY.index.name = "ticker"

SEGMENTS = sorted(LIBRARY["segment"].unique())
SOURCES = [
    ("etfbeacon Mortgage ETFs list (expense, AUM, price; consistent with Nov 2026 prices)", "https://etfbeacon.com/type/mortgage"),
    ("iShares securitized product brief (durations as of Mar 2025)", "https://www.ishares.com/us/literature/product-brief/ishares-securitized-bond-etfs-product-brief.pdf"),
    ("PortfoliosLab Mortgage-Backed Securities category", "https://portfolioslab.com/screener/etf/category/mortgage-backed-securities?page=1"),
    ("DividendVision CLO ETFs", "https://www.dividendvision.com/best/clo-etfs"),
    ("etfcentral comparisons (AUM, inception, expense)", "https://www.etfcentral.com/compare-etfs/DSCO-vs-MBBA"),
    ("ETFdb (VMBS, CMBS pages)", "https://etfdb.com/etf/VMBS/"),
]

# ---- Treasury / aggregate reference funds (from the SMIF Treasury Allocation report, 4/20/2026, p.14)
REFERENCE = pd.DataFrame({
    "SHY": ("iShares 1-3 Year Treasury", "Treasury", 1.83, 0.05, 0.0015),
    "IEI": ("iShares 3-7 Year Treasury", "Treasury", 4.38, 0.24, 0.0015),
    "IEF": ("iShares 7-10 Year Treasury", "Treasury", 7.48, 0.69, 0.0015),
    "TLH": ("iShares 10-20 Year Treasury", "Treasury", 11.73, 1.65, 0.0015),
    "TLT": ("iShares 20+ Year Treasury", "Treasury", 15.97, 3.40, 0.0015),
    "VGIT": ("Vanguard Intermediate Treasury", "Treasury", 5.30, 0.38, 0.0004),
    "VGLT": ("Vanguard Long-Term Treasury", "Treasury", 13.72, 2.44, 0.0004),
    "TIP": ("iShares TIPS Bond", "TIPS", 6.84, 0.61, 0.0019),
    "AGG": ("iShares US Aggregate (benchmark)", "Aggregate", 6.04, 0.54, 0.0003),
}, index=["name", "segment", "duration", "convexity", "expense"]).T
for c in ("duration", "convexity", "expense"):
    REFERENCE[c] = pd.to_numeric(REFERENCE[c])
REFERENCE.index.name = "ticker"

# AGG sector composition (SMIF report p.14, iShares AGG; yields and market values as of the report date)
AGG_SECTORS = pd.DataFrame(
    [("Treasury", 46.04, "AA+", 3.85, 64.485), ("Agency", 0.54, "AA+/AA", 3.87, 0.759), ("Local authority", 0.58, "AA/AA-", 4.65, 0.806),
     ("Sovereign", 1.06, "BBB+/BBB", 5.13, 1.484), ("Supranational", 0.93, "AAA/AA+", 3.73, 1.301), ("Industrial", 14.26, "A-/BBB+", 4.83, 19.971),
     ("Utility", 2.45, "A-/BBB+", 4.97, 3.433), ("Financial institutions", 8.01, "A/A-", 4.77, 11.220), ("MBS passthrough", 23.70, "NR", 4.51, 33.200),
     ("ABS", 0.44, "AAA/AA+", 4.14, 0.621), ("CMBS", 1.40, "AAA/AA+", 4.27, 1.965), ("Cash", 0.59, "NA", 3.68, 0.829)],
    columns=["Sector", "Weight (%)", "Credit quality", "YTM (%)", "Mkt value ($B)"]).set_index("Sector")

ALL_FUND_TICKERS = sorted(set(LIBRARY.index) | set(REFERENCE.index) | {"LQD", "VTIP"})
