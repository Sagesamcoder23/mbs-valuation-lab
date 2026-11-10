"""Fund-page inputs for the four passive agency MBS ETFs, with sources and as-of dates.

Typed by hand from the issuers' pages (different as-of dates). Items flagged LOW quality
need a fresh check on Bloomberg or the issuer site before they are relied on.
"""
from __future__ import annotations

import pandas as pd

FUNDS = pd.DataFrame(
    {
        "MBB": dict(
            name="iShares MBS ETF", index="Bloomberg U.S. MBS Index", expense=0.0004, aum_b=35.6,
            adv_shares=6_494_959, bid_ask=0.0001, duration=5.66, convexity=-0.11, oas=33.02,
            yield_pct=4.43, quality="HIGH"),
        "VMBS": dict(
            name="Vanguard Mortgage-Backed Securities ETF", index="Bloomberg U.S. MBS Float Adjusted Index",
            expense=0.0003, aum_b=17.1, adv_shares=2_050_000, bid_ask=None, duration=5.66, convexity=-0.11,
            oas=None, yield_pct=4.15, quality="LOW"),
        "SPMB": dict(
            name="SPDR Portfolio Mortgage Backed Bond ETF", index="Bloomberg U.S. MBS Index", expense=0.0004,
            aum_b=7.04, adv_shares=127_550, bid_ask=0.0005, duration=5.71, convexity=-0.11, oas=30.14,
            yield_pct=4.16, quality="LOW"),
        "GNMA": dict(
            name="iShares GNMA Bond ETF", index="Bloomberg Fixed-Rate GNMA MBS Index", expense=0.0010,
            aum_b=0.421, adv_shares=17_038, bid_ask=0.0029, duration=5.71, convexity=-0.58, oas=22.91,
            yield_pct=4.38, quality="HIGH"),
    }
).T

NOTES = {
    "adv_shares": "MBB/GNMA: 30-day average. VMBS: third-party, undated. SPMB: ONE day's exchange volume, likely understated.",
    "duration": "VMBS: no current figure found, set equal to MBB. SPMB: index option-adjusted duration.",
    "convexity": "Only iShares publishes it. VMBS and SPMB set equal to MBB (same index family): ASSUMPTION. Assumed quoted per 100 (Bloomberg convention).",
    "aum_b": "MBB = 389.3mm shares x $91.4552 NAV. VMBS = whole fund incl. Admiral shares.",
    "expense": "GNMA gross 0.11%, net 0.10%. SPMB 0.04% is gross.",
    "yield_pct": "MBB/SPMB/GNMA: 30-day SEC yield. VMBS: trailing distribution yield. Different dates.",
}

SOURCES = pd.DataFrame(
    [
        ("MBB", "Duration / OAS / convexity / 30d volume / bid-ask / expense", "Oct 26, 2026", "https://www.ishares.com/us/products/239465/ishares-mbs-etf?ihpq=true"),
        ("MBB", "Convexity history (-0.43 on Jul 10, 2026)", "Jul 10, 2026", "https://www.blackrock.com/us/partner/products/239465/ishares-mbs-etf"),
        ("VMBS", "Expense ratio / net assets", "Jul 6, 2026", "https://www.mutualfunds.com/etfs/vmbs-vanguard-mortgage-backed-secs-etf/"),
        ("VMBS", "Average duration 5.4 yrs (stale)", "Jun 30, 2025", "https://investor.vanguard.com/etf/profile/performance/vmbs"),
        ("VMBS", "Average daily volume (undated)", "undated", "https://www.sumgrowth.com/etf-profile/invest-in-VMBS-etf.html"),
        ("SPMB", "Index duration / OAS", "Nov 4, 2026", "https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-portfolio-mortgage-backed-bond-index-etf-spmb"),
        ("SPMB", "Volume (one day) / bid-ask / SEC yield", "Aug 20-21, 2026", "https://www.ssga.com/us/en/institutional/etfs/funds/spdr-portfolio-mortgage-backed-bond-etf-spmb"),
        ("SPMB", "AUM", "Sep 10, 2026", "https://www.ssga.com/uk/en_gb/intermediary/etfs/state-street-spdr-portfolio-mortgage-backed-bond-etf-spmb"),
        ("GNMA", "Net assets / duration / OAS / expense", "Jul 30-31, 2026", "https://www.blackrock.com/ae/intermediaries/products/239461/ishares-gnma-bond-etf"),
        ("GNMA", "Convexity / volume / bid-ask", "Jul 17, 2026", "https://www.blackrock.com/us/financial-professionals/products/239461/ishares-gnma-bond-etf"),
    ],
    columns=["Fund", "Fields", "As of", "Source"],
)
