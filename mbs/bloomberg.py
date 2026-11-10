"""Bring Bloomberg (or any vendor) exports into the model. Nothing is stored on disk; the app keeps the
result in session memory only. Do not commit vendor data to a public repo (licensing)."""
from __future__ import annotations

import io

import pandas as pd

from .data import MACRO_COLS

TARGETS = ["(ignore)"] + MACRO_COLS
ETF_COLS = ["MBB", "VMBS", "SPMB", "GNMA", "IEF", "LQD"]

TEMPLATE_CSV = (
    "Date,MBS_OAS,IG_OAS,MOVE\n"
    "2026-11-06,31.5,93,92.8\n"
    "2026-11-09,32.0,91,86.0\n"
)


def read_table(file) -> pd.DataFrame:
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig", errors="replace")
    df = pd.read_csv(io.StringIO(raw))
    df.columns = [str(c).strip() for c in df.columns]
    return df


def guess_mapping(cols: list[str]) -> dict[str, str]:
    """Best-guess target for each uploaded column by name."""
    out = {}
    for c in cols:
        k = c.lower().replace(" ", "").replace("_", "")
        if k.startswith("date"):
            out[c] = "Date"
        elif "mbs" in k and "oas" in k or k in ("lumsoas", "mbsoas", "oas"):
            out[c] = "MBS_OAS"
        elif "ig" in k and "oas" in k or "corp" in k and "oas" in k:
            out[c] = "IG_OAS"
        elif "move" in k:
            out[c] = "MOVE"
        else:
            hit = next((t for t in MACRO_COLS if t.lower() == k), None)
            out[c] = hit or "(ignore)"
    return out


def apply_mapping(df: pd.DataFrame, mapping: dict[str, str], date_col: str, oas_units: str = "bps") -> pd.DataFrame:
    """Return a Date-indexed frame with the mapped model columns. OAS in percent is converted to bps."""
    chosen = {c: t for c, t in mapping.items() if t not in ("(ignore)", "Date") and c != date_col}
    if len(set(chosen.values())) != len(chosen):
        raise ValueError("Two uploaded columns are mapped to the same model field.")
    out = pd.DataFrame({t: pd.to_numeric(df[c], errors="coerce") for c, t in chosen.items()})
    out.index = pd.to_datetime(df[date_col], errors="coerce")
    out = out[out.index.notna()].sort_index()
    out = out[~out.index.duplicated(keep="last")].dropna(how="all")
    if oas_units == "percent":
        for c in ("MBS_OAS", "IG_OAS"):
            if c in out:
                out[c] = out[c] * 100.0
    return out


def merge_macro(macro: pd.DataFrame, upload: pd.DataFrame) -> pd.DataFrame:
    """Override (or add) uploaded columns by date; dates not in the base series are appended. Values the
    upload leaves blank keep the base value."""
    base = macro.copy()
    base["Date"] = pd.to_datetime(base["Date"])
    base = base.set_index("Date")
    cols = list(dict.fromkeys(list(base.columns) + list(upload.columns)))
    idx = base.index.union(upload.index)
    out = base.reindex(idx).reindex(columns=cols)
    for c in upload.columns:
        out[c] = upload[c].reindex(idx).combine_first(out[c])
    out = out.sort_index()
    out.index.name = "Date"
    return out.reset_index()[["Date"] + [c for c in cols if c != "Date"]]


def merge_prices(etf: pd.DataFrame, upload: pd.DataFrame) -> pd.DataFrame:
    base = etf.copy()
    base["Date"] = pd.to_datetime(base["Date"])
    base = base.set_index("Date")
    idx = base.index.union(upload.index)
    out = base.reindex(idx)
    for c in upload.columns:
        out[c] = upload[c].reindex(idx).combine_first(out[c] if c in out else pd.Series(index=idx, dtype=float))
    out.index.name = "Date"
    return out.sort_index().reset_index()
