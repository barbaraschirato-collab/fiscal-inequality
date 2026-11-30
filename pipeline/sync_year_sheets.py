"""
sync_year_sheets.py
─────────────────────────────────────────────────────────────────────────────
Detects per-year sheets that no longer match the Data sheet of a country file
and, with --apply, rewrites them from Data.

Found in the September 2026 audit: in ITA_1994_2024_Extended.xlsx the sheets
1996, 1997, 1998, 2004, 2007, 2011, 2012 and 2013 still hold an older version
of the measures (different Measure text, category and impact in the same row
positions) while the Data sheet holds the corrected version. The v2 columns
could therefore not be matched for 188 year-sheet rows. The Data sheet is the
canonical source; the year sheets are convenience copies.

    python sync_year_sheets.py                 # report only, all countries
    python sync_year_sheets.py --apply --countries ITA
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil

import openpyxl
import pandas as pd

from run_motivation_v2 import EXCEL_OUT, COUNTRY_GLOB
from motivation_v2 import _clean

SKIP = {"Data", "Dictionary", "Seed Validation"}


def stale_sheets(path: str) -> list[tuple[str, int, int]]:
    xl = pd.read_excel(path, sheet_name=None)
    data = xl["Data"]
    out = []
    for name, df in xl.items():
        if name in SKIP or "Measure" not in df or not name.isdigit():
            continue
        d = data[data["Year"].astype(str) == name]
        ys = set(df["Measure"].dropna().map(_clean))
        ds = set(d["Measure"].dropna().map(_clean))
        n_bad = len(ys - ds)
        if n_bad or len(df) != len(d):
            out.append((name, n_bad, len(df)))
    return out


def rewrite(path: str, sheets: list[str]) -> None:
    bak = path + ".pre_sync.bak"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    data = pd.read_excel(path, sheet_name="Data")
    wb = openpyxl.load_workbook(path)
    for name in sheets:
        ws = wb[name]
        header = [c.value for c in ws[1]]
        rows = data[data["Year"].astype(str) == name]
        ws.delete_rows(2, ws.max_row)
        for i, (_, r) in enumerate(rows.iterrows(), start=2):
            for j, col in enumerate(header, start=1):
                if col is None or col not in rows.columns:
                    continue
                v = r[col]
                ws.cell(row=i, column=j, value=None if pd.isna(v) else
                        (v.item() if hasattr(v, "item") else v))
    wb.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--countries", nargs="*")
    args = ap.parse_args()

    files = [f for f in sorted(glob.glob(os.path.join(EXCEL_OUT, COUNTRY_GLOB)))
             if not os.path.basename(f).startswith("~$")]
    if args.countries:
        want = {c.upper() for c in args.countries}
        files = [f for f in files if os.path.basename(f)[:3].upper() in want]

    for path in files:
        code = os.path.basename(path)[:3]
        st = stale_sheets(path)
        if not st:
            print(f"{code}: all year sheets match Data")
            continue
        print(f"{code}: {len(st)} stale sheets -> " +
              ", ".join(f"{n} ({b}/{k} rows differ)" for n, b, k in st))
        if args.apply:
            rewrite(path, [n for n, _, _ in st])
            print(f"{code}: rewritten from Data (backup: .pre_sync.bak)")


if __name__ == "__main__":
    main()
