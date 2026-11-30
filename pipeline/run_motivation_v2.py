"""
run_motivation_v2.py
─────────────────────────────────────────────────────────────────────────────
Driver for the motivation taxonomy v2 as a SEPARATE pass over stored records.

Since extraction v3 the pipeline codes motivation v2 inside the extraction call
(extraction.py + motivation_v2.code_motivation_inline), so new measures need no
separate pass. This script is kept to RE-CODE existing files, e.g. under a revised
codebook, without repeating the extraction (run_full_pipeline.py --stages recode_motivation).

  1. reads every COUNTRYCODE_1994_2024_Extended.xlsx in "Excel Output"
  2. classifies each measure (rules, or rules + Claude)
  3. appends the v2 columns to the Data sheet and to every per-year sheet,
     in place, leaving all existing columns untouched
  4. writes a long crosswalk CSV (Country, Year, Measure + v2 fields)
  5. merges the same columns into the 12-country master file
  6. prints the diagnostics report

Examples
────────
    # free, offline, no API key: deterministic pass only
    python run_motivation_v2.py --mode rules

    # full pass
    set ANTHROPIC_API_KEY=...
    python run_motivation_v2.py --mode both

    # one country, dry run (nothing written)
    python run_motivation_v2.py --mode rules --countries ESP --dry-run
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import glob

import pandas as pd

from motivation_v2 import (
    MOTIVATION_V2_COLS,
    MODEL_V2,
    classify_dataframe,
    print_v2_report,
    _clean,
)

# ── paths ────────────────────────────────────────────────────────────────────
HERE        = os.path.dirname(os.path.abspath(__file__))
ROOT        = os.environ.get("AFG_ROOT", HERE)
EXCEL_OUT   = os.path.join(ROOT, "Excel Output")
CROSS_DIR   = os.path.join(ROOT, "Cross-Country Files")
# The file names can be overridden (run_full_pipeline.py points them to the files the
# release reads: *_1994_2024_Extended_v2.xlsx and the _v2 master).
MASTER      = os.path.join(CROSS_DIR, os.environ.get(
    "FPI_MASTER_NAME", "Fiscal_Dataset_2004_2024_Extended_Corrected_12_countries.xlsx"))
CROSSWALK   = os.path.join(CROSS_DIR, "motivation_v2_crosswalk.csv")
CKPT_DIR    = os.path.join(EXCEL_OUT, "v2_checkpoints")

COUNTRY_GLOB = os.environ.get("FPI_COUNTRY_GLOB", "*_1994_2024_Extended.xlsx")
KEY = ["Country", "Year", "Measure"]


# ═════════════════════════════════════════════════════════════════════════════
# Excel writing: append columns in place, preserving everything else
# ═════════════════════════════════════════════════════════════════════════════

def _header_map(ws) -> dict[str, int]:
    return {
        str(c.value).strip(): c.column
        for c in next(ws.iter_rows(min_row=1, max_row=1))
        if c.value is not None
    }


def append_v2_columns(path: str, recs: dict[tuple, list[dict]], backup: bool = True) -> int:
    """
    Append MOTIVATION_V2_COLS to every sheet of `path` that has both a
    'Measure' and a 'motivation_category' header. Rows are matched on
    (Year, Measure); repeats of the same key are consumed in sheet order.
    Returns the number of cells-rows written.
    """
    import openpyxl

    if backup:
        bak = path + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(path, bak)

    wb = openpyxl.load_workbook(path)
    written = 0

    for ws in wb.worksheets:
        if ws.max_row < 2:
            continue
        hdr = _header_map(ws)
        if "Measure" not in hdr or "motivation_category" not in hdr:
            continue

        # existing v2 columns are overwritten, not duplicated
        col_of: dict[str, int] = {}
        next_col = ws.max_column + 1
        for name in MOTIVATION_V2_COLS:
            if name in hdr:
                col_of[name] = hdr[name]
            else:
                col_of[name] = next_col
                ws.cell(row=1, column=next_col, value=name)
                next_col += 1

        queue = {k: list(v) for k, v in recs.items()}
        c_year = hdr.get("Year")
        c_meas = hdr["Measure"]

        for r in range(2, ws.max_row + 1):
            meas = _clean(ws.cell(row=r, column=c_meas).value)
            if not meas:
                continue
            yr = _clean(ws.cell(row=r, column=c_year).value) if c_year else ""
            key = (yr, meas[:120])
            bucket = queue.get(key)
            if not bucket:
                continue
            rec = bucket.pop(0)
            for name in MOTIVATION_V2_COLS:
                ws.cell(row=r, column=col_of[name], value=rec.get(name))
            written += 1

    wb.save(path)
    return written


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def build_client():
    import anthropic
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("ANTHROPIC_API_KEY is not set.")
    return anthropic.Anthropic(api_key=key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rules", "llm", "both"], default="rules")
    ap.add_argument("--model", default=MODEL_V2)
    ap.add_argument("--countries", nargs="*", default=None,
                    help="ISO-3 codes; default all files matching the glob")
    ap.add_argument("--dry-run", action="store_true", help="classify but write nothing")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--skip-master", action="store_true")
    ap.add_argument("--master-only", action="store_true",
                    help="rebuild the master from the existing crosswalk CSV; no country pass")
    args = ap.parse_args()

    client = build_client() if args.mode in {"llm", "both"} else None
    os.makedirs(CKPT_DIR, exist_ok=True)

    if args.master_only:
        files = []
    else:
        files = sorted(glob.glob(os.path.join(EXCEL_OUT, COUNTRY_GLOB)))
    files = [f for f in files if not os.path.basename(f).startswith("~$")]
    if args.countries and not args.master_only:
        want = {c.upper() for c in args.countries}
        files = [f for f in files if os.path.basename(f)[:3].upper() in want]
    if not files and not args.master_only:
        sys.exit(f"No country files found in {EXCEL_OUT}")

    all_parts: list[pd.DataFrame] = []

    for path in files:
        code = os.path.basename(path)[:3].upper()
        print(f"\n─── {code} " + "─" * 58)
        df = pd.read_excel(path, sheet_name="Data")
        print(f"    {len(df)} measures")

        ckpt = os.path.join(CKPT_DIR, f"{code}_v2_checkpoint.json")
        df = classify_dataframe(df, mode=args.mode, client=client, model=args.model,
                                checkpoint_path=ckpt)

        part = df[KEY + ["motivation_specific", "motivation_category"] + MOTIVATION_V2_COLS].copy()
        all_parts.append(part)

        if not args.dry_run:
            recs: dict[tuple, list[dict]] = {}
            for _, row in df.iterrows():
                key = (_clean(row.get("Year")), _clean(row.get("Measure"))[:120])
                recs.setdefault(key, []).append(
                    {c: (None if pd.isna(row[c]) else
                         (int(row[c]) if c in ("motivation_category_2", "motivation_timing") else row[c]))
                     for c in MOTIVATION_V2_COLS}
                )
            n = append_v2_columns(path, recs, backup=not args.no_backup)
            print(f"    wrote v2 columns to {n} rows across sheets")

    if args.master_only:
        cross = pd.read_csv(CROSSWALK)
        print(f"crosswalk loaded: {len(cross)} rows")
    else:
        cross = pd.concat(all_parts, ignore_index=True)

    if not args.dry_run and not args.master_only:
        cross.to_csv(CROSSWALK, index=False, encoding="utf-8-sig")
        print(f"\nCrosswalk -> {CROSSWALK}  ({len(cross)} rows)")

    # ── master ───────────────────────────────────────────────────────────────
    if args.countries and not args.skip_master:
        print("\n[master skipped: run without --countries to update the 12-country master]")
    elif not args.skip_master and os.path.exists(MASTER) and not args.dry_run:
        print(f"\n─── master " + "─" * 55)
        m = pd.read_excel(MASTER, sheet_name="Data")
        before = len(m)
        m = m.drop(columns=[c for c in MOTIVATION_V2_COLS if c in m.columns])
        m["_row"] = range(before)

        # The master's Measure text was edited during correction, so the join
        # runs in three passes: (1) exact Country+Year+Measure; (2) Country+Year+
        # motivation_specific where unique in the country files; (3) whatever is
        # left is classified directly from the master row (no excerpt available).
        k1 = KEY
        k2 = ["Country", "Year", "motivation_specific"]
        # Pass 1 matches repeated measure texts by order of occurrence within
        # Country+Year (as in the country files) and only accepts a match when the
        # v1 primary code agrees, so a duplicated text never inherits the coding
        # of a different measure.
        cx = cross.copy()
        cx["_o"] = cx.groupby(k1).cumcount()
        m["_o"] = m.groupby(k1).cumcount()
        c1 = cx[k1 + ["_o", "motivation_category"] + MOTIVATION_V2_COLS].rename(
            columns={"motivation_category": "_cat_cw"})
        c2 = cross.drop_duplicates(subset=k2, keep=False)[k2 + MOTIVATION_V2_COLS]

        p1 = m.merge(c1, on=k1 + ["_o"], how="inner")
        ok = (p1["_cat_cw"] == p1["motivation_category"]) | p1["motivation_category"].isna()
        p1 = p1[ok].drop(columns=["_cat_cw"])
        rest = m[~m["_row"].isin(p1["_row"])]
        p2 = rest.merge(c2, on=k2, how="inner")
        rest = rest[~rest["_row"].isin(p2["_row"])].copy()
        print(f"    pass 1 exact key       : {len(p1)}")
        print(f"    pass 2 free-text key   : {len(p2)}")
        print(f"    pass 3 classify direct : {len(rest)}")
        if len(rest):
            rest = classify_dataframe(rest, mode=args.mode, client=client, model=args.model,
                                      checkpoint_path=os.path.join(CKPT_DIR, "MASTER_v2_checkpoint.json"),
                                      verbose=False)
            rest["motivation_v2_method"] = rest["motivation_v2_method"].astype(str) + "|master-direct"
        m = (pd.concat([p1, p2, rest], ignore_index=True)
               .sort_values("_row").drop(columns=["_row", "_o"], errors="ignore"))
        assert len(m) == before, "master join changed the row count"
        m["motivation_category_2"] = m["motivation_category_2"].astype("Int64")
        m["motivation_timing"] = m["motivation_timing"].astype("Int64")
        if not args.no_backup and not os.path.exists(MASTER + ".bak"):
            shutil.copy2(MASTER, MASTER + ".bak")
        with pd.ExcelWriter(MASTER, engine="openpyxl") as xl:
            m.to_excel(xl, sheet_name="Data", index=False)
        print(f"    wrote {MASTER}")

    print_v2_report(cross)


if __name__ == "__main__":
    main()
