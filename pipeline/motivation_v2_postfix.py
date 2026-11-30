"""
motivation_v2_postfix.py
─────────────────────────────────────────────────────────────────────────────
Deterministic repair of the v2 pass. No API calls: it re-reads the v2 columns
already written to the country files and the master and applies four fixes
found in the audit of the September 2026 run.

  F1  Trigger year windows. The model used FINANCIAL_CRISIS_2008 for any
      "crisis" (2021 recovery plans, 2022 energy support) and ENERGY_CRISIS for
      pre-2021 oil/heating price spikes. Out-of-window triggers are remapped.
  F2  Non-economic shocks. Responses to disasters, refugee inflows, security
      events and war-related defence were coded cyclical via rule C5. They are
      recoded to timing = 4 ("Non-economic shock"): exogenous to the business
      cycle, but kept separate from structural policy.
  F3  Lenient secondary. The model assigns a secondary to 15.7% of measures,
      the rules pass to ~22%. The rule value is recovered from the notes into
      motivation_category_2_rule, for robustness checks.
  F4  Review flag. motivation_v2_review = TRUE where the cyclical flag differs
      between rules and model, a trigger was repaired, or the model inferred
      timing/trigger from "context" rather than stated text.

    python motivation_v2_postfix.py            # country files + master + crosswalk
    python motivation_v2_postfix.py --dry-run  # report only
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import glob
import os
import pandas as pd

from motivation_v2 import MOTIVATION_V2_COLS, TIMING_TAXONOMY, print_v2_report, _clean
from run_motivation_v2 import (
    EXCEL_OUT, MASTER, CROSSWALK, COUNTRY_GLOB, KEY, append_v2_columns,
)

from motivation_v2 import postfix_record   # F1-F4 live in motivation_v2 (shared with the inline pipeline)


def postfix(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ("motivation_category_2_rule", "motivation_v2_review"):
        if c not in df:
            df[c] = None
    for i, r in df.iterrows():
        for k, v in postfix_record(r.to_dict()).items():
            df.at[i, k] = v
    df["motivation_timing"] = pd.to_numeric(df["motivation_timing"]).astype("Int64")
    df["motivation_category_2"] = pd.to_numeric(df["motivation_category_2"], errors="coerce").astype("Int64")
    df["motivation_category_2_rule"] = pd.to_numeric(df["motivation_category_2_rule"], errors="coerce").astype("Int64")
    return df


def _records(df: pd.DataFrame) -> dict[tuple, list[dict]]:
    recs: dict[tuple, list[dict]] = {}
    for _, row in df.iterrows():
        key = (_clean(row.get("Year")), _clean(row.get("Measure"))[:120])
        recs.setdefault(key, []).append({
            c: (None if pd.isna(row[c]) else
                int(row[c]) if c in ("motivation_category_2", "motivation_timing",
                                     "motivation_category_2_rule") else row[c])
            for c in MOTIVATION_V2_COLS
        })
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    parts = []
    files = [f for f in sorted(glob.glob(os.path.join(EXCEL_OUT, COUNTRY_GLOB)))
             if not os.path.basename(f).startswith("~$")]
    for path in files:
        code = os.path.basename(path)[:3]
        df = pd.read_excel(path, sheet_name="Data")
        if "motivation_timing" not in df:
            print(f"{code}: no v2 columns, skipped")
            continue
        df = postfix(df)
        parts.append(df[KEY + ["motivation_specific", "motivation_category"] + MOTIVATION_V2_COLS])
        if not args.dry_run:
            n = append_v2_columns(path, _records(df), backup=False)
            print(f"{code}: {n} rows updated")

    cross = pd.concat(parts, ignore_index=True)
    if not args.dry_run:
        cross.to_csv(CROSSWALK, index=False, encoding="utf-8-sig")
        if os.path.exists(MASTER):
            m = postfix(pd.read_excel(MASTER, sheet_name="Data"))
            with pd.ExcelWriter(MASTER, engine="openpyxl") as xl:
                m.to_excel(xl, sheet_name="Data", index=False)
            print(f"master: {len(m)} rows updated")

    print_v2_report(cross)
    print(f"\nFlagged for review : {cross['motivation_v2_review'].sum()}")
    print(f"Lenient secondary  : {cross['motivation_category_2_rule'].notna().mean()*100:.1f}%")


if __name__ == "__main__":
    main()
