"""
retry_json_errors_v1_9.py  (October 2026, release 1.9)
Re-runs the extraction of the NEW rows of release 1.9 whose answer could not be parsed
(extraction_notes = "JSON error: ..."). Same functions and prompts as fiscal_agent.run_pipeline; the only
difference is a tolerant reading of the answer: text before or after the JSON object is dropped, and quotes
left unescaped inside a string are repaired. Up to 3 attempts per measure. The checkpoint is written back under
the same name (a backup_pre_retry_... copy is kept); row order is unchanged.

Run from the project folder, with ANTHROPIC_API_KEY set in the environment:
    python retry_json_errors_v1_9.py            (add --dry-run to list the rows only)
Then run integrate_additions_v1_9.py again.
"""
import argparse, json, os, shutil, sys, time
sys.path.insert(0, os.getcwd())
import pandas as pd
import anthropic
import rerun_failed_extractions as RR          # tolerant quotes + run_one, same prompts as the pipeline
import extraction as _extraction
from config import OUTPUT_DIR, API_SLEEP_SECONDS
from loaders import load_afg_measures, find_source_documents, load_eurostat_dictionaries, load_example_sheet, example_as_prompt
from fiscal_agent import _build_source_prefix, _build_dict_prefix

_base = _extraction.json                         # the tolerant reader installed by rerun_failed_extractions
class _Outer:
    JSONDecodeError = json.JSONDecodeError
    def __getattr__(self, k): return getattr(json, k)
    @staticmethod
    def loads(raw, *a, **kw):
        try:
            return _base.loads(raw, *a, **kw)
        except json.JSONDecodeError:
            i, j = raw.find("{"), raw.rfind("}")
            if i < 0 or j <= i: raise
            return _base.loads(raw[i:j + 1], *a, **kw)
_extraction.json = _Outer()

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
    X = pd.read_csv(os.path.join(os.getcwd(), "External Validation", "Release 1.9 additions", "new_rows_v1_9.csv"))
    todo = []
    for (c, y), g in X.groupby(["Country", "Year"]):
        cps = sorted(OUTPUT_DIR.glob(f"{c}_{y}_checkpoint_*.json"), key=lambda p: p.name.lower())
        if not cps: continue
        R = json.load(open(cps[-1], encoding="utf-8")); n0 = int(g.rows_before.iloc[0])
        idx = [i for i in range(n0, len(R)) if RR.failed(R[i])]
        if idx: todo.append((c, str(y), cps[-1], idx))
    print(f"{sum(len(t[3]) for t in todo)} new rows with a JSON error in {len(todo)} country-years")
    for c, y, cp, idx in todo:
        print(f"  {c} {y}: rows {[i + 1 for i in idx]} in {cp.name}")
    if a.dry_run or not todo: return
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    dict_prefix = _build_dict_prefix(load_eurostat_dictionaries())
    left = 0
    for c, y, cp, idx in todo:
        R = json.load(open(cp, encoding="utf-8")); afg = load_afg_measures(c, y)
        bk = cp.with_name("backup_pre_retry_" + cp.name)
        if not bk.exists(): shutil.copy(cp, bk)
        docs = find_source_documents(c, y)
        ex_df, ex_sheet = load_example_sheet(country=c, year=y)
        prefix = _build_source_prefix(docs, country=c)
        for i in idx:
            row = afg.iloc[i]
            assert str(row.get("E", "")).strip()[:60] == str(R[i].get("E", "")).strip()[:60], "row order mismatch"
            print(f"   [{c} {y} row {i + 1}] {str(row.get('E', ''))[:70]}")
            R[i] = RR.run_one(row, docs, example_as_prompt(ex_df, ex_sheet), prefix, dict_prefix, client, c, y)
            ok = not RR.failed(R[i]); left += (not ok)
            print("      OK" if ok else "      STILL FAILED")
            time.sleep(API_SLEEP_SECONDS)
        json.dump(R, open(cp, "w", encoding="utf-8"), indent=2, default=str, ensure_ascii=False)
    print(f"Done. Rows still failing: {left}." + ("" if left == 0 else
          "  Run integrate_additions_v1_9.py with --accept-failed to take them as not targeted."))


if __name__ == "__main__":
    main()
