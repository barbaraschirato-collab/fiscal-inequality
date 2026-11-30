"""
rerun_failed_extractions.py  (October 2026)
-----------------------------------------------------------------------------
Re-runs the targeting extraction and survey mapping for measures whose first
extraction failed with a JSON parse error (extraction_notes = "JSON error: ...").
Those measures were left with an empty target and treated as not targeted.

Uses exactly the same functions and prompts as fiscal_agent.run_pipeline.
For each country-year it:
  1. loads the latest checkpoint (Excel Output/{CTY}_{YEAR}_checkpoint_NNNN.json),
  2. keeps a backup copy (backup_pre_rerun_{CTY}_{YEAR}_checkpoint_NNNN.json; the name must not
     start with {CTY}_{YEAR}_checkpoint_, or the pipeline would load it as the latest checkpoint),
  3. re-runs only the rows whose extraction_notes start with "JSON error"
     (up to 3 attempts per measure),
  4. writes the checkpoint back under the same name, so the usual Excel
     rebuild picks up the new rows. Row order is unchanged, so measure IDs are
     unchanged.

Run from the project folder, with ANTHROPIC_API_KEY set in your environment:
    python rerun_failed_extractions.py --list failed_targeting_extractions_62.csv
    python rerun_failed_extractions.py --list failed_targeting_extractions_62.csv --dry-run
Then rebuild the Extended files and run motivation v2 / mapping v2.2 as usual.
-----------------------------------------------------------------------------
"""
import argparse, json, os, shutil, time
import pandas as pd
import anthropic

from config import OUTPUT_DIR, API_SLEEP_SECONDS
from loaders import (load_afg_measures, find_source_documents, load_eurostat_dictionaries,
                     load_example_sheet, example_as_prompt)
from chunking import build_source_context
from extraction import extract_from_sources, enrich_with_fallback_numbers
from mapping import map_to_eurostat, force_obvious_mappings, EMPTY_MAPPING
from validation import (compute_mechanical_confidence, compute_evidence_tier,
                        compute_targeting_completeness)
from fiscal_agent import _build_source_prefix, _build_dict_prefix, _build_output_row


# ── tolerant JSON for the extraction step ───────────────────────────────────
# The 62 failures are deterministic: the model quotes a name inside a JSON string with
# plain double quotes (e.g. German „...", 'Hackler' rules), which ends the string early.
# Repair: at each "Expecting ',' / ':' delimiter" error, escape the quote that closed the
# string too early and parse again. Applied only inside this script; extraction.py is untouched.
import json as _json
import re as _re
import extraction as _extraction
REPAIRS = {"n": 0}

LAST_RAW = {"text": ""}

def _quote_repair(txt, *a, **kw):
    for _ in range(60):
        try:
            return _json.loads(txt, *a, **kw)
        except _json.JSONDecodeError as e:
            if "delimiter" not in e.msg: raise
            q = txt.rfind('"', 0, e.pos)
            if q <= 0 or txt[q - 1] == "\\": raise
            txt = txt[:q] + "\\" + txt[q:]
    return _json.loads(txt, *a, **kw)

class _TolerantJSON:
    JSONDecodeError = _json.JSONDecodeError
    def __getattr__(self, k): return getattr(_json, k)
    @staticmethod
    def loads(raw, *a, **kw):
        LAST_RAW["text"] = raw
        try:
            return _json.loads(raw, *a, **kw)
        except _json.JSONDecodeError as e0:
            first = e0
        # candidates, from least to most altered
        cands = []
        i, j = raw.find("{"), raw.rfind("}")
        body = raw[i:j + 1] if 0 <= i < j else raw          # text before / after the JSON object removed
        cands.append(body)
        cands.append(_re.sub(r",(\s*[}\]])", r"\1", body))    # trailing commas removed
        # German low-high quotes closed with a plain double quote: „Handwerkerbonus"  ->  „Handwerkerbonus\"
        cands.append(_re.sub(r'„([^"“”\n]*?)"', lambda m: "„" + m.group(1) + '\\"', body))
        for c in cands:
            try:
                out = _quote_repair(c, *a, **kw)
                if isinstance(out, dict):
                    REPAIRS["n"] += 1
                    return out
            except _json.JSONDecodeError:
                continue
        raise first

_extraction.json = _TolerantJSON()


def failed(row):
    return str(row.get("extraction_notes", "")).startswith("JSON error")


def run_one(row, source_docs, example_text, source_prefix, dict_prefix, client, country, year):
    measure = str(row.get("E", "")).strip()
    n_before = REPAIRS["n"]
    for attempt in range(3):
        extracted, _ = extract_from_sources(
            measure=measure, category1=str(row.get("C", "")).strip(),
            category2=str(row.get("D", "")).strip(), source_chunk=build_source_context(source_docs, measure, country=country),
            example_text=example_text, cached_prefix=source_prefix, client=client,
            country=country, year=year, afg_source=str(row.get("M", "")).strip(), source_docs=source_docs)
        if not str(extracted.get("extraction_notes", "")).startswith("JSON error"):
            break
        print(f"      attempt {attempt + 1} failed again ({extracted.get('extraction_notes')}); retrying")
        time.sleep(5)
    if REPAIRS["n"] > n_before and not str(extracted.get("extraction_notes", "")).startswith("JSON error"):
        extracted["extraction_notes"] = (str(extracted.get("extraction_notes") or "") + " | re-run Oct 2026: JSON repaired (unescaped quotes)").strip(" |")
    extracted = enrich_with_fallback_numbers(measure, source_docs, extracted, country=country)
    if extracted.get("target_population_found") is True:
        mapping, _ = map_to_eurostat(target_summary=extracted.get("target_population_summary_en", ""),
                                     target_details=extracted, cached_dict_prefix=dict_prefix,
                                     client=client, country=country)
        mapping = force_obvious_mappings(extracted, mapping, year=year)
    else:
        mapping = dict(EMPTY_MAPPING)
    return _build_output_row(row.to_dict(), extracted, mapping, compute_mechanical_confidence(extracted, mapping),
                             evidence=compute_evidence_tier(extracted),
                             targeting=compute_targeting_completeness(extracted, mapping))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="CSV with columns measure_id, Country, Year, Measure")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    L = pd.read_csv(a.list)
    client = None if a.dry_run else anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    dict_prefix = None if a.dry_run else _build_dict_prefix(load_eurostat_dictionaries())
    summary = []
    for (country, year), grp in L.groupby(["Country", "Year"]):
        year = str(int(year))
        cps = sorted(OUTPUT_DIR.glob(f"{country}_{year}_checkpoint_*.json"))
        if not cps:
            print(f"{country} {year}: no checkpoint found, skipped"); continue
        cp = cps[-1]
        results = json.load(open(cp, encoding="utf-8"))
        afg = load_afg_measures(country, year)
        if len(afg) < len(results):
            print(f"{country} {year}: AFG input has fewer rows than the checkpoint, skipped"); continue
        idx = [i for i, r in enumerate(results) if failed(r)]
        wanted = set(grp.Measure.astype(str).str.strip().str[:60])
        idx = [i for i in idx if str(results[i].get("E", "")).strip()[:60] in wanted]
        print(f"{country} {year}: {len(idx)} failed rows to re-run in {cp.name}")
        if a.dry_run or not idx:
            summary += [(country, year, results[i].get("E", "")[:70], "dry-run") for i in idx]; continue
        bk = cp.with_name("backup_pre_rerun_" + cp.name)
        if not bk.exists(): shutil.copy(cp, bk)      # keep the first backup on a second run
        docs = find_source_documents(country, year)
        ex_df, ex_sheet = load_example_sheet(country=country, year=year)
        ex_text = example_as_prompt(ex_df, ex_sheet)
        src_prefix = _build_source_prefix(docs, country=country)
        for i in idx:
            row = afg.iloc[i]
            assert str(row.get("E", "")).strip()[:60] == str(results[i].get("E", "")).strip()[:60], "row order mismatch"
            print(f"   [{i + 1}] {str(row.get('E', ''))[:70]}")
            results[i] = run_one(row, docs, ex_text, src_prefix, dict_prefix, client, country, year)
            ok = "OK" if not failed(results[i]) else "STILL FAILED"
            if ok != "OK":
                d = OUTPUT_DIR / "rerun_raw_failures"; d.mkdir(exist_ok=True)
                (d / f"{country}_{year}_row{i + 1:03d}.txt").write_text(LAST_RAW["text"] or "(empty answer)", encoding="utf-8")
            summary.append((country, year, str(row.get("E", ""))[:70], ok))
            time.sleep(API_SLEEP_SECONDS)
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str, ensure_ascii=False)
        print(f"   checkpoint updated: {cp.name} (backup: backup_pre_rerun_{cp.name})")
    pd.DataFrame(summary, columns=["Country", "Year", "Measure", "status"]).to_csv(
        OUTPUT_DIR / "rerun_failed_extractions_log.csv", index=False)
    print(f"\nLog: {OUTPUT_DIR / 'rerun_failed_extractions_log.csv'}")


if __name__ == "__main__":
    main()
