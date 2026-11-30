# Survey layer: eligible shares on EU-SILC (R)

This folder computes the eligible share of each targeted measure: the survey rule written by the pipeline (`../pipeline/`) is evaluated on the EU-SILC cross-sections, with cross-sectional weights (RB050), for twelve countries, 2004–2024.

**No microdata are included.** EU-SILC user database files are confidential and are obtained from Eurostat under a research contract. The scripts read them from your own copy:

| Environment variable | Points to | Default |
|---|---|---|
| `EUSILC_PIPELINE_DIR` | this folder; the built database is written to `EU_SILC_Database/` inside it | the working directory |
| `EUSILC_MICRODATA_DIR` | the folder that holds `EU-SILC_CROSS_EU27_25-12/` (and `EU-SILC_LONG_...`) | none: must be set |
| `EUSILC_PUF_DIR` | Eurostat public-use files, used only by `eusilc_smoke_test.R` | none |

Main files: `00_load_pipeline.R` and `eusilc_config.R` (setup); `eusilc_build_*.R`, `eusilc_add_country.R`, `new6_*.R`, `merge_twelve_robust.R` (database build, see `README_database_build.md`); `prepare_fiscal_master.py` (fiscal master from the dataset); `eusilc_fiscal_eligibility_from_corrected_PATCHED.R` (the engine); `post_run_audit.R`, `availability_sweep.R`, `verify_bridge_vars.R`, `base_population_check.R` (checks); `finalize_eligibility_shares.R` (final shares, including the regional rescaling); `layer4_reference_shares.R` and the measure-specific scripts (validation of Section 6.4 of the paper). The runbook below gives the order.

---

# EU-SILC Fiscal Eligibility Pipeline — end-to-end runbook

Re-runs the full 12-country eligibility analysis from updated fiscal data.
**AT · BE · DE · DK · ES · FI · FR · EL · IE · IT · NL · PT · 2004–2024**

Work through the phases in order. Each ends with a **GATE** — a condition to
confirm before moving on. The gates exist because several failures in this
pipeline are silent: they produce plausible-looking numbers rather than errors.

---

## 0. Setup and conventions

```r
setwd("<path to survey_layer>")
pipeline_dir <- getwd()
source(file.path(pipeline_dir, "00_load_pipeline.R"))
cfg <- eusilc_config()

base_dir <- file.path(pipeline_dir, "EU_SILC_Database")
fisc_dir <- file.path(base_dir, "Fiscal Incidence")
cfg$output_dir <- base_dir          # ALWAYS override: cfg derives it from getwd()

OLD6 <- c("DE","ES","FR","IE","IT","PT")
NEW6 <- c("NL","EL","FI","DK","BE","AT")
ALL12 <- c(OLD6, NEW6)
```

**Non-negotiable conventions.** Break any of these and the engine fails quietly:

| Thing | Rule |
|---|---|
| Master sheet | must be named `Data_Corrected` |
| Country column | `country`, **ISO2** (`IT`, not `ITA`) |
| Targeting columns | `<VAR>_corrected` — **no** `EUSILC_` prefix |
| In-scope flag | `target_population_found`, logical TRUE/FALSE |
| `row_id` | unique and **disjoint across batches** (old six 1–6218; new six 100001+) |
| Greece | `HEL` in fiscal data = `EL` in EU-SILC = `GRC` in AMECO |
| Denmark | measures are in **DKK**; `*_pctGDP` converts at 7.4394 |

**Files you need in `fisc_dir`:** `region_nuts2_scaling.csv`,
`status_corrections_review.csv`, `threshold_corrections_review.csv`,
`target_population_found_restore.csv`, `nominal_gdp_ameco_2004_2024.csv`.

---

## 1. Microdata — only if countries or waves changed

Skip if `EU_SILC_CROSS_merged_<CC>.rds` already exists for all twelve.

```r
# 1a. dry check: are the raw CSVs on disk?  (script: new6_build_eusilc.R, STEP 0)
#     expects <cross_root>/<CC>/<YEAR>/UDB_c<CC><yy><D|R|H|P>.csv

# 1b. add cfg$countries entries for any new country, then:
eusilc_add_country(cfg, "XX", release_types = "cross")   # one at a time
```

Use `release_types = "cross"` — the merged file is cross-sectional, and
skipping `"long"` saves hours and a lot of peak memory. Restart R between
large countries.

**GATE:** all twelve `EU_SILC_CROSS_merged_<CC>.rds` exist, and the
ID-corruption check (STEP 3 of `new6_build_eusilc.R`) reports 0 scientific-
notation `RB030` values.

---

## 2. Prepare the fiscal master(s) from updated data

**This is the phase to re-run when the fiscal data changes.**

Edit the CONFIG block of **`prepare_fiscal_master.py`** (`CCS`, `SRC`,
`ROW_ID0`, `DEST`), then:

```bash
python3 prepare_fiscal_master.py
```

It purges to EU-SILC-only 2004+, writes `<VAR>_original`/`<VAR>_corrected`
pairs, applies the automated corrections (boilerplate, unresolved
placeholders, vacuous ranges, all-value enumerations, text→code, HB110
children recode, DB040 NUTS1 truncation, PL031/PL040A dedup) with a full
`correction_notes` audit trail, and emits an engine-ready workbook.

> **Keep `ROW_ID0` disjoint from every existing batch.** Overlapping row_ids
> silently cross-join the two halves at merge time.

**GATE:** console reports the expected row count, a sensible in-scope count,
and a row_id range that does not overlap any other batch.

---

## 3. Verify the variable bridges

```r
source(file.path(pipeline_dir, "availability_sweep.R"))
availability_sweep(cfg, countries = ALL12)
```

**GATE — every country must show:**

```
PL030 ~2004-2009 | PL031 ~2009-2020 | RB211 & PL040A 2021-2024 | weight RB050
```

Countries legitimately start late (EL 2008, NL 2005). But if `PL031` or
`PL040A` is **absent or empty** for DK/FI/NL (register-based collection),
stop — the bridge cutoffs need a country-specific variant, and proceeding
would produce plausible but wrong shares.

Optional deeper checks: `verify_bridge_vars.R` (codebook inspection),
`base_population_check.R` (denominator consistency across the 2021 boundary).

---

## 4. Run the engine

```r
source(file.path(pipeline_dir, "eusilc_fiscal_eligibility_from_corrected_PATCHED.R"))
eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_OLD, OLD6)
eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_NEW, NEW6)
```

The patched engine contains the **corrected year bridge** (PL031→PL030 for
2004–08 with a value remap, PL031 direct 2009–20, PL031→RB211 for 2021+, with
PL040A only for the in-work split) and **RB050 weighting**.

**GATE — watch the console for all three:**
1. in-scope counts match Phase 2 (previously 3,240 and 2,782);
2. `Using survey weight: RB050` for **every** country — not the unweighted warning;
3. a status breakdown per country, no errors.

---

## 5. Post-run audit

```r
source(file.path(pipeline_dir, "post_run_audit.R"))   # defines the function
post_run_audit(cfg, countries = ALL12)
```

**GATE:**
- **[3] bug-death checks BOTH ZERO** — no impossible `PL040A` codes 5–11, no
  `PL030=7` for non-military. Non-zero means a bridge regression; stop.
- **[4]** usable-at-exactly-0% in the 3–5% range (was 7.9% pre-fix).
- **[5]** median ~20%, pop-wide (country-only) measures ~100%.

To enable the old-vs-new diff in check [6], copy the previous CSVs to
`<output_dir>/eligibility_prev/` **before** re-running.

---

## 6. Targeting corrections (iterate until clean)

Three correction families, applied to the **masters**, each requiring a
re-run of Phases 4–5:

| Fix | Script | Scope |
|---|---|---|
| Country codes (`GR`→`EL`) | `fix_greece_country_code.R` | sweeps **all** of DB020/RB020/HB020/PB020 |
| Employment-status miscoding | `apply_status_and_country_fixes.R` + `status_corrections_review.csv` | 248 rows, tiers `very_strong`/`strong`/`moderate` |
| Suspect income thresholds | `threshold_corrections_review.csv` (manual) | 24 rows: ×12 monthly, ×52 weekly, drop universal-benefit |

Start with `APPLY_TIERS <- c("very_strong","strong")`, inspect, then add
`"moderate"`.

> **After ANY openxlsx round-trip, restore the in-scope flag.** `readWorkbook`
> + `writeData` sets `target_population_found` to TRUE on every row, which
> silently inflates `NO CONDITIONS`. Fix with `restore_flag_by_rowid.R`
> (keys on `row_id` — exact; the text-keyed version does **not** work).

**GATE:** `GR` remaining = 0; the status fixes verify 1:1 against the review
CSV; `target_population_found` back to its expected count.

---

## 7. Finalize

```r
SKIP_AUTORUN <- TRUE                     # MUST be set BEFORE sourcing
source(file.path(pipeline_dir, "finalize_eligibility_shares.R"))
finalize_eligibility_shares(cfg, MASTER_OLD, file.path(fisc_dir,"..._MASTER_FINAL_with_shares.xlsx"), OLD6)
finalize_eligibility_shares(cfg, MASTER_NEW, file.path(fisc_dir,"..._NEW6_with_shares.xlsx"),        NEW6)
```

Adds seven columns: `eligible_share_pct`, `eligibility_status`,
`eligibility_conditions_applied`, `eligibility_flag`,
`eligibility_confidence` (`ok`/`low`/`flagged`), `geo_scale_weight`,
`eligible_share_pct_geo`.

Geo weights are read from `region_nuts2_scaling.csv` — **replace the
APPROX Italian shares with exact Eurostat `demo_r_pjangrp3` figures**, and add
rows for any other country whose region measures need scaling. No code change
needed; the script picks up whatever is in the file.

**GATE:** confidence split printed; `OK+PARTIAL` matches Phase 4.

---

## 8. Rebuild the rich file, then merge

> This is the step whose omission previously caused **86 of 91 corrections to
> vanish from the merged output.** The merge reads the *rich* per-batch file,
> not the master — so the rich file must be rebuilt from the corrected master
> first.

```r
rebuild_old6_rich()                       # in repair_and_rebuild_12c.R
source(file.path(pipeline_dir, "merge_twelve_robust.R"))
```

`merge_twelve_robust.R` searches for its inputs, reports dropped columns, and
warns if an essential column fails the intersection.

Two known merge quirks:
- `readWorkbook` renames `Impact t` → `Impact.t` unless you pass
  `check.names = FALSE`;
- a `_original$` filter also catches `source_excerpt_original` — exclude it
  explicitly if you want the verbatim excerpts.

**GATE — the single check that proves it worked:** pick a corrected row
(e.g. `row_id 4433`, DEU 2022) and confirm its
`eligibility_conditions_applied` shows the **new** code. If it still shows the
old one, the rich file is stale and the merge is wrong.

---

## 9. Analysis-ready export

Add the derived analysis columns: `welfare_regime`,
`country_year_stance_pctGDP`, `fiscal_phase`, `measure_direction`,
`fiscal_channel`, `group_corrected`, `vulnerable_flag`,
`in_analytic_sample`, `vcat_*`, and GDP/`*_pctGDP` from
`nominal_gdp_ameco_2004_2024.csv`.

**Always filter `in_analytic_sample == "YES"`** (confidence `ok`/`low`).
Use `eligible_share_pct_geo`, not `eligible_share_pct`. Use
`Impact_t_pctGDP`, not raw `Impact t`, for anything cross-country.

**Final sanity checks:**
- stance signs recover known history — periphery strongly positive 2010–13,
  everyone negative 2020–21;
- eligible shares track population shares — retirees 18–23%, employees 25–45%,
  unemployed 5–10%;
- pop-wide measures ≈ 100%.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `File does not exist` on a master | `cfg$output_dir` from `getwd()` | override `cfg$output_dir` explicitly |
| Script runs on the wrong country set when sourced | auto-run line at file end | set `SKIP_AUTORUN <- TRUE` first |
| `NO CONDITIONS` balloons | `target_population_found` all TRUE after openxlsx round-trip | `restore_flag_by_rowid.R` |
| Corrections missing from merged file | rich per-batch file not rebuilt | `rebuild_old6_rich()` before merging |
| A whole country returns ~0% | country-code mismatch (`GR` vs `EL`) | `fix_greece_country_code.R` |
| Pensioner measures return 0% | bridge regression | check bug-death [3]; re-apply the PATCHED engine |
| `'by' must specify a uniquely valid column` | empty `eligibility_prev/` | benign; populate it before re-running |
| Danish impacts ~7× too large | DKK read as EUR | `*_pctGDP` already converts at 7.4394 |
| openpyxl can't read an R-written xlsx | empty workbook-view attributes | cosmetic; Excel and R read it fine |

---

## Known limitations to carry into the write-up

1. **Measurability gap.** Institutionally-served groups have weak condition
   coverage (migrants 22%, homeless 41%, youth 50%) versus survey-mappable
   ones (widows 96%). Exposure indices under-weight in-kind and service
   provision.
2. **Migration status is not encodable** — use the `vcat_migrants_refugees`
   text flag (74 verified measures) instead.
3. **Untargeted measures default to 100%** (`NO CONDITIONS`/`UNUSABLE`).
   Exclude them from the analytic sample; the untargeted load varies by
   country and would otherwise bias cross-country comparisons.
4. **Irish GDP** is distorted from 2015 (multinational IP relocation); use
   GNI\* for post-2015 Irish ratios.
5. **Age-only and NUTS1-only conditions** are structurally over-broad and are
   marked `low` confidence — consider down-weighting them in `s_im`.
