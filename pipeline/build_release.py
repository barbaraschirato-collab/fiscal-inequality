"""
build_release.py
─────────────────────────────────────────────────────────────────────────────
Assembles the deliverables of the full run of the Fiscal Policy and Inequality
(FPI) narrative dataset from the final output of each layer. No API call; safe to
re-run whenever a layer is updated.

Sources (paths relative to --base, the "AFG Dataset Extension - Fiscal Target" folder)
  2004-2024  Cross-Country Files/Fiscal_Dataset_2004_2024_Extended_Corrected_12_countries_v2.xlsx
               corrected master: measures, impacts, % GDP, targeting, motivation v2
             Cross-Country Files/Fiscal_Dataset_EUSILC_2004_2024_Eligibility_v2_v4.xlsx
               mapping v4 + eligibility shares v4 (+ target groups, analytic sample)
  1994-2003  Cross-Country Files/Fiscal_Dataset_1994_2003_v4_mapping.xlsx
               country-file rows + mapping v4 + ECHP translation
  excerpts   Excel Output/<ISO3>_1994_2024_Extended_v2.xlsx (source excerpts for 2004-2024)
  GDP        Pipeline/gdp_nominal_1994_2004.csv (shipped with the release)

Output (--out, default <base>/FPI_Dataset_Release_v1.0)
  README.md
  Data/FPI_measures_1994_2024.xlsx|.csv        layers 1-6, all measures
  Data/FPI_measures_2004_2024_eligibility.xlsx|.csv   layers 1-7, EU-SILC period
  Data/FPI_dictionary.xlsx|.csv                every column, by layer
  Data/Supplementary/...                        rules in long format, ECHP concordance, GDP,
                                                legacy columns of earlier pipeline versions
  Countries/<ISO3>/<ISO3>_measures.xlsx         the two datasets for one country + summary
  Pipeline/                                     this script, the orchestrator, schema

Usage
  python build_release.py --base "C:\\...\\AFG Dataset Extension - Fiscal Target"
"""
import argparse, datetime, glob, json, os, re, shutil, sys

import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import release_schema as S  # noqa: E402

VERSION = "1.11"
IMPACT_FILES = [("1.6", "impact_corrections_v1_6.csv"), ("1.7", "impact_corrections_v1_7.csv"), ("1.8", "impact_corrections_v1_8.csv"), ("1.9", "impact_corrections_v1_9.csv"), ("1.10", "impact_corrections_v1_10.csv")]
TIMING_FILES = ["timing_measures_v1_8.csv", "timing_measures_v1_9.csv", "timing_measures_v1_10.csv"]
SUPERSEDED_FILES = ["superseded_v1_6.csv", "superseded_v1_7.csv", "superseded_v1_8.csv", "superseded_v1_9.csv", "superseded_v1_10.csv"]
# point corrections (Pipeline/), applied in order: 1.1 independent LLM validation, 1.2 external validation (Tier B)
CORRECTIONS = [("1.1", "corrections_v1_1.csv"), ("1.2", "corrections_v1_2.csv"), ("1.3", "corrections_v1_3.csv"), ("1.4", "corrections_v1_4.csv"), ("1.5", "corrections_v1_5.csv"), ("1.6", "corrections_v1_6.csv"), ("1.9", "corrections_v1_9.csv"), ("1.10", "corrections_v1_10.csv"), ("1.11", "corrections_v1_11.csv")]
XML_JUNK = re.compile(r'^\s*xml:space="preserve">')
DKK_EUR = 7.44


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def to_bool(s):
    m = {"true": True, "1": True, "1.0": True, "yes": True, "false": False, "0": False, "0.0": False, "no": False,
         "vulnerable": True, "non-vulnerable": False}
    return s.map(lambda v: m.get(str(v).strip().lower(), np.nan) if pd.notna(v) else np.nan)


def clean_text(df):
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            df[c] = df[c].map(lambda v: XML_JUNK.sub("", v).strip() if isinstance(v, str) else v)
    return df


def readable_cs(v):
    try:
        d = json.loads(v) if isinstance(v, str) else {}
    except Exception:
        return v
    if not d or d.get("survey") in (None, "", "none"):
        return "none" if d else np.nan
    return " ".join(str(x) for x in (d.get("survey"), d.get("variable")) if x)


def dim_flags(df):
    """Which targeting dimensions a measure actually restricts. Values that only
    restate the whole population ('all', 'national', the country name) do not count."""
    def filled(v):
        s = str(v).strip().lower()
        return pd.notna(v) and s not in ("", "na", "nan", "none", "null", "all", "0", "0.0", "n/a", "not specified")
    f = {c: df[c].map(filled) if c in df else pd.Series(False, index=df.index) for c in
         ["target_age_min", "target_age_max", "target_income_min", "target_income_max", "target_employment_status",
          "target_household_type", "target_sector", "target_geographic", "target_other_criteria"]}
    age = df.get("target_age_min"); agemax = df.get("target_age_max")
    age_f = (f["target_age_min"] & (pd.to_numeric(age, errors="coerce").fillna(0) > 0)) | f["target_age_max"]
    emp = df.get("target_employment_status", pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
    geo = df.get("target_geographic", pd.Series("", index=df.index)).fillna("").astype(str)
    countries = r"(austria|belgium|germany|denmark|spain|finland|france|greece|ireland|italy|netherlands|portugal)"
    nat = re.compile(r"(national|federal|nationwide|-wide|\ball\b|\bstate\b|central government|mainland|continental|"
                     r"entire|whole|located in|throughout|general government)", re.I)
    regional = f["target_geographic"] & ~geo.map(lambda x: bool(nat.search(x)) or bool(re.fullmatch(countries, x.strip(), re.I)))
    D = pd.DataFrame({
        "age": age_f,
        "income": f["target_income_min"] & (pd.to_numeric(df.get("target_income_min"), errors="coerce").fillna(0) > 0) | f["target_income_max"]
                  | df.get("target_income_tested", pd.Series("", index=df.index)).astype(str).str.upper().eq("TRUE"),  # v1.11: income test without a stated amount
        "employment": f["target_employment_status"] & ~emp.str.contains(r"\ball\b"),
        "household": f["target_household_type"], "sector": f["target_sector"], "region": regional,
        "other": f["target_other_criteria"]})
    return D.where(pd.Series(df["target_population_found"] == True, index=df.index), False)  # noqa: E712


def n_dims(df):
    return dim_flags(df).sum(axis=1).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# 1. load and harmonise
# ─────────────────────────────────────────────────────────────────────────────

def load_2004(base, log):
    cc = os.path.join(base, "Cross-Country Files")
    M = pd.read_excel(os.path.join(cc, "Fiscal_Dataset_2004_2024_Extended_Corrected_12_countries_v2.xlsx"), sheet_name="Data")
    V = pd.read_excel(os.path.join(cc, "Fiscal_Dataset_EUSILC_2004_2024_Eligibility_v2_v4.xlsx"), sheet_name="Data")
    M = M.sort_values(["Country", "Year"], kind="stable").reset_index(drop=True)
    V = V.sort_values(["Country", "Year", "row_id"], kind="stable").reset_index(drop=True)
    assert len(M) == len(V), f"master {len(M)} rows vs eligibility v4 {len(V)} rows"
    assert (M.Country.values == V.Country.values).all() and (M.Year.values == V.Year.values).all(), "row alignment failed"
    same = (clean_text(M[["Measure"]].copy()).Measure.astype(str).values ==
            clean_text(V[["Measure"]].copy()).Measure.astype(str).values).mean()
    assert same > 0.99, f"only {same:.1%} of measure texts agree between master and v4"
    log.append(f"2004-2024: master {len(M)} rows aligned with eligibility v4 by (Country, Year, row_id); measure texts agree {same:.2%}.")
    take = ["row_id", "welfare_regime", "fiscal_channel", "group_corrected", "vulnerable_flag", "in_analytic_sample",
            "vcat_migrants_refugees", "vcat_long_term_unemployed", "vcat_widows_survivors", "vcat_energy_poverty",
            "vcat_homeless", "vcat_carers", "vcat_youth", "vcat_roma_minority", "correction_notes",
            "mapping_version", "observability_v4", "eligibility_rule_v4", "eligibility_rule_json",
            "complementary_survey_v4", "not_observable_v4", "mapping_flags_v4", "mapping_rationale_v4",
            "eligibility_status_v4", "eligible_share_pct_v4", "eligible_share_pct_geo_v4",
            "eligibility_conditions_applied_v4", "eligibility_flags_v4",
            "eligibility_status", "eligible_share_pct", "eligible_share_pct_geo", "eligible_share_pct_v3"]
    for c in take:
        if c in V and c not in M:
            M[c] = V[c].values
        elif c in V and c in M:
            M[c + "__v"] = V[c].values
    M = M.rename(columns={"eligibility_status": "eligibility_status_v2", "eligible_share_pct": "eligible_share_pct_v2",
                          "eligible_share_pct_geo": "eligible_share_pct_geo_v2"})
    M["source_key"] = "r" + M["row_id"].astype(int).astype(str)
    M["eval_survey"] = "EU-SILC"; M["eval_wave"] = M["Year"]
    return M


def load_pre(base, log):
    P = pd.read_excel(os.path.join(base, "Cross-Country Files", "Fiscal_Dataset_1994_2003_v4_mapping.xlsx"), sheet_name="Data")
    P["source_key"] = P["id_v4"]
    log.append(f"1994-2003: {len(P)} rows from the 12 country files (re-mapped with prompt v2.2).")
    return P


def fix_target_flags(M, base, log, keep=False):
    """The 2004-2024 master flags as targeted (TRUE) measures that the country files, the
    extraction output validated against the hand coding, flag as not targeted. Most have no
    target description. Restore the country-file flag and clear the survey mapping and
    eligibility of those rows (they are not targeted, so they have no eligible population)."""
    files = sorted(glob.glob(os.path.join(base, "Excel Output", "*_1994_2024_Extended_v2.xlsx")))
    if keep or not files:
        log.append("target flags: master values kept" + ("" if keep else " (country files not found)") + "."); return M
    norm = lambda x: re.sub(r"\s+", " ", XML_JUNK.sub("", str(x))).strip().lower()
    C = pd.concat([pd.read_excel(f, sheet_name="Data", usecols=lambda c: c in ("Country", "Year", "Measure", "target_population_found"))
                   .query("Year >= 2004") for f in files], ignore_index=True)
    C["_k"] = C.Country + "|" + C.Year.astype(str) + "|" + C.Measure.map(norm); C["_n"] = C.groupby("_k").cumcount()
    k = M.Country + "|" + M.Year.astype(str) + "|" + M.Measure.map(norm); n = k.groupby(k).cumcount()
    look = C.set_index(["_k", "_n"])["target_population_found"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
    cf = pd.Series([look.get((a, b), np.nan) for a, b in zip(k, n)], index=M.index)
    mt = M.target_population_found.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])
    bad = mt & cf.eq(False)
    M["target_population_found_master"] = M["target_population_found"]
    M.loc[bad, "target_population_found"] = False
    clear = ["observability_v4", "eligibility_rule_v4", "eligibility_rule_json", "complementary_survey_v4", "not_observable_v4",
             "mapping_flags_v4", "mapping_rationale_v4", "mapping_version", "eligible_share_pct_v4", "eligible_share_pct_geo_v4",
             "eligibility_conditions_applied_v4", "eligibility_flags_v4"]
    for c in clear:
        if c in M: M.loc[bad, c] = np.nan
    M.loc[bad, "eligibility_status_v4"] = "NOT TARGETED"
    by = M.loc[bad, "Country"].value_counts().to_dict()
    log.append(f"target flags: {int(bad.sum())} measures of 2004-2024 are TRUE in the master but FALSE in the country files "
               f"(the validated extraction output; {M.loc[bad, 'target_population_summary_en'].isna().mean():.0%} have no target description). "
               f"Restored to FALSE, survey mapping and eligibility cleared; master value kept in the legacy column "
               f"target_population_found_master. By country: {by}. "
               f"{int(cf.isna().sum())} master rows had no country-file match and keep the master value.")
    return M


def add_excerpts(D, base, log):
    """source_excerpt_original is kept in the country files only: bring it to the 2004+ rows by
    (Country, Year, Measure, order of occurrence)."""
    files = sorted(glob.glob(os.path.join(base, "Excel Output", "*_1994_2024_Extended_v2.xlsx")))
    if not files:
        log.append("source excerpts for 2004-2024: country files not found, column left empty."); return D
    parts = []
    for f in files:
        c = pd.read_excel(f, sheet_name="Data", usecols=lambda x: x in ("Country", "Year", "Measure", "source_excerpt_original"))
        parts.append(c[c.Year >= 2004])
    C = clean_text(pd.concat(parts, ignore_index=True))
    C["_k"] = C.Country.astype(str) + "|" + C.Year.astype(str) + "|" + C.Measure.astype(str).str.strip()
    C["_n"] = C.groupby("_k").cumcount()
    m = D.Year >= 2004
    k = D.loc[m, "Country"].astype(str) + "|" + D.loc[m, "Year"].astype(str) + "|" + D.loc[m, "Measure"].astype(str).str.strip()
    n = k.groupby(k).cumcount()
    look = C.set_index(["_k", "_n"])["source_excerpt_original"]
    vals = [look.get((a, b), np.nan) for a, b in zip(k, n)]
    D.loc[m, "source_excerpt_original"] = vals
    got = pd.Series(vals).notna().sum()
    log.append(f"source excerpts for 2004-2024 matched from the country files: {got} of {m.sum()} rows.")
    return D


def harmonise(M, P, gdp, log):
    # rename v4 columns to release names
    ren = {"observability_v4": "survey_observability", "eligibility_rule_v4": "eligibility_rule",
           "complementary_survey_v4": "complementary_survey", "not_observable_v4": "not_observable_criteria",
           "mapping_flags_v4": "mapping_flags", "mapping_rationale_v4": "mapping_rationale",
           "eligibility_status_v4": "eligibility_status", "eligible_share_pct_v4": "eligible_share_pct",
           "eligible_share_pct_geo_v4": "eligible_share_pct_geo",
           "eligibility_conditions_applied_v4": "eligibility_conditions_applied",
           "eligibility_flags_v4": "eligibility_flags", "group_corrected": "target_group"}
    M = M.rename(columns=ren); P = P.rename(columns=ren)
    D = pd.concat([P, M], ignore_index=True, sort=False)
    D = clean_text(D).copy()
    D["Year"] = D["Year"].astype(int)
    D = D.sort_values(["Country", "Year"], kind="stable").reset_index(drop=True)

    # identification
    D["country_name"] = D.Country.map(S.COUNTRY_NAMES)
    D["welfare_regime"] = D.Country.map(S.WELFARE_REGIME)
    D["survey_period"] = np.where(D.Year >= 2004, "EU-SILC (2004-2024)", "ECHP (1994-2003)")
    D["category_label"] = D.Category.map(S.CATEGORY_LABELS)
    D["tax_or_spending"] = D.Category.map(lambda c: "Tax" if c in S.TAX_CODES else ("Spending" if pd.notna(c) else np.nan))
    chan = M.groupby("Category").fiscal_channel.agg(lambda s: s.mode().iloc[0]).to_dict()
    D["fiscal_channel"] = D["fiscal_channel"].where(D["fiscal_channel"].notna(), D.Category.map(chan))
    D["measure_id"] = D.Country + "-" + D.Year.astype(str) + "-" + (D.groupby(["Country", "Year"]).cumcount() + 1).astype(str).str.zfill(4)

    # fiscal impact
    D["impact_unit"] = np.where(D.Country == "DNK", "DKK bn", "EUR bn")
    pre = D.Year < 2004
    g = gdp.set_index(["Country", "Year"]).gdp_nominal_nc_mn / 1000          # bn, currency of the impacts
    gnc = pd.Series([g.get((c, y), np.nan) for c, y in zip(D.Country, D.Year)], index=D.index)
    D.loc[pre, "gdp_nominal_EURbn"] = np.where(D.loc[pre, "Country"] == "DNK", gnc[pre] / DKK_EUR, gnc[pre]).round(1)
    for src, dst in [("Impact t", "Impact_t_pctGDP"), ("Impact t+1", "Impact_t1_pctGDP"), ("Impact t+2", "Impact_t2_pctGDP"),
                     ("Impact t+3", "Impact_t3_pctGDP"), ("Impact t+4", "Impact_t4_pctGDP")]:
        D.loc[pre, dst] = (pd.to_numeric(D.loc[pre, src], errors="coerce") / gnc[pre] * 100).round(4)
    st = D.loc[pre].groupby(["Country", "Year"]).Impact_t_pctGDP.sum()
    D.loc[pre, "country_year_stance_pctGDP"] = [round(st.get((c, y), np.nan), 4) for c, y in zip(D.loc[pre, "Country"], D.loc[pre, "Year"])]
    D.loc[pre, "fiscal_phase"] = np.where(D.loc[pre, "country_year_stance_pctGDP"] > 0, "CONSOLIDATION", "EXPANSION")
    it = pd.to_numeric(D.loc[pre, "Impact t"], errors="coerce")
    D.loc[pre, "measure_direction"] = np.select([it > 0, it < 0], ["consolidation (extractive)", "expansion (supportive)"], "neutral")
    log.append("1994-2003: % of GDP, stance, fiscal phase and measure direction computed with Eurostat GDP "
               "(nama_10_gdp, current prices; 1994 backcast for 9 countries), same definitions as the master.")

    # targeting
    D["target_population_found"] = to_bool(D["target_population_found"])
    D["vulnerable_flag"] = to_bool(D["vulnerable_flag"])
    for c in [c for c in D if c.startswith("vcat_")]:
        D[c] = to_bool(D[c])
        D.loc[(D.Year >= 2004) & D[c].isna(), c] = False
    F = dim_flags(D)
    D["n_target_dimensions"] = F.sum(axis=1).astype(int)
    D["target_dimensions"] = F.apply(lambda r: "; ".join(k for k, v in r.items() if v), axis=1).replace("", np.nan)

    # motivation
    for c in ["motivation_category", "motivation_category_2", "motivation_category_2_rule", "motivation_timing"]:
        D[c] = pd.to_numeric(D[c], errors="coerce").astype("Int64")
    D["motivation_label"] = D.motivation_category.map(S.MOTIVE_LABELS)
    D["motivation_label_2"] = D.motivation_category_2.map(S.MOTIVE_LABELS)
    D["motivation_timing_label"] = D.motivation_timing.map(S.TIMING_LABELS)
    for c in ["exog_cycle", "exog_distribution", "motivation_multi", "motivation_v2_review"]:
        D[c] = to_bool(D[c])

    # mapping
    D["complementary_survey"] = D["complementary_survey"].map(readable_cs)
    D.loc[D.target_population_found != True, ["survey_observability", "eligibility_rule", "eval_survey", "eval_wave"]] = np.nan  # noqa: E712
    D["in_analytic_sample"] = D["in_analytic_sample"].map(lambda v: {"YES": True, "yes": True, "no": False, "NO": False}.get(v, v) if pd.notna(v) else np.nan)
    return D


SUBNATIONAL = re.compile(
    r"^\s*(?:the\s+|all\s+|a\s+limited\s+number\s+of\s+|selected\s+|some\s+|certain\s+)?"
    r"(?:[A-Za-z\u00C0-\u00FF'\-]+\s+){0,3}?"
    r"(?:municipalit|local\s+(?:government|authorit|entit|council|bodies|administration)|regional\s+(?:government|authorit)|"
    r"regions\b|autonomous\s+(?:regions|communit|provinces)|provinces\b|l(?:\u00E4|ae)nder\b|communes\b|comuni\b|gemeenten\b|"
    r"kunnat\b|hospital\s+districts|joint\s+municipal|sub-?national\s+government|local\s+and\s+regional)", re.I)

MAPPING_COLS = ["survey_observability", "eligibility_rule", "eligibility_rule_json", "complementary_survey", "not_observable_criteria",
                "mapping_rationale", "mapping_flags", "mapping_version", "eval_survey", "eval_wave", "eligibility_rule_echp",
                "eligibility_rule_echp_json", "echp_status", "echp_flags", "eligible_share_pct", "eligible_share_pct_geo",
                "eligibility_conditions_applied", "eligibility_flags"]


def _motive_derived(D, idx):
    """Recompute the fields derived from the motivation codes (codebook sections 3-4) for rows idx."""
    m1 = D.loc[idx, "motivation_category"]; m2 = D.loc[idx, "motivation_category_2"]; tim = D.loc[idx, "motivation_timing"]
    D.loc[idx, "motivation_label"] = m1.map(S.MOTIVE_LABELS)
    D.loc[idx, "motivation_label_2"] = m2.map(S.MOTIVE_LABELS)
    D.loc[idx, "motivation_timing_label"] = tim.map(S.TIMING_LABELS)
    D.loc[idx, "exog_cycle"] = [None if pd.isna(t) else bool(t != 1) for t in tim]
    D.loc[idx, "exog_distribution"] = [None if pd.isna(a) else bool(a != 3 and (pd.isna(b) or b != 3)) for a, b in zip(m1, m2)]
    D.loc[idx, "motivation_multi"] = [bool(pd.notna(b)) for b in m2]
    D.loc[idx, "motivation_pair"] = [np.nan if pd.isna(a) else (f"{min(a, b)}+{max(a, b)}" if pd.notna(b) else f"{a}") for a, b in zip(m1, m2)]


def apply_impact_corrections(D, log):
    """Corrections of fiscal amounts found by re-reading the official tables line by line
    (Pipeline/impact_corrections_v1_6.csv; Italy 2003-2024, Portugal 2015-2024 and the source check of the other
    countries). An optional column new_year re-dates an entry (from release 1.9: to the budget year of its first announcement).
    Each row gives the corrected Impact t ... t+5 of one measure and the values it replaces; the build stops if
    the base files no longer hold the replaced values. % of GDP, direction, stance and fiscal phase are recomputed.
    Old and new values go to Data/FPI_impact_corrections_log.csv."""
    parts = []
    for ver, fn in IMPACT_FILES:
        path = os.path.join(HERE, fn)
        if not os.path.exists(path): raise SystemExit(f"{fn} not found in the Pipeline folder")
        c = pd.read_csv(path, dtype=str, keep_default_na=False); c["release"] = ver
        if "new_year" not in c: c["new_year"] = ""
        parts.append(c)
    C = pd.concat(parts, ignore_index=True)
    if C.duplicated(["release", "measure_id"]).any(): raise SystemExit("impact corrections: a measure appears twice in one file")
    # a later release may correct a measure again: files are applied in order and each checks the values it replaces
    IMP = ["Impact t", "Impact t+1", "Impact t+2", "Impact t+3", "Impact t+4", "Impact t+5"]
    PCT = ["Impact_t_pctGDP", "Impact_t1_pctGDP", "Impact_t2_pctGDP", "Impact_t3_pctGDP", "Impact_t4_pctGDP"]
    pos = pd.Series(D.index, index=D.measure_id)
    for k in IMP: D[k] = pd.to_numeric(D[k], errors="coerce")
    rec = []; keys = set(); moved = []
    for r in C.to_dict("records"):
        mid = r["measure_id"]
        if mid not in pos: raise SystemExit(f"impact correction for unknown measure {mid}")
        i = pos[mid]
        if not str(D.at[i, "Measure"]).startswith(r["measure_check"]):
            raise SystemExit(f"{mid}: Measure text does not match the impact correction file (IDs shifted?)")
        old = [0.0 if pd.isna(D.at[i, k]) else float(D.at[i, k]) for k in IMP]
        exp = [float(r["old " + k]) for k in IMP]; new = [float(r[k]) for k in IMP]
        if not np.allclose(old, exp, atol=1e-6):
            raise SystemExit(f"{mid}: the base files hold {old}, the correction file expects {exp} (base files changed?)")
        for k, o, n in zip(IMP, old, new):
            if k == "Impact t+5" and pd.isna(D.at[i, k]) and n == 0: continue
            D.at[i, k] = n
        ny = str(r.get("new_year", "")).strip()
        if ny:                                   # the entry belongs to another year: it is re-dated
            ny = int(float(ny)); oy = int(D.at[i, "Year"])
            gy = D.loc[(D.Country == D.at[i, "Country"]) & (D.Year == ny) & (D.index != i), "gdp_nominal_EURbn"].dropna()
            if gy.empty: raise SystemExit(f"{mid}: no GDP for {D.at[i, 'Country']} {ny}")
            if (oy >= 2004) != (ny >= 2004): raise SystemExit(f"{mid}: a move across 2003/2004 is not supported")
            keys.add((D.at[i, "Country"], oy)); D.at[i, "Year"] = ny; D.at[i, "gdp_nominal_EURbn"] = float(gy.iloc[0]); moved.append((mid, oy, ny))
        g = float(D.at[i, "gdp_nominal_EURbn"]) * (DKK_EUR if D.at[i, "Country"] == "DNK" else 1.0)   # GDP in the currency of the impacts
        for k, p in zip(IMP, PCT): D.at[i, p] = round(float(D.at[i, k]) / g * 100, 4)
        D.at[i, "measure_direction"] = "consolidation (extractive)" if new[0] > 0 else ("expansion (supportive)" if new[0] < 0 else "neutral")
        note = f"v{r['release']} impact correction: " + r["issue"] + ("; first-year amount of the benchmark kept" if r["first_year_kept"] == "TRUE" else "")
        if ny: note += f"; dated {oy} in earlier releases (measure_id unchanged)"
        prev = D.at[i, "correction_notes"] if "correction_notes" in D else np.nan
        if "correction_notes" not in D: D["correction_notes"] = pd.Series([None] * len(D), index=D.index, dtype=object)
        D.at[i, "correction_notes"] = note if pd.isna(prev) or str(prev).strip() == "" else f"{prev} | {note}"
        keys.add((D.at[i, "Country"], int(D.at[i, "Year"])))
        d = dict(measure_id=mid, Country=D.at[i, "Country"], Year=int(D.at[i, "Year"]), Measure=D.at[i, "Measure"], issue=r["issue"],
                 first_year_kept=r["first_year_kept"], year_before=(oy if ny else ""))
        for k, o, n in zip(IMP, old, new): d["old " + k] = o
        for k, o, n in zip(IMP, old, new): d["new " + k] = n
        d.update(source_table=r["source_table"], source_line=r["source_line"], note=r["note"]); rec.append(d)
    ch = []
    for c, y in sorted(keys):
        m = (D.Country == c) & (D.Year == y)
        s0 = D.loc[m, "country_year_stance_pctGDP"].iloc[0]
        s1 = round(float(pd.to_numeric(D.loc[m, "Impact_t_pctGDP"], errors="coerce").sum()), 4)
        D.loc[m, "country_year_stance_pctGDP"] = s1
        D.loc[m, "fiscal_phase"] = "CONSOLIDATION" if s1 > 0 else "EXPANSION"
        if abs(s1 - s0) >= 0.005: ch.append(f"{c} {y}: {s0:+.2f} -> {s1:+.2f}")
    L = pd.DataFrame(rec)
    if moved:
        D["survey_period"] = np.where(D.Year >= 2004, "EU-SILC (2004-2024)", "ECHP (1994-2003)")
        log.append(f"impact corrections: {len(moved)} entries re-dated (measure_id unchanged): "
                   + "; ".join(f"{m} {a}->{b}" for m, a, b in moved) + ".")
    log.append(f"impact corrections: {len(L)} measures ({L.groupby('Country').size().to_dict()}; by issue {L.issue.value_counts().to_dict()}); "
               f"{int((L.first_year_kept == 'TRUE').sum())} keep the first-year amount of the benchmark. Stance before superseded entries are "
               f"removed (% of GDP), changes of 0.005 or more: {'; '.join(ch) if ch else 'none'}. Old and new values in Data/FPI_impact_corrections_log.csv.")
    return D, L


def apply_corrections(D, log):
    """Point corrections found by the independent validation (Pipeline/corrections_v1_1.csv).
    Each row sets one field of one measure; the old value is kept in Data/FPI_corrections_log.csv.
    Derived fields are recomputed; a measure set to not targeted loses its survey mapping."""
    parts = []
    for ver, fn in CORRECTIONS:
        path = os.path.join(HERE, fn)
        if not os.path.exists(path):
            log.append(f"corrections v{ver}: none applied ({fn} not found)."); continue
        c = pd.read_csv(path, dtype=str, keep_default_na=False); c.insert(0, "release", ver); parts.append(c)
    if not parts: return D, pd.DataFrame()
    C = pd.concat(parts, ignore_index=True)
    pos = pd.Series(D.index, index=D.measure_id)
    rec = []
    for r in C.itertuples(index=False):
        if r.measure_id not in pos:
            raise SystemExit(f"correction for unknown measure {r.measure_id}")
        i = pos[r.measure_id]
        if not str(D.at[i, "Measure"]).startswith(r.measure_check):
            raise SystemExit(f"{r.measure_id}: Measure text does not match the correction file (IDs shifted?)")
        old = D.at[i, r.field] if r.field in D else np.nan
        v = r.new_value
        if r.field == "target_population_found" or r.field == "vulnerable_flag" or r.field.startswith("vcat_"):
            v = v.upper() == "TRUE"
        elif r.field in ("motivation_category", "motivation_category_2", "motivation_timing"):
            v = int(v)
        elif r.field in ("eligible_share_pct", "eligible_share_pct_geo"):
            v = float(v)
        if r.field not in D:
            D[r.field] = pd.Series(np.nan, index=D.index, dtype=object)
        elif pd.api.types.is_float_dtype(D[r.field]) and D[r.field].isna().all():
            D[r.field] = D[r.field].astype(object)   # empty new field (e.g. target_income_tested): text values allowed
        if isinstance(v, str) and pd.api.types.is_float_dtype(D[r.field]):
            v = float(v) if v.strip() != "" else np.nan   # numeric field; empty string = clear
        elif isinstance(v, str) and v == "":
            v = np.nan
        D.at[i, r.field] = v
        rec.append(dict(release=r.release, measure_id=r.measure_id, Country=D.at[i, "Country"], Year=int(D.at[i, "Year"]), Measure=D.at[i, "Measure"],
                        field=r.field, old_value=old, new_value=v, criterion=r.criterion, evidence=r.evidence))
        if r.field == "target_population_found" and v is False:
            for c in MAPPING_COLS:
                if c in D: D.at[i, c] = np.nan
            if D.at[i, "Year"] >= 2004: D.at[i, "eligibility_status"] = "NOT TARGETED"
        if r.field.startswith("motivation_"):
            D.at[i, "motivation_v2_method"] = "manual"
    L = pd.DataFrame(rec)
    idx = pos[L.measure_id.unique()].values
    _motive_derived(D, idx)
    for i in idx:
        Li = L[L.measure_id == D.at[i, "measure_id"]]
        for ver, Lv in Li.groupby("release"):
            what = "validation correction" if ver == "1.1" else "external-validation correction"
            note = f"v{ver} {what}: " + "; ".join(Lv.field)
            prev = D.at[i, "correction_notes"] if "correction_notes" in D else np.nan
            D.at[i, "correction_notes"] = note if pd.isna(prev) or str(prev).strip() == "" else f"{prev} | {note}"
    F = dim_flags(D)
    D["n_target_dimensions"] = F.sum(axis=1).astype(int)
    D["target_dimensions"] = F.apply(lambda r: "; ".join(k for k, v in r.items() if v), axis=1).replace("", np.nan)
    for ver, Lv in L.groupby("release"):
        log.append(f"corrections v{ver}: {len(Lv)} field changes on {Lv.measure_id.nunique()} measures.")
    log.append(f"corrections, all releases: {len(L)} field changes on {L.measure_id.nunique()} measures "
               f"(targeting {int((L.field.str.startswith('target_') | L.field.isin(['vulnerable_flag']) | L.field.str.startswith('vcat_')).sum())}, motivation "
               f"{int(L.field.str.startswith('motivation_').sum())}, survey mapping/eligibility "
               f"{int((~(L.field.str.startswith('target_') | L.field.isin(['vulnerable_flag']) | L.field.str.startswith('vcat_')) & ~L.field.str.startswith('motivation_')).sum())}). "
               f"Old values in Data/FPI_corrections_log.csv.")
    return D, L


def apply_superseded(D, log):
    """Entries that repeat measures recorded elsewhere in the same country-year, or that are not discretionary
    (Pipeline/superseded_v1_6.csv). They stay in the file, flagged, so that measure_id values do not shift;
    the country-year stance and the fiscal phase are recomputed without them, and they leave the analytic sample."""
    D["superseded"] = False; D["superseded_by"] = pd.Series([None] * len(D), index=D.index, dtype=object)
    parts = []
    for fn in SUPERSEDED_FILES:
        path = os.path.join(HERE, fn)
        if not os.path.exists(path): raise SystemExit(f"{fn} not found in the Pipeline folder")
        parts.append(pd.read_csv(path, dtype=str, keep_default_na=False))
    S_ = pd.concat(parts, ignore_index=True)
    if not S_.measure_id.is_unique: raise SystemExit("superseded lists: a measure appears twice")
    pos = pd.Series(D.index, index=D.measure_id)
    for r in S_.itertuples(index=False):
        if r.measure_id not in pos: raise SystemExit(f"superseded list: unknown measure {r.measure_id}")
        i = pos[r.measure_id]
        if not str(D.at[i, "Measure"]).startswith(r.measure_check):
            raise SystemExit(f"{r.measure_id}: Measure text does not match the superseded list (IDs shifted?)")
        D.at[i, "superseded"] = True; D.at[i, "superseded_by"] = r.superseded_by
    keys = D.loc[D.superseded, ["Country", "Year"]].drop_duplicates()
    old = {}
    for c, y in keys.itertuples(index=False):
        m = (D.Country == c) & (D.Year == y)
        old[(c, y)] = D.loc[m, "country_year_stance_pctGDP"].iloc[0]
        st = round(float(pd.to_numeric(D.loc[m & ~D.superseded, "Impact_t_pctGDP"], errors="coerce").sum()), 4)
        D.loc[m, "country_year_stance_pctGDP"] = st
        D.loc[m, "fiscal_phase"] = "CONSOLIDATION" if st > 0 else "EXPANSION"
    n_s = int((D.superseded & D.in_analytic_sample.eq(True)).sum())
    D.loc[D.superseded, "in_analytic_sample"] = False
    ch = "; ".join(f"{c} {y}: {old[(c, y)]:+.2f} -> {D.loc[(D.Country == c) & (D.Year == y), 'country_year_stance_pctGDP'].iloc[0]:+.2f}"
                   for c, y in sorted(old))
    log.append(f"superseded entries: {int(D.superseded.sum())} flagged ({D[D.superseded].groupby('Country').size().to_dict()}); "
               f"{n_s} leave the analytic sample. Stance recomputed without them (% of GDP): {ch}.")
    return D


def flag_timing(D, log):
    """Measures that only shift the timing of tax collection or refunds (Pipeline/timing_measures_v1_8.csv, _v1_9.csv, _v1_10.csv)."""
    t = pd.concat([pd.read_csv(os.path.join(HERE, f), dtype=str) for f in TIMING_FILES], ignore_index=True)
    unknown = set(t.measure_id) - set(D.measure_id)
    if unknown: raise SystemExit(f"timing measures: unknown measures {sorted(unknown)}")
    D["timing_measure"] = D.measure_id.isin(set(t.measure_id))
    log.append(f"timing_measure: {int(D.timing_measure.sum())} collection-timing measures flagged.")
    return D


def flag_subnational(D, log):
    """Deterministic flag, no recoding: the stated recipients are sub-national governments."""
    s = D.target_population_summary_en.fillna("").astype(str)
    D["target_recipient_subnational"] = (D.target_population_found == True) & s.map(lambda x: bool(SUBNATIONAL.search(x)))  # noqa: E712
    n = int(D.target_recipient_subnational.sum())
    log.append(f"target_recipient_subnational: {n} targeted measures whose stated recipients are sub-national governments "
               f"({int((D.target_recipient_subnational & (D.Year >= 2004)).sum())} in 2004-2024). Flag only; codes unchanged.")
    return D


# ─────────────────────────────────────────────────────────────────────────────
# 2. writing
# ─────────────────────────────────────────────────────────────────────────────

def columns_for(layers):
    return [(lay, c) for lay in layers for c in S.C[lay]]


def write_xlsx(path, sheets, readme_lines=None):
    """sheets: list of (name, DataFrame, layers or None). Data sheets get a coloured layer band."""
    with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
        wb = xw.book
        if readme_lines:
            ws = wb.add_worksheet("README"); ws.set_column(0, 0, 130)
            h = wb.add_format({"bold": True, "font_size": 14}); w = wb.add_format({"text_wrap": True, "valign": "top"})
            for i, line in enumerate(readme_lines):
                ws.write(i, 0, line, h if i == 0 else w)
            lay = wb.add_format({"bold": True})
            r = len(readme_lines) + 1; ws.write(r, 0, "Colour key of the column layers", lay)
            for k, title, dark, light, desc in S.LAYERS:
                r += 1; ws.write(r, 0, f"{title}: {desc}", wb.add_format({"bg_color": light, "text_wrap": True, "left": 6, "left_color": dark}))
        for name, df, layers in sheets:
            if layers is None:
                df.to_excel(xw, sheet_name=name, index=False)
                ws = xw.sheets[name]
                ws.set_column(0, max(0, len(df.columns) - 1), 16); ws.freeze_panes(1, 1)
                if "layer" in df.columns:          # dictionary: colour each row by its layer
                    light = {t: l for _, t, _, l, _ in S.LAYERS}
                    fmts = {t: wb.add_format({"bg_color": l, "text_wrap": True, "valign": "top"}) for t, l in light.items()}
                    for i, t in enumerate(df["layer"], start=1):
                        ws.set_row(i, None, fmts.get(t))
                    ws.set_column(3, 3, 70); ws.set_column(8, 8, 60); ws.autofilter(0, 0, len(df), len(df.columns) - 1)
                continue
            cols = columns_for(layers)
            names = [c[0] for _, c in cols]
            out = df.reindex(columns=names)
            out.to_excel(xw, sheet_name=name, index=False, startrow=1)
            ws = xw.sheets[name]
            start = 0
            for k in layers:
                lay = next(x for x in S.LAYERS if x[0] == k)
                n = len(S.C[k])
                band = wb.add_format({"bold": True, "font_color": "white", "bg_color": lay[2], "align": "left", "border": 1})
                if n > 1: ws.merge_range(0, start, 0, start + n - 1, lay[1], band)
                else: ws.write(0, start, lay[1], band)
                hdr = wb.add_format({"bold": True, "bg_color": lay[3], "text_wrap": True, "valign": "top", "border": 1})
                for j, (cname, label, desc, cov) in enumerate(S.C[k]):
                    ws.write(1, start + j, cname, hdr)
                    ws.write_comment(1, start + j, f"{label}\n{desc}\nCoverage: {cov}", {"x_scale": 2, "y_scale": 1.5})
                start += n
            wide = {"Measure": 60, "target_population_summary_en": 50, "motivation_specific": 40, "source_excerpt_original": 50,
                    "eligibility_rule": 45, "mapping_rationale": 45, "Source": 30, "category_label": 26}
            for j, n_ in enumerate(names):
                ws.set_column(j, j, wide.get(n_, 14))
            ws.set_row(1, 45)
            ws.freeze_panes(2, 3)
            ws.autofilter(1, 0, 1 + len(out), len(names) - 1)


def summary_tables(D, elig):
    T = D[D.target_population_found == True]  # noqa: E712
    rows = []
    for c, g in D.groupby("Country"):
        t = g[g.target_population_found == True]  # noqa: E712
        r = {"Country": c, "country_name": S.COUNTRY_NAMES.get(c), "measures": len(g),
             "years": f"{g.Year.min()}-{g.Year.max()}", "targeted_%": round(100 * g.target_population_found.eq(True).mean(), 1),
             "observable_in_survey_%_of_targeted": round(100 * t.survey_observability.isin(["full", "partial"]).mean(), 1) if len(t) else np.nan,
             "cyclical_%": round(100 * g.motivation_timing.eq(1).mean(), 1),
             "doubly_exogenous_%": round(100 * (g.exog_cycle.eq(True) & g.exog_distribution.eq(True)).mean(), 1),
             "multi_purpose_%": round(100 * g.motivation_multi.eq(True).mean(), 1)}
        for k, lab in S.MOTIVE_LABELS.items():
            r[f"motive_{k}_{lab}_%"] = round(100 * g.motivation_category.eq(k).mean(), 1)
        if elig:
            s = pd.to_numeric(g.eligible_share_pct, errors="coerce")
            r["median_eligible_share_%"] = round(s.median(), 1) if s.notna().any() else np.nan
            r["in_analytic_sample"] = int(g.in_analytic_sample.eq(True).sum())
        rows.append(r)
    by_country = pd.DataFrame(rows)
    by_year = D.pivot_table(index="Year", columns="Country", values="measure_id", aggfunc="count", fill_value=0).reset_index()
    motive_timing = pd.crosstab(D.motivation_label, D.motivation_timing_label).reset_index()
    F = dim_flags(T)
    target_dims = pd.DataFrame({"dimension": ["age", "income", "employment status", "household type", "sector", "region (sub-national)", "other criteria"],
                                "measures_%_of_targeted": [round(100 * F[c].mean(), 1) for c in F.columns]})
    return [("Summary by country", by_country, None), ("Measures by year", by_year, None),
            ("Motive x timing", motive_timing, None), ("Targeting dimensions", target_dims, None)]


def dictionary(D_full, D_silc):
    rows = []
    for k, title, dark, light, desc in S.LAYERS:
        for name, label, d, cov in S.C[k]:
            src = D_silc if k == "elig" else D_full
            filled = src[name].notna().mean() if name in src else np.nan
            vals = ""
            if name in src and src[name].nunique() <= 15 and src[name].notna().any():
                vals = " | ".join(f"{v} ({n})" for v, n in src[name].value_counts().head(15).items())
            rows.append(dict(layer=title, column=name, label=label, description=d, coverage=cov,
                             in_1994_2024_file=k != "elig", in_2004_2024_file=True,
                             filled_pct=round(100 * filled, 1) if pd.notna(filled) else np.nan, values=vals))
    return pd.DataFrame(rows)


def readme_text(D_full, D_silc, log, when):
    n_t = int(D_full.target_population_found.eq(True).sum())
    lines = [
        f"# Fiscal Policy and Inequality (FPI) narrative dataset — release {VERSION}",
        "",
        f"Built {when} by `Pipeline/build_release.py`. Author: Barbara Schirato (Maastricht University).",
        "",
        "Measure-level narrative dataset of discretionary fiscal measures in 12 EU countries, 1994-2024, extending "
        "Alesina, Favero and Giavazzi (2019) with the distributional target of each measure, its motivation, and the "
        "household-survey population it reaches.",
        "",
        "## What is in this folder",
        "",
        "| Path | Content |",
        "|---|---|",
        f"| `Data/FPI_measures_1994_2024.xlsx` / `.csv` | All {len(D_full):,} measures, 1994-2024, layers 1-6 (for targeting and motivation statistics). |",
        f"| `Data/FPI_measures_2004_2024_eligibility.xlsx` / `.csv` | The {len(D_silc):,} measures of the EU-SILC period, layers 1-7 (adds eligibility shares). |",
        "| `Data/FPI_dictionary.xlsx` / `.csv` | Every column: layer, label, definition, coverage, share filled, values. |",
        "| `Data/Supplementary/` | Eligibility rules in long format (EU-SILC and ECHP), ECHP concordance, GDP series, and the legacy columns of earlier pipeline versions. |",
        "| `Countries/<ISO3>/` | One workbook per country with both datasets and a summary. |",
        "| `Data/FPI_corrections_log.xlsx` / `.csv` | Every correction applied in this release, with old and new value, criterion and evidence. |",
        "| `Pipeline/` | The orchestrator of the full run, this builder, the column schema and the correction table. |",
        "",
        "## The information layers (colour-coded in every workbook)",
        "",
        "| Layer | Content |",
        "|---|---|",
    ] + [f"| {t} | {d} |" for _, t, _, _, d in S.LAYERS] + [
        "",
        "Row 1 of each data sheet shows the layer band, row 2 the column names (hover for the definition), with filters on "
        "every column: sort or filter by country, year, AFG category, motive, timing, trigger, target group, observability.",
        "",
        "## Key numbers",
        "",
        f"- Measures 1994-2024: {len(D_full):,} (1994-2003: {int((D_full.Year < 2004).sum()):,}; 2004-2024: {int((D_full.Year >= 2004).sum()):,}).",
        f"- Targeted measures: {n_t:,} ({100 * n_t / len(D_full):.0f}%).",
        f"- Observable in household surveys (full or partial), share of targeted: "
        f"{100 * D_full.loc[D_full.target_population_found.eq(True), 'survey_observability'].isin(['full', 'partial']).mean():.0f}%.",
        f"- Cyclical timing: {100 * D_full.motivation_timing.eq(1).mean():.1f}%; doubly exogenous (cycle and distribution): "
        f"{100 * (D_full.exog_cycle.eq(True) & D_full.exog_distribution.eq(True)).mean():.1f}%.",
        f"- Eligibility shares (2004-2024): {int(pd.to_numeric(D_silc.eligible_share_pct, errors='coerce').notna().sum()):,} measures; "
        f"analytic sample {int(D_silc.in_analytic_sample.eq(True).sum()):,}.",
        "",
        "## Conventions",
        "",
        "- Impacts: positive = deficit-reducing (consolidation), negative = expansionary. EUR bn, pre-euro amounts converted "
        "at the irrevocable euro rates; Denmark in DKK bn throughout (use the % of GDP columns to compare across countries).",
        "- `Year` is the budget year in which the measure is first announced (AFG convention): a budget presented in autumn of "
        "t-1 for year t, and announcements made with it, count as year t; stability programmes, spring and autumn updates, "
        "supplementary budgets and other decisions count as the year in which they are made. Impact t is the effect in that "
        "year and may be zero for a measure announced for later years; Impact t+1 ... t+5 are first differences.",
        "- 1994-2003 measures are mapped to the ECHP (nearest wave, 1994-2001); eligibility shares are computed for 2004-2024 only.",
        "- Survey rules use canonical EU-SILC variables valid in every wave; `@hh` = any member of the household.",
        "- Motivation: `motivation_category_2` is conservative (model-coded); `motivation_category_2_rule` is the lenient alternative.",
        "",
        "## Validation and corrections (release 1.1)",
        "",
        "Release 1.0 was validated against independent hand codes of 12 country-years (394 measures), reproduced with a re-run "
        "of the pipeline model, and checked with three models from other providers (Opus 5.5, GPT-6 Astra, Gemini 3.1 Pro) on "
        "the same procedure. Release 1.1 applies only corrections that follow mechanically from that exercise:",
        "",
        "- a code is changed where the human coder and all three independent models agree against the release "
        "(targeting 7 measures, cyclical timing 4, primary motive 2), with the consequences for the survey mapping;",
        "- one survey rule (PRT-2023-0012) that covered 99.9% of households for a measure aimed at vulnerable households is "
        "replaced by the rule with the median eligible share of the three independent models;",
        "- `target_recipient_subnational` flags targeted measures whose recipients are sub-national governments, so they can be "
        "excluded in robustness checks. Codes are not changed: the hand coding treats a selected subset of regions or "
        "municipalities as geographic targeting.",
        "",
        "Validation statistics refer to release 1.0 (before these corrections). `in_analytic_sample` is carried over unchanged.",
        "",
        "## External validation and corrections (release 1.2)",
        "",
        "Eligibility shares were compared with administrative counts of programme recipients or liable taxpayers (Tier B of the "
        "external validation). Release 1.2 corrects survey rules only where a benchmark exposed a misreading of the statute that can be "
        "fixed with observed variables; differences due to what EU-SILC records (benefit receipt pooled in HY060G/HY070G, income "
        "components not observed) are reported, not corrected:",
        "",
        "- FRA-2022-0040 (chèque énergie fioul/bois 2022): the EUR 10,800 ceiling is per consumption unit (1 / 0.5 / 0.3) and is now "
        "scaled by household size (HX040); eligible households 1.32m -> 2.09m against 1.6m announced;",
        "- 15 Irish Universal Social Charge measures (2011-2024): income thresholds are tested on total individual income, the new "
        "engine variable PYSUM = employment (cash and non-cash) + self-employment + private-pension income, instead of each "
        "component separately; old-age benefits (PY100G) are excluded because the State pension is exempt. The share with PY100G is "
        "reported in `mapping_flags` as a sensitivity. For IRL-2011-0073 the correction does not close the gap with the Revenue "
        "count: it remains a coverage limitation of the survey.",
        "",
        "Tier B verdicts are reported before correction, since the benchmarks identified the errors. Every change is in "
        "Data/FPI_corrections_log.csv with its release, old value, criterion and evidence.",
        "",
        "## French reference-income thresholds (release 1.3)",
        "",
        "French means tests are set on the revenu fiscal de référence (RFR), which excludes non-taxable transfers, and are scaled "
        "by consumption units or tax shares (quotient familial). Tier C of the external validation showed that household disposable "
        "income (HY020) misplaces eligibility: for the chèque énergie, the share of eligible households in the top income band was "
        "59% against 36% among actual recipients (DREES). Release 1.3 uses an RFR proxy, HY020 less family (HY050G), minimum-income "
        "(HY060G) and housing (HY070G) benefits, and approximates tax shares per household (FRPARTS: 1 per adult, 0.5 for each of the "
        "first two children, 1 from the third, +0.5 for a single parent):",
        "",
        "- FRA-2022-0040 (chèque énergie fioul/bois 2022): ceiling per consumption unit on the RFR proxy; reproduces the DREES "
        "distribution of recipients by income band within 4 pp;",
        "- FRA-2018-0001 (taxe d'habitation relief 2018): ceiling 27,000 EUR for one share, +8,000 for each of the next two "
        "half-shares, +6,000 per further half-share; the released rule applied 27,000 to total household income. 70% of households "
        "eligible against the statutory 80%;",
        "- FRA-2020-0001 (taxe d'habitation 2020): the 2020 ceilings replace a rule without means test (99.6%); 73% of households.",
        "",
        "Other French tax measures whose released rules do not encode the statutory means test (income-tax cuts working through "
        "the décote, 2013-2017) need a tax calculator and are left for a later release.",
        "",
        "## Means tests restored (release 1.4)",
        "",
        "Tier D of the external validation compares the amount per eligible unit implied by the budget cost with the amount "
        "actually paid. It flagged rules that select almost everyone for means-tested payments. Release 1.4 corrects three of them:",
        "",
        "- ESP-2021-0005 (Ingreso Mínimo Vital 2021): receipt of social-assistance income (HY060G), as the release already does for "
        "2022-2024; the released rule (HY020 > 0) covered 99.5% of persons;",
        "- NLD-2023-0004 (Energietoeslag 2023): net income excluding housing allowance up to 120% of the social minimum, by "
        "household type and pension age; implied amount EUR 886 per eligible household against EUR 1,300 paid (was EUR 170);",
        "- HEL-2014-0003 (social dividend 2014): income up to EUR 6,000 scaled by household composition; implied amount EUR 406 "
        "against EUR 500-700 (was EUR 106). Real-estate limits are not observable.",
        "",
        "HEL-2008-0001 (OGA farmers' pension increase) is flagged, not corrected: retirees' former sector is not recorded, and "
        "the proxy fixed in advance does not pass the amount check.",
        "",
        "## 2020 COVID measures added (release 1.5)",
        "",
        "A comparison with Eurofound's COVID-19 EU PolicyWatch showed that the 2020 measure lists of some countries were built "
        "from documents published before the 2020 emergency packages. Release 1.5 adds 42 measures of 2020 from official sources "
        "(IRL 11, DNK 12, FIN 10, DEU 5, NLD 2, PRT 2), processed by the same extraction, motivation and survey-mapping steps "
        "(source_key r200001-r200042). Only instruments without an existing 2020 entry are added; ex-ante amounts of existing "
        "entries are not revised. They are appended after the existing measures of each country-year, so earlier measure_id values "
        "are unchanged. in_analytic_sample is False for the added measures (the flag is defined on an earlier eligibility run).",
        "",
        "Corrections: PRT-2021-0013 and PRT-2021-0014 had taken the 2020 column of the Stability Programme table as their 2021 "
        "impact (corrected in the input data); IRL-2021-0026, a turnover band had been coded as an income ceiling; FRA-2020-0016, is among "
        "the re-run extractions below.",
        "",
        "Failed extractions re-run: 62 measures had an empty target and the placeholder motivation 'other' because the model's answer "
        "could not be parsed (unescaped quotation marks). They were extracted again with a tolerant parser: of the 60 in 2004-2024, 44 are "
        "now targeted (25 with an EU-SILC rule and share) and 16 are confirmed as not targeted; targeting and motivation are replaced for "
        "all 60 (mapping prompt v2.2, as for the rest).",
        "",
        "Not added, for lack of an itemised source: later 2020 extensions of NOW, TOZO and TVL (NLD), apoio a retoma (PRT), the "
        "minimum income in 2020 (ESP), Danish packages after May 2020.",
        "",
        "Survey rules with two conditions on one variable: where a rule required both receipt of an income and a ceiling on it "
        "(e.g. a pension above zero and below EUR 10,164), the rule cleaner kept only the last condition, so people without that "
        "income were selected. The two conditions are now combined into a range (PY100G=0.01-10164). 109 measures are affected "
        "(83 in 2004-2024, 26 in 1994-2003); the EU-SILC shares of the 81 with data were recomputed (median change -1.8 points, "
        "20 fall by more than 10 points). No model call was needed: the original answers were re-cleaned.",
        "",
        "General measures: 62 measures whose only delimitation is the base of the instrument (all consumers subject to VAT, all "
        "companies liable to corporate tax, all income taxpayers) were coded as targeted and are now not targeted, in line with "
        "the other general measures. For non-targeted measures the household or company side follows from the instrument category "
        "where it separates private from corporate. Product-specific indirect taxes (fuel, tobacco, energy) remain targeted: the "
        "consumption basket is the target.",
        "",
        "Shares of 100% caused by a missing survey variable: where the variable a rule needs is absent from the wave (income "
        "components in early waves, citizenship, region), the rule selected everyone. For these measures (16 targeted) the share is "
        "no longer reported and the status is NO DATA FOR YEAR. The two measures before 2004 whose extraction was re-run "
        "(AUT-2003-0017, NLD-2001-0034) now carry their new targeting, motivation and survey rule.",
        "",
        "## Energy-support measures of 2022-23 added (release 1.6)",
        "",
        "A comparison with the Bruegel tracker of national energy-crisis measures (funding allocated September 2021 - January "
        "2023) showed that six countries' 2022 lists, built from the annual budget documents, missed most of the in-year support "
        "packages (ratio of dataset to tracker below 0.5). Release 1.6 adds 82 measures from official itemised sources "
        "(BEL 11, DNK 18, FIN 12, IRL 12, NLD 9, PRT 20; 56 dated 2022 and 26 dated 2023), processed by the same extraction, "
        "motivation and survey-mapping steps (source_key r200043-r200124). As for the 2020 additions, only instruments without an "
        "existing entry are added, ex-ante amounts of existing entries are not revised, and the new entries follow the existing "
        "ones of each country-year, so earlier measure_id values are unchanged. in_analytic_sample is False for them.",
        "",
        "Edits to the added entries: the timing of two agriculture support packages (FIN-2022-0044, PRT-2022-0027) is set to "
        "cyclical, as for the other measures against the 2022 price surge; three flat supports to all households or all energy "
        "customers (BEL-2022-0037, NLD-2022-0061, DNK-2022-0080) are not targeted, under the general-measures rule; the Portuguese "
        "tax benefit for landlords under the 2023 rent cap (PRT-2023-0027) has its budgetary effect in 2024.",
        "",
        "Survey rules of the added entries: 51 of the 78 targeted entries have an EU-SILC rule (33 with a share, 18 selecting "
        "everyone, mostly energy tax and price measures), 27 are not observable. As elsewhere in the dataset, some rules do not "
        "encode a means test or an administrative entitlement and select too many households: BEL-2023-0024 and BEL-2022-0040 "
        "(social tariff and social heating fund), DNK-2022-0074 (heating cheque), NLD-2022-0060 (energy allowance 2022), "
        "IRL-2022-0037, IRL-2022-0038 and IRL-2022-0041 (fuel allowance, welfare double week, Working Family Payment), "
        "PRT-2022-0020 (most vulnerable families). Their shares are kept and marked as upper bounds in `eligibility_flags`.",
        "",
        "Known limits: the second DKK 1bn of the Danish heating cheque (DNK-2022-0074) and the Finnish electricity compensation of "
        "early 2023 (FIN-2023-0040) rest on documents outside the source folder. The Portuguese financing of firms' gas costs "
        "(PRT-2022-0023, EUR 1bn) is dated 2022, the year of its first announcement (budget documents of October 2022); the April "
        "2023 programme carries it over to 2023, and carry-overs are not recorded.",
        "",
        "One Italian measure of 2022 is added as well: ITA-2022-0234 (source_key r200125), the extensions of the fuel excise and "
        "VAT cut by six ministerial decrees (NADEF 2022, Tavola III.13, EUR 3.2bn). It is the instrument of ITA-2022-0164, extended "
        "by separate acts with their own cost; its target, motivation and survey rule are copied from that entry.",
        "",
        "## Superseded entries (release 1.6)",
        "",
        "Some entries repeat measures that another entry of the same country-year already records. They are flagged "
        "(`superseded` = TRUE, with `superseded_by`) and kept in place, so that measure_id values do not change; the country-year "
        "stance and fiscal phase are computed without them and they are not part of the analytic sample. **Exclude them from any sum.**",
        "",
        "- Italy 2020: the measures of the COVID-19 decrees were entered from three official tables of different dates: the "
        "technical report of D.L. 18/2020, the cumulative table of the September 2020 update (NADEF 2020, Tavola III.12: D.L. 18, 23, "
        "34 and 104) and the cumulative table of the April 2021 programme (DEF 2021, Tavola V.2: all decrees adopted in 2020, "
        "EUR 108.1bn of net borrowing). The last one is kept; the entries from the two earlier tables are superseded.",
        "- Italy 2021: the entries from DEF 2021, Tavola V.6 (decrees up to D.L. 41/2021, EUR 32bn) are contained in those from "
        "NADEF 2021, Tavola III.12 (the same decrees plus D.L. 73/2021, EUR 71.9bn) and are superseded.",
        "- Italy 2022: the entries from DEF 2022, Tavola V.2 (decrees up to D.L. 21/2022) that reappear in NADEF 2022, "
        "Tavola III.12 (D.L. 4, 17, 21, 50 and 115 of 2022) are superseded (33 entries, EUR 14.8bn of net borrowing), with one "
        "section subtotal recorded next to its own lines. The financing lines of Tavola V.2 have no counterpart in the later "
        "table and are kept.",
        "- Italy 2023: the 16 entries from DEF 2023, Tavola V.2 (D.L. 34/2023) are contained in NADEF 2023, Tavola III.11 "
        "(all decrees adopted in 2023, with their financing) and are superseded.",
        "- Italy 2005, 2009, 2017, 2024 (reconciliation with the official tables, see next section): one entry of 2005 that "
        "records the later-year changes of another entry as effects of 2005; eight entries of 2009 that repeat lines of the "
        "same table without their 2009 amount; the 23 entries of D.L. 8/2017 and D.L. 13/2017 taken from the pre-conversion "
        "tables of DEF 2017, which the post-conversion tables of NADEF 2017 record again; one subtotal of 2024 recorded next "
        "to its components.",
        "- Denmark 2021: the finance act agreements for 2021 were entered twice (entries 0070-0204 and 0205-0338, with slightly "
        "different wording). The second set is superseded (134 entries), together with one further repeat (DNK-2021-0203). "
        "This includes DNK-2021-0236, the tax revenue brought forward by the payout of frozen holiday funds (DKK 21bn), which "
        "only the second set recorded: a timing effect on employees' own funds, not a measure. The 2021 stance changes from "
        "+0.10% to -0.30% of GDP. Denmark 2019: two lines entered twice.",
        "- Belgium 2016: the reform of real-estate investment funds entered from two tables of the same document (BEL-2016-0043).",
        "- Spain 2013: two entries restate, as a level, savings already recorded in 2012 with their 2013 increment "
        "(public employment, health and education). Without them the 2013 total equals the hand coded benchmark.",
        "- Portugal 1996-2024 (74 entries, most of them from 2015 on): entries that are not discretionary measures, found by the "
        "final screening of all countries. Automatic effects of the labour market and of wage growth on benefits and receipts "
        "(22), demographic growth of pension and health spending and expenditure drift (22), the bank, energy and "
        "pharmaceutical levies recorded as new revenue in each year of renewal (20), and EU transfers recorded as revenue "
        "or the spending they finance (10). None is in the hand coded benchmark for the years it covers. The Portuguese stance "
        "changes by 0.1-0.3% of GDP in most years and by 1.5 points in 2021.",
        "- Portugal 2005: four entries describe expenditure drift and overruns (pensions, health, unemployment benefits, "
        "compensation of employees), not discretionary measures.",
        "",
        "## Italian amounts re-read against the official tables (release 1.6)",
        "",
        "All Italian entries of 2003-2024 were compared, line by line, with the tables of the Stability Programme, DEF and NADEF "
        "they come from (97 tables). The amounts of 911 entries are corrected (`Pipeline/impact_corrections_v1_6.csv`; old and "
        "new values, the table and the printed line in `Data/FPI_impact_corrections_log.csv`; `correction_notes` marks the entries). "
        "Coded fields (target, motivation, survey rule) are not changed. Types of correction:",
        "",
        "- decree tables read one year early (2016-2019): the first column of the table is the year of the decree, but the "
        "entry started from the second column, so every effect was dated one year late and the first-year amount was missing;",
        "- later-year change missing: the table shows the measure ending or changing size after the first year and the entry "
        "had no change in the later columns (a temporary measure was therefore read as permanent);",
        "- sign of later-year changes (mostly 2011-13 and 2020-23) and, for a few entries, of the first year;",
        "- entries coded as the change from the previous year's column of a budget table (2012, 2016-2020, 2024): Impact t is "
        "now the level of the budget year. The previous-year column itself (the effect of the autumn decree in the year it was "
        "adopted, close to zero in net terms) is not recorded: known limit.",
        "",
        "Rule for the benchmark years: in 2004 and 2011-2014 the Italian entries equal the hand coded benchmark (Alesina, "
        "Favero and Giavazzi), as do part of those of 2005-2007 and 2010. For these entries the first-year amount of the "
        "benchmark is kept and only the later-year columns are corrected (38 entries; one entry of 2005 keeps the benchmark's "
        "sign). Entries added on top of the benchmark are corrected in full.",
        "",
        "Not applied: corrections that rest on a table missing from the source folder or on an uncertain reading (D.L. 95/2012 "
        "and the Stability Law 2013, whose tables are in DEF 2013 Section I; ITA-2011-0054; ITA-2006-0005). Four labels are "
        "known to be imprecise and left as they are, so that measure texts stay stable: ITA-2018-0076 is the higher income "
        "threshold of the EUR 80 bonus, ITA-2018-0096 the extension of the 'nuova Sabatini'.",
        "",
        "53 lines of these tables had no entry and are added (source_key r200126-r200178), extracted and coded by the same "
        "pipeline as the rest: the five lines of D.L. 191/2015 (DEF 2016, Table V.5; Year 2016), the 46 lines of D.L. 50/2017 "
        "(NADEF 2017, Table III.10; net effect EUR 3.1bn in 2017), the financing line of D.L. 130/2021 (NADEF 2021, Tavola "
        "III.15) and the increase of the Next Generation EU rotation fund in D.L. 19/2024 (DEF 2024, Tavola V.1). They are "
        "the last entries of their country-year.",
        "",
        "Of the 53 added lines, two general VAT provisions are set to not targeted (ITA-2017-0195, ITA-2017-0216) and the "
        "four earthquake lines whose rule is a whole macro-region are marked as upper bounds in `eligibility_flags` "
        "(`Pipeline/corrections_v1_6.csv`).",
        "",
        "Two entries of other countries had the wrong sign and are corrected in the same file: FIN-2021-0018 (one-month delay "
        "of excise receipts: lower revenue in 2021, recovered in 2022) and HEL-2024-0012 (taxation of sole proprietorships, "
        "a revenue-raising measure).",
        "",
        "## Source check of the other eleven countries (release 1.7)",
        "",
        "After the Italian reconciliation, entries of the other countries were compared with the passages and tables they "
        "cite. Three sets were read: all entries of 0.1% of GDP or more in some year (1,463) and a random sample of the "
        "smaller ones (165); every Portuguese entry of 2015-2024; and all remaining entries of 2020-2024 (1,860). Each entry "
        "was read against its source by one reader; the corrections proposed were then read again, independently, by a "
        "second reader with the instruction to reject them unless the source figure is printed and the reading "
        "unambiguous. A correction is applied only if the second reader confirmed it (or revised it to a printed figure) "
        "with high or medium confidence. Of 1,361 proposals read a second time, 1,251 were confirmed or revised and 110 "
        "rejected or not verifiable; corrections of low confidence are not applied. One class was read a second time on a "
        "sample only: 225 Danish grants below DKK 50m that the finance act agreements give for stated years and that had "
        "no end in the data (60 sampled, all confirmed; the class is applied). Results by entry: "
        "`External Validation/Source check/`.",
        "",
        "Applied (`Pipeline/impact_corrections_v1_7.csv`, `Pipeline/superseded_v1_7.csv`; notes give the source line):",
        "- 1,087 entries with corrected amounts: later-year columns (reversals of temporary measures stated or printed by "
        "the source, levels entered as changes, changes differenced twice: 846), first-year amount (146), sign (17), and 78 "
        "entries re-dated (`Year` changes, `measure_id` does not; the eligible share of "
        "a re-dated measure is the one computed for the original year).",
        "- 522 entries superseded: the same measure entered again in a later year at its level (support measures of 2020-2023 "
        "in Austria, France, Germany, Spain; education programmes in Finland), entered in the announcement year and again "
        "in the year of effect, subtotals, and entries that are not discretionary (endowments of the Spanish pension reserve "
        "fund, automatic pension indexation in Spain 2023-2024, residual rows and uses of reserves without a printed amount "
        "in Denmark, statutory index and cost-sharing adjustments and EU-financed spending in Finland, and in the "
        "Netherlands estimate revisions, automatic premium effects and transfers between budget chapters, of which the "
        "spending row is kept and the mirror row dropped). Where a measure was entered in several years, the entry of the "
        "first announcement keeps it, with the full path of later-year changes.",
        "- Tables read one column off: Dutch spending rows dated 2022 that are the 2021 column of the spring memorandum of "
        "2021, Dutch chapter totals of 2020 that held the 2019 column, Belgian measures of the March 2023 budget review "
        "dated 2023 with their 2024 amounts.",
        "- In benchmark years only clear errors are corrected (wrong sign, order of magnitude, duplicates); otherwise the "
        "amounts of the hand coded benchmark stand.",
        "- Netherlands 2021: the thirteen lines of coronavirus support cite the spring budget memorandum of 2021 but held the "
        "amounts of the September 2020 budget (EUR 12.3bn against 40.9bn printed); all are set to the printed table.",
        "",
        "Portugal 2015-2024 was rebuilt from the tables of measures of the budget reports (Relatorio do Orcamento do Estado "
        "2015, 2017-2022 and 2024; for 2016 and 2023, whose reports are not in the source folder, the following year's "
        "report, the fiscal council's analysis and the Stability Programme). Of 146 entries that were not yet superseded, "
        "50 are corrected to the printed figures, 3 re-dated, 46 superseded (amounts printed nowhere and replaced by the "
        "table line, duplicates across years, non-measures) and the rest kept; ten of these are real measures that no "
        "available document quantifies and are left unchanged. 71 table lines without an entry are added (source_key "
        "r200179-r200249), extracted and coded by the same pipeline; they are the last entries of their country-year. "
        "Carry-over effects printed in later reports are in the later-year columns of the entry of first effect. "
        "Working files: `External Validation/Portugal reconciliation/`.",
        "",
        "## Measures added (release 1.7)",
        "",
        "The comparison with the official tables also showed measures that the documents quantify and the dataset did not "
        "record. Release 1.7 adds 305 of them (source_key r200179-r200483), extracted and coded by the same pipeline as "
        "the rest; they are the last entries of their country-year. 71 are the Portuguese table lines of 2015-2024 "
        "described above. 234 are measures of 2020-2024 of the other countries except Italy (NLD 91, FIN 41, BEL 32, "
        "IRL 21, DNK 10, AUT 9, HEL 9, ESP 8, DEU 7, FRA 6), found by going through the official tables of each year "
        "line by line for measures of at least 0.01% of GDP: support adopted during 2020-2022 after the budget of the "
        "year (Dutch wage and fixed-cost support and health spending of 2020, the Irish extensions of income and wage "
        "support in 2021, Finnish support of the supplementary budgets, Belgian social-tariff prolongations and Ukraine "
        "provisions), the Dutch coalition-agreement tax measures of 2023, which had been recorded only through their "
        "re-estimates, and budget lines without an entry. Each was listed by one reader and added only if a second reader, "
        "working independently, found the printed figure and no entry that already records it (277 listed, 247 confirmed, "
        "13 of them with low confidence and not added). Amounts are first announcements. A temporary measure has its "
        "reversal where the source prints or states the end. Working files: `External Validation/Release 1.7 additions/`.",
        "",
        "The audit depends on the documents in the source folder. Not covered for want of an itemised source: Belgian "
        "support prolonged into 2021 (only scheme totals are printed), the Spanish energy packages after March 2022, "
        "Danish compensation schemes after February 2021 and coronavirus public consumption (printed as rounded shares of "
        "GDP), the Austrian extension of support during the lockdown of end-2021, measures decided during 2024.",
        "",
        "## Audit of 2004-2019 (release 1.8)",
        "",
        "Release 1.8 extends the line-by-line comparison with the official documents to 2004-2019 for all countries except "
        "Italy (reconciled for 2003-2024) and Portugal 2015-2019 (rebuilt in release 1.7). The source folder was first "
        "completed: Draft Budgetary Plans 2014-2019 of the euro-area countries, the Dutch autumn budget updates "
        "(Najaarsnota) 2004-2019, the French supplementary finance laws, the Finnish supplementary budgets, Belgian budget "
        "adjustments, Portuguese budget reports, Commission programme reviews for Greece and others; and some 300 documents "
        "already in the folder were converted to text for the first time. For each country and block of four years one "
        "reader went through the tables and passages that quantify the discretionary measures of each year (lines of at "
        "least 0.01% of GDP), listed those that no entry records and noted problems in existing entries. A second reader, "
        "working independently and instructed to reject unless the printed figure supports the change, checked every listed "
        "line and every noted problem. 4,065 quantified lines were gone through in 171 country-years; 830 were listed as "
        "missing, of which 783 were confirmed (714 as listed, 69 revised) and 47 not added.",
        "",
        "Applied (`Pipeline/impact_corrections_v1_8.csv`, `Pipeline/superseded_v1_8.csv`, measures added with source_key "
        "r200484-r201265):",
        "- 782 measures added (NLD 353, FIN 104, BEL 93, DNK 53, FRA 47, HEL 33, ESP 26, AUT 23, IRL 21, DEU 17, PRT 12), "
        "extracted and coded by the same pipeline; they are the last entries of their country-year. The largest gaps were "
        "the spending side of Dutch coalition agreements and budget agreements (2003, 2007, 2010, 2012-2013, 2017), the Dutch "
        "VAT increase of 2012, the French replacement of the CICE tax credit by employer-contribution cuts (2019), the Irish "
        "Budget 2009 welfare changes, Greek tax packages of 2008-2010 and the 2019 pension supplement, and Finnish spending "
        "cuts of 2016-2017.",
        "- 420 entries with corrected amounts or paths and 117 re-dated (78 of them, announced for a later year, were returned "
        "to the year of announcement in release 1.9); 325 entries "
        "superseded (duplicates within and across years, among them 64 Dutch 2019 entries that repeated 2018 entries; "
        "interest savings, automatic indexation of municipal funds, transfers within general government, court-ordered "
        "payments and measures announced but never introduced).",
        "- Decisions of principle: measures that only shift the timing of tax collection or refunds are kept with their "
        "printed first-year effect and the reversal the next year, and flagged in `timing_measure`; aid to single firms "
        "counted in the deficit is not recorded: the bank rescues and resolutions already in the data (Austria OeVAG 2012, "
        "repayments of state aid by German Landesbanken 2005, Portugal BANIF 2015 and Novo Banco 2018-2021) and the aid "
        "to TAP and to the Azores airline SATA in 2020 are superseded (kept in the file, outside all sums); bank levies and "
        "sector-wide support stay; sub-national measures are recorded when national documents quantify them; "
        "asylum provisions and defence programmes are recorded, election costs are not.",
        "- Working files: `External Validation/Full audit 2004-2019/` (first and second reading by line).",
        "",
        "## Audit of 1998-2003 and timing convention (release 1.9)",
        "",
        "Release 1.9 extends the line-by-line comparison with the official documents to 1998-2003 for all countries except "
        "Italy (reconciled for 2003-2024), in the same way as for 2004-2019: for each country and block of three years one "
        "reader listed the discretionary measures that the documents quantify and no entry records, and noted problems in "
        "existing entries; a second reader, working independently, checked every listed line and every noted problem against "
        "the source. Pre-euro amounts are converted at the irrevocable euro rates. 211 measures were listed as missing, of "
        "which 192 were confirmed (175 as listed, 17 revised) and 19 not added; a further check added three Danish "
        "collection-timing measures of 2001 and later steps of three reforms. 1994-1997 is not audited (see Known limits).",
        "",
        "Applied (`Pipeline/impact_corrections_v1_9.csv`, `Pipeline/superseded_v1_9.csv`, `Pipeline/timing_measures_v1_9.csv`):",
        "- 192 measures of 1998-2003 added (NLD 54, BEL 44, DNK 42, FIN 26, DEU 10, FRA 8, IRL 3, ESP 2, AUT 1, HEL 1, PRT 1), "
        "extracted and coded by the same pipeline and mapped to the ECHP like the other measures of 1994-2003; they are the "
        "last entries of their country-year. Among them the Belgian health envelopes and employer-contribution cuts of "
        "1998-2003, the Danish finance-act measures of 1998-2003, the Finnish labour-tax packages of 1998-2000, the German "
        "family reform of 2000 and investment programme of 2001-2003, the French allowance for dependent elderly people "
        "(2002), the Greek tax amnesty of 2002 and the Portuguese one-off operations of 2003 (transfer of the CTT pension fund "
        "and sale of tax arrears, reversed in 2004).",
        "- 313 entries of 1997-2003 corrected: Dutch amounts of 2000-2001 that were in guilders and never converted (112 "
        "entries), Dutch spending lines of the 2002 budget whose first column (2001) had been dropped, missing reversals of "
        "one-off and collection-timing measures, later steps of the Irish corporation-tax path (Budget 1999), the Belgian "
        "income-tax reform of 2001 and the German VAT increase of 1998, amounts and signs; 85 entries superseded (duplicates within and across "
        "years, non-measures, asset sales, a Greek expenditure target of 2003 whose measures were not implemented).",
        "- Decisions of principle as for 2004-2019, and: amounts that the source calls one-off are reversed the following "
        "year even when no later year is printed.",
        "",
        "Timing convention. Earlier audit rounds dated a measure by its first budgetary effect. The dataset follows the "
        "convention of Alesina, Favero and Giavazzi: a measure sits in the budget year in which it is first announced, with "
        "Impact t = 0 when it takes effect later. Release 1.9 applies this throughout: 78 entries that release 1.8 had moved "
        "to their year of effect are returned to their year of announcement, and 180 measures added in releases 1.8 and 1.9 "
        "are re-dated to the budget year of their first announcement (announcements from September of year t-1 count for "
        "budget year t), 12 of them from 2004 to 2003 as new entries (the 2004 entries are superseded). The path of each "
        "measure is unchanged; only the year in which it is recorded moves.",
        "",
        "Targeting validation of the energy support of 2022-2023 (`Pipeline/corrections_v1_9.csv`): the Italian one-off "
        "allowances of EUR 200 and EUR 150 and the transport bonus of 2022 receive the target population and income ceiling "
        "of their decrees (10 measures, mapped again to the EU-SILC), and the Spanish complementary student grant is coded "
        "as a status group. Two bundled entries are split into their components by the amounts printed in the source: "
        "DEU-2022-0013 (child bonus, students' one-off payment, immediate supplement for low-income families) and ESP-2023-0016 "
        "(fuel allowance, sectoral support, EUR 200 cheque, other support for individuals, refugees).",
        "",
        "Final consistency check (October 2026). Before the release was frozen, all entries were screened for the same "
        "measure entered twice in a year or again the following year, for implausible sizes and for reversal paths. "
        "German entries of 2011-2021 that restated each year the next-year step of an earlier entry, or the annual statutory "
        "steps of the 2004 pension-taxation law and the legal indexation of the basic-income rates, were superseded or "
        "merged into the entry of first announcement (49 entries, read by two readers); two paths were corrected "
        "(ESP-2012-0010, DEU-2020-0023); 36 entries dated after the document that first announced them were re-dated.",
        "",
        "## Consistency screen (release 1.10)",
        "",
        "Release 1.10 applies the scope and timing rules of the narrative appendix uniformly to all entries, so that every "
        "country chapter describes the final data (`Pipeline/impact_corrections_v1_10.csv`, `Pipeline/superseded_v1_10.csv`, "
        "`Pipeline/corrections_v1_10.csv`, `Pipeline/timing_measures_v1_10.csv`). Active entries fall from 13,090 to 12,694.",
        "- Not measures (superseded): 221 entries without a quantified effect in any year (NLD 160, ITA 17, ESP 11, IRL 11, "
        "HEL 10, other 12); 13 financial operations and aid to single firms (the Portuguese transfer of the CTT pension fund "
        "and sale of tax claims of 2003, the German securitisation of postal pension claims of 2005 and equity for Deutsche "
        "Bahn of 2024, the Italian sale of INPS credits of 1999, the Dutch credit guarantees of 2020, loans, liquidity support "
        "and capital subscriptions); 43 Spanish entries of 1998-2009 that measured the growth of spending aggregates or the "
        "saving of wage caps against nominal GDP or an unstated baseline; statutory indexation (Spanish CPI revaluation of "
        "pensions 2022, Portuguese pension update 2023, Dutch motor-vehicle tax 2004); yearly increments of the Spanish "
        "long-term-care law and State contributions to minimum pensions (transfers within general government); Finnish "
        "statutory index and cost-sharing adjustments of municipal grants; one residual block (Portugal 2011).",
        "- Timing: 29 scheduled later steps or duplicate later-year columns are folded into the path of the measure first "
        "announced (FIN 21, ESP 6, DEU 1, IRL 1), 8 entries are re-dated to their year of announcement, and the Spanish "
        "excise increase of June 2009 is set to the AFG (2019) figure. 64 further collection-timing measures are flagged "
        "(92 in all).",
        "- Ireland 2015-2024, spending side: the entries had recorded the change of each Vote Group's expenditure ceiling, "
        "which includes existing levels of service, demographics, pay-agreement allocations and capital-plan paths. They are "
        "replaced by the lines the Expenditure Reports label as new: 'Allocation of Additional Resources' / 'Allocation for "
        "New Measures' in the reconciliation of each ceiling (2018-2024; carbon-tax funding 2021 and Brexit compliance 2020 "
        "included), Table 10 of the 2016 report and the Budget 2017 table, and the totals of new initiatives and additional "
        "capital for 2015 and 2017. 105 entries are rewritten with the new amounts (one per Vote Group, smaller groups "
        "together), 70 superseded. Capital increases under the National Development Plan are not counted (2019-2024); the "
        "additional capital of the Mid-Term Capital Review (Budget 2018), budget-time capital additions and the windfall "
        "capital of Budget 2024 (EUR 250m) are. Pay-agreement entries, cost-of-living packages and in-year supplementary "
        "allocations are unchanged. The Irish spending stance of 2015-2024 is EUR 13.9bn smaller in the year of impact. "
        "Two Irish measures of Budget 2009 are returned to 2009 at the amounts of AFG (2019).",
        "- Classification: the component of 17 spending entries is aligned with their category, and the two entries "
        "with codes outside the AFG scheme (CAP, PIDS) are recoded (OTHEX, TCDPT).",
        "",
        "## Income tests (release 1.11)",
        "",
        "Release 1.11 adds the field `target_income_tested` (`Pipeline/corrections_v1_11.csv`). It is TRUE when eligibility "
        "for a targeted measure, or its amount, depends on the recipient's income or resources and the source gives no amount, "
        "so that `target_income_min` and `target_income_max` are empty: social assistance and minimum income schemes, "
        "means-tested pension supplements, unemployment assistance with a means test, income-related housing, child and "
        "care allowances, and earnings conditions without a stated amount (low-wage contribution relief, in-work credits "
        "withdrawn with income). Until release 1.10 the income dimension was set only by an amount, so these measures were "
        "coded through employment status or household type alone; the policy-field check against LABREF found income "
        "targeting in 3 of 18 social-assistance reforms. The rule was fixed before the candidates were read; 1,560 targeted "
        "measures without an income dimension whose texts name income or means terms were read, and 381 are set TRUE. "
        "Progressive tax schedules, allowances open to all taxpayers, measures only described as favouring low incomes and "
        "contributory minimum benefits are not. The income dimension in `n_target_dimensions` and `target_dimensions` now "
        "counts the field; no amount, survey rule or other code is changed. A check against INSEE's measure-by-decile "
        "estimates for France (2018-2023) found two targeting errors, corrected in the same file from the sources: the 2019 "
        "CITE extension (income conditions start in 2020) and the 2020 income tax cut for the first two brackets, both "
        "previously labelled as aimed at low incomes.",
        "",
        "## Known limits of the measure lists (October 2026)",
        "",
        "- Coverage of the check. 2004-2024 was compared with the sources for all countries: Italy 2003-2024 and Portugal "
        "2015-2024 by reconciliation with the official tables, all entries of 2020-2024 one by one, and 2004-2019 by going "
        "through the official tables of each year (release 1.8); 1998-2003 in the same way (release 1.9). 1994-1997 was not "
        "audited: only the large entries and a sample were checked, and many itemised documents of the mid-1990s are not "
        "available in digital form; analyses can start in 1998 as a robustness check. For 1998-2003 the documents were "
        "thin for Spain and for Portugal 1998-1999. Completeness can be judged "
        "only against the documents in the folder: of 171 country-years of 2004-2019, 61 had documents sufficient to judge "
        "completeness, 106 partly sufficient and 4 insufficient. Not available: the German Finanzbericht before 2014, the "
        "Danish budget outlook (Budgetoversigt) except 2011, Greek budget reports 2004-2006, Portuguese budget reports "
        "2004-2005, 2011, 2014 and 2016 (only the budget laws), Belgian budget adjustments of 2007, 2008, 2011 and 2014.",

        "- Not split: ESP-2022-0011 (energy measures of March 2022, EUR 4.3bn): its itemised parts do not reproduce the "
        "reversal of the entry. Paths longer than the six columns: two measures re-dated to their year of announcement "
        "(DNK-2018-0023, NLD-2011-0086) would lose a late change; DNK-2018-0023 keeps its path to t+5, NLD-2011-0086 is not "
        "re-dated.",
        "- Source documents not in the folder, so that the entries drawn from them are unverified: the annex of the Belgian "
        "Stability Programme of April 2020 (regional coronavirus measures below EUR 10m) and the Belgian budget review of "
        "March 2023, the Danish supplementary agreement on the heating cheque (March 2022), the report of the Spanish "
        "fiscal council of 2022, the Finnish supplementary budgets of 2022.",
        "- Not applied, by decision: proposals of low confidence or without a printed figure. Among them the reversal of "
        "German and part of the Spanish coronavirus support of 2020 (no duration or 2021 amount printed in the source of "
        "the entry: the entries stay without reversal); four Portuguese one-off receipts of 2014 that the 2015 budget "
        "report says were not used: they stay as announcements of 2014. The Portuguese APOIAR grants of 2020 "
        "(PRT-2020-0019) are superseded: they were financed by EU funds from their launch.",
        "- Known overlaps left in place: the Spanish entries of the 2014 benchmark carry 2015-2016 columns from the "
        "Stability Programme 2014 that entries of 2015 and 2016 record again (two clear cases corrected, ESP-2014-0004 and "
        "ESP-2014-0006); Spanish pension-reform savings entered every year in 2017-2021; French health spending targets of 2015-2016 against "
        "the EUR 50bn savings plan.",
        "- Not measures by a strict reading, kept: statutory index adjustments of central government transfers in Finland "
        "(about 30 entries; four are superseded), Irish departmental expenditure ceilings, Danish finance act agreements "
        "recorded with their financing lines, so that the net first-year amount is close to zero in several years.",
        "- Ireland 1994-2008: the budget tables give first-year and full-year costs; several entries not covered by the "
        "check still carry a reversal of a permanent measure in the later-year columns.",
        "- Netherlands 2000: entries taken from the spring budget memorandum of 2000 are probably in guilders (two "
        "corrected).",
        "- Greece 2016: HEL-2016-0026/0049 (income tax code reform) appear in two tables with different amounts; both are kept.",
        "- First announcement. Amounts are those of the first document that quantifies the measure; later re-estimates and "
        "outturns are not used, so the support measures of 2020-2022 can differ markedly from what was spent.",
        "",
        "## Build log",
        "",
    ] + [f"- {x}" for x in log] + [
        "",
        "## Citation",
        "",
        "Schirato, B. (2026). Fiscal Policy and Inequality narrative dataset, release " + VERSION + ". Maastricht University. "
        "Builds on Alesina, A., Favero, C. and Giavazzi, F. (2019), Austerity: When It Works and When It Doesn't, Princeton University Press.",
    ]
    return lines


def replace_corrected_rules(r, D, corr, log):
    """Supplementary rules_long_v4.csv: the rows of measures whose rule was corrected are rebuilt from the corrected JSON."""
    ids = corr.loc[corr.field == "eligibility_rule_json", "measure_id"].unique()
    keep = r[~r.measure_id.isin(ids)]
    new = []
    for mid in ids:
        row = D[D.measure_id == mid].iloc[0]
        old = r[r.measure_id == mid]
        cc = old.country.iloc[0] if len(old) else None
        rid = old.id.iloc[0] if len(old) else None
        for b, blk in enumerate(json.loads(row.eligibility_rule_json)["blocks"], 1):
            for c in blk:
                new.append(dict(measure_id=mid, source="v4+correction", id=rid, country=cc, year=str(int(row.Year)), block=str(b),
                                var=c["var"], cond=c["cond"], level=c.get("scope", "person")))
    log.append(f"Supplementary rules_long_v4.csv: rules of {len(ids)} corrected measures rebuilt from the corrected JSON (source 'v4+correction').")
    return pd.concat([keep, pd.DataFrame(new)], ignore_index=True).sort_values(["measure_id", "block"], kind="stable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-countries", action="store_true")
    ap.add_argument("--keep-master-target-flags", action="store_true",
                    help="do not restore the country-file target flags for 2004-2024 (see build log)")
    a = ap.parse_args()
    base = a.base
    out = a.out or os.path.join(base, f"FPI_Dataset_Release_v{VERSION}")
    when = datetime.date.today().isoformat()
    for d in ["Data/Supplementary", "Countries", "Pipeline"]:
        os.makedirs(os.path.join(out, d), exist_ok=True)
    log = []

    gdp = pd.read_csv(os.path.join(HERE, "gdp_nominal_1994_2004.csv"))
    M = load_2004(base, log)
    M = fix_target_flags(M, base, log, keep=a.keep_master_target_flags)
    P = load_pre(base, log)
    D = harmonise(M, P, gdp, log)
    D = add_excerpts(D, base, log)
    D, icorr = apply_impact_corrections(D, log)
    D, corr = apply_corrections(D, log)
    D = flag_subnational(D, log)
    D = flag_timing(D, log)
    D = apply_superseded(D, log)

    full_cols = [c[0] for _, c in columns_for(S.LAYERS_FULL)]
    silc_cols = [c[0] for _, c in columns_for(S.LAYERS_SILC)]
    D_full = D.reindex(columns=full_cols)
    D_silc = D[D.Year >= 2004].reindex(columns=silc_cols).reset_index(drop=True)

    # checks
    assert D.measure_id.is_unique
    assert len(D_silc) == len(M), "2004-2024 rows lost"
    chk = D[(D.Country == "ITA") & D.Year.between(1994, 1998)].groupby("Year")["Impact t"].sum().round(3).to_dict()
    log.append(f"check: Italy net Impact t 1994-1998 (EUR bn) = {chk} (Chapter 1, Table A1).")
    log.append(f"check: {int(D.target_population_found.eq(True).sum())} targeted measures, "
               f"{int(D.survey_observability.notna().sum())} with a survey mapping.")

    # legacy columns -> supplementary archive
    released = set(silc_cols) | {"Country", "Year"}
    legacy = [c for c in D.columns if c not in released and not c.startswith("Unnamed") and not c.endswith("__v")]
    D[["measure_id", "Country", "Year"] + legacy].to_csv(
        os.path.join(out, "Data", "Supplementary", "FPI_legacy_columns.csv.gz"), index=False, compression="gzip")
    log.append(f"{len(legacy)} columns of earlier pipeline versions (v1 survey mapping, EU-SILC/HBS/LFS/SES value columns, "
               "eligibility v2-v3) moved to Data/Supplementary/FPI_legacy_columns.csv.gz, keyed by measure_id.")

    readme = readme_text(D_full, D_silc, log, when)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(readme) + "\n")
    short = [readme[0].lstrip("# "), f"Release {VERSION}, built {when}. See README.md in the release folder for the full description.",
             "Row 1 = information layer, row 2 = column names (hover a name for its definition). Filters are on every column."]

    if len(corr):
        corr.to_csv(os.path.join(out, "Data", "FPI_corrections_log.csv"), index=False, encoding="utf-8-sig")
        write_xlsx(os.path.join(out, "Data", "FPI_corrections_log.xlsx"), [("Corrections", corr, None)], short)

    if len(icorr):
        icorr.to_csv(os.path.join(out, "Data", "FPI_impact_corrections_log.csv"), index=False, encoding="utf-8-sig")
        write_xlsx(os.path.join(out, "Data", "FPI_impact_corrections_log.xlsx"), [("Impact corrections", icorr, None)], short)

    dic = dictionary(D_full, D_silc)
    dic.to_csv(os.path.join(out, "Data", "FPI_dictionary.csv"), index=False, encoding="utf-8-sig")
    write_xlsx(os.path.join(out, "Data", "FPI_dictionary.xlsx"), [("Dictionary", dic, None)], short)

    D_full.to_csv(os.path.join(out, "Data", "FPI_measures_1994_2024.csv"), index=False, encoding="utf-8-sig")
    D_silc.to_csv(os.path.join(out, "Data", "FPI_measures_2004_2024_eligibility.csv"), index=False, encoding="utf-8-sig")
    write_xlsx(os.path.join(out, "Data", "FPI_measures_1994_2024.xlsx"),
               [("Measures 1994-2024", D_full, S.LAYERS_FULL)] + summary_tables(D_full, False) + [("Dictionary", dic, None)], short)
    write_xlsx(os.path.join(out, "Data", "FPI_measures_2004_2024_eligibility.xlsx"),
               [("Measures 2004-2024", D_silc, S.LAYERS_SILC)] + summary_tables(D_silc, True) + [("Dictionary", dic, None)], short)

    # supplementary files
    sup = os.path.join(out, "Data", "Supplementary")
    shutil.copy2(os.path.join(HERE, "gdp_nominal_1994_2004.csv"), sup)
    for rel in ["Cross-Country Files/rules_long_v4.csv", "Cross-Country Files/rules_long_echp_v4.csv",
                "Cross-Country Files/rules_long_v4_pre2004.csv", "LLM Validation/mapping_v2/ECHP_concordance.xlsx"]:
        p = os.path.join(base, rel)
        if os.path.exists(p): shutil.copy2(p, sup)
    idmap = D[["measure_id", "source_key"]]
    for f in ["rules_long_v4.csv", "rules_long_echp_v4.csv", "rules_long_v4_pre2004.csv"]:
        p = os.path.join(sup, f)
        if os.path.exists(p):
            r = pd.read_csv(p, dtype=str).merge(idmap, left_on="id", right_on="source_key", how="left").drop(columns="source_key")
            r.insert(0, "measure_id", r.pop("measure_id"))
            if f == "rules_long_v4.csv" and len(corr):
                r = replace_corrected_rules(r, D, corr, log)
            r.to_csv(p, index=False)

    # per country
    if not a.no_countries:
        for c in sorted(D.Country.unique()):
            cdir = os.path.join(out, "Countries", c); os.makedirs(cdir, exist_ok=True)
            f_ = D_full[D_full.Country == c]; s_ = D_silc[D_silc.Country == c]
            sheets = [(f"{c} 1994-2024", f_, S.LAYERS_FULL), (f"{c} 2004-2024 eligibility", s_, S.LAYERS_SILC)]
            sheets += [(n, t, None) for n, t, _ in summary_tables(f_, False)[1:]]
            write_xlsx(os.path.join(cdir, f"{c}_measures.xlsx"), sheets,
                       [f"{S.COUNTRY_NAMES[c]} ({c}) — FPI narrative dataset release {VERSION}"] + short[1:])
            print(f"  {c}: {len(f_)} measures 1994-2024, {len(s_)} in 2004-2024")

    for f in ["build_release.py", "release_schema.py", "run_full_pipeline.py", "gdp_nominal_1994_2004.csv", "superseded_v1_6.csv", "impact_corrections_v1_6.csv", "superseded_v1_7.csv", "impact_corrections_v1_7.csv", "superseded_v1_8.csv", "impact_corrections_v1_8.csv", "superseded_v1_9.csv", "impact_corrections_v1_9.csv", "superseded_v1_10.csv", "impact_corrections_v1_10.csv"] + TIMING_FILES + [fn for _, fn in CORRECTIONS]:
        p = os.path.join(HERE, f)
        if os.path.exists(p) and os.path.abspath(os.path.dirname(p)) != os.path.abspath(os.path.join(out, "Pipeline")):
            shutil.copy2(p, os.path.join(out, "Pipeline"))
    print("\n".join(log)); print("Release written to", out)


if __name__ == "__main__":
    main()
