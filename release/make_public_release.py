"""
make_public_release.py
Build the public package of the measure-level narrative dataset of fiscal policy and targeting
from an internal release folder (FPI_Dataset_Release_v1.x).

Usage:
    python make_public_release.py --release "<path to FPI_Dataset_Release_v1.11>" --out "<output folder>"

Writes two folders under --out:
    repo/data/...            files meant for the public GitHub repository:
                             codebook, country-year aggregates, preview sample, dashboard data
    full_data_private/...    the complete measure-level dataset (CSV, XLSX, DTA) and the
                             long-format survey rules; shared on request, never pushed

The internal release is read, never modified. Nothing in this script touches survey
microdata: eligibility shares are read as already computed in the internal release.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PUBLIC_VERSION = "0.9"           # preliminary public version
INTERNAL_RELEASE = "1.11"
PREVIEW_YEARS = [2022, 2023]     # years shown in full in the public preview
WORKED_EXAMPLES = ["ITA-2015-0063", "NLD-2023-0004"]  # added to the preview (matched below for IRL, ESP)

COUNTRY_NAMES = {"AUT": "Austria", "BEL": "Belgium", "DEU": "Germany", "DNK": "Denmark", "ESP": "Spain",
                 "FIN": "Finland", "FRA": "France", "HEL": "Greece", "IRL": "Ireland", "ITA": "Italy",
                 "NLD": "Netherlands", "PRT": "Portugal"}
MOTIVE_LABELS = {1: "Fiscal consolidation", 2: "Economic expansion", 3: "Redistribution",
                 4: "Public investment", 5: "Administrative / regulatory", 6: "Foreign policy", 7: "Other"}
TIMING_LABELS = {1: "Cyclical", 2: "Structural", 3: "Neither", 4: "Non-economic shock", 9: "Unclear"}
INFO_FOUND = {"A": "Located, instrument cited", "B": "Located, no instrument cited", "C": "Not located"}
VCAT = ["vcat_migrants_refugees", "vcat_long_term_unemployed", "vcat_widows_survivors", "vcat_energy_poverty",
        "vcat_homeless", "vcat_carers", "vcat_youth", "vcat_roma_minority"]

# ---------------------------------------------------------------------------------------------
# Public schema: (public name, internal name or None if derived, layer, label, description)
# Order here is the column order of the released files.
# ---------------------------------------------------------------------------------------------
L1, L2, L3, L4, L5, L6, L7 = ("1. Measure", "2. Budgetary impact", "3. Sources", "4. Targeting",
                              "5. Stated motivation", "6. Survey mapping", "7. Eligible share (EU-SILC)")
SCHEMA = [
    # 1. Measure
    ("measure_id", "measure_id", L1, "Measure ID", "Unique, stable identifier: ISO3-YEAR-sequence."),
    ("country", "Country", L1, "Country (code)", "Country code (ISO3; Greece is HEL, as in AFG)."),
    ("country_name", "country_name", L1, "Country", "Country name."),
    ("year", "Year", L1, "Year", "Year t of the budget or mid-year decision in which the measure is first announced."),
    ("measure", "Measure", L1, "Measure", "Self-explanatory description of the measure, written from the source documents."),
    ("afg_category", "Category", L1, "Instrument (code)", "Instrument category of Alesina, Favero and Giavazzi (2019), 27 codes."),
    ("afg_category_label", "category_label", L1, "Instrument", "Label of afg_category."),
    ("afg_component", "Components", L1, "AFG component", "Broader AFG component (e.g. Transfers, Personal Income Tax)."),
    ("tax_or_spending", "tax_or_spending", L1, "Tax or spending", "Side of the budget: Tax or Spending."),
    ("fiscal_channel", "fiscal_channel", L1, "Fiscal channel",
     "TAX (taxes on households), TRANSFER (transfers to households) or OTHER (government consumption, investment, firms)."),
    # 2. Budgetary impact
    ("impact_t", "Impact t", L2, "Impact t",
     "Budgetary impact in year t, relative to the no-policy-change baseline. Positive = improves the balance "
     "(consolidation), negative = worsens it (expansion). Unit: impact_unit."),
    ("impact_t1", "Impact t+1", L2, "Impact t+1", "Change in impact in t+1 (impacts are changes in level; a permanent measure has no further impact)."),
    ("impact_t2", "Impact t+2", L2, "Impact t+2", "Change in impact in t+2."),
    ("impact_t3", "Impact t+3", L2, "Impact t+3", "Change in impact in t+3."),
    ("impact_t4", "Impact t+4", L2, "Impact t+4", "Change in impact in t+4."),
    ("impact_t5", "Impact t+5", L2, "Impact t+5", "Change in impact in t+5 (non-zero for 8 measures)."),
    ("impact_unit", "impact_unit", L2, "Impact unit", "EUR bn, or DKK bn for Denmark."),
    ("impact_t_pct_gdp", "Impact_t_pctGDP", L2, "Impact t (% GDP)", "impact_t in per cent of nominal GDP of the same year and currency."),
    ("impact_t1_pct_gdp", "Impact_t1_pctGDP", L2, "Impact t+1 (% GDP)", "impact_t1 in per cent of nominal GDP of year t."),
    ("impact_t2_pct_gdp", "Impact_t2_pctGDP", L2, "Impact t+2 (% GDP)", "impact_t2 in per cent of nominal GDP of year t."),
    ("impact_t3_pct_gdp", "Impact_t3_pctGDP", L2, "Impact t+3 (% GDP)", "impact_t3 in per cent of nominal GDP of year t."),
    ("impact_t4_pct_gdp", "Impact_t4_pctGDP", L2, "Impact t+4 (% GDP)", "impact_t4 in per cent of nominal GDP of year t."),
    ("impact_t5_pct_gdp", None, L2, "Impact t+5 (% GDP)", "impact_t5 in per cent of nominal GDP of year t."),
    ("measure_direction", "measure_direction", L2, "Measure direction",
     "Sign of impact_t: consolidation (extractive), expansion (supportive) or neutral (zero impact in t)."),
    ("country_year_stance_pct_gdp", "country_year_stance_pctGDP", L2, "Country-year stance (% GDP)",
     "Sum of impact_t over all measures of the country-year, % of GDP. Positive = net consolidation."),
    ("country_year_phase", "fiscal_phase", L2, "Country-year phase", "CONSOLIDATION or EXPANSION: sign of country_year_stance_pct_gdp."),
    ("timing_measure", "timing_measure", L2, "Collection-timing measure",
     "TRUE for measures that only shift when taxes are collected or refunded (instalments, early refunds); "
     "entered with the printed first-year effect and its reversal. For robustness checks."),
    # 3. Sources
    ("source_main", "Source", L3, "Main source", "Main source of the country-year (AFG narrative files or the extension)."),
    ("source_document", "source_document_name", L3, "Source document", "Document in which the measure was located."),
    ("source_page", "source_page_reference", L3, "Page / table", "Page, table or article in source_document."),
    ("source_law", "source_law_identifier", L3, "Enacting instrument", "Law, decree or article that enacts the measure, where the documents name it."),
    ("source_excerpt", "source_excerpt_original", L3, "Source excerpt", "Verbatim excerpt, in the original language, on which motivation and targeting rest."),
    ("information_found", "evidence_tier", L3, "Information found (code)",
     "A = measure located in the documents and enacting instrument cited; B = located, no instrument cited; "
     "C = not located in the retrieved passages (fields coded from the measure description)."),
    ("information_found_label", None, L3, "Information found", "Label of information_found."),
    ("corrected_in_review", None, L3, "Corrected in review",
     "TRUE when a field of the record was corrected in the validation and audit rounds (releases 1.1-1.11)."),
    # 4. Targeting
    ("targeted", "target_population_found", L4, "Targeted",
     "TRUE when the statute restricts the measure to part of the population; FALSE for universal measures."),
    ("n_target_dimensions", "n_target_dimensions", L4, "Number of targeting dimensions",
     "Dimensions restricted (age, income, employment, household, sector, region, other)."),
    ("target_dimensions", "target_dimensions", L4, "Targeting dimensions", "The dimensions counted, e.g. 'employment; income'."),
    ("target_subnational_govt", "target_recipient_subnational", L4, "Recipient: sub-national government",
     "TRUE when the stated recipients are sub-national governments rather than households or firms."),
    ("target_population", "target_population_summary_en", L4, "Target population", "Target population in one sentence, in English."),
    ("target_age_min", "target_age_min", L4, "Age from", "Lower age bound."),
    ("target_age_max", "target_age_max", L4, "Age to", "Upper age bound."),
    ("target_income_min", "target_income_min", L4, "Income from", "Lower income bound, in the income concept of target_income_type."),
    ("target_income_max", "target_income_max", L4, "Income to",
     "Upper income bound; for tiered schedules the highest ceiling (tiers kept in target_other_criteria)."),
    ("target_income_type", "target_income_type", L4, "Income concept", "Income concept of the statute (gross, net, disposable, or a national concept)."),
    ("target_income_tested", "target_income_tested", L4, "Income-tested, no amount",
     "TRUE when eligibility depends on income or resources but the documents state no threshold."),
    ("target_employment_status", "target_employment_status", L4, "Employment status", "Employment criterion (employees, self-employed, unemployed, pensioners, ...)."),
    ("target_household_type", "target_household_type", L4, "Household type", "Household-composition criterion."),
    ("target_sector", "target_sector", L4, "Sector", "Sector or industry criterion."),
    ("target_region", "target_geographic", L4, "Region", "Sub-national geographic criterion."),
    ("target_other_criteria", "target_other_criteria", L4, "Other criteria", "Criteria outside the structured fields, and benefit tiers."),
    ("target_group", "target_group", L4, "Main target group",
     "employee, pensioner, low-income, self-employed, unemployed, disabled, student, family, other."),
    ("vulnerable_flag", "vulnerable_flag", L4, "Vulnerable group", "TRUE when the measure targets a vulnerable group (see vulnerable_categories)."),
    ("vulnerable_categories", None, L4, "Vulnerable categories",
     "Vulnerable groups named: migrants/refugees, long-term unemployed, widows/survivors, energy poverty, homeless, carers, youth, Roma/minorities."),
    ("criteria_completeness", "targeting_grade", L4, "Completeness of criteria",
     "Targeted measures only: high / medium / low. Combines the number of criteria recorded, whether the income "
     "threshold is numerical, whether the survey rule can be evaluated and whether an excerpt supports it."),
    # 5. Stated motivation
    ("motivation_text", "motivation_specific", L5, "Stated rationale", "Free-text summary of the motivation stated in the documents, in the words of the source."),
    ("motivation_category", "motivation_category", L5, "Motivation (code)", "Dominant stated motivation, 1-7 (see motivation_label)."),
    ("motivation_label", "motivation_label", L5, "Motivation", "Label of motivation_category."),
    ("cyclicality", "motivation_timing", L5, "Cyclicality (code)",
     "1 Cyclical (invokes current macro conditions), 2 Structural, 3 Neither, 4 Non-economic shock, 9 Unclear."),
    ("cyclicality_label", "motivation_timing_label", L5, "Cyclicality", "Label of cyclicality."),
    ("trigger_episode", "motivation_trigger", L5, "Trigger episode",
     "Episode named in the rationale: FINANCIAL_CRISIS_2008, COVID_19, ENERGY_CRISIS, EU_FISCAL_RULES, EU_IMF_PROGRAMME, ...; NONE if none."),
    ("exog_cycle", "exog_cycle", L5, "Exogenous to the cycle", "TRUE when cyclicality is not cyclical (code 1)."),
    ("exog_distribution", "exog_distribution", L5, "Exogenous to distribution", "TRUE when the motivation is not redistribution (category 3)."),
    # 6. Survey mapping
    ("survey_observability", "survey_observability", L6, "Observable in survey",
     "full / partial (proxy) / none: whether EU-SILC can represent the target population."),
    ("eval_survey", "eval_survey", L6, "Evaluation survey", "Survey on which the rule is written: EU-SILC (2004-2024) or ECHP (1994-2003)."),
    ("survey_rule", "eligibility_rule", L6, "Survey rule (EU-SILC)",
     "Eligibility criteria written as conditions on EU-SILC variables; '&' joins conditions, OR joins household-type blocks."),
    ("survey_rule_echp", "eligibility_rule_echp", L6, "Survey rule (ECHP)", "Rule translated to ECHP variables, for 1994-2003."),
    ("echp_status", "echp_status", L6, "ECHP translation", "exact / approx / reduced / not_evaluable / universal / not_observable."),
    ("complementary_survey", "complementary_survey", L6, "Complementary survey",
     "Survey that can represent the population when EU-SILC cannot (HBS with COICOP category for consumption, LFS, EHIS), or none."),
    ("not_observable_criteria", "not_observable_criteria", L6, "Criteria not observable", "Statutory criteria that no survey variable represents."),
    ("mapping_rationale", "mapping_rationale", L6, "Mapping rationale", "Short justification of the survey rule."),
    # 7. Eligible share
    ("eligibility_status", "eligibility_status", L7, "Eligibility status",
     "OK / PARTIAL / UNIVERSAL / NOT OBSERVABLE / NO DATA FOR YEAR / NOT TARGETED; NOT EVALUATED for 1994-2003."),
    ("eligible_share_pct", "eligible_share_pct", L7, "Eligible share (%)",
     "Headline. Weighted % of the population (persons, or households for household rules) satisfying the survey rule, "
     "EU-SILC cross-section of year t. For region-specific measures the region is evaluated at the NUTS-1 macro-region, "
     "the finest level in the EU-SILC user database (see eligible_share_region_pct)."),
    ("eligible_share_region_pct", "eligible_share_pct_geo", L7, "Eligible share, region (%)",
     "Equal to eligible_share_pct except for region-specific measures (regional_share = TRUE), where the share is "
     "rescaled from the NUTS-1 macro-region to the region named in the statute, as % of the national population."),
    ("regional_share", None, L7, "Region-specific share",
     "TRUE when eligible_share_pct refers to the NUTS-1 macro-region and eligible_share_region_pct to the region of the statute (26 Italian measures)."),
    ("eligibility_conditions_applied", "eligibility_conditions_applied", L7, "Conditions applied", "Conditions actually evaluated in that EU-SILC wave."),
    ("eligibility_flags", "eligibility_flags", L7, "Eligibility flags", "Conditions that could not be evaluated in that wave, and bound warnings."),
    ("in_analytic_sample", "in_analytic_sample", L7, "In analytic sample",
     "TRUE for the targeted measures with an evaluated survey rule used in the distributional analysis of the paper."),
]
# Record-level corrections applied in the public build (to be carried into the next internal release).
PUBLIC_CORRECTIONS = {
    # Help to Buy (Ireland, 2017): none of its criteria (first-time buyer, new dwelling, price, loan-to-value)
    # has an EU-SILC counterpart; a rule on "has paid income tax" alone carries no information (paper, Section 4).
    "IRL-2017-0036": dict(survey_observability="none", eligibility_rule=np.nan, eligibility_status="NOT OBSERVABLE",
                          eligible_share_pct=np.nan, eligible_share_pct_geo=np.nan,
                          eligibility_conditions_applied=np.nan, in_analytic_sample=False),
}
ELIG_COLS = ["eligibility_status", "eligible_share_pct", "eligible_share_pct_geo",
             "eligibility_conditions_applied", "eligibility_flags", "in_analytic_sample"]


def build(release: Path, out: Path):
    data = release / "Data"
    full = pd.read_csv(data / "FPI_measures_1994_2024.csv", low_memory=False)
    elig = pd.read_csv(data / "FPI_measures_2004_2024_eligibility.csv", low_memory=False)

    # rows: live measures only
    df = full[~full["superseded"].astype(bool)].copy()
    df = df.merge(elig[["measure_id"] + ELIG_COLS], on="measure_id", how="left")

    for mid, fields in PUBLIC_CORRECTIONS.items():
        assert (df["measure_id"] == mid).sum() == 1, mid
        for col, val in fields.items():
            if col == "in_analytic_sample":
                df[col] = df[col].astype(object)
            df.loc[df["measure_id"] == mid, col] = val

    # derived columns
    lvl = ["Impact t", "Impact t+1", "Impact t+2", "Impact t+3", "Impact t+4"]
    pct = ["Impact_t_pctGDP", "Impact_t1_pctGDP", "Impact_t2_pctGDP", "Impact_t3_pctGDP", "Impact_t4_pctGDP"]
    ratios = pd.concat([(df[p] / df[l]).where(df[l].fillna(0) != 0) for l, p in zip(lvl, pct)], axis=1)
    factor = ratios.median(axis=1)
    df["impact_t5_pct_gdp"] = (df["Impact t+5"].fillna(0) * factor).round(4)
    df.loc[df["Impact t+5"].isna(), "impact_t5_pct_gdp"] = np.nan
    if df["Impact t+5"].fillna(0).ne(0).any():
        assert factor[df["Impact t+5"].fillna(0) != 0].notna().all(), "no % GDP factor for a t+5 impact"

    df["information_found_label"] = df["evidence_tier"].map(INFO_FOUND)
    df["corrected_in_review"] = df["correction_notes"].notna()
    df["vulnerable_categories"] = df[VCAT].apply(
        lambda r: "; ".join(c.replace("vcat_", "").replace("_", " ") for c in VCAT if r[c] is True or r[c] == "True"),
        axis=1).replace("", np.nan)
    pre = df["Year"] < 2004
    df.loc[pre, "eligibility_status"] = "NOT EVALUATED"
    df["regional_share"] = (df["eligible_share_pct"].notna()
                            & ~np.isclose(df["eligible_share_pct"].fillna(-1), df["eligible_share_pct_geo"].fillna(-1)))

    # select and rename
    cols, rename = [], {}
    for pub, internal, *_ in SCHEMA:
        src = internal if internal else pub
        cols.append(src)
        rename[src] = pub
    pubdf = df[cols].rename(columns=rename)
    pubdf["targeted"] = pubdf["targeted"].map({True: True, False: False, "True": True, "False": False})
    for b in ["targeted", "target_income_tested", "vulnerable_flag", "in_analytic_sample"]:
        pubdf[b] = pubdf[b].map({True: True, False: False, "True": True, "False": False, "TRUE": True})
    pubdf["target_income_tested"] = pubdf["target_income_tested"].fillna(False)
    pubdf["in_analytic_sample"] = pubdf["in_analytic_sample"].fillna(False)
    pubdf = pubdf.sort_values(["country", "year", "measure_id"]).reset_index(drop=True)

    # codebook
    cb = pd.DataFrame([dict(column=p, layer=l, label=lab, description=d) for p, _, l, lab, d in SCHEMA])
    cb["filled_pct"] = cb["column"].map(lambda c: round(100 * pubdf[c].notna().mean(), 1))
    cb["type"] = cb["column"].map(lambda c: str(pubdf[c].dtype))

    # ---------- private full data ----------
    priv = out / "full_data_private"
    priv.mkdir(parents=True, exist_ok=True)
    stem = f"measures_1994_2024_v{PUBLIC_VERSION}"
    pubdf.to_csv(priv / f"{stem}.csv", index=False, encoding="utf-8")
    write_xlsx(pubdf, cb, priv / f"{stem}.xlsx")
    write_dta(pubdf, cb, priv / f"{stem}.dta")
    cb.to_csv(priv / "codebook.csv", index=False)
    for f in ["rules_long_v4.csv", "rules_long_echp_v4.csv"]:
        r = pd.read_csv(data / "Supplementary" / f)
        r[r["measure_id"].isin(pubdf["measure_id"])].to_csv(priv / f.replace("_v4", "_survey_rules"), index=False)

    # ---------- public repo data ----------
    pub = out / "repo" / "data"
    for sub in ["codebook", "aggregates", "preview"]:
        (pub / sub).mkdir(parents=True, exist_ok=True)
    cb.to_csv(pub / "codebook" / "codebook.csv", index=False)
    write_codebook_md(cb, out / "repo" / "docs" / "codebook.md")
    write_xlsx(None, cb, pub / "codebook" / "codebook.xlsx")

    agg = country_year(pubdf)
    gdp = (df[["Country", "Year", "gdp_nominal_EURbn"]].drop_duplicates(["Country", "Year"])
           .rename(columns={"Country": "country", "Year": "year", "gdp_nominal_EURbn": "gdp_eur_bn"}))
    agg = agg.merge(gdp, on=["country", "year"], how="left")
    agg.to_csv(pub / "aggregates" / "country_year.csv", index=False)

    examples = set(WORKED_EXAMPLES)
    examples |= set(pubdf.loc[(pubdf.country == "IRL") & (pubdf.year == 2017)
                              & pubdf.measure.str.contains("Help to Buy", case=False), "measure_id"])
    examples |= set(pubdf.loc[(pubdf.country == "ESP") & (pubdf.year == 2010) & (pubdf.afg_category == "INDT")
                              & pubdf.measure.str.contains("VAT|IVA", case=False), "measure_id"])
    prev = pubdf[pubdf.year.isin(PREVIEW_YEARS) | pubdf.measure_id.isin(examples)].copy()
    prev["worked_example"] = prev.measure_id.isin(examples)
    pstem = f"measures_preview_{PREVIEW_YEARS[0]}_{PREVIEW_YEARS[-1]}_v{PUBLIC_VERSION}"
    prev.to_csv(pub / "preview" / f"{pstem}.csv", index=False, encoding="utf-8")
    cbp = pd.concat([cb, pd.DataFrame([dict(column="worked_example", layer=L1, label="Worked example",
                                            description="TRUE for the four measures followed in Section 4 of the paper.",
                                            filled_pct=100.0, type="bool")])], ignore_index=True)
    write_xlsx(prev, cbp, pub / "preview" / f"{pstem}.xlsx")
    write_dta(prev, cbp, pub / "preview" / f"{pstem}.dta")

    # dashboard data
    dash = dashboard_json(pubdf, agg, prev)
    (out / "repo" / "docs").mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dash, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    (out / "repo" / "docs" / "dashboard_data.json").write_text(payload, encoding="utf-8")
    template = Path(__file__).with_name("dashboard_template.html")
    if template.exists():
        html = template.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
        (out / "repo" / "docs" / "index.html").write_text(html, encoding="utf-8")

    summary = dict(measures=len(pubdf), measures_2004=int((pubdf.year >= 2004).sum()),
                   targeted=int(pubdf.targeted.fillna(False).sum()),
                   targeted_2004=int(pubdf.loc[pubdf.year >= 2004, "targeted"].fillna(False).sum()),
                   evaluated=int(pubdf.eligibility_status.isin(["OK", "PARTIAL"]).sum()),
                   analytic=int(pubdf.in_analytic_sample.sum()),
                   regional=int(pubdf.regional_share.sum()),
                   preview_rows=len(prev), columns=len(pubdf.columns), examples=sorted(examples))
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return pubdf, prev, agg


def universal(d):
    """Universal: the statute states no eligibility criterion (no targeting dimension), as in the paper."""
    return d["n_target_dimensions"].fillna(0) == 0


def income_tested(d):
    """Income-tested: an income bound or a means test is among the targeting dimensions, as in the paper."""
    return d["target_dimensions"].fillna("").str.contains("income")


def country_year(d: pd.DataFrame) -> pd.DataFrame:
    """Country-year aggregates in % of GDP (first-year impacts). Sign: + consolidation, - expansion."""
    d = d.copy()
    x = d["impact_t_pct_gdp"].fillna(0)
    d["_cons"] = x.clip(lower=0)
    d["_exp"] = (-x).clip(lower=0)
    d["_abs"] = x.abs()
    d["_tgt_abs"] = d["_abs"].where(d["targeted"] == True, 0)
    d["_univ_abs"] = d["_abs"].where(universal(d), 0)
    d["_cyc_abs"] = d["_abs"].where(d["cyclicality"] == 1, 0)
    d["_inc_abs"] = d["_abs"].where(income_tested(d), 0)
    g = d.groupby(["country", "country_name", "year"])
    out = g.agg(n_measures=("measure_id", "size"), net_pct_gdp=("impact_t_pct_gdp", "sum"),
                consolidation_pct_gdp=("_cons", "sum"), expansion_pct_gdp=("_exp", "sum"),
                gross_pct_gdp=("_abs", "sum"), targeted_pct_gdp=("_tgt_abs", "sum"), universal_pct_gdp=("_univ_abs", "sum"),
                cyclical_pct_gdp=("_cyc_abs", "sum"), income_tested_pct_gdp=("_inc_abs", "sum")).reset_index()
    for k, lab in MOTIVE_LABELS.items():
        col = "motive_" + lab.lower().split(" /")[0].replace(" ", "_") + "_pct_gdp"
        out = out.merge(d[d.motivation_category == k].groupby(["country", "year"])["_abs"].sum().rename(col).reset_index(),
                        on=["country", "year"], how="left")
    for side in ["Tax", "Spending"]:
        out = out.merge(d[d.tax_or_spending == side].groupby(["country", "year"])["impact_t_pct_gdp"].sum()
                        .rename(f"net_{side.lower()}_pct_gdp").reset_index(), on=["country", "year"], how="left")
    num = out.select_dtypes("number").columns.drop(["year", "n_measures"])
    out[num] = out[num].fillna(0).round(4)
    return out


def dashboard_json(d, agg, prev):
    episodes = [("Maastricht convergence", 1994, 1998), ("Early monetary union", 1999, 2007),
                ("Financial crisis", 2008, 2009), ("Sovereign debt crisis", 2010, 2014),
                ("Recovery", 2015, 2019), ("Pandemic", 2020, 2021), ("Energy crisis", 2022, 2024)]
    d = d.copy()
    d["_abs"] = d["impact_t_pct_gdp"].abs().fillna(0)
    d["_side"] = np.where(d["impact_t_pct_gdp"].fillna(0) > 0, "Contractionary",
                          np.where(d["impact_t_pct_gdp"].fillna(0) < 0, "Expansionary", "Neutral"))
    d["_ep"] = None
    for name, a, b in episodes:
        d.loc[d.year.between(a, b), "_ep"] = name
    # motive mix by side and episode (share of gross first-year impact)
    mix = []
    for (ep, side), g in d[d._side != "Neutral"].groupby(["_ep", "_side"]):
        tot = g._abs.sum()
        for k, lab in MOTIVE_LABELS.items():
            mix.append(dict(episode=ep, side=side, motive=lab, share=round(100 * g.loc[g.motivation_category == k, "_abs"].sum() / tot, 1)))
    # design shares by side and episode
    d["_temp"] = False
    tail = d[["impact_t1_pct_gdp", "impact_t2_pct_gdp", "impact_t3_pct_gdp", "impact_t4_pct_gdp", "impact_t5_pct_gdp"]].fillna(0).sum(axis=1)
    first = d["impact_t_pct_gdp"].fillna(0)
    d["_temp"] = (first != 0) & ((-tail / first.where(first != 0)) >= 0.8)
    d["_inc"] = income_tested(d)
    design = []
    for (ep, side), g in d[d._side != "Neutral"].groupby(["_ep", "_side"]):
        tot = g._abs.sum()
        design.append(dict(episode=ep, side=side,
                           universal=round(100 * g.loc[universal(g), "_abs"].sum() / tot, 1),
                           temporary=round(100 * g.loc[g._temp, "_abs"].sum() / tot, 1),
                           income_tested=round(100 * g.loc[g._inc, "_abs"].sum() / tot, 1)))
    # eligible-share distribution (evaluated targeted measures, 2004-2024)
    s = d.loc[d.eligibility_status.isin(["OK", "PARTIAL"]), "eligible_share_pct"].dropna()
    main_bins = list(range(0, 101, 10))           # equal 10-point bins over 0-100%
    zoom_bins = list(range(0, 11, 1))             # equal 1-point bins over 0-10%
    main_counts = np.histogram(s, bins=main_bins[:-1] + [100.0001])[0].tolist()
    zoom_counts = np.histogram(s[s < 10], bins=zoom_bins[:-1] + [9.99999])[0].tolist()
    keep = ["measure_id", "country", "country_name", "year", "measure", "afg_category_label", "tax_or_spending",
            "impact_t", "impact_unit", "impact_t_pct_gdp", "measure_direction", "motivation_label", "motivation_text",
            "cyclicality_label", "trigger_episode", "targeted", "target_population", "target_group",
            "target_income_max", "target_income_type", "survey_observability", "survey_rule", "eligibility_status",
            "eligible_share_pct", "eligible_share_region_pct", "information_found_label", "source_document",
            "source_page", "source_law", "source_excerpt", "worked_example"]
    rows = prev[keep].replace({np.nan: None}).to_dict(orient="records")
    return dict(meta=dict(version=PUBLIC_VERSION, internal_release=INTERNAL_RELEASE, n_measures=len(d),
                          n_countries=int(d.country.nunique()), n_targeted=int((d.targeted == True).sum()), years=[int(d.year.min()), int(d.year.max())],
                          preview_years=PREVIEW_YEARS, countries=COUNTRY_NAMES),
                country_year=agg.to_dict(orient="records"), motive_mix=mix, design=design,
                share_hist=dict(main=dict(bins=main_bins, counts=main_counts), zoom=dict(bins=zoom_bins, counts=zoom_counts),
                                n=int(len(s)), n_below_10=int((s < 10).sum()), median=round(float(s.median()), 1)),
                preview=rows)


def write_codebook_md(cb, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Codebook (v{PUBLIC_VERSION})", "",
             "Every column of the dataset, by layer. `filled` is the share of the 12,694 measures with a value; "
             "layer 7 is filled for 2004-2024 only. Generated by `release/make_public_release.py`.", ""]
    for layer, g in cb.groupby("layer", sort=True):
        lines += [f"## {layer}", "", "| Column | Label | Description | Filled |", "|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(f"| `{r.column}` | {r.label} | {r.description.replace('|', '/')} | {r.filled_pct:.0f}% |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_xlsx(df, cb, path):
    layer_colours = {L1: "D6DCE4", L2: "DAE3F3", L3: "FFF2CC", L4: "E2EFDA", L5: "E4DFEC", L6: "FBE5D6", L7: "F8D7DA"}
    from openpyxl.styles import PatternFill, Font, Alignment
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        if df is not None:
            df.to_excel(xw, sheet_name="Data", index=False)
        cb.to_excel(xw, sheet_name="Codebook", index=False)
        wb = xw.book
        if df is not None:
            ws = wb["Data"]
            lay = dict(zip(cb.column, cb.layer))
            for j, c in enumerate(df.columns, start=1):
                cell = ws.cell(row=1, column=j)
                cell.fill = PatternFill("solid", fgColor=layer_colours.get(lay.get(c, L1), "D6DCE4"))
                cell.font = Font(bold=True)
                ws.column_dimensions[cell.column_letter].width = 14 if len(c) < 14 else min(len(c) + 2, 40)
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
        wc = wb["Codebook"]
        for j, w in zip("ABCDEF", [30, 26, 30, 100, 10, 10]):
            wc.column_dimensions[j].width = w
        for row in wc.iter_rows(min_row=2):
            row[3].alignment = Alignment(wrap_text=True, vertical="top")
            row[1].fill = PatternFill("solid", fgColor=layer_colours.get(row[1].value, "FFFFFF"))
        for c in wc[1]:
            c.font = Font(bold=True)
        wc.freeze_panes = "A2"


def write_dta(df, cb, path):
    x = df.copy()
    labels = dict(zip(cb.column, cb.label))
    strl = []
    for c in x.columns:
        v = x[c]
        if v.dtype == bool or (v.notna().any() and v.dropna().map(lambda z: isinstance(z, (bool, np.bool_))).all()):
            x[c] = v.map({True: 1, False: 0}).astype("float")
        elif pd.api.types.is_string_dtype(v) or v.dtype == object:
            x[c] = v.where(v.notna(), "").astype(str).astype(object)
            if x[c].str.len().max() > 60:
                strl.append(c)
    x.to_stata(path, write_index=False, version=118,
               variable_labels={c: labels.get(c, c)[:80] for c in x.columns}, convert_strl=strl)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    build(a.release, a.out)
