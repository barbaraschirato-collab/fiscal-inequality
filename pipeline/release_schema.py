"""
release_schema.py
Column schema of the Fiscal Policy and Inequality (FPI) narrative dataset release:
one entry per released column, grouped by information layer, with the text used
in the Dictionary sheet. Edit here to add, drop or re-document a column; the
builder (build_release.py) reads nothing else.

Each column: (name, label, description, coverage)
coverage: "all" = 1994-2024 | "2004+" = only 2004-2024 rows | "pre-2004" = only 1994-2003 rows
"""

LAYERS = [
    # key, title, dark colour (band), light colour (header), short description
    ("id", "1. Identification", "#44546A", "#D6DCE4",
     "Who, when, what: country, year, AFG category and the measure text."),
    ("fiscal", "2. Fiscal impact", "#2F5597", "#DAE3F3",
     "Budgetary impact of the measure (t to t+5), in levels and in % of GDP, and the fiscal stance of the country-year."),
    ("source", "3. Sources and quality", "#7F6000", "#FFF2CC",
     "Documents the measure was extracted from, verbatim excerpt, and extraction confidence."),
    ("target", "4. Targeting", "#375623", "#E2EFDA",
     "Who the measure is aimed at, as stated in the source: age, income, employment, household, sector, region."),
    ("motive", "5. Motivation", "#5B2C6F", "#E4DFEC",
     "Why the measure was enacted: primary and secondary motive, cyclical vs structural timing, named trigger episode, exogeneity flags."),
    ("mapping", "6. Survey mapping", "#C55A11", "#FBE5D6",
     "The target population translated into an eligibility rule on household survey variables (EU-SILC; ECHP for 1994-2002)."),
    ("elig", "7. Eligibility (EU-SILC)", "#A50021", "#F8D7DA",
     "Share of the population eligible for the measure, computed on EU-SILC microdata (2004-2024 only)."),
]

C = {}   # layer -> list of (name, label, description, coverage)

C["id"] = [
    ("measure_id", "Measure ID", "Stable identifier of the measure in this release: <Country>-<Year>-<sequence within the country-year>.", "all"),
    ("Country", "Country (ISO3)", "ISO 3166 alpha-3 code as used in the AFG files (HEL = Greece).", "all"),
    ("Year", "Year", "Year in which the measure takes effect (AFG convention).", "all"),
    ("Measure", "Measure", "Description of the fiscal measure (English, from the AFG narrative files and the extension).", "all"),
    ("Category", "AFG category (code)", "One of the 27 categories of Alesina, Favero and Giavazzi (2019).", "all"),
    ("category_label", "AFG category", "Label of the AFG category.", "all"),
    ("tax_or_spending", "Tax or spending", "Revenue side (Tax) or expenditure side (Spending) of the AFG category.", "all"),
    ("fiscal_channel", "Fiscal channel", "TAX (taxes on households), TRANSFER (transfers to households) or OTHER (government consumption, investment, firms).", "all"),
    ("Components", "AFG component", "AFG component / sub-category as in the source file.", "all"),
    ("country_name", "Country name", "English country name.", "all"),
    ("welfare_regime", "Welfare regime", "Esping-Andersen type regime: Continental, Nordic, Southern, Liberal.", "all"),
    ("survey_period", "Survey period", "ECHP (1994-2003) or EU-SILC (2004-2024): household survey the measure is matched to.", "all"),
    ("source_key", "Source key", "Key of the row in the pipeline files: row_id of the 2004-2024 master (r<row_id>) or data row of the country file (e<ISO3>_<row>).", "all"),
]

C["fiscal"] = [
    ("Impact t", "Impact t", "Budgetary impact in the year the measure takes effect. Positive = deficit-reducing (consolidation), negative = expansionary. Unit: see impact_unit.", "all"),
    ("Impact t+1", "Impact t+1", "Budgetary impact one year later (first difference, AFG convention).", "all"),
    ("Impact t+2", "Impact t+2", "Budgetary impact two years later.", "all"),
    ("Impact t+3", "Impact t+3", "Budgetary impact three years later.", "all"),
    ("Impact t+4", "Impact t+4", "Budgetary impact four years later.", "all"),
    ("Impact t+5", "Impact t+5", "Budgetary impact five years later (recorded in the 1994-2003 files only).", "pre-2004"),
    ("impact_unit", "Impact unit", "Unit of the Impact columns: EUR bn (pre-euro amounts converted at the irrevocable rates); DKK bn for Denmark.", "all"),
    ("gdp_nominal_EURbn", "Nominal GDP (EUR bn)", "Nominal GDP of the country-year, EUR bn (Eurostat nama_10_gdp; DKK converted at 7.44 for Denmark).", "all"),
    ("Impact_t_pctGDP", "Impact t (% GDP)", "Impact t as % of nominal GDP of the same currency.", "all"),
    ("Impact_t1_pctGDP", "Impact t+1 (% GDP)", "Impact t+1 as % of GDP.", "all"),
    ("Impact_t2_pctGDP", "Impact t+2 (% GDP)", "Impact t+2 as % of GDP.", "all"),
    ("Impact_t3_pctGDP", "Impact t+3 (% GDP)", "Impact t+3 as % of GDP.", "all"),
    ("Impact_t4_pctGDP", "Impact t+4 (% GDP)", "Impact t+4 as % of GDP.", "all"),
    ("country_year_stance_pctGDP", "Country-year stance (% GDP)", "Sum of Impact t over the measures of the country-year, % of GDP, excluding entries flagged as superseded. Positive = consolidation.", "all"),
    ("superseded", "Superseded entry", "TRUE if the entry repeats measures that another entry of the same country-year already records (an earlier vintage of a cumulative official table, or a level restated in a later year), or is not a discretionary measure. Superseded entries are kept so that measure_id values stay fixed; exclude them from any sum. See superseded_by.", "all"),
    ("superseded_by", "Superseded by", "For superseded entries: the table or entries that record the same measures, or the reason for exclusion.", "all"),
    ("timing_measure", "Collection-timing measure", "TRUE for measures that only shift when taxes are collected or refunded (instalment rules, early refunds, advance collection): entered with the printed first-year effect and its reversal the next year. Flag identified in the audit of 2004-2019 (release 1.8), for robustness checks.", "all"),
    ("fiscal_phase", "Fiscal phase", "CONSOLIDATION or EXPANSION: sign of the country-year stance.", "all"),
    ("measure_direction", "Measure direction", "consolidation (extractive), expansion (supportive) or neutral: sign of Impact t.", "all"),
]

C["source"] = [
    ("Source", "Source (AFG)", "Source cited for the measure in the AFG narrative files or the extension.", "all"),
    ("source_document_name", "Source document", "Budget document the pipeline extracted the measure from.", "all"),
    ("source_page_reference", "Page / table", "Page or table reference in the source document.", "all"),
    ("source_law_identifier", "Law", "Law or decree identifier, when stated.", "all"),
    ("source_excerpt_original", "Source excerpt", "Verbatim passage in the original language on which the extraction is based.", "all"),
    ("evidence_tier", "Evidence tier", "A = measure-level passage with explicit targeting; B = package-level passage; C = weak or no passage.", "all"),
    ("confidence_score", "Extraction confidence (0-100)", "Mechanical confidence score of the extraction.", "all"),
    ("confidence_grade", "Extraction confidence", "high / medium / low.", "all"),
    ("extraction_notes", "Extraction notes", "Notes written during extraction.", "all"),
    ("correction_notes", "Correction notes", "Manual corrections applied to the 2004-2024 master.", "2004+"),
]

C["target"] = [
    ("target_population_found", "Targeted", "TRUE when the source states a specific target population; FALSE for measures without a distributional target (e.g. general spending cuts).", "all"),
    ("n_target_dimensions", "Number of targeting dimensions", "How many dimensions the target restricts (age, income, employment, household, sector, region, other). Values that restate the whole population (employment 'all', a national or federal scope) are not counted; region counts sub-national targeting only.", "all"),
    ("target_dimensions", "Targeting dimensions", "The dimensions counted in n_target_dimensions, e.g. 'employment; income'. Useful as a filter.", "all"),
    ("target_recipient_subnational", "Recipient: sub-national government", "TRUE when the stated recipients of a targeted measure are sub-national governments (municipalities, regions, provinces, Laender, local authorities) rather than households or firms. Release 1.1 flag for robustness checks; the targeting code itself is not changed.", "all"),
    ("target_population_summary_en", "Target population", "English description of the target population.", "all"),
    ("target_age_min", "Age from", "Minimum age of the target population.", "all"),
    ("target_age_max", "Age to", "Maximum age of the target population.", "all"),
    ("target_income_min", "Income from", "Lower income threshold, EUR (pre-euro amounts converted; DKK for Denmark).", "all"),
    ("target_income_max", "Income to", "Upper income threshold.", "all"),
    ("target_income_type", "Income concept", "Income concept of the thresholds (gross, net, taxable, household, ...).", "all"),
    ("target_income_tested", "Income-tested (no amount)", "TRUE when eligibility or the amount depends on income or resources but the source gives no threshold (means-tested schemes, earnings conditions). Counts in the income dimension. Release 1.11.", "all"),
    ("target_employment_status", "Employment status", "Employment status targeted (employees, self-employed, unemployed, pensioners, ...).", "all"),
    ("target_household_type", "Household type", "Household type targeted (families with children, single parents, ...).", "all"),
    ("target_sector", "Sector", "Sector of activity targeted.", "all"),
    ("target_geographic", "Region", "Region targeted.", "all"),
    ("target_other_criteria", "Other criteria", "Any other eligibility criterion stated in the source.", "all"),
    ("targeting_score", "Targeting score", "Precision of the stated targeting (0-100).", "all"),
    ("targeting_grade", "Targeting precision", "high / medium / low.", "all"),
    ("target_group", "Target group", "Main beneficiary group: employee, pensioner, low-income, self-employed, unemployed, disabled, student, other.", "2004+"),
    ("vulnerable_flag", "Vulnerable group", "TRUE when the measure targets a vulnerable group (see vcat_ columns). Defined for the analytic sample only.", "2004+"),
    ("vcat_migrants_refugees", "Migrants / refugees", "Targets migrants or refugees.", "2004+"),
    ("vcat_long_term_unemployed", "Long-term unemployed", "Targets the long-term unemployed.", "2004+"),
    ("vcat_widows_survivors", "Widows / survivors", "Targets widows or survivors.", "2004+"),
    ("vcat_energy_poverty", "Energy poverty", "Targets energy-poor households.", "2004+"),
    ("vcat_homeless", "Homeless", "Targets homeless people.", "2004+"),
    ("vcat_carers", "Carers", "Targets carers.", "2004+"),
    ("vcat_youth", "Youth", "Targets young people.", "2004+"),
    ("vcat_roma_minority", "Roma / minorities", "Targets Roma or ethnic minorities.", "2004+"),
]

C["motive"] = [
    ("motivation_specific", "Stated rationale", "Free-text rationale of the measure, as stated in the source (primary field).", "all"),
    ("motivation_category", "Primary motive (code)", "1 consolidation, 2 expansion, 3 redistribution, 4 public investment, 5 administrative/regulatory, 6 foreign policy, 7 other.", "all"),
    ("motivation_label", "Primary motive", "Label of motivation_category.", "all"),
    ("motivation_category_2", "Secondary motive (code)", "Second distinct purpose stated for the measure (same codes); blank when only one purpose is stated. Conservative (model-coded).", "all"),
    ("motivation_label_2", "Secondary motive", "Label of motivation_category_2.", "all"),
    ("motivation_category_2_rule", "Secondary motive, lenient (code)", "Secondary motive from the deterministic rules pass (more often filled). Report results under both.", "all"),
    ("motivation_multi", "Multi-purpose", "TRUE when a secondary motive is recorded.", "all"),
    ("motivation_pair", "Motive pair", "'i+j' (i<j) when multi-purpose, 'i' otherwise.", "all"),
    ("motivation_timing", "Timing (code)", "1 cyclical, 2 structural, 3 neither, 4 non-economic shock, 9 unclear.", "all"),
    ("motivation_timing_label", "Timing", "Label of motivation_timing.", "all"),
    ("motivation_trigger", "Trigger episode", "Named episode invoked in the rationale (FINANCIAL_CRISIS_2008, COVID_19, ENERGY_CRISIS, EU_FISCAL_RULES, ...); NONE if none.", "all"),
    ("exog_cycle", "Exogenous to the cycle", "TRUE when timing is not cyclical (AFG-style exogeneity).", "all"),
    ("exog_distribution", "Exogenous to distribution", "TRUE when neither motive is redistribution (3).", "all"),
    ("motivation_v2_method", "Motivation coding method", "rule, llm, rule+llm, rule/llm-conflict, manual.", "all"),
    ("motivation_v2_confidence", "Motivation confidence", "0-100.", "all"),
    ("motivation_v2_review", "Flagged for review", "TRUE when the motivation coding is in the review queue.", "all"),
    ("motivation_v2_notes", "Motivation notes", "Rules fired, adjudication rules applied, residual ambiguity.", "all"),
]

C["mapping"] = [
    ("survey_observability", "Observable in survey", "full / partial (proxy) / none: whether EU-SILC can represent the target population.", "all"),
    ("eligibility_rule", "Eligibility rule (EU-SILC)", "Readable rule in canonical EU-SILC variables: OR-list of AND-blocks; @hh = any household member.", "all"),
    ("eligibility_rule_json", "Eligibility rule (JSON)", "Machine-readable rule: {blocks: [[{var, cond, scope}]], unit}.", "all"),
    ("complementary_survey", "Complementary survey", "Survey that can represent the population when EU-SILC cannot: HBS (with COICOP), LFS, EHIS, HFCS, or none.", "all"),
    ("not_observable_criteria", "Criteria not observable", "Statutory criteria that no survey variable represents.", "all"),
    ("mapping_rationale", "Mapping rationale", "Two-sentence justification of the rule.", "all"),
    ("mapping_flags", "Mapping flags", "Deterministic checks and corrections applied to the rule.", "all"),
    ("mapping_version", "Mapping version", "Prompt version and model.", "all"),
    ("eval_survey", "Evaluation survey", "Survey on which the rule is evaluated: ECHP (1994-2002, nearest wave) or EU-SILC.", "all"),
    ("eval_wave", "Evaluation wave", "Survey wave used.", "all"),
    ("eligibility_rule_echp", "Eligibility rule (ECHP)", "The rule translated to ECHP UDB variables (1994-2002); income thresholds in national currency.", "pre-2004"),
    ("eligibility_rule_echp_json", "Eligibility rule ECHP (JSON)", "Machine-readable ECHP rule; each condition carries its ECHP file (R/P/H).", "pre-2004"),
    ("echp_status", "ECHP translation", "exact / approx / reduced / not_evaluable / universal / not_observable.", "pre-2004"),
    ("echp_flags", "ECHP flags", "Approximations of the ECHP translation.", "pre-2004"),
]

C["elig"] = [
    ("eligibility_status", "Eligibility status", "OK / PARTIAL / UNIVERSAL / NOT OBSERVABLE / NO DATA FOR YEAR / NOT TARGETED.", "2004+"),
    ("eligible_share_pct", "Eligible share (%)", "Weighted % of the population (persons, or households for household rules) that satisfies the rule, EU-SILC cross-section of the year.", "2004+"),
    ("eligible_share_pct_geo", "Eligible share, national (%)", "For region-specific rules: share rescaled to the national population.", "2004+"),
    ("eligibility_conditions_applied", "Conditions applied", "Conditions actually evaluated in that EU-SILC wave.", "2004+"),
    ("eligibility_flags", "Eligibility flags", "Conditions that could not be evaluated in that wave.", "2004+"),
    ("in_analytic_sample", "In analytic sample", "TRUE for the targeted, observable measures used in the distributional analysis.", "2004+"),
]

# columns of the 1994-2024 dataset: layers 1-6 (no eligibility shares)
LAYERS_FULL = ["id", "fiscal", "source", "target", "motive", "mapping"]
# columns of the 2004-2024 dataset: all layers
LAYERS_SILC = ["id", "fiscal", "source", "target", "motive", "mapping", "elig"]

CATEGORY_LABELS = {
    "CONS": "Consumption", "INV": "Investment", "SAL": "Salaries",
    "NYCEX": "Not yet classified spending", "OTHEX": "Other spending",
    "PIDT": "Personal income direct taxes", "CDT": "Corporate direct taxes",
    "NYCPC": "Direct taxes, not yet classified corporate vs private", "INDT": "Indirect taxes",
    "PROPPT": "Property taxes, private", "PROPCP": "Property taxes, corporate",
    "PROPNYC": "Property taxes, not yet classified", "NYCTX": "Not yet classified taxes",
    "OTHTX": "Other taxes", "PENS": "Pensions", "FIRSUB": "Firm subsidies",
    "FCPO": "Family and children policies", "RD": "Research & development",
    "TCDPT": "Tax credits and deductions, private", "TCDCP": "Tax credits and deductions, corporate",
    "TCDNYC": "Tax credits and deductions, not yet classified", "TCDIND": "Tax credits and deductions, indirect",
    "UNEM": "Unemployment", "HLT": "Health", "OTHSS": "Other social security", "EDU": "Education",
    "OTSUB": "Other subsidies",
}
TAX_CODES = {"CDT", "INDT", "NYCPC", "OTHTX", "PIDT", "PROPCP", "PROPNYC", "TCDCP", "TCDNYC", "TCDPT",
             "TCDIND", "NYCTX", "PROPPT"}
MOTIVE_LABELS = {1: "Fiscal consolidation", 2: "Economic expansion", 3: "Redistribution",
                 4: "Public investment", 5: "Administrative / regulatory", 6: "Foreign policy", 7: "Other"}
TIMING_LABELS = {1: "Cyclical", 2: "Structural", 3: "Neither", 4: "Non-economic shock", 9: "Unclear"}
COUNTRY_NAMES = {"AUT": "Austria", "BEL": "Belgium", "DEU": "Germany", "DNK": "Denmark", "ESP": "Spain",
                 "FIN": "Finland", "FRA": "France", "HEL": "Greece", "IRL": "Ireland", "ITA": "Italy",
                 "NLD": "Netherlands", "PRT": "Portugal"}
WELFARE_REGIME = {"AUT": "Continental", "BEL": "Continental", "DEU": "Continental", "FRA": "Continental",
                  "NLD": "Continental", "DNK": "Nordic", "FIN": "Nordic", "ESP": "Southern", "HEL": "Southern",
                  "ITA": "Southern", "PRT": "Southern", "IRL": "Liberal"}
