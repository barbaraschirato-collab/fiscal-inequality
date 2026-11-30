"""
config.py
─────────────────────────────────────────────────────────────────────────────
Single source of truth for all configuration, constants, and taxonomies.

To update models, paths, or the motivation taxonomy:  edit ONLY this file.
To add a new country: add entries to the four country-keyed dicts at the
  bottom of this file (LEGAL_PATTERNS_BY_COUNTRY, REGIONAL_MAPPINGS,
  COUNTRY_TERMINOLOGY, COUNTRY_THRESHOLD_PHRASES, COUNTRY_INCOME_INDICATORS,
  COUNTRY_DOC_EXAMPLES).  Everything else is automatic.
─────────────────────────────────────────────────────────────────────────────
"""

from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  (override via environment variable FISCAL_BASE_DIR if needed)
# ─────────────────────────────────────────────────────────────────────────────
import os

BASE = Path(
    os.environ.get(
        "FISCAL_BASE_DIR",
        # default: the folder that contains this file
        str(Path(__file__).resolve().parent),
    )
)

AFG_INPUT_DIR = BASE / "Excel Input AFG"
SOURCES_DIR   = BASE / "Sources"
MICRODATA_DIR = BASE / "Microdata"
EXAMPLE_DIR   = BASE / "Excel Example"
OUTPUT_DIR    = BASE / "Excel Output"
SEED_DIR      = EXAMPLE_DIR            # seed files live alongside the example workbooks

AFG_FILENAME  = "AppendixTables_AFG.xlsx"
AFG_SHEET     = "Input"

# ─────────────────────────────────────────────────────────────────────────────
# MODELS  ← update here when Anthropic releases new versions
# ─────────────────────────────────────────────────────────────────────────────
MODEL_MAIN    = "claude-sonnet-4-6"          # document extraction
MODEL_MAPPING = "claude-sonnet-4-6"          # Eurostat variable mapping (survey rules)

# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
CHUNK_RADIUS        = 4500    # chars for initial keyword window
SOURCE_CACHE_LIMIT  = 40_000  # chars of source text sent to cached prefix
CHECKPOINT_EVERY    = 5       # save checkpoint every N measures
API_SLEEP_SECONDS   = 0.8     # polite pause between API calls

# ─────────────────────────────────────────────────────────────────────────────
# MOTIVATION TAXONOMY  (single definition — injected into prompts by extraction.py)
# ─────────────────────────────────────────────────────────────────────────────
MOTIVATION_TAXONOMY: dict[int, tuple[str, str]] = {
    1: ("Fiscal consolidation",      "reduce deficit/debt (revenue increases, spending cuts)"),
    2: ("Economic expansion",        "boost growth/employment (tax cuts, incentives, stimulus)"),
    3: ("Redistribution",            "help poor/vulnerable, reduce inequality"),
    4: ("Public investment",         "infrastructure/human capital (education, health, R&D)"),
    5: ("Administrative/Regulatory", "efficiency, governance, simplification"),
    6: ("Foreign policy",            "international commitments, peacekeeping"),
    7: ("Other",                     "miscellaneous, unclassifiable, one-off events"),
}

# Human-readable string injected into prompts
MOTIVATION_CATEGORIES_TEXT: str = "\n".join(
    f"{k}. {label}  — {desc}"
    for k, (label, desc) in MOTIVATION_TAXONOMY.items()
) + "\nReturn ONLY the integer 1-7 based on the STATED motivation."

# Default motivation when category/subcategory is known but text is absent
CATEGORY_DEFAULTS: dict[str, tuple[str, int]] = {
    "Government consumption": ("Government spending / Public services", 1),
    "Government investment":  ("Public investment / Infrastructure",    4),
    "Transfers":              ("Social support / Welfare spending",      3),
    "Direct taxes":           ("Tax revenue / Direct taxation",         1),
    "Indirect taxes":         ("Tax revenue / Indirect taxation",       1),
    "Income taxes":           ("Tax revenue / Income taxation",         1),
    "Corporate taxes":        ("Tax revenue / Corporate taxation",      1),
    "VAT":                    ("Tax revenue / Value added tax",         1),
}

# ─────────────────────────────────────────────────────────────────────────────
# AFG COLUMN NAMES  (letters A–M → descriptive names)
# ─────────────────────────────────────────────────────────────────────────────
AFG_COLUMN_NAMES: dict[str, str] = {
    "A": "Country",    "B": "Year",      "C": "Category",   "D": "Components",
    "E": "Measure",    "F": "Type",      "G": "Impact t",   "H": "Impact t+1",
    "I": "Impact t+2", "J": "Impact t+3","K": "Impact t+4", "L": "Impact t+5",
    "M": "Source",
}

# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT COLUMN GROUPS  (order preserved in Excel)
# ─────────────────────────────────────────────────────────────────────────────
TARGET_POPULATION_COLS = [
    "target_population_found", "target_population_summary_en",
    "target_age_min", "target_age_max",
    "target_income_min", "target_income_max", "target_income_type",
    "target_employment_status", "target_household_type",
    "target_sector", "target_geographic", "target_other_criteria",
    "target_income_inferred",
]
EUROSTAT_MAPPING_COLS = [
    "eurostat_mapping_found", "primary_survey",
    "eurostat_variables", "secondary_surveys", "filter_conditions_combined",
]
from motivation_v2 import MOTIVATION_V2_COLS   # secondary, timing, trigger, flags
MOTIVATION_COLS = (["motivation_specific", "motivation_category"]
                   + MOTIVATION_V2_COLS + ["motivation_v2_version"])
SOURCE_REFERENCE_COLS = [
    "source_document_found", "source_document_name",
    "source_page_reference", "source_excerpt_original", "source_law_identifier",
]
EXTRACTION_DIAGNOSTIC_COLS = [
    "evidence_tier",                      # A / B / C, all measures
    "targeting_score", "targeting_grade", # targeted measures only; None if universal
    "confidence_score", "confidence_grade", "confidence_signals",  # legacy composite
    "extraction_confidence_raw", "extraction_notes",
]

# ─────────────────────────────────────────────────────────────────────────────
# LEGAL REFERENCE PATTERNS  (keyed by country ISO-3)
# Add new countries here; chunking.py picks the right one automatically.
# ─────────────────────────────────────────────────────────────────────────────
LEGAL_PATTERNS_BY_COUNTRY: dict[str, dict[str, str]] = {
    "ITA": {
        "decreto_legge":       r"[Dd](?:ecreto\s*)?[Ll](?:egge|\.)\s*(?:n\.|n°|n)?\s*(\d+)\s*/\s*(\d{4})",
        "decreto_legislativo": r"[Dd](?:ecreto\s*)?[Ll](?:egislativo|gs\.?)\s*(?:n\.|n°|n)?\s*(\d+)\s*/\s*(\d{4})",
        "legge":               r"[Ll](?:egge|\.)\s*(?:n\.|n°|n)?\s*(\d+)\s*/\s*(\d{4})",
        "articolo":            r"[Aa]rt(?:icolo|\.)?\s*(\d+(?:[-,]\w+)?)",
    },
    "FRA": {
        # Loi n° 2014-1654, Loi de finances 2014-1654
        "loi":        r"[Ll]oi\s+(?:de\s+\w+\s+)?n[°o]?\s*(\d{4})-(\d+)",
        # Ordonnance n° 2014-123
        "ordonnance": r"[Oo]rdonnance\s+n[°o]?\s*(\d{4})-(\d+)",
        # Décret n° 2014-123 or Décret-loi n° 2014-123
        "decret":     r"[Dd]écret(?:-loi)?\s+n[°o]?\s*(\d{4})-(\d+)",
        # Article 12, Article 12 bis, Article 12 ter
        "article":    r"[Aa]rticle\s+(\d+(?:\s+(?:bis|ter|quater|quinquies))?)",
    },
    "ESP": {
        # Real Decreto-ley 3/2012, RDL 3/2012
        "real_decreto_ley": r"[Rr]eal\s+[Dd]ecreto[-\s][Ll]ey\s+(\d+)/(\d{4})|RDL\s+(\d+)/(\d{4})",
        # Real Decreto 1483/2012, RD 1483/2012
        "real_decreto":     r"[Rr]eal\s+[Dd]ecreto\s+(\d+)/(\d{4})|(?<![Ll]ey\s)RD\s+(\d+)/(\d{4})",
        # Ley 27/2014, Ley Orgánica 2/2014, Ley de Presupuestos ...
        "ley":              r"[Ll]ey\s+(?:[Oo]rg[áa]nica\s+)?(\d+)/(\d{4})",
        # Artículo 14, artículo 14 bis, art. 14
        "articulo":         r"[Aa]rt[íi]culo\s+(\d+(?:\s+(?:bis|ter))?)|[Aa]rt\.\s*(\d+)",
        # Disposición adicional primera / segunda / décima ...
        "disposicion":      r"[Dd]isposici[oó]n\s+(?:adicional|transitoria|final|derogatoria)"
                            r"\s+(\w+(?:\s+\w+)?)",
    },
    "DEU": {
        # BGBl. I S. 1234 or BGBl. I Nr. 61, S. 2222  (Bundesgesetzblatt citation)
        "bgbl":       r"BGBl\.\s*I(?:\s+Nr\.\s*\d+,)?\s*S\.\s*(\d+)",
        # § 32a EStG Abs. 1  or  § 3 Nr. 12
        "paragraph":  r"§\s*(\d+[a-z]?)(?:\s+Abs\.\s*(\d+))?(?:\s+([A-Z]\w{2,5}))?",
        # Gesetz vom 17. Dezember 2014 (short date reference)
        "gesetz_date": r"[Gg]esetz\s+vom\s+(\d{1,2}\.\s*\w+\s*\d{4})",
        # Art. 106 GG  or  Artikel 106 Grundgesetz
        "artikel":    r"[Aa]rt(?:ikel)?\.?\s*(\d+[a-z]?)(?:\s+(?:Abs\.\s*\d+\s+)?(?:GG|EStG|KStG|UStG|SGB|BGB|HGB|AO))?",
        # Bundestag Drucksache reference: BT-Drs. 15/1234 or BT-Drucksache 15/1234
        "bt_drs":     r"BT-?[Dd]rs(?:ucksache)?\.?\s*(\d+)/(\d+)",
    },
    "IRL": {
        # Finance Act 2021, Section 12  /  Finance Act 2021 s.12  /  FA 2021 s.12
        "finance_act":    r"[Ff]inance\s+[Aa]ct\s+(\d{4})(?:,?\s+[Ss](?:ection|\.)?\s*(\d+\w*))?",
        # s. 472BB TCA 1997  /  section 472BB of the TCA  /  Section 12 TCA
        "tca_section":    r"[Ss](?:ection|\.)?\s*(\d+\w*)\s+(?:of\s+(?:the\s+)?)?TCA(?:\s+(?:1997|1991))?",
        # Social Welfare Act 2021 / Social Welfare (Miscellaneous Provisions) Act
        "sw_act":         r"[Ss]ocial\s+[Ww]elfare(?:\s+\([^)]+\))?\s+[Aa]ct\s+(\d{4})",
        # S.I. No. 123 of 2021  /  SI 123/2021
        "si":             r"S\.?I\.?\s+[Nn]o\.?\s*(\d+)\s+of\s+(\d{4})|SI\s+(\d+)/(\d{4})",
        # Health Act 2021 / Health (Miscellaneous Provisions) Act
        "health_act":     r"[Hh]ealth(?:\s+\([^)]+\))?\s+[Aa]ct\s+(\d{4})",
    },
    "PRT": {
        # Decreto-Lei n.º 90/2014 or Decreto-Lei n.o 90/2014 (degree symbol or 'o' variant)
        # Year can be 2 or 4 digits (older laws like Decreto-Lei n.º 442-C/89 use 2-digit years)
        "decreto_lei":   r"[Dd]ecreto[-\s][Ll]ei\s+n\.?[ºo°]?\s*(\d+(?:-[A-Z])?)\s*/\s*(\d{2,4})",
        # Lei n.º 7-A/2016 (budget laws often have letter suffix e.g. 7-A)
        "lei":           r"(?<!Decreto-)[Ll]ei\s+n\.?[ºo°]?\s*(\d+(?:-[A-Z])?)\s*/\s*(\d{2,4})",
        # Lei Orgânica n.º 2/2014
        "lei_organica":  r"[Ll]ei\s+[Oo]rg[âa]nica\s+n\.?[ºo°]?\s*(\d+)\s*/\s*(\d{2,4})",
        # Portaria n.º 123/2014 (ministerial order — common for thresholds/rates)
        "portaria":      r"[Pp]ortaria\s+n\.?[ºo°]?\s*(\d+(?:-[A-Z])?)\s*/\s*(\d{2,4})",
        # Artigo 54.º or Artigo 54.o or Art. 54.º
        "artigo":        r"[Aa]rt(?:igo|\.)?\s*(\d+)\.?[ºo°]",
    },
    "NLD": {
        # artikel 8.11 van de Wet inkomstenbelasting 2001 / art. 8.11 Wet IB 2001
        # Dutch articles use dotted numbering (8.11), sometimes with letters (8.11a)
        "artikel":         r"[Aa]rt(?:ikel|\.)?\s*(\d+(?:\.\d+[a-z]?)?)(?:\s+(?:van\s+(?:de\s+)?)?(?:Wet\s+)?([A-Z][\w\s]+?)(?=\s+(?:\d|en|van|van\s+de|,|\.)))?",
        # Wet inkomstenbelasting 2001 / Wet IB 2001 / Wet vpb 1969 / Wet LB 1964
        "wet_naam":        r"(?:Wet|wet)\s+((?:inkomstenbelasting|loonbelasting|vennootschapsbelasting|omzetbelasting)\s+\d{4}|IB\s+\d{4}|LB\s+\d{4}|[Vv]pb\s+\d{4}|OB\s+\d{4})",
        # Staatsblad / Stb. 2014, 123
        "staatsblad":      r"[Ss]tb\.\s*(\d{4}),?\s*(\d+)",
        # Tweede Kamer stuk: TK YYYY–YYYY, NNNNN, nr. N
        "kamerstuk":       r"(?:Tweede\s+Kamer|TK)(?:,\s+)?vergaderjaar\s+(\d{4}[–\-]\d{4}),\s*(\d+),\s*nr\.\s*(\d+)",
        # Algemene Maatregel van Bestuur / AMvB
        "amvb":            r"[Aa]lgemene\s+[Mm]aatregel\s+van\s+[Bb]estuur|AMvB",
    },
    "BEL": {
        # Belgian documents are bilingual FR/NL side by side — patterns cover both.
        # loi du 5 septembre 2001 / wet van 5 september 2001
        "loi_wet":       r"(?:[Ll]oi|[Ww]et)\s+(?:du|van)\s+(\d{1,2}\s+\w+\s+\d{4})",
        # arrêté royal du 9 septembre 2008 / koninklijk besluit van 9 september 2008
        "ar_kb":         r"(?:[Aa]rrêté\s+royal|[Kk]oninklijk\s+besluit)\s+(?:du|van)\s+(\d{1,2}\s+\w+\s+\d{4})",
        # (MB 15 septembre 2008) / (BS 15 september 2008) — Moniteur Belge / Belgisch Staatsblad
        "mb_bs":         r"\((?:MB|BS)\s+(\d{1,2}\s+\w+\s+\d{4})",
        # article 51, CIR 92 / artikel 51 WIB 92 (Code des impôts sur les revenus 1992)
        "article_code":  r"[Aa]rt(?:icle|ikel)?\.?\s*(\d+\w*)\s*,?\s*(?:du\s+)?(CIR\s*92|WIB\s*92|Code\s+de[s]?\s+[Ii]mp[oô]ts|Wetboek\s+van\s+de\s+inkomstenbelastingen)?",
        # DOC 52 2221/001 — Belgian parliamentary document reference
        "doc_parl":      r"DOC\s+(\d+)\s+(\d+)/(\d+)",
    },
    "AUT": {
        # BGBl. I Nr. 62/2012 (laws, post-1997 3-part system) or BGBl. Nr. 62/2012 (pre-1997)
        # Part I = Bundesgesetze, Part II = Verordnungen (regulations), Part III = Staatsverträge (treaties)
        "bgbl":          r"BGBl\.\s*(I{1,3})?\s*Nr\.?\s*(\d+)\s*/\s*(\d{4})",
        # § 82 BHG 2013 / § 3 Abs. 5 KMU-Förderungsgesetz — paragraph + law abbreviation
        "paragraph":     r"§\s*(\d+[a-z]?)(?:\s+Abs\.\s*(\d+))?\s+([A-ZÄÖÜ]\w{2,30}(?:gesetz|GG|EStG|KStG|UStG|BHG|ASVG|FLAG)\w*)",
        # Artikel 11 ÖStP — article of a pact/agreement
        "artikel":       r"Art(?:ikel)?\.?\s*(\d+)\s+(ÖStP|[A-ZÄÖÜ]\w{2,20})",
        # Named-law short forms: EStG, KStG, UStG, ASVG, FLAG, BHG (with year)
        "gesetz_kurz":   r"\b(EStG|KStG|UStG|ASVG|FLAG|BHG|BaSAG)\s*(\d{4})?\b",
    },
    "FIN": {
        # Distinctive Finnish format: law name immediately followed by (NNNN/YYYY)
        # e.g. "työttömyysturvalain (1290/2002)", "annetussa laissa (555/1998)"
        "laki_numero":   r"[Ll]a(?:i(?:n|ssa|ssa)|ki)\s*\((\d+)/(\d{4})\)",
        # Generic fallback: any (NNNN/YYYY) pattern not already caught by laki_numero
        "numero_vuosi":  r"\((\d{3,5})/(\d{4})\)",
        # momentti reference: 32.40.63 (chapter.section.item budget line)
        "momentti":      r"\b(\d{2})\.(\d{2})\.(\d{2})\b",
        # § N — paragraph reference (less common than law number citation in Finnish docs)
        "pykala":        r"(\d+)\s*§",
    },
    "HEL": {
        # ν. 3979/2011 or ν.3979/2011 (Νόμος = Law; space after ν. is optional)
        # Greek script: ν (nu) is the abbreviation, distinct from Latin 'v'.
        "nomos":         r"[Νν]\.\s*(\d+)\s*/\s*(\d{4})",
        # πδ 113/2010 or Π.Δ. 113/2010 (Προεδρικό Διάταγμα = Presidential Decree)
        "proedriko":     r"[Ππ]\.?\s*[Δδ]\.?\s*(\d+)\s*/\s*(\d{4})",
        # ΦΕΚ 194/Α or ΦΕΚ Β 1454/17.06.11 (Φύλλο Εφημερίδας της Κυβερνήσεως —
        # Government Gazette; Α/Β/Γ/Δ = issue series letter)
        "fek":           r"ΦΕΚ\s*([ΑΒΓΔ]?)\s*(\d+)(?:/(\d{4}))?",
        # άρθρο N or άρθρα N-M (article/articles)
        "arthro":        r"[άΆ]ρθρ(?:ο|α)\s*(\d+[Α-Ωα-ω]?(?:-\d+[Α-Ωα-ω]?)?)",
        # παρ. N (παράγραφος = paragraph)
        "paragrafos":    r"παρ\.?\s*(\d+[α-ω]?)",
    },
    "DNK": {
        # Lov nr. 477 af 24. juni 1992 (Law no. NNN of DD month YYYY)
        "lov_nr":        r"[Ll]ov\s+nr\.?\s*(\d+)\s+af\s+(\d{1,2}\.\s*\w+\s*\d{4})",
        # Bekendtgørelse nr. 123 af 5. januar 2020 (Executive Order/Statutory Instrument)
        "bekendtgorelse": r"[Bb]ekendtg[øo]relse\s+nr\.?\s*(\d+)\s+af\s+(\d{1,2}\.\s*\w+\s*\d{4})",
        # Personskattelovens § 20  (law name BEFORE §, in genitive "-lovens" form —
        # this is the dominant Danish word order, confirmed from source documents)
        # Also handles the less common "§ 20 i personskatteloven" (law name after)
        "paragraf_lov":  r"(?:(\w+lovens)\s+§\s*(\d+[a-z]?)(?:,?\s*stk\.\s*(\d+))?"
                        r"|§\s*(\d+[a-z]?)(?:,?\s*stk\.\s*(\d+))?\s*i\s+(\w+loven))",
        # Lovforslag nr. L 1 (Bill number — precursor to enacted law)
        "lovforslag":    r"[Ll]ovforslag\s+nr\.?\s*L\s*(\d+)",
        # FT [YYYY-YY], Tillæg A/B/C, s. NNN (Folketingstidende citation, less common)
        "folketingstid": r"FT\s*(\d{4}[-–]\d{2}),?\s*Till[æa]g\s*([A-C]),?\s*s\.\s*(\d+)",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# REGIONAL (NUTS-2) MAPPINGS  (keyed by country ISO-3)
# ─────────────────────────────────────────────────────────────────────────────
REGIONAL_MAPPINGS: dict[str, dict[str, str]] = {
    "ITA": {
        "piemonte": "ITC1",       "piedmont": "ITC1",
        "valle d'aosta": "ITC2",  "aosta valley": "ITC2",
        "liguria": "ITC3",
        "lombardia": "ITC4",      "lombardy": "ITC4",
        "milano": "ITC4",         "milan": "ITC4",
        "bolzano": "ITH1",        "south tyrol": "ITH1",
        "trento": "ITH2",         "trentino": "ITH2",
        "veneto": "ITH3",         "venezia": "ITH3",
        "friuli venezia giulia": "ITH4",
        "emilia romagna": "ITH5", "emilia-romagna": "ITH5",
        "toscana": "ITI1",        "tuscany": "ITI1",
        "umbria": "ITI2",         "marche": "ITI3",
        "lazio": "ITI4",          "roma": "ITI4",
        "abruzzo": "ITF1",        "molise": "ITF2",
        "campania": "ITF3",       "napoli": "ITF3",
        "puglia": "ITF4",         "apulia": "ITF4",
        "basilicata": "ITF5",     "calabria": "ITF6",
        "sicilia": "ITG1",        "sicily": "ITG1",
        "sardegna": "ITG2",       "sardinia": "ITG2",
    },
    "FRA": {
        # Metropolitan France NUTS-2 (2016 reform boundaries)
        "île-de-france":                    "FR10",
        "ile-de-france":                    "FR10",
        "paris":                            "FR10",
        "centre-val de loire":              "FRB0",
        "bourgogne-franche-comté":          "FRC1",
        "bourgogne":                        "FRC1",
        "franche-comté":                    "FRC2",
        "normandie":                        "FRD1",
        "haute-normandie":                  "FRD1",
        "basse-normandie":                  "FRD2",
        "hauts-de-france":                  "FRE1",
        "nord-pas-de-calais":               "FRE1",
        "picardie":                         "FRE2",
        "grand est":                        "FRF1",
        "alsace":                           "FRF1",
        "champagne-ardenne":                "FRF2",
        "lorraine":                         "FRF3",
        "pays de la loire":                 "FRG0",
        "nantes":                           "FRG0",
        "bretagne":                         "FRH0",
        "nouvelle-aquitaine":               "FRI1",
        "aquitaine":                        "FRI1",
        "bordeaux":                         "FRI1",
        "limousin":                         "FRI2",
        "poitou-charentes":                 "FRI3",
        "occitanie":                        "FRJ1",
        "languedoc-roussillon":             "FRJ1",
        "toulouse":                         "FRJ1",
        "midi-pyrénées":                    "FRJ2",
        "auvergne-rhône-alpes":             "FRK1",
        "auvergne-rhone-alpes":             "FRK1",
        "lyon":                             "FRK1",
        "rhône-alpes":                      "FRK1",
        "auvergne":                         "FRK2",
        "provence-alpes-côte d'azur":       "FRL0",
        "paca":                             "FRL0",
        "marseille":                        "FRL0",
        "corse":                            "FRM0",
        # Overseas territories
        "guadeloupe":                       "FRY1",
        "martinique":                       "FRY2",
        "guyane":                           "FRY3",
        "la réunion":                       "FRY4",
        "mayotte":                          "FRY5",
    },
    "ESP": {
        # ── Mainland Spain NUTS-2 ─────────────────────────────────────────────
        "galicia":                          "ES11",
        "principado de asturias":           "ES12",
        "asturias":                         "ES12",
        "cantabria":                        "ES13",
        "país vasco":                       "ES21",
        "pais vasco":                       "ES21",
        "basque country":                   "ES21",
        "euskadi":                          "ES21",
        "comunidad foral de navarra":       "ES22",
        "navarra":                          "ES22",
        "la rioja":                         "ES23",
        "rioja":                            "ES23",
        "aragón":                           "ES24",
        "aragon":                           "ES24",
        "comunidad de madrid":              "ES30",
        "madrid":                           "ES30",
        "castilla y león":                  "ES41",
        "castilla y leon":                  "ES41",
        "castilla-y-leon":                  "ES41",
        "castilla-la mancha":               "ES42",
        "castilla la mancha":               "ES42",
        "extremadura":                      "ES43",
        "cataluña":                         "ES51",
        "cataluna":                         "ES51",
        "catalonia":                        "ES51",
        "barcelona":                        "ES51",
        "comunidad valenciana":             "ES52",
        "valencia":                         "ES52",
        "país valenciano":                  "ES52",
        "islas baleares":                   "ES53",
        "baleares":                         "ES53",
        "balearic islands":                 "ES53",
        "andalucía":                        "ES61",
        "andalucia":                        "ES61",
        "andalusia":                        "ES61",
        "sevilla":                          "ES61",
        "región de murcia":                 "ES62",
        "murcia":                           "ES62",
        "ciudad autónoma de ceuta":         "ES63",
        "ceuta":                            "ES63",
        "ciudad autónoma de melilla":       "ES64",
        "melilla":                          "ES64",
        "canarias":                         "ES70",
        "islas canarias":                   "ES70",
        "canary islands":                   "ES70",
    },
    "DEU": {
        # ── German Bundesländer (NUTS-1 = NUTS-2 for DE) ───────────────────────
        "baden-württemberg":                "DE1",
        "baden-wuerttemberg":               "DE1",
        "stuttgart":                        "DE11",
        "karlsruhe":                        "DE12",
        "freiburg":                         "DE13",
        "tübingen":                         "DE14",
        "oberbayern":                       "DE21",
        "münchen":                          "DE21",
        "munich":                           "DE21",
        "niederbayern":                     "DE22",
        "oberpfalz":                        "DE23",
        "oberfranken":                      "DE24",
        "mittelfranken":                    "DE25",
        "nürnberg":                         "DE25",
        "unterfranken":                     "DE26",
        "würzburg":                         "DE26",
        "schwaben":                         "DE27",
        "augsburg":                         "DE27",
        "bayern":                           "DE2",
        "bavaria":                          "DE2",
        "berlin":                           "DE3",
        "brandenburg":                      "DE4",
        "bremen":                           "DE5",
        "hamburg":                          "DE6",
        "hessen":                           "DE7",
        "hesse":                            "DE7",
        "frankfurt":                        "DE71",
        "darmstadt":                        "DE71",
        "gießen":                           "DE72",
        "kassel":                           "DE73",
        "mecklenburg-vorpommern":           "DE8",
        "mecklenburg-western pomerania":    "DE8",
        "niedersachsen":                    "DE9",
        "lower saxony":                     "DE9",
        "hannover":                         "DE92",
        "braunschweig":                     "DE91",
        "nordrhein-westfalen":              "DEA",
        "north rhine-westphalia":           "DEA",
        "nrw":                              "DEA",
        "köln":                             "DEA2",
        "cologne":                          "DEA2",
        "düsseldorf":                       "DEA1",
        "dortmund":                         "DEA5",
        "rheinland-pfalz":                  "DEB",
        "rhineland-palatinate":             "DEB",
        "saarland":                         "DEC",
        "sachsen":                          "DED",
        "saxony":                           "DED",
        "sachsen-anhalt":                   "DEE",
        "saxony-anhalt":                    "DEE",
        "schleswig-holstein":               "DEF",
        "thüringen":                        "DEG",
        "thuringia":                        "DEG",
        "neue länder":                      "DE4",  # generic East Germany reference
        "neue bundesländer":                "DE4",
        "ostdeutschland":                   "DE4",
        "east germany":                     "DE4",
        "westdeutschland":                  "DE1",
        "west germany":                     "DE1",
    },
    "IRL": {
        # ── NUTS-2 regions (post-2016 boundaries) ──────────────────────────────
        # IE04 = Northern and Western
        "northern and western":             "IE04",
        "connacht":                         "IE04",
        "connaught":                        "IE04",
        "galway":                           "IE04",
        "mayo":                             "IE04",
        "roscommon":                        "IE04",
        "sligo":                            "IE04",
        "leitrim":                          "IE04",
        "donegal":                          "IE04",
        "monaghan":                         "IE04",
        "cavan":                            "IE04",
        # IE05 = Southern
        "southern":                         "IE05",
        "munster":                          "IE05",
        "cork":                             "IE05",
        "kerry":                            "IE05",
        "limerick":                         "IE05",
        "tipperary":                        "IE05",
        "waterford":                        "IE05",
        "clare":                            "IE05",
        "wexford":                          "IE05",
        "kilkenny":                         "IE05",
        "carlow":                           "IE05",
        # IE06 = Eastern and Midland
        "eastern and midland":              "IE06",
        "dublin":                           "IE061",
        "wicklow":                          "IE06",
        "kildare":                          "IE06",
        "meath":                            "IE06",
        "louth":                            "IE06",
        "westmeath":                        "IE06",
        "offaly":                           "IE06",
        "laois":                            "IE06",
        "longford":                         "IE06",
        # ── Pre-2016 NUTS-2 names (BMW / S&E) ─────────────────────────────────
        "border midland and western":       "IE01",
        "bmw":                              "IE01",
        "southern and eastern":             "IE02",
        # ── Cities ──────────────────────────────────────────────────────────────
        "dublin city":                      "IE061",
        "county dublin":                    "IE061",
        "cork city":                        "IE05",
        "galway city":                      "IE04",
        "limerick city":                    "IE05",
        "waterford city":                   "IE05",
    },
    "PRT": {
        # ── NUTS-2 regions of Portugal ────────────────────────────────────────
        "norte":                            "PT11",
        "porto":                            "PT11",
        "braga":                            "PT11",
        "centro":                           "PT16",
        "coimbra":                          "PT16",
        "aveiro":                           "PT16",
        "área metropolitana de lisboa":     "PT17",
        "area metropolitana de lisboa":     "PT17",
        "lisboa":                           "PT17",
        "lisbon":                           "PT17",
        "alentejo":                         "PT18",
        "évora":                            "PT18",
        "evora":                            "PT18",
        "algarve":                          "PT15",
        "faro":                             "PT15",
        "região autónoma dos açores":       "PT20",
        "regiao autonoma dos acores":       "PT20",
        "açores":                           "PT20",
        "acores":                           "PT20",
        "azores":                           "PT20",
        "região autónoma da madeira":       "PT30",
        "regiao autonoma da madeira":       "PT30",
        "madeira":                          "PT30",
        # ── Pre-2015 NUTS-2 (PT16/17/18 boundaries changed in 2015) ────────────
        "região de lisboa":                 "PT17",
    },
    "NLD": {
        # ── NUTS-2 provinces of the Netherlands ──────────────────────────────
        "groningen":                        "NL11",
        "friesland":                        "NL12",
        "fryslân":                          "NL12",
        "drenthe":                          "NL13",
        "overijssel":                       "NL21",
        "enschede":                         "NL21",
        "gelderland":                       "NL22",
        "arnhem":                           "NL22",
        "nijmegen":                         "NL22",
        "flevoland":                        "NL23",
        "almere":                           "NL23",
        "utrecht":                          "NL31",
        "noord-holland":                    "NL32",
        "amsterdam":                        "NL32",
        "haarlem":                          "NL32",
        "alkmaar":                          "NL32",
        "noord holland":                    "NL32",
        "zuid-holland":                     "NL33",
        "rotterdam":                        "NL33",
        "den haag":                         "NL33",
        "'s-gravenhage":                    "NL33",
        "the hague":                        "NL33",
        "leiden":                           "NL33",
        "dordrecht":                        "NL33",
        "zuid holland":                     "NL33",
        "zeeland":                          "NL34",
        "middelburg":                       "NL34",
        "noord-brabant":                    "NL41",
        "brabant":                          "NL41",
        "eindhoven":                        "NL41",
        "tilburg":                          "NL41",
        "'s-hertogenbosch":                 "NL41",
        "breda":                            "NL41",
        "limburg":                          "NL42",
        "maastricht":                       "NL42",
        "venlo":                            "NL42",
        # ── Caribisch Nederland ───────────────────────────────────────────────
        "caribisch nederland":              "NL",
        "bonaire":                          "NL",
        "sint eustatius":                   "NL",
        "saba":                             "NL",
    },
    "BEL": {
        # ── NUTS-1 Regions (3 Regions — bilingual names) ────────────────────────
        "vlaams gewest":                    "BE2",
        "vlaanderen":                       "BE2",
        "région flamande":                  "BE2",
        "flanders":                         "BE2",
        "région wallonne":                  "BE3",
        "wallonie":                         "BE3",
        "waals gewest":                     "BE3",
        "wallonia":                         "BE3",
        "brussels hoofdstedelijk gewest":   "BE10",
        "région de bruxelles-capitale":     "BE10",
        "bruxelles":                        "BE10",
        "brussel":                          "BE10",
        "brussels":                         "BE10",
        # ── NUTS-2 Provinces (bilingual) ─────────────────────────────────────────
        "antwerpen":                        "BE21",
        "anvers":                           "BE21",
        "vlaams-brabant":                   "BE24",
        "brabant flamand":                  "BE24",
        "west-vlaanderen":                  "BE25",
        "flandre occidentale":              "BE25",
        "oost-vlaanderen":                  "BE23",
        "flandre orientale":                "BE23",
        "limburg":                          "BE22",
        "limbourg":                         "BE22",
        "brabant wallon":                   "BE31",
        "waals-brabant":                    "BE31",
        "hainaut":                          "BE32",
        "henegouwen":                       "BE32",
        "liège":                            "BE33",
        "luik":                             "BE33",
        "luxembourg":                       "BE34",
        "namur":                            "BE35",
        "namen":                            "BE35",
        # ── Communities (institutional, not geographic) ──────────────────────────
        "communauté flamande":              "BE2",
        "vlaamse gemeenschap":              "BE2",
        "communauté française":             "BE3",
        "franse gemeenschap":               "BE3",
        "fédération wallonie-bruxelles":    "BE3",
        "deutschsprachige gemeinschaft":    "BE3",
        "communauté germanophone":          "BE3",
        "duitstalige gemeenschap":          "BE3",
    },
    "AUT": {
        # ── NUTS-2 Bundesländer ───────────────────────────────────────────────
        "burgenland":                       "AT11",
        "niederösterreich":                 "AT12",
        "niederoesterreich":                "AT12",
        "lower austria":                    "AT12",
        "wien":                             "AT13",
        "vienna":                           "AT13",
        "kärnten":                          "AT21",
        "kaernten":                         "AT21",
        "carinthia":                        "AT21",
        "steiermark":                       "AT22",
        "styria":                           "AT22",
        "graz":                             "AT22",
        "oberösterreich":                   "AT31",
        "oberoesterreich":                  "AT31",
        "upper austria":                    "AT31",
        "linz":                             "AT31",
        "salzburg":                         "AT32",
        "tirol":                            "AT33",
        "tyrol":                            "AT33",
        "innsbruck":                        "AT33",
        "vorarlberg":                       "AT34",
        "bregenz":                          "AT34",
    },
    "FIN": {
        # ── NUTS-2 regions (suuralueet) ───────────────────────────────────────
        "helsinki-uusimaa":                 "FI1B",
        "uusimaa":                          "FI1B",
        "helsinki":                         "FI1B",
        "etelä-suomi":                      "FI19",
        "etela-suomi":                      "FI19",
        "southern finland":                 "FI19",
        "turku":                            "FI19",
        "tampere":                          "FI19",
        "länsi-suomi":                      "FI19",
        "lansi-suomi":                      "FI19",
        "western finland":                  "FI19",
        "pohjois- ja itä-suomi":            "FI1D",
        "pohjois ja ita suomi":             "FI1D",
        "northern and eastern finland":     "FI1D",
        "oulu":                             "FI1D",
        "lappi":                            "FI1D",
        "lapland":                          "FI1D",
        "ahvenanmaa":                       "FI20",
        "åland":                            "FI20",
        "aland":                            "FI20",
    },
    "HEL": {
        # ── NUTS-2 regions of Greece (Greek + Latin transliteration) ────────────
        "ανατολική μακεδονία και θράκη":    "EL51",
        "anatoliki makedonia kai thraki":   "EL51",
        "eastern macedonia and thrace":     "EL51",
        "κεντρική μακεδονία":                "EL52",
        "kentriki makedonia":               "EL52",
        "central macedonia":                "EL52",
        "θεσσαλονίκη":                       "EL52",
        "thessaloniki":                     "EL52",
        "δυτική μακεδονία":                  "EL53",
        "dytiki makedonia":                 "EL53",
        "western macedonia":                "EL53",
        "ήπειρος":                           "EL54",
        "epirus":                           "EL54",
        "θεσσαλία":                          "EL61",
        "thessaly":                         "EL61",
        "ιόνια νησιά":                       "EL62",
        "ionian islands":                   "EL62",
        "δυτική ελλάδα":                     "EL63",
        "western greece":                   "EL63",
        "στερεά ελλάδα":                     "EL64",
        "central greece":                   "EL64",
        "πελοπόννησος":                      "EL65",
        "peloponnese":                      "EL65",
        "αττική":                            "EL30",
        "attica":                           "EL30",
        "αθήνα":                             "EL30",
        "athens":                           "EL30",
        "βόρειο αιγαίο":                     "EL41",
        "north aegean":                     "EL41",
        "νότιο αιγαίο":                      "EL42",
        "south aegean":                     "EL42",
        "κρήτη":                             "EL43",
        "crete":                            "EL43",
    },
    "DNK": {
        # ── NUTS-2 regions of Denmark ───────────────────────────────────────────
        "hovedstaden":                       "DK01",
        "region hovedstaden":                "DK01",
        "capital region":                    "DK01",
        "københavn":                         "DK01",
        "copenhagen":                        "DK01",
        "sjælland":                          "DK02",
        "region sjælland":                   "DK02",
        "zealand":                           "DK02",
        "syddanmark":                        "DK03",
        "region syddanmark":                 "DK03",
        "southern denmark":                  "DK03",
        "odense":                            "DK03",
        "midtjylland":                       "DK04",
        "region midtjylland":                "DK04",
        "central denmark":                   "DK04",
        "aarhus":                            "DK04",
        "århus":                             "DK04",
        "nordjylland":                       "DK05",
        "region nordjylland":                "DK05",
        "north denmark":                     "DK05",
        "aalborg":                           "DK05",
        # ── Autonomous territories (not part of NUTS classification proper) ────
        "grønland":                          "DK",
        "greenland":                         "DK",
        "færøerne":                          "DK",
        "faroe islands":                     "DK",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# PER-COUNTRY TERMINOLOGY GLOSSARIES
# Injected into the extraction prompt as {country_terminology}.
# Add an entry here when adding a new country.
# ─────────────────────────────────────────────────────────────────────────────
COUNTRY_TERMINOLOGY: dict[str, str] = {
    "ITA": (
        "Italian fiscal terminology:\n"
        "- IRPEF=income tax, IVA=VAT, IMU=property tax\n"
        "- pensioni=pensions, lavoratori dipendenti=employees, reddito=income\n"
        "- famiglie numerose=large families, autonomi=self-employed\n"
        "Legal references: L=Legge, DL=Decreto Legge, D.Lgs.=Decreto Legislativo, Art.=Articolo"
    ),
    "FRA": (
        "French fiscal terminology:\n"
        "- IR = impôt sur le revenu (personal income tax)\n"
        "- TVA = taxe sur la valeur ajoutée (VAT)\n"
        "- IS = impôt sur les sociétés (corporate tax)\n"
        "- CSG = contribution sociale généralisée (broad social levy on all income)\n"
        "- CRDS = contribution pour le remboursement de la dette sociale\n"
        "- cotisations sociales = social contributions / payroll taxes\n"
        "- retraites = pensions, salariés = employees, fonctionnaires = civil servants,\n"
        "  travailleurs indépendants / TNS = self-employed, ménages = households\n"
        "- revenu fiscal de référence (RFR) = fiscal reference income (used for means-testing)\n"
        "- quotient familial = family quotient (French per-capita income adjustment)\n"
        "- allocations familiales = family allowances, RSA = minimum income benefit,\n"
        "  APL/ALS/ALF = housing benefits, AAH = disability benefit\n"
        "- plafond = ceiling / cap, tranche = income bracket, barème = tax schedule\n"
        "- niches fiscales = tax expenditures / tax breaks\n"
        "Legal references:\n"
        "  Loi n° YYYY-NNN = Law (e.g. Loi n° 2014-1654 = Finance Act 2014)\n"
        "  Ordonnance n° YYYY-NNN = Ordinance\n"
        "  Décret n° YYYY-NNN = Decree (implementing regulation)\n"
        "  Article NNN = Article\n"
        "  PLF = Projet de Loi de Finances (draft budget law)\n"
        "  LFI = Loi de Finances Initiale (enacted budget law)\n"
        "  PLFSS = Projet de Loi de Financement de la Sécurité Sociale\n"
        "  LFSS = Loi de Financement de la Sécurité Sociale\n"
        "  RESF = Rapport Économique, Social et Financier (annex to PLF)"
    ),
    "ESP": (
        "Spanish fiscal terminology:\n"
        "- IRPF = Impuesto sobre la Renta de las Personas Físicas (personal income tax)\n"
        "- IVA = Impuesto sobre el Valor Añadido (VAT)\n"
        "- IS = Impuesto sobre Sociedades (corporate tax)\n"
        "- IRNR = Impuesto sobre la Renta de No Residentes (non-residents income tax)\n"
        "- IBI = Impuesto sobre Bienes Inmuebles (property/real estate tax)\n"
        "- IAE = Impuesto sobre Actividades Económicas (business activities tax)\n"
        "- cotizaciones sociales = social security contributions / payroll taxes\n"
        "- prestación por desempleo = unemployment benefit\n"
        "- pensión de jubilación = retirement pension / old-age pension\n"
        "- IMV = Ingreso Mínimo Vital (minimum vital income — introduced 2020)\n"
        "- SMI = Salario Mínimo Interprofesional (statutory minimum wage;\n"
        "  also used as a benefit eligibility reference unit)\n"
        "- IPREM = Indicador Público de Renta de Efectos Múltiples\n"
        "  (public income indicator; replaced SMI as means-testing reference from 2004)\n"
        "- base imponible = taxable base (gross)\n"
        "- base liquidable = adjusted taxable base (after personal allowances)\n"
        "- tipo impositivo / tipo de gravamen = tax rate\n"
        "- tramo = income bracket in the tax schedule (tarifa)\n"
        "- mínimo personal / mínimo familiar = personal/family allowance (tax-free minimum)\n"
        "- deducción = tax deduction / credit\n"
        "- rendimiento del trabajo = employment income / labour income\n"
        "- rendimiento de capital / actividades económicas = capital / business income\n"
        "- autónomo / trabajador por cuenta propia = self-employed\n"
        "- trabajador por cuenta ajena = employee\n"
        "- contribuyente = taxpayer\n"
        "- hogar = household, familia numerosa = large family (3+ dependent children)\n"
        "- minusvalía / discapacidad = disability\n"
        "- pensionista = pensioner\n"
        "- prestaciones sociales = social transfers / social benefits\n"
        "Legal references:\n"
        "  Real Decreto-ley (RDL) N/YYYY = emergency decree-law (most common for mid-year)\n"
        "  Real Decreto (RD) N/YYYY = regulatory decree (implementing regulation)\n"
        "  Ley N/YYYY = ordinary law enacted by parliament\n"
        "  Ley Orgánica N/YYYY = organic law (constitutional matters)\n"
        "  Artículo N (or Art. N) = article; also Disposición adicional/transitoria\n"
        "  PGE = Presupuestos Generales del Estado (annual budget law)\n"
        "  Ley de Medidas Fiscales = annual companion law to PGE with fiscal reforms\n"
        "  IEF = Informe Económico y Financiero (economic annex to PGE)\n"
        "  Programa de Estabilidad = Spain's annual Stability Programme to EU\n"
        "  AIReF = Independent fiscal authority (assessment reports from ~2014)\n"
        "  CCAA = Comunidades Autónomas (autonomous regions)\n"
        "  Note: Spain has a decentralised system — CCAA have own tax competences,\n"
        "  especially for IRPF (regional tranche) and IBI."
    ),
    "DEU": (
        "German fiscal terminology:\n"
        "- ESt / Einkommensteuer = personal income tax\n"
        "- LSt / Lohnsteuer = wage withholding tax (payroll deduction of income tax)\n"
        "- KSt / Körperschaftsteuer = corporate income tax\n"
        "- USt / Umsatzsteuer / MwSt / Mehrwertsteuer = VAT\n"
        "- Soli / Solidaritätszuschlag = solidarity surcharge (5.5% of income tax, "
        "  abolished for most taxpayers 2021)\n"
        "- GewSt / Gewerbesteuer = trade/business tax (shared with municipalities)\n"
        "- GrSt / Grundsteuer = property tax\n"
        "- ErbSt / Erbschaftsteuer = inheritance/estate tax\n"
        "- Energiesteuer / Mineralölsteuer = energy/mineral oil excise tax\n"
        "- Tabaksteuer = tobacco excise; Branntweinsteuer = spirits excise\n"
        "- Stromsteuer = electricity tax\n"
        "- Sozialversicherungsbeiträge = social insurance contributions (employer+employee)\n"
        "  - Rentenversicherung (RV) = statutory pension insurance\n"
        "  - Krankenversicherung (GKV/KV) = statutory health insurance\n"
        "  - Pflegeversicherung (PV) = long-term care insurance\n"
        "  - Arbeitslosenversicherung (ALV) = unemployment insurance\n"
        "- Beitragssatz = contribution rate (as % of gross wage)\n"
        "- Grundfreibetrag = basic income tax allowance (tax-free minimum, e.g. 8,354 € in 2014)\n"
        "- Kinderfreibetrag = child tax allowance (per child)\n"
        "- Kindergeld = child benefit (monthly cash payment per child)\n"
        "- Kinderzuschlag = child supplement (means-tested top-up for low-income parents)\n"
        "- Arbeitnehmer-Pauschbetrag / Werbungskostenpauschale = employee standard deduction\n"
        "- Sonderausgaben = special expenses (tax-deductible personal expenditures)\n"
        "- Wohngeld = housing benefit (income-tested rent/housing subsidy)\n"
        "- Wohnungsbauprämie = housing savings premium (Bausparvertrag)\n"
        "- ALG I = unemployment benefit (Arbeitslosengeld I, contribution-based)\n"
        "- ALG II / Hartz IV = means-tested unemployment assistance / minimum income\n"
        "- Grundsicherung = basic income support (SGB II/XII)\n"
        "- Elterngeld = parental leave benefit\n"
        "- Pflegegeld = care allowance (for home care)\n"
        "- Rente / Altersrente = statutory pension\n"
        "- zu versteuerndes Einkommen (zvE) = taxable income (after all deductions)\n"
        "- Bemessungsgrundlage = tax base\n"
        "- Progressionszone = tax bracket / tariff zone\n"
        "- Spitzensteuersatz = top marginal tax rate\n"
        "- Einkommensgrenze = income ceiling/threshold\n"
        "- Steuerpflichtiger / Steuerzahler = taxpayer\n"
        "- Alleinstehende = single taxpayers; Verheiratete = married filing jointly\n"
        "- Arbeitnehmer = employees; Selbstständige = self-employed\n"
        "- Rentner = pensioners; Haushalte = households\n"
        "- Bund = federal government; Länder = states; Gemeinden = municipalities\n"
        "- Schuldenbremse = constitutional debt brake (0.35% structural deficit limit)\n"
        "- SVR / Sachverständigenrat = Council of Economic Experts (Jahresgutachten)\n"
        "Legal references (CRITICAL — German format is unique):\n"
        "  BGBl. I S. NNNN = Bundesgesetzblatt (Federal Gazette), the law citation\n"
        "    E.g. BGBl. I S. 2397 = law published on page 2397 of Federal Gazette Part I\n"
        "    Also: BGBl. I Nr. 61, S. 2222 (Nr = issue number, S = page)\n"
        "  § N EStG = paragraph N of the Income Tax Act\n"
        "  § N Abs. M = paragraph N subsection M\n"
        "  Art. N GG = Article N of the Basic Law (Grundgesetz)\n"
        "  BT-Drs. 15/1234 = Bundestag document (Drucksache) 15/1234\n"
        "  Gesetz vom DD.MM.YYYY = law dated ...\n"
        "  Key law abbreviations: EStG=income tax, KStG=corporate tax, UStG=VAT,\n"
        "    SGB=Social Code, AO=Fiscal Code, BHO=Federal Budget Code,\n"
        "    WoGG=Housing Benefit Act, BKGG=Child Benefit Act\n"
        "  BMF = Federal Ministry of Finance (Bundesministerium der Finanzen)\n"
        "  HG / HHG = Haushaltsgesetz (annual budget law)\n"
        "  Finanzbericht = BMF Annual Financial Report (Steuerpolitik section key)\n"
        "  Jahresgutachten = SVR Annual Expert Report\n"
        "  Stabilitätsprogramm = Germany's EU stability programme update"
    ),
    "IRL": (
        "Irish fiscal terminology (all in English):\n"
        "THREE-TIER INCOME TAX SYSTEM — all three apply to the same income:\n"
        "1. Income Tax (IT):\n"
        "   - Standard rate = 20% (on income within the Standard Rate Band/SRCOP)\n"
        "   - Higher rate = 40% (on income above the SRCOP)\n"
        "   - Standard rate band: e.g. €40,000 single / €49,000 married one earner (2021)\n"
        "   - Tax credits replace allowances from 2001: Personal Credit, PAYE/Employee Credit,\n"
        "     Earned Income Credit (self-employed), Home Carer Credit, Age Credit\n"
        "   - Exemption limits (low income): e.g. €18,000 single / €36,000 married (2021);\n"
        "     income below these limits is fully exempt from income tax\n"
        "   - Pre-2001: personal allowances (in IR£) rather than tax credits\n"
        "   - PAYE = Pay As You Earn (payroll withholding); Schedule D = self-employed\n"
        "2. USC = Universal Social Charge (introduced Jan 2011; replaced income levy,\n"
        "   health levy, and training levy):\n"
        "   - Exempt: incomes ≤ €13,000 (2021); medical card holders: reduced rate 2%\n"
        "   - Bands (2021): 0.5% (€0–€12,012), 2% (€12,012–€20,687), 4.5% (€20,687–€70,044),\n"
        "     8% (>€70,044); self-employed >€100,000: extra 3% surcharge\n"
        "   - Band ceiling adjustments are annual — always check the specific year's rates\n"
        "   - Pre-2011 equivalents: Income Levy (2009–2010), Health Levy, Training Levy\n"
        "3. PRSI = Pay-Related Social Insurance (social security contributions):\n"
        "   - Class A: employees (full rate); Class S: self-employed; Class D: civil servants\n"
        "   - PRSI ceiling: abolished 2011; pre-2011 ceiling applied (e.g. €75,036 in 2010)\n"
        "   - Weekly PRSI-free allowance for Class A: e.g. £80/week in 1996\n"
        "   - Pre-euro (1994–1998): amounts in IR£ (Irish pounds);\n"
        "     conversion: €1 = IR£0.787564 (i.e. IR£1 = €1.27)\n"
        "Key benefits and thresholds:\n"
        "   - Child Benefit: universal (no means test), monthly per child\n"
        "   - Working Family Payment (WFP) / Family Income Supplement (FIS): means-tested\n"
        "     income supplement for working families; income threshold for each family size\n"
        "   - Medical card: free primary care + reduced USC rate; means-tested income limit\n"
        "   - GP Visit Card: broader eligibility than medical card; income threshold\n"
        "   - Local Property Tax (LPT): introduced 2013; property value bands\n"
        "   - Jobseeker's Benefit/Allowance: unemployment payments (means-tested for JA)\n"
        "   - Disability Allowance, Carer's Allowance, State Pension: social welfare payments\n"
        "   - Back to Education Allowance, Training Support Grant: activation measures\n"
        "Irish institutions:\n"
        "   - Department of Finance = DoF (tax and macro policy)\n"
        "   - Department of Public Expenditure and Reform = DPER (spending)\n"
        "   - Revenue Commissioners = Irish tax authority\n"
        "   - NTMA = National Treasury Management Agency (debt management)\n"
        "   - IFAC = Irish Fiscal Advisory Council (independent fiscal oversight, from 2011)\n"
        "   - Dáil Éireann = lower house (Parliament); Oireachtas = Parliament\n"
        "Legal references (CRITICAL):\n"
        "   Finance Act YYYY, Section N = annual tax legislation (most common reference)\n"
        "     e.g. Finance Act 2021, Section 12\n"
        "   s. N TCA 1997 = Section N of the Taxes Consolidation Act 1997 (master tax code)\n"
        "     e.g. s. 472BB TCA 1997 (USC provision); s. 541 TCA 1991\n"
        "   S.I. No. NNN of YYYY = Statutory Instrument (secondary legislation)\n"
        "   Social Welfare Act YYYY / Health Act YYYY = for spending-side measures\n"
        "   Finance Bill YYYY = pre-enactment version of Finance Act\n"
        "   Exchequer Borrowing Requirement (EBR) / General Government Balance (GGB)\n"
        "Pre-euro note: All amounts 1994–1998 in IR£ (Irish pounds). Record as IR£ and\n"
        "  note currency in target_income_type. Do NOT convert — record original currency."
    ),
    "PRT": (
        "Portuguese fiscal terminology:\n"
        "- IRS = Imposto sobre o Rendimento das Pessoas Singulares (personal income tax)\n"
        "- IRC = Imposto sobre o Rendimento das Pessoas Coletivas (corporate income tax)\n"
        "- IVA = Imposto sobre o Valor Acrescentado (VAT)\n"
        "- IMI = Imposto Municipal sobre Imóveis (municipal property tax; replaced\n"
        "  Contribuição Autárquica from 2003)\n"
        "- IMT = Imposto Municipal sobre Transmissões (property transfer tax; replaced\n"
        "  Imposto de Sisa from 2004)\n"
        "- ISP = Imposto sobre os Produtos Petrolíferos (fuel excise tax)\n"
        "- IT = Imposto do Tabaco (tobacco excise); IABA = Imposto sobre o Álcool\n"
        "- TSU = Taxa Social Única (combined social security contribution rate)\n"
        "- contribuições para a Segurança Social = social security contributions\n"
        "- categorias de rendimento IRS: Categoria A (employment), B (self-employed/business),\n"
        "  E (capital), F (property/rental), G (capital gains), H (pensions)\n"
        "- rendimento colectável = taxable income (after deductions)\n"
        "- rendimento bruto = gross income\n"
        "- escalão (de IRS) = income tax bracket\n"
        "- taxa marginal / taxa média = marginal rate / average rate\n"
        "- agregado familiar = household (for tax/benefit purposes)\n"
        "- quociente conjugal / quociente familiar = family income-splitting quotient\n"
        "  (income divided by 2 for married couples, or by family coefficient)\n"
        "- dedução à coleta / abatimento = tax credit / deduction\n"
        "- mínimo de existência = minimum subsistence income (tax-exempt floor)\n"
        "- salário mínimo nacional (SMN) = national minimum wage — frequently used as a\n"
        "  REFERENCE UNIT for eligibility thresholds (e.g. 'rendimento inferior a 2x SMN'),\n"
        "  similar to IPREM in Spain or IPREM-equivalent indices\n"
        "- abono de família = family allowance (means-tested, per child)\n"
        "- rendimento social de inserção (RSI) = minimum income guarantee (means-tested)\n"
        "- subsídio de desemprego = unemployment benefit\n"
        "- complemento solidário para idosos (CSI) = means-tested old-age supplement\n"
        "- taxa moderadora = co-payment fee (healthcare visits)\n"
        "- pensão de reforma = retirement pension\n"
        "- contribuinte = taxpayer; sujeito passivo = taxable person\n"
        "- pessoa coletiva = legal entity (company); pessoa singular = individual\n"
        "- isenção = exemption; benefício fiscal = tax benefit/incentive\n"
        "- contos = pre-euro currency unit (1 conto = 1,000 escudos); used until 2001/2002\n"
        "  (Portugal joined the euro Jan 1999, but escudo circulated until Feb 2002)\n"
        "Pre-euro note: amounts 1994–1998 in escudos (PTE) or contos (1 conto = 1,000 PTE).\n"
        "  Record original currency; do NOT convert. target_income_type = 'PTE' or 'contos'.\n"
        "Legal references (CRITICAL):\n"
        "  Decreto-Lei n.º NNN/YYYY = decree-law (executive, force of law; very common)\n"
        "    e.g. Decreto-Lei n.º 442-C/89 (note: budget-related decrees often have\n"
        "    letter suffixes like '442-C' — preserve the full reference)\n"
        "  Lei n.º NNN/YYYY = law passed by Assembleia da República (parliament);\n"
        "    annual Budget Law (Orçamento do Estado) is typically 'Lei n.º X-A/YYYY' or similar\n"
        "  Lei Orgânica n.º N/YYYY = organic law (constitutional matters, e.g. budget framework)\n"
        "  Portaria n.º NNN/YYYY = ministerial order (often sets specific thresholds/rates)\n"
        "  Artigo N.º = article (Código do IRS, Código do IRC, Código do IVA)\n"
        "  LEO = Lei de Enquadramento Orçamental (Budget Framework Law)\n"
        "Document/institution terms:\n"
        "  OE = Orçamento do Estado (State Budget, annual)\n"
        "  DEO = Documento de Estratégia Orçamental (Fiscal Strategy Document, medium-term)\n"
        "  PEC = Programa de Estabilidade e Crescimento (Stability and Growth Programme)\n"
        "  PAEF = Programa de Assistência Económica e Financeira (2011–2014 EU/IMF bailout\n"
        "    programme; measures from this period often explicitly tied to PAEF targets)\n"
        "  Ministério das Finanças = Ministry of Finance\n"
        "  Direção-Geral das Contribuições e Impostos / Autoridade Tributária = tax authority\n"
        "  Assembleia da República = Parliament; Diário da República = Official Gazette\n"
        "  PME = Pequenas e Médias Empresas (SMEs, common target of corporate measures)\n"
        "  SEE = Sector Empresarial do Estado (state-owned enterprise sector)"
    ),
    "NLD": (
        "Dutch fiscal terminology:\n"
        "THREE-BOX INCOME TAX SYSTEM (Wet inkomstenbelasting 2001 / Wet IB 2001):\n"
        "- Box 1 = inkomen uit werk en woning (employment + housing income)\n"
        "  Taxed at progressive rate in schijven (brackets):\n"
        "    Schijf 1 (tarief eerste schijf) = lowest rate — includes national insurance premiums\n"
        "    (AOW/ANW/WLZ) combined with income tax up to a threshold (~€37,000 range)\n"
        "    Schijf 2 = higher rate (nominally 49.5% for income above ~€73,000, 2023)\n"
        "  Eigenwoningforfait = deemed rental income from owner-occupied housing (Box 1)\n"
        "- Box 2 = inkomen uit aanmerkelijk belang (≥5% shareholding income) — flat rate\n"
        "- Box 3 = inkomen uit sparen en beleggen (savings/investment) — flat rate on\n"
        "  deemed/notional return on net assets above heffingsvrij vermogen (tax-free threshold)\n"
        "KEY TAX CREDITS (heffingskortingen) — subtracted from tax due:\n"
        "- Algemene heffingskorting = general tax credit (all taxpayers, income-dependent)\n"
        "- Arbeidskorting = employment tax credit (income-dependent, key redistribution tool)\n"
        "- Inkomensafhankelijke combinatiekorting (IACK) = working-parent credit\n"
        "- Ouderenkorting = elderly tax credit; alleenstaande ouderenkorting = single elderly\n"
        "- Jonggehandicaptenkorting = young disabled credit (WAJONG recipients)\n"
        "SOCIAL INSURANCE PREMIUMS (premies volksverzekeringen — collected with IB Box 1):\n"
        "- AOW-premie = state pension (Algemene Ouderdomswet)\n"
        "- ANW-premie = survivors insurance (Algemene Nabestaandenwet)\n"
        "- WLZ-premie = long-term care (Wet langdurige zorg; formerly AWBZ)\n"
        "INCOME-TESTED BENEFITS (toeslagen — via Belastingdienst Toeslagen):\n"
        "- Huurtoeslag = housing benefit (rental subsidy, income-tested)\n"
        "- Zorgtoeslag = healthcare premium subsidy (income-tested)\n"
        "- Kindgebonden budget = means-tested child supplement (top-up to kinderbijslag)\n"
        "- Kinderopvangtoeslag = childcare subsidy (income-tested)\n"
        "- Toetsingsinkomen = assessment income for all toeslagen (= verzamelinkomen)\n"
        "  → This is the KEY threshold variable for Dutch means-tested benefits\n"
        "OTHER TAXES:\n"
        "- BTW / Omzetbelasting (Wet OB 1968) = VAT\n"
        "  Laag tarief (6%→9% from 2019) = reduced rate; Hoog tarief (21%) = standard rate\n"
        "- Vpb / Vennootschapsbelasting (Wet Vpb 1969) = corporate income tax\n"
        "  Laag vpb-tarief = lower rate (SMEs on first €200,000-€245,000 of profit)\n"
        "- Loonbelasting (Wet LB 1964) / loonheffing = wage tax (payroll withholding)\n"
        "- Overdrachtsbelasting (OVB) = property transfer tax (starters: 0%, other private: 2%, investors: 10.4%)\n"
        "- Energiebelasting (EB) = energy tax (electricity + gas, per kWh/m³)\n"
        "- Motorrijtuigenbelasting (MRB) = vehicle road tax\n"
        "- BPM = car registration tax (Belasting van Personenauto's en Motorrijwielen)\n"
        "- Accijnzen = excise duties (brandstof/fuel, alcohol, tabak/tobacco)\n"
        "SOCIAL BENEFITS:\n"
        "- AOW = state pension (flat-rate, age 66+, not income-tested)\n"
        "- Bijstand / Participatiewet = means-tested minimum income (social assistance)\n"
        "- WW = Werkloosheidswet (unemployment benefit, contribution-based)\n"
        "- WIA / WAO = disability benefit (income replacement)\n"
        "- WAJONG = disability benefit for young people\n"
        "- Kinderbijslag (AKW) = universal child benefit (not means-tested)\n"
        "KEY REFERENCE UNITS:\n"
        "- WML = Wettelijk Minimumloon (statutory minimum wage) — often used as reference\n"
        "  for benefit thresholds (e.g. 'verdient niet meer dan 115% WML')\n"
        "- Sociale minima = households at or below the social assistance level\n"
        "- Referentie-inkomen / Drempelinkomen = reference/threshold income for phase-outs\n"
        "Pre-euro note: 1994-2001 documents in guilders (fl. or f. or NLG).\n"
        "  Fixed conversion: €1 = NLG 2.20371; do NOT convert, record original fl. amount.\n"
        "  target_income_type = 'NLG (guilders, pre-euro)'\n"
        "LEGAL REFERENCES (CRITICAL — Dutch format):\n"
        "  Wet IB 2001 = Wet inkomstenbelasting 2001 (Income Tax Act 2001)\n"
        "  Wet LB 1964 = Wet op de loonbelasting 1964 (Wage Tax Act)\n"
        "  Wet Vpb 1969 = Wet op de vennootschapsbelasting 1969 (Corporate Tax Act)\n"
        "  Wet OB 1968 = Wet op de omzetbelasting 1968 (VAT Act)\n"
        "  AWR = Algemene wet inzake rijksbelastingen (General Tax Act)\n"
        "  artikel X.XX = Article reference (dotted numbering, e.g. artikel 8.11)\n"
        "  Stb. YYYY, NNN = Staatsblad (Official Gazette) — law citation\n"
        "  TK / Tweede Kamer YYYY-YYYY, NNNNN, nr. N = Kamerstuk (parliamentary document)\n"
        "  AMvB = Algemene Maatregel van Bestuur (implementing decree)\n"
        "  Ministeriële regeling = ministerial regulation\n"
        "DOCUMENT NAMES:\n"
        "  Miljoenennota = annual budget memorandum (presented on Prinsjesdag)\n"
        "  Prinsjesdag = Budget Day (3rd Tuesday of September)\n"
        "  Belastingplan = annual Tax Plan (legislation for budget tax changes)\n"
        "  Voorjaarsnota = Spring Supplementary Budget (April/May update)\n"
        "  Bijlagen = annexes to Miljoenennota (contain belastinguitgaven tables)\n"
        "  Stabiliteitsprogramma = Netherlands' EU Stability Programme\n"
        "  Rijksbegroting = State Budget (overall spending framework)\n"
        "  CPB = Centraal Planbureau (Netherlands Bureau for Economic Policy Analysis)\n"
        "  SCP = Sociaal en Cultureel Planbureau (Social and Cultural Planning Office)"
    ),
    "BEL": (
        "Belgian fiscal terminology — CRITICAL: Belgian official documents present\n"
        "French and Dutch (Flemish) side by side, often in the same table or paragraph\n"
        "(French left/Dutch right in tables, or interleaved in running text). Both\n"
        "language versions describe the SAME measure — do not treat them as two\n"
        "different measures. Use whichever language version gives more detail, and\n"
        "note if amounts/thresholds appear in only one column.\n"
        "\n"
        "TAXES (French / Dutch / abbreviation):\n"
        "- Impôt des personnes physiques / Personenbelasting = IPP / PB (personal income tax)\n"
        "- Impôt des sociétés / Vennootschapsbelasting = ISOC / Ven.B (corporate tax)\n"
        "- Impôt des non-résidents / Belasting niet-inwoners = INR / BNI\n"
        "- Précompte professionnel / Bedrijfsvoorheffing = Pr.P / BV (wage withholding tax)\n"
        "- Précompte mobilier / Roerende voorheffing = Pr.M / RV (withholding tax on\n"
        "  dividends/interest — very common target of measures)\n"
        "- TVA / BTW = VAT\n"
        "- Droits d'enregistrement / Registratierechten = registration duties (property)\n"
        "- Droits de succession / Successierechten = inheritance tax\n"
        "- Accises / Accijnzen = excise duties\n"
        "- Impôt conjoint / Gedeelde/Gewestelijke belasting = shared tax (federal tax with\n"
        "  a portion attributed to Regions, who can apply centimes additionnels/opcentiemen)\n"
        "TAX CODE:\n"
        "- Code des impôts sur les revenus 1992 / Wetboek van de inkomstenbelastingen 1992\n"
        "  = CIR 92 / WIB 92 (the master income tax code — CRITICAL reference)\n"
        "- AR/CIR 92 / KB/WIB 92 = royal decree implementing the tax code (sets barèmes/\n"
        "  schalen — the withholding tables — frequently amended)\n"
        "BUDGET STRUCTURE:\n"
        "- Exposé Général / Algemene Toelichting = General Statement (main budget document,\n"
        "  contains synthesis + économique/financial reports — THE PRIMARY SOURCE)\n"
        "- Budget des Voies et Moyens / Rijksmiddelenbegroting = Ways and Means Budget\n"
        "  (revenue side)\n"
        "- Budget général des Dépenses / Algemene Uitgavenbegroting = General Expenditure\n"
        "  Budget\n"
        "- Feuilleton d'ajustement / Aanpassingsblad = Adjustment document (mid-year revision)\n"
        "- Entité I / Entiteit I = federal government + social security\n"
        "- Entité II / Entiteit II = local governments + Communities + Regions\n"
        "- Communautés et Régions / Gemeenschappen en Gewesten = Communities and Regions\n"
        "  (Belgium's federated entities — some taxes/benefits are regionalised)\n"
        "- Sécurité sociale / Sociale zekerheid = social security\n"
        "- Fonds de vieillissement / Zilverfonds = Ageing Fund (pension pre-funding reserve)\n"
        "SOCIAL BENEFITS:\n"
        "- Allocations familiales / Kinderbijslag = family allowances (regionalised since 2019)\n"
        "- Allocations de chômage / Werkloosheidsuitkeringen = unemployment benefits\n"
        "- Revenu d'intégration sociale (RIS) / Leefloon = minimum income guarantee\n"
        "- Garantie de revenus aux personnes âgées (GRAPA) / Inkomensgarantie voor\n"
        "  ouderen (IGO) = means-tested elderly income guarantee\n"
        "- Pension / Pensioen = pension; RIZIV/INAMI = health/disability insurance institute\n"
        "- Titres-services / Dienstencheques = service vouchers (subsidised domestic help)\n"
        "REFERENCE UNITS:\n"
        "- Revenu d'intégration / Leefloon amount often used as an income reference\n"
        "- 'quotient conjugal' / 'huwelijksquotiënt' = marital quotient (income splitting)\n"
        "LEGAL REFERENCES (CRITICAL — bilingual citation format):\n"
        "  loi du DD mois YYYY (MB DD mois YYYY) [French]\n"
        "  wet van DD maand YYYY (BS DD maand YYYY) [Dutch]\n"
        "    MB = Moniteur Belge; BS = Belgisch Staatsblad — SAME Official Gazette,\n"
        "    just named in the two languages. Record as 'MB/BS DD month YYYY'.\n"
        "  arrêté royal (AR) / koninklijk besluit (KB) — royal decree, very common for\n"
        "    implementing/technical changes (e.g. updating precompte/voorheffing tables)\n"
        "  article N, CIR 92 / artikel N WIB 92 — code article reference\n"
        "  DOC NN NNNN/NNN = Belgian parliamentary document reference (Chambre/Kamer)\n"
        "  loi-programme / programmawet = omnibus budget-implementing law (very common\n"
        "    vehicle for fiscal measures, similar to a Finance Act)\n"
        "  loi portant des dispositions diverses / wet houdende diverse bepalingen =\n"
        "    another common omnibus vehicle for minor fiscal/administrative changes\n"
        "Pre-euro note: Belgium used Belgian francs (BEF or FB/BF) until 2002.\n"
        "  Fixed rate: €1 = BEF 40.3399. Do NOT convert — record original BEF amount.\n"
        "  target_income_type = 'BEF (francs, pre-euro)'"
    ),
    "AUT": (
        "Austrian fiscal terminology — NOTE: Austria uses German language but has a\n"
        "DIFFERENT tax system and legal citation format from Germany. Do not assume\n"
        "German (DEU) terms/thresholds apply — verify against Austrian-specific terms below.\n"
        "\n"
        "TAXES:\n"
        "- Einkommensteuer (ESt) = personal income tax; Lohnsteuer (LSt) = wage tax\n"
        "  (withholding of ESt on employment income)\n"
        "- Körperschaftsteuer (KöSt) = corporate income tax\n"
        "- Umsatzsteuer (USt) = VAT\n"
        "- Kapitalertragsteuer (KESt) = tax on capital income (dividends, interest)\n"
        "- Tarifstufe = tax bracket/rate step. Austria's ESt has multiple Tarifstufen\n"
        "  (e.g. 1st: 0%, 2nd: 20%, 3rd: 30%(→ often cited as 32.5%/35% before reform),\n"
        "  4th: 40%(→42%), 5th: 48%, 6th: 50%, 7th: 55% — always check the specific year)\n"
        "- kalte Progression = 'cold progression' — bracket creep from non-indexed tax\n"
        "  brackets; Austria formally abolished this via annual valorisation from 2023\n"
        "  ('Abschaffung der kalten Progression')\n"
        "- Absetzbetrag = tax credit (subtracted from tax due, e.g. Verkehrsabsetzbetrag,\n"
        "  Familienbonus Plus, Kindermehrbetrag, Alleinverdienerabsetzbetrag)\n"
        "- Freibetrag / Freigrenze = tax allowance / tax-free threshold\n"
        "- Familienbonus Plus = per-child tax credit (largest Austrian family tax measure,\n"
        "  introduced 2019); Kindermehrbetrag = supplementary amount for low earners\n"
        "  who cannot fully use the Familienbonus\n"
        "- Familienbeihilfe = family allowance (universal, paid with Kinderabsetzbetrag)\n"
        "- Kinderbetreuungsgeld = childcare allowance (parental leave benefit)\n"
        "- FLAF = Familienlastenausgleichsfonds (Family Burden Equalisation Fund — funds\n"
        "  family benefits via employer contributions, the 'FLAF-Beitrag'/'DB')\n"
        "SOCIAL INSURANCE:\n"
        "- ASVG = Allgemeines Sozialversicherungsgesetz (General Social Insurance Act —\n"
        "  the master law for employee pension/health/accident insurance)\n"
        "- SVS = Sozialversicherung der Selbständigen (self-employed social insurance)\n"
        "- Beitragsgrundlage = contribution base; Beitragssatz = contribution rate\n"
        "- Höchstbeitragsgrundlage = maximum contribution base (ceiling)\n"
        "- Geringfügigkeitsgrenze = marginal earnings threshold (below which no social\n"
        "  insurance contributions are due) — frequently a target_income_max reference\n"
        "BUDGET STRUCTURE:\n"
        "- Bundesvoranschlag (BVA) = Federal Budget (annual); BVA-E = Budget draft/proposal\n"
        "- Budgetbericht / Strategiebericht = Budget Report (pre-2016) / Strategy Report\n"
        "  (post-2013 medium-term framework document — THE PRIMARY SOURCE, contains\n"
        "  detailed measure tables with multi-year cost estimates in Mio. €)\n"
        "- Bundesfinanzrahmen (BFRG) = Federal Financial Framework (4-year medium-term\n"
        "  expenditure ceilings by Untergliederung/UG = budget chapter)\n"
        "- Österreichisches Stabilitätsprogramm (ÖStP) = Austria's EU Stability Programme\n"
        "- Österreichischer Stabilitätspakt (also ÖStP — confusing but different from the\n"
        "  EU-facing programme) = domestic fiscal rule agreement between federal/Länder/\n"
        "  municipal governments\n"
        "- Fiskalrat = Austrian Fiscal Advisory Council (independent oversight body)\n"
        "- BHG / BHG 2013 = Bundeshaushaltsgesetz (Federal Budget Act)\n"
        "- BMF = Bundesministerium für Finanzen (Federal Ministry of Finance)\n"
        "GEOGRAPHIC/ADMINISTRATIVE:\n"
        "- Bund = federal government; Länder = states (9); Gemeinden = municipalities\n"
        "- WIFO = Austrian Institute of Economic Research (forecasts referenced in budget docs)\n"
        "LEGAL REFERENCES (CRITICAL — different from Germany):\n"
        "  BGBl. I Nr. NN/YYYY = law citation, Part I (Bundesgesetze — federal laws)\n"
        "  BGBl. II Nr. NN/YYYY = Part II (Verordnungen — regulations/ordinances)\n"
        "  BGBl. III Nr. NN/YYYY = Part III (Staatsverträge — international treaties)\n"
        "    NOTE: this 3-part system was introduced 1997; pre-1997 laws cite simply\n"
        "    'BGBl. Nr. NN/YYYY' with no Roman numeral part.\n"
        "    Austrian BGBl. citation uses Nr./YYYY (issue number/year) — NOT page number\n"
        "    like Germany's 'BGBl. I S. NNNN'. Do not confuse the two formats.\n"
        "  § N BHG 2013 / § N Abs. M [Gesetzname] = paragraph reference\n"
        "  Art. N ÖStP = article of the Austrian Stability Pact\n"
        "  Common law abbreviations: EStG (income tax), KStG (corporate tax), UStG (VAT),\n"
        "    ASVG (social insurance), FLAG (family allowance act), BaSAG (bank resolution)"
    ),
    "FIN": (
        "Finnish fiscal terminology (Suomi/Finland — Finnish language, agglutinative;\n"
        "note words attach suffixes, so 'verolaki' + inessive = 'verolaissa', etc. — search\n"
        "for word STEMS, not exact forms, when scanning for terms below).\n"
        "\n"
        "TAXES:\n"
        "- Tulovero = income tax; ansiotulovero = earned income tax;\n"
        "  pääomatulovero = capital income tax (flat rate, separate from earned income)\n"
        "- Valtion tuloveroasteikko / tuloveroasteikkolaki = state income tax scale/schedule\n"
        "  (the annual law setting income tax brackets — search for 'tuloveroasteikkolaki')\n"
        "- Kunnallisvero = municipal tax (flat rate, varies by municipality, biggest single\n"
        "  component of Finnish tax burden on labour income)\n"
        "- Yhteisövero = corporate tax\n"
        "- Arvonlisävero (ALV) = VAT\n"
        "- Valmistevero = excise tax; autovero = car tax\n"
        "DEDUCTIONS AND CREDITS:\n"
        "- Työtulovähennys = earned income tax credit (deducted from tax, income-dependent)\n"
        "- Ansiotulovähennys = earned income deduction (from taxable income, at state level)\n"
        "- Perusvähennys = basic deduction (municipal tax, for low-income taxpayers)\n"
        "- Kotitalousvähennys = household expense deduction (domestic services tax credit)\n"
        "- Eläketulovähennys = pension income deduction\n"
        "SOCIAL BENEFITS:\n"
        "- Asumistuki = housing allowance (income-tested)\n"
        "- Työttömyysturva = unemployment security; ansiopäiväraha = earnings-related\n"
        "  unemployment benefit; peruspäiväraha = basic unemployment allowance;\n"
        "  työmarkkinatuki = labour market subsidy (means-tested)\n"
        "- Lapsilisä = child benefit (universal, per child)\n"
        "- Toimeentulotuki = social assistance / last-resort income support\n"
        "- Sairauspäiväraha = sickness allowance\n"
        "- Kansaneläke = national pension (residence-based, means-tested against other\n"
        "  pension income); työeläke = earnings-related pension (contribution-based)\n"
        "- Kela = Kansaneläkelaitos (Social Insurance Institution — administers most\n"
        "  income-tested benefits; 'Kela-korvaus' = Kela reimbursement)\n"
        "BUDGET STRUCTURE:\n"
        "- Talousarvio = state budget (annual); talousarvioesitys (TAE) = budget proposal\n"
        "- Lisätalousarvio (LTA) = supplementary budget (mid-year revision, often several\n"
        "  per year — numbered 'I lisätalousarvio', 'II lisätalousarvio' etc.)\n"
        "- Momentti = budget line item, numbered pääluokka.luku.momentti\n"
        "  (chapter.section.item, e.g. '32.40.63') — this is how individual measures/\n"
        "  appropriations are referenced; NOT the same as a legal article\n"
        "- Pääluokka = budget chapter/class (administrative branch, e.g. 33 = Ministry of\n"
        "  Social Affairs and Health)\n"
        "- Valtiovarainministeriö (VM) = Ministry of Finance\n"
        "- Kehys / Kehyspäätös = spending limit / spending limit decision (medium-term\n"
        "  expenditure ceiling framework, similar to Germany's Bundesfinanzrahmen)\n"
        "- Vakausohjelma = Finland's EU Stability Programme\n"
        "- Eduskunta = Parliament\n"
        "REFERENCE UNITS:\n"
        "- Verovuosi = tax year; ennakko = advance tax payment/withholding\n"
        "- Maksuunpano = tax assessment/levying\n"
        "Pre-euro note: 1994-1998 documents in Finnish markka (mk or FIM or Fmk).\n"
        "  Fixed conversion rate: €1 = FIM 5.94573. Do NOT convert — record markka amount.\n"
        "  target_income_type = 'FIM (markkaa, pre-euro)'\n"
        "LEGAL REFERENCES (CRITICAL — distinctive Finnish format):\n"
        "  [Lain nimi] (NNNN/VVVV) = law name immediately followed by (number/year)\n"
        "    E.g. 'työttömyysturvalain (1290/2002)' = Unemployment Security Act (1290/2002)\n"
        "    This number/year IS the unique law identifier — always extract it exactly.\n"
        "    The law name appears in different grammatical cases (nominative 'laki',\n"
        "    genitive 'lain', inessive 'laissa') depending on sentence structure — the\n"
        "    (number/year) citation is the reliable, case-invariant anchor.\n"
        "  N § = paragraph/section reference (number precedes § symbol in Finnish,\n"
        "    unlike German where § precedes the number)\n"
        "  Momentti NN.NN.NN = budget line item reference (not a legal article — see above)\n"
        "  HE = Hallituksen esitys (Government proposal/bill to Parliament — precursor\n"
        "    to enacted law, sometimes cited as 'HE NNN/YYYY')"
    ),
    "HEL": (
        "Greek fiscal terminology — documents are in the GREEK ALPHABET (not Latin\n"
        "transliteration). Search for the Greek script terms below directly; do not\n"
        "expect Latinised spellings in the source text.\n"
        "\n"
        "TAXES:\n"
        "- φόρος εισοδήματος = income tax; φόρος εισοδήματος φυσικών προσώπων (ΦΕΦΠ)\n"
        "  = personal income tax; φόρος εισοδήματος νομικών προσώπων = corporate tax\n"
        "  (also φορολογία νομικών προσώπων / εταιρειών)\n"
        "- ΦΠΑ (Φόρος Προστιθέμενης Αξίας) = VAT. Rates typically cited as κανονικός\n"
        "  συντελεστής (standard rate) vs μειωμένος συντελεστής (reduced rate)\n"
        "- ΕΦΚ (Ειδικός Φόρος Κατανάλωσης) = excise tax (fuel/πετρελαιοειδή, tobacco/\n"
        "  καπνικά, alcohol/ποτά)\n"
        "- φόρος ακίνητης περιουσίας = property tax; ΕΝΦΙΑ (Ενιαίος Φόρος Ιδιοκτησίας\n"
        "  Ακινήτων) = Unified Property Tax (introduced 2014, replaced earlier property\n"
        "  levies including the έκτακτο ειδικό τέλος ηλεκτροδοτούμενων επιφανειών —\n"
        "  the 2011 emergency property levy collected via electricity bills)\n"
        "- τέλη κυκλοφορίας = vehicle circulation/road tax\n"
        "- εισφορά αλληλεγγύης / ειδική εισφορά αλληλεγγύης = solidarity levy/contribution\n"
        "  (a recurring type of Greek crisis-era surtax on income, at graduated rates)\n"
        "- τέλος επιτηδεύματος = business/professional activity fee (flat annual charge\n"
        "  on self-employed/businesses — 'επιτηδευματίες' = business owners)\n"
        "INCOME TAX STRUCTURE:\n"
        "- κλίμακα (φορολογίας εισοδήματος) = tax scale/schedule; κλιμάκιο = tax bracket\n"
        "  (each κλιμάκιο has a rate and a threshold — 'πρώτο κλιμάκιο' = first bracket)\n"
        "- αφορολόγητο όριο / αφορολόγητο ποσό = tax-free threshold/amount — THE KEY\n"
        "  eligibility variable in most Greek income tax measures; often varies by age,\n"
        "  disability, or number of children (τέκνα)\n"
        "- τεκμήρια / τεκμαρτό εισόδημα = presumptive/imputed income (deemed minimum\n"
        "  income based on assets — property, cars, boats — used as an anti-evasion\n"
        "  minimum tax base; 'αντικειμενικές δαπάνες διαβίωσης' = objective living\n"
        "  expenses used in this calculation)\n"
        "- έκπτωση δαπανών / έκπτωση φόρου = expense deduction / tax credit\n"
        "SOCIAL BENEFITS AND CONTRIBUTIONS:\n"
        "- επίδομα ανεργίας = unemployment benefit\n"
        "- σύνταξη = pension; συνταξιούχος = pensioner\n"
        "- Εισφορά Αλληλεγγύης Συνταξιούχων (ΕΑΣ) = Pensioners' Solidarity Contribution\n"
        "  (a levy ON pensions above a threshold, introduced during the crisis — do not\n"
        "  confuse with the general εισφορά αλληλεγγύης on income above)\n"
        "- ασφαλιστικές εισφορές = social insurance contributions\n"
        "- ελάχιστο εγγυημένο εισόδημα (ΕΕΕ) = guaranteed minimum income (means-tested,\n"
        "  introduced 2017; predecessor pilots may appear as 'Κοινωνικό Εισόδημα\n"
        "  Αλληλεγγύης' ΚΕΑ)\n"
        "- επίδομα τέκνων / οικογενειακά επιδόματα = child benefit / family allowances\n"
        "IDENTIFIERS AND INSTITUTIONS:\n"
        "- ΑΦΜ (Αριθμός Φορολογικού Μητρώου) = Tax Identification Number\n"
        "- ΔΟΥ (Δημόσια Οικονομική Υπηρεσία) = local Tax Office\n"
        "- ΓΓΠΣ = General Secretariat for Information Systems (tax administration IT)\n"
        "- Υπουργείο Οικονομικών = Ministry of Finance\n"
        "BUDGET STRUCTURE:\n"
        "- Κρατικός Προϋπολογισμός = State Budget (annual)\n"
        "- Εισηγητική Έκθεση = Explanatory Report — THE PRIMARY SOURCE, accompanies the\n"
        "  annual budget bill. Organised in numbered Κεφάλαια (Chapters); Chapter 3\n"
        "  ('ΚΕΦΑΛΑΙΟ 3') typically covers revenue measures in detail with amounts.\n"
        "  Look for bullet-point lists of measures ('•') describing each fiscal change.\n"
        "- Τακτικός Προϋπολογισμός (ΤΠ) = Ordinary Budget (recurring revenue/expenditure)\n"
        "- Προϋπολογισμός Δημοσίων Επενδύσεων (ΠΔΕ) = Public Investment Budget\n"
        "  (capital/investment spending, EU co-financed programmes)\n"
        "- ΔΕΚΟ (Δημόσιες Επιχειρήσεις και Οργανισμοί) = Public Enterprises and\n"
        "  Organisations (state-owned enterprise sector)\n"
        "- Μεσοπρόθεσμο Πλαίσιο Δημοσιονομικής Στρατηγικής (ΜΠΔΣ) = Medium-Term Fiscal\n"
        "  Strategy Framework\n"
        "- Πρόγραμμα Σταθερότητας = Stability Programme (Greece's EU submission)\n"
        "- Πρόγραμμα Οικονομικής Προσαρμογής / Μνημόνιο = Economic Adjustment\n"
        "  Programme / Memorandum (the 2010–2018 bailout programmes; measures from\n"
        "  this period are frequently tied to specific Memorandum commitments —\n"
        "  note this context if the document references it)\n"
        "PARTIES AND PROCEDURE:\n"
        "- φυσικά πρόσωπα = natural persons (individuals); νομικά πρόσωπα = legal\n"
        "  entities (companies)\n"
        "- φορολογούμενος = taxpayer\n"
        "LEGAL REFERENCES (CRITICAL — Greek script format):\n"
        "  ν. NNNN/YYYY = Νόμος (Law) — the primary citation format, e.g. 'ν. 3986/2011'\n"
        "    (note: 'ν.' may appear with or without a space before the number)\n"
        "  άρθρο N / άρθρα N-M = article/articles (e.g. 'άρθρο 38 του ν.3863/2010')\n"
        "  παρ. N = παράγραφος (paragraph), e.g. 'άρθ. 43 παρ. 4α'\n"
        "  πδ NNN/YYYY or Π.Δ. NNN/YYYY = Προεδρικό Διάταγμα (Presidential Decree)\n"
        "  ΦΕΚ [series] NNN/date = Φύλλο Εφημερίδας της Κυβερνήσεως (Government Gazette\n"
        "    issue) — series letters: Α (laws), Β (regulations/decisions), Γ, Δ, etc.\n"
        "    e.g. 'ΦΕΚ 194/Α' or 'ΦΕΚ Β 1454/17.06.11'\n"
        "  Full citation example: 'ν.3852/2010 (Πρόγραμμα Καλλικράτης)' — laws are\n"
        "    sometimes referenced by both number AND a popular/informal name; capture\n"
        "    both if present, as the informal name aids identification in later searches\n"
        "Pre-euro note: Greece adopted the euro in 2001 (cash changeover 2002), one of\n"
        "  the last EU members to do so. Documents 1994–2001 use drachmas (GRD or δρχ).\n"
        "  Fixed conversion rate: €1 = GRD 340.750. Do NOT convert — record original\n"
        "  drachma amount. target_income_type = 'GRD (δραχμές, pre-euro)'"
    ),
    "DNK": (
        "Danish fiscal terminology — CRITICAL: Denmark is NOT in the eurozone and has\n"
        "never adopted the euro. ALL years 1994-2024 use Danish kroner (DKK, written\n"
        "'kr.') — there is no pre/post-euro split as with other countries in this\n"
        "pipeline. Every amount in every Danish source document, for every year, is in\n"
        "kroner. Always set target_income_type to include 'DKK' or 'kr.' — NEVER assume\n"
        "or convert to euros. Amounts are often given in 'mio. kr.' (million kroner)\n"
        "or 'mia. kr.' (billion kroner) for aggregate figures, and plain 'kr.' for\n"
        "individual thresholds.\n"
        "\n"
        "TAXES:\n"
        "- Indkomstskat = income tax; personskat = personal tax (individual income tax,\n"
        "  governed by Personskatteloven — the Personal Tax Act)\n"
        "- Bundskat = bottom-bracket tax (lowest rate, applies to essentially all income)\n"
        "- Topskat = top tax (higher-rate surtax above a threshold — historically the\n"
        "  key redistributive lever in Danish tax reforms; 'topskattegrænsen' = the\n"
        "  top-tax threshold)\n"
        "- Mellemskat = middle tax (an intermediate bracket that existed in some years\n"
        "  between bundskat and topskat — check if applicable for the specific year)\n"
        "- Sundhedsbidrag = health contribution (a former flat-rate income tax component,\n"
        "  phased out ~2018-2019 as part of tax reform)\n"
        "- Arbejdsmarkedsbidrag (AM-bidrag / AMBI) = labour market contribution (8% flat\n"
        "  tax on labour income, deducted before other income tax — introduced 1994)\n"
        "- Selskabsskat = corporate tax\n"
        "- Moms = VAT (Merværdiafgift)\n"
        "- Ejendomsværdiskat = property value tax; grundskyld = land tax (municipal)\n"
        "- Registreringsafgift = vehicle registration tax (historically very high in DK)\n"
        "- Punktafgifter = excise duties (energy/energiafgift, tobacco/tobaksafgift,\n"
        "  alcohol, sugar/sukkerafgift — Denmark has used excise taxes extensively for\n"
        "  health/environmental policy, e.g. the short-lived 'fedtafgift' fat tax 2011-2012)\n"
        "INCOME TAX STRUCTURE:\n"
        "- Personfradrag / bundfradrag = personal allowance / basic deduction (tax-free\n"
        "  threshold — THE key eligibility variable in most Danish tax measures)\n"
        "- Skatteloft = tax ceiling (maximum combined marginal tax rate)\n"
        "- Beskæftigelsesfradrag = employment deduction (in-work tax credit, income-\n"
        "  dependent, a major redistributive tool since ~2004)\n"
        "- Jobfradrag = job deduction (additional in-work credit for low earners)\n"
        "- Satsreguleringsprocent = annual rate-adjustment percentage (used to index\n"
        "  many thresholds and benefit amounts each year — if a measure references this,\n"
        "  the specific year's percentage determines the actual adjusted amount)\n"
        "SOCIAL BENEFITS:\n"
        "- Kontanthjælp = cash assistance (means-tested social assistance/last resort)\n"
        "- Dagpenge = unemployment benefit (contribution-based, via A-kasser/unemployment\n"
        "  insurance funds); sygedagpenge = sickness benefit\n"
        "- Boligstøtte / boligsikring = housing benefit (income-tested); boligydelse =\n"
        "  housing benefit specifically for pensioners\n"
        "- Folkepension = state pension (residence-based, means-tested against other\n"
        "  income via 'pensionstillæg' supplement); førtidspension = disability pension\n"
        "- Børnetilskud = child supplement/allowance (means-tested top-up, distinct from\n"
        "  the universal børneydelse/børnepenge)\n"
        "- SU (Statens Uddannelsesstøtte) = state education grant (means-tested against\n"
        "  parental income for under-20s, otherwise largely universal for students)\n"
        "BUDGET STRUCTURE:\n"
        "- Finanslov / Finansloven = the annual Finance Act (state budget) — enacted by\n"
        "  Folketinget (Parliament). Cited as 'Finansloven for [year]' or 'FL [year]'\n"
        "- Forslag til Finanslov (FFL) = draft/proposed Finance Act (before enactment)\n"
        "- Tillægsbetænkning = Supplementary Committee Report — issued by Finansudvalget\n"
        "  (the Finance Committee) after reviewing the FFL, containing hundreds of\n"
        "  ændringsforslag (amendment proposals) with detailed line-item justifications.\n"
        "  PRIMARY SOURCE for granular measure detail — organised by § N (numbered\n"
        "  ministry chapter, e.g. '§ 15. Socialministeriet') then by konto (account) code\n"
        "  (e.g. '15.51.02' — chapter.section.account, similar in spirit to Finland's\n"
        "  momentti system but Danish, not to be confused)\n"
        "- Bevilling = appropriation; tekstanmærkning = explanatory text note attached\n"
        "  to a specific appropriation line\n"
        "- Dansk Økonomi = biannual report series by Det Økonomiske Råd (the Economic\n"
        "  Council, informally 'De Økonomiske Vismænd'/the Economic Wise Men) — expert\n"
        "  assessment of fiscal policy, useful for cross-checking measure impacts\n"
        "- Konvergensprogram = Convergence Programme — Denmark's EU fiscal submission\n"
        "  (NOTE: Denmark, as a non-euro member with an opt-out, submits a Convergence\n"
        "  Programme, NOT a Stability Programme — this is the correct EU-mandated term\n"
        "  for non-euro states and is not a documentation error)\n"
        "- Nationalt reformprogram = National Reform Programme (EU Europe 2020/Semester\n"
        "  submission, structural reform side)\n"
        "- Finansministeriet = Ministry of Finance; Økonomiministeriet / Erhvervs- og\n"
        "  Vækstministeriet = Ministry of Economic Affairs (name has changed over time)\n"
        "- Folketinget = the Danish Parliament (unicameral)\n"
        "LEGAL REFERENCES (CRITICAL):\n"
        "  Lov nr. NNN af DD. måned YYYY = Law no. NNN of DD month YYYY — the primary\n"
        "    citation format, e.g. 'lov nr. 1091 af 21. december 1994'\n"
        "  Bekendtgørelse nr. NNN af DD. måned YYYY = Executive Order/Statutory\n"
        "    Instrument (secondary legislation implementing a law)\n"
        "  [Navn]loven § N, stk. M = named Act, paragraph N, subsection M\n"
        "    e.g. 'personskattelovens § 20' = section 20 of the Personal Tax Act\n"
        "  Lovforslag nr. L N = Bill number N (precursor to enacted law, as introduced\n"
        "    to Folketinget — e.g. 'lovforslag nr. L 1' is typically the annual FFL)\n"
        "  FT [year], Tillæg A/B/C = Folketingstidende (Parliamentary Record) citation\n"
        "    — less common but appears in older/formal references"
    ),
}

# Fallback for countries not yet in COUNTRY_TERMINOLOGY
_DEFAULT_TERMINOLOGY = (
    "Use standard fiscal terminology for this country. "
    "Identify income thresholds, eligibility criteria, and legal references."
)

def get_country_terminology(country: str) -> str:
    return COUNTRY_TERMINOLOGY.get(country.upper(), _DEFAULT_TERMINOLOGY)


# ─────────────────────────────────────────────────────────────────────────────
# PER-COUNTRY THRESHOLD PHRASES  (used in chunking relevance scoring)
# These are regex patterns that boost the score of document windows
# containing income threshold language. Add entries for new countries.
# ─────────────────────────────────────────────────────────────────────────────
COUNTRY_THRESHOLD_PHRASES: dict[str, list[str]] = {
    "ITA": [
        r"non superiori",
        r"fino a",
        r"inferiori",
        r"oltre",
        r"redditi",
    ],
    "FRA": [
        r"ne d[ée]passant pas",
        r"n.exc[eé]dant pas",
        r"inf[eé]rieur",
        r"dans la limite de",
        r"plafond de",
        r"revenu fiscal",
        r"sous condition de ressources",
        r"tranche",
        r"bar[eè]me",
        r"revenu",
        r"rfr",
    ],
    "ESP": [
        r"no superior(?:es)? a",
        r"inferior(?:es)? a",
        r"no exceda(?:n)? de",
        r"hasta \d",
        r"l[íi]mite de",
        r"base imponible",
        r"base liquidable",
        r"rendimiento",
        r"tramo",
        r"IPREM",
        r"SMI",
        r"renta",
        r"ingresos",
    ],
    "DEU": [
        r"nicht ü+bersteigt",
        r"übersteigt.*nicht",
        r"bis zu \d",
        r"höchstens",
        r"Einkommensgrenze",
        r"Grundfreibetrag",
        r"zu versteuernden Einkommens?",
        r"zvE",
        r"Beitragsbemessungsgrenze",
        r"Arbeitnehmer-Pauschbetrag",
        r"nicht mehr als",
        r"Einkommen",
        r"Jahreseinkommen",
        r"Jahresbrutto",
    ],
    "IRL": [
        r"not exceeding",
        r"income up to",
        r"below the.*threshold",
        r"standard rate band",
        r"rate band ceiling",
        r"exempt(?:ion)? limit",
        r"USC.*exempt",
        r"medical card",
        r"PRSI.*ceiling",
        r"band ceiling",
        r"per annum",
        r"per week",
        r"income limit",
        r"\bIR£",
    ],
    "PRT": [
        r"n[ãa]o superior(?:es)? a",
        r"inferior(?:es)? a",
        r"n[ãa]o exceda(?:m)?",
        r"at[ée] (?:ao? )?(?:limite|montante) de",
        r"rendimento colet[áa]vel",
        r"rendimento bruto",
        r"escal[ãa]o",
        r"sal[áa]rio m[íi]nimo nacional",
        r"\bSMN\b",
        r"condi[çc][ãa]o de recursos",
        r"agregado familiar",
        r"mínimo de exist[êe]ncia",
    ],
    "NLD": [
        r"niet meer dan",
        r"niet hoger dan",
        r"ten hoogste",
        r"tot (?:maximaal|een bedrag van)",
        r"inkomensgrens",
        r"toetsingsinkomen",
        r"drempelinkomen",
        r"verzamelinkomen",
        r"\bWML\b",
        r"minimumloon",
        r"heffingsvrij(?:e)?\s+(?:vermogen|bedrag)",
        r"schijfgrens",
        r"inkomensgrenzen",
    ],
    "BEL": [
        # French
        r"ne (?:dépasse|excède) pas",
        r"n[e']a pas dépassé",
        r"inférieur[e]? à",
        r"plafond de",
        r"dans la limite de",
        r"revenu imposable",
        r"revenus? nets? imposables?",
        # Dutch
        r"niet meer bedraagt dan",
        r"niet overschrijdt",
        r"lager (?:is )?dan",
        r"maximumbedrag van",
        r"binnen de grens van",
        r"belastbaar inkomen",
        r"netto belastbaar inkomen",
    ],
    "AUT": [
        r"nicht überst(?:eigt|iegen)",
        r"bis zu \d",
        r"höchstens",
        r"Einkommensgrenze",
        r"Freigrenze",
        r"Freibetrag",
        r"Geringfügigkeitsgrenze",
        r"Beitragsgrundlage",
        r"Tarifstufe",
        r"Absetzbetrag",
        r"Bruttoeinkommen",
        r"monatlich(?:es)?\s+Einkommen",
    ],
    "FIN": [
        r"ei ylitä",
        r"enintään",
        r"alle \d",
        r"tulorajan?",
        r"tuloraja",
        r"vähennys",
        r"euroa vuodessa",
        r"kuukausitulo",
        r"bruttotulo",
        r"tulojen perusteella",
        r"tuloista riippuvainen",
    ],
    "HEL": [
        r"αφορολόγητο (?:όριο|ποσό)",
        r"μέχρι",
        r"έως",
        r"δεν υπερβαίνει",
        r"άνω των",
        r"κάτω των",
        r"εισόδημα",
        r"εισοδήματα",
        r"κλιμάκιο",
        r"τεκμαρτό εισόδημα",
        r"εισοδηματικ[άό]",
        r"ετήσιο εισόδημα",
    ],
    "DNK": [
        r"ikke overstiger",
        r"under\s+\d",
        r"op til",
        r"højst",
        r"topskattegr[æa]nsen",
        r"personfradrag",
        r"bundfradrag",
        r"indkomstgrundlag",
        r"indt[æa]gtsgrundlag",
        r"[åa]rlig indkomst",
        r"skattepligtig indkomst",
        r"kr\.\s*\d",
    ],
}

def get_threshold_phrases(country: str) -> list[str]:
    """Returns threshold phrase patterns for the given country, falling back to ITA."""
    return COUNTRY_THRESHOLD_PHRASES.get(country.upper(),
                                         COUNTRY_THRESHOLD_PHRASES["ITA"])


# ─────────────────────────────────────────────────────────────────────────────
# PER-COUNTRY INCOME INDICATOR WORDS  (used in extraction.py regex fallback)
# The regex fallback only fires when the source window contains these words,
# preventing spurious income amounts from unrelated fiscal tables.
# ─────────────────────────────────────────────────────────────────────────────
COUNTRY_INCOME_INDICATORS: dict[str, str] = {
    "ITA": r"redditi|reddito|income",
    "FRA": r"revenu|revenus|ressources|income|fiscal|impos|rfr",
    "ESP": r"renta|rentas|ingresos|base imponible|rendimiento|iprem|smi|tributar",
    "DEU": r"Einkommen|Einnahmen|Grundfreibetrag|Beitrag|zvE|Jahresbrutto|Bemessungsgrundlage",
    "IRL": r"income|earnings|threshold|band|exempt|USC|PRSI|IR£|per annum|per week",
    "PRT": r"rendimento|sal[áa]rio|escal[ãa]o|SMN|recursos|agregado|contos|PTE",
    "NLD": r"inkomen|inkomensgr|toetsing|WML|minimumloon|schijf|vermogen|fl\.|NLG|gulden",
    "BEL": r"revenu|revenus|imposable|inkomen|belastbaar|BEF|franc|plafond|grens",
    "AUT": r"Einkommen|Einkünfte|Freigrenze|Freibetrag|Grenze|Beitragsgrundlage|Bruttoeinkommen",
    "FIN": r"tulo|tulot|tuloraja|euroa|palkka|vähennys|ansiotulo|bruttotulo",
    "HEL": r"εισόδημα|εισοδήματα|αφορολόγητο|κλιμάκιο|τεκμήρια|ευρώ|δραχμ",
    "DNK": r"indkomst|indtægt|fradrag|grænsen|kr\.|kroner|topskat|bundskat",
}

def get_income_indicator(country: str) -> str:
    return COUNTRY_INCOME_INDICATORS.get(country.upper(),
                                         COUNTRY_INCOME_INDICATORS["ITA"])


# ─────────────────────────────────────────────────────────────────────────────
# PER-COUNTRY DOCUMENT TYPE HINTS  (injected into extraction prompt)
# Tells Claude what kinds of source documents to expect for this country.
# ─────────────────────────────────────────────────────────────────────────────
COUNTRY_DOC_EXAMPLES: dict[str, str] = {
    "ITA": (
        "- Document A (e.g. DEF) might announce the measure exists\n"
        "- Document B (e.g. NADEF) might contain implementation details (income thresholds!)\n"
        "- Document C (e.g. a law decree) might have the full legal text"
    ),
    "FRA": (
        "- Document A (e.g. RESF or Programme de Stabilité) gives aggregate overview\n"
        "- Document B (e.g. PLF/LFI or PLFSS/LFSS) gives implementation details\n"
        "  including plafonds de ressources and barèmes\n"
        "- Document C (e.g. an IMF report, especially for 1990s years) may give\n"
        "  independent detail on the measure's scope and target population\n"
        "- RESF Excel tables (from 2020+) give concise measure summaries with amounts"
    ),
    "ESP": (
        "- Document A (e.g. IEF — Informe Económico y Financiero, annex to PGE)\n"
        "  gives aggregate overview of the budget and individual measures with amounts\n"
        "- Document B (e.g. PGE tables / Ley de Presupuestos Generales del Estado)\n"
        "  gives the legal text with specific income thresholds (base imponible,\n"
        "  tramos, mínimos personales/familiares) and eligibility criteria\n"
        "- Document C (e.g. Ley de Medidas Fiscales, Administrativas y del Orden Social,\n"
        "  published annually alongside the PGE) contains the detailed reform articles\n"
        "- Document D (e.g. Programa de Estabilidad) gives multi-year fiscal strategy\n"
        "  with measure summaries; useful for cross-checking timing and amounts\n"
        "- IMF Staff Country Reports / OECD Economic Surveys are the best sources\n"
        "  for 1994–1999 years when original Spanish documents may be unavailable;\n"
        "  they describe measures in English with specific eligibility details\n"
        "- For CCAA (Autonomous Community) measures: look for regional budget\n"
        "  documents; note CCAA control the regional tranche of IRPF (~50% of total)"
    ),
    "DEU": (
        "- Document A: Finanzbericht (BMF Annual Financial Report) — the primary source.\n"
        "  Section 1.3 covers spending; Section 1.4.2 (Steuerpolitik) lists every tax reform\n"
        "  with BGBl. citation, income thresholds, and revenue impact. READ THIS FIRST.\n"
        "- Document B: Haushaltsgesetz (annual budget law, BT-Drucksache) — provides the\n"
        "  legal text of appropriations and authorisations; §§ are the key reference points\n"
        "- Document C: Jahresgutachten SVR (Council of Economic Experts annual report) —\n"
        "  gives independent assessment of measures with specific amounts and eligibility\n"
        "- Document D: Stabilitätsprogramm (Germany's EU stability programme update) —\n"
        "  lists consolidation measures with multi-year impacts; good for cross-checking\n"
        "- IMF Staff Country Reports / OECD Economic Surveys Germany — essential for\n"
        "  1994–2001 years; describe measures in English with income thresholds\n"
        "- Important: Germany uses BGBl. I S. [page] for law citation — ALWAYS look for\n"
        "  this format to identify the source law. EStG §§ are for tax measures;\n"
        "  SGB §§ for social insurance; BHO §§ for budget/spending rules\n"
        "- Note: social contribution rates (Beitragssätze) are set annually and affect\n"
        "  ALL employees up to the Beitragsbemessungsgrenze (contribution ceiling)"
    ),
    "IRL": (
        "- Document A: Budget Measures / Tax Policy Changes annex (budget.gov.ie)\n"
        "  This is the primary source. It lists every measure with a one-line description,\n"
        "  yield/cost estimate, and the legal reference (Finance Act section or TCA section).\n"
        "  READ THIS FIRST — it is specific about which groups are targeted.\n"
        "- Document B: Budget Speech (Minister for Finance) — provides context and motivation\n"
        "  for each measure; often includes specific income thresholds and distributional\n"
        "  examples (see Annex: 'Effect of Budget measures on different income earners').\n"
        "  The Annex tables show the tax/USC/PRSI breakdown at each income level.\n"
        "- Document C: Economic and Fiscal Outlook (EFO) — macroeconomic context; useful for\n"
        "  checking the aggregate size of consolidation packages\n"
        "- Document D: Expenditure Report (annual) — details all voted expenditure by\n"
        "  department; essential for spending-side measures (subhead level)\n"
        "- Document E: Stability Programme Update (April each year) — consolidation strategy;\n"
        "  lists measures by year with amounts; good for cross-checking\n"
        "- IMF Staff Country Reports / OECD Economic Surveys Ireland — essential for\n"
        "  1994–2003; describe tax changes in English with specific income thresholds\n"
        "  (e.g. 'standard rate band widened from IR£X to IR£Y for single persons')\n"
        "- Finance Act (annual) — enacted legislation giving legal force; search by section\n"
        "  number from Budget Measures annex; TCA 1997 is the master tax code\n"
        "CRITICAL timing note: Irish Budget is announced in OCTOBER for the following year.\n"
        "  'Budget 2021' was announced October 2020. Measures take effect 1 January of the\n"
        "  announced year. Always check: year of announcement vs year of implementation.\n"
        "Pre-euro note (1994–1998): all amounts in IR£ (Irish pounds). Do NOT convert.\n"
        "  Record original IR£ amounts in target fields with income_type = 'IR£'."
    ),
    "PRT": (
        "- Document A: Orçamento do Estado (OE, annual State Budget law) — the primary\n"
        "  legal source. Contains the full Articles (Artigos) with thresholds, deductions,\n"
        "  and eligibility rules. Search by Código do IRS/IRC/IVA article references.\n"
        "- Document B: Documento de Estratégia Orçamental (DEO) — medium-term fiscal\n"
        "  strategy; contains detailed measure tables with % of GDP impact (Quadro format),\n"
        "  broken into Despesa (spending) and Receita (revenue) sub-measures. EXCELLENT\n"
        "  source for both amounts and target descriptions — check first.\n"
        "- Document C: Programa de Estabilidade e Crescimento (PEC) / Stability Programme —\n"
        "  annual EU submission; similar structure to DEO but with EU-facing framing\n"
        "- Document D: EC Assessment of the Stability Programme — European Commission's\n"
        "  evaluation; useful for cross-checking measure descriptions in English\n"
        "- Document E: PAEF-related documents (2011-2014 only) — Programa de Assistência\n"
        "  Económica e Financeira; measures during this period are often explicitly\n"
        "  tied to PAEF targets/troika requirements — note this context if found\n"
        "- IMF Staff Country Reports / OECD Economic Surveys Portugal — essential for\n"
        "  1994–2000; describe measures in English with specific thresholds\n"
        "- Pre-euro note (1994–2001): Portugal used escudos (PTE) and contos\n"
        "  (1 conto = 1,000 PTE) until physical euro changeover in Feb 2002, though the\n"
        "  euro was the official currency from Jan 1999. Budget documents from 1994-2001\n"
        "  show amounts in contos/escudos — do NOT convert, record original currency.\n"
        "- Key reference unit: 'salário mínimo nacional' (SMN) is frequently used instead\n"
        "  of an absolute euro amount for eligibility (e.g. 'rendimento inferior a 2×SMN').\n"
        "  If only the multiple is given, record it in target_other_criteria; if the SMN\n"
        "  value for that year is stated elsewhere in the document, compute the absolute\n"
        "  amount for target_income_max."
    ),
    "NLD": (
        "- Document A: Belastingplan (Tax Plan, annual legislation) — PRIMARY SOURCE for\n"
        "  tax measures. Structured Artikel by Artikel, each Article amending a specific Wet.\n"
        "  CRITICAL: search for the specific Article and the Wet being amended.\n"
        "  Income thresholds (schijfgrenzen, heffingskortingen amounts) are in the Artikel text.\n"
        "- Document B: Miljoenennota — annual budget memorandum. Contains summary tables\n"
        "  of lastenmaatregelen (tax burden changes) with amounts in € million and\n"
        "  descriptions of each measure. READ THIS for motivation and overview.\n"
        "- Document C: Bijlagen (annexes to Miljoenennota) — contains detailed belasting-\n"
        "  uitgaven (tax expenditure) tables and toeslagen tables. KEY for eligibility:\n"
        "  toeslagen have explicit toetsingsinkomen grens (income ceiling) tables.\n"
        "- Document D: Voorjaarsnota (Spring Update, April/May) — mid-year budget revision;\n"
        "  contains new or revised measures with fiscal impact\n"
        "- Stabiliteitsprogramma — Dutch EU Stability Programme; good for cross-checking\n"
        "  consolidation packages and their composition\n"
        "- IMF Staff Country Reports / OECD Economic Surveys Netherlands — essential for\n"
        "  1994–2001 (pre-euro); describe measures in English with specific thresholds\n"
        "CRITICAL SYSTEM NOTE: Dutch income-tested benefits (toeslagen) are administered\n"
        "  separately from income tax but use the same toetsingsinkomen. Always check both\n"
        "  the income ceiling AND the asset threshold (vermogensgrens) for toeslagen.\n"
        "Pre-euro (1994–2001): amounts in guilders (fl. or NLG).\n"
        "  Fixed conversion rate: €1 = NLG 2.20371. Do NOT convert — record fl. original.\n"
        "  Budget documents use 'f.' or 'fl.' or 'gulden' as currency symbol."
    ),
    "BEL": (
        "- Document A: Exposé Général / Algemene Toelichting — the PRIMARY SOURCE.\n"
        "  Contains the government's synthesis of the budget with dedicated chapters on\n"
        "  tax policy, social policy, employment policy. Text and tables are bilingual\n"
        "  FR/NL (often side-by-side columns in tables, or French then Dutch in prose).\n"
        "  Look at BOTH language versions — one may have more specific numeric detail.\n"
        "- Document B: Feuilleton d'ajustement / Aanpassingsblad — mid-year budget\n"
        "  adjustment; same structure as Exposé Général but for revised figures\n"
        "- Document C: Budget des Voies et Moyens / Rijksmiddelenbegroting — detailed\n"
        "  revenue tables by tax type; useful for confirming amounts but less narrative\n"
        "- Document D: Programme de stabilité / Stabiliteitsprogramma — Belgium's EU\n"
        "  Stability Programme; consolidation measures with amounts\n"
        "- BOSA Reports (2020 only) — Federal Public Service Policy and Support reports;\n"
        "  used specifically for COVID-19 period measures\n"
        "- IMF Staff Country Reports / OECD Economic Surveys Belgium — essential for\n"
        "  1994–1999; describe measures in English with specific thresholds\n"
        "CRITICAL — legal reference lists: many Belgian budget documents include an\n"
        "  annex listing 'Lois et arrêtés royaux' / 'Wetten en koninklijke besluiten'\n"
        "  published during the year, each with a one-paragraph FR and NL summary and\n"
        "  the MB/BS citation with exact date and entry-into-force date. This is often\n"
        "  the most precise source for source_law_identifier — search these annexes.\n"
        "CRITICAL — regionalisation: since the 6th State Reform (2014), several measures\n"
        "  (family allowances, some housing tax benefits) are regionalised — the same\n"
        "  nominal measure may have different amounts in Flanders/Wallonia/Brussels.\n"
        "  If the document shows regional variants, note this in target_geographic.\n"
        "Pre-euro (1994–2001): amounts in Belgian francs (BEF or written as 'F' or 'FB').\n"
        "  Fixed conversion rate: €1 = BEF 40.3399. Do NOT convert — record BEF original."
    ),
    "AUT": (
        "- Document A: Strategiebericht (Strategy Report, post-2013) or Budgetbericht\n"
        "  (Budget Report, pre-2013) — PRIMARY SOURCE. Organised by UG (Untergliederung/\n"
        "  budget chapter). Contains detailed measure tables with multi-year cost estimates\n"
        "  in Mio. € AND narrative descriptions of each measure with amounts/thresholds.\n"
        "  Search sections titled 'Wichtigste...Maßnahmen und Reformen' for measure lists.\n"
        "- Document B: Österreichisches Stabilitätsprogramm — EU Stability Programme;\n"
        "  consolidation packages with amounts, less narrative detail than Strategiebericht\n"
        "- Document C: Bundesfinanzrahmengesetz (BFRG) tables — expenditure ceilings by UG,\n"
        "  useful for confirming amounts but minimal target-population narrative\n"
        "- IMF Staff Country Reports / OECD Economic Surveys Austria — essential for\n"
        "  1994–1999; describe measures in English with specific thresholds\n"
        "IMPORTANT — Austria vs Germany: despite the shared language, do NOT assume German\n"
        "  tax bracket amounts, credit names, or legal citation format apply here. Austria's\n"
        "  BGBl. format (BGBl. I Nr. NN/YYYY) differs from Germany's (BGBl. I S. NNNN) —\n"
        "  always verify which country's document you are reading.\n"
        "Pre-euro (1994–2001): amounts in Austrian Schilling (ATS or öS).\n"
        "  Fixed conversion rate: €1 = ATS 13.7603. Do NOT convert — record ATS original."
    ),
    "FIN": (
        "- Document A: Talousarvioesitys (TAE, Budget Proposal) or Lisätalousarvio (LTA,\n"
        "  Supplementary Budget) — PRIMARY SOURCE. Organised by pääluokka/momentti\n"
        "  (chapter/line-item). Each momentti has a 'Selvitysosa' (explanatory section)\n"
        "  describing the measure, amount, and often the enabling law with (NNNN/YYYY).\n"
        "  Search the Selvitysosa text for eligibility/threshold details.\n"
        "- Document B: Vakausohjelma (Stability Programme) — EU submission; consolidation\n"
        "  measures with amounts, less line-item detail than the budget documents\n"
        "- Document C: Budjettikatsaus (Budget Review, published by VM) — concise annual\n"
        "  summary of the budget's key themes; less granular but good for overview/context\n"
        "- IMF Staff Country Reports / OECD Economic Surveys Finland — essential for\n"
        "  1994–1999; describe measures in English with specific thresholds\n"
        "IMPORTANT — Finnish grammar note: the same law name appears in different\n"
        "  grammatical cases depending on sentence position (e.g. 'laki', 'lain', 'laissa',\n"
        "  'lakiin' are all forms of the same word 'law'). Do NOT treat different\n"
        "  grammatical forms as different laws — always key off the (NNNN/YYYY) citation,\n"
        "  which does not inflect and uniquely identifies the law regardless of case.\n"
        "Pre-euro (1994–1998): amounts in Finnish markka (mk, FIM, or Fmk).\n"
        "  Fixed conversion rate: €1 = FIM 5.94573. Do NOT convert — record markka original."
    ),
    "HEL": (
        "- Document A: Εισηγητική Έκθεση (Explanatory Report) accompanying the annual\n"
        "  Κρατικός Προϋπολογισμός — PRIMARY SOURCE. Written in Greek script throughout.\n"
        "  Organised in numbered Κεφάλαια (Chapters); revenue measures are typically in\n"
        "  Chapter 3 ('ΚΕΦΑΛΑΙΟ 3'), presented as bulleted lists ('•') with amounts.\n"
        "  Read the full bullet text — thresholds and eligibility are usually embedded\n"
        "  in the same sentence as the measure description, not in a separate table.\n"
        "- Document B: Πρόγραμμα Σταθερότητας (Stability Programme) — EU submission;\n"
        "  consolidation measures with amounts, less granular than the Εισηγητική Έκθεση\n"
        "- Document C: Πρόγραμμα Οικονομικής Προσαρμογής / Μνημόνιο documents (2010–2018\n"
        "  only) — Economic Adjustment Programme materials, often bilingual Greek/English\n"
        "  or with an English-language companion document (Troika/institutions reports).\n"
        "  If an English version exists for the same measure, cross-check both.\n"
        "- IMF Staff Country Reports / OECD Economic Surveys Greece — essential for\n"
        "  1994–1999 AND useful throughout 2010–2018 as an English-language complement\n"
        "  to the Greek-language Μνημόνιο documents\n"
        "CRITICAL — Greek script verification: confirm the source text you are reading\n"
        "  renders as proper Greek Unicode characters (Α,Β,Γ,Δ,Ε... and lowercase\n"
        "  α,β,γ,δ,ε...), not as mojibake/garbled symbols or boxes — this indicates an\n"
        "  encoding problem upstream that must be fixed before extraction, not worked\n"
        "  around. Correctly encoded Greek text should be directly readable.\n"
        "Pre-euro (1994–2001): amounts in Greek drachmas (GRD or δρχ). Greece adopted\n"
        "  the euro later than most Eurozone founders (2001, cash 2002).\n"
        "  Fixed conversion rate: €1 = GRD 340.750. Do NOT convert — record drachma original."
    ),
    "DNK": (
        "- Document A: Tillægsbetænkning (Supplementary Committee Report) — PRIMARY\n"
        "  SOURCE for granular measure detail. Organised by § N (ministry chapter) then\n"
        "  by konto/account code (e.g. '15.51.02'). Each ændringsforslag (amendment)\n"
        "  has a short justification paragraph — read this for the measure description,\n"
        "  amount (in kr.), and often a reference to the enabling lov/bekendtgørelse.\n"
        "- Document B: Finansloven (the enacted annual Finance Act) or FFL (Forslag til\n"
        "  Finanslov, the draft version) — the base appropriations document; less\n"
        "  narrative than the Tillægsbetænkning but confirms final approved amounts\n"
        "- Document C: Dansk Økonomi (Economic Council biannual report) — independent\n"
        "  expert assessment; good for cross-checking measure impact estimates and\n"
        "  understanding the broader fiscal policy context/motivation\n"
        "- Document D: Konvergensprogram (Convergence Programme, Denmark's EU\n"
        "  submission — NOT 'Stability Programme', since Denmark is outside the euro)\n"
        "  and Nationalt reformprogram — list consolidation/reform measures with\n"
        "  amounts, useful for cross-checking timing across years\n"
        "- IMF Staff Country Reports / OECD Economic Surveys Denmark — essential for\n"
        "  1994–1999; describe measures in English with specific kroner thresholds\n"
        "CRITICAL — currency: Denmark uses kroner (DKK) for the ENTIRE 1994-2024 period.\n"
        "  There is no pre/post-euro split. Every income threshold and appropriation\n"
        "  amount you extract should have target_income_type noting 'DKK' or 'kr.' —\n"
        "  never assume or silently convert to euros for any year in this dataset.\n"
        "  Large aggregate figures use 'mio. kr.' (millions) or 'mia. kr.' (billions);\n"
        "  individual/household thresholds are usually plain 'kr.'\n"
        "CRITICAL — ministry/account numbering: the '§ N' + konto code system (e.g.\n"
        "  '§ 15.51.02') identifies WHERE in the budget a measure sits, not a legal\n"
        "  article — do not confuse this with a statutory citation. The actual legal\n"
        "  basis, when given, appears separately as 'lov nr. NNN af DD. måned YYYY'."
    ),
}

def get_doc_examples(country: str) -> str:
    return COUNTRY_DOC_EXAMPLES.get(country.upper(), COUNTRY_DOC_EXAMPLES["ITA"])


# ─────────────────────────────────────────────────────────────────────────────
# PER-COUNTRY INCOME THRESHOLD EXAMPLES  (illustrative examples in prompt)
# Help Claude understand how income ceilings are expressed in each country.
# ─────────────────────────────────────────────────────────────────────────────
COUNTRY_INCOME_EXAMPLES: dict[str, str] = {
    # NOTE: every figure below is an ILLUSTRATIVE PLACEHOLDER, chosen to be
    # recognisably round and NOT a real statutory threshold. The examples teach
    # the PATTERN (tiering, currency, monthly vs annual, multiples of a reference
    # amount, pre-euro handling) only. The model must extract the ACTUAL numbers
    # from the source excerpt and must never output these placeholder numbers.
    "ITA": (
        'PATTERN ONLY (placeholder numbers):\n'
        'E.g. "detrazione pari a X euro (per redditi non superiori a 10.000 euro)\n'
        '      e Y euro (per redditi non superiori a 20.000 euro)"\n'
        '→ TWO thresholds: 10,000 and 20,000. Use the HIGHER (20,000) as target_income_max.\n'
        '  income_type = "reddito complessivo" (or the concept named in the text).'
    ),
    "FRA": (
        'PATTERN ONLY (placeholder numbers):\n'
        'E.g. "réduction de X € pour les ménages dont le RFR ne dépasse pas 10 000 €\n'
        '      et de Y € pour ceux dont le RFR ne dépasse pas 20 000 €"\n'
        '→ TWO thresholds: 10,000 and 20,000. Use the HIGHER (20,000) as target_income_max.\n'
        'Also common: "sous condition de ressources (plafond : Z €)"\n'
        '→ target_income_max = Z (the stated figure); income_type = "RFR"\n'
        '  (revenu fiscal de référence).'
    ),
    "ESP": (
        'PATTERN ONLY (placeholder numbers):\n'
        'E.g. "deducción de X € para contribuyentes con rendimientos del trabajo\n'
        '      no superiores a 10.000 € (íntegros), reduciéndose progresivamente\n'
        '      hasta los Y € para rentas entre 10.000 € y 20.000 €"\n'
        '→ TWO thresholds: 10,000 and 20,000. Use the HIGHER (20,000) as target_income_max;\n'
        '  income_type = "rendimientos del trabajo" (employment income).\n'
        'Also common: "con base imponible no superior a Z €"\n'
        '→ target_income_max = Z (the stated figure); income_type = "base imponible".\n'
        'IPREM references: "ingresos inferiores a N veces el IPREM"\n'
        '→ set target_income_max to the absolute euro equivalent ONLY if the euro\n'
        '  figure is stated; otherwise record "Nx IPREM" in target_other_criteria and\n'
        '  leave target_income_max = null. Do NOT compute IPREM from memory.\n'
        'SMI references (pre-2004): same approach as IPREM.'
    ),
    "DEU": (
        'PATTERN ONLY (placeholder numbers):\n'
        'E.g. "Von dem zu versteuernden Einkommen bleibt ein Grundfreibetrag in Höhe\n'
        '      von X € steuerfrei. Für zusammen veranlagte Ehegatten gilt der doppelte\n'
        '      Betrag von 2X €."\n'
        '→ target_income_max = X (single) / 2X (couple), using the figures STATED;\n'
        '  income_type = "zvE".\n'
        'Monthly figures: "Anspruch besteht, wenn das monatliche Bruttoeinkommen M €\n'
        '  nicht übersteigt." → annualise: target_income_max = 12*M (annual);\n'
        '  income_type = "Bruttoeinkommen". Record that the source figure was monthly.\n'
        'Beitragsbemessungsgrenze: a contribution CEILING is NOT a benefit threshold;\n'
        '  target_population = all employees up to the BBG; income_type = "Bruttolohn".\n'
        'DM amounts (pre-1999): record in DM and note target_income_type = "DM".'
    ),
    "IRL": (
        'PATTERN ONLY (placeholder numbers):\n'
        'E.g. "The Standard Rate Band is being widened to X for single persons\n'
        '      and Y for married couples with one income."\n'
        '→ target_income_max = X (single), using the figure STATED; income_type = "gross income".\n'
        'E.g. "USC: incomes not exceeding A are exempt. The 2% rate band ceiling is\n'
        '      being increased from B to C."\n'
        '→ TWO thresholds: A (full exemption) and C (band ceiling). Use the HIGHER (C)\n'
        '  as target_income_max; income_type = "gross income (USC)".\n'
        'E.g. "Medical card holders with income below [figure] qualify for reduced USC."\n'
        '→ target_income_max = the stated figure; target_other_criteria = "medical card holder".\n'
        'Pre-euro (1994–1998), in Irish pounds: record the original IR£ amount,\n'
        '  target_income_type = "IR£ (pre-euro)". Do NOT convert to euros.'
    ),
    "PRT": (
        'PATTERN ONLY (placeholder numbers):\n'
        'E.g. "A dedução é de X euros para rendimentos não superiores a 10.000 euros,\n'
        '      e de Y euros para rendimentos não superiores a 20.000 euros."\n'
        '→ TWO thresholds: 10,000 and 20,000. Use the HIGHER (20,000) as target_income_max;\n'
        '  income_type = "rendimento colectável".\n'
        'SMN-referenced: "rendimento não exceda N vezes o salário mínimo nacional."\n'
        '→ compute N×SMN ONLY if the SMN euro value is stated in the text; otherwise\n'
        '  record "Nx SMN" in target_other_criteria, target_income_type = "multiple of SMN",\n'
        '  and leave target_income_max = null. Do NOT supply the SMN from memory.\n'
        'Pre-euro (1994–2001), in escudos: record the original escudo amount,\n'
        '  target_income_type = "PTE (escudos, pre-euro)". Do NOT convert to euros.'
    ),
    "NLD": (
        'PATTERN ONLY (placeholder numbers):\n'
        'E.g. "De arbeidskorting bedraagt ten hoogste X voor inkomens tot Y. Voor\n'
        '      inkomens boven Y wordt de korting afgebouwd tot nihil bij circa Z."\n'
        '→ target_income_max = Z (where the credit phases out completely), using the\n'
        '  figure STATED; income_type = "belastbaar loon (Box 1)".\n'
        'Toeslagen: "recht op toeslag als het toetsingsinkomen niet meer bedraagt dan\n'
        '  A (alleenstaande) of B (meerpersoons)." → TWO thresholds by household type;\n'
        '  use the HIGHER for the general max; income_type = "toetsingsinkomen".\n'
        'WML reference: "niet meer dan P% WML" → record the absolute amount if stated,\n'
        '  otherwise "P% WML" in target_other_criteria; do NOT compute WML from memory.\n'
        'Pre-euro (1994–2001), in guilders: record the original NLG amount,\n'
        '  target_income_type = "NLG (guilders, pre-euro)". Do NOT convert.'
    ),
    "BEL": (
        'PATTERN ONLY (placeholder numbers):\n'
        'Bilingual FR/NL — the two columns describe ONE measure, not two:\n'
        '  FR: "réduction accordée aux contribuables dont le revenu imposable ne\n'
        '       dépasse pas X euros."\n'
        '  NL: "vermindering toegekend aan belastingplichtigen wiens belastbaar\n'
        '       inkomen niet meer bedraagt dan X euro."\n'
        '→ ONE entry. target_income_max = X (the stated figure);\n'
        '  income_type = "revenu imposable / belastbaar inkomen".\n'
        '  Do NOT create two separate entries for the FR and NL versions.\n'
        'Pre-euro (1994–2001), in Belgian francs: record the original BEF amount,\n'
        '  target_income_type = "BEF (francs, pre-euro)". Do NOT convert.'
    ),
    "AUT": (
        'PATTERN ONLY (placeholder numbers):\n'
        'E.g. "Der Absetzbetrag kann bei einem monatlichen Bruttoeinkommen zwischen\n'
        '      M1 und M2 in voller Höhe geltend gemacht werden."\n'
        '→ target_income_min = M1 (monthly); target_income_max = M2 (monthly),\n'
        '  using the figures STATED; income_type = "monatliches Bruttoeinkommen".\n'
        '  Record that these are MONTHLY figures — do not confuse with annual thresholds\n'
        '  elsewhere in the same document.\n'
        'Geringfügigkeitsgrenze: record the stated monthly figure;\n'
        '  income_type = "Geringfügigkeitsgrenze".\n'
        'Pre-euro (1994–2001), in Schilling: record the original ATS amount,\n'
        '  target_income_type = "ATS (Schilling, pre-euro)". Do NOT convert.'
    ),
    "FIN": (
        'PATTERN ONLY (placeholder numbers):\n'
        'E.g. "Työtulovähennyksen enimmäismäärä on X euroa. Vähennys poistuu kokonaan\n'
        '      noin Y euron vuositulolla."\n'
        '→ target_income_max = Y (where the credit phases out), using the figure STATED;\n'
        '  income_type = "ansiotulo (vuositulo)" (earned annual income).\n'
        'Asumistuki: "tulot eivät ylitä M euroa kuukaudessa." → target_income_max = M\n'
        '  (monthly); income_type = "kuukausitulo (ruokakunta)". "ruokakunta" = household,\n'
        '  record in target_household_type.\n'
        'Pre-euro (1994–1998), in markka: record the original FIM amount,\n'
        '  target_income_type = "FIM (markkaa, pre-euro)". Do NOT convert.'
    ),
    "HEL": (
        'ILLUSTRATIVE EXAMPLE — the figures below are taken from other measures.\n'
        'Never copy them into the output; extract the figures of THIS measure.\n'
        'E.g. "οι νέοι ηλικίας έως και τριάντα (30) ετών, οι συνταξιούχοι άνω των\n'
        '      εξήντα πέντε (65) ετών... να έχουν αφορολόγητο ποσό για εισόδημα\n'
        '      μέχρι εννέα χιλιάδες (9.000) ευρώ."\n'
        '→ target_income_max = 9,000; target_age_max = 30 OR target_age_min = 65\n'
        '  (TWO separate eligible groups — under-30s AND over-65 pensioners — with the\n'
        '  same threshold; note both age criteria in target_other_criteria if only one\n'
        '  age field is available).\n'
        'Tiered per-child example:\n'
        '  "το αφορολόγητο ποσό... αυξάνεται κατά 2.000 ευρώ για κάθε τέκνο από τα\n'
        '   δύο πρώτα... και κατά 3.000 ευρώ για κάθε επόμενο τέκνο"\n'
        '→ Base threshold + per-child increments — record base in target_income_max\n'
        '  and describe the per-child escalation in target_other_criteria.\n'
        'Numbers-in-parentheses convention: Greek legal/budget text often writes a\n'
        '  number in words followed by digits in parentheses, e.g. "τριάντα (30)" or\n'
        '  "εννέα χιλιάδες (9.000)" — always use the parenthesised digit form for the\n'
        '  extracted value.\n'
        'Pre-euro (1994–2001, in Greek drachmas):\n'
        '  "όριο 2.500.000 δραχμών" (GRD)\n'
        '→ target_income_max = 2500000; target_income_type = "GRD (δραχμές, pre-euro)".\n'
        '  Do NOT convert — record the original drachma amount.'
    ),
    "DNK": (
        'ILLUSTRATIVE EXAMPLE — the figures below are taken from other measures.\n'
        'Never copy them into the output; extract the figures of THIS measure.\n'
        'E.g. "Beskæftigelsesfradraget udgør højst 10.100 kr. og indfases gradvist\n'
        '      op til en indkomst på 400.000 kr."\n'
        '→ target_income_max = 400,000; target_income_type = "DKK (kr.), skattepligtig\n'
        '  indkomst"; note the credit CAP (10,100 kr.) separately if relevant to the\n'
        '  measure, distinct from the income threshold itself.\n'
        'Topskat example:\n'
        '  "Topskattegrænsen forhøjes til 531.000 kr. i 2020."\n'
        '→ target_income_min = 531,000 (income ABOVE this threshold is affected, since\n'
        '  topskat is a surtax on income above the ceiling — carefully distinguish\n'
        '  target_income_min [floor above which the measure applies] from\n'
        '  target_income_max [ceiling below which it applies] based on the measure\n'
        '  type: a tax RELIEF for low earners typically sets target_income_max; a\n'
        '  surtax or higher-rate threshold typically sets target_income_min).\n'
        'Applies to ALL years — no pre-euro/post-euro distinction for Denmark:\n'
        '  "personfradraget udgør 46.700 kr." (2023) — target_income_type = "DKK (kr.)"\n'
        '  "personfradraget udgør 33.200 kr." (1996) — target_income_type = "DKK (kr.)"\n'
        '→ Same currency, same type label, for every year 1994–2024. Never label any\n'
        '  Danish year as pre-euro or convert to euros.'
    ),
}

def get_income_example(country: str) -> str:
    return COUNTRY_INCOME_EXAMPLES.get(country.upper(), COUNTRY_INCOME_EXAMPLES["ITA"])


# ─────────────────────────────────────────────────────────────────────────────
# PER-COUNTRY THRESHOLD PHRASE LISTS  (for prompt only — human-readable)
# ─────────────────────────────────────────────────────────────────────────────
COUNTRY_THRESHOLD_PHRASE_LABELS: dict[str, str] = {
    "ITA": '"per redditi non superiori a", "fino a", "inferiori a", "oltre"',
    "FRA": (
        '"ne dépassant pas", "n\'excédant pas", "inférieur à", '
        '"dans la limite de", "plafond de", "sous condition de ressources", '
        '"tranche", "RFR"'
    ),
    "ESP": (
        '"no superior/es a", "inferior/es a", "no exceda/n de", "hasta [amount]", '
        '"límite de", "base imponible", "base liquidable", "rendimiento", '
        '"tramo", "IPREM", "SMI", "renta", "ingresos"'
    ),
    "DEU": (
        '"nicht übersteigt", "bis zu [Betrag] Euro", "höchstens", "Einkommensgrenze", '
        '"Grundfreibetrag", "zu versteuerndes Einkommen / zvE", '
        '"Beitragsbemessungsgrenze", "nicht mehr als", "Jahreseinkommen"'
    ),
    "IRL": (
        '"not exceeding €X / IR£X", "income up to €X", "band ceiling", '
        '"standard rate band", "exempt from income tax", "USC exempt threshold", '
        '"medical card income limit", "per annum", "per week"'
    ),
    "PRT": (
        '"rendimento não superior a", "inferior a", "não exceda", '
        '"até ao limite de", "rendimento colectável", "escalão", '
        '"salário mínimo nacional / SMN", "condição de recursos", "agregado familiar"'
    ),
    "NLD": (
        '"niet meer dan €X", "niet hoger dan €X", "ten hoogste", "tot (maximaal) €X", '
        '"inkomensgrens", "toetsingsinkomen", "drempelinkomen", '
        '"WML", "schijfgrens", "heffingsvrij vermogen"'
    ),
    "BEL": (
        'FR: "ne dépasse pas", "inférieur à", "plafond de", "revenu imposable" | '
        'NL: "niet meer bedraagt dan", "lager dan", "maximumbedrag van", "belastbaar inkomen"'
    ),
    "AUT": (
        '"nicht übersteigt", "bis zu [Betrag] Euro", "höchstens", "Einkommensgrenze", '
        '"Freigrenze", "Freibetrag", "Geringfügigkeitsgrenze", "Tarifstufe", '
        '"monatliches Bruttoeinkommen"'
    ),
    "FIN": (
        '"ei ylitä [määrä] euroa", "enintään", "tuloraja", "euroa vuodessa", '
        '"kuukausitulo", "bruttotulo", "tulojen perusteella"'
    ),
    "HEL": (
        '"αφορολόγητο όριο/ποσό", "μέχρι [ποσό] ευρώ", "έως", "δεν υπερβαίνει", '
        '"άνω/κάτω των ... ετών", "κλιμάκιο", "τεκμαρτό εισόδημα", "ετήσιο εισόδημα"'
    ),
    "DNK": (
        '"ikke overstiger [beløb] kr.", "under/op til [beløb] kr.", "højst", '
        '"topskattegrænsen", "personfradrag", "bundfradrag", "skattepligtig indkomst"'
    ),
}

def get_threshold_phrase_labels(country: str) -> str:
    return COUNTRY_THRESHOLD_PHRASE_LABELS.get(country.upper(),
                                                COUNTRY_THRESHOLD_PHRASE_LABELS["ITA"])


# ─────────────────────────────────────────────────────────────────────────────
# MECHANICAL CONFIDENCE WEIGHTS
# Keys match signal names in validation.compute_mechanical_confidence()
# ─────────────────────────────────────────────────────────────────────────────
CONFIDENCE_WEIGHTS: dict[str, float] = {
    "source_found":        12,
    "law_found":           12,
    "excerpt_found":        8,
    "target_found":        15,
    "specific_criterion":  18,
    "income_numeric":      15,
    "eurostat_mapped":     10,
    "motivation_explicit":  6,
    "claude_confidence":    4,
}  # sum = 100

# ─────────────────────────────────────────────────────────────────────────────
# QUALITY SCORE WEIGHTS  (used in output.py)
# ─────────────────────────────────────────────────────────────────────────────
QUALITY_SCORE_WEIGHTS: dict[str, float] = {
    "target_coverage":     0.25,
    "income_detail":       0.25,
    "eurostat_mapping":    0.20,
    "motivation_explicit": 0.12,
    "source_coverage":     0.10,
    "high_conf_share":     0.08,
}  # sum = 1.00
