"""
motivation_v2.py
─────────────────────────────────────────────────────────────────────────────
Motivation taxonomy v2: secondary motivation + orthogonal cyclical/structural
timing axis + named trigger.

Second pass over STORED evidence. Does not re-open the extraction: it reads
`source_excerpt_original`, `motivation_specific`, `motivation_category` and
`Measure`, all of which are already in the country files. No PDF is re-read.

v1 fields (`motivation_specific`, `motivation_category`) are never modified.

Three stages
────────────
  Stage 1  rule_classify()        deterministic concept lexicon, free, no API
  Stage 2  llm_classify_batch()   Claude reads the original-language excerpt
  Stage 3  reconcile()            combine, flag disagreements

Usage
─────
    from motivation_v2 import classify_dataframe

    df = classify_dataframe(df, mode="rules")                 # free, offline
    df = classify_dataframe(df, mode="both", client=client)   # full pass

See motivation_v2_codebook.md for the coding rules referenced below as C1..C10
and B1..B5.
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Iterable

# ═════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════

MOTIVATION_TAXONOMY: dict[int, tuple[str, str]] = {
    1: ("Fiscal consolidation",      "reduce deficit/debt (revenue increases, spending cuts)"),
    2: ("Economic expansion",        "boost growth/employment (tax cuts, incentives, stimulus)"),
    3: ("Redistribution",            "help poor/vulnerable, reduce inequality"),
    4: ("Public investment",         "infrastructure/human capital (education, health, R&D)"),
    5: ("Administrative/Regulatory", "efficiency, governance, simplification"),
    6: ("Foreign policy",            "international commitments, peacekeeping"),
    7: ("Other",                     "miscellaneous, unclassifiable, one-off events"),
}

TIMING_TAXONOMY: dict[int, tuple[str, str]] = {
    1: ("Cyclical",   "stated rationale invokes current macroeconomic conditions "
                      "(recession, crisis, collapse in demand, rising unemployment, "
                      "or symmetrically overheating) as the reason to act now"),
    2: ("Structural", "stated rationale invokes an objective independent of current "
                      "conditions (potential output, productivity, competitiveness, "
                      "incentives, human capital, long-run sustainability, deficit/debt "
                      "reduction, EU fiscal rules)"),
    3: ("Neither",    "administrative, technical, indexation, one-off or foreign "
                      "commitment; no timing content"),
    4: ("Non-economic shock", "response to a shock that is not macroeconomic: natural "
                      "disaster, migration inflow, security or military event; the timing "
                      "responds to the event, not to the business cycle"),
    9: ("Unclear",    "a rationale is stated but its timing cannot be read"),
}

TRIGGERS: tuple[str, ...] = (
    "NONE",
    "EU_FISCAL_RULES",
    "EU_IMF_PROGRAMME",
    "FINANCIAL_CRISIS_2008",
    "SOVEREIGN_DEBT_CRISIS",
    "COVID_19",
    "ENERGY_CRISIS",
    "WAR_UKRAINE",
    "NATURAL_DISASTER",
    "MIGRATION_REFUGEE",
    "RECESSION_OTHER",
    "OTHER_SHOCK",
)

# New columns, in output order.
MOTIVATION_V2_COLS: list[str] = [
    "motivation_category_2",
    "motivation_multi",
    "motivation_pair",
    "motivation_timing",
    "motivation_timing_label",
    "motivation_trigger",
    "exog_cycle",
    "exog_distribution",
    "motivation_v2_method",
    "motivation_v2_confidence",
    "motivation_v2_notes",
    "motivation_category_2_rule",   # lenient secondary (rules pass) for robustness checks
    "motivation_v2_review",         # TRUE = flagged for hand review
]

MODEL_V2 = "claude-sonnet-4-6"       # excerpt is original-language; Sonnet reads it better
MODEL_V2_CHEAP = "claude-haiku-4-5-20251001"
BATCH_SIZE = 10                      # measures per API call
API_SLEEP_SECONDS = 0.8
CHECKPOINT_EVERY = 20                # batches
EXCERPT_CHARS = 700                  # chars of excerpt sent per measure


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 1 — DETERMINISTIC RULE PASS
# ═════════════════════════════════════════════════════════════════════════════
#
# The lexicon runs over `motivation_specific`, which the v1 pass records in
# English for every country, so a single English lexicon covers the panel.
# Order matters: more specific patterns must precede broader ones.

def _rx(*words: str) -> re.Pattern:
    """Case-insensitive alternation with soft word boundaries."""
    return re.compile(r"(?<![a-z])(?:" + "|".join(words) + r")(?![a-z])", re.I)


# ── concept → category ───────────────────────────────────────────────────────
# (pattern, category). First match wins, so guards come first.
CONCEPT_LEXICON: list[tuple[re.Pattern, int]] = [

    # ── GUARDS ───────────────────────────────────────────────────────────────
    # "public investment" must beat the bare "investment" incentive pattern.
    (_rx(r"public\s+investment", r"capital\s+(?:expenditure|spending|formation)",
         r"infrastructure\s+investment"), 4),
    # "investment incentive(s)" is a business-support instrument, category 2.
    (_rx(r"investment\s+incentives?", r"investment\s+(?:allowance|credit|deduction)s?"), 2),
    # "tax compliance" / "anti-evasion" is revenue-raising, category 1, not admin.
    (_rx(r"tax\s+compliance", r"(?:tax\s+)?evasion", r"tax\s+fraud", r"tax\s+enforcement",
         r"revenue\s+protection", r"base\s+broadening"), 1),
    # "EU compliance" in the fiscal-rules sense is consolidation, not foreign policy.
    (_rx(r"eu\s+(?:deficit\s+)?compliance", r"maastricht", r"convergence",
         r"stability\s+(?:and\s+growth\s+)?(?:pact|programme|program)",
         r"excessive\s+deficit", r"\bedp\b", r"\bsgp\b", r"fiscal\s+compact",
         r"debt\s+brake", r"eu\s+fiscal\s+rules?", r"budgetary\s+rules?"), 1),
    # "purchasing power" of households is redistribution, not expansion.
    (_rx(r"purchasing\s+power", r"cost\s+of\s+living", r"living\s+standards?",
         r"household\s+income\s+support"), 3),

    # ── 1  FISCAL CONSOLIDATION ──────────────────────────────────────────────
    (_rx(r"fiscal\s+consolidation", r"consolidation", r"deficit\s+\w*\s*reduction",
         r"deficit\s+correction", r"deficit\s+control", r"deficit\s+containment",
         r"debt\s+reduction", r"debt\s+sustainability", r"debt\s+containment",
         r"budget(?:ary)?\s+(?:balance|discipline|savings?|restraint|consolidation|correction)",
         r"fiscal\s+(?:adjustment|discipline|restraint|savings?|sustainability|balance)",
         r"austerity", r"spending\s+review", r"expenditure\s+(?:reduction|restraint|savings?|cuts?|containment|control)",
         r"spending\s+(?:cuts?|reduction|restraint|savings?)",
         r"public\s+expenditure\s+(?:reduction|control|restraint)",
         r"revenue\s+(?:increase|raising|enhancement|acceleration|mobilisation|mobilization|generation)",
         r"revenue\s+measures?", r"tax\s+revenue", r"fiscal\s+revenue",
         r"wage\s+bill\s+(?:reduction|restraint|containment)",
         r"cost\s+containment", r"savings?\s+measures?", r"budget\s+cuts?",
         r"expenditure\s+rationali[sz]ation", r"spending\s+rationali[sz]ation"), 1),

    # ── 2  ECONOMIC EXPANSION ────────────────────────────────────────────────
    (_rx(r"economic\s+(?:expansion|growth|recovery|activity|stimulus|support)",
         r"growth\s+(?:promotion|support|stimulus|enhancement)", r"\bgrowth\b",
         r"employment\s+(?:promotion|support|creation|incentives?|protection|stimulus)",
         r"job\s+(?:creation|retention|preservation|protection|support)",
         r"labour\s+market\s+(?:activation|participation)",
         r"labour\s+(?:cost|tax)\s+reduction", r"labor\s+cost\s+reduction",
         r"competitiveness", r"productivity", r"stimulus", r"demand\s+support",
         r"business\s+(?:support|incentives?|competitiveness)",
         r"firm\s+(?:support|liquidity)", r"enterprise\s+support",
         r"sme\s+support", r"entrepreneurship", r"self\s*-?\s*employment\s+support",
         r"export\s+promotion", r"tourism\s+support", r"sector(?:al)?\s+support",
         r"crisis\s+response", r"economic\s+resilience", r"recovery\s+support",
         r"tax\s+relief", r"tax\s+cuts?", r"tax\s+reduction", r"incentives?"), 2),

    # ── 3  REDISTRIBUTION ────────────────────────────────────────────────────
    (_rx(r"redistribution", r"social\s+(?:support|protection|policy|justice|inclusion|cohesion|assistance|equity)",
         r"welfare\s+(?:support|provision|protection)",
         r"poverty\s*\w*\s*(?:reduction|alleviation|relief)?", r"anti\s*-?\s*poverty",
         r"vulnerable", r"low\s*-?\s*income", r"least\s+well\s*-?\s*off", r"needy",
         r"inequality", r"equity", r"solidarity", r"fairness", r"progressivity",
         r"family\s+(?:support|policy|benefits?)", r"child\s+(?:support|benefits?|poverty)",
         r"pension(?:er)?\s+adequacy", r"minimum\s+income", r"income\s+support",
         r"housing\s+(?:emergency|support|affordability)", r"energy\s+poverty",
         r"disability\s+support", r"care\s+support", r"social\s+safety\s+net"), 3),

    # ── 4  PUBLIC INVESTMENT ─────────────────────────────────────────────────
    (_rx(r"public\s+investment", r"infrastructure", r"transport\s+network",
         r"education(?:al)?\s*\w*", r"schooling", r"training", r"human\s+capital",
         r"health(?:care)?\s*\w*", r"hospital", r"\br\s*&\s*d\b", r"research",
         r"innovation", r"digital(?:isation|ization)?", r"broadband",
         r"green\s+transition", r"climate\s+(?:action|transition|investment)",
         r"energy\s+efficiency", r"renewable", r"decarbonisation", r"decarbonization",
         r"modernisation\s+of\s+infrastructure", r"capital\s+programme",
         r"science", r"university|universities", r"childcare\s+provision"), 4),

    # ── 5  ADMINISTRATIVE / REGULATORY ───────────────────────────────────────
    (_rx(r"administrative\s+(?:efficiency|simplification|reform|burden|rationalisation|rationalization)",
         r"simplification", r"streamlining", r"rationalisation", r"rationalization",
         r"reorganisation", r"reorganization", r"restructuring\s+of\s+administration",
         r"governance", r"public\s+administration", r"public\s+sector\s+reform",
         r"efficiency\s+(?:gains?|improvements?)", r"efficiency",
         r"regulat(?:ory|ion)", r"harmonisation", r"harmonization",
         r"technical\s+(?:adjustment|correction)", r"accounting\s+(?:treatment|reclassification)",
         r"reclassification", r"legal\s+(?:alignment|conformity)",
         r"modernisation\s+of\s+the\s+administration", r"digital\s+government"), 5),

    # ── 6  FOREIGN POLICY ────────────────────────────────────────────────────
    (_rx(r"foreign\s+policy", r"international\s+(?:commitments?|obligations?|cooperation|solidarity|aid)",
         r"development\s+(?:aid|assistance|cooperation)", r"official\s+development",
         r"peacekeeping", r"\bnato\b", r"united\s+nations", r"\bun\s+missions?\b",
         r"military\s+missions?", r"overseas\s+missions?",
         r"eu\s+budget\s+contribution", r"eu\s+own\s+resources",
         r"embassy|embassies", r"diplomatic", r"humanitarian\s+aid"), 6),

    # ── 7  OTHER ─────────────────────────────────────────────────────────────
    (_rx(r"one\s*-?\s*off", r"exceptional\s+item", r"miscellaneous", r"unclassifiable",
         r"court\s+ruling", r"legal\s+settlement", r"arrears", r"litigation",
         r"statistical\s+revision", r"residual"), 7),
]


# ── timing keywords ──────────────────────────────────────────────────────────
CYCLICAL_PAT = _rx(
    r"recession", r"downturn", r"slowdown", r"slump", r"contraction\s+of\s+activity",
    r"crisis", r"emergency", r"anti\s*-?\s*crisis", r"crisis\s+response",
    r"stimulus", r"stabilisation", r"stabilization", r"counter\s*-?\s*cyclical",
    r"countercyclical", r"demand\s+(?:support|stimulus|management)",
    r"sustain(?:ing)?\s+demand", r"boost(?:ing)?\s+demand", r"aggregate\s+demand",
    r"rescue", r"bailout", r"bail\s*-?\s*out", r"relief\s+package",
    r"emergency\s+(?:support|relief|measures?)", r"temporary\s+(?:support|relief)",
    r"rising\s+unemployment", r"unemployment\s+(?:surge|crisis)",
    r"job\s+retention", r"short\s*-?\s*time\s+work", r"furlough", r"lay\s*-?\s*offs?",
    r"overheating", r"excess\s+demand", r"cooling\s+the\s+economy",
    r"inflation\s+(?:relief|shock|surge)", r"cost\s+of\s+living",
    r"pandemic", r"lockdown", r"covid", r"corona",
    r"energy\s+(?:price|bill|cost)\s*\w*\s*(?:shock|crisis|support|relief)?",
    r"liquidity\s+support", r"business\s+continuity", r"business\s+survival",
    r"credit\s+crunch", r"cash\s*-?\s*flow\s+(?:relief|support)", r"liquidity",
    r"economic\s+recovery", r"recovery\s+(?:plan|package|programme|support)",
    r"relaunch", r"rilancio", r"plan\s+de\s+relance", r"konjunktur\w*",
)

STRUCTURAL_PAT = _rx(
    r"structural\s+reform", r"potential\s+(?:growth|output)", r"long\s*-?\s*(?:term|run)",
    r"competitiveness", r"productivity", r"sustainability", r"human\s+capital",
    r"modernisation", r"modernization", r"capital\s+formation",
    r"labour\s+supply", r"labor\s+supply", r"work\s+incentives?", r"activation",
    r"pension\s+reform", r"labour\s+market\s+reform", r"tax\s+reform",
    r"deficit\s+\w*\s*reduction", r"debt\s+reduction", r"fiscal\s+consolidation",
    r"consolidation", r"maastricht", r"convergence", r"stability\s+programme",
    r"excessive\s+deficit", r"fiscal\s+compact", r"debt\s+brake",
    r"green\s+transition", r"digital(?:isation|ization)", r"decarbonisation",
    r"research", r"innovation", r"education", r"infrastructure",
)

# Recovery/resilience plans: triggered by a shock but justified structurally (rule C3).
RRF_PAT = _rx(
    r"recovery\s+and\s+resilience", r"\brrf\b", r"\bngeu\b", r"next\s*generation\s*eu",
    r"\bpnrr\b", r"national\s+recovery\s+plan", r"resilience\s+plan",
)

# Deficit-motivated action is structural by rule C1/C2 even inside a recession.
DEFICIT_PAT = _rx(
    r"deficit\s+\w*\s*(?:reduction|correction|control|containment|target)",
    r"debt\s+(?:reduction|sustainability|containment)",
    r"fiscal\s+consolidation", r"budget(?:ary)?\s+consolidation",
    r"eu\s+(?:deficit\s+)?compliance", r"maastricht", r"convergence",
    r"excessive\s+deficit", r"stability\s+(?:and\s+growth\s+)?(?:pact|programme)",
    r"fiscal\s+compact", r"debt\s+brake",
)

OVERHEATING_PAT = _rx(
    r"overheating", r"excess\s+demand", r"cooling", r"restrain(?:ing)?\s+demand",
    r"dampen(?:ing)?\s+demand", r"curb(?:ing)?\s+demand",
)


# ── trigger patterns, with year windows as guards ────────────────────────────
# (trigger, pattern, (year_min, year_max) or None for no window)
TRIGGER_RULES: list[tuple[str, re.Pattern, tuple[int, int] | None]] = [
    ("COVID_19", _rx(r"covid", r"covid\s*-?\s*19", r"corona(?:virus)?", r"pandemic",
                     r"pandemi\w*", r"lockdown", r"confinement", r"cassa\s+integrazione\s+covid"),
     (2020, 2024)),
    ("ENERGY_CRISIS", _rx(r"energy\s+(?:price|cost|bill)s?", r"electricity\s+prices?",
                          r"gas\s+prices?", r"energy\s+crisis", r"energy\s+poverty",
                          r"caro\s*-?\s*energia", r"cost\s+of\s+living",
                          r"inflation\s+(?:shock|surge|relief|compensation)"),
     (2021, 2024)),
    ("WAR_UKRAINE", _rx(r"ukrain\w*", r"ucrain\w*", r"oekra\w*", r"russian\s+invasion",
                        r"war\s+in\s+ukraine", r"sanctions\s+against\s+russia"),
     (2022, 2024)),
    ("EU_IMF_PROGRAMME", _rx(r"troika", r"memorandum\s+of\s+understanding", r"\bmou\b",
                             r"economic\s+adjustment\s+programme", r"adjustment\s+programme",
                             r"eu\s*[-/]\s*imf", r"imf\s+programme", r"bailout\s+programme",
                             r"financial\s+assistance\s+programme"),
     None),
    ("SOVEREIGN_DEBT_CRISIS", _rx(r"sovereign\s+debt", r"sovereign\s+crisis",
                                  r"bond\s+(?:yields?|spreads?)", r"spread\w*",
                                  r"market\s+(?:pressure|confidence)", r"debt\s+crisis"),
     (2009, 2015)),
    ("FINANCIAL_CRISIS_2008", _rx(r"financial\s+crisis", r"banking\s+crisis",
                                  r"credit\s+crunch", r"bank\s+(?:recapitalisation|recapitalization|rescue|support)",
                                  r"lehman", r"global\s+crisis", r"economic\s+crisis",
                                  r"crisis", r"anti\s*-?\s*cri\w*", r"crisi", r"recession",
                                  r"downturn", r"credit\s+crunch"),
     (2008, 2010)),
    ("MIGRATION_REFUGEE", _rx(r"refugee\w*", r"asylum", r"migration\s+(?:crisis|pressure|flows?)",
                              r"migrant\w*"),
     (2014, 2018)),
    ("NATURAL_DISASTER", _rx(r"earthquake", r"terremoto", r"sisma", r"flood\w*",
                             r"alluvione", r"hurricane", r"storm\s+damage", r"wildfire\w*",
                             r"natural\s+disaster", r"reconstruction\s+after"),
     None),
    ("EU_FISCAL_RULES", _rx(r"maastricht", r"convergence\s+(?:programme|criteria)",
                            r"stability\s+(?:and\s+growth\s+)?(?:pact|programme)",
                            r"excessive\s+deficit\s+procedure", r"\bedp\b", r"\bsgp\b",
                            r"fiscal\s+compact", r"debt\s+brake", r"eu\s+(?:deficit\s+)?compliance",
                            r"eu\s+fiscal\s+rules?", r"budgetary\s+rules?"),
     None),
    ("RECESSION_OTHER", _rx(r"recession", r"downturn", r"slump", r"economic\s+slowdown",
                            r"cyclical\s+weakness"),
     None),
]


def _clean(x: Any) -> str:
    s = "" if x is None else str(x).strip()
    return "" if s.lower() in {"nan", "none", "null", "na", "n/a", "<na>"} else s


def _concepts(motivation_specific: str) -> list[str]:
    """Split the v1 free text into its 2–3 concepts."""
    raw = re.split(r"[/;|]| - ", motivation_specific)
    return [c.strip() for c in raw if c.strip()]


def _concept_category(concept: str) -> int | None:
    for pat, cat in CONCEPT_LEXICON:
        if pat.search(concept):
            return cat
    return None


def _match_trigger(text: str, year: int | None) -> tuple[str, str]:
    """Return (trigger, note). Year windows guard against false positives."""
    for trig, pat, window in TRIGGER_RULES:
        if not pat.search(text):
            continue
        if window and year is not None and not (window[0] <= year <= window[1]):
            # keyword outside its episode window: a generic downturn reference
            if trig in {"FINANCIAL_CRISIS_2008", "SOVEREIGN_DEBT_CRISIS",
                        "COVID_19", "ENERGY_CRISIS", "WAR_UKRAINE", "MIGRATION_REFUGEE"}:
                continue
        return trig, f"trigger:{trig}"
    return "NONE", ""


# v1 labels written by the instrument fallback (CATEGORY_DEFAULTS / "Motivation
# inferred"). They carry no stated rationale, so B2 forbids a secondary and the
# timing cannot be read.
V1_FALLBACK_LABELS = {
    "fiscal adjustment / budget measures",
    "government spending / public services",
    "public investment / infrastructure",
    "social support / welfare spending",
    "tax revenue / direct taxation",
    "tax revenue / indirect taxation",
    "tax revenue / income taxation",
    "tax revenue / corporate taxation",
    "tax revenue / value added tax",
}


def rule_classify(row: dict) -> dict:
    """
    Stage 1. Deterministic classification from `motivation_specific` (English)
    plus the measure text. Never reads the realised business cycle (rule C10).
    """
    spec     = _clean(row.get("motivation_specific"))
    measure  = _clean(row.get("Measure"))
    excerpt  = _clean(row.get("source_excerpt_original"))
    try:
        primary = int(row.get("motivation_category"))
    except (TypeError, ValueError):
        primary = None
    try:
        year = int(row.get("Year"))
    except (TypeError, ValueError):
        year = None

    notes: list[str] = []

    if spec.lower().strip() in V1_FALLBACK_LABELS:
        trigger, tnote = _match_trigger(f"{measure}", year)
        return _finalise(primary, None, 9, trigger, "rule", 30,
                         ["v1 instrument-fallback label: no stated rationale (B2)", tnote])

    # ── B. secondary motivation ──────────────────────────────────────────────
    secondary: int | None = None
    concepts = _concepts(spec)
    cats = [(c, _concept_category(c)) for c in concepts]
    if primary is None:
        # fall back to the first resolvable concept
        for _, cat in cats:
            if cat is not None:
                primary = cat
                notes.append("primary from lexicon (v1 code missing)")
                break
    for concept, cat in cats:
        # category 7 describes a property ("one-off revenue"), not a purpose:
        # the rule pass never assigns it as a secondary; the model may.
        if cat is not None and cat != primary and cat != 7:   # B1, B5
            secondary = cat
            notes.append(f"secondary from concept '{concept[:40]}'")
            break

    # ── C. timing ────────────────────────────────────────────────────────────
    timing_text = f"{spec} || {measure}"
    is_deficit     = bool(DEFICIT_PAT.search(timing_text))
    is_overheating = bool(OVERHEATING_PAT.search(timing_text))
    is_cyclical    = bool(CYCLICAL_PAT.search(timing_text))
    is_structural  = bool(STRUCTURAL_PAT.search(timing_text))
    is_rrf         = bool(RRF_PAT.search(f"{timing_text} || {excerpt}"))

    conf = 60
    if is_overheating:                                   # C6
        timing = 1
        notes.append("C6 overheating -> cyclical")
        conf = 80
    elif is_deficit and not is_overheating:              # C1, C2
        timing = 2
        notes.append("C1/C2 deficit- or rule-driven -> structural")
        conf = 85
    elif is_rrf and (secondary == 4 or primary == 4 or is_structural):   # C3
        timing = 2
        notes.append("C3 recovery-plan capacity spending -> structural")
        conf = 70
    elif is_cyclical:
        timing = 1
        notes.append("cyclical keyword")
        conf = 75
    elif is_structural:
        timing = 2
        notes.append("structural keyword")
        conf = 70
    elif primary in (5, 6, 7):
        timing = 3
        notes.append("administrative/foreign/one-off -> neither")
        conf = 65
    elif primary in (1, 2, 3, 4):
        timing = 2
        notes.append("C7 default: no current-conditions reference -> structural")
        conf = 45
    else:
        timing = 9
        conf = 20

    # ── D. trigger ───────────────────────────────────────────────────────────
    # stated rationale first; the excerpt often mentions an episode only as
    # context, so it is consulted only when the rationale names none.
    trigger, tnote = _match_trigger(f"{spec} || {measure}", year)
    if trigger == "NONE":
        trigger, tnote = _match_trigger(excerpt, year)
        if tnote:
            tnote += " (from excerpt)"
            conf = min(conf, 60)
    if tnote:
        notes.append(tnote)

    return _finalise(primary, secondary, timing, trigger, "rule", conf, notes)


# ═════════════════════════════════════════════════════════════════════════════
# SHARED: assemble the output record
# ═════════════════════════════════════════════════════════════════════════════

def _finalise(primary: int | None, secondary: int | None, timing: int,
              trigger: str, method: str, confidence: int,
              notes: Iterable[str]) -> dict:
    if secondary is not None and primary is not None and int(secondary) == int(primary):
        secondary = None                                   # B5
    if trigger not in TRIGGERS:
        trigger = "OTHER_SHOCK"
    if timing not in TIMING_TAXONOMY:
        timing = 9

    multi = secondary is not None
    if primary is None:
        pair = ""
    elif multi:
        a, b = sorted((int(primary), int(secondary)))
        pair = f"{a}+{b}"
    else:
        pair = str(int(primary))

    return {
        "motivation_category_2":    int(secondary) if secondary is not None else None,
        "motivation_multi":         multi,
        "motivation_pair":          pair,
        "motivation_timing":        int(timing),
        "motivation_timing_label":  TIMING_TAXONOMY[int(timing)][0],
        "motivation_trigger":       trigger,
        "exog_cycle":               int(timing) != 1,
        "exog_distribution":        (primary != 3) and (secondary != 3),
        "motivation_v2_method":     method,
        "motivation_v2_confidence": int(max(0, min(100, confidence))),
        "motivation_v2_notes":      "; ".join(n for n in notes if n)[:300],
        "motivation_category_2_rule": None,
        "motivation_v2_review":     False,
    }


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 2 — MODEL PASS
# ═════════════════════════════════════════════════════════════════════════════

_TAXONOMY_TEXT = "\n".join(
    f"  {k}. {label} — {desc}" for k, (label, desc) in MOTIVATION_TAXONOMY.items()
)
_TIMING_TEXT = "\n".join(
    f"  {k}. {label} — {desc}" for k, (label, desc) in TIMING_TAXONOMY.items()
)

# The codebook block for fields B-D is shared by the two ways of coding:
#   - inline, inside the extraction call (extraction.py), which is the pipeline default;
#   - as a separate pass over stored records (run_motivation_v2.py), used to re-code
#     existing files under a revised codebook.
CODEBOOK_FIELDS_TEXT = f"""FIELD B - motivation_category_2 (integer 1-7, or null)
  The SECOND distinct purpose stated for the measure. Rules:
  B1. Only when the text states a purpose in a DIFFERENT category from the primary.
      A restatement of the primary in other words is NOT a secondary. E.g.
      "Fiscal consolidation / Deficit reduction / EU compliance" -> null, all three
      concepts are category 1.
  B2. NEVER infer it from the instrument. If one purpose only is stated, return null.
  B3. With more than two purposes, return the second-most dominant.
  B4. A purpose given as the REASON outranks one given as an expected consequence;
      a measure-level purpose outranks a package-level one.
  B5. It is never equal to the primary.
  Returning null is the correct answer for most measures. Do not manufacture a second
  purpose to fill the field.

FIELD C - motivation_timing (integer)
{_TIMING_TEXT}
  Adjudication rules:
  C1. Deficit and debt reduction are STRUCTURAL (2), always - even when the deficit
      was opened by a recession. The stated motive is the fiscal position, not the
      stabilisation of output.
  C2. Compliance with EU fiscal rules (Maastricht, SGP, EDP, fiscal compact, national
      debt brake) is STRUCTURAL (2).
  C3. A named shock does NOT by itself make a measure cyclical. Recovery-plan spending
      justified by long-run capacity (digitalisation, green transition, research) is
      STRUCTURAL (2) with a non-NONE trigger.
  C4. Discretionary changes to automatic stabilisers because conditions worsened
      (extending unemployment benefit duration as unemployment rises) are CYCLICAL (1).
  C5. Emergency relief to households is CYCLICAL (1) whatever its category.
  C6. Consolidation enacted to cool an overheating economy is CYCLICAL (1).
  C7. "Boost growth or employment" with NO reference to current conditions and no named
      shock is STRUCTURAL (2).
  C8. A measure presented as part of a package named a stimulus, recovery, rescue or
      anti-crisis plan is CYCLICAL (1), unless C3 applies to that individual measure.
  C10. Read timing from the TEXT ONLY. You are given the year so you can place a named
      episode. You must NOT use your knowledge of whether that year was a recession to
      infer timing. A 2009 measure whose stated rationale is long-run competitiveness is
      STRUCTURAL.
  C11. A response to a NON-ECONOMIC shock (natural disaster, migration inflow,
      terrorism/security event, war-related defence) is code 4, not cyclical: its timing
      responds to the event, not to the business cycle. COVID-19 support to incomes and
      firms remains cyclical (1).
  C12. "Purchasing power support" is NOT emergency relief by itself. Code it cyclical
      only if the text ties it to a current shock (price surge, recession).

FIELD D - motivation_trigger (exactly one of these strings)
  NONE, EU_FISCAL_RULES, EU_IMF_PROGRAMME, FINANCIAL_CRISIS_2008,
  SOVEREIGN_DEBT_CRISIS, COVID_19, ENERGY_CRISIS, WAR_UKRAINE, NATURAL_DISASTER,
  MIGRATION_REFUGEE, RECESSION_OTHER, OTHER_SHOCK
  The named episode the text invokes as the reason to act. NONE when none is named.
  Name an episode only if the TEXT invokes it; do not add one from the year alone,
  and never infer it from "context" when the excerpt is missing.
  FINANCIAL_CRISIS_2008 is the 2008-13 banking/financial crisis only; a generic
  "crisis" in 2020-21 is COVID_19, in 2022-23 an energy/inflation crisis is ENERGY_CRISIS.
  ENERGY_CRISIS is the 2021-23 episode only; earlier oil/heating price spikes are OTHER_SHOCK."""

SYSTEM_PROMPT = f"""You are a fiscal-policy researcher coding a narrative dataset of \
legislated budget measures for 12 European countries, 1994-2024. You are running a \
SECOND coding pass. The primary motivation code is already assigned and is GIVEN TO \
YOU AS FIXED - do not revise it. You assign three additional fields.

MOTIVATION CATEGORIES (1-7)
{_TAXONOMY_TEXT}

{CODEBOOK_FIELDS_TEXT}

The excerpt is verbatim, in the original language of the budget document. Read it.

Return ONLY a JSON array, one object per measure, in the same order, no markdown:
[{{"id": <int>, "secondary": <int|null>, "timing": <int>, "trigger": "<string>",
   "confidence": <int 0-100>, "note": "<max 15 words: which rule decided it>"}}]
"""

# Block injected into the extraction prompt (extraction.py, task 3). The primary
# (motivation_category) is assigned in the same call, so the rules refer to it.
INLINE_PROMPT_TEXT = f"""   - In the same answer, code three further fields from the SAME stated rationale:

{CODEBOOK_FIELDS_TEXT}

   - motivation_v2_note: max 15 words, which of the rules above decided fields B-D."""

PROMPT_VERSION = "motivation v2.1 (C11, C12, trigger windows)"


def build_batch_prompt(rows: list[dict]) -> str:
    parts = []
    for i, r in enumerate(rows):
        excerpt = _clean(r.get("source_excerpt_original"))[:EXCERPT_CHARS]
        parts.append(
            f"--- MEASURE {i} ---\n"
            f"Country: {_clean(r.get('Country'))} | Year: {_clean(r.get('Year'))} | "
            f"Instrument: {_clean(r.get('Category'))} / {_clean(r.get('Components'))}\n"
            f"Measure: {_clean(r.get('Measure'))}\n"
            f"PRIMARY motivation (FIXED, code {_clean(r.get('motivation_category'))}): "
            f"{_clean(r.get('motivation_specific'))}\n"
            f"Source excerpt (original language): {excerpt or '[none]'}"
        )
    return (
        "Code the following measures. Return a JSON array of "
        f"{len(rows)} objects with id 0..{len(rows)-1}.\n\n" + "\n\n".join(parts)
    )


def _parse_batch_response(text: str, n: int) -> list[dict | None]:
    out: list[dict | None] = [None] * n
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return out
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return out
    for obj in data:
        try:
            i = int(obj.get("id"))
        except (TypeError, ValueError):
            continue
        if 0 <= i < n:
            out[i] = obj
    return out


def llm_classify_batch(rows: list[dict], client, model: str = MODEL_V2,
                       max_retries: int = 3) -> list[dict | None]:
    """Stage 2. One API call for up to BATCH_SIZE measures."""
    prompt = build_batch_prompt(rows)
    for attempt in range(max_retries):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=2000,
                system=[{"type": "text", "text": SYSTEM_PROMPT,
                         "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": prompt}],
            )
            return _parse_batch_response(resp.content[0].text, len(rows))
        except Exception as exc:                                   # noqa: BLE001
            if attempt == max_retries - 1:
                print(f"    [v2] batch failed after {max_retries} tries: {exc}")
                return [None] * len(rows)
            time.sleep(2 ** attempt)
    return [None] * len(rows)


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 3 — RECONCILIATION
# ═════════════════════════════════════════════════════════════════════════════

def reconcile(rule_rec: dict, llm_obj: dict | None, primary: int | None) -> dict:
    """
    Where rule and model agree, confidence is high. Where they disagree the model's
    code is kept and the rule's code is recorded, so the disagreement rate is
    measurable and the flagged rows can be reviewed by hand.
    """
    if llm_obj is None:
        rec = dict(rule_rec)
        rec["motivation_category_2_rule"] = rule_rec["motivation_category_2"]
        rec["motivation_v2_method"] = "rule"
        rec["motivation_v2_notes"] = (rec["motivation_v2_notes"] + "; llm unavailable")[:300]
        return rec

    sec_l = llm_obj.get("secondary")
    sec_l = int(sec_l) if isinstance(sec_l, (int, float)) and 1 <= int(sec_l) <= 7 else None
    try:
        tim_l = int(llm_obj.get("timing"))
    except (TypeError, ValueError):
        tim_l = 9
    trg_l = str(llm_obj.get("trigger", "NONE")).strip().upper()
    try:
        conf_l = int(llm_obj.get("confidence", 70))
    except (TypeError, ValueError):
        conf_l = 70

    sec_r = rule_rec["motivation_category_2"]
    tim_r = rule_rec["motivation_timing"]
    trg_r = rule_rec["motivation_trigger"]

    agree_sec = (sec_r == sec_l)
    agree_tim = (tim_r == tim_l)
    agree_trg = (trg_r == trg_l)
    n_agree = sum((agree_sec, agree_tim, agree_trg))

    notes = [str(llm_obj.get("note", ""))[:120]]
    if n_agree == 3:
        method, conf = "rule+llm", min(100, max(conf_l, rule_rec["motivation_v2_confidence"]) + 10)
    else:
        method = "rule/llm-conflict"
        conf = max(20, conf_l - 10 * (3 - n_agree))
        if not agree_sec:
            notes.append(f"rule secondary={sec_r}")
        if not agree_tim:
            notes.append(f"rule timing={tim_r}")
        if not agree_trg:
            notes.append(f"rule trigger={trg_r}")

    out = _finalise(primary, sec_l, tim_l, trg_l, method, conf, notes)
    out["motivation_category_2_rule"] = sec_r
    out["motivation_v2_review"] = (tim_r == 1) != (tim_l == 1)
    return out


# ═════════════════════════════════════════════════════════════════════════════
# DRIVER
# ═════════════════════════════════════════════════════════════════════════════

def _row_key(r: dict) -> str:
    return f"{_clean(r.get('Country'))}|{_clean(r.get('Year'))}|{_clean(r.get('Measure'))[:120]}"


def classify_dataframe(df, mode: str = "rules", client=None,
                       model: str = MODEL_V2, batch_size: int = BATCH_SIZE,
                       checkpoint_path: str | None = None, verbose: bool = True):
    """
    Add the v2 columns to a DataFrame of measures.

    mode = "rules"  deterministic only, no API key needed
    mode = "llm"    model only
    mode = "both"   model, reconciled against the rules (recommended)
    """
    import pandas as pd  # local import so the module works without pandas installed

    if mode not in {"rules", "llm", "both"}:
        raise ValueError("mode must be 'rules', 'llm' or 'both'")
    if mode in {"llm", "both"} and client is None:
        raise ValueError("mode requires an anthropic client")

    records = df.to_dict("records")
    rule_recs = [rule_classify(r) for r in records]

    if mode == "rules":
        out = rule_recs
    else:
        cache: dict[str, dict] = {}
        if checkpoint_path and os.path.exists(checkpoint_path):
            with open(checkpoint_path, encoding="utf-8") as fh:
                cache = json.load(fh)
            if verbose:
                print(f"    [v2] resumed {len(cache)} measures from checkpoint")

        todo = [i for i, r in enumerate(records) if _row_key(r) not in cache]
        n_batches = (len(todo) + batch_size - 1) // batch_size
        for b in range(n_batches):
            idx = todo[b * batch_size:(b + 1) * batch_size]
            rows = [records[i] for i in idx]
            objs = llm_classify_batch(rows, client, model=model)
            for i, obj in zip(idx, objs):
                if obj is not None:
                    cache[_row_key(records[i])] = obj
            if verbose and (b + 1) % 5 == 0:
                print(f"    [v2] batch {b+1}/{n_batches}  ({len(cache)} coded)")
            if checkpoint_path and (b + 1) % CHECKPOINT_EVERY == 0:
                with open(checkpoint_path, "w", encoding="utf-8") as fh:
                    json.dump(cache, fh)
            time.sleep(API_SLEEP_SECONDS)

        if checkpoint_path:
            with open(checkpoint_path, "w", encoding="utf-8") as fh:
                json.dump(cache, fh)

        out = []
        for r, rule_rec in zip(records, rule_recs):
            obj = cache.get(_row_key(r))
            try:
                primary = int(r.get("motivation_category"))
            except (TypeError, ValueError):
                primary = None
            if mode == "llm" and obj is not None:
                sec = obj.get("secondary")
                sec = int(sec) if isinstance(sec, (int, float)) and 1 <= int(sec) <= 7 else None
                out.append(_finalise(primary, sec, int(obj.get("timing", 9)),
                                     str(obj.get("trigger", "NONE")).upper(), "llm",
                                     int(obj.get("confidence", 70)),
                                     [str(obj.get("note", ""))[:120]]))
            else:
                out.append(reconcile(rule_rec, obj, primary))

    add = pd.DataFrame(out, index=df.index)
    add["motivation_category_2"] = add["motivation_category_2"].astype("Int64")
    add["motivation_timing"] = add["motivation_timing"].astype("Int64")
    for c in MOTIVATION_V2_COLS:
        df[c] = add[c]
    return df


# ═════════════════════════════════════════════════════════════════════════════
# REPORTING
# ═════════════════════════════════════════════════════════════════════════════

def print_v2_report(df) -> None:
    import pandas as pd

    n = len(df)
    print(f"\n{'='*70}\nMOTIVATION V2 — {n} measures\n{'='*70}")

    multi = df["motivation_multi"].fillna(False).astype(bool)
    print(f"\nSecondary motivation assigned : {multi.sum():>6} ({multi.mean()*100:5.1f}%)")

    print("\nTiming")
    for code, (label, _) in TIMING_TAXONOMY.items():
        k = (df["motivation_timing"] == code).sum()
        if k:
            print(f"  {code}  {label:<12} {k:>6} ({k/n*100:5.1f}%)")

    print("\nTrigger")
    vc = df["motivation_trigger"].value_counts()
    for k, v in vc.items():
        print(f"  {k:<24} {v:>6} ({v/n*100:5.1f}%)")

    print("\nPrimary x Timing (row %)")
    ct = pd.crosstab(df["motivation_category"], df["motivation_timing"], normalize="index") * 100
    print(ct.round(1).to_string())

    print("\nTop interaction pairs")
    pairs = df.loc[multi, "motivation_pair"].value_counts().head(12)
    for k, v in pairs.items():
        i, j = (int(x) for x in k.split("+"))
        print(f"  {k:<6} {MOTIVATION_TAXONOMY[i][0]:<28} + "
              f"{MOTIVATION_TAXONOMY[j][0]:<28} {v:>5}")

    ex = df["exog_cycle"].fillna(True).astype(bool)
    exd = df["exog_distribution"].fillna(True).astype(bool)
    print(f"\nExogenous to the cycle          : {ex.sum():>6} ({ex.mean()*100:5.1f}%)")
    print(f"Exogenous to the distribution   : {exd.sum():>6} ({exd.mean()*100:5.1f}%)")
    print(f"Doubly exogenous                : {(ex&exd).sum():>6} ({(ex&exd).mean()*100:5.1f}%)")

    if "motivation_v2_method" in df:
        print("\nMethod")
        for k, v in df["motivation_v2_method"].value_counts().items():
            print(f"  {k:<20} {v:>6} ({v/n*100:5.1f}%)")


# ═════════════════════════════════════════════════════════════════════════════
# DETERMINISTIC CORRECTIONS (formerly motivation_v2_postfix.py; shared by the
# inline pipeline and the post-hoc script)
# ═════════════════════════════════════════════════════════════════════════════
#   F1 episode windows for the trigger; F2 non-economic shocks -> timing 4;
#   F3 lenient secondary recovered from the notes; F4 review flag.

NONECON_TRIGGERS = {"NATURAL_DISASTER", "MIGRATION_REFUGEE", "WAR_UKRAINE"}
_BANK_RX   = re.compile(r"bank|banking|resolution|recapitali|financial\s+(sector|stability)|bail", re.I)
_ENERGY_RX = re.compile(r"energ|electric|gas\b|fuel|heating|oil|inflation|cost.of.living|carbur|price", re.I)
_SEC_RX    = re.compile(r"terror|security|defen[cs]e|military|border|extremis", re.I)
_INFER_RX  = re.compile(r"implied|implicit|infer|context|no source text|no text|no excerpt", re.I)


def postfix_record(r: dict) -> dict:
    """
    Apply F1-F4 to one record (a dict with Year, Measure, motivation_specific and the
    v2 columns). Returns the updated v2 fields only. Idempotent.
    """
    def _int(v, default=None):
        try:
            if v is None or (isinstance(v, float) and v != v):
                return default
            return int(float(v))
        except (TypeError, ValueError):
            return default

    yr   = _int(r.get("Year"))
    trg  = _clean(r.get("motivation_trigger")) or "NONE"
    tim  = _int(r.get("motivation_timing"), 9)
    note = _clean(r.get("motivation_v2_notes"))
    text = f"{_clean(r.get('motivation_specific'))} {_clean(r.get('Measure'))} {note}"
    fixes, review = [], False

    # F1 trigger windows
    new = trg
    if trg == "FINANCIAL_CRISIS_2008" and yr and yr > 2013:
        if _BANK_RX.search(text):
            new = trg
        elif yr in (2020, 2021):
            new = "COVID_19"
        elif yr >= 2022 and _ENERGY_RX.search(text):
            new = "ENERGY_CRISIS"
        else:
            new = "OTHER_SHOCK"
    elif trg == "ENERGY_CRISIS" and yr and yr < 2021:
        new = "OTHER_SHOCK"
    elif trg == "COVID_19" and yr and yr < 2020:
        new = "OTHER_SHOCK"
    elif trg == "WAR_UKRAINE":
        if yr and yr < 2022:
            new = "OTHER_SHOCK"
        elif _ENERGY_RX.search(text) and not _SEC_RX.search(text):
            new = "ENERGY_CRISIS"
    if new != trg:
        fixes.append(f"F1 trigger {trg}->{new}")
        trg, review = new, True

    # F2 non-economic shocks
    noneco = trg in NONECON_TRIGGERS or (trg == "OTHER_SHOCK" and _SEC_RX.search(text))
    if noneco and tim in (1, 3, 9):
        fixes.append(f"F2 timing {tim}->4")
        tim = 4

    # F3 lenient secondary
    m = re.search(r"rule secondary=([\d.]+|None|nan|<NA>)", note)
    if m:
        v = m.group(1)
        sec_rule = None if v in ("None", "nan", "<NA>") else int(float(v))
    else:
        sec_rule = _int(r.get("motivation_category_2"))

    # F4 review flag
    m = re.search(r"rule timing=(\d)", note)
    if m and ((int(m.group(1)) == 1) != (tim == 1)):
        review = True
    if (tim == 1 or trg != "NONE") and _INFER_RX.search(note):
        review = True
    if "F1 trigger" in note:
        review = True

    if tim not in TIMING_TAXONOMY:
        tim = 9
    if fixes and "F1" not in note and "F2" not in note:
        note = (note + "; " + "; ".join(fixes)).strip("; ")[:300]
    return {
        "motivation_trigger":         trg,
        "motivation_timing":          tim,
        "motivation_timing_label":    TIMING_TAXONOMY[tim][0],
        "exog_cycle":                 tim != 1,
        "motivation_category_2_rule": sec_rule,
        "motivation_v2_review":       bool(review),
        "motivation_v2_notes":        note,
    }


# ═════════════════════════════════════════════════════════════════════════════
# INLINE CODING (called by extraction.py for every measure)
# ═════════════════════════════════════════════════════════════════════════════

def code_motivation_inline(data: dict, measure: str, year, country: str = "",
                           category1: str = "", category2: str = "") -> dict:
    """
    Complete the v2 motivation fields of one extraction result.

    `data` is the parsed JSON of the extraction call, which (with the v2 prompt)
    carries motivation_category_2, motivation_timing, motivation_trigger and
    motivation_v2_note next to the targeting fields. The model's codes are
    reconciled with the deterministic lexicon (as in the separate pass), the
    corrections F1-F4 are applied, and all MOTIVATION_V2_COLS are returned.
    If the model returned no v2 fields (e.g. JSON error), the lexicon alone codes
    the measure and the method is recorded as 'rule'.
    """
    row = {
        "Country": country, "Year": year, "Measure": measure,
        "Category": category1, "Components": category2,
        "motivation_specific": data.get("motivation_specific"),
        "motivation_category": data.get("motivation_category"),
        "source_excerpt_original": data.get("source_excerpt_original"),
    }
    try:
        primary = int(data.get("motivation_category"))
    except (TypeError, ValueError):
        primary = None

    rule_rec = rule_classify(row)
    if any(k in data for k in ("motivation_timing", "motivation_trigger", "motivation_category_2")):
        llm_obj = {
            "secondary":  data.get("motivation_category_2"),
            "timing":     data.get("motivation_timing"),
            "trigger":    data.get("motivation_trigger") or "NONE",
            "confidence": {"high": 90, "medium": 70, "low": 50}.get(
                              str(data.get("extraction_confidence_raw", "")).lower(), 70),
            "note":       data.get("motivation_v2_note", ""),
        }
        if isinstance(llm_obj["secondary"], str):
            llm_obj["secondary"] = int(llm_obj["secondary"]) if llm_obj["secondary"].strip().isdigit() else None
        rec = reconcile(rule_rec, llm_obj, primary)
        rec["motivation_v2_method"] = rec["motivation_v2_method"].replace("llm", "llm-inline")
    else:
        rec = reconcile(rule_rec, None, primary)

    rec.update(postfix_record({**row, **rec}))
    return rec
