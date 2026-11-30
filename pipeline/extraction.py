"""
extraction.py
─────────────────────────────────────────────────────────────────────────────
Sonnet-based document extraction: prompt template, API call, and
post-processing of raw JSON into a clean result dict.

To update the extraction prompt or post-processing logic: edit only this file.
The model name lives in config.MODEL_MAIN.
Country support: add entries to the five country-keyed dicts in config.py;
  no changes needed here.
─────────────────────────────────────────────────────────────────────────────
"""

import re
import json
import anthropic
import tenacity

from config import (
    MODEL_MAIN,
    MOTIVATION_CATEGORIES_TEXT,
    MOTIVATION_TAXONOMY,
    CATEGORY_DEFAULTS,
    get_country_terminology,
    get_income_indicator,
    get_doc_examples,
    get_income_example,
    get_threshold_phrase_labels,
)
from mapping import (
    detect_coicop, encode_expenditure_category, COICOP_ALL, COICOP_UNRESOLVED,
)
from motivation_v2 import (          # motivation v2: secondary, timing, trigger
    INLINE_PROMPT_TEXT as MOTIVATION_V2_PROMPT,
    PROMPT_VERSION as MOTIVATION_V2_VERSION,
    code_motivation_inline,
)
from chunking import (
    extract_law_identifiers,
    find_measure_law_in_table_pages,
)


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT TEMPLATE
# Editing the prompt: change only the string below; nothing else needs updating.
# Country-specific sections are injected at runtime by extract_from_sources():
#   {country_terminology}   ← glossary + legal reference formats
#   {doc_type_hints}        ← what document types to expect
#   {income_threshold_example}  ← worked example of tiered thresholds
#   {threshold_phrases}     ← phrases that signal income ceilings
# ─────────────────────────────────────────────────────────────────────────────

EXTRACTION_PROMPT_TEMPLATE = """
══════════════════════════════════════════
REFERENCE EXAMPLE
══════════════════════════════════════════
{example_text}

══════════════════════════════════════════
MEASURE TO ANALYSE
══════════════════════════════════════════
Country: {country} | Year: {year}
Category: {category1} / {category2}
Fiscal measure (exact AFG col E text): "{measure}"

══════════════════════════════════════════
RELEVANT SOURCE EXCERPT
══════════════════════════════════════════
IMPORTANT: Information about this measure may be split across multiple documents.
{doc_type_hints}
READ ALL DOCUMENT EXCERPTS BELOW. The best information might be in the 2nd or 3rd document.

{source_chunk}

══════════════════════════════════════════
MOTIVATION TAXONOMY
══════════════════════════════════════════
{motivation_categories}

══════════════════════════════════════════
TASK
══════════════════════════════════════════
{country_terminology}

1. FIND the measure in the excerpt and EXTRACT legal references.
   Combine information across multiple documents.

2. TARGET POPULATION — extract ALL eligibility criteria, especially income thresholds.

   INCOME THRESHOLDS (critical):
   Budget documents often present tiered benefits with income ceilings.
   The example below shows the PATTERN only; its numbers are placeholders.
   Extract the ACTUAL figures from the SOURCE EXCERPT above and NEVER output the
   example numbers.
   {income_threshold_example}
   - Extract ONLY a figure that appears in the source excerpt as an income
     ceiling for THIS measure. A number that appears only in a table total, a
     chart axis, a budget aggregate, or a different measure is NOT a threshold.
   - Use the HIGHEST qualifying threshold as target_income_max.
   - Use 0 as target_income_min when only upper bounds appear.
   - Threshold phrases to watch: {threshold_phrases}
   - If the measure is clearly means-tested but the excerpt does NOT state the
     figure, leave target_income_max = null, set target_income_inferred = false,
     and note "means-tested, threshold not in source" in extraction_notes.
     Do NOT supply a value from general knowledge in this field; a separate,
     flagged step handles inferred thresholds downstream.
   - Set target_population_found = true ONLY if specific eligibility criteria exist.
   - Universal measures (no specific eligibility) → target_population_found = false,
     all target fields = null.

3. MOTIVATION — the government's STATED reason.
   - motivation_specific: 2-3 KEY CONCEPTS separated by slashes.
     E.g. "Social support / Housing emergency" or "Fiscal consolidation / EU compliance"
   - motivation_category: SINGLE integer 1-7 from the taxonomy above.
   - Assign from the rationale STATED in the text, at measure level where the
     document gives one, otherwise at package level.
   - Do NOT invent a distributional, redistributive, or political motive that the
     text does not state.
   - ONLY if the text gives no rationale at either level, fall back to the
     instrument category and set extraction_notes = "motivation from instrument".
     The field is non-null by construction, but this fallback is its weakest form
     and must be recorded when used.
{motivation_v2_rules}

Return ONLY valid JSON with no markdown, no comments inside the JSON block:
{{
  "source_document_found": true,
  "source_document_name": "<filename with most details or null>",
  "source_page_reference": "<Page X, Section Y or null>",
  "source_excerpt_original": "<verbatim text with most details, max 2-3 sentences, or null>",
  "source_law_identifier": "<legal reference e.g. Loi n° 2014-1654, DL 90/2014, or null>",

  "target_population_found": true,
  "target_population_summary_en": "<English description or null>",
  "target_age_min": null,
  "target_age_max": null,
  "target_income_min": null,
  "target_income_max": null,
  "target_income_type": "<gross|net|disposable, or the national income concept named in the text, e.g. reddito complessivo / RFR / base imponible / toetsingsinkomen | null>",
  "target_income_inferred": false,
  "target_housing_status": "<homeowner|renter|other|null>",
  "target_employment_status": "<employed|unemployed|self-employed|retired|all|null>",
  "target_household_type": "<description or null>",
  "target_sector": "<description or null>",
  "target_geographic": "<description or null>",
  "target_expenditure": "<description or null>",
  "target_firms": "<description or null>",
  "target_other_criteria": "<benefit tiers or additional criteria or null>",


  "motivation_specific": "<2-3 concepts separated by slashes>",
  "motivation_category": 1,
  "motivation_category_2": null,
  "motivation_timing": 2,
  "motivation_trigger": "NONE",
  "motivation_v2_note": "<max 15 words: which rule decided fields B-D>",

  "extraction_confidence_raw": "<high|medium|low>",
  "extraction_notes": "<max 15 words, empty string if extraction was clean>"
}}
"""


# ─────────────────────────────────────────────────────────────────────────────
# RETRY WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

def _is_retryable(exc) -> bool:
    if isinstance(exc, anthropic.RateLimitError) or (isinstance(exc, anthropic.APIStatusError) and exc.status_code == 529):
        return True
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500:
        return True
    if isinstance(exc, anthropic.APIConnectionError):
        return True
    return False


_retry = tenacity.retry(
    retry=tenacity.retry_if_exception(_is_retryable),
    wait=tenacity.wait_exponential(multiplier=2, min=10, max=300),
    stop=tenacity.stop_after_attempt(8),
    before_sleep=lambda rs: print(
        f"    ⚠  Sonnet retry {rs.attempt_number}/4 — "
        f"{rs.outcome.exception().__class__.__name__}"
    ),
)


@_retry
def _call_api(client: anthropic.Anthropic, messages: list) -> anthropic.types.Message:
    return client.messages.create(
        model=MODEL_MAIN,
        max_tokens=2000,   # +motivation v2 fields
        messages=messages,
    )


# ─────────────────────────────────────────────────────────────────────────────
# FALLBACK: BRUTE-FORCE INCOME/AGE EXTRACTION
# Runs before Claude if possible (inverted priority from v1).
# Also runs after Claude as a safety net.
# ─────────────────────────────────────────────────────────────────────────────

# Common short words that shouldn't be used as search terms.
# Covers Italian, French, and shared English stopwords.
_INCOME_STOPWORDS = {
    # Italian
    'della', 'sulla', 'nelle', 'dalle', 'degli', 'delle',
    'questa', 'quello', 'quale', 'quando', 'dove', 'fatto', 'tutti',
    # French
    'cette', 'celui', 'celle', 'celles', 'ceux', 'comme', 'dont',
    'leurs', 'depuis', 'selon', 'ainsi', 'aussi', 'entre', 'dans',
    'pour', 'avec', 'sans', 'plus', 'moins', 'bien', 'tout', 'tous',
    # Spanish
    'cuyas', 'cuales', 'cuyo', 'dicho', 'dichos', 'dichas', 'dicha',
    'mismo', 'misma', 'mismos', 'mismas', 'aunque', 'desde', 'hasta',
    'entre', 'sobre', 'según', 'segun', 'donde', 'cuando', 'todos',
    'todas', 'otras', 'otros', 'cada', 'este', 'esta', 'estos', 'estas',
    'aquel', 'aquella', 'aquellos', 'aquellas', 'siendo', 'haber',
    # German
    'diese', 'dieser', 'dieses', 'diesem', 'diesen', 'jenes', 'jener',
    'welche', 'welcher', 'welches', 'welchem', 'welchen', 'solche', 'solcher',
    'dabei', 'daher', 'damit', 'danach', 'darauf', 'daraus', 'darüber',
    'davon', 'dazu', 'demge', 'durch', 'einer', 'einem', 'einen', 'eines',
    'hierbei', 'hierfür', 'hierin', 'hierzu', 'hiervon', 'hiernach',
    'insbesondere', 'jedoch', 'bereits', 'sowie', 'soweit', 'sofern',
    'sowohl', 'somit', 'sofern', 'solange', 'sofern', 'worin', 'wobei',
    'worden', 'werden', 'wurden', 'wurde', 'werden', 'hätte', 'könnte',
    'müsste', 'sollte', 'wäre', 'dürfte', 'möchte', 'sollen', 'können',
    # Portuguese
    'destes', 'destas', 'naquele', 'naquela', 'aqueles', 'aquelas',
    'mesmo', 'mesma', 'mesmos', 'mesmas', 'embora', 'desde', 'sobre',
    'segundo', 'onde', 'quando', 'todos', 'todas', 'outras', 'outros',
    'cada', 'este', 'esta', 'estes', 'estas', 'sendo', 'tendo', 'havendo',
    'portanto', 'contudo', 'todavia', 'entretanto', 'porquanto', 'mediante',
    'através', 'perante', 'durante', 'salvo', 'excepto', 'exceto',
    # Dutch
    'deze', 'deze', 'dezen', 'welke', 'welk', 'welks', 'zulke', 'zulk',
    'daarin', 'daarna', 'daartoe', 'daarvoor', 'daardoor', 'daarmee',
    'hierin', 'hierna', 'hiertoe', 'hiervoor', 'hierdoor', 'hiermee',
    'echter', 'bovendien', 'tevens', 'voorts', 'alsmede', 'benevens',
    'tenzij', 'hoewel', 'ofschoon', 'zodat', 'zoals', 'terwijl', 'omdat',
    'wanneer', 'indien', 'mits', 'zolang', 'nadat', 'voordat', 'totdat',
    'worden', 'worden', 'geacht', 'gesteld', 'voorzien', 'bepaald',
    # Finnish (agglutinative — stems/common short function words)
    'tässä', 'siinä', 'niissä', 'näissä', 'joista', 'jotka', 'jonka',
    'kuten', 'koska', 'jotta', 'vaikka', 'mutta', 'sekä', 'sillä',
    'myös', 'vielä', 'jälkeen', 'ennen', 'aikana', 'mukaan', 'kautta',
    'ollut', 'olevat', 'tulee', 'tulevat', 'edellä', 'jäljempänä',
    'kohdalla', 'osalta', 'suhteen', 'perusteella', 'nähden', 'lisäksi',
    # Danish (short function words / prepositions / conjunctions)
    'denne', 'dette', 'disse', 'hvilken', 'hvilket', 'hvilke', 'sådan',
    'derfor', 'derved', 'dertil', 'derved', 'heraf', 'hertil', 'herved',
    'imidlertid', 'endvidere', 'ligeledes', 'desuden', 'endelig',
    'medmindre', 'selvom', 'således', 'mens', 'fordi', 'hvorved',
    'hvornår', 'dersom', 'såfremt', 'inden', 'efter', 'gennem',
    'blevet', 'blive', 'bliver', 'vedrørende', 'ifølge', 'iflg',
    # Greek (short function words / prepositions / conjunctions)
    'αυτός', 'αυτή', 'αυτό', 'αυτών', 'αυτούς', 'εκείνος', 'εκείνη',
    'όπως', 'όταν', 'επειδή', 'καθώς', 'ώστε', 'μόνο', 'επίσης',
    'μεταξύ', 'σχετικά', 'σύμφωνα', 'βάσει', 'πλέον', 'περαιτέρω',
    'ωστόσο', 'ωστε', 'προκειμένου', 'πλαίσιο', 'στόχο', 'δηλαδή',
    'ήδη', 'ακόμα', 'κατά', 'μέσω', 'έναντι', 'πέραν', 'χωρίς',
}


def _regex_extract_income(
    measure: str,
    source_docs: dict[str, str],
    country: str = "ITA",
) -> dict | None:
    """
    Mechanical regex pass over all source documents.
    Returns {target_income_min, target_income_max} or None if nothing found.

    country: controls which income indicator words must appear in the window
             (e.g. "redditi" for ITA, "revenu" for FRA) to reduce false positives.
    """
    terms = [
        w for w in re.findall(r'\b\w{5,}\b', measure)
        if w.lower() not in _INCOME_STOPWORDS
    ][:5]
    if not terms:
        return None

    # Country-specific income indicator: window must contain one of these
    income_indicator = get_income_indicator(country)

    for doc_text in source_docs.values():
        for term in terms:
            for m in list(re.finditer(re.escape(term), doc_text, re.IGNORECASE))[:3]:
                start = max(0, m.start() - 1_500)
                end   = min(len(doc_text), m.end() + 1_500)
                window = doc_text[start:end]

                if not re.search(income_indicator, window, re.IGNORECASE):
                    continue

                # Match euro amounts (works for both ITA and FRA formatting)
                amounts = re.findall(
                    r'(\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{2})?)\s*(?:euro|EUR|€)',
                    window, re.IGNORECASE,
                )
                numbers = []
                for amt in amounts:
                    try:
                        # Normalise: remove thousands separators, fix decimal
                        cleaned = amt.replace(' ', '').replace('.', '').replace(',', '.')
                        numbers.append(float(cleaned))
                    except ValueError:
                        pass

                if numbers:
                    mx = max((n for n in numbers if 1_000 <= n <= 500_000), default=None)
                    if mx:
                        return {"target_income_min": 0, "target_income_max": int(mx)}
    return None


def enrich_with_fallback_numbers(
    measure: str,
    source_docs: dict[str, str],
    extracted: dict,
    country: str = "ITA",
) -> dict:
    """
    If Claude found income-based targeting but did not extract the threshold
    number, attempt a mechanical regex pass to recover it.

    Only fires when BOTH conditions are true:
      1. target_population_found is True  (Claude confirmed income targeting exists)
      2. target_income_max is missing     (Claude missed the specific number)

    Without condition 1, the fallback fires on measures with no income criterion
    at all -- picking up spurious amounts from nearby fiscal tables.
    """
    # Condition 1: Claude must have confirmed income-based targeting exists
    target_found     = extracted.get("target_population_found") is True
    has_income_field = any(
        str(extracted.get(k, "")).strip().lower() not in ("", "na", "null", "none")
        for k in ("target_income_type", "target_income_min", "target_income_max")
    )
    if not (target_found and has_income_field):
        return extracted

    # Condition 2: The specific number is missing
    has_income = extracted.get("target_income_max") not in (None, "NA", "", "null")
    if has_income:
        return extracted

    result = _regex_extract_income(measure, source_docs, country=country)
    if result:
        extracted.update(result)
        extracted["extraction_notes"] = (
            (str(extracted.get("extraction_notes", "")) +
             f" | Fallback income: €{result['target_income_max']}").strip(" | ")
        )
        print(f"      → Fallback income: €{result['target_income_max']}")

    return extracted


# ─────────────────────────────────────────────────────────────────────────────
# POST-PROCESSING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _fix_motivation(data: dict, category1: str, category2: str) -> dict:
    """Guarantees motivation_specific and motivation_category are never null."""
    ms = str(data.get("motivation_specific", "")).lower()
    mc = data.get("motivation_category")

    if not ms or ms in ("na", "null", "none", ""):
        cat_key = (category2 or category1).strip()
        label, code = CATEGORY_DEFAULTS.get(
            cat_key, ("Fiscal adjustment / Budget measures", 1)
        )
        data["motivation_specific"] = label
        data["motivation_category"] = code
        data["extraction_notes"] = (
            (str(data.get("extraction_notes", "")) + " | Motivation inferred").strip(" | ")
        )
    else:
        # Validate the category integer
        try:
            mc_int = int(mc)
            data["motivation_category"] = mc_int if 1 <= mc_int <= 7 else 7
        except (TypeError, ValueError):
            data["motivation_category"] = 7

    return data


def _fix_law_identifier(
    data: dict, measure: str,
    source_docs: dict[str, str], afg_source: str,
    country: str,
) -> dict:
    """Fills source_law_identifier using table-page search, then regex fallback."""
    law = find_measure_law_in_table_pages(measure, source_docs, afg_source, country)
    if law and law != "NA":
        data["source_law_identifier"] = law
        return data

    excerpt = data.get("source_excerpt_original") or ""
    if excerpt not in ("NA", None, "", "null"):
        auto = extract_law_identifiers(str(excerpt), country)
        if auto != "NA":
            data["source_law_identifier"] = auto

    return data


def _truncate_notes(data: dict, max_chars: int = 100) -> dict:
    notes = str(data.get("extraction_notes", ""))
    if len(notes) > max_chars:
        data["extraction_notes"] = notes[:max_chars - 3] + "..."
    return data


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXTRACTION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────


# COICOP detection for indirect tax measures lives in mapping.py
# (detect_coicop); see the resolution rules documented there.

# AFG category1 codes that signal an indirect/expenditure tax.
# ONLY these codes trigger HBS COICOP mapping.
# Do NOT match on category2 keywords -- "Goods and Services" also appears
# as a government expenditure sub-category (capital/current spending),
# which must not receive HBS mapping.
_INDIRECT_CATEGORY_CODES = {'INDT', 'INDT_VAT', 'EXCD', 'EXCISE'}


def _is_indirect_tax(category1: str, category2: str) -> bool:
    """
    True only when AFG category1 explicitly codes an indirect/expenditure tax.
    Matching on category2 keywords like "Goods and Services" is intentionally
    avoided: that label also appears for government spending measures (capital
    expenditure, current expenditure, ministry spending cuts, etc.) which have
    no household expenditure target and must not be mapped to HBS.
    """
    return category1.strip().upper() in _INDIRECT_CATEGORY_CODES


def _detect_coicop(measure, summary):
    """Backward-compatible wrapper: returns the first (code, label) pair."""
    return detect_coicop(measure, summary)[0]


def _fix_expenditure_target(data, category1, category2, measure):
    if not _is_indirect_tax(category1, category2):
        return data
    summary = str(data.get('target_population_summary_en', '') or '')
    cats = detect_coicop(measure, summary)
    code, label = cats[0]
    if code == COICOP_ALL:
        criteria = 'Expenditure-based: all consumption subject to VAT (all HBS COICOP divisions)'
        who = 'all households (general VAT rate change)'
    elif code == COICOP_UNRESOLVED:
        criteria = f'Expenditure-based: {label}; manual review required'
        who = 'consumers of an unidentified expenditure category'
    else:
        names = '; '.join(f'{l} (HBS COICOP {c})' for c, l in cats)
        criteria = f'Expenditure-based: consumers of {names}'
        who = 'all households purchasing ' + ', '.join(l for _, l in cats)
    if not data.get('target_population_found'):
        data['target_population_found'] = True
        data['target_other_criteria'] = criteria
        if not summary.strip():
            data['target_population_summary_en'] = (
                f'{who[0].upper() + who[1:]} -- universal within the expenditure category'
            )
    data['target_expenditure_category'] = encode_expenditure_category(cats)
    return data


def extract_from_sources(
    measure: str,
    category1: str,
    category2: str,
    source_chunk: str,
    example_text: str,
    cached_prefix: list,
    client: anthropic.Anthropic,
    country: str = "ITA",
    year: str = "2014",
    afg_source: str = "NA",
    source_docs: dict[str, str] | None = None,
) -> tuple[dict, dict]:
    """
    Calls Sonnet to extract target population and motivation (primary, secondary,
    timing and trigger: motivation v2) for one measure, in a single call.

    Returns:
        (result_dict, usage_dict)

    result_dict contains all extracted fields plus post-processed law identifier
    and guaranteed non-null motivation fields.
    usage_dict contains token counts for cost tracking.
    """
    source_docs = source_docs or {}

    # ── Build country-specific prompt sections ──────────────────────────────
    country_terminology    = get_country_terminology(country)
    doc_type_hints         = get_doc_examples(country)
    income_threshold_example = get_income_example(country)
    threshold_phrases      = get_threshold_phrase_labels(country)

    user_content = EXTRACTION_PROMPT_TEMPLATE.format(
        example_text=example_text[:2_500],
        country=country,
        year=year,
        category1=category1,
        category2=category2,
        measure=measure,
        source_chunk=source_chunk,
        motivation_categories=MOTIVATION_CATEGORIES_TEXT,
        country_terminology=country_terminology,
        doc_type_hints=doc_type_hints,
        income_threshold_example=income_threshold_example,
        threshold_phrases=threshold_phrases,
        motivation_v2_rules=MOTIVATION_V2_PROMPT,
    )

    messages = [{
        "role": "user",
        "content": cached_prefix + [{"type": "text", "text": user_content}],
    }]

    response = _call_api(client, messages)

    usage = {
        "input":          response.usage.input_tokens,
        "output":         response.usage.output_tokens,
        "cache_creation": getattr(response.usage, "cache_creation_input_tokens", 0),
        "cache_read":     getattr(response.usage, "cache_read_input_tokens",     0),
    }

    raw = re.sub(
        r"^```json\s*|\s*```$", "",
        response.content[0].text.strip(),
        flags=re.MULTILINE,
    )

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"    WARNING: JSON parse error (extraction) — {e}")
        data = {
            "source_document_found":    False,
            "target_population_found":  False,
            "source_law_identifier":    "NA",
            "motivation_specific":      "Fiscal adjustment / Budget measures",
            "motivation_category":      7,
            "extraction_confidence_raw": "low",
            "extraction_notes":         f"JSON error: {str(e)[:60]}",
        }
        # motivation v2 from the deterministic lexicon only (method = 'rule')
        data.update(code_motivation_inline(data, measure, year, country, category1, category2))
        data["motivation_v2_version"] = MOTIVATION_V2_VERSION
        return data, usage

    # Post-processing (order matters)
    data = _fix_motivation(data, category1, category2)
    # motivation v2: reconcile the model's secondary / timing / trigger with the
    # deterministic lexicon and apply the corrections F1-F4 (motivation_v2.py)
    data.update(code_motivation_inline(data, measure, year, country, category1, category2))
    data["motivation_v2_version"] = MOTIVATION_V2_VERSION
    data = _fix_expenditure_target(data, category1, category2, measure)
    data = _fix_law_identifier(data, measure, source_docs, afg_source, country)
    data = _truncate_notes(data)

    return data, usage
