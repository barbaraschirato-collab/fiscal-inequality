"""
chunking.py
─────────────────────────────────────────────────────────────────────────────
Document chunking and legal identifier extraction.

Responsibilities:
  - Score and select the most relevant excerpt per source document
  - Build a multi-document context block for the extraction prompt
  - Extract legal identifiers from text (regex, fully mechanical, country-aware)
  - Parse AFG Source column to map table references → specific laws

No Claude API calls here. To tune relevance scoring: edit only this file.
Country support: add threshold phrases to COUNTRY_THRESHOLD_PHRASES in config.py.
─────────────────────────────────────────────────────────────────────────────
"""

import re
from config import CHUNK_RADIUS, LEGAL_PATTERNS_BY_COUNTRY, get_threshold_phrases


# ─────────────────────────────────────────────────────────────────────────────
# RELEVANCE SCORING AND CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

def _score_window(
    window_text: str,
    full_window: str,
    terms: list[str],
    country: str = "ITA",
) -> float:
    """
    Scores a text window for relevance to a fiscal measure.
    Rewards keyword matches, euro/franc amounts, and country-specific
    income threshold language.

    country: ISO-3 country code (e.g. "ITA", "FRA") — controls which
             threshold phrase patterns boost the score.
    """
    keyword_score = sum(1 for t in terms if t in window_text)

    # Monetary amounts (euros, francs, or bare percentages)
    euro_score = 2.0 * len(re.findall(
        r'\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{2})?\s*(?:euro|EUR|€|franc|FF|%)',
        full_window,
    ))

    # Country-specific threshold language (loaded from config)
    phrases = get_threshold_phrases(country)
    combined_pattern = "|".join(f"(?:{p})" for p in phrases)
    threshold_score = 1.5 * len(re.findall(combined_pattern, full_window, re.IGNORECASE))

    return keyword_score + euro_score + threshold_score


def extract_relevant_chunk(
    full_text: str,
    measure: str,
    radius: int = CHUNK_RADIUS,
    country: str = "ITA",
) -> str:
    """
    Finds the highest-scoring window in `full_text` for the given `measure`
    and returns a labelled excerpt.
    Falls back to the document start if no strong match is found.
    """
    terms = [w.lower() for w in re.findall(r'\b\w{5,}\b', measure)]
    text_lower = full_text.lower()
    best_pos, best_score = -1, 0.0
    step = max(1, radius // 4)

    for pos in range(0, max(1, len(text_lower) - radius), step):
        score = _score_window(
            text_lower[pos: pos + radius],
            full_text[pos: pos + radius],
            terms,
            country=country,
        )
        if score > best_score:
            best_score, best_pos = score, pos

    if best_pos >= 0 and best_score >= 2:
        start = max(0, best_pos - radius // 2)
        end   = min(len(full_text), best_pos + int(radius * 1.5))
        return f"[RELEVANT EXCERPT — score: {best_score:.1f}]\n{full_text[start:end]}"

    return f"[DOCUMENT START — no strong match]\n{full_text[:radius * 2]}"


def _expand_chunk(chunk: str, original_text: str, score: float) -> str:
    """
    For high-scoring chunks, expands the window to ±7 500 chars
    to capture complete sentences and nearby tables.
    """
    preview = chunk[chunk.find("\n") + 1: chunk.find("\n") + 200]
    pos = original_text.find(preview[:100])
    if pos >= 0:
        start = max(0, pos - 3_500)
        end   = min(len(original_text), pos + 7_500)
        return f"[EXPANDED EXCERPT — score: {score:.1f}]\n{original_text[start:end]}"
    return chunk


def build_source_context(
    source_docs: dict[str, str],
    measure: str,
    country: str = "ITA",
) -> str:
    """
    Searches ALL source documents, scores each, and returns labelled excerpts
    from the top-3 most relevant documents (most → least relevant).

    High-relevance documents (score ≥ 5) get an expanded window, ensuring
    that income thresholds split across paragraphs are captured.

    country: ISO-3 code passed down to _score_window for language-aware scoring.
    """
    scored: list[tuple[str, str, float]] = []

    for name, text in source_docs.items():
        chunk = extract_relevant_chunk(text, measure, country=country)
        score_match = re.search(r'score:\s*([\d.]+)', chunk)
        score = float(score_match.group(1)) if score_match else 0.0
        if score >= 5 and "[RELEVANT EXCERPT" in chunk:
            chunk = _expand_chunk(chunk, text, score)
        scored.append((name, chunk, score))

    scored.sort(key=lambda x: x[2], reverse=True)

    parts = [
        f"{'─' * 50}\nDOCUMENT: {name}\n{'─' * 50}\n{chunk}"
        for name, chunk, _ in scored[:3]
    ]
    return "\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# LEGAL IDENTIFIER EXTRACTION  (fully mechanical regex, country-aware)
# ─────────────────────────────────────────────────────────────────────────────

def extract_law_identifiers(text: str, country: str = "ITA") -> str:
    """
    Extracts legal references from text for the given country.

    ITA: returns strings like "DL 90/2014, L 147/2013, Art. 5"
    FRA: returns strings like "Loi n° 2014-1654, Décret n° 2014-321, Article 12"

    Falls back to "NA" if no patterns are found or the country is unknown.
    """
    patterns = LEGAL_PATTERNS_BY_COUNTRY.get(country.upper(), {})
    if not patterns:
        return "NA"

    identifiers: list[str] = []

    if country.upper() == "ITA":
        _extract_ita(text, patterns, identifiers)
    elif country.upper() == "FRA":
        _extract_fra(text, patterns, identifiers)
    elif country.upper() == "ESP":
        _extract_esp(text, patterns, identifiers)
    elif country.upper() == "DEU":
        _extract_deu(text, patterns, identifiers)
    elif country.upper() == "IRL":
        _extract_irl(text, patterns, identifiers)
    elif country.upper() == "PRT":
        _extract_prt(text, patterns, identifiers)
    elif country.upper() == "NLD":
        _extract_nld(text, patterns, identifiers)
    elif country.upper() == "BEL":
        _extract_bel(text, patterns, identifiers)
    elif country.upper() == "AUT":
        _extract_aut(text, patterns, identifiers)
    elif country.upper() == "FIN":
        _extract_fin(text, patterns, identifiers)
    elif country.upper() == "HEL":
        _extract_hel(text, patterns, identifiers)
    elif country.upper() == "DNK":
        _extract_dnk(text, patterns, identifiers)
    else:
        # Generic fallback: try all patterns with their key as prefix
        for key, pattern in patterns.items():
            for m in list(re.finditer(pattern, text))[:3]:
                try:
                    identifiers.append(f"{key.title()} {m.group(1)}/{m.group(2)}")
                except IndexError:
                    identifiers.append(f"{key.title()} {m.group(1)}")

    # Deduplicate preserving order
    seen_all: set[str] = set()
    unique: list[str] = []
    for id_ in identifiers:
        if id_ not in seen_all:
            seen_all.add(id_)
            unique.append(id_)

    return ", ".join(unique) if unique else "NA"


def _extract_ita(text: str, patterns: dict, identifiers: list) -> None:
    """Extract Italian legal references (DL, D.Lgs., Legge, Articolo)."""
    for m in re.finditer(patterns.get("decreto_legge", r"(?!x)x"), text):
        identifiers.append(f"DL {m.group(1)}/{m.group(2)}")

    for m in re.finditer(patterns.get("decreto_legislativo", r"(?!x)x"), text):
        identifiers.append(f"D.Lgs. {m.group(1)}/{m.group(2)}")

    # Legge: skip numbers already captured as DL
    seen = {id_.split()[1] for id_ in identifiers if id_.startswith("DL")}
    for m in re.finditer(patterns.get("legge", r"(?!x)x"), text):
        ny = f"{m.group(1)}/{m.group(2)}"
        if ny not in seen:
            identifiers.append(f"L {ny}")

    for m in list(re.finditer(patterns.get("articolo", r"(?!x)x"), text))[:3]:
        identifiers.append(f"Art. {m.group(1)}")


def _extract_fra(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract French legal references (Loi, Ordonnance, Décret, Article).
    Format: "Loi n° YYYY-NNN" — stored as "Loi n° YYYY-NNN".
    """
    for m in re.finditer(patterns.get("loi", r"(?!x)x"), text):
        identifiers.append(f"Loi n° {m.group(1)}-{m.group(2)}")

    for m in re.finditer(patterns.get("ordonnance", r"(?!x)x"), text):
        identifiers.append(f"Ordonnance n° {m.group(1)}-{m.group(2)}")

    # Décrets: skip numbers already covered by loi (rare but possible)
    seen_nums = {
        f"{m_id.split('n° ')[1]}"
        for m_id in identifiers
        if "n°" in m_id
    }
    for m in re.finditer(patterns.get("decret", r"(?!x)x"), text):
        ny = f"{m.group(1)}-{m.group(2)}"
        if ny not in seen_nums:
            identifiers.append(f"Décret n° {ny}")

    for m in list(re.finditer(patterns.get("article", r"(?!x)x"), text))[:3]:
        identifiers.append(f"Article {m.group(1)}")


def _extract_esp(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract Spanish legal references.

    Priority order (most → least specific):
      1. Real Decreto-ley (RDL) N/YYYY
      2. Real Decreto (RD) N/YYYY
      3. Ley N/YYYY  (skip numbers already captured above)
      4. Artículo N (up to 3)
      5. Disposición adicional/transitoria/final (up to 2)

    Avoids double-capturing the same number when it appears under multiple
    names (e.g. RDL 3/2012 also mentioned as "el decreto").
    """
    seen_nums: set[str] = set()

    # 1. Real Decreto-ley (highest priority — captures both "Real Decreto-ley N/Y" and "RDL N/Y")
    rdl_pattern = patterns.get("real_decreto_ley", r"(?!x)x")
    for m in re.finditer(rdl_pattern, text):
        # Pattern has two alternatives: groups (1,2) or (3,4)
        num  = m.group(1) or m.group(3)
        year = m.group(2) or m.group(4)
        if num and year:
            ny = f"{num}/{year}"
            if ny not in seen_nums:
                seen_nums.add(ny)
                identifiers.append(f"RDL {ny}")

    # 2. Real Decreto  (skip if already covered as RDL)
    rd_pattern = patterns.get("real_decreto", r"(?!x)x")
    for m in re.finditer(rd_pattern, text):
        num  = m.group(1) or m.group(3)
        year = m.group(2) or m.group(4)
        if num and year:
            ny = f"{num}/{year}"
            if ny not in seen_nums:
                seen_nums.add(ny)
                identifiers.append(f"RD {ny}")

    # 3. Ley (skip any N/YYYY already captured)
    ley_pattern = patterns.get("ley", r"(?!x)x")
    for m in re.finditer(ley_pattern, text):
        ny = f"{m.group(1)}/{m.group(2)}"
        if ny not in seen_nums:
            seen_nums.add(ny)
            identifiers.append(f"Ley {ny}")

    # 4. Artículo (up to 3 — avoids flooding with every article number)
    art_pattern = patterns.get("articulo", r"(?!x)x")
    for m in list(re.finditer(art_pattern, text))[:3]:
        art_num = m.group(1) or m.group(2)
        if art_num:
            identifiers.append(f"Art. {art_num}")

    # 5. Disposición adicional / transitoria / final (up to 2)
    disp_pattern = patterns.get("disposicion", r"(?!x)x")
    for m in list(re.finditer(disp_pattern, text))[:2]:
        identifiers.append(f"Disposición {m.group(1).strip()}")


def _extract_deu(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract German legal references.

    Priority order:
      1. BGBl. I S. NNNN  (Bundesgesetzblatt — the canonical law citation)
      2. BT-Drs. N/NNNN   (Bundestag Drucksache — draft law reference)
      3. § N [Law]        (paragraph references — up to 4)
      4. Art. N [GG/law]  (article references — up to 2)
      5. Gesetz vom DATE  (date-only law references — up to 2)

    BGBl. is the key identifier: "BGBl. I S. 2397" uniquely identifies a law.
    Paragraph refs (§§) add precision but are not standalone identifiers.
    """
    seen: set[str] = set()

    # 1. BGBl. I S. NNNN  (most important — uniquely identifies the law)
    bgbl_pattern = patterns.get("bgbl", r"(?!x)x")
    for m in list(re.finditer(bgbl_pattern, text))[:3]:
        ref = f"BGBl. I S. {m.group(1)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 2. BT-Drucksache references
    bt_pattern = patterns.get("bt_drs", r"(?!x)x")
    for m in list(re.finditer(bt_pattern, text))[:2]:
        ref = f"BT-Drs. {m.group(1)}/{m.group(2)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 3. Paragraph (§) references — prefer those with law abbreviation
    para_pattern = patterns.get("paragraph", r"(?!x)x")
    para_count = 0
    for m in re.finditer(para_pattern, text):
        para_num = m.group(1)
        law_abbr = m.group(3) if m.lastindex and m.lastindex >= 3 else None
        if law_abbr:
            ref = f"§ {para_num} {law_abbr}"
        else:
            ref = f"§ {para_num}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)
            para_count += 1
            if para_count >= 4:
                break

    # 4. Article references (Artikel / Art.)
    art_pattern = patterns.get("artikel", r"(?!x)x")
    art_count = 0
    for m in list(re.finditer(art_pattern, text)):
        ref = f"Art. {m.group(1)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)
            art_count += 1
            if art_count >= 2:
                break

    # 5. Gesetz vom DATE (date-style references, up to 2)
    date_pattern = patterns.get("gesetz_date", r"(?!x)x")
    date_count = 0
    for m in list(re.finditer(date_pattern, text))[:2]:
        ref = f"Gesetz vom {m.group(1).strip()}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)
            date_count += 1


def _extract_irl(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract Irish legal references.

    Priority order:
      1. Finance Act YYYY, Section N  (most common budget law reference)
      2. s. N TCA 1997 / Section N TCA  (Taxes Consolidation Act)
      3. Social Welfare Act YYYY / Health Act YYYY
      4. S.I. No. NNN of YYYY  (Statutory Instruments)

    Ireland is English-language so legal references appear clearly in text.
    Key format: "Finance Act 2021, Section 12" or "s. 472BB TCA 1997".
    """
    seen: set[str] = set()

    # 1. Finance Act references (most important)
    fa_pattern = patterns.get("finance_act", r"(?!x)x")
    for m in list(re.finditer(fa_pattern, text))[:4]:
        year = m.group(1)
        section = m.group(2) if m.lastindex and m.lastindex >= 2 and m.group(2) else None
        ref = f"Finance Act {year}" + (f", s. {section}" if section else "")
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 2. TCA section references  (s. 472BB TCA 1997 etc.)
    tca_pattern = patterns.get("tca_section", r"(?!x)x")
    for m in list(re.finditer(tca_pattern, text))[:3]:
        ref = f"s. {m.group(1)} TCA 1997"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 3. Social Welfare Acts
    sw_pattern = patterns.get("sw_act", r"(?!x)x")
    for m in list(re.finditer(sw_pattern, text))[:2]:
        ref = f"Social Welfare Act {m.group(1)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 4. Health Acts
    health_pattern = patterns.get("health_act", r"(?!x)x")
    for m in list(re.finditer(health_pattern, text))[:2]:
        ref = f"Health Act {m.group(1)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 5. Statutory Instruments
    si_pattern = patterns.get("si", r"(?!x)x")
    for m in list(re.finditer(si_pattern, text))[:2]:
        num  = m.group(1) or m.group(3)
        year = m.group(2) or m.group(4)
        if num and year:
            ref = f"S.I. No. {num} of {year}"
            if ref not in seen:
                seen.add(ref)
                identifiers.append(ref)


def _extract_prt(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract Portuguese legal references.

    Priority order:
      1. Decreto-Lei n.º N/YYYY  (decree-law — most common, force of law)
      2. Lei Orgânica n.º N/YYYY  (organic law — constitutional matters)
      3. Lei n.º N/YYYY  (ordinary law — annual Budget Law is typically this)
      4. Portaria n.º N/YYYY  (ministerial order — often sets specific thresholds)
      5. Artigo N.º  (article references — up to 3)

    Portuguese budget-related decrees/laws often carry letter suffixes
    (e.g. "442-C/89", "7-A/2016") which must be preserved in full.
    """
    seen: set[str] = set()

    # 1. Decreto-Lei (highest priority)
    dl_pattern = patterns.get("decreto_lei", r"(?!x)x")
    for m in list(re.finditer(dl_pattern, text))[:4]:
        ref = f"Decreto-Lei n.º {m.group(1)}/{m.group(2)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 2. Lei Orgânica
    lo_pattern = patterns.get("lei_organica", r"(?!x)x")
    for m in list(re.finditer(lo_pattern, text))[:2]:
        ref = f"Lei Orgânica n.º {m.group(1)}/{m.group(2)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 3. Lei (ordinary law — skip if number already seen as Decreto-Lei)
    lei_pattern = patterns.get("lei", r"(?!x)x")
    seen_numbers = {ref.split("n.º ")[1] for ref in seen if "n.º" in ref}
    for m in list(re.finditer(lei_pattern, text))[:3]:
        ny = f"{m.group(1)}/{m.group(2)}"
        if ny not in seen_numbers:
            ref = f"Lei n.º {ny}"
            if ref not in seen:
                seen.add(ref)
                identifiers.append(ref)

    # 4. Portaria (ministerial order)
    portaria_pattern = patterns.get("portaria", r"(?!x)x")
    for m in list(re.finditer(portaria_pattern, text))[:2]:
        ref = f"Portaria n.º {m.group(1)}/{m.group(2)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 5. Artigo (article references, up to 3)
    art_pattern = patterns.get("artigo", r"(?!x)x")
    art_count = 0
    for m in list(re.finditer(art_pattern, text)):
        ref = f"Artigo {m.group(1)}.º"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)
            art_count += 1
            if art_count >= 3:
                break


def _extract_nld(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract Dutch legal references.

    Priority order:
      1. Wet [abbreviated name + year]  (law name — the canonical identifier)
         e.g. "Wet IB 2001", "Wet LB 1964", "Wet Vpb 1969"
      2. artikel N.NN van de Wet [name]  (article within a law)
         e.g. "artikel 8.11 van de Wet inkomstenbelasting 2001"
      3. Stb. YYYY, NNN  (Staatsblad — Official Gazette citation)
      4. TK vergaderjaar YYYY-YYYY, NNNNN, nr. N  (parliamentary document)

    Dutch law articles use dotted numbering: artikel 8.11, artikel 3.127.
    Laws are abbreviated: Wet IB 2001 (inkomstenbelasting), Wet LB 1964 (loonbelasting).
    """
    seen: set[str] = set()

    # 1. Named Wet references (law by name/abbreviation)
    wet_pattern = patterns.get("wet_naam", r"(?!x)x")
    for m in list(re.finditer(wet_pattern, text))[:4]:
        ref = f"Wet {m.group(1).strip()}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 2. Artikel references (with optional law name context)
    art_pattern = patterns.get("artikel", r"(?!x)x")
    art_count = 0
    for m in re.finditer(art_pattern, text):
        art_num = m.group(1)
        law_ctx = m.group(2).strip() if m.lastindex and m.lastindex >= 2 and m.group(2) else None
        if law_ctx:
            ref = f"art. {art_num} {law_ctx}"
        else:
            ref = f"art. {art_num}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)
            art_count += 1
            if art_count >= 4:
                break

    # 3. Staatsblad citations
    stb_pattern = patterns.get("staatsblad", r"(?!x)x")
    for m in list(re.finditer(stb_pattern, text))[:2]:
        ref = f"Stb. {m.group(1)}, {m.group(2)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 4. Kamerstukken (parliamentary documents — cite up to 1 for brevity)
    tk_pattern = patterns.get("kamerstuk", r"(?!x)x")
    for m in list(re.finditer(tk_pattern, text))[:1]:
        ref = f"TK {m.group(1)}, {m.group(2)}, nr. {m.group(3)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)


# French -> Dutch month name mapping, used to normalise dates for FR/NL dedup.
_BEL_MONTHS_FR_TO_NUM = {
    "janvier": "01", "février": "02", "fevrier": "02", "mars": "03", "avril": "04",
    "mai": "05", "juin": "06", "juillet": "07", "août": "08", "aout": "08",
    "septembre": "09", "octobre": "10", "novembre": "11", "décembre": "12", "decembre": "12",
}
_BEL_MONTHS_NL_TO_NUM = {
    "januari": "01", "februari": "02", "maart": "03", "april": "04",
    "mei": "05", "juni": "06", "juli": "07", "augustus": "08",
    "september": "09", "oktober": "10", "november": "11", "december": "12",
}


def _normalise_bel_date(date_str: str) -> str:
    """
    Converts a French or Dutch date string ("5 septembre 2001" / "5 september 2001")
    into a canonical DD-MM-YYYY form so the same date in either language collapses
    to one key for deduplication. Falls back to the lowercased original string
    if the month name isn't recognised (safe no-op).
    """
    parts = date_str.strip().split()
    if len(parts) != 3:
        return date_str.strip().lower()
    day, month_word, year = parts
    month_word_l = month_word.lower()
    month_num = _BEL_MONTHS_FR_TO_NUM.get(month_word_l) or _BEL_MONTHS_NL_TO_NUM.get(month_word_l)
    if not month_num:
        return date_str.strip().lower()
    return f"{day.zfill(2)}-{month_num}-{year}"


def _extract_bel(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract Belgian legal references from bilingual (FR/NL) text.

    Belgian documents cite the SAME law twice — once in French ("loi du...")
    and once in Dutch ("wet van...") — usually with the same date. This function
    deduplicates by DATE (normalised across FR/NL month names via
    _normalise_bel_date) so a bilingual document doesn't produce two identifiers
    for one law.

    Priority order:
      1. loi/wet + MB/BS citation combined (date + gazette reference)
      2. arrêté royal / koninklijk besluit (royal decree) + date
      3. article + CIR92/WIB92 code reference
      4. DOC parliamentary reference

    Output format uses "MB/BS" to signal the citation applies to both language
    versions of the Belgian Official Gazette. The FIRST-seen language spelling
    of the date is kept in the output identifier (whichever appears first in text).
    """
    seen_dates: set[str] = set()

    # 1. loi/wet (law) — extract by date, dedupe FR/NL duplicates of the same date
    loi_pattern = patterns.get("loi_wet", r"(?!x)x")
    for m in list(re.finditer(loi_pattern, text, re.IGNORECASE))[:6]:
        date = m.group(1).strip()
        date_key = _normalise_bel_date(date)
        if date_key not in seen_dates:
            seen_dates.add(date_key)
            identifiers.append(f"Loi/Wet {date}")

    # 2. arrêté royal / koninklijk besluit — separate namespace from loi/wet
    seen_ar_dates: set[str] = set()
    ar_pattern = patterns.get("ar_kb", r"(?!x)x")
    for m in list(re.finditer(ar_pattern, text, re.IGNORECASE))[:4]:
        date = m.group(1).strip()
        date_key = _normalise_bel_date(date)
        if date_key not in seen_ar_dates:
            seen_ar_dates.add(date_key)
            identifiers.append(f"AR/KB {date}")

    # 3. MB/BS gazette citation (attach as standalone if not already captured above)
    mb_pattern = patterns.get("mb_bs", r"(?!x)x")
    mb_dates_seen: set[str] = set()
    for m in list(re.finditer(mb_pattern, text, re.IGNORECASE))[:3]:
        date = m.group(1).strip()
        date_key = _normalise_bel_date(date)
        if date_key not in mb_dates_seen and date_key not in seen_dates and date_key not in seen_ar_dates:
            mb_dates_seen.add(date_key)
            identifiers.append(f"MB/BS {date}")

    # 4. Article + tax code reference (CIR92/WIB92)
    art_pattern = patterns.get("article_code", r"(?!x)x")
    art_count = 0
    seen_articles: set[str] = set()
    for m in re.finditer(art_pattern, text, re.IGNORECASE):
        art_num = m.group(1)
        code = m.group(2) if m.lastindex and m.lastindex >= 2 and m.group(2) else None
        # Normalise CIR92/WIB92 as equivalent (same code, different language)
        if code and ("CIR" in code.upper() or "WIB" in code.upper()):
            ref = f"art. {art_num} CIR92/WIB92"
        elif code:
            ref = f"art. {art_num} ({code.strip()[:30]})"
        else:
            ref = f"art. {art_num}"
        if ref not in seen_articles:
            seen_articles.add(ref)
            identifiers.append(ref)
            art_count += 1
            if art_count >= 3:
                break

    # 5. Parliamentary document reference (DOC NN NNNN/NNN)
    doc_pattern = patterns.get("doc_parl", r"(?!x)x")
    for m in list(re.finditer(doc_pattern, text))[:1]:
        ref = f"DOC {m.group(1)} {m.group(2)}/{m.group(3)}"
        if ref not in identifiers:
            identifiers.append(ref)


def _extract_aut(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract Austrian legal references.

    Priority order:
      1. BGBl. [I/II/III] Nr. NN/YYYY  (the canonical citation — Roman numeral part
         distinguishes laws/regulations/treaties; pre-1997 laws omit the numeral)
      2. § N [Gesetzname]  (paragraph + law abbreviation, e.g. "§ 82 BHG 2013")
      3. Artikel N ÖStP  (article of the Austrian Stability Pact — rare but distinct
         from BGBl-cited laws)
      4. Named short-form law + year (EStG, KStG, ASVG, FLAG, etc.)

    IMPORTANT: Austrian BGBl. format uses Nr./YYYY (issue number/year), NOT
    Germany's S. NNNN (page number) — these must not be confused.
    """
    seen: set[str] = set()

    # 1. BGBl. citations (highest priority)
    bgbl_pattern = patterns.get("bgbl", r"(?!x)x")
    for m in list(re.finditer(bgbl_pattern, text))[:4]:
        part = m.group(1) or ""  # I, II, III, or empty for pre-1997
        nr, year = m.group(2), m.group(3)
        ref = f"BGBl. {part} Nr. {nr}/{year}".replace("  ", " ").strip()
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 2. Paragraph + law name
    para_pattern = patterns.get("paragraph", r"(?!x)x")
    para_count = 0
    for m in re.finditer(para_pattern, text):
        para_num = m.group(1)
        law_name = m.group(3) if m.lastindex and m.lastindex >= 3 else None
        ref = f"§ {para_num} {law_name}" if law_name else f"§ {para_num}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)
            para_count += 1
            if para_count >= 3:
                break

    # 3. Artikel + pact/agreement reference
    art_pattern = patterns.get("artikel", r"(?!x)x")
    for m in list(re.finditer(art_pattern, text))[:2]:
        ref = f"Art. {m.group(1)} {m.group(2)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 4. Named short-form laws (fallback, only if nothing more specific found)
    if not seen:
        gesetz_pattern = patterns.get("gesetz_kurz", r"(?!x)x")
        for m in list(re.finditer(gesetz_pattern, text))[:2]:
            law = m.group(1)
            year = m.group(2) if m.lastindex and m.lastindex >= 2 and m.group(2) else ""
            ref = f"{law} {year}".strip()
            if ref not in seen:
                seen.add(ref)
                identifiers.append(ref)


def _extract_fin(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract Finnish legal references.

    Priority order:
      1. [Law name] (NNNN/YYYY)  — the canonical Finnish citation format: a law name
         (in any grammatical case) immediately followed by (number/year). The
         (number/year) pair is the reliable, case-invariant identifier.
      2. Generic (NNNN/YYYY) not already captured above (catches cases where the
         preceding word wasn't recognised as a law-word due to unusual inflection)
      3. Momentti NN.NN.NN — budget line-item reference (not a legal article, but
         the standard way Finnish budget documents pinpoint a specific measure)
      4. N § — paragraph reference

    Deduplicates by the (NNNN/YYYY) pair itself, since the same law can appear
    multiple times in different grammatical forms within one document.
    """
    seen_numbers: set[str] = set()

    # 1. Law name + (NNNN/YYYY) — primary Finnish citation format
    laki_pattern = patterns.get("laki_numero", r"(?!x)x")
    for m in list(re.finditer(laki_pattern, text))[:6]:
        num, year = m.group(1), m.group(2)
        key = f"{num}/{year}"
        if key not in seen_numbers:
            seen_numbers.add(key)
            identifiers.append(f"laki {key}")

    # 2. Generic (NNNN/YYYY) fallback — catches citations the laki_numero pattern missed
    generic_pattern = patterns.get("numero_vuosi", r"(?!x)x")
    for m in list(re.finditer(generic_pattern, text))[:6]:
        num, year = m.group(1), m.group(2)
        key = f"{num}/{year}"
        if key not in seen_numbers:
            seen_numbers.add(key)
            identifiers.append(f"laki {key}")

    # 3. Momentti (budget line item — distinct namespace, always included if found)
    momentti_pattern = patterns.get("momentti", r"(?!x)x")
    for m in list(re.finditer(momentti_pattern, text))[:2]:
        ref = f"momentti {m.group(1)}.{m.group(2)}.{m.group(3)}"
        if ref not in identifiers:
            identifiers.append(ref)

    # 4. Paragraph (§) reference — only if no law citation found (avoids noise)
    if not seen_numbers:
        pykala_pattern = patterns.get("pykala", r"(?!x)x")
        for m in list(re.finditer(pykala_pattern, text))[:3]:
            ref = f"{m.group(1)} §"
            if ref not in identifiers:
                identifiers.append(ref)


def _extract_hel(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract Greek legal references from Greek-script text.

    Priority order:
      1. ν. NNNN/YYYY (Νόμος/Law) — the primary and most common citation format
      2. πδ NNN/YYYY (Προεδρικό Διάταγμα/Presidential Decree)
      3. ΦΕΚ [series] NNN — Government Gazette issue reference (attached as
         supporting citation, not a standalone law identifier)
      4. άρθρο N (+ παρ. N if present) — article/paragraph reference

    All regex patterns operate on Greek Unicode script directly (Α-Ω, α-ω,
    with tonos-accented vowels άέήίόύώ). Python 3's re module handles Greek
    word characters and word boundaries correctly by default — no special
    encoding handling needed here beyond ensuring the source text itself was
    decoded as UTF-8 upstream (see loaders.py / file reading — this function
    assumes correctly decoded Greek text is passed in).
    """
    seen: set[str] = set()

    # 1. ν. NNNN/YYYY (Νόμος — law)
    nomos_pattern = patterns.get("nomos", r"(?!x)x")
    for m in list(re.finditer(nomos_pattern, text))[:5]:
        ref = f"ν. {m.group(1)}/{m.group(2)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 2. πδ NNN/YYYY (Προεδρικό Διάταγμα — presidential decree)
    pd_pattern = patterns.get("proedriko", r"(?!x)x")
    for m in list(re.finditer(pd_pattern, text))[:2]:
        ref = f"π.δ. {m.group(1)}/{m.group(2)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 3. ΦΕΚ reference (Government Gazette — supporting citation)
    fek_pattern = patterns.get("fek", r"(?!x)x")
    for m in list(re.finditer(fek_pattern, text))[:2]:
        series = m.group(1) or ""
        num = m.group(2)
        year = m.group(3) if m.lastindex and m.lastindex >= 3 and m.group(3) else ""
        ref = f"ΦΕΚ {series} {num}".replace("  ", " ").strip()
        if year:
            ref += f"/{year}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 4. άρθρο (+ παρ.) — article/paragraph, up to 3
    art_pattern = patterns.get("arthro", r"(?!x)x")
    art_count = 0
    for m in list(re.finditer(art_pattern, text)):
        ref = f"άρθρο {m.group(1)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)
            art_count += 1
            if art_count >= 3:
                break


def _extract_dnk(text: str, patterns: dict, identifiers: list) -> None:
    """
    Extract Danish legal references.

    Priority order:
      1. Lov nr. NNN af DD. måned YYYY — the primary citation format (law number
         + full date), most reliable and unique identifier
      2. Bekendtgørelse nr. NNN af DD. måned YYYY — executive order/statutory
         instrument (secondary legislation)
      3. [Navn]loven § N — named-law paragraph reference (e.g. "personskattelovens
         § 20"); only kept if a recognisable "...loven" law name is attached, to
         avoid noise from unrelated "§ N" budget-account-style references
      4. Lovforslag nr. L N — bill number (precursor to enacted law)

    Note: Danish budget documents also contain '§ N' as a MINISTRY CHAPTER marker
    (e.g. "§ 15. Socialministeriet") and account codes like "15.51.02" — these are
    budget-structure references, not legal citations, and are deliberately NOT
    extracted here to avoid false positives.
    """
    seen: set[str] = set()

    # 1. Lov nr. NNN af DATE (highest priority)
    lov_pattern = patterns.get("lov_nr", r"(?!x)x")
    for m in list(re.finditer(lov_pattern, text, re.IGNORECASE))[:5]:
        ref = f"lov nr. {m.group(1)} af {m.group(2).strip()}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 2. Bekendtgørelse nr. NNN af DATE
    bek_pattern = patterns.get("bekendtgorelse", r"(?!x)x")
    for m in list(re.finditer(bek_pattern, text, re.IGNORECASE))[:3]:
        ref = f"bekendtgørelse nr. {m.group(1)} af {m.group(2).strip()}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)

    # 3. Named law + paragraph (only when a "...loven"/"...lovens" name is actually
    #    captured, to avoid matching generic budget "§ N" account markers).
    #    The pattern has two alternatives: law-before-§ (dominant Danish word
    #    order, e.g. "personskattelovens § 20") or §-before-law (e.g.
    #    "§ 20 i personskatteloven") — groups 1-3 cover the first, 4-6 the second.
    para_pattern = patterns.get("paragraf_lov", r"(?!x)x")
    para_count = 0
    for m in re.finditer(para_pattern, text, re.IGNORECASE):
        if m.group(1):  # "[navn]lovens § N" form
            law_name, para_num, stk = m.group(1), m.group(2), m.group(3)
        elif m.lastindex and m.lastindex >= 6 and m.group(6):  # "§ N i [navn]loven" form
            law_name, para_num, stk = m.group(6), m.group(4), m.group(5)
        else:
            continue
        ref = f"{law_name} § {para_num}" + (f", stk. {stk}" if stk else "")
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)
            para_count += 1
            if para_count >= 3:
                break

    # 4. Lovforslag nr. L N (bill reference)
    lf_pattern = patterns.get("lovforslag", r"(?!x)x")
    for m in list(re.finditer(lf_pattern, text, re.IGNORECASE))[:2]:
        ref = f"lovforslag nr. L {m.group(1)}"
        if ref not in seen:
            seen.add(ref)
            identifiers.append(ref)


# ─────────────────────────────────────────────────────────────────────────────
# AFG TABLE → LAW MAPPING
# ─────────────────────────────────────────────────────────────────────────────

def build_afg_table_law_mapping(afg_source: str) -> dict[str, str]:
    """
    Parses the AFG Source column (M) to build a dict mapping table names
    and page numbers to the law they correspond to.

    Example input:
      "DEF 2014, Table V.7 pag 91 (Legge di Stabilità 2014);
       Table A2 pag 134 (Decree Law 90/2014, Jun 2014)"

    Returns:
      {"V7": "Legge di Stabilità 2014", "91": "Legge di Stabilità 2014",
       "A2": "Decree Law 90/2014, Jun 2014", "134": "Decree Law 90/2014, Jun 2014"}
    """
    if not afg_source or afg_source == "NA":
        return {}

    mapping: dict[str, str] = {}
    # Split on semicolons/commas that are NOT inside parentheses
    entries = re.split(r'[;,](?![^()]*\))', afg_source)

    for entry in entries:
        m = re.search(
            r'Table\s*([A-Z]\.?\d+)\s*pag\s*(\d+)\s*\(([^)]+)\)',
            entry, re.IGNORECASE,
        )
        if m:
            tname = m.group(1).replace('.', '')
            page  = m.group(2)
            law   = m.group(3).strip()
            mapping[tname] = law
            mapping[page]  = law
            # Also store with period: "V7" → "V.7"
            if '.' not in tname and len(tname) >= 2:
                mapping[f"{tname[0]}.{tname[1:]}"] = law

    return mapping


def find_measure_law_in_table_pages(
    measure: str,
    source_docs: dict[str, str],
    afg_source: str,
    country: str = "ITA",
) -> str:
    """
    Searches the table pages referenced in `afg_source` for the measure text.
    If found, returns the law associated with that table from the AFG Source column.

    This is more reliable than asking Claude to identify the law from the excerpt.
    """
    if not afg_source or afg_source == "NA" or not source_docs:
        return "NA"

    # Build page → law map
    table_map: dict[int, dict] = {}
    for m in re.finditer(
        r'Table\s*([A-Z]\.?\d+)\s*pag\s*(\d+)\s*\(([^)]+)\)',
        afg_source, re.IGNORECASE,
    ):
        table_map[int(m.group(2))] = {"table": m.group(1), "law": m.group(3).strip()}

    if not table_map:
        return "NA"

    terms = [w.lower() for w in re.findall(r'\b\w{5,}\b', measure)]
    if len(terms) < 2:
        return "NA"

    for doc_text in source_docs.values():
        for page_num, info in table_map.items():
            pm = re.search(rf"\[PAGE {page_num}\]", doc_text, re.IGNORECASE)
            if pm:
                start   = max(0, pm.start() - 1_000)
                end     = min(len(doc_text), pm.end() + 3_000)
                excerpt = doc_text[start:end].lower()
                if sum(1 for t in terms if t in excerpt) >= 3:
                    return info["law"]

    return "NA"


def match_measure_to_law(
    source_page_reference: str,
    source_document_name: str,
    table_law_mapping: dict[str, str],
) -> str:
    """
    Given a page reference string and the table-law mapping, returns the
    specific law identifier. Used as a fallback when page-level search fails.
    """
    if not source_page_reference or source_page_reference == "NA":
        return "NA"
    if not table_law_mapping:
        return "NA"

    # Try by table name first
    tm = re.search(r'Table\s*([A-Z]\.?\d+)', source_page_reference, re.IGNORECASE)
    if tm:
        tname = tm.group(1).replace('.', '')
        if tname in table_law_mapping:
            return table_law_mapping[tname]
        tp = f"{tname[0]}.{tname[1:]}" if len(tname) >= 2 else tname
        if tp in table_law_mapping:
            return table_law_mapping[tp]

    # Then by page number
    pm = re.search(r'(?:Page|pag)\s*(\d+)', source_page_reference, re.IGNORECASE)
    if pm and pm.group(1) in table_law_mapping:
        return table_law_mapping[pm.group(1)]

    return "NA"
