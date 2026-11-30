# ============================================================================
# eligibility_repairs.R
#
# Four drop-in repairs for the EU-SILC eligibility engine, in the order they
# should be applied. Each is stated as a self-contained function so it can be
# sourced alongside eusilc_fiscal_eligibility_full.R without restructuring it.
#
# NOTE: this code has not been executed. There is no EU-SILC microdata in the
# environment it was written in, so it is written against the interfaces in
# eusilc_fiscal_eligibility_full.R and eusilc_fiscal_targeting_diagnostics.R
# as read from the project, and needs testing on one country before it is run
# over the panel.
#
# Diagnosis and counts come from Fiscal_Dataset_EUSILC_2004_2024_Extended_GDP,
# analytic sample = eligibility_confidence in {ok, low}, n = 1,536.
# ============================================================================


# ----------------------------------------------------------------------------
# REPAIR A. European number format
#
# 9 measures, ALL of them returning an eligible share of exactly zero.
# Signature: a threshold written as it appears in the source document, e.g.
#   HY020 = "EUR6.122,53/anio (individual)"        (ESP 2005, 2009, 2011, 2013)
#   PY100G = "EUR1.539,03/mese lordo"              (ITA 2019)
#   HY020 = "EUR55.950/an (1er plafond) ..."       (FRA 2014)
#   HY020 = "EUR5.869,08/ano"                      (PRT 2011)
# as.numeric() returns NA on all of these, because the dot is a thousands
# separator and the comma is the decimal mark. The existing extract_num()
# therefore silently yields NA and the condition matches nobody.
# ----------------------------------------------------------------------------

parse_euro_number <- function(x) {
  if (is.na(x)) return(NA_real_)
  s <- as.character(x)

  # take the first monetary-looking token, so prose after it is ignored
  tok <- regmatches(s, regexpr("[0-9][0-9.,  ']*[0-9]|[0-9]", s))
  if (length(tok) == 0) return(NA_real_)
  tok <- gsub("[  ']", "", tok)

  has_dot   <- grepl("\\.", tok)
  has_comma <- grepl(",",   tok)

  if (has_dot && has_comma) {
    # whichever separator appears last is the decimal mark
    if (max(gregexpr("\\.", tok)[[1]]) > max(gregexpr(",", tok)[[1]])) {
      tok <- gsub(",", "", tok)                    # 1,234.56  Anglo
    } else {
      tok <- gsub("\\.", "", tok); tok <- sub(",", ".", tok)   # 1.234,56  Euro
    }
  } else if (has_comma) {
    # a single comma with exactly two trailing digits is a decimal mark
    tok <- if (grepl(",\\d{2}$", tok)) sub(",", ".", tok) else gsub(",", "", tok)
  } else if (has_dot) {
    # a single dot with exactly three trailing digits is a thousands separator
    if (grepl("^\\d{1,3}(\\.\\d{3})+$", tok)) tok <- gsub("\\.", "", tok)
  }
  suppressWarnings(as.numeric(tok))
}

# Period conversion, applied AFTER parsing. The unit words are in the source
# language, which is why the existing pattern match misses several of them.
PERIOD_MULTIPLIER <- c(
  "/mese" = 12, "mensile" = 12, "/mois" = 12, "mensuel" = 12,
  "/mes"  = 12, "mensual" = 12, "/month" = 12, "monatlich" = 12, "/monat" = 12,
  "/settimana" = 52, "/semaine" = 52, "/semana" = 52, "/week" = 52,
  "/anno" = 1,  "/an" = 1, "/ano" = 1, "/año" = 1, "/year" = 1, "/jahr" = 1
)

annualise <- function(value, raw_text) {
  if (is.na(value)) return(NA_real_)
  s <- tolower(as.character(raw_text))
  for (k in names(PERIOD_MULTIPLIER)) {
    if (grepl(k, s, fixed = TRUE)) return(value * PERIOD_MULTIPLIER[[k]])
  }
  value          # no period word: leave the existing x12 verdict logic to decide
}

extract_num2 <- function(cond) {
  cond <- trimws(as.character(cond))
  if (is.na(cond) || !nzchar(cond)) return(NA_real_)
  # ranges keep their existing behaviour, on the repaired parser
  if (grepl("^[^0-9]*[0-9][0-9.,]*\\s*-\\s*[0-9]", cond)) {
    parts <- strsplit(cond, "\\s*-\\s*")[[1]]
    vals  <- vapply(parts, parse_euro_number, numeric(1))
    vals  <- vals[!is.na(vals)]
    if (!length(vals)) return(NA_real_)
    return(annualise(max(vals), cond))
  }
  annualise(parse_euro_number(cond), cond)
}


# ----------------------------------------------------------------------------
# REPAIR B. Conditions that describe different household members
#
# 9 measures. 78 per cent of them return exactly zero, against 0 per cent of
# the 23 measures that carry a child-age condition and nothing else
# (Fisher exact p < 0.0001).
#
# Signature: a child-age condition (RB080 <= n, n <= 18) intersected with an
# adult labour-market condition (PL031, PL030, RB211, PL111A, PE010) on the
# same person record. e.g.
#   IRL 2017  PL031=1 & RB080<=5      employed full time AND aged five
#   ITA 2024  RB211=3 & RB080<=3      unemployed AND aged three
# No person satisfies both. The measure is a childcare or child-benefit
# provision where the child's age and the parent's status were recorded
# together and then ANDed at the wrong level.
#
# Fix: evaluate the two blocks separately at person level, collapse each to the
# household with any(), and intersect at household level.
# ----------------------------------------------------------------------------

CHILD_AGE_MAX  <- 18
ADULT_STATUS   <- c("PL031", "PL030", "RB211", "PL111A", "PE010", "PE021", "PL141")

split_by_member <- function(conds_used, row) {
  child <- character(0); adult <- character(0); rest <- character(0)
  for (cl in conds_used) {
    v  <- sub("^EUSILC_", "", cl)
    tx <- as.character(row[[cl]])
    if (v %in% c("RB080", "RB081")) {
      n <- suppressWarnings(as.numeric(gsub("[^0-9]", "", tx)))
      if (!is.na(n) && n <= CHILD_AGE_MAX && grepl("<=", tx)) {
        child <- c(child, cl); next
      }
    }
    if (v %in% ADULT_STATUS) { adult <- c(adult, cl); next }
    rest <- c(rest, cl)
  }
  list(child = child, adult = adult, rest = rest)
}

# Returns a household-level logical, or NULL if the split does not apply.
eligible_by_household <- function(blocks, m_yr, hh_id = "HB030",
                                  eval_one) {
  if (!length(blocks$child) || !length(blocks$adult)) return(NULL)
  hh <- m_yr[[hh_id]]
  collapse <- function(cols) {
    keep <- rep(TRUE, nrow(m_yr))
    for (cl in cols) keep <- keep & eval_one(cl)
    tapply(keep, hh, any)[as.character(hh)]
  }
  ok <- collapse(blocks$child) & collapse(blocks$adult)
  if (length(blocks$rest)) for (cl in blocks$rest) ok <- ok & eval_one(cl)
  ok
}


# ----------------------------------------------------------------------------
# REPAIR C. Thresholds outside the range EU-SILC can represent
#
# 4 measures, all returning zero, and NONE of them is an extraction error:
#   ESP 2021  HY020 >= 300,000        ESP 2023, 2024  HY020 >= 3,000,000
#   PRT 2015  HY020 >= 460,700
# EU-SILC top-codes income, so a three-million-euro threshold cannot match a
# household however correctly it was extracted. These measures genuinely target
# the top of the distribution and the survey cannot see it.
#
# They must not be repaired, and must not be counted as eligible-share zero
# either, because that would enter the exposure measure as "nobody affected".
# Mark them and exclude them.
# ----------------------------------------------------------------------------

mark_out_of_range <- function(threshold, observed_values, tol = 0.999) {
  if (is.na(threshold)) return(FALSE)
  v <- suppressWarnings(as.numeric(observed_values))
  v <- v[!is.na(v)]
  if (!length(v)) return(FALSE)
  threshold > quantile(v, tol, names = FALSE)
}
# usage: if (mark_out_of_range(thr, m_yr[[vn]])) {
#          status <- "OUT OF SURVEY RANGE"; pct_eligible <- NA_real_ }


# ----------------------------------------------------------------------------
# REPAIR D. PL111A should not be used as an eligibility condition
#
# 52 measures use it. Their median eligible share is 1.02 per cent against
# 22.46 for measures that do not, and 31 per cent of them return exactly zero
# against 2 per cent. In Italy, where it is used most (33 measures), 42 per
# cent return zero and the median share is 0.83 per cent.
#
# PL111A is NACE at one-digit letter level, recorded only for persons currently
# in work, and its coverage in the EU-SILC user files is thin and uneven across
# countries. Intersecting it with anything drives the share towards zero for
# reasons that have nothing to do with the statute.
#
# Recommendation: drop it from the condition set and record it as dropped, in
# the same way the pipeline already drops meta-commentary conditions. The
# sectoral restriction is real policy content and should be kept in the
# targeting layer; it just cannot be evaluated against this survey.
# ----------------------------------------------------------------------------

UNUSABLE_VARS <- c("PL111A")

drop_unusable <- function(conds_used, conds_dropped) {
  hit <- conds_used[sub("^EUSILC_", "", conds_used) %in% UNUSABLE_VARS]
  for (cl in hit) {
    conds_dropped <- c(conds_dropped,
      sprintf("%s [dropped: not evaluable in EU-SILC user files]",
              sub("^EUSILC_", "", cl)))
  }
  list(used = setdiff(conds_used, hit), dropped = conds_dropped)
}
