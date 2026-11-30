eusilc_build_person <- function(R, P) {
  # EUSILC_BUILD_PERSON  Join personal register (R) with personal data (P).
  # Returns one row per person-year. R contains everyone currently
  # living in the household (and, in the longitudinal release, former
  # members too); P is the subset of eligible 16+ respondents, so this
  # is a left join (R as base) -- people without personal data simply
  # get NA for every P-file variable.
  #
  # Join key: year/country/personal ID, i.e. RB010=PB010, RB020=PB020,
  # RB030=PB030 (per Annex 5 of the EU-SILC methodological guidelines).
  #
  # Adds `current_member`: TRUE if RB110 is one of 1/2/3/4 ("for current
  # household members" per the RB110 value definitions), FALSE if 5/6
  # ("not current household members" -- i.e. moved out or died). This
  # is what resolves the documented edge case where someone who moved
  # mid-wave is recorded twice in the same R-file (once for the
  # household they left, once for the household they moved into) --
  # see eusilc_build_merged.R, which filters on this by default.
  
  required_R <- c("RB010", "RB020", "RB030")
  required_P <- c("PB010", "PB020", "PB030")
  missing_R <- setdiff(required_R, names(R))
  missing_P <- setdiff(required_P, names(P))
  if (length(missing_R) > 0) {
    stop(sprintf("R is missing key variable(s): %s", paste(missing_R, collapse = ", ")))
  }
  if (length(missing_P) > 0) {
    stop(sprintf("P is missing key variable(s): %s", paste(missing_P, collapse = ", ")))
  }
  
  # Dropped by reference (no copy() first) -- see the equivalent note in
  # eusilc_build_household.R. Mutates P, which is fine since the staged
  # workflow discards P right after this call.
  if (all(c("source_country", "source_year") %in% names(P))) {
    P[, c("source_country", "source_year") := NULL]
  }
  
  # Explicit merge-indicator flag rather than relying on PB010 surviving
  # the merge as a separate column from RB010 -- see the equivalent note
  # in eusilc_build_household.R, same underlying risk here.
  P[, .matched_p := TRUE]
  
  person <- merge(
    R, P,
    by.x = c("RB010", "RB020", "RB030"),
    by.y = c("PB010", "PB020", "PB030"),
    all.x = TRUE,
    suffixes = c("", "_p")
  )
  
  if ("RB110" %in% names(person)) {
    person[, current_member := RB110 %in% c("1", "2", "3", "4")]
    n_current <- sum(person$current_member, na.rm = TRUE)
    n_not_current <- sum(!person$current_member, na.rm = TRUE)
    n_na <- sum(is.na(person$current_member))
    message(sprintf(
      "Person dataset: %d rows (%d current members, %d not current [moved out/died], %d unknown RB110).",
      nrow(person), n_current, n_not_current, n_na
    ))
  } else {
    warning("RB110 not found in R -- current_member flag set to NA for every row.", call. = FALSE)
    person[, current_member := NA]
  }
  
  n_matched <- sum(!is.na(person$.matched_p))
  message(sprintf(
    "  %d of %d rows had a matching P-file record (eligible 16+ respondent).",
    n_matched, nrow(person)
  ))
  person[, .matched_p := NULL]
  
  person
}