eusilc_build_household <- function(D, H) {
  # EUSILC_BUILD_HOUSEHOLD  Join household register (D) with household data (H).
  # Returns one row per household-year. D contains every sampled
  # household; H is the subset that completed the interview, so this is
  # a left join (D as base) -- households without a usable interview
  # simply get NA for every H-file variable.
  #
  # Join key: year/country/household ID, i.e. DB010=HB010, DB020=HB020,
  # DB030=HB030 (per Annex 5 of the EU-SILC methodological guidelines --
  # HB030 is literally the same value as DB030, just under the H-file's
  # own name).
  #
  # Longitudinal note: the longitudinal H-file can occasionally contain
  # duplicate rows on the join key (same HB010/HB020/HB030 appearing
  # more than once), which would cause data.table to refuse the merge
  # with a "join results in more rows than nrow(x)+nrow(i)" error. The
  # function deduplicates H on its join key before merging to prevent
  # this. The post-merge row count is checked against nrow(D) and a
  # warning is issued if they differ -- that would indicate D itself
  # has duplicates on the key, which is rarer but worth knowing about.
  
  required_D <- c("DB010", "DB020", "DB030")
  required_H <- c("HB010", "HB020", "HB030")
  missing_D <- setdiff(required_D, names(D))
  missing_H <- setdiff(required_H, names(H))
  if (length(missing_D) > 0) {
    stop(sprintf("D is missing key variable(s): %s", paste(missing_D, collapse = ", ")))
  }
  if (length(missing_H) > 0) {
    stop(sprintf("H is missing key variable(s): %s", paste(missing_H, collapse = ", ")))
  }
  
  # H's own source_country/source_year are redundant once joined (D's
  # are canonical). Dropped by reference (no copy()) to avoid doubling
  # memory -- mutates H, which is fine since the staged workflow discards
  # H right after this call.
  if (all(c("source_country", "source_year") %in% names(H))) {
    H[, c("source_country", "source_year") := NULL]
  }
  
  # Deduplicate H on its join key before merging. In the longitudinal
  # release, the same household can appear in multiple waves, but within
  # a given year it should be unique -- duplicates on (HB010, HB020,
  # HB030) are anomalies. Keep the first occurrence and warn.
  h_key_cols <- c("HB010", "HB020", "HB030")
  n_h_before <- nrow(H)
  H <- unique(H, by = h_key_cols)
  n_h_dupes <- n_h_before - nrow(H)
  if (n_h_dupes > 0) {
    warning(sprintf(
      "Removed %d duplicate row(s) from H on join key (HB010/HB020/HB030) before merging.",
      n_h_dupes), call. = FALSE)
  }
  
  # Explicit merge-indicator flag -- see note in earlier version for why
  # we don't rely on HB010 surviving the merge as a separate column.
  H[, .matched_h := TRUE]
  
  household <- merge(
    D, H,
    by.x = c("DB010", "DB020", "DB030"),
    by.y = c("HB010", "HB020", "HB030"),
    all.x = TRUE,
    suffixes = c("", "_h")
  )
  
  # Sanity check: result should have exactly as many rows as D. More
  # rows means D itself has duplicate keys, which is unexpected.
  if (nrow(household) != nrow(D)) {
    warning(sprintf(
      "Household dataset has %d rows but D has %d rows -- D may have duplicate keys on (DB010, DB020, DB030). Investigate before using.",
      nrow(household), nrow(D)), call. = FALSE)
  }
  
  n_matched <- sum(!is.na(household$.matched_h))
  message(sprintf(
    "Household dataset: %d rows (%d had a matching H-file record, %d did not).",
    nrow(household), n_matched, nrow(household) - n_matched
  ))
  household[, .matched_h := NULL]
  
  household
}