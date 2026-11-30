eusilc_build_merged <- function(person, household, filter_current_members = TRUE) {
  # EUSILC_BUILD_MERGED  Attach household-level variables to each person-year row.
  # Returns one row per person-year, combining personal/person-register
  # variables (from eusilc_build_person) with the household/household-
  # register variables of the household that person actually lived in
  # that year (from eusilc_build_household).
  #
  # Join key: year/country + RB040 (CURRENT household ID, per Annex 5)
  # matched to DB030 -- NOT RB030 (personal ID) directly, when RB040 is
  # available. RB030/PB030 stays fixed for a person across waves even
  # through a household split-off; RB040 is the one that's updated each
  # wave to point at wherever the person currently lives.
  #
  # RB040 is a LONGITUDINAL-only variable, though -- it only means
  # anything when there's a previous wave to compare against, so it
  # isn't part of the cross-sectional R-file at all (same reason RB110
  # is cross-sectional-only-absent -- see eusilc_build_person.R). For
  # cross-sectional data, there's only one wave, so the household ID is
  # already encoded in RB030 itself: PID = household ID + 2-digit
  # sequential number (per Annex 5). When RB040 isn't found, this
  # derives the household ID by stripping the last 2 characters of
  # RB030 and uses that instead -- so the same function handles both
  # release types without you needing to do anything differently.
  #
  # filter_current_members (default TRUE): drops rows where
  # current_member is confirmed FALSE (RB110 = 5/6, i.e. the person had
  # moved out of / died in that household before the reference point --
  # see eusilc_build_person.R). Rows where current_member is NA (RB110
  # wasn't collected that year -- e.g. it's only in use since 2005, so
  # 2004 will be entirely NA, and it's entirely absent for cross-
  # sectional data) are KEPT, not dropped, specifically so a missing
  # RB110 column doesn't silently wipe out that data. Set to FALSE to
  # keep every row, including the "departed" bookkeeping rows, e.g. if
  # you're studying mobility/exits directly rather than building the
  # standard analysis panel.
  
  if ("RB040" %in% names(person)) {
    hid_var <- "RB040"
  } else {
    if (!("RB030" %in% names(person))) {
      stop("Neither RB040 nor RB030 found in person -- can't determine household ID.")
    }
    message("RB040 not found (expected for cross-sectional data) -- deriving the household ID from RB030 instead (stripping its last 2 digits, per the PID construction rule).")
    person[, .derived_hid := substr(RB030, 1, nchar(RB030) - 2)]
    hid_var <- ".derived_hid"
  }
  
  required_person <- c("RB010", "RB020", hid_var)
  required_household <- c("DB010", "DB020", "DB030")
  missing_person <- setdiff(required_person, names(person))
  missing_household <- setdiff(required_household, names(household))
  if (length(missing_person) > 0) {
    stop(sprintf("person is missing key variable(s): %s", paste(missing_person, collapse = ", ")))
  }
  if (length(missing_household) > 0) {
    stop(sprintf("household is missing key variable(s): %s", paste(missing_household, collapse = ", ")))
  }
  
  if (filter_current_members) {
    if (!("current_member" %in% names(person))) {
      warning("current_member not found in person -- skipping the filter.", call. = FALSE)
    } else {
      keep <- is.na(person$current_member) | person$current_member
      n_dropped <- sum(!keep)
      person <- person[keep, ]
      message(sprintf(
        "Dropped %d row(s) with confirmed current_member = FALSE (moved out / died) before merging.",
        n_dropped
      ))
    }
  }
  
  household_for_merge <- data.table::copy(household)
  tag_cols <- intersect(c("source_country", "source_year"), names(household_for_merge))
  if (length(tag_cols) > 0) {
    household_for_merge[, (tag_cols) := NULL]
  }
  
  # Explicit merge-indicator flag rather than relying on DB030 surviving
  # the merge as a separate column from RB040/.derived_hid -- see the
  # equivalent note in eusilc_build_household.R, same underlying risk
  # here.
  household_for_merge[, .matched_hh := TRUE]
  
  merged <- merge(
    person, household_for_merge,
    by.x = c("RB010", "RB020", hid_var),
    by.y = c("DB010", "DB020", "DB030"),
    all.x = TRUE,
    suffixes = c("", "_hh")
  )
  
  if (hid_var == ".derived_hid" && (".derived_hid" %in% names(merged))) {
    merged[, .derived_hid := NULL]
  }
  
  n_matched <- sum(!is.na(merged$.matched_hh))
  message(sprintf(
    "Merged dataset: %d rows (%d matched to a household record, %d did not).",
    nrow(merged), n_matched, nrow(merged) - n_matched
  ))
  merged[, .matched_hh := NULL]
  
  merged
}