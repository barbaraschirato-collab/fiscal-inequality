eusilc_build_merged_by_country <- function(cfg, release_type, countries, filter_current_members = TRUE) {
  # EUSILC_BUILD_MERGED_BY_COUNTRY  Build the merged dataset, one country at a time.
  # Uses the EU_SILC_<RELEASE>_person_<CC>.rds files from
  # eusilc_build_person_by_country() and your existing
  # EU_SILC_<RELEASE>_household.rds. The household table is loaded once
  # (it's far smaller than R/P, so this is fine) and filtered to each
  # country in turn, rather than re-reading it per country.
  #
  # Saves one file per country: EU_SILC_<RELEASE>_merged_<CC>.rds
  #
  # Example:
  #   cfg <- eusilc_config()
  #   eusilc_build_merged_by_country(cfg, "cross", countries)

  rt <- toupper(release_type)

  household_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_household.rds", rt))
  message(sprintf("Reading %s ...", household_path))
  household_full <- readRDS(household_path)

  if (!("source_country" %in% names(household_full))) {
    stop("No source_country column found in household -- can't filter by country.")
  }

  for (cty in countries) {
    message(sprintf("\n--- Merged: %s ---", cty))

    person_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_person_%s.rds", rt, cty))
    if (!file.exists(person_path)) {
      warning(sprintf("Skipping %s -- missing %s.", cty, person_path), call. = FALSE)
      next
    }
    person_c <- readRDS(person_path)
    household_c <- household_full[household_full$source_country == cty, ]

    merged_c <- eusilc_build_merged(person_c, household_c, filter_current_members = filter_current_members)
    rm(person_c, household_c)
    gc(verbose = FALSE)

    out_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_merged_%s.rds", rt, cty))
    saveRDS(merged_c, out_path)
    message(sprintf("  Saved: %s", out_path))

    rm(merged_c)
    gc(verbose = FALSE)
  }

  rm(household_full)
  gc(verbose = FALSE)
  message("\nDone. One merged_<country>.rds file saved per country.")
  invisible(NULL)
}
