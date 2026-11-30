eusilc_build_person_by_country <- function(cfg, release_type, countries) {
  # EUSILC_BUILD_PERSON_BY_COUNTRY  Build R+P, one country at a time.
  # Run eusilc_split_table_by_country(cfg, release_type, "R") and the
  # same for "P" first. This then loads just one country's R and P,
  # merges them with eusilc_build_person(), saves the result, and frees
  # the memory before moving to the next country -- so peak memory is
  # "one country's R + P + merge result," not all countries at once.
  #
  # Saves one file per country: EU_SILC_<RELEASE>_person_<CC>.rds
  #
  # Example:
  #   cfg <- eusilc_config()
  #   countries <- eusilc_split_table_by_country(cfg, "cross", "R")
  #   eusilc_split_table_by_country(cfg, "cross", "P")
  #   eusilc_build_person_by_country(cfg, "cross", countries)

  rt <- toupper(release_type)

  for (cty in countries) {
    message(sprintf("\n--- Person: %s ---", cty))

    R_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_R_%s.rds", rt, cty))
    P_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_P_%s.rds", rt, cty))
    if (!file.exists(R_path) || !file.exists(P_path)) {
      warning(sprintf("Skipping %s -- missing %s and/or %s.", cty, R_path, P_path), call. = FALSE)
      next
    }

    R_c <- readRDS(R_path)
    P_c <- readRDS(P_path)

    person_c <- eusilc_build_person(R_c, P_c)
    rm(R_c, P_c)
    gc(verbose = FALSE)

    out_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_person_%s.rds", rt, cty))
    saveRDS(person_c, out_path)
    message(sprintf("  Saved: %s", out_path))

    rm(person_c)
    gc(verbose = FALSE)
  }

  message("\nDone. One person_<country>.rds file saved per country.")
  invisible(NULL)
}
