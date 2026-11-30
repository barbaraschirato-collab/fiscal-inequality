eusilc_split_table_by_country <- function(cfg, release_type, table_name) {
  # EUSILC_SPLIT_TABLE_BY_COUNTRY  Split one of the per-table .rds files
  # (as written by eusilc_split_master()) into one file per country,
  # using the source_country tag column added back in
  # eusilc_load_register(). No CSVs are re-read -- this just re-slices
  # what's already on disk.
  #
  # Mainly useful for R and P, which tend to be far larger than D and H
  # (more rows -- person-level, not household-level -- and often more
  # columns), and are where a full multi-country merge is most likely
  # to run out of memory. See eusilc_build_person_by_country.R, which
  # uses the files this writes.
  #
  # Returns the vector of country codes found (also printed), for
  # convenience when chaining into eusilc_build_person_by_country().
  #
  # Example:
  #   cfg <- eusilc_config()
  #   countries <- eusilc_split_table_by_country(cfg, "cross", "R")
  #   eusilc_split_table_by_country(cfg, "cross", "P")

  rt <- toupper(release_type)
  path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_%s.rds", rt, table_name))
  if (!file.exists(path)) {
    stop(sprintf("File not found: %s", path))
  }

  message(sprintf("Reading %s ...", path))
  dt <- readRDS(path)

  if (!("source_country" %in% names(dt))) {
    stop("No source_country column found in this table -- can't split by country.")
  }

  countries <- sort(unique(dt$source_country))
  message(sprintf("Found %d countries: %s", length(countries), paste(countries, collapse = ", ")))

  for (cty in countries) {
    sub <- dt[dt$source_country == cty, ]
    out_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_%s_%s.rds", rt, table_name, cty))
    saveRDS(sub, out_path)
    message(sprintf("  Saved %s (%d rows)", out_path, nrow(sub)))
  }

  rm(dt)
  gc(verbose = FALSE)
  message("Done.")

  invisible(countries)
}
