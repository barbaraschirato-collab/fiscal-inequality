eusilc_patch_country_years <- function(cfg, release_type, patch_list) {
  # EUSILC_PATCH_COUNTRY_YEARS  Re-read specific country-years and patch
  # the existing per-table .rds files in place.
  #
  # Use this when a subset of country-years was ingested with a buggy
  # reader (e.g. large integer IDs silently converted to scientific
  # notation strings) and only those rows need to be replaced, rather
  # than rebuilding the whole database.
  #
  # patch_list is a named list where names are country codes and values
  # are integer vectors of years to patch, e.g.:
  #   list(FR = c(2010, 2015:2024), IT = 2022:2024)
  #
  # For each country-year in patch_list, this:
  #   1. Re-reads the 4 raw CSV files using the current eusilc_read_file()
  #      (which forces all columns to character at the fread call itself)
  #   2. Loads the existing per-table .rds file for that register type
  #   3. Removes the stale rows for that country-year
  #   4. Binds the freshly-read rows in, using rbindlist(fill=TRUE) so
  #      schema differences across years are handled safely
  #   5. Saves the patched table back to disk
  #
  # After running this, re-run eusilc_split_table_by_country() for the
  # affected countries, then eusilc_build_person_by_country() and
  # eusilc_build_merged_by_country() for those countries only.
  #
  # Example:
  #   cfg <- eusilc_config()
  #   eusilc_patch_country_years(cfg, "cross",
  #     list(FR = c(2010, 2015:2024), IT = 2022:2024))

  rt <- toupper(release_type)
  prefix <- if (release_type == "cross") cfg$type_prefix$cross else cfg$type_prefix$long

  for (cty in names(patch_list)) {
    years_to_patch <- patch_list[[cty]]
    message(sprintf("\n=== Patching %s, years: %s ===",
                    cty, paste(years_to_patch, collapse = ", ")))

    for (reg in cfg$register_types) {
      tbl_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_%s.rds", rt, reg))
      if (!file.exists(tbl_path)) {
        warning(sprintf("Table file not found, skipping: %s", tbl_path), call. = FALSE)
        next
      }

      message(sprintf("  %s-file: loading existing table ...", reg))
      existing <- readRDS(tbl_path)

      # Identify and remove the stale rows for this country + these years.
      # source_country and source_year were added by eusilc_load_register().
      if (!all(c("source_country", "source_year") %in% names(existing))) {
        warning(sprintf("source_country/source_year not found in %s table -- skipping.", reg), call. = FALSE)
        next
      }
      keep <- !(existing$source_country == cty & existing$source_year %in% years_to_patch)
      n_removed <- sum(!keep)
      existing <- existing[keep, ]
      message(sprintf("  %s-file: removed %d stale rows for %s %s.",
                      reg, n_removed, cty, paste(years_to_patch, collapse = "/")))

      # Re-read the affected year files fresh with the corrected reader.
      fresh_tables <- list()
      for (yr in years_to_patch) {
        yy    <- sprintf("%02d", yr %% 100)
        fname <- sprintf("UDB_%s%s%s%s.csv", prefix, cty, yy, reg)
        fpath <- file.path(cfg$cross_root, cty, as.character(yr), fname)
        if (release_type == "long") {
          fpath <- file.path(cfg$long_root, cty, as.character(yr), fname)
        }
        if (!file.exists(fpath)) {
          warning(sprintf("Raw CSV not found, skipping: %s", fpath), call. = FALSE)
          next
        }
        dt <- tryCatch(
          eusilc_read_file(fpath),
          error = function(e) {
            warning(sprintf("Failed to read %s: %s", fpath, conditionMessage(e)), call. = FALSE)
            NULL
          }
        )
        if (!is.null(dt)) {
          dt[, source_country := cty]
          dt[, source_year    := yr]
          fresh_tables[[as.character(yr)]] <- dt
          message(sprintf("  %s-file: re-read %s %d (%d rows).", reg, cty, yr, nrow(dt)))
        }
      }

      if (length(fresh_tables) == 0) {
        warning(sprintf("No fresh rows read for %s %s-file -- table unchanged.", cty, reg), call. = FALSE)
        next
      }

      # Combine existing (stale rows removed) with fresh rows.
      patched <- data.table::rbindlist(
        c(list(existing), fresh_tables),
        fill = TRUE, use.names = TRUE
      )
      rm(existing, fresh_tables)
      gc(verbose = FALSE)

      saveRDS(patched, tbl_path)
      message(sprintf("  %s-file: saved patched table (%d rows x %d cols).",
                      reg, nrow(patched), ncol(patched)))
      rm(patched)
      gc(verbose = FALSE)
    }
  }

  message("\nPatching done.")
  message("Next steps:")
  message("  1. eusilc_split_table_by_country(cfg, release_type, 'R') for affected countries")
  message("  2. eusilc_split_table_by_country(cfg, release_type, 'P') for affected countries")
  message("  3. eusilc_build_person_by_country(cfg, release_type, affected_countries)")
  message("  4. eusilc_build_merged_by_country(cfg, release_type, affected_countries)")
}
