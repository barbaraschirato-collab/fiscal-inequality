eusilc_patch_nonstandard_file <- function(cfg, release_type,
                                           country, year,
                                           register_type,
                                           actual_filename) {
  # EUSILC_PATCH_NONSTANDARD_FILE  Ingest one file with a non-standard name.
  # Use when Eurostat delivered a file under a different name than the
  # expected UDB_<t><CC><yy><R>.csv convention -- e.g. the IT 2010 P-file
  # delivered as UDB_cIT10P_release_17-09.csv instead of UDB_cIT10P.csv.
  #
  # This:
  #   1. Reads the actual file using the corrected eusilc_read_file()
  #   2. Patches the per-register-type .rds file (e.g. EU_SILC_CROSS_P.rds)
  #      by removing any existing rows for country/year and inserting fresh ones
  #   3. Patches the per-country split file (e.g. EU_SILC_CROSS_P_IT.rds)
  #   4. Rebuilds person_<country>.rds from the patched per-country R and P files
  #   5. Rebuilds merged_<country>.rds from the patched person and existing household
  #
  # actual_filename is just the bare filename, not the full path -- the
  # function constructs the full path from cfg and the year folder.
  #
  # Example (the IT 2010 P-file case):
  #   eusilc_patch_nonstandard_file(
  #     cfg, "cross", "IT", 2010, "P",
  #     "UDB_cIT10P_release_17-09.csv"
  #   )

  rt  <- toupper(release_type)
  root <- if (release_type == "cross") cfg$cross_root else cfg$long_root

  # ---- Step 1: read the actual file ----
  fpath <- file.path(root, country, as.character(year), actual_filename)
  if (!file.exists(fpath)) {
    stop(sprintf("File not found: %s", fpath))
  }
  message(sprintf("Reading %s ...", fpath))
  fresh <- eusilc_read_file(fpath)
  fresh[, source_country := country]
  fresh[, source_year    := year]
  message(sprintf("  Read %d rows x %d cols.", nrow(fresh), ncol(fresh)))

  # ---- Step 2: patch the combined register-type table ----
  tbl_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_%s.rds", rt, register_type))
  message(sprintf("\nPatching %s ...", tbl_path))
  tbl <- readRDS(tbl_path)
  n_before <- nrow(tbl)
  tbl <- tbl[!(tbl$source_country == country & tbl$source_year == year), ]
  message(sprintf("  Removed %d stale rows for %s %d.", n_before - nrow(tbl), country, year))
  tbl <- data.table::rbindlist(list(tbl, fresh), fill = TRUE, use.names = TRUE)
  saveRDS(tbl, tbl_path)
  message(sprintf("  Saved: %d rows x %d cols.", nrow(tbl), ncol(tbl)))
  rm(tbl); gc(verbose = FALSE)

  # ---- Step 3: patch the per-country split table ----
  split_path <- file.path(cfg$output_dir,
    sprintf("EU_SILC_%s_%s_%s.rds", rt, register_type, country))
  if (file.exists(split_path)) {
    message(sprintf("\nPatching %s ...", split_path))
    split_tbl <- readRDS(split_path)
    n_before <- nrow(split_tbl)
    split_tbl <- split_tbl[!(split_tbl$source_country == country &
                               split_tbl$source_year == year), ]
    message(sprintf("  Removed %d stale rows for %s %d.", n_before - nrow(split_tbl), country, year))
    split_tbl <- data.table::rbindlist(list(split_tbl, fresh), fill = TRUE, use.names = TRUE)
    saveRDS(split_tbl, split_path)
    message(sprintf("  Saved: %d rows x %d cols.", nrow(split_tbl), ncol(split_tbl)))
    rm(split_tbl)
  } else {
    message(sprintf("\nNo per-country split file found at %s -- skipping step 3.", split_path))
    message("  (Run eusilc_split_table_by_country() first if needed.)")
  }
  rm(fresh); gc(verbose = FALSE)

  # ---- Step 4: rebuild person for this country ----
  message(sprintf("\nRebuilding person for %s ...", country))
  R_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_R_%s.rds", rt, country))
  P_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_%s_%s.rds", rt, register_type, country))
  if (!file.exists(R_path)) {
    message(sprintf("  R split file not found (%s) -- skipping person rebuild.", R_path))
    message("  Run eusilc_split_table_by_country(cfg, release_type, 'R') first.")
    return(invisible(NULL))
  }
  R_c <- readRDS(R_path)
  P_c <- readRDS(P_path)
  person_c <- eusilc_build_person(R_c, P_c)
  rm(R_c, P_c); gc(verbose = FALSE)
  person_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_person_%s.rds", rt, country))
  saveRDS(person_c, person_path)
  message(sprintf("  Saved: %s", person_path))

  # ---- Step 5: rebuild merged for this country ----
  message(sprintf("\nRebuilding merged for %s ...", country))
  household_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_household.rds", rt))
  if (!file.exists(household_path)) {
    message(sprintf("  Household file not found (%s) -- skipping merged rebuild.", household_path))
    return(invisible(NULL))
  }
  household_full <- readRDS(household_path)
  household_c <- household_full[household_full$source_country == country, ]
  rm(household_full); gc(verbose = FALSE)
  merged_c <- eusilc_build_merged(person_c, household_c)
  rm(person_c, household_c); gc(verbose = FALSE)
  merged_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_merged_%s.rds", rt, country))
  saveRDS(merged_c, merged_path)
  message(sprintf("  Saved: %s", merged_path))

  message("\nDone. Verify with:")
  message(sprintf('  m <- readRDS(file.path(cfg$output_dir, "EU_SILC_%s_merged_%s.rds"))', rt, country))
  message('  cat(sum(!is.na(m$HY020[as.integer(m$RB010) == ', year, '])))')
  invisible(NULL)
}
