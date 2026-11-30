eusilc_build_views_lowmem <- function(cfg, release_type, filter_current_members = TRUE) {
  # EUSILC_BUILD_VIEWS_LOWMEM  Build household/person/merged, one step at a time.
  # Same end result as eusilc_build_views(), but built from the
  # per-table .rds files written by eusilc_split_master() instead of
  # one big in-memory db list. Only ever holds two tables and their
  # join result in memory at once, rather than D+R+H+P+household+
  # person+merged all simultaneously -- use this one if
  # eusilc_build_views() runs out of memory.
  #
  # Run eusilc_split_master(cfg, release_type) first.
  #
  # Saves three files into cfg$output_dir:
  #     EU_SILC_<RELEASE>_household.rds
  #     EU_SILC_<RELEASE>_person.rds
  #     EU_SILC_<RELEASE>_merged.rds
  #
  # Example:
  #   cfg <- eusilc_config()
  #   eusilc_split_master(cfg, "cross")
  #   eusilc_build_views_lowmem(cfg, "cross")

  rt <- toupper(release_type)
  load_tbl <- function(tbl) {
    path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_%s.rds", rt, tbl))
    if (!file.exists(path)) {
      stop(sprintf("%s not found. Run eusilc_split_master(cfg, \"%s\") first.", path, release_type))
    }
    readRDS(path)
  }
  save_tbl <- function(obj, name) {
    path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_%s.rds", rt, name))
    saveRDS(obj, path)
    message(sprintf("  Saved: %s", path))
  }

  message("--- Household: loading D + H ---")
  D <- load_tbl("D")
  H <- load_tbl("H")
  household <- eusilc_build_household(D, H)
  rm(D, H)
  gc(verbose = FALSE)
  save_tbl(household, "household")

  message("\n--- Person: loading R + P ---")
  R <- load_tbl("R")
  P <- load_tbl("P")
  person <- eusilc_build_person(R, P)
  rm(R, P)
  gc(verbose = FALSE)
  save_tbl(person, "person")

  message("\n--- Merged: combining person + household ---")
  merged <- eusilc_build_merged(person, household, filter_current_members = filter_current_members)
  rm(person, household)
  gc(verbose = FALSE)
  save_tbl(merged, "merged")

  message("\nDone.")
  invisible(NULL)
}
