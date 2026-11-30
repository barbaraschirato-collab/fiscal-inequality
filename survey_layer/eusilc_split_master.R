eusilc_split_master <- function(cfg, release_type) {
  # EUSILC_SPLIT_MASTER  Split the combined master .rds into one file per table.
  # Run this ONCE per release type, right after build_eusilc_database().
  # It reads EU_SILC_<RELEASE>_master.rds (which holds D, R, H, P, and
  # file_inventory all in one list) and writes each piece out as its
  # own .rds file:
  #     EU_SILC_<RELEASE>_D.rds
  #     EU_SILC_<RELEASE>_R.rds
  #     EU_SILC_<RELEASE>_H.rds
  #     EU_SILC_<RELEASE>_P.rds
  #     EU_SILC_<RELEASE>_file_inventory.rds
  #
  # Why this matters: readRDS() always deserializes the WHOLE saved
  # object, even if you only want one element of the list afterward --
  # so as long as everything lives in one combined file, there's no way
  # to load just D+H without D, R, H, and P all briefly being in memory
  # together. Splitting the file on disk means later steps (see
  # eusilc_build_views_lowmem.R) can load only the two tables they
  # actually need at a time.
  #
  # This does need to hold the full combined object in memory once,
  # right here -- but that's the same thing build_eusilc_database()
  # already held in memory just before saving it, so if that step
  # finished successfully, this one should too.

  master_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_master.rds", toupper(release_type)))
  if (!file.exists(master_path)) {
    stop(sprintf("Master file not found: %s", master_path))
  }

  message(sprintf("Reading %s ...", master_path))
  db <- readRDS(master_path)

  for (tbl in names(db)) {
    out_path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_%s.rds", toupper(release_type), tbl))
    saveRDS(db[[tbl]], out_path)
    if (is.data.frame(db[[tbl]])) {
      message(sprintf("  Saved %s (%d rows x %d cols)", out_path, nrow(db[[tbl]]), ncol(db[[tbl]])))
    } else {
      message(sprintf("  Saved %s", out_path))
    }
  }

  rm(db)
  gc(verbose = FALSE)
  message("Done. You can now load individual tables with readRDS() instead of the combined master file.")
}
