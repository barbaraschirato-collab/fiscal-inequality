build_eusilc_database <- function(cfg, release_types = c("cross", "long")) {
  # BUILD_EUSILC_DATABASE  Build the full EU-SILC database(s) and save to disk.
  # build_eusilc_database(cfg) builds both the cross-sectional and
  # longitudinal databases using the paths/settings in cfg (see
  # eusilc_config.R), and saves one .rds file per release type into
  # cfg$output_dir:
  #     EU_SILC_CROSS_master.rds
  #     EU_SILC_LONG_master.rds
  # Each .rds file contains a named list with:
  #     D, R, H, P          -- one data.table per register type, all
  #                             countries and years stacked
  #     file_inventory       -- data.frame of every expected file and
  #                             whether it was found
  # A human-readable copy of the inventory is also written as
  # file_inventory_<release>.csv for quick auditing in Excel.
  #
  # build_eusilc_database(cfg, "cross") builds only that release type --
  # worth doing cross and long as two separate calls (ideally two
  # separate R sessions) rather than the default of both in one call,
  # since each one's peak memory usage doesn't need to overlap with the
  # other's.
  #
  # Example:
  #   cfg <- eusilc_config()
  #   build_eusilc_database(cfg, "cross")

  if (!dir.exists(cfg$output_dir)) {
    dir.create(cfg$output_dir, recursive = TRUE)
  }

  for (rt in release_types) {
    message(sprintf("\n=== Building %s-sectional EU-SILC database ===", rt))

    inv <- eusilc_build_inventory(cfg, rt)
    n_missing <- sum(!inv$exists)
    if (n_missing > 0) {
      message(sprintf("  WARNING: %d of %d expected files were not found.",
                       n_missing, nrow(inv)))
      message(sprintf("  (See file_inventory in the saved .rds file, or the"))
      message(sprintf("   file_inventory_%s.csv, for exactly which ones.)", rt))
    } else {
      message(sprintf("  All %d expected files found.", nrow(inv)))
    }

    db <- list()
    for (r in cfg$register_types) {
      db[[r]] <- eusilc_load_register(inv, r)
      # eusilc_load_register holds every individual file in memory at
      # once just before stacking them; once that's done and stacked
      # into db[[r]], that intermediate memory is dead weight. Force
      # reclaiming it now rather than waiting on R's lazy GC, since the
      # next register type (especially P -- personal data, usually the
      # widest file) is about to need its own headroom.
      gc(verbose = FALSE)
    }
    db$file_inventory <- inv

    out_file <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_master.rds", toupper(rt)))
    saveRDS(db, out_file)
    message(sprintf("  Saved: %s", out_file))

    data.table::fwrite(inv, file.path(cfg$output_dir, sprintf("file_inventory_%s.csv", rt)))

    rm(db)
    gc(verbose = FALSE)
  }

  message("\nDone.")
}
