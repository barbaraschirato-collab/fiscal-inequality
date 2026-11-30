eusilc_build_all_annual_panels <- function(cfg, complete_years) {
  # EUSILC_BUILD_ALL_ANNUAL_PANELS  Build all 82 annual panels.
  # complete_years is the data.frame produced by the inventory check,
  # with columns $country and $year identifying panels where all 4
  # register files (D/R/H/P) exist on disk.
  #
  # Processes one panel at a time to keep memory low -- each panel
  # reads 4 CSVs, joins them, saves the result, and frees memory
  # before moving to the next.
  #
  # Output: one EU_SILC_LONG_<CC>_<YYYY>.rds per panel in cfg$output_dir.
  #
  # Example:
  #   cfg <- eusilc_config()
  #   # build complete_years from inventory (see diagnostics script)
  #   eusilc_build_all_annual_panels(cfg, complete_years)

  n_total <- nrow(complete_years)
  n_done  <- 0
  n_fail  <- 0
  failed  <- character(0)

  for (i in seq_len(n_total)) {
    cty <- complete_years$country[i]
    yr  <- complete_years$year[i]

    # Skip if already built
    out_path <- file.path(cfg$output_dir,
                          sprintf("EU_SILC_LONG_%s_%d.rds", cty, yr))
    if (file.exists(out_path)) {
      message(sprintf("[%d/%d] %s %d: already exists, skipping.",
                      i, n_total, cty, yr))
      n_done <- n_done + 1
      next
    }

    message(sprintf("\n[%d/%d] Building panel: %s %d ---",
                    i, n_total, cty, yr))

    tryCatch({
      eusilc_build_annual_panel(cfg, cty, yr)
      n_done <- n_done + 1
    }, error = function(e) {
      warning(sprintf("FAILED: %s %d -- %s", cty, yr,
                      conditionMessage(e)), call. = FALSE)
      n_fail  <<- n_fail + 1
      failed  <<- c(failed, sprintf("%s_%d", cty, yr))
    })

    gc(verbose = FALSE)
  }

  message(sprintf("\n=== Done: %d panels built, %d failed ===", n_done, n_fail))
  if (n_fail > 0) {
    message("Failed panels:")
    message(paste(" ", failed, collapse = "\n"))
  }
  invisible(failed)
}
