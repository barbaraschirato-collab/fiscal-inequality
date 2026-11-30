# =====================================================================
# availability_sweep.R   (STEP 2 — pre-run gate)
# One line per country: the year-span over which each activity-status
# variable is populated, plus which personal weight exists. Confirms the
# PL030 -> PL031 -> RB211 timing (validated on ES) holds for all six, and
# that a survey weight is present, BEFORE you re-run the engine.
#
# Run after: setwd + source("00_load_pipeline.R") + cfg <- eusilc_config()
#   source(file.path(pipeline_dir, "availability_sweep.R"))
# =====================================================================

availability_sweep <- function(cfg, countries = cfg$countries) {
  cat("country | PL030      | PL031      | RB211      | PL040A     | weight | RB080\n")
  cat("--------+------------+------------+------------+------------+--------+------\n")
  for (cc in countries) {
    f <- file.path(cfg$output_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cc))
    if (!file.exists(f)) { cat(sprintf("%-7s | FILE MISSING: %s\n", cc, f)); next }
    m  <- as.data.frame(readRDS(f))
    yr <- suppressWarnings(as.integer(as.character(m$RB010)))
    span <- function(v) {
      if (!(v %in% names(m))) return("absent")
      ok <- !is.na(m[[v]]) & trimws(as.character(m[[v]])) != ""
      yy <- sort(unique(yr[ok]))
      if (!length(yy)) return("empty")
      sprintf("%d-%d", min(yy), max(yy))
    }
    wt <- if ("RB050" %in% names(m)) "RB050" else
          if ("PB040" %in% names(m)) "PB040" else "NONE!"
    cat(sprintf("%-7s | %-10s | %-10s | %-10s | %-10s | %-6s | %s\n",
                cc, span("PL030"), span("PL031"), span("RB211"),
                span("PL040A"), wt, span("RB080")))
    rm(m); gc(verbose = FALSE)
  }
  cat("\nEXPECTED PATTERN (from ES): PL030 ~2004-2009 | PL031 ~2009-2020 |",
      "RB211 & PL040A ~2021-2024 | weight present.\n")
  cat("FLAG anything where: RB211/PL040A absent or not reaching 2024;",
      "PL031 not covering 2011-2020; weight = NONE.\n")
}

availability_sweep(cfg)
