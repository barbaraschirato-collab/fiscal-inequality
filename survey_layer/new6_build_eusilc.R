# =====================================================================
# new6_build_eusilc.R
# ---------------------------------------------------------------------
# Builds the EU-SILC microdata for the six NEW countries so that
#   EU_SILC_CROSS_merged_{NL,EL,FI,DK,BE,AT}.rds
# exist, which is what the eligibility engine needs.
#
# Uses your existing eusilc_add_country(), which APPENDS to the already
# built database rather than rebuilding DE/ES/FR/IE/IT/PT from scratch.
#
# RUN STEP BY STEP. Step 0 is a dry check that costs nothing --
# do not skip it, it prevents a multi-hour run failing at the end.
# =====================================================================

## ---------- SETUP ----------
setwd(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()))
pipeline_dir <- getwd()
source(file.path(pipeline_dir, "00_load_pipeline.R"))
cfg <- eusilc_config()

NEW6 <- c("NL", "EL", "FI", "DK", "BE", "AT")


# =====================================================================
# STEP 0  — DRY CHECK: are the raw CSVs on disk for the new six?
# =====================================================================
# Expected layout (same as the existing countries):
#   <cross_root>/<CC>/<YEAR>/UDB_c<CC><yy><D|R|H|P>.csv
#   e.g. .../EU-SILC_CROSS_EU27_25-12/NL/2020/UDB_cNL20D.csv

cat("cross_root:", cfg$cross_root, "\n")
cat("exists:", dir.exists(cfg$cross_root), "\n\n")
cat("Country folders present under cross_root:\n")
print(sort(list.dirs(cfg$cross_root, recursive = FALSE, full.names = FALSE)))

cat("\n--- raw-file coverage per new country (cross-sectional) ---\n")
precheck <- function(cfg, ccs) {
  out <- list()
  for (cc in ccs) {
    cdir <- file.path(cfg$cross_root, cc)
    if (!dir.exists(cdir)) {
      cat(sprintf("  %-3s FOLDER MISSING (%s)\n", cc, cdir)); next
    }
    yrs <- sort(as.integer(list.dirs(cdir, recursive = FALSE, full.names = FALSE)))
    yrs <- yrs[!is.na(yrs)]
    n_ok <- 0; incomplete <- c()
    for (y in yrs) {
      yy <- sprintf("%02d", y %% 100)
      f <- file.path(cdir, y, sprintf("UDB_c%s%s%s.csv", cc, yy, c("D","R","H","P")))
      k <- sum(file.exists(f))
      if (k == 4) n_ok <- n_ok + 1 else if (k > 0) incomplete <- c(incomplete, y)
    }
    cat(sprintf("  %-3s years on disk: %d (%s-%s) | complete D/R/H/P: %d%s\n",
                cc, length(yrs),
                if (length(yrs)) min(yrs) else NA, if (length(yrs)) max(yrs) else NA,
                n_ok,
                if (length(incomplete)) sprintf(" | INCOMPLETE: %s",
                     paste(incomplete, collapse = ",")) else ""))
    out[[cc]] <- n_ok
  }
  invisible(out)
}
precheck(cfg, NEW6)

# GATE:
#  * Every country should show complete D/R/H/P for most years 2004-2024.
#  * GREECE: Eurostat uses "EL". If your folder is "GR", either rename it to
#    "EL" or use NEW6 <- c("NL","GR","FI","DK","BE","AT") consistently
#    EVERYWHERE (config, build, engine, fiscal `country` column).
#  * If a country folder is missing entirely, you need to download that
#    country's UDB from Eurostat before continuing.
#
# STOP HERE and send me this output if anything looks off.


# =====================================================================
# STEP 1  — add the six countries to the config
# =====================================================================
# Open eusilc_config.R and change line ~30 to:
#
#   cfg$countries <- c("DE","ES","FR","IE","IT","PT",
#                      "NL","EL","FI","DK","BE","AT")
#
# then re-source and confirm:
source(file.path(pipeline_dir, "eusilc_config.R"))
cfg <- eusilc_config()
cfg$output_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
stopifnot(all(NEW6 %in% cfg$countries))
cat("config now has", length(cfg$countries), "countries:", paste(cfg$countries, collapse=", "), "\n")


# =====================================================================
# STEP 2  — build, ONE COUNTRY AT A TIME, cross-sectional only
# =====================================================================
# release_types = "cross" is deliberate: merged_<CC>.rds is a
# cross-sectional product, and skipping "long" avoids hours of work and
# a lot of peak memory you don't need for the eligibility engine.
#
# Run these ONE AT A TIME. After each, check the console, then consider
# restarting R (Ctrl+Shift+F10 in RStudio) before the next to keep memory
# clean -- the P (personal) register is wide and memory-hungry.

# eusilc_add_country(cfg, "AT", release_types = "cross")   # smallest first
# eusilc_add_country(cfg, "DK", release_types = "cross")
# eusilc_add_country(cfg, "FI", release_types = "cross")
# eusilc_add_country(cfg, "BE", release_types = "cross")
# eusilc_add_country(cfg, "EL", release_types = "cross")
eusilc_add_country(cfg, "NL", release_types = "cross")  # largest last

# WHAT TO WATCH per country:
#   [1/8] inventory: "N files found, M missing" -- a few missing years is
#         normal (not every country starts in 2004); many missing = problem.
#   [2-4/8] rows added per register D/R/H/P, duplicates removed.
#   CHECKPOINT message about ID corruption -- see step 3 below.
#   [5/8] household rows added.
#   [6/8] "Saved: ..._person_<CC>.rds" then "..._merged_<CC>.rds"  <-- THE GOAL
#   [8/8] income distribution diagnostics (slower; harmless if it warns).
#
# If a country errors midway, the appends already written are kept and the
# safety check ("already present -- skipping append") makes a re-run safe.


# =====================================================================
# STEP 3  — ID-corruption checkpoint
# =====================================================================
# Historically FR (2015-2024), IT (2022-2024) and ES had IDs written in
# scientific notation, which breaks the person-household join. Check the
# new countries the same way:
for (cc in NEW6) {
  f <- file.path(cfg$output_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cc))
  if (!file.exists(f)) { cat(sprintf("%-3s not built yet\n", cc)); next }
  m <- readRDS(f)
  bad <- sum(grepl("e\\+", as.character(m$RB030)), na.rm = TRUE)
  cat(sprintf("%-3s merged rows: %7d | scientific-notation IDs: %d %s\n",
              cc, nrow(m), bad, if (bad > 0) "<-- RUN eusilc_patch_country_years()" else "OK"))
  rm(m); gc(verbose = FALSE)
}
# If any country shows corrupted IDs, run for the affected years, e.g.:
#   eusilc_patch_country_years(cfg, "cross", "NL", years = 2015:2024)
# then rebuild that country's person + merged:
#   eusilc_build_person_by_country(cfg, "cross", "NL")
#   eusilc_build_merged_by_country(cfg, "cross", "NL")


# =====================================================================
# STEP 4  — confirm the goal, then hand back to new6_steps_3_to_5.R
# =====================================================================
for (cc in NEW6) {
  f <- file.path(cfg$output_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cc))
  cat(sprintf("  %-3s %s\n", cc, if (file.exists(f)) "FOUND" else "MISSING"))
}
# GATE: all six FOUND -> go back to new6_steps_3_to_5.R and run STEP 3b
#       (availability_sweep) before computing any eligibility.
