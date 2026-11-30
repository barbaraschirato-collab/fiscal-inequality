# =============================================================================
# EU-SILC DATABASE DIAGNOSTICS
# Runs sanity checks for both cross-sectional and longitudinal releases
# and saves results to a timestamped log file.
#
# Usage:
#   source("00_load_pipeline.R")
#   cfg <- eusilc_config()
#   source("eusilc_diagnostics.R")
#
# Or run standalone (edits paths at the top of this file):
#   Rscript eusilc_diagnostics.R
# =============================================================================

# ---- Setup ------------------------------------------------------------------
if (!exists("cfg")) {
  pipeline_dir <- Sys.getenv("EUSILC_PIPELINE_DIR", getwd())
  source(file.path(pipeline_dir, "00_load_pipeline.R"))
  cfg <- eusilc_config()
}

countries <- cfg$countries
timestamp <- format(Sys.time(), "%Y%m%d_%H%M%S")
log_path  <- file.path(cfg$output_dir,
                       sprintf("diagnostics_%s.txt", timestamp))

# Helper: write to both console and log file
log_con <- file(log_path, open = "wt")
tee <- function(...) {
  msg <- paste0(...)
  message(msg)
  writeLines(msg, log_con)
}

tee("=============================================================")
tee("EU-SILC DATABASE DIAGNOSTICS")
tee(sprintf("Run at: %s", format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
tee(sprintf("Countries: %s", paste(countries, collapse = ", ")))
tee("=============================================================")

# ---- Helper: run checks for one merged file ---------------------------------
check_merged_file <- function(path, label) {
  if (!file.exists(path)) {
    tee(sprintf("  [MISSING] %s", path))
    return(invisible(NULL))
  }
  
  m   <- readRDS(path)
  inc <- suppressWarnings(as.numeric(m$HY020))
  yrs <- sort(unique(suppressWarnings(as.integer(
    if ("RB010" %in% names(m)) m$RB010 else m$DB010))))
  
  # Key columns differ by file type: person files use RB*, household files use DB*
  if ("RB030" %in% names(m)) {
    key_cols <- c("RB010", "RB020", "RB030")
  } else {
    key_cols <- c("DB010", "DB020", "DB030")
  }
  dups <- sum(duplicated(m[, key_cols, with = FALSE]))
  
  tee(sprintf("\n  %s", label))
  tee(sprintf("  Rows          : %d", nrow(m)))
  tee(sprintf("  Year range    : %d - %d  (%d years present)",
              min(yrs), max(yrs), length(yrs)))
  tee(sprintf("  Missing years : %s",
              if (length(setdiff(min(yrs):max(yrs), yrs)) == 0) "none"
              else paste(setdiff(min(yrs):max(yrs), yrs), collapse = ", ")))
  tee(sprintf("  Duplicate p-y : %d  (should be 0)", dups))
  tee(sprintf("  HY020 missing : %.1f%%  (%d rows)",
              100 * mean(is.na(inc)), sum(is.na(inc))))
  tee(sprintf("  HY020 NaN     : %d  (should be 0)", sum(is.nan(inc))))
  tee(sprintf("  HY020 min     : %.0f", min(inc, na.rm = TRUE)))
  tee(sprintf("  HY020 median  : %.0f", median(inc, na.rm = TRUE)))
  tee(sprintf("  HY020 max     : %.0f", max(inc, na.rm = TRUE)))
  tee(sprintf("  HY020 negative: %d rows (%.1f%%) -- self-employment losses",
              sum(inc < 0, na.rm = TRUE),
              100 * mean(inc < 0, na.rm = TRUE)))
  
  # Longitudinal-specific checks (tagged files)
  if ("wave_number" %in% names(m)) {
    rot_len <- max(m$wave_number[!m$extended_trajectory], na.rm = TRUE)
    n_extended <- sum(m$extended_trajectory, na.rm = TRUE)
    # Show full uncapped distribution so the monotonic pattern is visible
    wt_full <- table(m$wave_number)
    tee(sprintf("  Rotation len  : %d years", rot_len))
    tee(sprintf("  Wave dist     : %s",
                paste(sprintf("w%s=%d", names(wt_full), as.integer(wt_full)),
                      collapse = " | ")))
    tee(sprintf("  Extended traj : %d rows (%.1f%%) -- waves above rotation length",
                n_extended,
                100 * mean(m$extended_trajectory, na.rm = TRUE)))
    tee(sprintf("  Cohort range  : %d - %d",
                min(m$cohort_entry_year, na.rm = TRUE),
                max(m$cohort_entry_year, na.rm = TRUE)))
    tee(sprintf("  Re-entry spells (hh_panel_id > 1): %d rows",
                sum(m$hh_panel_id > 1, na.rm = TRUE)))
    
    # Complete panel spells
    wave_counts <- m[, list(max_wave = max(wave_number, na.rm = TRUE)),
                     by = list(RB020, RB030, hh_panel_id)]
    n_complete <- sum(wave_counts$max_wave >= rot_len)
    n_partial  <- sum(wave_counts$max_wave <  rot_len)
    tee(sprintf("  Complete %d-wave spells: %d persons | partial: %d",
                rot_len, n_complete, n_partial))
  }
  
  # DB130 household interview result (cross-sectional)
  if ("DB130" %in% names(m)) {
    tee(sprintf("  DB130 codes   : %s",
                paste(names(table(m$DB130)), collapse = ", ")))
  }
  
  rm(m, inc, yrs); gc(verbose = FALSE)
  invisible(NULL)
}

# ---- File inventory summary -------------------------------------------------
check_inventory <- function(inv_path, release_label) {
  if (!file.exists(inv_path)) return(invisible(NULL))
  inv <- utils::read.csv(inv_path, sep = ";")
  if (!"exists" %in% names(inv)) inv <- utils::read.csv(inv_path)
  n_missing <- sum(!inv$exists)
  tee(sprintf("\n  File inventory (%s): %d expected, %d found, %d missing",
              release_label, nrow(inv),
              sum(inv$exists), n_missing))
  if (n_missing > 0) {
    missing <- inv[!inv$exists, ]
    for (cty in unique(missing$country)) {
      sub <- missing[missing$country == cty, ]
      tee(sprintf("    %s missing: %s (%s)",
                  cty,
                  paste(sort(unique(sub$year)), collapse = ", "),
                  paste(sort(unique(sub$register_type)), collapse = "/")))
    }
  }
}

# =============================================================================
# CROSS-SECTIONAL
# =============================================================================
tee("\n\n#############################################################")
tee("CROSS-SECTIONAL DATABASE")
tee("#############################################################")

check_inventory(
  file.path(cfg$output_dir, "file_inventory_cross.csv"),
  "cross")

tee("\n--- Household dataset ---")
check_merged_file(
  file.path(cfg$output_dir, "EU_SILC_CROSS_household.rds"),
  "EU_SILC_CROSS_household")

tee("\n--- Per-country merged datasets ---")
for (cty in countries) {
  check_merged_file(
    file.path(cfg$output_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cty)),
    sprintf("CROSS merged: %s", cty))
}

# =============================================================================
# LONGITUDINAL
# =============================================================================
tee("\n\n#############################################################")
tee("LONGITUDINAL DATABASE")
tee("#############################################################")

check_inventory(
  file.path(cfg$output_dir, "file_inventory_long.csv"),
  "long")

tee("\n--- Household dataset ---")
check_merged_file(
  file.path(cfg$output_dir, "EU_SILC_LONG_household.rds"),
  "EU_SILC_LONG_household")

tee("\n--- Per-country merged datasets (untagged) ---")
for (cty in countries) {
  check_merged_file(
    file.path(cfg$output_dir, sprintf("EU_SILC_LONG_merged_%s.rds", cty)),
    sprintf("LONG merged: %s", cty))
}

tee("\n--- Per-country merged datasets (tagged with cohort info) ---")
for (cty in countries) {
  tagged_path <- file.path(cfg$output_dir,
                           sprintf("EU_SILC_LONG_merged_%s_tagged.rds", cty))
  if (file.exists(tagged_path)) {
    check_merged_file(tagged_path,
                      sprintf("LONG merged tagged: %s", cty))
  } else {
    tee(sprintf("\n  LONG merged tagged: %s -- NOT YET BUILT", cty))
  }
}

# =============================================================================
# SUMMARY
# =============================================================================
tee("\n\n#############################################################")
tee("KNOWN DELIVERY GAPS (document in thesis data appendix)")
tee("#############################################################")
tee("Cross-sectional:")
tee("  DE 2004    : all 4 register files absent -- year entirely missing")
tee("  IT 2010    : P-file had non-standard name (UDB_cIT10P_release_17-09.csv)")
tee("               -- patched and incorporated")
tee("Longitudinal:")
tee("  DE         : only 4 years delivered (2018, 2019, 2023, 2024)")
tee("  ES, FR, IT : 2004 absent")
tee("  IE         : 2004, 2010, 2011 absent")

tee("\n\n=============================================================")
tee("DIAGNOSTICS COMPLETE")
tee(sprintf("Log saved to: %s", log_path))
tee("=============================================================")

close(log_con)
message(sprintf("\nFull log saved to: %s", log_path))