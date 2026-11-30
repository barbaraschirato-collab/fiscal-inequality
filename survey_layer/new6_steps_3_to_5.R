# =====================================================================
# new6_steps_3_to_5.R
# ---------------------------------------------------------------------
# Extends the eligibility pipeline to the six NEW countries
#   NL (Netherlands) | EL (Greece) | FI (Finland)
#   DK (Denmark)     | BE (Belgium) | AT (Austria)
#
# Steps 1-2 are already done -> Fiscal_Dataset_NEW6_MASTER.xlsx
#   (sheet "Data_Corrected", engine-ready: `country` ISO2, <VAR>_corrected,
#    target_population_found; 2,782 targeted measures, 1,259 with conditions)
#
# RUN EACH STEP SEPARATELY and check the gate before moving on.
# =====================================================================

## ---------- SETUP (run once) ----------
setwd(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()))
pipeline_dir <- getwd()
source(file.path(pipeline_dir, "00_load_pipeline.R"))
cfg <- eusilc_config()

base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
cfg$output_dir <- base_dir                      # override stale getwd()-derived path

NEW6 <- c("NL","EL","FI","DK","BE","AT")
new6_master <- file.path(base_dir, "Fiscal Incidence", "Fiscal_Dataset_NEW6_MASTER.xlsx")

# the patched engine (v2 bridge + RB050 weighting)
source(file.path(pipeline_dir, "eusilc_fiscal_eligibility_from_corrected_PATCHED.R"))


# =====================================================================
# STEP 3  — do the merged microdata exist, and do the bridges hold?
# =====================================================================
# 3a. Which merged files are present?
cat("\n--- merged EU-SILC files for the new six ---\n")
for (cc in NEW6) {
  f <- file.path(base_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cc))
  cat(sprintf("  %-3s %s\n", cc, if (file.exists(f)) "FOUND" else "MISSING"))
}
# NOTE Greece: EU-SILC uses "EL". If your build wrote "GR", either rename the
# file to ..._EL.rds or set NEW6 <- sub("EL","GR",NEW6) consistently.
#
# GATE: all six FOUND. If any are MISSING, build them first with
#   build_eusilc_database.R for those countries, then return here.

# 3b. Variable availability + weights (uses the sweep from before)
source(file.path(pipeline_dir, "availability_sweep.R"))   # defines availability_sweep()
availability_sweep(cfg, countries = NEW6)
#
# GATE: expect PL030 ~2004-2009 | PL031 ~2009-2020 | RB211 & PL040A 2021-2024,
#       and weight = RB050 everywhere.
# WATCH: DK / FI / NL are REGISTER-based. If PL031 or PL040A comes back
#        "absent"/"empty" for them, paste the table to me BEFORE step 4 —
#        the bridge year-cutoffs may need a country-specific variant.


# =====================================================================
# STEP 4  — compute eligibility for the new six
# =====================================================================
stopifnot(file.exists(new6_master))
eusilc_fiscal_eligibility_from_corrected(cfg, new6_master, NEW6)
#
# GATE, watch the console for:
#   (a) "Total in-scope targeted measures: 2782"
#   (b) "Using survey weight: RB050" for EVERY country (not the unweighted warning)
#   (c) a status breakdown per country with no error
# Writes eligibility_corrected_{NL,EL,FI,DK,BE,AT}.csv into base_dir.

# 4b. quick post-run check (reuses the audit, restricted to the new six)
source(file.path(pipeline_dir, "post_run_audit.R"))       # defines post_run_audit()
post_run_audit(cfg, countries = NEW6)
#
# GATE: bug-death checks [3] BOTH ZERO (no impossible PL040A 5-11, no PL030=7
#       for non-military). Usable-at-0% should be low. If [3] is non-zero,
#       stop and send me the offending rows.


# =====================================================================
# STEP 5  — finalize the new six, then merge with the original six
# =====================================================================
# 5a. finalize: attach weighted shares + confidence + geo layer
source(file.path(pipeline_dir, "finalize_eligibility_shares.R"))  # defines the function
finalize_eligibility_shares(
  cfg,
  master_path = new6_master,
  out_path    = file.path(base_dir, "Fiscal Incidence",
                          "Fiscal_Dataset_NEW6_with_shares.xlsx"),
  countries   = NEW6
)
# NOTE on geo weights: region_nuts2_scaling.csv currently holds ITALIAN NUTS2
# shares only, so DB040 measures in the new six get weight = 1 (no rescaling).
# That is safe (no wrong scaling), but if you want NL/EL/FI/BE/AT region
# measures scaled, add their NUTS2 population shares to that CSV — the script
# picks up any rows you add, no code change needed.
# DENMARK: NUTS1 is a single region (DK0), so region targeting is vacuous there.

# 5b. MERGE the two halves into the 12-country database
#     (send me the six new eligibility CSVs and I'll build the merged file,
#      or run this to produce a straight row-bind of the two finalized files)
merge_twelve <- function(base_dir) {
  f_old <- file.path(base_dir, "Fiscal Incidence", "Fiscal_Dataset_EUSILC_2004_2024_FINAL.xlsx")
  f_new <- file.path(base_dir, "Fiscal Incidence", "Fiscal_Dataset_NEW6_with_shares.xlsx")
  stopifnot(file.exists(f_old), file.exists(f_new))
  a <- openxlsx::readWorkbook(f_old, sheet = "Data",           check.names = FALSE)
  b <- openxlsx::readWorkbook(f_new, sheet = "Data_Corrected", check.names = FALSE)

  # harmonize: the original file stores EUSILC_<VAR> (already corrected);
  # the new file stores <VAR>_corrected. Rename the latter to match.
  cc <- grep("_corrected$", names(b), value = TRUE)
  names(b)[match(cc, names(b))] <- paste0("EUSILC_", sub("_corrected$", "", cc))
  b <- b[, !grepl("_original$", names(b)), drop = FALSE]

  common <- intersect(names(a), names(b))
  cat(sprintf("Common columns: %d | old rows: %d | new rows: %d\n",
              length(common), nrow(a), nrow(b)))
  out <- rbind(a[, common, drop = FALSE], b[, common, drop = FALSE])
  out <- out[order(out$Country, out$Year), ]

  dest <- file.path(base_dir, "Fiscal Incidence",
                    "Fiscal_Dataset_EUSILC_12C_2004_2024_FINAL.xlsx")
  openxlsx::write.xlsx(out, dest, overwrite = TRUE)
  cat("Saved:", dest, "|", nrow(out), "rows,", ncol(out), "cols\n")
  invisible(out)
}
# merge_twelve(base_dir)
