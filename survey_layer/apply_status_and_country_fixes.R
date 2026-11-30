# =====================================================================
# apply_status_and_country_fixes.R
# ---------------------------------------------------------------------
# Two cleaning passes on the targeting data, then a re-run.
#
#  FIX 1 (deterministic, 5 rows): Greece country code.
#        The fiscal dataset wrote RB020 = "GR"; EU-SILC uses "EL".
#        All 5 affected Greek measures currently return a FALSE 0%,
#        including the Social Solidarity Income (GMI), the 2022 fuel
#        pass and the 2023 market pass.
#
#  FIX 2 (reviewed, 248 rows): employment-status miscoding.
#        Measures whose text unambiguously describes one group but whose
#        PL031 code says another -- e.g. German Kurzarbeit and Italian
#        cassa integrazione coded as RETIRED, the Greek EKAS pensioners'
#        allowance coded as UNEMPLOYED.
#        Driven by status_corrections_review.csv, which has a `tier`
#        column: very_strong (32) / strong (70) / moderate (146).
#
# APPLY_TIERS below controls how aggressive you want to be.
# Start with very_strong+strong, inspect, then decide on moderate.
# =====================================================================

if (!requireNamespace("openxlsx", quietly = TRUE)) stop("install.packages('openxlsx')")
library(openxlsx)

base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
fisc_dir <- file.path(base_dir, "Fiscal Incidence")

MASTER_OLD <- file.path(fisc_dir, "Fiscal_Dataset_MASTER_FINAL.xlsx")   # original six
MASTER_NEW <- file.path(fisc_dir, "Fiscal_Dataset_NEW6_MASTER.xlsx")    # new six
REVIEW     <- file.path(fisc_dir, "status_corrections_review.csv")      # <- put the CSV here

APPLY_TIERS <- c("very_strong", "strong", "moderate")     # add "moderate" once you've eyeballed it

fixes <- read.csv(REVIEW, stringsAsFactors = FALSE)
fixes <- fixes[fixes$tier %in% APPLY_TIERS, ]
cat(sprintf("Applying %d status corrections (tiers: %s)\n",
            nrow(fixes), paste(APPLY_TIERS, collapse = "+")))

patch_master <- function(path, fixes) {
  if (!file.exists(path)) { cat("SKIP (not found):", path, "\n"); return(invisible()) }
  wb <- loadWorkbook(path)
  d  <- readWorkbook(wb, sheet = "Data_Corrected", check.names = FALSE)
  stopifnot("row_id" %in% names(d))

  n_gr <- 0; n_st <- 0
  # ---- FIX 1: RB020 GR -> EL ----
  if ("RB020_corrected" %in% names(d)) {
    hit <- !is.na(d$RB020_corrected) & trimws(d$RB020_corrected) == "GR"
    n_gr <- sum(hit)
    d$RB020_corrected[hit] <- "EL"
  }
  # ---- FIX 2: PL031 status recoding ----
  if ("PL031_corrected" %in% names(d)) {
    sub <- fixes[fixes$row_id %in% d$row_id, ]
    if (nrow(sub)) {
      idx <- match(sub$row_id, d$row_id)
      old_vals <- d$PL031_corrected[idx]
      d$PL031_corrected[idx] <- as.character(sub$new_PL031_corrected)
      n_st <- nrow(sub)
      # append to the audit trail
      if (!"correction_notes" %in% names(d)) d$correction_notes <- ""
      d$correction_notes[idx] <- paste0(
        ifelse(is.na(d$correction_notes[idx]) | d$correction_notes[idx] == "",
               "", paste0(d$correction_notes[idx], "; ")),
        sprintf("PL031: semantic audit recoded %s -> %s (text implies %s)",
                ifelse(is.na(old_vals), "NA", old_vals),
                sub$new_PL031_corrected, sub$text_implies))
    }
  }
  removeWorksheet(wb, "Data_Corrected"); addWorksheet(wb, "Data_Corrected")
  writeData(wb, "Data_Corrected", d)
  saveWorkbook(wb, path, overwrite = TRUE)
  cat(sprintf("  %s: GR->EL %d rows | status recoded %d rows\n",
              basename(path), n_gr, n_st))
}

patch_master(MASTER_OLD, fixes)
patch_master(MASTER_NEW, fixes)

# =====================================================================
# RE-RUN the engine on both halves, then re-finalize and re-merge
# =====================================================================
# (setup as usual: 00_load_pipeline.R, cfg, base_dir override,
#  source the PATCHED engine)
#
# OLD6 <- c("DE","ES","FR","IE","IT","PT")
# NEW6 <- c("NL","EL","FI","DK","BE","AT")
#
# eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_OLD, OLD6)
# eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_NEW, NEW6)
#
# SKIP_AUTORUN <- TRUE
# source(file.path(pipeline_dir, "finalize_eligibility_shares.R"))
# finalize_eligibility_shares(cfg, MASTER_OLD,
#     file.path(fisc_dir,"Fiscal_Dataset_MASTER_FINAL_with_shares.xlsx"), OLD6)
# finalize_eligibility_shares(cfg, MASTER_NEW,
#     file.path(fisc_dir,"Fiscal_Dataset_NEW6_with_shares.xlsx"), NEW6)
#
# then re-run merge_twelve_robust.R
#
# WHAT TO EXPECT AFTER THE RE-RUN:
#   * the 5 Greek measures move off 0% (GMI should land in the low single
#     digits -- it is a tightly means-tested scheme)
#   * Kurzarbeit / cassa integrazione move from the pensioner bucket into
#     the employee bucket, raising employee shares to ~30-45%
#   * the pensioner bucket shrinks slightly and becomes cleaner
