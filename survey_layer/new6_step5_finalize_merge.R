# =====================================================================
# new6_step5_finalize_merge.R
# ---------------------------------------------------------------------
# STEP 5: finalize the six new countries (weighted shares + confidence +
# geo layer), then merge with the original six into one 12-country file.
#
# IMPORTANT TRAP THIS AVOIDS:
# finalize_eligibility_shares.R ends with an auto-run line that fires on
# the ORIGINAL master using cfg$countries. Now that cfg$countries has all
# twelve, that auto-run would try to join all 12 countries' CSVs onto a
# master that only contains the original six -> confusing half-empty
# output. The SKIP_AUTORUN flag below prevents it; we then call the
# function explicitly, once per master file.
# =====================================================================

## ---------- SETUP ----------
setwd(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()))
pipeline_dir <- getwd()
source(file.path(pipeline_dir, "00_load_pipeline.R"))
cfg <- eusilc_config()

base_dir  <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
fisc_dir  <- file.path(base_dir, "Fiscal Incidence")
cfg$output_dir <- base_dir

OLD6 <- c("DE","ES","FR","IE","IT","PT")
NEW6 <- c("NL","EL","FI","DK","BE","AT")

SKIP_AUTORUN <- TRUE                      # <-- must be set BEFORE sourcing
source(file.path(pipeline_dir, "finalize_eligibility_shares.R"))


# =====================================================================
# 5a. Finalize the NEW six
# =====================================================================
finalize_eligibility_shares(
  cfg,
  master_path = file.path(fisc_dir, "Fiscal_Dataset_NEW6_MASTER.xlsx"),
  out_path    = file.path(fisc_dir, "Fiscal_Dataset_NEW6_with_shares.xlsx"),
  countries   = NEW6
)
# GATE: expect ~1259 rows with a share, and a confidence ok/low/flagged split.
# NOTE: region_nuts2_scaling.csv holds ITALIAN NUTS2 shares only, so DB040
#       measures in the new six get geo weight = 1 (no rescaling). Safe.
#       Denmark's NUTS1 is a single region (DK0) so region targeting is
#       vacuous there anyway.


# =====================================================================
# 5b. (optional) refresh the ORIGINAL six with the same layer
# =====================================================================
# finalize_eligibility_shares(
#   cfg,
#   master_path = file.path(fisc_dir, "Fiscal_Dataset_MASTER_FINAL.xlsx"),
#   out_path    = file.path(fisc_dir, "Fiscal_Dataset_MASTER_FINAL_with_shares.xlsx"),
#   countries   = OLD6
# )


# =====================================================================
# 5c. MERGE into the 12-country database
# =====================================================================
merge_twelve <- function(fisc_dir) {
  if (!requireNamespace("openxlsx", quietly = TRUE))
    stop("install.packages('openxlsx')")
  f_old <- file.path(fisc_dir, "Fiscal_Dataset_EUSILC_2004_2024_FINAL.xlsx")
  f_new <- file.path(fisc_dir, "Fiscal_Dataset_NEW6_with_shares.xlsx")
  stopifnot(file.exists(f_old), file.exists(f_new))

  a <- openxlsx::readWorkbook(f_old, sheet = "Data",           check.names = FALSE)
  b <- openxlsx::readWorkbook(f_new, sheet = "Data_Corrected", check.names = FALSE)

  # the old file stores EUSILC_<VAR> (already corrected);
  # the new file stores <VAR>_corrected -> rename to match, drop _original
  cc <- grep("_corrected$", names(b), value = TRUE)
  names(b)[match(cc, names(b))] <- paste0("EUSILC_", sub("_corrected$", "", cc))
  b <- b[, !grepl("_original$", names(b)), drop = FALSE]

  # harmonise the impact-in-%GDP naming if it differs between files
  common <- intersect(names(a), names(b))
  cat(sprintf("old cols %d | new cols %d | common %d\n", ncol(a), ncol(b), length(common)))
  miss_a <- setdiff(names(a), common); miss_b <- setdiff(names(b), common)
  if (length(miss_a)) cat("  dropped from OLD:", paste(head(miss_a, 12), collapse=", "), "\n")
  if (length(miss_b)) cat("  dropped from NEW:", paste(head(miss_b, 12), collapse=", "), "\n")

  out <- rbind(a[, common, drop = FALSE], b[, common, drop = FALSE])
  out <- out[order(out$Country, out$Year), ]

  dest <- file.path(fisc_dir, "Fiscal_Dataset_EUSILC_12C_2004_2024_FINAL.xlsx")
  openxlsx::write.xlsx(out, dest, overwrite = TRUE)
  cat(sprintf("\nSaved: %s\n  %d rows x %d cols | countries: %s\n",
              dest, nrow(out), ncol(out),
              paste(sort(unique(out$Country)), collapse=", ")))
  cat(sprintf("  rows with a weighted share: %d\n",
              sum(!is.na(out$eligible_share_pct))))
  invisible(out)
}

twelve <- merge_twelve(fisc_dir)

# ---- final sanity ----
cat("\n--- rows per country ---\n"); print(table(twelve$Country))
cat("\n--- eligibility_confidence ---\n"); print(table(twelve$eligibility_confidence, useNA = "ifany"))
