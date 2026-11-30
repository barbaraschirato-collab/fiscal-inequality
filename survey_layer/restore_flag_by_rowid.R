# =====================================================================
# restore_flag_by_rowid.R
# ---------------------------------------------------------------------
# The text-keyed restore in repair_and_rebuild_12c.R only partly worked
# (OLD6 left 4,328 TRUE instead of ~3,240) because it matched on
# Country+Year+Measure text, which is not unique/stable.
#
# This version keys on row_id, which IS exact:
#   OLD6 master row_id == row position in Fiscal_Dataset_1994_2024_Extended
#   NEW6 master row_id == 100001.. as constructed in step 1-2
# Verified coverage: 6218/6218 and 5409/5409 row_ids matched.
#
# Apply target_population_found_restore.csv (11,627 rows, 6,651 TRUE).
# Put that CSV in the Fiscal Incidence folder first.
# =====================================================================

library(openxlsx)

base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
fisc_dir <- file.path(base_dir, "Fiscal Incidence")

MASTER_OLD <- file.path(fisc_dir, "Fiscal_Dataset_MASTER_FINAL.xlsx")
MASTER_NEW <- file.path(fisc_dir, "Fiscal_Dataset_NEW6_MASTER.xlsx")
RESTORE    <- file.path(fisc_dir, "target_population_found_restore.csv")

stopifnot(file.exists(RESTORE))
rf <- read.csv(RESTORE, stringsAsFactors = FALSE)
rf$flag <- toupper(trimws(rf$target_population_found)) == "TRUE"
cat(sprintf("restore file: %d rows, %d TRUE\n", nrow(rf), sum(rf$flag)))

apply_flag <- function(path) {
  if (!file.exists(path)) { cat("SKIP:", path, "\n"); return(invisible()) }
  wb <- loadWorkbook(path)
  d  <- readWorkbook(wb, sheet = "Data_Corrected", check.names = FALSE)

  idx <- match(d$row_id, rf$row_id)
  hit <- !is.na(idx)
  before <- sum(d$target_population_found %in% c(TRUE, "TRUE", 1))
  d$target_population_found[hit] <- rf$flag[idx[hit]]
  after  <- sum(d$target_population_found %in% c(TRUE, "TRUE", 1))

  cat(sprintf("%s: matched %d/%d row_ids | TRUE %d -> %d\n",
              basename(path), sum(hit), nrow(d), before, after))
  if (sum(hit) < nrow(d))
    warning(sum(!hit), " row_ids not in the restore file -- left unchanged")

  removeWorksheet(wb, "Data_Corrected"); addWorksheet(wb, "Data_Corrected")
  writeData(wb, "Data_Corrected", d)
  saveWorkbook(wb, path, overwrite = TRUE)
}

apply_flag(MASTER_OLD)   # EXPECT: matched 6218/6218 | TRUE 4328 -> 3869
apply_flag(MASTER_NEW)   # EXPECT: matched 5409/5409 | TRUE 2863 -> 2782

# (OLD6 shows 3869 because that counts ALL years; the engine additionally
#  filters Year 2004-2024, giving the familiar 3,240 in-scope.)

# =====================================================================
# THEN, in order:
#
# 1) re-run the engine on BOTH masters
#      eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_OLD, OLD6)
#      eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_NEW, NEW6)
#    GATE: console must say 3240 and 2782 in-scope again.
#
# 2) re-finalize both
#      SKIP_AUTORUN <- TRUE
#      source(file.path(pipeline_dir,"finalize_eligibility_shares.R"))
#      finalize_eligibility_shares(cfg, MASTER_OLD,
#         file.path(fisc_dir,"Fiscal_Dataset_MASTER_FINAL_with_shares.xlsx"), OLD6)
#      finalize_eligibility_shares(cfg, MASTER_NEW,
#         file.path(fisc_dir,"Fiscal_Dataset_NEW6_with_shares.xlsx"), NEW6)
#
# 3) REBUILD the old-6 rich file from the CORRECTED master
#    (rebuild_old6_rich() in repair_and_rebuild_12c.R) -- this is the step
#    that was missing, and why only 5 of 91 old-6 corrections reached the
#    merged file.
#
# 4) re-merge (merge_twelve_robust.R)
#
# VERIFY AT THE END: row 4433 (DEU 2022) must NO LONGER show RB211=3.
# =====================================================================
