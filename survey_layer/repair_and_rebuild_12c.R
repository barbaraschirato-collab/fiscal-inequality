# =====================================================================
# repair_and_rebuild_12c.R
# ---------------------------------------------------------------------
# Two defects to repair before the 12-country file is analysis-ready.
#
# DEFECT 1 (mine): my fix scripts round-tripped the masters through
#   openxlsx readWorkbook/writeData, which set target_population_found
#   to TRUE on EVERY row. The engine's in-scope filter is
#   `target_population_found == TRUE`, so it now processes all rows and
#   NO CONDITIONS ballooned (new-6: 1,528 -> 4,102). OK/PARTIAL are
#   unaffected, but coverage denominators are wrong.
#   FIX: restore the flag from the ORIGINAL Extended source files.
#
# DEFECT 2: the 12-country merge takes its OLD-6 half from
#   Fiscal_Dataset_EUSILC_2004_2024_FINAL.xlsx, which predates the
#   status corrections -> only 5 of the 91 old-6 corrections are in the
#   merged file. That file must be REBUILT from the corrected master
#   before merging.
# =====================================================================

library(openxlsx)

base_dir  <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
fisc_dir  <- file.path(base_dir, "Fiscal Incidence")
# folder holding the ORIGINAL <CC>_1994_2024_Extended.xlsx files:
ext_dir   <- fisc_dir     # <-- EDIT if they live elsewhere

MASTER_OLD <- file.path(fisc_dir, "Fiscal_Dataset_MASTER_FINAL.xlsx")
MASTER_NEW <- file.path(fisc_dir, "Fiscal_Dataset_NEW6_MASTER.xlsx")

## ---------------------------------------------------------------
## STEP 1 — restore target_population_found from the Extended sources
## ---------------------------------------------------------------
restore_flag <- function(master_path, ext_files, id_offset = 0L) {
  wb <- loadWorkbook(master_path)
  d  <- readWorkbook(wb, sheet = "Data_Corrected", check.names = FALSE)

  ext <- do.call(rbind, lapply(ext_files, function(f) {
    if (!file.exists(f)) { warning("missing ", f); return(NULL) }
    x <- readWorkbook(f, sheet = "Data", check.names = FALSE)
    x[x$Year >= 2004, c("Country","Year","Measure","target_population_found")]
  }))
  if (is.null(ext)) { cat("no Extended files found -- SKIP\n"); return(invisible()) }

  key_d <- paste(d$Country, d$Year, substr(as.character(d$Measure), 1, 60))
  key_e <- paste(ext$Country, ext$Year, substr(as.character(ext$Measure), 1, 60))
  ext   <- ext[!duplicated(key_e), ]; key_e <- key_e[!duplicated(key_e)]

  idx <- match(key_d, key_e)
  before <- sum(d$target_population_found %in% c(TRUE, "TRUE", 1))
  d$target_population_found[!is.na(idx)] <-
      ext$target_population_found[idx[!is.na(idx)]]
  after <- sum(d$target_population_found %in% c(TRUE, "TRUE", 1))
  cat(sprintf("%s: matched %d/%d rows | TRUE %d -> %d\n",
              basename(master_path), sum(!is.na(idx)), nrow(d), before, after))

  removeWorksheet(wb, "Data_Corrected"); addWorksheet(wb, "Data_Corrected")
  writeData(wb, "Data_Corrected", d); saveWorkbook(wb, master_path, overwrite = TRUE)
}

restore_flag(MASTER_NEW, file.path(ext_dir, paste0(
  c("NLD","HEL","FIN","DNK","BEL","AUT"), "_1994_2024_Extended.xlsx")))
restore_flag(MASTER_OLD, file.path(ext_dir, "Fiscal_Dataset_1994_2024_Extended.xlsx"))
# EXPECT: NEW6 TRUE 5409 -> 2782 ; OLD6 TRUE 6218 -> ~3240
# If matched rows are low, the Measure text differs -- tell me and we'll
# key on row_id instead.

## ---------------------------------------------------------------
## STEP 2 — re-run the engine on BOTH masters (corrections now in scope)
## ---------------------------------------------------------------
# OLD6 <- c("DE","ES","FR","IE","IT","PT"); NEW6 <- c("NL","EL","FI","DK","BE","AT")
# source(file.path(pipeline_dir,"eusilc_fiscal_eligibility_from_corrected_PATCHED.R"))
# eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_OLD, OLD6)
# eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_NEW, NEW6)
# EXPECT the console to report ~3240 and ~2782 in-scope again.

## ---------------------------------------------------------------
## STEP 3 — REBUILD the old-6 rich file from the CORRECTED master
##          (this is what was stale, causing 86 of 91 corrections to be lost)
## ---------------------------------------------------------------
rebuild_old6_rich <- function() {
  ext <- readWorkbook(file.path(ext_dir, "Fiscal_Dataset_1994_2024_Extended.xlsx"),
                      sheet = "Data", check.names = FALSE)
  ext$row_id <- seq_len(nrow(ext))
  ext <- ext[ext$Year >= 2004, ]

  mas <- readWorkbook(file.path(fisc_dir, "Fiscal_Dataset_MASTER_FINAL_with_shares.xlsx"),
                      sheet = "Data_Corrected", check.names = FALSE)
  cc  <- grep("_corrected$", names(mas), value = TRUE)
  keep <- c("row_id", cc, "eligible_share_pct","eligible_share_pct_geo","geo_scale_weight",
            "eligibility_status","eligibility_confidence","eligibility_flag",
            "eligibility_conditions_applied","correction_notes","n_corrections")
  keep <- intersect(keep, names(mas))
  mas <- mas[, keep]
  names(mas)[match(cc, names(mas))] <- paste0("EUSILC_", sub("_corrected$", "", cc))

  drop <- grep("^(HBS_|LFS_|SES_|ECHP_|EU-SILC_|EUSILC_)", names(ext), value = TRUE)
  ext  <- ext[, setdiff(names(ext), drop), drop = FALSE]

  out <- merge(ext, mas, by = "row_id", all.x = TRUE, sort = FALSE)
  out <- out[order(out$Country, out$Year), ]
  dest <- file.path(fisc_dir, "Fiscal_Dataset_EUSILC_2004_2024_FINAL.xlsx")
  write.xlsx(out, dest, overwrite = TRUE)
  cat(sprintf("Rebuilt %s: %d rows x %d cols\n", basename(dest), nrow(out), ncol(out)))
}
# rebuild_old6_rich()

## ---------------------------------------------------------------
## STEP 4 — re-finalize + re-merge (merge_twelve_robust.R)
## ---------------------------------------------------------------
# Verify afterwards: row 4433 (DEU 2022) should NO LONGER show RB211=3.
