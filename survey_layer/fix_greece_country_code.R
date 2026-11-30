# =====================================================================
# fix_greece_country_code.R   (follow-up to apply_status_and_country_fixes.R)
# ---------------------------------------------------------------------
# The status corrections applied cleanly (248/248). The Greece fix did NOT:
# my first patch only touched RB020_corrected, but the offending "GR" is
# actually stored in DB020_corrected (the HOUSEHOLD country code). The
# engine prints it as "RB020=GR" in the conditions string, which is what
# hid it.
#
# 5 rows in the NEW6 master still hold DB020_corrected == "GR" and still
# return a false 0%, including the Social Solidarity Income (GMI), the
# 2022 fuel pass, the 2023 market pass and two ELGA agricultural rows.
#
# This patch sweeps EVERY country-code column (DB020/RB020/HB020/PB020)
# in BOTH masters, so it cannot be hidden in a different one again.
# =====================================================================

if (!requireNamespace("openxlsx", quietly = TRUE)) stop("install.packages('openxlsx')")
library(openxlsx)

base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
fisc_dir <- file.path(base_dir, "Fiscal Incidence")
MASTERS  <- c(file.path(fisc_dir, "Fiscal_Dataset_MASTER_FINAL.xlsx"),
              file.path(fisc_dir, "Fiscal_Dataset_NEW6_MASTER.xlsx"))

# EU-SILC country codes differ from the fiscal dataset's in one case only,
# but sweep defensively for the known aliases.
ALIAS <- c("GR" = "EL",   # Greece: EU-SILC uses EL
           "UK" = "UK")   # (no-op placeholder; add others if they appear)

for (path in MASTERS) {
  if (!file.exists(path)) { cat("SKIP (not found):", path, "\n"); next }
  wb <- loadWorkbook(path)
  d  <- readWorkbook(wb, sheet = "Data_Corrected", check.names = FALSE)

  ccols <- intersect(c("DB020_corrected","RB020_corrected",
                       "HB020_corrected","PB020_corrected"), names(d))
  total <- 0
  for (cl in ccols) {
    v <- trimws(as.character(d[[cl]]))
    for (from in names(ALIAS)) {
      to  <- ALIAS[[from]]
      hit <- !is.na(v) & v == from & from != to
      if (any(hit)) {
        d[[cl]][hit] <- to
        total <- total + sum(hit)
        cat(sprintf("  %s: %s -> %s on %d rows\n", cl, from, to, sum(hit)))
        if (!"correction_notes" %in% names(d)) d$correction_notes <- ""
        d$correction_notes[hit] <- paste0(
          ifelse(is.na(d$correction_notes[hit]) | d$correction_notes[hit] == "",
                 "", paste0(d$correction_notes[hit], "; ")),
          sprintf("%s: country code %s -> %s (EU-SILC code)", sub("_corrected","",cl), from, to))
      }
    }
  }
  removeWorksheet(wb, "Data_Corrected"); addWorksheet(wb, "Data_Corrected")
  writeData(wb, "Data_Corrected", d)
  saveWorkbook(wb, path, overwrite = TRUE)
  cat(sprintf("%s: %d country-code fixes\n\n", basename(path), total))
}

# ---- verify before re-running ----
for (path in MASTERS) {
  d <- openxlsx::readWorkbook(path, sheet = "Data_Corrected", check.names = FALSE)
  ccols <- intersect(c("DB020_corrected","RB020_corrected",
                       "HB020_corrected","PB020_corrected"), names(d))
  left <- sum(sapply(ccols, function(cl) sum(trimws(as.character(d[[cl]])) == "GR", na.rm = TRUE)))
  cat(sprintf("%s: 'GR' remaining = %d (must be 0)\n", basename(path), left))
}

# =====================================================================
# NOW RE-RUN both halves, re-finalize, re-merge (as before):
#   eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_OLD, OLD6)
#   eusilc_fiscal_eligibility_from_corrected(cfg, MASTER_NEW, NEW6)
#   SKIP_AUTORUN <- TRUE; source("finalize_eligibility_shares.R")
#   finalize_eligibility_shares(cfg, MASTER_OLD, <old out>, OLD6)
#   finalize_eligibility_shares(cfg, MASTER_NEW, <new out>, NEW6)
#   then merge_twelve_robust.R
# =====================================================================
