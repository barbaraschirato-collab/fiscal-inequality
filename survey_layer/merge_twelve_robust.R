# =====================================================================
# merge_twelve_robust.R
# ---------------------------------------------------------------------
# Builds Fiscal_Dataset_EUSILC_12C_2004_2024_FINAL.xlsx by row-binding
#   OLD 6 : Fiscal_Dataset_EUSILC_2004_2024_FINAL.xlsx   (sheet "Data")
#   NEW 6 : Fiscal_Dataset_NEW6_with_shares.xlsx         (sheet "Data_Corrected")
#
# The previous attempt failed because the OLD file was not in
# "Fiscal Incidence". This version SEARCHES for it first and tells you
# exactly what it found, instead of stopping on a bare assertion.
# =====================================================================

base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
fisc_dir <- file.path(base_dir, "Fiscal Incidence")

## ---------- STEP A: locate the two inputs ----------
find_file <- function(pattern, roots) {
  hits <- character(0)
  for (r in roots) {
    if (dir.exists(r))
      hits <- c(hits, list.files(r, pattern = pattern, full.names = TRUE,
                                 recursive = TRUE, ignore.case = TRUE))
  }
  unique(hits)
}
roots <- unique(c(fisc_dir, base_dir, dirname(base_dir),
                  file.path(Sys.getenv("USERPROFILE"), "Downloads"),
                  file.path(Sys.getenv("USERPROFILE"), "Desktop")))

cat("Searching for the OLD 12-block file...\n")
old_hits <- find_file("Fiscal_Dataset_EUSILC_2004_2024_FINAL.*\\.xlsx$", roots)
print(old_hits)
cat("\nSearching for the NEW6 with-shares file...\n")
new_hits <- find_file("Fiscal_Dataset_NEW6_with_shares.*\\.xlsx$", roots)
print(new_hits)

# If old_hits is empty, the file was never saved to disk. Either:
#   (a) download Fiscal_Dataset_EUSILC_2004_2024_FINAL.xlsx into fisc_dir, or
#   (b) use the FALLBACK at the bottom of this script, which rebuilds the
#       old half from Fiscal_Dataset_MASTER_FINAL_with_shares.xlsx instead
#       (note: that file lacks Impact t+1..t+4 / sources / target_* blocks).

f_old <- if (length(old_hits)) old_hits[1] else NA
f_new <- if (length(new_hits)) new_hits[1] else
           file.path(fisc_dir, "Fiscal_Dataset_NEW6_with_shares.xlsx")
cat("\nUsing OLD:", f_old, "\nUsing NEW:", f_new, "\n")


## ---------- STEP B: merge ----------
merge_twelve <- function(f_old, f_new, dest) {
  if (!requireNamespace("openxlsx", quietly = TRUE)) stop("install.packages('openxlsx')")
  if (is.na(f_old) || !file.exists(f_old))
    stop("OLD file not found. See the fallback section at the bottom of this script.")
  if (!file.exists(f_new)) stop("NEW file not found: ", f_new)

  # pick whichever sheet exists in each workbook
  pick <- function(f, prefer) {
    sh <- openxlsx::getSheetNames(f)
    s  <- intersect(prefer, sh)
    if (!length(s)) stop("No expected sheet in ", basename(f), " (has: ",
                         paste(sh, collapse=", "), ")")
    s[1]
  }
  sa <- pick(f_old, c("Data","Data_Corrected"))
  sb <- pick(f_new, c("Data_Corrected","Data"))
  cat(sprintf("Reading OLD[%s] and NEW[%s] ...\n", sa, sb))

  a <- openxlsx::readWorkbook(f_old, sheet = sa, check.names = FALSE)
  b <- openxlsx::readWorkbook(f_new, sheet = sb, check.names = FALSE)

  # NEW stores <VAR>_corrected -> rename to EUSILC_<VAR>; drop _original
  cc <- grep("_corrected$", names(b), value = TRUE)
  if (length(cc)) names(b)[match(cc, names(b))] <- paste0("EUSILC_", sub("_corrected$","",cc))
  b <- b[, !grepl("_original$", names(b)), drop = FALSE]

  common  <- intersect(names(a), names(b))
  cat(sprintf("\nold cols %d | new cols %d | COMMON %d\n", ncol(a), ncol(b), length(common)))
  cat("  dropped from OLD:", paste(setdiff(names(a), common), collapse=", "), "\n")
  cat("  dropped from NEW:", paste(setdiff(names(b), common), collapse=", "), "\n")

  # guard: the essential blocks must survive the intersection
  must <- c("Country","Year","Measure","Impact t","eligible_share_pct",
            "eligibility_status","eligibility_confidence")
  gone <- setdiff(must, common)
  if (length(gone)) warning("MISSING essential columns after intersect: ",
                            paste(gone, collapse=", "))

  out <- rbind(a[, common, drop = FALSE], b[, common, drop = FALSE])
  out <- out[order(out$Country, out$Year), ]
  openxlsx::write.xlsx(out, dest, overwrite = TRUE)

  cat(sprintf("\nSaved: %s\n  %d rows x %d cols\n", dest, nrow(out), ncol(out)))
  cat("\n--- rows per country ---\n"); print(table(out$Country))
  cat("\n--- eligibility_confidence ---\n"); print(table(out$eligibility_confidence, useNA="ifany"))
  cat("\n--- rows with a weighted share:", sum(!is.na(out$eligible_share_pct)), "---\n")
  invisible(out)
}

twelve <- merge_twelve(f_old, f_new,
             file.path(fisc_dir, "Fiscal_Dataset_EUSILC_12C_2004_2024_FINAL.xlsx"))

# EXPECTED: 10,737 rows (5,328 old + 5,409 new), 12 countries,
#           confidence ok/low/flagged = 2387/150/92.
# The NEW file will lose impact_currency and the *_EURbn columns unless you
# also add them to the OLD one -- that is fine, *_pctGDP is what matters.
# DENMARK: its *_pctGDP already embeds the 7.4394 DKK->EUR conversion.


## ---------- FALLBACK (only if the OLD file cannot be found) ----------
# Rebuilds the old half from the master-with-shares. This LOSES the
# Impact t+1..t+4, source_*, and target_* blocks, so prefer restoring the
# proper file if you can.
#
# f_old_fb <- file.path(fisc_dir, "Fiscal_Dataset_MASTER_FINAL_with_shares.xlsx")
# twelve <- merge_twelve(f_old_fb, f_new,
#              file.path(fisc_dir, "Fiscal_Dataset_EUSILC_12C_2004_2024_SLIM.xlsx"))
