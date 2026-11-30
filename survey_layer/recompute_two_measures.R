# =====================================================================
# recompute_two_measures.R
# ---------------------------------------------------------------------
# Recomputes weighted eligibility for two measures whose filters changed:
#
#  (1) NLD 2023  Energietoeslag (EUR 1,300 energy allowance)
#      DB020='NL' AND (
#           (HB110 IN (1,6) AND HY020 <= 17217.50)   single / single parent, <pension age
#        OR (HB110 = 2      AND HY020 <= 19161.65)   single, pension age
#        OR (HB110 IN (3,7,8,9) AND HY020 <= 24596.35) couple both <65 (+ couples w/ children)
#        OR (HB110 = 4      AND HY020 <= 26023.68) ) couple, >=1 at pension age
#      NOTE this is a DISJUNCTION of (household-type AND income) pairs.
#      The engine ANDs conditions across variables, so it CANNOT represent
#      this -- hence the standalone computation here.
#      HB110 5 and 10 (other multi-adult / cost-sharer norm) are excluded
#      by design, per the source note.
#
#  (2) ITA 2015  Confirmation of the 80-euro bonus (permanent)
#      PL031 IN (1,2) AND PY010G <= 26000
#      (2015 is inside the PL031-direct window 2009-2020, so no bridge.)
#
# Reports BOTH bases:
#   - share of INDIVIDUALS   (RB050-weighted) -> comparable to eligible_share_pct
#   - share of HOUSEHOLDS    (DB090-weighted) -> the natural base for a
#                                                per-household transfer
# =====================================================================

base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")

wshare <- function(flag, w) {
  ok <- !is.na(w) & w > 0
  if (!any(ok)) return(NA_real_)
  100 * sum(w[ok & flag %in% TRUE], na.rm = TRUE) / sum(w[ok], na.rm = TRUE)
}
pick <- function(d, cands) { x <- intersect(cands, names(d)); if (length(x)) x[1] else NA }

# =====================================================================
# (1) NETHERLANDS 2023 -- Energietoeslag
# =====================================================================
f <- file.path(base_dir, "EU_SILC_CROSS_merged_NL.rds")
stopifnot(file.exists(f))
m <- as.data.frame(readRDS(f))
m <- m[as.integer(as.character(m$RB010)) == 2023, ]
cat(sprintf("NL 2023: %d person rows\n", nrow(m)))

hb  <- suppressWarnings(as.integer(as.character(m$HB110)))
hy  <- suppressWarnings(as.numeric(as.character(m$HY020)))
cat(sprintf("  HB110 non-missing: %d | HY020 non-missing: %d\n",
            sum(!is.na(hb)), sum(!is.na(hy))))
cat("  HB110 distribution:\n"); print(table(hb, useNA = "ifany"))

elig_nl <-
  (hb %in% c(1, 6)       & hy <= 17217.50) |
  (hb %in% c(2)          & hy <= 19161.65) |
  (hb %in% c(3, 7, 8, 9) & hy <= 24596.35) |
  (hb %in% c(4)          & hy <= 26023.68)
elig_nl[is.na(elig_nl)] <- FALSE

wcol <- pick(m, c("RB050", "PB040"))
cat(sprintf("\n  INDIVIDUAL share (%s-weighted): %.2f%%\n", wcol, wshare(elig_nl, as.numeric(m[[wcol]]))))

# household base: one row per household, household weight
hid  <- pick(m, c("HB030", "DB030", "HID"))
hw   <- pick(m, c("DB090", "HB050", "RB050"))
if (!is.na(hid)) {
  keep <- !duplicated(m[[hid]])
  cat(sprintf("  HOUSEHOLD share (%s-weighted, %d households): %.2f%%\n",
              hw, sum(keep), wshare(elig_nl[keep], as.numeric(m[[hw]][keep]))))
} else cat("  (no household id found - individual base only)\n")

# sensitivity: how much do the excluded HB110 5 & 10 matter?
cat(sprintf("  [context] share of individuals in HB110 5 or 10 (excluded by design): %.2f%%\n",
            wshare(hb %in% c(5, 10), as.numeric(m[[wcol]]))))

rm(m); gc(verbose = FALSE)

# =====================================================================
# (2) ITALY 2015 -- 80-euro bonus (permanent)
# =====================================================================
f <- file.path(base_dir, "EU_SILC_CROSS_merged_IT.rds")
stopifnot(file.exists(f))
m <- as.data.frame(readRDS(f))
m <- m[as.integer(as.character(m$RB010)) == 2015, ]
cat(sprintf("\nIT 2015: %d person rows\n", nrow(m)))

pl <- suppressWarnings(as.integer(as.character(m$PL031)))
py <- suppressWarnings(as.numeric(as.character(m$PY010G)))
cat(sprintf("  PL031 non-missing: %d | PY010G non-missing: %d\n", sum(!is.na(pl)), sum(!is.na(py))))

elig_it <- (pl %in% c(1, 2)) & !is.na(py) & py <= 26000
elig_it[is.na(elig_it)] <- FALSE

wcol <- pick(m, c("RB050", "PB040"))
w    <- as.numeric(m[[wcol]])
cat(sprintf("\n  INDIVIDUAL share (%s-weighted): %.2f%%\n", wcol, wshare(elig_it, w)))

# variants worth reporting alongside
v1 <- (pl %in% c(1, 2)) & !is.na(py) & py > 0 & py <= 26000       # positive earnings only
v2 <- (pl %in% c(1, 2))                                           # all employees, no income test
cat(sprintf("  variant: employees with POSITIVE earnings <= 26,000 : %.2f%%\n", wshare(v1, w)))
cat(sprintf("  variant: all employees (no income test)            : %.2f%%\n", wshare(v2, w)))
cat(sprintf("  -> income test removes %.1f pp of the employee base\n",
            wshare(v2, w) - wshare(elig_it, w)))

cat("\nNOTE: the statute also requires gross IRPEF to exceed the employment-income\n",
    "deduction, i.e. it excludes the 'incapienti' (zero tax liability). EU-SILC\n",
    "has no taxable-income variable, so the figures above are an UPPER BOUND.\n")
