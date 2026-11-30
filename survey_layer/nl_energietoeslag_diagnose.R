# =====================================================================
# nl_energietoeslag_diagnose.R
# ---------------------------------------------------------------------
# The first NL run returned 6.67%, but its HB110 distribution is not
# credible:
#     code:     1     2     4     5     7
#     n:     4544  1275  9391 10918   448
# Codes 3, 6, 8, 9, 10 are ABSENT, only 1.7% of people appear to live with
# dependent children (true figure ~30%), and code 5 holds 41%. The filter
# excludes codes 5 and 10 by design, so 46% of the population is dropped
# before the income test even applies -> 6.67% is an UNDERESTIMATE.
#
# This script (A) diagnoses what NL's HB110 actually contains, and
# (B) recomputes eligibility from a household type RECONSTRUCTED from
# household composition, which does not depend on HB110 at all.
# =====================================================================

base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
m <- as.data.frame(readRDS(file.path(base_dir, "EU_SILC_CROSS_merged_NL.rds")))
m <- m[as.integer(as.character(m$RB010)) == 2023, ]
cat(sprintf("NL 2023: %d person rows\n\n", nrow(m)))

## ---------------------------------------------------------------
## A. DIAGNOSIS
## ---------------------------------------------------------------
cat("--- household-ID candidates present ---\n")
idc <- c("RB040","HB030","DB030","HID","RX030","HH030","RB030")
for (v in idc) if (v %in% names(m))
  cat(sprintf("  %-6s present | distinct values: %d\n", v, length(unique(m[[v]]))))

cat("\n--- household-size / composition candidates ---\n")
for (v in c("HX040","HHSIZE","HX050","RB080","RB081","HB110","RG_size"))
  if (v %in% names(m)) cat(sprintf("  %-8s present (non-missing %d)\n", v, sum(!is.na(m[[v]]))))

# Does HB110 line up with actual household size?
hid <- intersect(c("RB040","HB030","DB030","HID"), names(m))[1]
if (!is.na(hid)) {
  sz <- ave(rep(1L, nrow(m)), m[[hid]], FUN = sum)
  cat("\n--- HB110 vs ACTUAL household size (person counts) ---\n")
  print(table(HB110 = m$HB110, size = pmin(sz, 6)))
  cat("\n  If HB110=1 ('one adult') appears at size>1, or HB110=5 absorbs\n",
      " families, the NL HB110 is not on the standard codebook.\n")
}

# how many children are actually present?
age <- suppressWarnings(as.integer(as.character(m$RB010))) -
       suppressWarnings(as.integer(as.character(m$RB080)))
cat(sprintf("\n  individuals aged <18: %d (%.1f%% unweighted)\n",
            sum(age < 18, na.rm = TRUE), 100 * mean(age < 18, na.rm = TRUE)))
if (!is.na(hid)) {
  nkid <- ave(as.integer(age < 18 & !is.na(age)), m[[hid]], FUN = sum)
  cat(sprintf("  individuals in households WITH >=1 child <18: %.1f%% unweighted\n",
              100 * mean(nkid > 0)))
  cat("  -> compare with HB110-implied 1.7%; a large gap confirms HB110 is unusable here.\n")
}

## ---------------------------------------------------------------
## B. RECOMPUTE from reconstructed household type
## ---------------------------------------------------------------
stopifnot(!is.na(hid))
hy <- suppressWarnings(as.numeric(as.character(m$HY020)))

n_all   <- ave(rep(1L, nrow(m)),                      m[[hid]], FUN = sum)
n_kid   <- ave(as.integer(age <  18 & !is.na(age)),   m[[hid]], FUN = sum)
n_adult <- n_all - n_kid
n_65    <- ave(as.integer(age >= 65 & !is.na(age)),   m[[hid]], FUN = sum)

# Dutch sociaal-minimum norms, 120%, 2023 (SZW Normenbrief, incl. holiday allowance)
T_SINGLE      <- 17217.50   # single / single parent, below pension age
T_SINGLE_PENS <- 19161.65   # single, pension age
T_COUPLE      <- 24596.35   # couple, both below pension age
T_COUPLE_PENS <- 26023.68   # couple, at least one at pension age

thr <- ifelse(n_adult <= 1,
              ifelse(n_65 >= 1, T_SINGLE_PENS, T_SINGLE),
              ifelse(n_65 >= 1, T_COUPLE_PENS, T_COUPLE))
# NOTE multi-adult households (n_adult >= 3) are given the couple norm here.
# The statute applies a cost-sharer norm (kostendelersnorm) that lowers the
# per-person amount; treating them as couples is the CONSERVATIVE choice and
# is what the original filter tried to sidestep by excluding HB110 5 and 10.

elig <- !is.na(hy) & hy <= thr

wshare <- function(flag, w) {
  ok <- !is.na(w) & w > 0
  100 * sum(w[ok & flag %in% TRUE], na.rm = TRUE) / sum(w[ok], na.rm = TRUE)
}
w <- as.numeric(m[["RB050"]])
cat("\n=== RECONSTRUCTED-TYPE RESULTS (NL 2023 Energietoeslag) ===\n")
cat(sprintf("  INDIVIDUAL share (RB050-weighted) : %.2f%%\n", wshare(elig, w)))

keep <- !duplicated(m[[hid]])
hwc  <- intersect(c("DB090","HB050"), names(m))[1]
if (!is.na(hwc)) {
  cat(sprintf("  HOUSEHOLD share (%s-weighted, %d hh): %.2f%%\n",
              hwc, sum(keep), wshare(elig[keep], as.numeric(m[[hwc]][keep]))))
} else {
  cat(sprintf("  HOUSEHOLD share (unweighted, %d hh): %.2f%%\n",
              sum(keep), 100 * mean(elig[keep])))
}
cat(sprintf("  [compare] original HB110-based estimate was 6.67%%\n"))

# sensitivity: excluding multi-adult households entirely (closest to the
# original filter's intent), and a single flat threshold
elig_no_multi <- elig & n_adult <= 2
cat(sprintf("\n  sensitivity: excluding households with 3+ adults : %.2f%%\n",
            wshare(elig_no_multi, w)))
cat(sprintf("  sensitivity: flat threshold of EUR 24,596 for all: %.2f%%\n",
            wshare(!is.na(hy) & hy <= T_COUPLE, w)))

cat("\nBENCHMARK: roughly 1 million of ~8 million Dutch households received the\n",
    "Energietoeslag (~12% of households). Use the HOUSEHOLD share above as the\n",
    "primary comparison; the individual share will be lower because eligible\n",
    "households are smaller than average.\n")
