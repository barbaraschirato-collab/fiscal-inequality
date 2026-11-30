# =====================================================================
# nl_energietoeslag_v2.R
# ---------------------------------------------------------------------
# Fixes the two problems from the previous run:
#   (1) the household ID is RX030 (not RB040/HB030/DB030) -- 12,669 ids
#       for 26,576 persons, ~2.1 per household. My earlier candidate list
#       missed it, so the script stopped at the assertion.
#   (2) HB110 is UNUSABLE for the Netherlands. It reports only 1.7% of
#       people in households with dependent children, while 14.4% of
#       individuals are themselves under 18 -- internally impossible.
#       Household type is therefore reconstructed from composition.
#
# Cross-checks the reconstruction against HX040 (EU-SILC household size)
# before trusting it.
# =====================================================================

base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
m <- as.data.frame(readRDS(file.path(base_dir, "EU_SILC_CROSS_merged_NL.rds")))
m <- m[as.integer(as.character(m$RB010)) == 2023, ]
cat(sprintf("NL 2023: %d person rows\n", nrow(m)))

HID <- "RX030"
stopifnot(HID %in% names(m))
hy  <- suppressWarnings(as.numeric(as.character(m$HY020)))
age <- suppressWarnings(as.integer(as.character(m$RB010))) -
       suppressWarnings(as.integer(as.character(m$RB080)))

## ---------------------------------------------------------------
## STEP 1 -- is the person file COMPLETE per household?
## If rows-per-household matches HX040, every member is present and the
## reconstruction is valid. If rows are systematically fewer, the file
## omits some members (e.g. children) and we must use HX040 instead.
## ---------------------------------------------------------------
n_rows <- ave(rep(1L, nrow(m)), m[[HID]], FUN = sum)
hx     <- suppressWarnings(as.integer(as.character(m$HX040)))
cat(sprintf("\nmean rows/household: %.2f | mean HX040: %.2f\n",
            mean(n_rows), mean(hx, na.rm = TRUE)))
cat("agreement rows == HX040: ")
cat(sprintf("%.1f%%\n", 100 * mean(n_rows == hx, na.rm = TRUE)))
print(table(rows = pmin(n_rows, 6), HX040 = pmin(hx, 6)))
cat("\n  -> if the diagonal dominates, the person file is complete and the\n",
    "     composition reconstruction below is sound.\n")

## ---------------------------------------------------------------
## STEP 2 -- reconstruct household type
## ---------------------------------------------------------------
n_kid   <- ave(as.integer(age <  18 & !is.na(age)), m[[HID]], FUN = sum)
n_65    <- ave(as.integer(age >= 65 & !is.na(age)), m[[HID]], FUN = sum)
n_adult <- n_rows - n_kid

cat(sprintf("\nindividuals in households with >=1 child <18: %.1f%% (HB110 claimed 1.7%%)\n",
            100 * mean(n_kid > 0)))
cat("reconstructed adults-per-household:\n"); print(table(pmin(n_adult, 5)))

# Dutch 120%-of-sociaal-minimum thresholds, 2023 (SZW Normenbrief, incl. vakantiegeld)
T_SINGLE      <- 17217.50   # single / single parent, below pension age
T_SINGLE_PENS <- 19161.65   # single, pension age
T_COUPLE      <- 24596.35   # couple, both below pension age
T_COUPLE_PENS <- 26023.68   # couple, >=1 at pension age

thr <- ifelse(n_adult <= 1,
              ifelse(n_65 >= 1, T_SINGLE_PENS, T_SINGLE),
              ifelse(n_65 >= 1, T_COUPLE_PENS, T_COUPLE))
elig <- !is.na(hy) & hy <= thr

## ---------------------------------------------------------------
## STEP 3 -- weighted shares, both bases
## ---------------------------------------------------------------
wshare <- function(flag, w) {
  ok <- !is.na(w) & w > 0
  100 * sum(w[ok & flag %in% TRUE], na.rm = TRUE) / sum(w[ok], na.rm = TRUE)
}
w    <- as.numeric(m[["RB050"]])
keep <- !duplicated(m[[HID]])
hwc  <- intersect(c("DB090","HB050"), names(m))[1]
hw   <- if (!is.na(hwc)) as.numeric(m[[hwc]][keep]) else rep(1, sum(keep))

cat("\n===============================================================\n")
cat("NL 2023 Energietoeslag -- reconstructed household type\n")
cat("===============================================================\n")
cat(sprintf("  INDIVIDUAL share (RB050-weighted)        : %.2f%%\n", wshare(elig, w)))
cat(sprintf("  HOUSEHOLD  share (%s, %d households) : %.2f%%\n",
            ifelse(is.na(hwc), "unweighted", hwc), sum(keep), wshare(elig[keep], hw)))
cat(sprintf("  [previous HB110-based estimate]          : 6.67%%\n"))

cat("\n  sensitivities:\n")
cat(sprintf("    excluding households with 3+ adults    : %.2f%%\n",
            wshare(elig & n_adult <= 2, w)))
cat(sprintf("    flat threshold EUR 24,596 for everyone : %.2f%%\n",
            wshare(!is.na(hy) & hy <= T_COUPLE, w)))
cat(sprintf("    single-adult households only           : %.2f%%\n",
            wshare(elig & n_adult <= 1, w)))

cat("\nBENCHMARK: ~1m of ~8m Dutch households received the Energietoeslag\n",
    "(~12% of households). Judge the HOUSEHOLD share against that; the\n",
    "individual share should be lower, since eligible households are smaller.\n")
