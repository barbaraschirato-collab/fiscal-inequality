# =====================================================================
# hb110_reliability_check.R
# ---------------------------------------------------------------------
# The Netherlands' HB110 turned out to be unusable: it reported 1.7% of
# individuals in households with dependent children, against 31.9%
# reconstructed from actual ages. Since HB110 is used as a targeting
# variable elsewhere in the dataset, this checks every country the same
# way before any HB110-based share is trusted.
#
# TEST: share of individuals in households with >=1 person aged <18,
#       computed two ways --
#         (a) from HB110 codes 6,7,8,9,10 ("with dependent children")
#         (b) from RB080-derived ages within RX030 households
#       These should be close. A large gap means HB110 is unreliable
#       for that country and household type must be reconstructed.
# =====================================================================

base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
CCS  <- c("DE","ES","FR","IE","IT","PT","NL","EL","FI","DK","BE","AT")
YEAR <- 2023            # HB110 exists from 2021 onward

cat(sprintf("%-4s %10s %10s %8s   %s\n", "CC", "HB110 %", "actual %", "gap", "verdict"))
cat(strrep("-", 62), "\n")

for (cc in CCS) {
  f <- file.path(base_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cc))
  if (!file.exists(f)) { cat(sprintf("%-4s  file missing\n", cc)); next }
  m <- as.data.frame(readRDS(f))
  m <- m[as.integer(as.character(m$RB010)) == YEAR, ]
  if (!nrow(m) || !("HB110" %in% names(m))) { cat(sprintf("%-4s  no data / no HB110\n", cc)); next }

  hid <- intersect(c("RX030","RB040","HB030","DB030"), names(m))[1]
  if (is.na(hid)) { cat(sprintf("%-4s  no household id\n", cc)); next }

  w   <- suppressWarnings(as.numeric(m$RB050))
  hb  <- suppressWarnings(as.integer(as.character(m$HB110)))
  age <- suppressWarnings(as.integer(as.character(m$RB010))) -
         suppressWarnings(as.integer(as.character(m$RB080)))
  nkid <- ave(as.integer(age < 18 & !is.na(age)), m[[hid]], FUN = sum)

  ws <- function(flag) {
    ok <- !is.na(w) & w > 0
    100 * sum(w[ok & flag %in% TRUE], na.rm = TRUE) / sum(w[ok], na.rm = TRUE)
  }
  a <- ws(hb %in% c(6, 7, 8, 9, 10))
  b <- ws(nkid > 0)
  gap <- abs(a - b)
  verdict <- if (is.na(a) || is.na(b)) "?" else
             if (gap < 5)  "OK - HB110 usable" else
             if (gap < 12) "CAUTION - check before use" else
                           "UNRELIABLE - reconstruct household type"
  cat(sprintf("%-4s %9.1f%% %9.1f%% %7.1f   %s\n", cc, a, b, gap, verdict))
  rm(m); gc(verbose = FALSE)
}

cat("\nKnown result: NL shows ~1.7% vs ~31.9% -> UNRELIABLE.\n")
cat("Any country flagged UNRELIABLE must not use HB110 conditions; rebuild\n")
cat("household type from RX030 + RB080 as in nl_energietoeslag_v2.R.\n")
