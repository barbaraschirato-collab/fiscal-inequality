# =====================================================================
# base_population_check.R
# ---------------------------------------------------------------------
# Two questions before re-running the eligibility engine:
#   (Q1) Does the per-year ROW COUNT (the eligibility-share denominator)
#        stay consistent across the 2021 boundary, or does it jump from
#        "adults 16+" to "all persons incl. children"?  A jump would put
#        a spurious break into s_im exactly where RB211 replaces PL031.
#   (Q2) Does PL030 (2004-2008) use the OLD codebook (7 = military) or was
#        it harmonized to the PL031 scheme (7 = retired)?
#
# Run after the same setup (setwd + source 00_load_pipeline.R + cfg).
# =====================================================================

rds_path <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database", "EU_SILC_CROSS_merged_ES.rds")
m <- as.data.frame(readRDS(rds_path))
m$.year <- suppressWarnings(as.integer(as.character(m$RB010)))

cat("=====================================================================\n")
cat("Q1  BASE POPULATION (rows) PER YEAR  -- the eligibility-share denominator\n")
cat("=====================================================================\n")
rows_by_year <- table(m$.year)
print(rows_by_year)

# For each year: total rows, adults with an activity status, and children.
# Uses age = RB010 - RB080 when RB080 exists.
age <- suppressWarnings(as.integer(as.character(m$RB010))) -
       suppressWarnings(as.integer(as.character(m$RB080)))
tab <- data.frame(
  year      = as.integer(names(rows_by_year)),
  n_rows    = as.integer(rows_by_year),
  n_age_ge16= tapply(age, m$.year, function(a) sum(a >= 16, na.rm = TRUE)),
  n_age_lt16= tapply(age, m$.year, function(a) sum(a <  16, na.rm = TRUE))
)
tab$pct_children <- round(100 * tab$n_age_lt16 / tab$n_rows, 1)
cat("\nRows, adults (>=16), children (<16), and child share by year:\n")
print(tab, row.names = FALSE)

cat("\nINTERPRETATION:\n")
cat("  * If n_rows is roughly FLAT across 2004->2024 and pct_children is\n")
cat("    similar every year, the denominator is 'all persons' throughout\n")
cat("    -> shares are comparable, no 2021 break. Good.\n")
cat("  * If n_rows JUMPS up at 2021 (and pct_children rises from ~0 to ~15%),\n")
cat("    pre-2021 rows were adults-only -> we must restrict the post-2021\n")
cat("    base to 16+ (or add children pre-2021) so the denominator matches.\n\n")

# A direct comparability probe: 'employed' share on a common 16+ base.
probe_years <- intersect(c(2015, 2019, 2021, 2024), tab$year)
cat("Cross-check: EMPLOYED share among persons aged >=16 (should evolve\n")
cat("smoothly, no cliff at 2021 if the base is handled consistently):\n")
for (y in probe_years) {
  sy <- m[m$.year == y, ]
  ay <- suppressWarnings(as.integer(as.character(sy$RB010))) -
        suppressWarnings(as.integer(as.character(sy$RB080)))
  adult <- which(ay >= 16)
  if ("PL031" %in% names(sy) && sum(!is.na(sy$PL031[adult])) > 0) {
    emp <- mean(as.character(sy$PL031[adult]) %in% c("1","2","3","4"), na.rm = TRUE)
    src <- "PL031 in {1,2,3,4}"
  } else if ("RB211" %in% names(sy) && sum(!is.na(sy$RB211[adult])) > 0) {
    emp <- mean(as.character(sy$RB211[adult]) == "1", na.rm = TRUE)
    src <- "RB211 == 1"
  } else { emp <- NA; src <- "n/a" }
  cat(sprintf("   %d: employed(16+) = %5.1f%%   [%s]\n", y, 100 * emp, src))
}

cat("\n=====================================================================\n")
cat("Q2  PL030 CODEBOOK in a pure-PL030 year (2005)\n")
cat("=====================================================================\n")
if ("PL030" %in% names(m)) {
  p <- m$PL030[m$.year == 2005]
  p <- p[!is.na(p)]
  cat("PL030 2005 distribution (share % of non-missing, n =", length(p), "):\n")
  print(sort(round(100 * table(as.character(p)) / length(p), 1), decreasing = TRUE))
  lbl <- attr(m$PL030, "labels")
  if (!is.null(lbl)) { cat("\nPL030 value labels:\n"); print(lbl) }
  cat("\nDECISION RULE:\n")
  cat("  * code 5 large (~15-25%) & code 7 tiny (~0-1%) & max code ~9\n")
  cat("      -> OLD codebook (5=retired, 7=military). Keep .PL031_TO_PL030\n")
  cat("         remap in bridge_patch_v2.R (this is the default).\n")
  cat("  * code 7 large (~15-25%) & codes run up to 11\n")
  cat("      -> harmonized to PL031. Set the pre-2009 remap to identity.\n")
} else cat("PL030 not present.\n")
