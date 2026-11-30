# =====================================================================
# hb110_audit.R
# ---------------------------------------------------------------------
# ALL TWELVE countries failed the HB110 consistency test, Italy at exactly
# 0.0%. When every country fails, the variable is broken everywhere or the
# test is wrong. The test is conservative (it counts only under-18s, while
# EU-SILC "dependent children" also covers inactive 18-24s living with
# parents), so the true gap is larger, not smaller.
#
# This audit answers three questions:
#   A. What values does HB110 actually take, per country?
#   B. What does it CORRELATE with -- i.e. what is it really encoding?
#      (cross-tab against reconstructed adults/children: the decisive test)
#   C. Is this a PIPELINE bug or a SOURCE-DATA issue?
#      (read the raw UDB household file and tabulate HB110 directly)
#
# Run the whole thing and send me the output.
# =====================================================================

base_dir   <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
cross_root <- cfg$cross_root      # from eusilc_config(); raw UDB folders
YEAR <- 2023

## =====================================================================
## A. What values does HB110 take?
## =====================================================================
cat("=========== A. HB110 value distribution (weighted %) ===========\n")
CCS <- c("DE","ES","FR","IE","IT","PT","NL","EL","FI","DK","BE","AT")
for (cc in CCS) {
  f <- file.path(base_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cc))
  if (!file.exists(f)) next
  m <- as.data.frame(readRDS(f)); m <- m[as.integer(as.character(m$RB010)) == YEAR, ]
  if (!nrow(m)) { cat(sprintf("%-3s no %d data\n", cc, YEAR)); next }
  hb <- suppressWarnings(as.integer(as.character(m$HB110)))
  tb <- round(100 * prop.table(table(hb, useNA = "ifany")), 1)
  cat(sprintf("%-3s  max=%2s  ", cc, ifelse(all(is.na(hb)), "NA", max(hb, na.rm = TRUE))))
  print(tb)
  rm(m); gc(verbose = FALSE)
}
cat("\n  EXPECTED if correct: codes 1-10 all present, with 6-10 ~25-35% combined.\n")
cat("  If the max is 5-7 and high codes are absent, HB110 is NOT household type.\n\n")

## =====================================================================
## B. THE DECISIVE TEST -- what does HB110 actually track?
## =====================================================================
cat("=========== B. HB110 vs ACTUAL composition (IT and NL) ===========\n")
for (cc in c("IT", "NL")) {
  f <- file.path(base_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cc))
  if (!file.exists(f)) next
  m <- as.data.frame(readRDS(f)); m <- m[as.integer(as.character(m$RB010)) == YEAR, ]
  hid <- intersect(c("RX030","RB040","HB030","DB030"), names(m))[1]
  age <- suppressWarnings(as.integer(as.character(m$RB010))) -
         suppressWarnings(as.integer(as.character(m$RB080)))
  nkid   <- ave(as.integer(age < 18 & !is.na(age)), m[[hid]], FUN = sum)
  nall   <- ave(rep(1L, nrow(m)),                   m[[hid]], FUN = sum)
  nadult <- nall - nkid
  hb <- suppressWarnings(as.integer(as.character(m$HB110)))

  cat(sprintf("\n--- %s: HB110 (rows) vs number of ADULTS (cols) ---\n", cc))
  print(table(HB110 = hb, adults = pmin(nadult, 5)))
  cat(sprintf("\n--- %s: HB110 (rows) vs number of CHILDREN <18 (cols) ---\n", cc))
  print(table(HB110 = hb, children = pmin(nkid, 4)))
  cat(sprintf("\n--- %s: HB110 vs HOUSEHOLD SIZE HX040 (cols) ---\n", cc))
  print(table(HB110 = hb, size = pmin(suppressWarnings(as.integer(m$HX040)), 6)))

  # is HB110 maybe a different household variable? check a few suspects
  cat(sprintf("\n--- %s: correlation of HB110 with candidate variables ---\n", cc))
  for (v in c("HX040","HX050","HH021","HH010","HB050","HS120","DB040")) {
    if (v %in% names(m)) {
      x <- suppressWarnings(as.numeric(as.character(m[[v]])))
      if (sum(!is.na(x) & !is.na(hb)) > 100)
        cat(sprintf("    cor(HB110, %-6s) = %+.3f\n", v,
                    suppressWarnings(cor(hb, x, use = "complete.obs"))))
    }
  }
  rm(m); gc(verbose = FALSE)
}
cat("\n  READ THIS AS: if HB110=1 ('one adult') appears in households with 4-5\n",
    " members, or if HB110 tracks HX040/HH021 almost perfectly, then the\n",
    " column holds a DIFFERENT variable than household type.\n\n")

## =====================================================================
## C. PIPELINE BUG or SOURCE DATA? -- read the raw UDB H file
## =====================================================================
cat("=========== C. raw UDB household file, IT 2023 ===========\n")
hf <- file.path(cross_root, "IT", YEAR, sprintf("UDB_cIT%02dH.csv", YEAR %% 100))
cat("looking for:", hf, "\n")
if (file.exists(hf)) {
  h <- read.csv(hf, nrows = 20000, stringsAsFactors = FALSE)
  cat("columns containing 'HB':", paste(grep("^HB", names(h), value = TRUE), collapse = ", "), "\n")
  if ("HB110" %in% names(h)) {
    cat("\nRAW HB110 distribution (unweighted %):\n")
    print(round(100 * prop.table(table(h$HB110, useNA = "ifany")), 1))
    cat("\n  If the RAW file shows codes 1-10 with 6-10 well represented, the\n",
        " problem is in the MERGE (wrong column picked up or bad join).\n",
        " If the raw file looks like the merged one, the issue is upstream\n",
        " (Eurostat coding or the country's submission).\n")
  } else cat("  HB110 NOT in the raw H file -- so the merged column came from elsewhere!\n")
} else {
  cat("  raw file not found at that path; adjust cross_root/naming and rerun section C.\n")
}

## =====================================================================
## D. HOW MUCH OF THE DATASET IS AT RISK?
## =====================================================================
cat("\n=========== D. exposure of the fiscal dataset to HB110 ===========\n")
cat("  Run against your analysis-ready file:\n")
cat("    d <- openxlsx::readWorkbook('Fiscal_Dataset_EUSILC_12C_ANALYSIS_READY.xlsx',\n")
cat("                                sheet='Data', check.names=FALSE)\n")
cat("    s <- d[d$in_analytic_sample=='YES', ]\n")
cat("    sum(grepl('HB110', s$eligibility_conditions_applied))   # measures affected\n")
cat("    table(s$group_corrected[grepl('HB110', s$eligibility_conditions_applied)])\n")
