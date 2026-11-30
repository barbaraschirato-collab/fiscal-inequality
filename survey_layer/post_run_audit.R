# =====================================================================
# post_run_audit.R   (STEP 5-6 — post-run gate)
# Immediate pass/fail checks on the freshly written eligibility CSVs, and
# an old-vs-new diff that isolates whether the bridge fix did what we
# predicted (retired/inactive measures recover from false 0%).
#
# PREREQUISITE: before re-running the engine you backed up the previous
# CSVs into <output_dir>/eligibility_prev/  (Step 0 in the guide).
#
# Run after the re-run: source(file.path(pipeline_dir, "post_run_audit.R"))
# =====================================================================

post_run_audit <- function(cfg, countries = cfg$countries) {
  out_dir  <- cfg$output_dir
  prev_dir <- file.path(out_dir, "eligibility_prev")

  read_all <- function(dir) {
    do.call(rbind, lapply(countries, function(cc) {
      f <- file.path(dir, sprintf("eligibility_corrected_%s.csv", cc))
      if (!file.exists(f)) return(NULL)
      d <- read.csv(f, stringsAsFactors = FALSE)
      d$eligible_pct <- suppressWarnings(as.numeric(d$eligible_pct))
      d
    }))
  }
  new <- read_all(out_dir)
  stopifnot(!is.null(new))

  hr <- function() cat(strrep("-", 69), "\n")
  cat("=====================================================================\n")
  cat("POST-RUN AUDIT\n"); cat("=====================================================================\n")

  # CHECK 1 — total in-scope rows (expected = 3240 per original six,
  # 2782 per new six, 6022 for all twelve)
  exp_n <- sum(c("DE","ES","FR","IE","IT","PT") %in% countries) * 0 +
           (if (all(c("DE","ES","FR","IE","IT","PT") %in% countries)) 3240 else 0) +
           (if (all(c("NL","EL","FI","DK","BE","AT") %in% countries)) 2782 else 0)
  cat("[1] Total rows:", nrow(new),
      if (exp_n > 0) sprintf(" (expected %d)  -> %s", exp_n,
                             if (nrow(new) == exp_n) "OK" else "INVESTIGATE")
      else "  (no reference count for this country subset)", "\n")
  cat("    countries read:", paste(sort(unique(new$country)), collapse=", "), "\n")

  # CHECK 2 — status breakdown (overall + by country)
  hr(); cat("[2] Status breakdown (overall):\n")
  print(table(new$status))
  cat("\n    Usable %% by country:\n")
  print(round(100 * tapply(new$status %in% c("OK","PARTIAL"), new$country, mean), 1))

  # CHECK 3 — BUG-DEATH: no impossible bridged codes may survive
  hr()
  bad_pl040a <- grepl("PL040A=(5|6|7|8|9|10|11)\\b", new$conditions)
  bad_pl030_7 <- grepl("PL030=7\\b.*bridged", new$conditions) &
                 !grepl("PL031=11", new$conditions)  # 7 only valid if from military(11)
  cat("[3] BUG-DEATH CHECKS (both must be 0):\n")
  cat("    impossible PL040A codes 5-11 :", sum(bad_pl040a), "\n")
  cat("    PL030=7 used for non-military :", sum(bad_pl030_7), "\n")
  if (any(bad_pl040a)) print(head(new[bad_pl040a, c("country","year","conditions")], 5))

  # CHECK 4 — zero-eligible rate among usable (should drop vs the ~7.9% baseline)
  hr()
  u <- new[new$status %in% c("OK","PARTIAL"), ]
  z <- mean(u$eligible_pct == 0, na.rm = TRUE)
  cat("[4] Usable rows at exactly 0%%:", sum(u$eligible_pct == 0, na.rm = TRUE),
      sprintf("(%.1f%%)  [was 7.9%% before the fix]\n", 100 * z))

  # CHECK 5 — distribution sanity + pop-wide should be ~100 (weighted)
  hr(); cat("[5] eligible_pct distribution among usable:\n")
  print(round(quantile(u$eligible_pct, c(0,.1,.25,.5,.75,.9,1), na.rm = TRUE), 1))
  popwide <- u[!grepl("&", u$conditions) & grepl("^RB020=", u$conditions), ]
  if (nrow(popwide))
    cat("    pop-wide (country-only) median:", round(median(popwide$eligible_pct, na.rm=TRUE),1),
        "% (expect ~100)\n")

  # CHECK 6 — OLD vs NEW diff: did false zeros recover?
  hr()
  prev_files <- if (dir.exists(prev_dir))
      list.files(prev_dir, "^eligibility_corrected_.*\\.csv$") else character(0)
  if (length(prev_files) > 0) {
    old <- read_all(prev_dir)
    mrg <- merge(old[, c("row_id","status","eligible_pct")],
                 new[, c("row_id","status","eligible_pct")],
                 by = "row_id", suffixes = c("_old","_new"))
    rec <- subset(mrg, (is.na(eligible_pct_old) | eligible_pct_old == 0) &
                        !is.na(eligible_pct_new) & eligible_pct_new > 0)
    cat("[6] OLD vs NEW diff (weighting can shift every row; recovery from 0",
        "isolates the bridge fix):\n")
    cat("    rows recovered from 0/NA -> positive:", nrow(rec), "\n")
    if (nrow(rec))
      cat("    mean new share among recovered  :",
          round(mean(rec$eligible_pct_new), 1), "%  (retiree/inactive measures)\n")
    mrg$delta <- mrg$eligible_pct_new - mrg$eligible_pct_old
    cat("\n    Largest upward moves (row_id | old | new | delta):\n")
    print(head(mrg[order(-mrg$delta),
                   c("row_id","eligible_pct_old","eligible_pct_new","delta")], 10),
          row.names = FALSE)
  } else {
    cat("[6] SKIPPED — no baseline CSVs in", prev_dir, "\n",
        "   (this is expected on a first run for a country set; to enable the\n",
        "    diff next time, copy the current CSVs there BEFORE re-running:\n",
        "      file.copy(list.files(cfg$output_dir, '^eligibility_corrected_.*csv$',\n",
        "                full.names=TRUE), file.path(cfg$output_dir,'eligibility_prev'),\n",
        "                overwrite=TRUE)\n")
  }
  hr(); cat("Audit done. Send the six eligibility_corrected_<CC>.csv for the deep re-audit.\n")
  invisible(new)
}

if (!exists("SKIP_AUTORUN")) post_run_audit(cfg)
