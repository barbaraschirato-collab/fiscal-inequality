eusilc_fiscal_dataset_audit <- function(cfg,
                                        fiscal_dataset_path,
                                        countries = NULL,
                                        output_dir = NULL,
                                        extreme_pctile_lo = 0.1,
                                        extreme_pctile_hi = 99.9) {
  # EUSILC_FISCAL_DATASET_AUDIT
  # Systematic error-detection tool for the AI-extracted fiscal targeting
  # dataset, using EU-SILC microdata as ground truth. Three checks:
  #
  # A. MAGNITUDE IMPLAUSIBILITY: for every numeric threshold condition on
  #    an income variable (HY020, PY*G, HY*G), computes the actual empirical
  #    percentile of that threshold value within the real EU-SILC
  #    distribution of that variable, for the correct country and year.
  #    A threshold that falls below the extreme_pctile_lo percentile or
  #    above extreme_pctile_hi (default outside [0.1, 99.9]) is flagged as
  #    implausible -- almost always a unit/scale error (e.g. monthly vs
  #    annual, wrong variable, decimal shift) rather than a genuine
  #    ultra-narrow eligibility rule.
  #
  # B. VARIABLE CONFUSION: flags measure rows where BOTH a total-income
  #    variable (HY020) AND an income-COMPONENT variable (PY*G/HY*G other
  #    than HY020) are used as numeric thresholds simultaneously with
  #    very different magnitudes -- the classic sign that the extraction
  #    process attached a component-level threshold (e.g. a pension
  #    bracket) to the total-income variable name, or vice versa.
  #
  # C. COMPOUND CONDITION INVENTORY: counts how many targeting cells
  #    contain compound logic ("X AND Y", "X OR Y", comma lists mixed
  #    with text) that the current simple parser cannot evaluate, broken
  #    down by variable -- to prioritise which conditions are worth
  #    manually re-coding vs extending the parser for.
  #
  # Outputs (to output_dir):
  #   audit_magnitude_flags.csv    -- Check A flagged rows
  #   audit_variable_confusion.csv -- Check B flagged rows
  #   audit_compound_conditions.csv -- Check C inventory
  #
  # Example:
  #   eusilc_fiscal_dataset_audit(cfg, fiscal_dataset_path, cfg$countries)
  
  if (!requireNamespace("readxl", quietly = TRUE))
    stop("Install readxl: install.packages('readxl')")
  
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  country_map <- c(ITA="IT", FRA="FR", ESP="ES", DEU="DE", IRL="IE", PRT="PT")
  
  timestamp <- format(Sys.time(), "%Y%m%d_%H%M%S")
  log_path <- file.path(output_dir, sprintf("fiscal_dataset_audit_%s.txt", timestamp))
  log_con <- file(log_path, open = "wt")
  tee <- function(...) { msg <- paste0(...); message(msg); writeLines(msg, log_con) }
  
  tee("=============================================================")
  tee("FISCAL DATASET AUDIT: using EU-SILC as ground truth")
  tee(sprintf("Run at: %s", format(Sys.time())))
  tee("=============================================================")
  
  # ---- Load and clean fiscal dataset (same NA-string fix as diagnostics) ----
  message("Loading fiscal dataset...")
  fd <- readxl::read_excel(fiscal_dataset_path, sheet = "Data", guess_max = 1e6)
  fd <- as.data.frame(fd)
  fd$country <- country_map[fd$Country]
  fd$row_id <- seq_len(nrow(fd))
  
  eusilc_cols <- grep("^EUSILC_", names(fd), value = TRUE)
  for (col in eusilc_cols) {
    v_chr <- trimws(as.character(fd[[col]]))
    v_chr[v_chr %in% c("NA","N/A","na","","NaN")] <- NA
    fd[[col]] <- v_chr
  }
  
  fd_scope <- fd[!is.na(fd$country) & fd$country %in% countries &
                   fd$Year >= 2004 & fd$Year <= 2024, ]
  
  # Income-type variables we can benchmark against EU-SILC percentiles
  income_vars <- c("HY020","HY040G","HY050G","HY060G","HY070G","HY090G",
                   "HY100G","HY130G","PY010G","PY020G","PY050G","PY080G",
                   "PY090G","PY100G","PY110G","PY120G","PY130G","PY140G")
  income_cols <- paste0("EUSILC_", income_vars)
  income_cols <- income_cols[income_cols %in% eusilc_cols]
  
  # Extract a single numeric threshold from a condition string, if possible
  extract_threshold <- function(cond) {
    cond <- trimws(as.character(cond))
    if (is.na(cond)) return(NA)
    if (grepl("^-?\\d+(\\.\\d+)?$", cond)) return(as.numeric(cond))
    if (grepl("^[<>]=?\\s*-?\\d+(\\.\\d+)?$", cond))
      return(as.numeric(gsub("[<>=\\s]", "", cond)))
    if (grepl("^-?\\d+(\\.\\d+)?\\s*-\\s*-?\\d+(\\.\\d+)?$", cond)) {
      parts <- as.numeric(trimws(strsplit(cond, "-")[[1]]))
      return(max(parts, na.rm = TRUE))  # use upper bound of range for benchmarking
    }
    NA
  }
  
  # =========================================================================
  # CHECK A: Magnitude implausibility (one country loaded at a time)
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK A: Magnitude implausibility (empirical percentile check)")
  tee("#############################################################")
  
  flagged_a <- list()
  
  for (cty in countries) {
    cty_rows <- fd_scope[fd_scope$country == cty, ]
    if (nrow(cty_rows) == 0) next
    
    # Which income columns actually have numeric-threshold values for this country?
    cty_used_cols <- income_cols[sapply(income_cols, function(c)
      any(!is.na(cty_rows[[c]])))]
    if (length(cty_used_cols) == 0) next
    
    tee(sprintf("\n--- %s: checking %d income-threshold variables ---",
                cty, length(cty_used_cols)))
    
    mpath <- file.path(cfg$output_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cty))
    if (!file.exists(mpath)) { tee(sprintf("  merged file not found, skipping.")); next }
    m <- readRDS(mpath)
    
    for (col in cty_used_cols) {
      varname <- sub("^EUSILC_", "", col)
      if (!(varname %in% names(m))) next
      
      rows_with_val <- cty_rows[!is.na(cty_rows[[col]]), ]
      if (nrow(rows_with_val) == 0) next
      
      for (i in seq_len(nrow(rows_with_val))) {
        r <- rows_with_val[i, ]
        yr <- as.character(r$Year)
        thresh <- extract_threshold(r[[col]])
        if (is.na(thresh)) next  # not a simple numeric threshold, skip (Check C territory)
        
        vals <- suppressWarnings(as.numeric(m[[varname]][m$RB010 == yr]))
        vals <- vals[!is.na(vals)]
        if (length(vals) < 30) next  # not enough data to benchmark reliably
        
        pctile <- 100 * mean(vals <= thresh)
        
        if (pctile < extreme_pctile_lo || pctile > extreme_pctile_hi) {
          flagged_a[[length(flagged_a)+1]] <- data.frame(
            row_id = r$row_id, country = cty, year = yr,
            variable = varname, extracted_condition = r[[col]],
            extracted_threshold = thresh,
            empirical_percentile = round(pctile, 2),
            var_median = round(median(vals), 0),
            var_p99 = round(quantile(vals, 0.99), 0),
            measure = substr(r$Measure, 1, 80),
            stringsAsFactors = FALSE
          )
        }
      }
    }
    rm(m); gc(verbose = FALSE)
  }
  
  flagged_a_df <- if (length(flagged_a) > 0) do.call(rbind, flagged_a) else
    data.frame()
  tee(sprintf("\nTotal flagged rows (threshold outside [%.1f, %.1f] percentile): %d",
              extreme_pctile_lo, extreme_pctile_hi, nrow(flagged_a_df)))
  if (nrow(flagged_a_df) > 0) {
    tee("\nSample flagged rows:")
    for (i in seq_len(min(15, nrow(flagged_a_df)))) {
      r <- flagged_a_df[i, ]
      tee(sprintf("  [%s %s row %d] %s = %s -> percentile %.1f (median=%s, p99=%s)",
                  r$country, r$year, r$row_id, r$variable, r$extracted_condition,
                  r$empirical_percentile, r$var_median, r$var_p99))
      tee(sprintf("    Measure: %s", r$measure))
    }
    write.csv(flagged_a_df, file.path(output_dir, "audit_magnitude_flags.csv"),
              row.names = FALSE)
  }
  
  # =========================================================================
  # CHECK B: Variable confusion (HY020 total vs PY*/HY* component together)
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK B: Variable confusion (total income vs component together)")
  tee("#############################################################")
  
  component_cols <- setdiff(income_cols, "EUSILC_HY020")
  flagged_b <- list()
  
  if ("EUSILC_HY020" %in% eusilc_cols) {
    hy020_rows <- fd_scope[!is.na(fd_scope$EUSILC_HY020), ]
    for (i in seq_len(nrow(hy020_rows))) {
      r <- hy020_rows[i, ]
      comp_present <- component_cols[sapply(component_cols, function(c) !is.na(r[[c]]))]
      if (length(comp_present) == 0) next
      
      thresh_hy020 <- extract_threshold(r$EUSILC_HY020)
      for (comp in comp_present) {
        thresh_comp <- extract_threshold(r[[comp]])
        if (is.na(thresh_hy020) || is.na(thresh_comp)) next
        # Flag if HY020 threshold and component threshold are suspiciously
        # close in magnitude (within 20%) -- suggests the same real-world
        # figure was attached to both variable names by mistake, OR if
        # HY020's value looks implausible for total household income
        # relative to a typical component-level figure (ratio > 20x either way).
        ratio <- thresh_hy020 / thresh_comp
        if (!is.na(ratio) && (ratio > 0.8 & ratio < 1.25)) {
          flagged_b[[length(flagged_b)+1]] <- data.frame(
            row_id = r$row_id, country = r$country, year = r$Year,
            hy020_condition = r$EUSILC_HY020,
            component_var = sub("^EUSILC_","",comp),
            component_condition = r[[comp]],
            ratio = round(ratio, 2),
            measure = substr(r$Measure, 1, 80),
            stringsAsFactors = FALSE
          )
        }
      }
    }
  }
  flagged_b_df <- if (length(flagged_b) > 0) do.call(rbind, flagged_b) else data.frame()
  tee(sprintf("Rows where HY020 and a component variable share near-identical thresholds: %d",
              nrow(flagged_b_df)))
  if (nrow(flagged_b_df) > 0) {
    for (i in seq_len(min(15, nrow(flagged_b_df)))) {
      r <- flagged_b_df[i, ]
      tee(sprintf("  [%s %s row %d] HY020=%s vs %s=%s (ratio %.2f)",
                  r$country, r$year, r$row_id, r$hy020_condition,
                  r$component_var, r$component_condition, r$ratio))
      tee(sprintf("    Measure: %s", r$measure))
    }
    write.csv(flagged_b_df, file.path(output_dir, "audit_variable_confusion.csv"),
              row.names = FALSE)
  }
  
  # =========================================================================
  # CHECK C: Compound condition inventory
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK C: Compound condition inventory (needs parser extension)")
  tee("#############################################################")
  
  compound_pattern <- "\\bAND\\b|\\bOR\\b|,.*[a-zA-Z]{4,}"
  compound_rows <- list()
  compound_cells <- list()
  for (col in eusilc_cols) {
    vals <- fd_scope[[col]]
    is_compound <- !is.na(vals) & grepl(compound_pattern, vals, ignore.case = TRUE)
    if (sum(is_compound) == 0) next
    compound_rows[[col]] <- data.frame(
      variable = sub("^EUSILC_","",col),
      n_compound = sum(is_compound),
      stringsAsFactors = FALSE
    )
    idx <- which(is_compound)
    compound_cells[[col]] <- data.frame(
      row_id = fd_scope$row_id[idx],
      country = fd_scope$country[idx],
      year = fd_scope$Year[idx],
      variable = sub("^EUSILC_","",col),
      condition_text = vals[idx],
      measure = substr(fd_scope$Measure[idx], 1, 100),
      stringsAsFactors = FALSE
    )
  }
  compound_df <- if (length(compound_rows) > 0) do.call(rbind, compound_rows) else data.frame()
  compound_df <- compound_df[order(-compound_df$n_compound), ]
  compound_cells_df <- if (length(compound_cells) > 0) do.call(rbind, compound_cells) else data.frame()
  
  tee(sprintf("Variables with compound (AND/OR/multi-clause) condition text: %d",
              nrow(compound_df)))
  for (i in seq_len(nrow(compound_df))) {
    tee(sprintf("  %s: %d compound conditions", compound_df$variable[i],
                compound_df$n_compound[i]))
  }
  write.csv(compound_df, file.path(output_dir, "audit_compound_conditions.csv"),
            row.names = FALSE)
  
  # Full cell-level listing for manual recoding
  tee("\nFull listing of every compound-condition cell (for manual recoding):")
  compound_cells_df <- compound_cells_df[order(compound_cells_df$variable,
                                               compound_cells_df$country,
                                               compound_cells_df$year), ]
  for (i in seq_len(nrow(compound_cells_df))) {
    r <- compound_cells_df[i, ]
    tee(sprintf("  [row %d | %s %s | %s] %s", r$row_id, r$country, r$year,
                r$variable, r$condition_text))
    tee(sprintf("      Measure: %s", r$measure))
  }
  write.csv(compound_cells_df,
            file.path(output_dir, "audit_compound_conditions_full_listing.csv"),
            row.names = FALSE)
  
  # =========================================================================
  # CHECK D: HY020 misapplication -- firm-level measures and weekly units
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK D: HY020 misapplication (firm-level targets, weekly units)")
  tee("#############################################################")
  
  # D1. Firm/business-level keywords: HY020 (household income) cannot be
  # the right target for a measure that is actually about firm turnover,
  # corporate tax, VAT thresholds, or entity-level relief. These rows
  # should have HY020 dropped entirely -- there is no household-level
  # substitute, since EU-SILC does not observe firm characteristics.
  firm_keywords <- paste(c(
    "\\bIS\\b", "corporat", "\\bCA\\b", "chiffre d'affaires", "turnover",
    "VAT (cash accounting|threshold|registration)", "IVA (soglia|regime)", "entrepreneur relief", "company", "companies",
    "\\bfirm\\b", "\\bIFA\\b", "film relief", "business(es)?",
    "small compan", "\\bSME\\b", "corporation tax", "cash accounting"
  ), collapse = "|")
  
  hy020_rows_all <- fd_scope[!is.na(fd_scope$EUSILC_HY020), ]
  is_firm <- grepl(firm_keywords, hy020_rows_all$Measure, ignore.case = TRUE)
  firm_flagged <- hy020_rows_all[is_firm, c("row_id","country","Year",
                                            "EUSILC_HY020","Measure")]
  names(firm_flagged) <- c("row_id","country","year","hy020_condition","measure")
  firm_flagged$measure <- substr(firm_flagged$measure, 1, 120)
  
  tee(sprintf("D1. HY020 conditions on measures with firm/business keywords: %d",
              nrow(firm_flagged)))
  tee("    Recommendation: DROP HY020 entirely (no household-level substitute exists).")
  if (nrow(firm_flagged) > 0) {
    for (i in seq_len(min(20, nrow(firm_flagged)))) {
      r <- firm_flagged[i, ]
      tee(sprintf("  [row %d | %s %s] HY020=%s -- %s",
                  r$row_id, r$country, r$year, r$hy020_condition, r$measure))
    }
    write.csv(firm_flagged, file.path(output_dir, "audit_firm_level_flags.csv"),
              row.names = FALSE)
  }
  
  # D2. Weekly-unit thresholds: measure text mentions "per week" / "/week"
  # / "weekly" alongside a small HY020 threshold (annual EU-SILC income
  # variable) -- the value is almost certainly a weekly amount that needs
  # x52 conversion to be comparable to HY020, not a genuine ultra-low
  # annual income eligibility rule.
  weekly_pattern <- "per week|/week|weekly|p\\.a\\.|€\\d+/week"
  is_weekly <- grepl(weekly_pattern, hy020_rows_all$Measure, ignore.case = TRUE)
  weekly_flagged <- hy020_rows_all[is_weekly & !is_firm,
                                   c("row_id","country","Year",
                                     "EUSILC_HY020","Measure")]
  names(weekly_flagged) <- c("row_id","country","year","hy020_condition","measure")
  weekly_flagged$measure <- substr(weekly_flagged$measure, 1, 120)
  
  tee(sprintf("\nD2. HY020 conditions on measures mentioning weekly amounts: %d",
              nrow(weekly_flagged)))
  tee("    Recommendation: multiply threshold by 52 before applying (weekly -> annual).")
  if (nrow(weekly_flagged) > 0) {
    for (i in seq_len(nrow(weekly_flagged))) {
      r <- weekly_flagged[i, ]
      tee(sprintf("  [row %d | %s %s] HY020=%s -- %s",
                  r$row_id, r$country, r$year, r$hy020_condition, r$measure))
    }
    write.csv(weekly_flagged, file.path(output_dir, "audit_weekly_unit_flags.csv"),
              row.names = FALSE)
  }
  
  # D3. Monthly-unit thresholds: measure text mentions "per month"/"/month"
  # /"monthly" alongside an income threshold. Unlike weekly (D2), monthly
  # mentions are NOT reliably wrong -- some extracted values already
  # represent the correct annualised figure (e.g. "EUR 5,100 per month"
  # correctly recorded as HY020<=61200 = 5100*12). We disambiguate using
  # the empirical percentile test from Check A: for each candidate, test
  # BOTH the raw extracted value and its x12 version against the real
  # EU-SILC distribution for that country/year/variable, and report which
  # one lands in a plausible range (5th-95th percentile) -- that is very
  # likely the correct interpretation.
  monthly_pattern <- "per month|/month|monthly|€\\d+/month|EUR\\s?\\d+/month"
  monthly_candidate_rows <- fd_scope[
    grepl(monthly_pattern, fd_scope$Measure, ignore.case = TRUE), ]
  
  monthly_flagged <- list()
  for (cty in countries) {
    cty_rows <- monthly_candidate_rows[monthly_candidate_rows$country == cty, ]
    cty_used_cols <- income_cols[sapply(income_cols, function(c)
      any(!is.na(cty_rows[[c]])))]
    if (length(cty_used_cols) == 0) next
    
    mpath <- file.path(cfg$output_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cty))
    if (!file.exists(mpath)) next
    m <- readRDS(mpath)
    
    for (col in cty_used_cols) {
      varname <- sub("^EUSILC_", "", col)
      if (!(varname %in% names(m))) next
      rows_with_val <- cty_rows[!is.na(cty_rows[[col]]), ]
      if (nrow(rows_with_val) == 0) next
      
      for (i in seq_len(nrow(rows_with_val))) {
        r <- rows_with_val[i, ]
        yr <- as.character(r$Year)
        thresh <- extract_threshold(r[[col]])
        if (is.na(thresh)) next
        
        vals <- suppressWarnings(as.numeric(m[[varname]][m$RB010 == yr]))
        vals <- vals[!is.na(vals)]
        if (length(vals) < 30) next
        
        pctile_raw <- 100 * mean(vals <= thresh)
        pctile_x12 <- 100 * mean(vals <= thresh * 12)
        
        raw_plausible <- pctile_raw >= 5 & pctile_raw <= 95
        x12_plausible <- pctile_x12 >= 5 & pctile_x12 <= 95
        
        verdict <- if (raw_plausible && !x12_plausible) "raw value already correct"
        else if (x12_plausible && !raw_plausible) "NEEDS x12 CORRECTION"
        else if (raw_plausible && x12_plausible) "ambiguous -- both plausible, check manually"
        else "neither plausible -- likely a different error"
        
        monthly_flagged[[length(monthly_flagged)+1]] <- data.frame(
          row_id = r$row_id, country = cty, year = yr, variable = varname,
          extracted_condition = r[[col]], extracted_threshold = thresh,
          pctile_raw = round(pctile_raw, 1), pctile_x12 = round(pctile_x12, 1),
          verdict = verdict, measure = substr(r$Measure, 1, 100),
          stringsAsFactors = FALSE
        )
      }
    }
    rm(m); gc(verbose = FALSE)
  }
  
  monthly_df <- if (length(monthly_flagged) > 0) do.call(rbind, monthly_flagged) else
    data.frame()
  tee(sprintf("\nD3. Income conditions on measures mentioning monthly amounts: %d",
              nrow(monthly_df)))
  if (nrow(monthly_df) > 0) {
    tee(sprintf("    NEEDS x12 CORRECTION: %d",
                sum(monthly_df$verdict == "NEEDS x12 CORRECTION")))
    tee(sprintf("    Already correct (raw): %d",
                sum(monthly_df$verdict == "raw value already correct")))
    tee(sprintf("    Ambiguous: %d",
                sum(monthly_df$verdict == "ambiguous -- both plausible, check manually")))
    tee(sprintf("    Neither plausible: %d",
                sum(monthly_df$verdict == "neither plausible -- likely a different error")))
    tee("")
    for (i in seq_len(nrow(monthly_df))) {
      r <- monthly_df[i, ]
      tee(sprintf("  [row %d | %s %s | %s] %s -> raw pctile=%.1f, x12 pctile=%.1f -- %s",
                  r$row_id, r$country, r$year, r$variable, r$extracted_condition,
                  r$pctile_raw, r$pctile_x12, r$verdict))
      tee(sprintf("      %s", r$measure))
    }
    write.csv(monthly_df, file.path(output_dir, "audit_monthly_unit_flags.csv"),
              row.names = FALSE)
  }
  
  tee("\n=============================================================")
  tee("AUDIT COMPLETE")
  tee(sprintf("Log saved: %s", log_path))
  tee("=============================================================")
  close(log_con)
  
  invisible(list(magnitude_flags = flagged_a_df,
                 variable_confusion = flagged_b_df,
                 compound_conditions = compound_df,
                 compound_conditions_full = compound_cells_df,
                 firm_level_flags = firm_flagged,
                 weekly_unit_flags = weekly_flagged,
                 monthly_unit_flags = monthly_df))
}