eusilc_fiscal_targeting_diagnostics <- function(cfg,
                                                fiscal_dataset_path,
                                                countries = NULL,
                                                output_dir = NULL,
                                                n_per_country = 3,
                                                manual_selection = NULL,
                                                run_check4 = TRUE) {
  # EUSILC_FISCAL_TARGETING_DIAGNOSTICS
  # First-pass validation of the matching between fiscal measure "targets"
  # in the Fiscal_Dataset and actual EU-SILC household/person variables.
  #
  # CHECKS 1-3 are cheap (no merged microdata loaded) and always run.
  # CHECK 4 (eligibility share sanity check) is the expensive one -- it
  # loads one country's merged EU-SILC file at a time, runs its sampled
  # measures, then frees that file before moving to the next country.
  # This avoids holding all six countries' merged files in memory at once,
  # which is what caused the earlier crash.
  #
  # Two ways to control Check 4's workload:
  #   n_per_country    -- small fixed number of measures per country
  #                       (default 2), chosen deterministically (first
  #                       n_per_country targeted+parseable measures found
  #                       per country, not randomly sampled across all six).
  #   manual_selection -- optional data.frame with columns country, year,
  #                       measure (substring match) to hand-pick exactly
  #                       which measures to check instead of the default
  #                       "first n_per_country" selection. Use this once
  #                       you know which specific policies you want to
  #                       spot-check.
  #   run_check4       -- set FALSE to skip Check 4 entirely and only run
  #                       the cheap Checks 1-3 (useful for a very fast
  #                       first pass before committing to any microdata load).
  #
  # Example -- cheap checks only, first pass:
  #   eusilc_fiscal_targeting_diagnostics(cfg, path, run_check4 = FALSE)
  #
  # Example -- 2 measures per country, deterministic:
  #   eusilc_fiscal_targeting_diagnostics(cfg, path, n_per_country = 2)
  #
  # Example -- hand-picked measures:
  #   sel <- data.frame(
  #     country = c("IT","IT","ES","ES"),
  #     year    = c(2012, 2013, 2012, 2013),
  #     measure = c("VAT", "IMU", "IVA", "IRPF"))
  #   eusilc_fiscal_targeting_diagnostics(cfg, path, manual_selection = sel)
  
  if (!requireNamespace("readxl", quietly = TRUE))
    stop("Install readxl: install.packages('readxl')")
  
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  country_map <- c(ITA="IT", FRA="FR", ESP="ES", DEU="DE", IRL="IE", PRT="PT")
  
  timestamp <- format(Sys.time(), "%Y%m%d_%H%M%S")
  log_path <- file.path(output_dir,
                        sprintf("fiscal_targeting_diagnostics_%s.txt", timestamp))
  log_con <- file(log_path, open = "wt")
  tee <- function(...) { msg <- paste0(...); message(msg); writeLines(msg, log_con) }
  
  tee("=============================================================")
  tee("FISCAL-TO-EUSILC TARGETING MATCHING DIAGNOSTICS")
  tee(sprintf("Run at: %s", format(Sys.time())))
  tee("=============================================================")
  
  # ---- Load fiscal dataset (cheap, no microdata) ----
  message("Loading fiscal dataset...")
  fd <- readxl::read_excel(fiscal_dataset_path, sheet = "Data", guess_max = 1e6)
  fd <- as.data.frame(fd)
  fd$country <- country_map[fd$Country]
  
  eusilc_cols <- grep("^EUSILC_", names(fd), value = TRUE)
  
  # ---- Register-prefix equivalence map ----
  # EU-SILC repeats certain identifying variables (year, country, household
  # ID) across all four register files with different prefixes: D (household
  # register), H (household data), R (person register), P (person data).
  # During the household+person merge, duplicate copies are dropped -- only
  # one canonical version survives. This map lets Check 1 and Check 4
  # recognise "DB020" as present-but-renamed (via RB020) rather than
  # genuinely missing, instead of flagging every D/H-register alias as absent.
  register_equiv <- c(
    DB010 = "RB010", DB020 = "RB020", DB030 = "RB040",  # RB040 = derived HH id
    HB010 = "RB010", HB020 = "RB020", HB030 = "RB040",
    PB020 = "RB020"
    # Variables with NO equivalent (HB021 tenure, HB110 household type,
    # HG006 children count, A14 country of birth, PB220/PH012) are
    # genuinely absent from the current merge and would need to be
    # re-attached from the household-level file if targeting requires them.
  )
  resolve_varname <- function(v) {
    if (v %in% names(register_equiv)) unname(register_equiv[v]) else v
  }
  
  # CRITICAL FIX: the source Excel file uses the literal text string "NA"
  # (not a genuinely blank cell) to mark "not a target for this dimension".
  # readxl reads this as the character string "NA", which R's is.na() does
  # NOT recognise as missing -- every column was showing 100% "filled"
  # before this fix. Convert literal "NA" / blank / whitespace-only strings
  # to true NA in the targeting columns before any further processing.
  for (col in eusilc_cols) {
    v <- fd[[col]]
    v_chr <- trimws(as.character(v))
    v_chr[v_chr %in% c("NA", "N/A", "na", "", "NaN")] <- NA
    fd[[col]] <- v_chr
  }
  n_true_na <- sum(sapply(fd[eusilc_cols], function(x) sum(is.na(x))))
  n_total_cells <- length(eusilc_cols) * nrow(fd)
  message(sprintf("  After NA-string fix: %d of %d targeting cells (%.1f%%) are genuinely NA (untargeted).",
                  n_true_na, n_total_cells, 100*n_true_na/n_total_cells))
  
  # =========================================================================
  # CHECK 1: Variable existence
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK 1: Variable existence in merged EU-SILC data")
  tee("#############################################################")
  
  sample_path <- file.path(cfg$output_dir,
                           sprintf("EU_SILC_CROSS_merged_%s.rds", countries[1]))
  m_sample <- readRDS(sample_path)
  available_vars <- names(m_sample)
  rm(m_sample); gc(verbose = FALSE)
  
  filled_counts <- sapply(eusilc_cols, function(c) sum(!is.na(fd[[c]])))
  used_cols <- eusilc_cols[filled_counts > 0]
  used_varnames <- sub("^EUSILC_", "", used_cols)
  used_varnames_resolved <- sapply(used_varnames, resolve_varname)
  
  missing_vars <- used_varnames[!(used_varnames_resolved %in% available_vars)]
  renamed_vars <- used_varnames[used_varnames %in% names(register_equiv) &
                                  used_varnames_resolved %in% available_vars]
  tee(sprintf("Targeting variables used (>0 filled values): %d", length(used_cols)))
  if (length(renamed_vars) > 0) {
    tee(sprintf("Found via register-prefix equivalence (e.g. DB020->RB020): %d",
                length(renamed_vars)))
    for (v in renamed_vars) tee(sprintf("    %s -> %s", v, resolve_varname(v)))
  }
  tee(sprintf("Genuinely NOT found (no equivalence available): %d", length(missing_vars)))
  if (length(missing_vars) > 0) {
    tee("  Missing variables:")
    for (v in missing_vars) {
      n <- filled_counts[paste0("EUSILC_", v)]
      tee(sprintf("    %s (used in %d measure rows)", v, n))
    }
    tee("  NOTE: some may be period-specific (e.g. PL030 pre-2011, PL031")
    tee("  2011-2020, PL040A 2021+) and legitimately absent from a single")
    tee("  country's file -- verify before treating as a genuine mismatch.")
  } else {
    tee("  All used targeting variables found. Good.")
  }
  
  # =========================================================================
  # CHECK 2: Parseability classification
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK 2: Parseability of targeting values")
  tee("#############################################################")
  
  classify_value <- function(v) {
    if (is.na(v)) return("NA")
    s <- trimws(as.character(v))
    if (grepl("^-?\\d+(\\.\\d+)?$", s)) return("exact_numeric")
    if (grepl("^[A-Za-z]{1,3}$", s)) return("exact_code")
    if (grepl("^[<>]=?\\s*-?\\d+(\\.\\d+)?$", s)) return("threshold")
    if (grepl("^-?\\d+(\\.\\d+)?\\s*-\\s*-?\\d+(\\.\\d+)?$", s)) return("range_numeric")
    if (grepl("^[A-Za-z]\\s*-\\s*[A-Za-z]$", s)) return("range_alpha")
    if (grepl("[|]", s) || grepl("^[0-9]+(,[0-9]+)+$", s)) return("list")
    return("unparseable_text")
  }
  
  parse_summary <- list()
  for (col in used_cols) {
    vals <- fd[[col]][!is.na(fd[[col]])]
    if (length(vals) == 0) next
    classes <- sapply(vals, classify_value)
    tab <- table(classes)
    pct_unparseable <- 100 * sum(classes == "unparseable_text") / length(classes)
    parse_summary[[col]] <- data.frame(
      variable = sub("^EUSILC_", "", col),
      n_filled = length(vals),
      pct_unparseable = round(pct_unparseable, 1),
      dominant_type = names(sort(tab, decreasing = TRUE))[1],
      stringsAsFactors = FALSE
    )
  }
  parse_df <- do.call(rbind, parse_summary)
  parse_df <- parse_df[order(-parse_df$n_filled), ]
  
  tee(sprintf("%-12s %10s %18s %s", "Variable", "N filled", "% unparseable", "Dominant type"))
  for (i in seq_len(nrow(parse_df))) {
    tee(sprintf("%-12s %10d %18.1f %s",
                parse_df$variable[i], parse_df$n_filled[i],
                parse_df$pct_unparseable[i], parse_df$dominant_type[i]))
  }
  
  overall_unparseable <- 100 * sum(parse_df$n_filled * parse_df$pct_unparseable / 100) /
    sum(parse_df$n_filled)
  tee(sprintf("\nOverall targeting-value share unparseable: %.1f%%", overall_unparseable))
  
  write.csv(parse_df, file.path(output_dir, "targeting_parseability_summary.csv"),
            row.names = FALSE)
  
  # =========================================================================
  # CHECK 3: Country/year coverage
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK 3: Country/year coverage")
  tee("#############################################################")
  
  fd_scope <- fd[!is.na(fd$country) & fd$country %in% countries &
                   fd$Year >= 2004 & fd$Year <= 2024, ]
  n_out_of_scope <- nrow(fd) - nrow(fd_scope)
  tee(sprintf("Total measure rows: %d", nrow(fd)))
  tee(sprintf("Rows in scope (country in sample, year 2004-2024): %d", nrow(fd_scope)))
  tee(sprintf("Rows out of scope: %d", n_out_of_scope))
  
  tee("\nMeasure rows by country (in-scope):")
  print_tab <- table(fd_scope$country)
  for (cty in names(print_tab)) tee(sprintf("  %s: %d", cty, print_tab[cty]))
  
  fd_scope_targeted <- fd_scope[fd_scope$target_population_found == TRUE, ]
  tee("\nMeasure rows by country, WITH a target found and in-scope:")
  print_tab2 <- table(fd_scope_targeted$country)
  for (cty in names(print_tab2)) tee(sprintf("  %s: %d", cty, print_tab2[cty]))
  
  if (!run_check4) {
    tee("\nrun_check4 = FALSE -- skipping Check 4. Re-run with run_check4 = TRUE")
    tee("once ready to load microdata (this is the memory-heavy step).")
    close(log_con)
    return(invisible(list(missing_vars = missing_vars, parseability = parse_df,
                          scope = fd_scope)))
  }
  
  # =========================================================================
  # CHECK 4: Eligibility share sanity check -- ONE COUNTRY AT A TIME
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK 4: Eligibility share sanity check")
  tee("#############################################################")
  
## --- patched apply_condition (layer-4 repair) ---
    unescape_cond <- function(s) {
      s <- gsub("&gt;", ">", s, fixed = TRUE)
      s <- gsub("&lt;", "<", s, fixed = TRUE)
      s <- gsub("&amp;", "&", s, fixed = TRUE)
      s
    }

    apply_condition <- function(x, cond, varname = "") {
      cond <- unescape_cond(trimws(as.character(cond)))
      cond <- gsub('^["\']|["\']$', "", cond)
      x_chr <- sub("\\.0$", "", trimws(as.character(x)))
      x_num <- suppressWarnings(as.numeric(x))
      is_income_var <- grepl("^(PY|HY)", varname)
      if (is_income_var) x_num[is.na(x_num)] <- 0
      num <- "-?\\d+(\\.\\d+)?"

      if (grepl(paste0("^", num, "$"), cond))
        return(x_chr == sub("\\.0$", "", cond) | (!is.na(x_num) & x_num == as.numeric(cond)))
      if (grepl("^[A-Za-z]{1,3}$", cond))
        return(toupper(x_chr) == toupper(cond))
      if (grepl(paste0("^<=\\s*", num, "$"), cond)) {
        thresh <- as.numeric(sub("<=\\s*", "", cond)); return(!is.na(x_num) & x_num <= thresh)
      }
      if (grepl(paste0("^>=\\s*", num, "$"), cond)) {
        thresh <- as.numeric(sub(">=\\s*", "", cond)); return(!is.na(x_num) & x_num >= thresh)
      }
      if (grepl(paste0("^<\\s*", num, "$"), cond)) {          # NEW: strict less-than
        thresh <- as.numeric(sub("<\\s*", "", cond)); return(!is.na(x_num) & x_num < thresh)
      }
      if (grepl(paste0("^>\\s*", num, "$"), cond)) {          # NEW: strict greater-than, e.g. ">0"
        thresh <- as.numeric(sub(">\\s*", "", cond)); return(!is.na(x_num) & x_num > thresh)
      }
      if (grepl(paste0("^", num, "\\s*-\\s*", num, "$"), cond)) {
        parts <- as.numeric(trimws(strsplit(cond, "-")[[1]]))
        parts <- parts[!is.na(parts)]
        return(!is.na(x_num) & x_num >= parts[1] & x_num <= parts[2])
      }
      if (grepl(",", cond)) {                                  # NEW where missing: comma lists
        opts <- sub("\\.0$", "", trimws(strsplit(cond, ",")[[1]]))
        return(toupper(x_chr) %in% toupper(opts) | (!is.na(x_num) & x_num %in% suppressWarnings(as.numeric(opts))))   # layer-4 repair: case-insensitive, numeric-aware list matching
      }
      if (grepl("[|]", cond)) {
        opts <- sub("\\.0$", "", trimws(strsplit(cond, "\\|")[[1]]))
        return(toupper(x_chr) %in% toupper(opts) | (!is.na(x_num) & x_num %in% suppressWarnings(as.numeric(opts))))   # layer-4 repair: case-insensitive, numeric-aware list matching
      }
      return(rep(NA, length(x)))
    }
  
  candidates <- fd_scope_targeted
  candidates$n_filled_cols <- rowSums(!is.na(candidates[, used_cols, drop=FALSE]))
  candidates <- candidates[candidates$n_filled_cols > 0, ]
  
  # ---- Build the selection: manual, or first-n-per-country (deterministic) ----
  if (!is.null(manual_selection)) {
    tee(sprintf("\nUsing manual selection: %d measures specified.",
                nrow(manual_selection)))
    sample_rows <- do.call(rbind, lapply(seq_len(nrow(manual_selection)), function(i) {
      sel <- manual_selection[i, ]
      sub <- candidates[candidates$country == sel$country &
                          candidates$Year == sel$year &
                          grepl(sel$measure, candidates$Measure, ignore.case = TRUE, fixed = TRUE), ]
      if (nrow(sub) == 0) {
        message(sprintf("  No match for %s %s '%s' -- skipping.",
                        sel$country, sel$year, sel$measure))
        return(NULL)
      }
      sub[1, ]  # take first match if multiple
    }))
  } else {
    tee(sprintf("\nUsing first %d targeted+parseable measures per country (deterministic).",
                n_per_country))
    sample_rows <- do.call(rbind, lapply(countries, function(cty) {
      sub <- candidates[candidates$country == cty, ]
      if (nrow(sub) == 0) return(NULL)
      take <- min(n_per_country, nrow(sub))
      sub[seq_len(take), ]
    }))
  }
  
  if (is.null(sample_rows) || nrow(sample_rows) == 0) {
    tee("No measures selected for Check 4 -- nothing to check.")
    close(log_con)
    return(invisible(list(missing_vars = missing_vars, parseability = parse_df,
                          scope = fd_scope)))
  }
  
  results <- list()
  
  # Process ONE COUNTRY AT A TIME -- load its merged file once, run all its
  # sampled checks, then free memory before moving to the next country.
  for (cty in unique(sample_rows$country)) {
    mpath <- file.path(cfg$output_dir,
                       sprintf("EU_SILC_CROSS_merged_%s.rds", cty))
    if (!file.exists(mpath)) {
      tee(sprintf("  Merged file not found for %s -- skipping.", cty))
      next
    }
    tee(sprintf("\n--- Loading %s merged file ---", cty))
    m <- readRDS(mpath)
    
    cty_rows <- sample_rows[sample_rows$country == cty, ]
    
    for (i in seq_len(nrow(cty_rows))) {
      row <- cty_rows[i, ]
      yr  <- as.character(row$Year)
      
      m_yr <- m[m$RB010 == yr, ]
      if (nrow(m_yr) == 0) {
        results[[length(results)+1]] <- data.frame(
          country=cty, year=yr, measure=substr(row$Measure,1,50),
          conditions="", conditions_dropped="", status="NO DATA FOR YEAR", eligible_pct=NA,
          stringsAsFactors=FALSE)
        next
      }
      
      conds_used <- used_cols[!is.na(row[used_cols])]
      conds_dropped <- character(0)
      
      # ---- HY020-vs-component de-duplication ----
      # Audit finding: when a measure's threshold is genuinely component-
      # specific (e.g. wage income, pension income), the extraction process
      # frequently duplicates the identical numeric threshold onto HY020
      # (total household income) as well. Applying both as an AND would
      # incorrectly impose a household-income test the real policy never
      # specified. If HY020 and a component variable share the same
      # extracted numeric threshold on this row, drop HY020 and keep only
      # the component (more policy-specific, and the true intended target).
      hy020_col <- "EUSILC_HY020"
      
      # ---- D1/D2: firm-level and weekly-unit HY020 corrections ----
      # Same keyword logic as eusilc_fiscal_dataset_audit() Check D.
      firm_keywords <- paste(c(
        "\\bIS\\b", "corporat", "\\bCA\\b", "chiffre d'affaires", "turnover",
        "VAT (cash accounting|threshold|registration)", "IVA (soglia|regime)", "entrepreneur relief", "company", "companies",
        "\\bfirm\\b", "\\bIFA\\b", "film relief", "business(es)?",
        "small compan", "\\bSME\\b", "corporation tax", "cash accounting"
      ), collapse = "|")
      weekly_pattern <- "per week|/week|weekly|€\\d+/week"
      
      if (hy020_col %in% conds_used) {
        if (grepl(firm_keywords, row$Measure, ignore.case = TRUE)) {
          # Firm/business-level measure: no household-level substitute
          # exists for HY020 -- drop entirely rather than reassign.
          conds_used <- setdiff(conds_used, hy020_col)
          conds_dropped <- c(conds_dropped,
                             sprintf("HY020=%s [dropped: firm-level measure, no household substitute]",
                                     row[[hy020_col]]))
        } else if (grepl(weekly_pattern, row$Measure, ignore.case = TRUE)) {
          # Weekly-unit measure: annualise the threshold (x52) so it is
          # comparable to HY020, which is an annual EU-SILC income variable.
          cond_str <- trimws(as.character(row[[hy020_col]]))
          annualised <- NULL
          if (grepl("^<=\\s*-?\\d+(\\.\\d+)?$", cond_str)) {
            val <- as.numeric(sub("<=\\s*", "", cond_str))
            annualised <- sprintf("<=%.2f", val * 52)
          } else if (grepl("^>=\\s*-?\\d+(\\.\\d+)?$", cond_str)) {
            val <- as.numeric(sub(">=\\s*", "", cond_str))
            annualised <- sprintf(">=%.2f", val * 52)
          } else if (grepl("^-?\\d+(\\.\\d+)?$", cond_str)) {
            annualised <- as.character(as.numeric(cond_str) * 52)
          }
          if (!is.null(annualised)) {
            row[[hy020_col]] <- annualised
            conds_dropped <- c(conds_dropped,
                               sprintf("HY020: annualised from weekly %s -> %s",
                                       cond_str, annualised))
          }
        }
      }
      
      # ---- H: code-vs-concept correction (high-confidence categories only) ----
      # Confirmed via manual review: PL031/RB211 sometimes uses the RIGHT
      # variable but the WRONG numeric code relative to what the target
      # text describes (e.g. PL031=6 [Student] on a measure explicitly
      # targeting retirees, correct code=7). Restricted to the four
      # categories manually validated as reliable (retired, self_employed,
      # unable_to_work, student) -- "unemployed" and "employee" categories
      # showed false positives and are deliberately excluded from
      # auto-correction, left for manual review instead.
      code_categories <- list(
        retired        = list(pattern = "\\bretir|pensioners?\\b",
                              codes = list(PL031="7", RB211="3")),
        self_employed  = list(pattern = "self-employ|self employed|autonom|freelance|sole trader",
                              codes = list(PL031="3|4", RB211=NULL)),
        unable_to_work = list(pattern = "unable to work|disab(led|ility)|long-standing health",
                              codes = list(PL031="8", RB211="4")),
        student        = list(pattern = "\\bstudent[s]?\\b|\\bpupil",
                              codes = list(PL031="6", RB211="5"))
      )
      for (sv in c("PL031","RB211")) {
        sv_col <- paste0("EUSILC_", sv)
        if (!(sv_col %in% conds_used)) next
        cond_val <- row[[sv_col]]
        
        meta_pattern <- paste(c(
          "not specified", "not applicable", "not defined",
          "not restricted", "not directly applicable",
          "all employment status", "all values", "no restriction",
          "implicit", "not in provided"
        ), collapse = "|")
        if (grepl(meta_pattern, cond_val, ignore.case = TRUE)) {
          conds_used <- setdiff(conds_used, sv_col)
          conds_dropped <- c(conds_dropped,
                             sprintf("%s=%s [dropped: meta-commentary/explicitly unrestricted, not a real value]",
                                     sv, cond_val))
          next
        }
        
        actual_codes <- trimws(strsplit(gsub("[|]", ",", cond_val), ",")[[1]])
        h_search_text <- paste(row$Measure, row$target_population_summary_en)
        for (cat_name in names(code_categories)) {
          cat <- code_categories[[cat_name]]
          if (!grepl(cat$pattern, h_search_text, ignore.case = TRUE)) next
          expected <- cat$codes[[sv]]
          if (is.null(expected)) next
          expected_set <- strsplit(expected, "\\|")[[1]]
          if (!any(actual_codes %in% expected_set)) {
            row[[sv_col]] <- expected
            conds_dropped <- c(conds_dropped,
                               sprintf("%s: code corrected %s -> %s (category: %s)",
                                       sv, cond_val, expected, cat_name))
          }
          break
        }
      }
      
      # ---- G: status-variable boilerplate (PL031/RB211/PL111A/PL040A) ----
      # Confirmed via manual review of Check F/G: these categorical
      # employment/occupation-status variables are frequently misapplied
      # to measures actually targeted at businesses/entities or by
      # disaster-relief geography, not by an individual's employment
      # status (e.g. "Employers with permanent employees" tagged RB211=1;
      # "Businesses and self-employed operators... Covid-19" tagged
      # PL031=3). Also drops near-universal degenerate code lists.
      status_vars_boilerplate <- c("PL031","RB211","PL111A","PL040A")
      geo_disaster_entity_pattern <- paste(c(
        "earthquake","flood","disaster","calamit","emergenc",
        "zone affected","region affected","businesses","organi[sz]ation",
        "entit(y|ies)","\\boperators\\b","residents (of|in)",
        "abruzzo","emilia","sisma","alluvione"
      ), collapse="|")
      is_degenerate_list <- function(cond) {
        if (is.na(cond)) return(FALSE)
        parts <- if (grepl("[|]", cond)) strsplit(cond, "\\|")[[1]]
        else if (grepl(",", cond)) strsplit(cond, ",")[[1]]
        else return(FALSE)
        length(unique(trimws(parts))) >= 5
      }
      for (sv in status_vars_boilerplate) {
        sv_col <- paste0("EUSILC_", sv)
        if (!(sv_col %in% conds_used)) next
        cond_val <- row[[sv_col]]
        g1 <- is_degenerate_list(cond_val)
        g2 <- grepl(geo_disaster_entity_pattern, row$Measure, ignore.case = TRUE)
        if (g1 || g2) {
          conds_used <- setdiff(conds_used, sv_col)
          reason <- if (g1 && g2) "degenerate list + geo/entity context"
          else if (g1) "degenerate list"
          else "geo/disaster/entity context"
          conds_dropped <- c(conds_dropped,
                             sprintf("%s=%s [dropped: %s]", sv, cond_val, reason))
        }
      }
      
      # ---- D3: monthly-unit correction ----
      # Mirrors eusilc_fiscal_dataset_audit() Check D3: for measures whose
      # text mentions monthly amounts, test both the raw extracted value
      # and its x12 version against the real EU-SILC distribution for this
      # country/year/variable, using the 5th-95th percentile band as the
      # plausibility test.
      #   - raw plausible, x12 not -> keep raw (already annual)
      #   - x12 plausible, raw not -> multiply threshold by 12
      #   - neither plausible -> drop the condition entirely (the error is
      #     not a unit issue -- e.g. an aggregate budget total mistakenly
      #     attached to a household-income variable)
      #   - both plausible -> ambiguous on its own; but if this value is
      #     IDENTICAL to a sibling income condition on the same row that
      #     unambiguously needs x12, apply x12 here too (the "ambiguous"
      #     read is usually an artefact of a component variable's mass of
      #     structural zeros, not genuine evidence the raw value is right).
      monthly_pat <- "per month|/month|monthly|€\\d+/month|EUR\\s?\\d+/month"
      if (grepl(monthly_pat, row$Measure, ignore.case = TRUE)) {
        income_var_pattern <- "^EUSILC_(PY|HY)"
        income_conds_here <- conds_used[grepl(income_var_pattern, conds_used)]
        
        extract_num2 <- function(cond) {
          cond <- trimws(as.character(cond))
          if (grepl("^-?\\d+(\\.\\d+)?\\s*-\\s*-?\\d+(\\.\\d+)?$", cond)) {
            parts <- as.numeric(trimws(strsplit(cond, "-")[[1]]))
            return(max(parts, na.rm = TRUE))
          }
          if (grepl("^[<>]=?\\s*-?\\d+(\\.\\d+)?$", cond))
            return(as.numeric(gsub("[<>=\\s]", "", cond)))
          suppressWarnings(as.numeric(cond))
        }
        
        verdicts <- list()
        for (ic in income_conds_here) {
          vn <- resolve_varname(sub("^EUSILC_", "", ic))
          if (!(vn %in% names(m_yr))) next
          thr <- extract_num2(row[[ic]])
          if (is.na(thr)) next
          vals_v <- suppressWarnings(as.numeric(m_yr[[vn]]))
          vals_v <- vals_v[!is.na(vals_v)]
          if (length(vals_v) < 30) next
          p_raw <- 100 * mean(vals_v <= thr)
          p_x12 <- 100 * mean(vals_v <= thr * 12)
          verdicts[[ic]] <- list(thr = thr, p_raw = p_raw, p_x12 = p_x12,
                                 raw_ok = p_raw >= 5 & p_raw <= 95,
                                 x12_ok = p_x12 >= 5 & p_x12 <= 95)
        }
        
        # First pass: resolve clear cases (x12-only or raw-only plausible)
        clear_x12 <- character(0)
        for (ic in names(verdicts)) {
          v <- verdicts[[ic]]
          if (v$x12_ok && !v$raw_ok) {
            row[[ic]] <- as.character(v$thr * 12)
            clear_x12 <- c(clear_x12, ic)
            conds_dropped <- c(conds_dropped,
                               sprintf("%s: monthly->annual x12 correction applied",
                                       sub("^EUSILC_","",ic)))
          } else if (!v$raw_ok && !v$x12_ok) {
            conds_used <- setdiff(conds_used, ic)
            conds_dropped <- c(conds_dropped,
                               sprintf("%s=%s [dropped: neither raw nor x12 plausible -- likely unrelated extraction error]",
                                       sub("^EUSILC_","",ic), row[[ic]]))
          }
        }
        # Second pass: propagate x12 to ambiguous siblings sharing the
        # same raw threshold as an already-corrected clear_x12 variable
        for (ic in names(verdicts)) {
          if (ic %in% clear_x12) next
          v <- verdicts[[ic]]
          if (v$raw_ok && v$x12_ok) {  # ambiguous
            matched_sibling <- any(sapply(clear_x12, function(cx)
              abs(verdicts[[cx]]$thr - v$thr) < 1e-6))
            if (matched_sibling) {
              row[[ic]] <- as.character(v$thr * 12)
              conds_dropped <- c(conds_dropped,
                                 sprintf("%s: monthly->annual x12 correction applied (matched corrected sibling)",
                                         sub("^EUSILC_","",ic)))
            }
          }
        }
      }
      
      if (hy020_col %in% conds_used) {
        component_cols_here <- setdiff(
          conds_used[grepl("^EUSILC_(PY|HY)", conds_used)], hy020_col)
        extract_num <- function(cond) {
          cond <- trimws(as.character(cond))
          if (grepl("^-?\\d+(\\.\\d+)?\\s*-\\s*-?\\d+(\\.\\d+)?$", cond)) {
            parts <- as.numeric(trimws(strsplit(cond, "-")[[1]]))
            return(max(parts, na.rm = TRUE))
          }
          if (grepl("^[<>]=?\\s*-?\\d+(\\.\\d+)?$", cond))
            return(as.numeric(gsub("[<>=\\s]", "", cond)))
          suppressWarnings(as.numeric(cond))
        }
        hy020_val <- extract_num(row[[hy020_col]])
        for (cc in component_cols_here) {
          comp_val <- extract_num(row[[cc]])
          if (!is.na(hy020_val) && !is.na(comp_val) &&
              abs(hy020_val - comp_val) < 1e-6) {
            conds_used <- setdiff(conds_used, hy020_col)
            break  # HY020 dropped once; no need to check further components
          }
        }
      }
      eligible <- rep(TRUE, nrow(m_yr))
      any_unparseable <- FALSE
      any_var_missing <- FALSE
      conds_applied <- character(0)
      
      for (col in conds_used) {
        varname <- resolve_varname(sub("^EUSILC_", "", col))
        if (!(varname %in% names(m_yr))) {
          any_var_missing <- TRUE
          conds_dropped <- c(conds_dropped,
                             sprintf("%s=%s [var not in data]", varname, row[[col]]))
          next
        }
        # Distinguish "variable column exists but is entirely NA for this
        # specific year" (a period-specific EU-SILC variable, e.g. PL031
        # only collected 2011-2020) from genuine unparseable condition text.
        if (all(is.na(m_yr[[varname]]))) {
          any_var_missing <- TRUE
          conds_dropped <- c(conds_dropped,
                             sprintf("%s=%s [variable has no data this year -- likely period-specific]",
                                     varname, row[[col]]))
          next
        }
        cond_result <- apply_condition(m_yr[[varname]], row[[col]], varname)
        if (all(is.na(cond_result))) {
          any_unparseable <- TRUE
          conds_dropped <- c(conds_dropped,
                             sprintf("%s=%s [text unparseable]", varname, row[[col]]))
          next
        }
        eligible <- eligible & ifelse(is.na(cond_result), FALSE, cond_result)
        conds_applied <- c(conds_applied, sprintf("%s=%s", varname, row[[col]]))
      }
      
      pct_eligible <- 100 * mean(eligible, na.rm = TRUE)
      status <- if (length(conds_applied) == 0 && (any_unparseable || any_var_missing))
        "UNUSABLE (no conditions could be applied)"
      else if (any_var_missing && any_unparseable)
        "PARTIAL (some vars missing + some text unparseable)"
      else if (any_var_missing)
        "PARTIAL (some targeting vars not in merged data)"
      else if (any_unparseable)
        "PARTIAL (some condition text unparseable)"
      else if (length(conds_applied) == 0)
        "NO CONDITIONS APPLIED"
      else "OK -- all conditions applied"
      
      results[[length(results)+1]] <- data.frame(
        country = cty, year = yr,
        measure = substr(row$Measure, 1, 50),
        conditions = paste(conds_applied, collapse=" & "),
        conditions_dropped = paste(conds_dropped, collapse=" & "),
        status = status,
        eligible_pct = round(pct_eligible, 1),
        stringsAsFactors = FALSE
      )
    }
    
    rm(m, m_yr); gc(verbose = FALSE)
    tee(sprintf("--- Done with %s, memory freed ---", cty))
  }
  
  results_df <- do.call(rbind, results)
  tee("\nEligibility checks:")
  for (i in seq_len(nrow(results_df))) {
    r <- results_df[i, ]
    tee(sprintf("  [%s %s] %s", r$country, r$year, r$measure))
    tee(sprintf("    Applied:  %s", if (nzchar(r$conditions)) r$conditions else "(none)"))
    if (nzchar(r$conditions_dropped))
      tee(sprintf("    Dropped:  %s", r$conditions_dropped))
    tee(sprintf("    Status: %s | Eligible: %s%%", r$status,
                ifelse(is.na(r$eligible_pct), "NA", r$eligible_pct)))
    if (!is.na(r$eligible_pct) && (r$eligible_pct == 0 || r$eligible_pct == 100) &&
        length(strsplit(r$conditions, " & ")[[1]]) > 1) {
      tee("    ** FLAG: 0% or 100% with multiple conditions applied -- verify **")
    }
  }
  
  write.csv(results_df, file.path(output_dir, "eligibility_sample_check.csv"),
            row.names = FALSE)
  
  tee("\n=============================================================")
  tee("DIAGNOSTICS COMPLETE")
  tee(sprintf("Log saved: %s", log_path))
  tee("=============================================================")
  close(log_con)
  
  invisible(list(
    missing_vars = missing_vars,
    parseability = parse_df,
    scope = fd_scope,
    eligibility_sample = results_df
  ))
}