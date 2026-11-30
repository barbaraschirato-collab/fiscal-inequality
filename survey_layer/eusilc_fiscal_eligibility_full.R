eusilc_fiscal_eligibility_full <- function(cfg,
                                           fiscal_dataset_path,
                                           countries = NULL,
                                           output_dir = NULL) {
  # EUSILC_FISCAL_ELIGIBILITY_FULL
  # Computes eligibility share for EVERY targeted, in-scope measure in the
  # fiscal dataset (not a sample) -- this is the production run that feeds
  # the s_im shift-share eligibility construction.
  #
  # Incorporates every correction validated during the diagnostic process:
  #   - literal "NA" string -> genuine NA
  #   - register-prefix equivalence (DB020->RB020 etc.)
  #   - HY020-vs-component de-duplication (drop HY020 when it duplicates
  #     a component variable's threshold)
  #   - firm-level HY020 drop (no household substitute for business measures)
  #   - weekly-unit annualisation (x52)
  #   - monthly-unit annualisation (x12), including propagation to
  #     zero-inflated sibling components
  #   - NA-as-zero for income component threshold conditions
  #
  # Processes ONE COUNTRY AT A TIME (loads merged file once, splits by
  # year internally, frees memory before the next country) to stay within
  # memory limits established during development.
  #
  # Output: one row per (measure, country, year) with eligible_pct, status,
  # and the exact conditions applied/dropped -- saved incrementally per
  # country so a crash partway through does not lose completed countries.
  #
  # Example:
  #   result <- eusilc_fiscal_eligibility_full(cfg, fiscal_dataset_path,
  #                                            cfg$countries)
  
  if (!requireNamespace("readxl", quietly = TRUE))
    stop("Install readxl: install.packages('readxl')")
  
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  country_map <- c(ITA="IT", FRA="FR", ESP="ES", DEU="DE", IRL="IE", PRT="PT")
  
  timestamp <- format(Sys.time(), "%Y%m%d_%H%M%S")
  log_path <- file.path(output_dir, sprintf("eligibility_full_run_%s.txt", timestamp))
  log_con <- file(log_path, open = "wt")
  tee <- function(...) { msg <- paste0(...); message(msg); writeLines(msg, log_con) }
  
  tee("=============================================================")
  tee("FULL-SCALE ELIGIBILITY COMPUTATION")
  tee(sprintf("Run at: %s", format(Sys.time())))
  tee("=============================================================")
  
  # ---- Load and clean fiscal dataset ----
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
                   fd$Year >= 2004 & fd$Year <= 2024 &
                   fd$target_population_found == TRUE, ]
  
  filled_counts <- sapply(eusilc_cols, function(c) sum(!is.na(fd_scope[[c]])))
  used_cols <- eusilc_cols[filled_counts > 0]
  
  tee(sprintf("Total in-scope targeted measures to process: %d", nrow(fd_scope)))
  
  # ---- Register-prefix equivalence ----
  register_equiv <- c(
    DB010 = "RB010", DB020 = "RB020", DB030 = "RB040",
    HB010 = "RB010", HB020 = "RB020", HB030 = "RB040",
    PB020 = "RB020"
  )
  resolve_varname <- function(v) {
    if (v %in% names(register_equiv)) unname(register_equiv[v]) else v
  }
  
  firm_keywords <- paste(c(
    "\\bIS\\b", "corporat", "\\bCA\\b", "chiffre d'affaires", "turnover",
    "VAT (cash accounting|threshold|registration)",
    "IVA (soglia|regime)", "entrepreneur relief", "company", "companies",
    "\\bfirm\\b", "\\bIFA\\b", "film relief", "business(es)?",
    "small compan", "\\bSME\\b", "corporation tax", "cash accounting"
  ), collapse = "|")
  weekly_pattern  <- "per week|/week|weekly|€\\d+/week"
  monthly_pattern <- "per month|/month|monthly|€\\d+/month|EUR\\s?\\d+/month"
  
  # Status-variable boilerplate (Check G, confirmed via manual review):
  # employment/occupation-status categorical variables (PL031, RB211,
  # PL111A, PL040A) frequently misapplied to measures actually targeted
  # at businesses/entities/disaster-relief geography rather than by an
  # individual's employment status. Spot-check of 20 random flagged rows
  # confirmed the pattern generalises correctly (e.g. "Businesses and
  # self-employed operators... Covid-19 closure restrictions" tagged
  # PL031=3; "Employers with permanent employees" tagged RB211=1).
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
  
  extract_num <- function(cond) {
    cond <- trimws(as.character(cond))
    if (is.na(cond)) return(NA)
    if (grepl("^-?\\d+(\\.\\d+)?\\s*-\\s*-?\\d+(\\.\\d+)?$", cond)) {
      parts <- as.numeric(trimws(strsplit(cond, "-")[[1]]))
      return(max(parts, na.rm = TRUE))
    }
    if (grepl("^[<>]=?\\s*-?\\d+(\\.\\d+)?$", cond))
      return(as.numeric(gsub("[<>=\\s]", "", cond)))
    suppressWarnings(as.numeric(cond))
  }
  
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
  
  # ---- Process ONE COUNTRY AT A TIME ----
  for (cty in countries) {
    cty_rows <- fd_scope[fd_scope$country == cty, ]
    if (nrow(cty_rows) == 0) next
    
    mpath <- file.path(cfg$output_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cty))
    if (!file.exists(mpath)) {
      tee(sprintf("Merged file not found for %s -- skipping.", cty))
      next
    }
    tee(sprintf("\n--- %s: processing %d measures ---", cty, nrow(cty_rows)))
    m <- readRDS(mpath)
    m_by_year <- split(m, m$RB010)  # split once, reuse across all rows this country
    rm(m); gc(verbose = FALSE)
    
    results <- vector("list", nrow(cty_rows))
    
    for (i in seq_len(nrow(cty_rows))) {
      row <- cty_rows[i, ]
      yr <- as.character(row$Year)
      m_yr <- m_by_year[[yr]]
      
      if (is.null(m_yr) || nrow(m_yr) == 0) {
        results[[i]] <- data.frame(
          row_id = row$row_id, country = cty, year = yr,
          measure = substr(row$Measure, 1, 80),
          conditions = "", conditions_dropped = "",
          status = "NO DATA FOR YEAR", eligible_pct = NA,
          stringsAsFactors = FALSE)
        next
      }
      
      conds_used <- used_cols[!is.na(row[used_cols])]
      conds_dropped <- character(0)
      hy020_col <- "EUSILC_HY020"
      
      # --- firm-level / weekly ---
      if (hy020_col %in% conds_used) {
        if (grepl(firm_keywords, row$Measure, ignore.case = TRUE)) {
          conds_used <- setdiff(conds_used, hy020_col)
          conds_dropped <- c(conds_dropped, "HY020 [dropped: firm-level]")
        } else if (grepl(weekly_pattern, row$Measure, ignore.case = TRUE)) {
          cond_str <- trimws(as.character(row[[hy020_col]]))
          annualised <- NULL
          if (grepl("^<=\\s*-?\\d+(\\.\\d+)?$", cond_str)) {
            val <- as.numeric(sub("<=\\s*", "", cond_str)); annualised <- sprintf("<=%.2f", val*52)
          } else if (grepl("^>=\\s*-?\\d+(\\.\\d+)?$", cond_str)) {
            val <- as.numeric(sub(">=\\s*", "", cond_str)); annualised <- sprintf(">=%.2f", val*52)
          } else if (grepl("^-?\\d+(\\.\\d+)?$", cond_str)) {
            annualised <- as.character(as.numeric(cond_str)*52)
          }
          if (!is.null(annualised)) {
            row[[hy020_col]] <- annualised
            conds_dropped <- c(conds_dropped, sprintf("HY020: x52 -> %s", annualised))
          }
        }
      }
      
      # --- H: code-vs-concept correction (high-confidence categories only) ---
      # Confirmed via manual review: PL031/RB211 sometimes uses the RIGHT
      # variable but the WRONG numeric code relative to what the target
      # text describes (e.g. PL031=6 [Student] on a measure explicitly
      # targeting retirees, correct code=7). Restricted to the four
      # categories manually validated as reliable (retired, self_employed,
      # unable_to_work, student) -- "unemployed" and "employee" categories
      # showed false positives (e.g. "unemployment insurance" describing
      # currently-employed workers, "no employees" as a self-employed
      # business descriptor) and are deliberately excluded from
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
        
        # Guard: some cells contain meta-commentary from the extraction
        # process itself ("Not specified in provided dictionary excerpt",
        # "Not defined...") or an explicit statement of NO restriction
        # ("Not restricted - all employment statuses included") rather
        # than a genuine (even if miscoded) targeting value. Forcing a
        # specific codebook number onto these would fabricate false
        # precision or, worse, invert an explicitly-unrestricted condition
        # into a restrictive one. Drop rather than correct.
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
      
      # --- status-variable boilerplate (PL031/RB211/PL111A/PL040A) ---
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
      
      
      # --- monthly correction ---
      if (grepl(monthly_pattern, row$Measure, ignore.case = TRUE)) {
        income_conds_here <- conds_used[grepl("^EUSILC_(PY|HY)", conds_used)]
        verdicts <- list()
        for (ic in income_conds_here) {
          vn <- resolve_varname(sub("^EUSILC_", "", ic))
          if (!(vn %in% names(m_yr))) next
          thr <- extract_num(row[[ic]])
          if (is.na(thr)) next
          vals_v <- suppressWarnings(as.numeric(m_yr[[vn]]))
          vals_v <- vals_v[!is.na(vals_v)]
          if (length(vals_v) < 30) next
          p_raw <- 100*mean(vals_v <= thr); p_x12 <- 100*mean(vals_v <= thr*12)
          verdicts[[ic]] <- list(thr=thr, raw_ok = p_raw>=5 & p_raw<=95,
                                 x12_ok = p_x12>=5 & p_x12<=95)
        }
        clear_x12 <- character(0)
        for (ic in names(verdicts)) {
          v <- verdicts[[ic]]
          if (v$x12_ok && !v$raw_ok) {
            row[[ic]] <- as.character(v$thr*12); clear_x12 <- c(clear_x12, ic)
            conds_dropped <- c(conds_dropped, sprintf("%s: x12", sub("^EUSILC_","",ic)))
          } else if (!v$raw_ok && !v$x12_ok) {
            conds_used <- setdiff(conds_used, ic)
            conds_dropped <- c(conds_dropped, sprintf("%s [dropped: implausible]", sub("^EUSILC_","",ic)))
          }
        }
        for (ic in names(verdicts)) {
          if (ic %in% clear_x12) next
          v <- verdicts[[ic]]
          if (v$raw_ok && v$x12_ok) {
            if (any(sapply(clear_x12, function(cx) abs(verdicts[[cx]]$thr - v$thr) < 1e-6))) {
              row[[ic]] <- as.character(v$thr*12)
              conds_dropped <- c(conds_dropped, sprintf("%s: x12 (sibling match)", sub("^EUSILC_","",ic)))
            }
          }
        }
      }
      
      # --- de-duplication ---
      if (hy020_col %in% conds_used) {
        component_cols_here <- setdiff(conds_used[grepl("^EUSILC_(PY|HY)", conds_used)], hy020_col)
        hy020_val <- extract_num(row[[hy020_col]])
        for (cc in component_cols_here) {
          comp_val <- extract_num(row[[cc]])
          if (!is.na(hy020_val) && !is.na(comp_val) && abs(hy020_val-comp_val) < 1e-6) {
            conds_used <- setdiff(conds_used, hy020_col)
            break
          }
        }
      }
      
      eligible <- rep(TRUE, nrow(m_yr))
      any_unparseable <- FALSE
      any_var_missing <- FALSE
      conds_applied <- character(0)
      
      for (col in conds_used) {
        varname <- resolve_varname(sub("^EUSILC_", "", col))
        if (!(varname %in% names(m_yr))) { any_var_missing <- TRUE; next }
        if (all(is.na(m_yr[[varname]]))) { any_var_missing <- TRUE; next }
        cond_result <- apply_condition(m_yr[[varname]], row[[col]], varname)
        if (all(is.na(cond_result))) { any_unparseable <- TRUE; next }
        eligible <- eligible & ifelse(is.na(cond_result), FALSE, cond_result)
        conds_applied <- c(conds_applied, sprintf("%s=%s", varname, row[[col]]))
      }
      
      pct_eligible <- 100 * mean(eligible, na.rm = TRUE)
      status <- if (length(conds_applied)==0 && (any_unparseable||any_var_missing))
        "UNUSABLE"
      else if (any_var_missing && any_unparseable) "PARTIAL"
      else if (any_var_missing) "PARTIAL"
      else if (any_unparseable) "PARTIAL"
      else if (length(conds_applied)==0) "NO CONDITIONS"
      else "OK"
      
      results[[i]] <- data.frame(
        row_id = row$row_id, country = cty, year = yr,
        measure = substr(row$Measure, 1, 80),
        conditions = paste(conds_applied, collapse=" & "),
        conditions_dropped = paste(conds_dropped, collapse=" & "),
        status = status, eligible_pct = round(pct_eligible, 2),
        stringsAsFactors = FALSE
      )
    }
    
    results_df <- do.call(rbind, results)
    out_path <- file.path(output_dir, sprintf("eligibility_full_%s.csv", cty))
    write.csv(results_df, out_path, row.names = FALSE)
    tee(sprintf("  Saved: %s (%d rows)", out_path, nrow(results_df)))
    tee(sprintf("  Status breakdown: %s",
                paste(sprintf("%s=%d", names(table(results_df$status)),
                              as.integer(table(results_df$status))), collapse=" | ")))
    
    rm(m_by_year, results, results_df); gc(verbose = FALSE)
  }
  
  tee("\n=============================================================")
  tee("FULL ELIGIBILITY RUN COMPLETE")
  tee(sprintf("Log saved: %s", log_path))
  tee("=============================================================")
  close(log_con)
  invisible(NULL)
}