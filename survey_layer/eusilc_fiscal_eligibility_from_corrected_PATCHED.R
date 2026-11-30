eusilc_fiscal_eligibility_from_corrected <- function(cfg,
                                                     corrected_dataset_path,
                                                     countries = NULL,
                                                     output_dir = NULL) {
  # EUSILC_FISCAL_ELIGIBILITY_FROM_CORRECTED
  # Computes eligibility share for every targeted, in-scope measure using
  # the FINALIZED corrected fiscal dataset (Fiscal_Dataset_CORRECTED_FINAL.xlsx,
  # sheet "Data_Corrected"), which already has every correction baked in:
  # automated (Checks B/D/G/H) AND manual (employment-status bucket
  # resolution, material deprivation substitutions, statutory threshold
  # sourcing). This does NOT re-run the correction logic -- it reads the
  # <var>_corrected columns directly as the final targeting conditions.
  #
  # Structurally identical to eusilc_fiscal_eligibility_full() otherwise:
  # register-prefix resolution, NA-as-zero for income components, one
  # country's merged file loaded at a time for memory safety.
  #
  # Example:
  #   eusilc_fiscal_eligibility_from_corrected(cfg,
  #     "path/to/Fiscal_Dataset_CORRECTED_FINAL.xlsx", cfg$countries)
  
  if (!requireNamespace("readxl", quietly = TRUE))
    stop("Install readxl: install.packages('readxl')")
  
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  timestamp <- format(Sys.time(), "%Y%m%d_%H%M%S")
  log_path <- file.path(output_dir, sprintf("eligibility_from_corrected_%s.txt", timestamp))
  log_con <- file(log_path, open = "wt")
  tee <- function(...) { msg <- paste0(...); message(msg); writeLines(msg, log_con) }
  
  tee("=============================================================")
  tee("ELIGIBILITY COMPUTATION FROM FINALIZED CORRECTED DATASET")
  tee(sprintf("Run at: %s", format(Sys.time())))
  tee("=============================================================")
  
  message("Loading corrected fiscal dataset...")
  fd <- readxl::read_excel(corrected_dataset_path, sheet = "Data_Corrected", guess_max = 1e6)
  fd <- as.data.frame(fd)
  
  # Identify all *_corrected columns and map back to EUSILC_<var> naming
  # for internal use (mirrors the raw dataset's original column convention)
  corrected_cols <- grep("_corrected$", names(fd), value = TRUE)
  var_names <- sub("_corrected$", "", corrected_cols)
  eusilc_cols <- paste0("EUSILC_", var_names)
  for (i in seq_along(corrected_cols)) {
    v <- trimws(as.character(fd[[corrected_cols[i]]]))
    v[v %in% c("NA","N/A","na","","NaN","None")] <- NA
    fd[[eusilc_cols[i]]] <- v
  }
  
  fd_scope <- fd[!is.na(fd$country) & fd$country %in% countries &
                   fd$Year >= 2004 & fd$Year <= 2024 &
                   fd$target_population_found == TRUE, ]
  
  filled_counts <- sapply(eusilc_cols, function(c) sum(!is.na(fd_scope[[c]])))
  used_cols <- eusilc_cols[filled_counts > 0]
  tee(sprintf("Total in-scope targeted measures: %d", nrow(fd_scope)))
  tee(sprintf("Targeting variables with at least one filled value: %d", length(used_cols)))
  
  # ---- Register-prefix equivalence (year-INVARIANT, D/H/R/P register aliases) ----
  register_equiv <- c(
    DB010 = "RB010", DB020 = "RB020", DB030 = "RB040",
    HB010 = "RB010", HB020 = "RB020", HB030 = "RB040",
    PB020 = "RB020"
  )
  
  # ---- Activity-status remap tables (verified against ES merged microdata) ----
  # Availability confirmed: PL030 populated 2004-2009; PL031 populated
  # 2009-2020; RB211/PL040A populated 2021+. PL030 uses the OLD codebook
  # (code 7 = military ~0% post-2001 in ES; 5 = retired). So:
  #   2004-2008 -> PL030 with value remap below
  #   2009-2020 -> PL031 directly (no bridge)
  #   2021+     -> RB211 (inactive statuses) / PL040A (in-work split)
  .PL031_TO_RB211 <- c("1"="1","2"="1","3"="1","4"="1","5"="2","6"="5",
                       "7"="3","8"="4","9"="7","10"="6","11"="8")
  .PL031_TO_PL030 <- c("1"="1","2"="2","3"="1","4"="2","5"="3","6"="4",
                       "7"="5","8"="6","9"="7","10"="8","11"="9")
  .PL031_TO_PL040A_INWORK <- function(codes) {
    out <- character(0)
    if (any(codes %in% c("1","2"))) out <- c(out, "3")          # employee
    if (any(codes %in% c("3","4"))) out <- c(out, "1","2","4")  # self-emp/family
    unique(out)
  }
## --- harmonised activity status (layer-4 repair) ---
  .harm_pl031 <- function(m_yr, code_map) {
    num <- function(x) suppressWarnings(as.integer(as.character(x)))
    if (code_map == "activity_pre2009") {
      if (!("PL030" %in% names(m_yr))) return(NULL)
      a <- num(m_yr[["PL030"]]); a[!(a %in% 1:9)] <- NA
      out <- c(1L, 2L, 5L, 6L, 7L, 8L, 9L, 10L, 11L)[a]
      if ("PL040" %in% names(m_yr)) {
        se <- num(m_yr[["PL040"]]) %in% c(1L, 2L, 4L)
        k <- !is.na(a) & a %in% 1:2 & se
        out[k] <- out[k] + 2L
      }
      return(out)
    }
    sv <- intersect(c("PL032", "RB211"), names(m_yr))
    sv <- sv[vapply(sv, function(x) !all(is.na(m_yr[[x]])), logical(1))][1]
    if (is.na(sv)) return(NULL)
    a <- num(m_yr[[sv]]); a[!(a %in% 1:8)] <- NA
    out <- c(NA, 5L, 7L, 8L, 6L, 10L, 9L, 11L)[a]
    emp <- !is.na(a) & a == 1L
    se <- if ("PL040A" %in% names(m_yr)) num(m_yr[["PL040A"]]) %in% c(1L, 2L, 4L) else rep(FALSE, nrow(m_yr))
    pt <- if ("PL145" %in% names(m_yr)) num(m_yr[["PL145"]]) %in% 2L else rep(FALSE, nrow(m_yr))
    out[emp] <- ifelse(se[emp], ifelse(pt[emp], 4L, 3L), ifelse(pt[emp], 2L, 1L))
    out
  }

  # ---- Year-VARIANT variable bridge ----
  # Some EU-SILC variables changed name/coding across the 2004-2024 window
  # due to periodic questionnaire redesigns. Rather than treating a
  # condition as "not applicable before/after year X", we bridge to the
  # correct variable for that specific measure's year wherever the same
  # underlying concept exists under a different name.
  #
  # PL031 family (employment status detail):
  #   2004-2010: PL030 (SAME codes as PL031: 1=Employee FT, 2=Employee PT,
  #              3=Self-employed FT, 4=Self-employed PT, 5=Unemployed,
  #              6=Student, 7=Retired, 8=Unable to work) -- direct rename,
  #              high confidence.
  #   2011-2020: PL031 (as coded above) -- no bridge needed.
  #   2021+:     PL040A -- DIFFERENT coding scheme (ILO status-in-employment
  #              redesign). Code translation below is a BEST-EFFORT mapping
  #              and should be verified against the official PL040A codebook
  #              before being trusted at the same confidence level as the
  #              PL030/PL031 direction.
  #
  # RB081 (age in completed years): NOT genuinely period-limited -- RB080
  # (year of birth) exists in every year. Rather than bridging to a
  # different variable, age is derived arithmetically from RB080 whenever
  # an RB081 condition is encountered, for every year.
  bridge_varname <- function(varname, ref_year) {
    yr <- suppressWarnings(as.integer(ref_year))
    ## wave concordance (layer-4 repair)
    if (!is.na(yr) && yr <= 2020) {
      if (varname == "RB211")  return(list(var = "PL031", code_map = "rb211_pre2021"))
      if (varname == "PL111A") return(list(var = if (yr <= 2008) "PL110" else "PL111", code_map = "nace_pre2021"))
      if (varname == "PL141")  return(list(var = "PL140", code_map = "pl141_pre2021"))
      if (varname == "PE021")  return(list(var = "PE020", code_map = if (yr <= 2013) "isced97" else NULL))
      if (varname == "PL040A") return(list(var = "PL040", code_map = NULL))
    }
    if (!is.na(yr) && yr >= 2021 && varname == "PL141") return(list(var = "PL141", code_map = "pl141_2021"))
    if (!is.na(yr) && yr >= 2021 && varname == "PL111A") return(list(var = "PL111A", code_map = "nace_pre2021"))
    if (!is.na(yr) && yr <= 2009 && varname == "HH021") return(list(var = "HH020", code_map = "hh020"))
    if (!is.na(yr) && yr <= 2007 && varname %in% c("HS011", "HS021", "HS031")) return(list(var = sub("1$", "0", varname), code_map = "hs0x0"))
    if (varname == "PL031") {
      if (!is.na(yr) && yr <= 2008) return(list(var = "PL030", code_map = "activity_pre2009"))
      if (!is.na(yr) && yr >= 2021) return(list(var = "RB211", code_map = "activity_2021"))
      return(list(var = "PL031", code_map = NULL))   # 2009-2020: direct
    }
    if (varname == "RB081") {
      return(list(var = "RB080", code_map = "age_from_birthyear"))
    }
    if (varname == "HY050G") {
      return(list(var = "HY050G", code_map = "hy050g_to_hb110_2021"))
    }
    list(var = varname, code_map = NULL)
  }
  
  # (PL040A in-work translation now handled by .PL031_TO_PL040A_INWORK above)
  
  # Applies age-from-birthyear or PL040A code translation as needed, given
  # the target dataframe (m_yr), the resolved variable, the original
  # condition string, and the bridge metadata. Returns a data.frame with
  # $values (vector aligned to m_yr rows) and $cond (possibly-translated
  # condition string) ready for apply_condition().
  resolve_bridged_values_and_cond <- function(m_yr, bridge, cond) {
    if (is.null(bridge$code_map)) {
      return(list(values = if (bridge$var %in% names(m_yr)) m_yr[[bridge$var]] else NULL,
                  cond = cond))
    }
    if (bridge$code_map == "age_from_birthyear") {
      if (!("RB080" %in% names(m_yr)) || !("RB010" %in% names(m_yr)))
        return(list(values = NULL, cond = cond))
      age <- suppressWarnings(as.integer(m_yr[["RB010"]])) -
             suppressWarnings(as.integer(m_yr[["RB080"]]))
      return(list(values = as.character(age), cond = cond))
    }
    # wave concordance (layer-4 repair): earlier / later names of the same variable
    if (bridge$code_map %in% c("rb211_pre2021", "nace_pre2021", "pl141_pre2021", "pl141_2021", "isced97", "hh020", "hs0x0")) {
      yr <- suppressWarnings(as.integer(m_yr[["RB010"]][1]))
      codes <- trimws(strsplit(gsub("[|]", ",", cond), ",")[[1]]); codes <- codes[codes != ""]
      rc <- function(map) { x <- unique(unlist(strsplit(unname(map[codes]), ","))); x <- x[!is.na(x)]
                            if (length(x)) paste(x, collapse = ",") else cond }
      if (bridge$code_map == "rb211_pre2021") {
        vals <- if (!is.na(yr) && yr <= 2008) .harm_pl031(m_yr, "activity_pre2009") else if ("PL031" %in% names(m_yr)) m_yr[["PL031"]] else NULL
        return(list(values = vals, cond = rc(c("1"="1,2,3,4", "2"="5", "3"="7", "4"="8", "5"="6", "6"="10", "7"="9", "8"="11"))))
      }
      if (!(bridge$var %in% names(m_yr))) return(list(values = NULL, cond = cond))
      if (bridge$code_map == "nace_pre2021") {
        want <- toupper(codes)
        if (!is.na(yr) && yr <= 2008)
          want <- unique(unlist(strsplit(ifelse(want %in% LETTERS[1:21], c(A = "A,B", B = "C", C = "D", D = "E", E = "E,O", F = "F", G = "G", H = "I", I = "H", J = "I,K,O", K = "J", L = "K", M = "K", N = "K", O = "L", P = "M", Q = "N", R = "O", S = "O", T = "P", U = "Q")[want], want), ",")))
        v <- toupper(gsub("\\s", "", as.character(m_yr[[bridge$var]])))
        vals <- vapply(v, function(z) {
          if (is.na(z) || z == "") return(NA_character_)
          l <- unlist(lapply(strsplit(z, "[+,/]")[[1]], function(q) {       # "a+b", "l-n" (layer-4 repair)
            g <- regmatches(q, regexec("^([A-U])-([A-U])$", q))[[1]]
            if (length(g) == 3) LETTERS[match(g[2], LETTERS):match(g[3], LETTERS)] else q }))
          h <- l[l %in% want]; if (length(h)) h[1] else l[1]
        }, character(1), USE.NAMES = FALSE)
        return(list(values = vals, cond = paste(want, collapse = ",")))
      }
      map <- switch(bridge$code_map,
        pl141_pre2021 = c("1"="1", "2"="2", "11"="2", "12"="2", "21"="1", "22"="1"),
        pl141_2021    = c("1"="21,22", "2"="11,12", "11"="11", "12"="12", "21"="21", "22"="22"),
        isced97       = c("0"="0", "00"="0", "10"="1", "20"="2", "30"="3", "34"="3", "35"="3", "40"="4", "44"="4", "45"="4", "50"="5", "60"="5", "70"="5", "80"="6"),
        hh020         = c("1"="1", "2"="1", "3"="2", "4"="3", "5"="4"),
        hs0x0         = c("1"="1", "2"="1", "3"="2"))
      return(list(values = m_yr[[bridge$var]], cond = rc(map)))
    }
    # activity status before 2009 and from 2021: harmonised PL031 (layer-4 repair)
    if (bridge$code_map %in% c("activity_pre2009", "activity_2021")) {
      return(list(values = .harm_pl031(m_yr, bridge$code_map), cond = cond))
    }
    # 2021+ activity status: PL031 -> RB211 (or PL040A for pure in-work split)
    if (bridge$code_map == "activity_2021") {
      codes <- trimws(strsplit(gsub("[|]", ",", cond), ",")[[1]])
      codes <- codes[codes != ""]
      in_work  <- codes[codes %in% c("1","2","3","4")]
      not_work <- codes[codes %in% c("5","6","7","8","9","10","11")]
      if (length(not_work) == 0 && length(in_work) > 0 && "PL040A" %in% names(m_yr)) {
        new_codes <- .PL031_TO_PL040A_INWORK(in_work)
        return(list(values = m_yr[["PL040A"]], cond = paste(new_codes, collapse = ",")))
      }
      if ("RB211" %in% names(m_yr)) {
        new_codes <- unique(unname(.PL031_TO_RB211[codes]))
        new_codes <- new_codes[!is.na(new_codes)]
        return(list(values = m_yr[["RB211"]], cond = paste(new_codes, collapse = ",")))
      }
      return(list(values = NULL, cond = cond))
    }
    # 2004-2008 activity status: PL031 -> PL030 (OLD codebook) with value remap
    if (bridge$code_map == "activity_pre2009") {
      if (!("PL030" %in% names(m_yr))) return(list(values = NULL, cond = cond))
      codes <- trimws(strsplit(gsub("[|]", ",", cond), ",")[[1]])
      codes <- codes[codes != ""]
      new_codes <- unique(unname(.PL031_TO_PL030[codes]))
      new_codes <- new_codes[!is.na(new_codes)]
      if (length(new_codes) == 0) return(list(values = m_yr[["PL030"]], cond = cond))
      return(list(values = m_yr[["PL030"]], cond = paste(new_codes, collapse = ",")))
    }
    # HY050G family-benefit proxy -> HB110 direct (2021+), direction CORRECTED
    if (bridge$code_map == "hy050g_to_hb110_2021") {
      yr <- suppressWarnings(as.integer(m_yr[["RB010"]][1]))
      if (!is.na(yr) && yr >= 2021 && "HB110" %in% names(m_yr) &&
          !all(is.na(m_yr[["HB110"]]))) {
        has_children <- grepl(">", cond) || trimws(cond) == ">0"
        new_cond <- if (has_children) "2,5" else "1,3,4,6"   # official HB110 codes (layer-4 repair)
        return(list(values = m_yr[["HB110"]], cond = new_cond))
      }
      return(list(values = if ("HY050G" %in% names(m_yr)) m_yr[["HY050G"]] else NULL,
                  cond = cond))
    }
    list(values = if (bridge$var %in% names(m_yr)) m_yr[[bridge$var]] else NULL, cond = cond)
  }

  resolve_varname <- function(v) {
    if (v %in% names(register_equiv)) unname(register_equiv[v]) else v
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
    # Personal cross-sectional weight for population-representative shares.
    weight_col <- intersect(c("RB050","PB040","RB050a"), names(m))[1]
    if (is.na(weight_col)) {
      tee(sprintf("  WARNING: no personal weight (RB050/PB040) found for %s -- using UNWEIGHTED shares.", cty))
    } else {
      tee(sprintf("  Using survey weight: %s", weight_col))
    }
    m_by_year <- split(m, m$RB010)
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
          conditions = "", status = "NO DATA FOR YEAR", eligible_pct = NA,
          stringsAsFactors = FALSE)
        next
      }
      
      conds_used <- used_cols[!is.na(row[used_cols])]
      eligible <- rep(TRUE, nrow(m_yr))
      any_unparseable <- FALSE
      any_var_missing <- FALSE
      conds_applied <- character(0)
      
      for (col in conds_used) {
        raw_varname <- resolve_varname(sub("^EUSILC_", "", col))
        bridge <- bridge_varname(raw_varname, row$Year)
        resolved <- resolve_bridged_values_and_cond(m_yr, bridge, row[[col]])
        
        if (is.null(resolved$values)) { any_var_missing <- TRUE; next }
        if (all(is.na(resolved$values))) { any_var_missing <- TRUE; next }
        cond_result <- apply_condition(resolved$values, resolved$cond, bridge$var)
        if (all(is.na(cond_result))) { any_unparseable <- TRUE; next }
        eligible <- eligible & ifelse(is.na(cond_result), FALSE, cond_result)
        conds_applied <- c(conds_applied,
                           sprintf("%s=%s%s", bridge$var, resolved$cond,
                                   if (bridge$var != raw_varname)
                                     sprintf(" [bridged from %s]", raw_varname) else ""))
      }
      
      if (!is.na(weight_col) && weight_col %in% names(m_yr)) {
        w <- suppressWarnings(as.numeric(m_yr[[weight_col]]))
        ok <- !is.na(w) & w > 0
        pct_eligible <- if (sum(w[ok]) > 0)
          100 * sum(w[eligible & ok]) / sum(w[ok]) else NA_real_
      } else {
        pct_eligible <- 100 * mean(eligible, na.rm = TRUE)   # fallback: unweighted
      }
      status <- if (length(conds_applied)==0 && (any_unparseable||any_var_missing)) "UNUSABLE"
      else if (any_var_missing || any_unparseable) "PARTIAL"
      else if (length(conds_applied)==0) "NO CONDITIONS"
      else "OK"
      
      results[[i]] <- data.frame(
        row_id = row$row_id, country = cty, year = yr,
        measure = substr(row$Measure, 1, 80),
        conditions = paste(conds_applied, collapse=" & "),
        status = status, eligible_pct = round(pct_eligible, 2),
        stringsAsFactors = FALSE
      )
    }
    
    results_df <- do.call(rbind, results)
    out_path <- file.path(output_dir, sprintf("eligibility_corrected_%s.csv", cty))
    write.csv(results_df, out_path, row.names = FALSE)
    tee(sprintf("  Saved: %s (%d rows)", out_path, nrow(results_df)))
    tee(sprintf("  Status breakdown: %s",
                paste(sprintf("%s=%d", names(table(results_df$status)),
                              as.integer(table(results_df$status))), collapse=" | ")))
    
    rm(m_by_year, results, results_df); gc(verbose = FALSE)
  }
  
  tee("\n=============================================================")
  tee("ELIGIBILITY (FROM CORRECTED DATASET) RUN COMPLETE")
  tee(sprintf("Log saved: %s", log_path))
  tee("=============================================================")
  close(log_con)
  invisible(NULL)
}