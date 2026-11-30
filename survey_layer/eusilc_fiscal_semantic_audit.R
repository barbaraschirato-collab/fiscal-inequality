eusilc_fiscal_semantic_audit <- function(cfg,
                                         fiscal_dataset_path,
                                         countries = NULL,
                                         output_dir = NULL) {
  # EUSILC_FISCAL_SEMANTIC_AUDIT
  # Two checks that go beyond syntax (parseability, magnitude) to ask
  # whether targeting conditions are semantically CORRECT.
  #
  # CHECK E: EXTRACTION WORKLIST for the ~1,320 measures where
  # target_population_found=TRUE and target_population_summary_en
  # describes a real population, but NO EUSILC_XXXX column was ever
  # filled. Scans the summary + Measure text for keyword patterns with
  # KNOWN, CONFIRMED EU-SILC codes (employment status via RB211/PL031
  # family; retired/pensioner; self-employed) and proposes a draft
  # variable + value. Anything not covered by a confident keyword rule
  # is left blank with a note -- this is a PROPOSAL list for human
  # review, not an auto-committed correction, since getting this wrong
  # would silently corrupt s_im.
  #
  # Confirmed codebook (EU-SILC 2024 methodological guidelines):
  #   RB211 (Main activity status, self-defined):
  #     1=Employed 2=Unemployed 3=Retired 4=Unable to work (health)
  #     5=Student 6=Domestic tasks 7=Military/civilian service 8=Other
  #   PL031 / PL211x family (detailed activity status):
  #     1=Employee FT 2=Employee PT 3=Self-employed FT 4=Self-employed PT
  #     5=Unemployed 6=Student 7=Retired 8=Unable to work
  #
  # CHECK F: SEMANTIC CONSISTENCY of EXISTING filled conditions. For each
  # measure row with at least one EUSILC_XXXX condition already filled,
  # checks whether the ECONOMIC CONCEPT that variable represents is
  # actually mentioned (via keyword) in the measure/target text. A filled
  # condition whose concept never appears in the surrounding text is
  # flagged as a possible mismatch worth manual review -- e.g. a filled
  # HB021 (tenure status) condition on a measure that never mentions
  # housing, ownership, or rent anywhere in its description.
  #
  # Outputs (to output_dir):
  #   audit_extraction_worklist.csv      -- Check E, ~1,320 rows
  #   audit_semantic_mismatch.csv        -- Check F flagged rows
  #
  # Example:
  #   eusilc_fiscal_semantic_audit(cfg, fiscal_dataset_path, cfg$countries)
  
  if (!requireNamespace("readxl", quietly = TRUE))
    stop("Install readxl: install.packages('readxl')")
  
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  country_map <- c(ITA="IT", FRA="FR", ESP="ES", DEU="DE", IRL="IE", PRT="PT")
  
  timestamp <- format(Sys.time(), "%Y%m%d_%H%M%S")
  log_path <- file.path(output_dir, sprintf("fiscal_semantic_audit_%s.txt", timestamp))
  log_con <- file(log_path, open = "wt")
  tee <- function(...) { msg <- paste0(...); message(msg); writeLines(msg, log_con) }
  
  tee("=============================================================")
  tee("SEMANTIC AUDIT: extraction worklist + condition-text consistency")
  tee(sprintf("Run at: %s", format(Sys.time())))
  tee("=============================================================")
  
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
  
  # =========================================================================
  # CHECK E: Extraction worklist for zero-filled measures
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK E: Extraction worklist (zero-filled targeted measures)")
  tee("#############################################################")
  
  fd_scope$n_filled <- rowSums(!is.na(fd_scope[, eusilc_cols, drop=FALSE]))
  zero_filled <- fd_scope[fd_scope$n_filled == 0, ]
  zero_filled$search_text <- paste(zero_filled$Measure,
                                   zero_filled$target_population_summary_en)
  
  # Keyword -> proposed (variable, value, confidence) rules.
  # Only rules with a CONFIRMED single codebook value are auto-proposed;
  # anything requiring judgement (income thresholds, age cutoffs, household
  # composition) is flagged as "needs manual coding" with the matched
  # keyword shown, so a human extractor can go straight to the right spot
  # in the text rather than re-reading the whole description.
  propose_extraction <- function(text) {
    t <- tolower(text)
    proposals <- list()
    
    # Employment status -- RB211 (broad) confirmed codes
    if (grepl("\\bretired\\b|pensioner|\\bpension recipient", t))
      proposals[["RB211"]] <- "3 (Retired)"
    else if (grepl("\\bunemployed\\b|jobseeker", t))
      proposals[["RB211"]] <- "2 (Unemployed)"
    else if (grepl("self-employed|self employed|autonom|indépendant", t))
      proposals[["RB211"]] <- "1 (Employed) -- NOTE: RB211 does not distinguish employee vs self-employed, use PL031=3/4 instead"
    else if (grepl("\\bemployee[s]?\\b|\\bworkers?\\b|\\bwage earner", t))
      proposals[["RB211"]] <- "1 (Employed)"
    else if (grepl("\\bstudent[s]?\\b|\\bpupil", t))
      proposals[["RB211"]] <- "5 (Student)"
    
    # Self-employment detail -- PL031/PL211x confirmed codes
    if (grepl("self-employed|self employed|autonom|indépendant|freelance", t))
      proposals[["PL031"]] <- "3 or 4 (Self-employed FT/PT) -- verify full/part time from text"
    
    # Household composition (NOT a confirmed single code -- flag only)
    if (grepl("\\bmarried\\b|\\bcouple[s]?\\b|\\bspouse\\b", t))
      proposals[["PB190_flag"]] <- "mentions marital status -- consider PB190 (marital status), needs manual value"
    if (grepl("\\bchildren\\b|\\bdependent child|\\blone parent|\\bsingle parent", t))
      proposals[["children_flag"]] <- "mentions children/lone parent -- consider household composition var, needs manual coding"
    if (grepl("\\bhomeowner|\\btenant[s]?\\b|\\brent(al|er)?\\b|\\bmortgage\\b", t))
      proposals[["HH021_flag"]] <- "mentions housing tenure -- consider HH021, needs manual value"
    if (grepl("\\bpension(er)?s? (above|over|exceeding)|\\bpension income\\b", t))
      proposals[["PY100G_flag"]] <- "mentions pension income level -- consider PY100G threshold, needs manual numeric extraction"
    
    # Income threshold present in text (currency figure) -- flag for
    # manual extraction, since which variable (HY020/PY010G/PY100G) is
    # correct depends on context we can't safely auto-resolve.
    if (grepl("€\\s?[\\d,\\.]+|eur\\s?[\\d,\\.]+", t))
      proposals[["income_threshold_flag"]] <- "contains a currency figure -- likely needs an income threshold condition, needs manual extraction"
    
    proposals
  }
  
  worklist <- list()
  for (i in seq_len(nrow(zero_filled))) {
    r <- zero_filled[i, ]
    props <- propose_extraction(r$search_text)
    worklist[[i]] <- data.frame(
      row_id = r$row_id, country = r$country, year = r$Year,
      measure = substr(r$Measure, 1, 100),
      target_summary = substr(r$target_population_summary_en, 1, 200),
      n_proposals = length(props),
      proposed_variables = if (length(props) > 0)
        paste(sprintf("%s: %s", names(props), unlist(props)), collapse=" | ")
      else "NO KEYWORD MATCH -- read full text manually",
      stringsAsFactors = FALSE
    )
  }
  worklist_df <- do.call(rbind, worklist)
  worklist_df <- worklist_df[order(-worklist_df$n_proposals), ]
  
  tee(sprintf("Zero-filled targeted measures: %d", nrow(zero_filled)))
  tee(sprintf("  With at least one keyword-based proposal: %d (%.1f%%)",
              sum(worklist_df$n_proposals > 0),
              100*mean(worklist_df$n_proposals > 0)))
  tee(sprintf("  With NO keyword match (need full manual read): %d (%.1f%%)",
              sum(worklist_df$n_proposals == 0),
              100*mean(worklist_df$n_proposals == 0)))
  tee("\nThis is a PROPOSAL list for human review -- no values are auto-committed")
  tee("to the fiscal dataset. See audit_extraction_worklist.csv for the full list,")
  tee("sorted with the most keyword-matched (easiest to code) rows first.")
  
  write.csv(worklist_df, file.path(output_dir, "audit_extraction_worklist.csv"),
            row.names = FALSE)
  
  # =========================================================================
  # CHECK F: Semantic consistency of existing filled conditions
  # =========================================================================
  tee("\n#############################################################")
  tee("CHECK F: Semantic consistency of existing filled conditions")
  tee("#############################################################")
  
  # Concept keyword dictionary: for each variable, words whose presence
  # in the measure/target text would corroborate that variable's use.
  # Broadened with domain synonyms after initial testing showed the
  # narrow version flagging measures like "company executives, artisans,
  # shopkeepers and professionals" against PL031 -- clearly self-employment
  # related, but none of those words contained the literal substring
  # "employ". Occupation-type nouns (artisan, shopkeeper, executive,
  # professional, trader, caregiver, farmer...), sector names, and
  # income-type synonyms (pay, bonus, earnings, remuneration) are now
  # included explicitly rather than relying on morphological matches.
  concept_keywords <- list(
    RB211  = paste(c("employ","unemploy","retir","pension","student","self-employ",
                     "worker","staff","personnel","firm","company","business",
                     "sme\\b","enterprise","professional","trader","artisan",
                     "shopkeeper","executive","caregiver","farmer","contract"),
                   collapse="|"),
    PL031  = paste(c("employ","self-employ","unemploy","worker","professional",
                     "artisan","shopkeeper","executive","trader","freelance",
                     "autonom","independent contractor","sole trader","caregiver",
                     "farmer","craftsman","tradesperson"),
                   collapse="|"),
    PL111A = paste(c("sector","industry","occupation","profession","caregiver",
                     "worker","staff","school","health","care","construction",
                     "agricultur","manufactur","retail","hospitality","public admin",
                     "civil servant","teacher","nurse"),
                   collapse="|"),
    PL040A = paste(c("self-employ","employee","status in employment","worker",
                     "professional","freelance","autonom"),
                   collapse="|"),
    HB110  = paste(c("household type","family type","single","couple","lone parent",
                     "family","household","dependent","child","caregiver","carer",
                     "domestic worker","home"),
                   collapse="|"),
    HB021  = paste(c("tenant","owner","homeowner","mortgage","rent","housing",
                     "property","home","dwelling","landlord"),
                   collapse="|"),
    HY020  = paste(c("income","earning","salary","wage","revenue","pay\\b",
                     "remuneration","bonus","allowance","benefit","household resources"),
                   collapse="|"),
    PY010G = paste(c("wage","salary","employee income","earning","pay\\b",
                     "remuneration","bonus","payroll","productivity pay",
                     "performance.related pay","overtime"),
                   collapse="|"),
    PY050G = paste(c("self-employ","business income","autonom","professional income",
                     "trading income","freelance"),
                   collapse="|"),
    PY100G = paste(c("pension"), collapse="|"),
    RB080  = paste(c("age","born","birth year","elderly","young","retirement age",
                     "senior","youth"),
                   collapse="|"),
    RB081  = paste(c("age","years old","retirement age","senior","youth"),
                   collapse="|"),
    PB190  = paste(c("married","marital","spouse","couple","single","widow","divorce"),
                   collapse="|"),
    RB090  = paste(c("sex","gender","male","female","women","men\\b"),
                   collapse="|"),
    HH021  = paste(c("tenant","owner","homeowner","mortgage","rent","housing",
                     "property","home","dwelling","landlord"),
                   collapse="|")
  )
  
  filled_rows <- fd_scope[fd_scope$n_filled > 0, ]
  filled_rows$search_text <- tolower(paste(filled_rows$Measure,
                                           filled_rows$target_population_summary_en))
  
  mismatch_flags <- list()
  for (i in seq_len(nrow(filled_rows))) {
    r <- filled_rows[i, ]
    for (col in eusilc_cols) {
      if (is.na(r[[col]])) next
      vn <- sub("^EUSILC_", "", col)
      if (!(vn %in% names(concept_keywords))) next  # no keyword rule defined
      kw <- concept_keywords[[vn]]
      if (!grepl(kw, r$search_text, ignore.case = TRUE)) {
        mismatch_flags[[length(mismatch_flags)+1]] <- data.frame(
          row_id = r$row_id, country = r$country, year = r$Year,
          variable = vn, condition = r[[col]],
          measure = substr(r$Measure, 1, 100),
          target_summary = substr(r$target_population_summary_en, 1, 150),
          stringsAsFactors = FALSE
        )
      }
    }
  }
  mismatch_df <- if (length(mismatch_flags) > 0) do.call(rbind, mismatch_flags) else
    data.frame()
  
  # Denominator per variable: how many filled instances were checked
  var_totals <- sapply(names(concept_keywords), function(vn) {
    col <- paste0("EUSILC_", vn)
    if (!(col %in% names(filled_rows))) return(0)
    sum(!is.na(filled_rows[[col]]))
  })
  
  tee(sprintf("Filled conditions checked (with a defined concept-keyword rule): %d variables",
              length(concept_keywords)))
  tee(sprintf("Flagged as semantically unsupported (variable's concept not found in text): %d",
              nrow(mismatch_df)))
  
  if (nrow(mismatch_df) > 0) {
    tee("\n=== Flag rate by variable (flags / total filled instances) ===")
    var_flag_counts <- table(mismatch_df$variable)
    for (vn in names(sort(var_flag_counts, decreasing = TRUE))) {
      total <- var_totals[vn]
      flagged <- var_flag_counts[vn]
      rate <- if (total > 0) 100*flagged/total else NA
      tee(sprintf("  %-10s %4d flagged / %4d total = %.1f%%", vn, flagged, total, rate))
    }
  }
  if (nrow(mismatch_df) > 0) {
    tee("\nSample flagged rows:")
    for (i in seq_len(min(20, nrow(mismatch_df)))) {
      r <- mismatch_df[i, ]
      tee(sprintf("  [row %d | %s %s] %s=%s", r$row_id, r$country, r$year,
                  r$variable, r$condition))
      tee(sprintf("      Measure: %s", r$measure))
    }
    write.csv(mismatch_df, file.path(output_dir, "audit_semantic_mismatch.csv"),
              row.names = FALSE)
  }
  tee("\nNOTE: this check only covers variables with a defined keyword rule")
  tee("(15 of the ~79 used variables). Absence of a flag does not guarantee")
  tee("correctness -- it means no contradiction was detected via keyword search.")
  
  tee("\n=============================================================")
  tee("SEMANTIC AUDIT COMPLETE")
  tee(sprintf("Log saved: %s", log_path))
  tee("=============================================================")
  close(log_con)
  
  invisible(list(extraction_worklist = worklist_df,
                 semantic_mismatch = mismatch_df))
}

# ===========================================================================
# CHECK G (standalone): categorical-status boilerplate detector
# ===========================================================================
eusilc_fiscal_status_boilerplate_check <- function(cfg,
                                                   fiscal_dataset_path,
                                                   countries = NULL,
                                                   output_dir = NULL) {
  # EUSILC_FISCAL_STATUS_BOILERPLATE_CHECK
  # Targets a specific pattern confirmed by manual review of Check F results:
  # employment/occupation-status categorical variables (PL031, RB211,
  # PL111A, PL040A) being attached to measures that are actually targeted
  # by GEOGRAPHY, DISASTER RELIEF, or ENTITY TYPE rather than by employment
  # status -- and/or being filled with a near-universal list of codes that
  # provides no real eligibility discrimination.
  #
  # Two sub-rules, either of which flags a condition for likely removal:
  #
  #   G1. DEGENERATE LIST: the condition lists >=5 distinct codes
  #       (comma/pipe separated) out of a ~8-9 code categorical variable --
  #       functionally matches almost everyone, contributing no real
  #       restriction despite looking targeted.
  #
  #   G2. GEOGRAPHIC/DISASTER/ENTITY CONTEXT: the measure/target text
  #       contains disaster-relief, regional, or entity-level language
  #       (earthquake, flood, calamity, emergency relief, businesses,
  #       organisations, entities, operators, residents of/in <region>)
  #       alongside a filled status variable -- confirmed by manual
  #       review to often be a mistaken default rather than a genuine
  #       employment-status eligibility rule.
  #
  # Output: audit_status_boilerplate_flags.csv, with a recommended action
  # (DROP) for every flagged condition. This is a proposal list; nothing
  # is auto-corrected here (see eusilc_fiscal_eligibility_full() for the
  # wired-in correction once you've confirmed this rule is sound).
  #
  # Example:
  #   eusilc_fiscal_status_boilerplate_check(cfg, fiscal_dataset_path,
  #                                          cfg$countries)
  
  if (!requireNamespace("readxl", quietly = TRUE))
    stop("Install readxl: install.packages('readxl')")
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  country_map <- c(ITA="IT", FRA="FR", ESP="ES", DEU="DE", IRL="IE", PRT="PT")
  
  fd <- readxl::read_excel(fiscal_dataset_path, sheet = "Data", guess_max = 1e6)
  fd <- as.data.frame(fd)
  fd$country <- country_map[fd$Country]
  fd$row_id <- seq_len(nrow(fd))
  
  status_vars <- c("PL031","RB211","PL111A","PL040A")
  status_cols <- paste0("EUSILC_", status_vars)
  status_cols <- status_cols[status_cols %in% names(fd)]
  
  for (col in status_cols) {
    v_chr <- trimws(as.character(fd[[col]]))
    v_chr[v_chr %in% c("NA","N/A","na","","NaN")] <- NA
    fd[[col]] <- v_chr
  }
  
  fd_scope <- fd[!is.na(fd$country) & fd$country %in% countries &
                   fd$Year >= 2004 & fd$Year <= 2024 &
                   fd$target_population_found == TRUE, ]
  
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
  
  flagged <- list()
  for (col in status_cols) {
    vn <- sub("^EUSILC_", "", col)
    rows_with_val <- fd_scope[!is.na(fd_scope[[col]]), ]
    if (nrow(rows_with_val) == 0) next
    
    search_text <- tolower(paste(rows_with_val$Measure,
                                 rows_with_val$target_population_summary_en))
    g1 <- sapply(rows_with_val[[col]], is_degenerate_list)
    g2 <- grepl(geo_disaster_entity_pattern, search_text, ignore.case = TRUE)
    
    hit <- g1 | g2
    if (sum(hit) == 0) next
    
    sub <- rows_with_val[hit, ]
    reason <- ifelse(g1[hit] & g2[hit], "both: degenerate list + geo/disaster/entity context",
                     ifelse(g1[hit], "degenerate list (>=5 codes, near-universal)",
                            "geo/disaster/entity context"))
    
    flagged[[col]] <- data.frame(
      row_id = sub$row_id, country = sub$country, year = sub$Year,
      variable = vn, condition = sub[[col]], reason = reason,
      measure = substr(sub$Measure, 1, 100),
      target_summary = substr(sub$target_population_summary_en, 1, 150),
      recommended_action = "DROP",
      stringsAsFactors = FALSE
    )
  }
  
  flagged_df <- if (length(flagged) > 0) do.call(rbind, flagged) else data.frame()
  
  message(sprintf("Status-variable boilerplate flags: %d", nrow(flagged_df)))
  if (nrow(flagged_df) > 0) {
    message("\nBy variable:")
    print(table(flagged_df$variable))
    message("\nBy reason:")
    print(table(flagged_df$reason))
    write.csv(flagged_df, file.path(output_dir, "audit_status_boilerplate_flags.csv"),
              row.names = FALSE)
    message(sprintf("\nSaved: %s",
                    file.path(output_dir, "audit_status_boilerplate_flags.csv")))
  }
  
  invisible(flagged_df)
}

# ===========================================================================
# CHECK H: code-vs-concept miscoding detector (proposes corrections)
# ===========================================================================
eusilc_fiscal_code_miscoding_check <- function(cfg,
                                               fiscal_dataset_path,
                                               countries = NULL,
                                               output_dir = NULL) {
  # EUSILC_FISCAL_CODE_MISCODING_CHECK
  # Detects a distinct bug pattern confirmed by manual review: the correct
  # VARIABLE is used (e.g. PL031, the right concept for "employment
  # status"), but the numeric CODE assigned contradicts the category
  # described in the text -- e.g. PL031=6 (Student, per codebook) attached
  # to a measure whose target text explicitly says "retired persons"
  # (correct code = 7). Unlike Check G (wrong variable / no discrimination,
  # recommend DROP), this check can often propose the CORRECT replacement
  # code with high confidence, because the codebook mapping is unambiguous.
  #
  # CONFIRMED CODEBOOKS (EU-SILC 2024 methodological guidelines):
  #   RB211 (Main activity status, self-defined):
  #     1=Employed 2=Unemployed 3=Retired 4=Unable to work (health)
  #     5=Student 6=Domestic tasks 7=Military/civilian service 8=Other
  #   PL031 / PL211x family (detailed activity status):
  #     1=Employee FT 2=Employee PT 3=Self-employed FT 4=Self-employed PT
  #     5=Unemployed 6=Student 7=Retired 8=Unable to work
  #
  # For each filled PL031/RB211 condition, the measure/target text is
  # scanned for a category keyword (retired, self-employed, unemployed,
  # student, unable to work/disability). If a category is detected and the
  # ACTUAL code does not belong to that category's valid code set, the row
  # is flagged with the PROPOSED correct code. Rows with no category
  # keyword match are left unflagged (cannot judge). Literal placeholder
  # values (e.g. "YYYY") are flagged separately as unusable, not miscoded.
  #
  # Output: audit_code_miscoding_flags.csv -- a PROPOSAL list. Nothing is
  # auto-corrected in the fiscal dataset itself; wiring a correction into
  # the eligibility computation is a separate step once you've reviewed
  # and confirmed this rule's proposals.
  #
  # Example:
  #   eusilc_fiscal_code_miscoding_check(cfg, fiscal_dataset_path,
  #                                      cfg$countries)
  
  if (!requireNamespace("readxl", quietly = TRUE))
    stop("Install readxl: install.packages('readxl')")
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  country_map <- c(ITA="IT", FRA="FR", ESP="ES", DEU="DE", IRL="IE", PRT="PT")
  
  fd <- readxl::read_excel(fiscal_dataset_path, sheet = "Data", guess_max = 1e6)
  fd <- as.data.frame(fd)
  fd$country <- country_map[fd$Country]
  fd$row_id <- seq_len(nrow(fd))
  
  check_vars <- c("PL031", "RB211")
  for (v in check_vars) {
    col <- paste0("EUSILC_", v)
    if (!(col %in% names(fd))) next
    v_chr <- trimws(as.character(fd[[col]]))
    v_chr[v_chr %in% c("NA","N/A","na","","NaN")] <- NA
    fd[[col]] <- v_chr
  }
  
  fd_scope <- fd[!is.na(fd$country) & fd$country %in% countries &
                   fd$Year >= 2004 & fd$Year <= 2024 &
                   fd$target_population_found == TRUE, ]
  
  # Category keyword -> valid code set, per variable. Ordered so more
  # specific categories (self-employed) are checked before generic ones
  # (employed) since "self-employed" text would otherwise also match a
  # bare "employ" pattern.
  categories <- list(
    retired      = list(pattern = "\\bretir|pensioners?\\b",
                        codes = list(PL031 = c("7"), RB211 = c("3"))),
    self_employed = list(pattern = "self-employ|self employed|autonom|freelance|sole trader",
                         codes = list(PL031 = c("3","4"), RB211 = NULL)),  # RB211 has no self-employed distinction
    unable_to_work = list(pattern = "unable to work|disab(led|ility)|long-standing health",
                          codes = list(PL031 = c("8"), RB211 = c("4"))),
    unemployed    = list(pattern = "\\bunemploy|jobseeker",
                         codes = list(PL031 = c("5"), RB211 = c("2"))),
    student       = list(pattern = "\\bstudent[s]?\\b|\\bpupil",
                         codes = list(PL031 = c("6"), RB211 = c("5"))),
    employee      = list(pattern = "\\bemployee[s]?\\b|\\bwage earner",
                         codes = list(PL031 = c("1","2"), RB211 = c("1")))
  )
  
  flagged <- list()
  placeholder_flags <- list()
  
  for (v in check_vars) {
    col <- paste0("EUSILC_", v)
    if (!(col %in% names(fd_scope))) next
    rows_with_val <- fd_scope[!is.na(fd_scope[[col]]), ]
    if (nrow(rows_with_val) == 0) next
    
    search_text <- tolower(paste(rows_with_val$Measure,
                                 rows_with_val$target_population_summary_en))
    
    for (i in seq_len(nrow(rows_with_val))) {
      r <- rows_with_val[i, ]
      txt <- search_text[i]
      cond_raw <- r[[col]]
      
      # Literal template placeholder (e.g. "YYYY") left unfilled
      if (grepl("^Y+$|^X+$|placeholder|not filled", cond_raw, ignore.case = TRUE)) {
        placeholder_flags[[length(placeholder_flags)+1]] <- data.frame(
          row_id = r$row_id, country = r$country, year = r$Year,
          variable = v, condition = cond_raw,
          measure = substr(r$Measure, 1, 100),
          recommended_action = "DROP (literal template placeholder, not a real value)",
          stringsAsFactors = FALSE)
        next
      }
      
      actual_codes <- trimws(strsplit(gsub("[|]", ",", cond_raw), ",")[[1]])
      
      # Check categories in priority order (self_employed before employee)
      for (cat_name in c("retired","self_employed","unable_to_work",
                         "unemployed","student","employee")) {
        cat <- categories[[cat_name]]
        if (!grepl(cat$pattern, txt, ignore.case = TRUE)) next
        expected <- cat$codes[[v]]
        if (is.null(expected)) next  # this variable has no code for this category
        
        if (!any(actual_codes %in% expected)) {
          flagged[[length(flagged)+1]] <- data.frame(
            row_id = r$row_id, country = r$country, year = r$Year,
            variable = v, current_value = cond_raw,
            matched_category = cat_name,
            proposed_value = paste(expected, collapse="|"),
            measure = substr(r$Measure, 1, 100),
            target_summary = substr(r$target_population_summary_en, 1, 150),
            stringsAsFactors = FALSE)
        }
        break  # first matching category wins, don't double-flag
      }
    }
  }
  
  flagged_df <- if (length(flagged) > 0) do.call(rbind, flagged) else data.frame()
  placeholder_df <- if (length(placeholder_flags) > 0) do.call(rbind, placeholder_flags) else
    data.frame()
  
  message(sprintf("Code miscoding flags (variable correct, code wrong): %d", nrow(flagged_df)))
  if (nrow(flagged_df) > 0) {
    message("\nBy variable:")
    print(table(flagged_df$variable))
    message("\nBy category:")
    print(table(flagged_df$matched_category))
    write.csv(flagged_df, file.path(output_dir, "audit_code_miscoding_flags.csv"),
              row.names = FALSE)
    message(sprintf("Saved: %s", file.path(output_dir, "audit_code_miscoding_flags.csv")))
  }
  
  message(sprintf("\nLiteral placeholder values found (e.g. 'YYYY'): %d", nrow(placeholder_df)))
  if (nrow(placeholder_df) > 0) {
    write.csv(placeholder_df, file.path(output_dir, "audit_placeholder_values.csv"),
              row.names = FALSE)
    message(sprintf("Saved: %s", file.path(output_dir, "audit_placeholder_values.csv")))
  }
  
  invisible(list(miscoding_flags = flagged_df, placeholder_flags = placeholder_df))
}