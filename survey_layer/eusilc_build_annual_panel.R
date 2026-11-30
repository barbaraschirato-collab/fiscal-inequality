eusilc_build_annual_panel <- function(cfg, country, ref_year) {
  # EUSILC_BUILD_ANNUAL_PANEL  Build one complete longitudinal panel from
  # a single annual file set.
  #
  # Each EU-SILC longitudinal annual file (e.g. UDB_lIT15D/R/H/P.csv)
  # is a self-contained, independently weighted panel covering the 4 or
  # 6 years up to and including ref_year. This function reads all four
  # register files for one country-year, joins D+H and R+P, merges
  # them into one person-household table, and adds panel metadata.
  #
  # This is the correct unit of analysis: each annual file has its own
  # attrition-corrected weights calibrated for that specific panel window.
  # Stacking annual files (as the earlier pipeline did) conflates
  # overlapping panels and mixes incompatible weight systems.
  #
  # Variables added:
  #   ref_year    -- the reference (final wave) year of this panel
  #   wave_number -- year's position in the panel (1=earliest, 4 or 6=ref_year)
  #   rotation_length -- 4 or 6, detected from RB066
  #
  # Output saved as EU_SILC_LONG_<CC>_<YYYY>.rds in cfg$output_dir.
  #
  # Example:
  #   cfg <- eusilc_config()
  #   eusilc_build_annual_panel(cfg, "IT", 2015)
  
  rt   <- "l"  # longitudinal prefix
  root <- cfg$long_root
  yy   <- sprintf("%02d", ref_year %% 100)
  
  # ---- Read the four register files ----
  register_files <- list(D = NULL, R = NULL, H = NULL, P = NULL)
  for (reg in names(register_files)) {
    fname <- sprintf("UDB_%s%s%s%s.csv", rt, country, yy, reg)
    fpath <- file.path(root, country, as.character(ref_year), fname)
    if (!file.exists(fpath)) {
      stop(sprintf("File not found: %s", fpath))
    }
    register_files[[reg]] <- eusilc_read_file(fpath)
    register_files[[reg]][, source_country := country]
    register_files[[reg]][, source_year    := ref_year]
    message(sprintf("  Read %s: %d rows x %d cols",
                    fname, nrow(register_files[[reg]]),
                    ncol(register_files[[reg]])))
  }
  
  # ---- D + H join (household level) ----
  H <- register_files$H
  if (all(c("source_country","source_year") %in% names(H))) {
    H[, c("source_country","source_year") := NULL]
  }
  H[, .matched_h := TRUE]
  
  household <- merge(
    register_files$D, H,
    by.x = c("DB010","DB020","DB030"),
    by.y = c("HB010","HB020","HB030"),
    all.x = TRUE, suffixes = c("","_h"))
  
  n_hh_matched <- sum(!is.na(household$.matched_h))
  household[, .matched_h := NULL]
  message(sprintf("  Household: %d rows (%d matched to H, %d not)",
                  nrow(household), n_hh_matched,
                  nrow(household) - n_hh_matched))
  
  # ---- R + P join (person level) ----
  P <- register_files$P
  if (all(c("source_country","source_year") %in% names(P))) {
    P[, c("source_country","source_year") := NULL]
  }
  P[, .matched_p := TRUE]
  
  person <- merge(
    register_files$R, P,
    by.x = c("RB010","RB020","RB030"),
    by.y = c("PB010","PB020","PB030"),
    all.x = TRUE, suffixes = c("","_p"))
  
  n_p_matched <- sum(!is.na(person$.matched_p))
  person[, .matched_p := NULL]
  message(sprintf("  Person: %d rows (%d matched to P, %d not)",
                  nrow(person), n_p_matched,
                  nrow(person) - n_p_matched))
  
  # ---- Detect rotation length from actual file content ----
  # Count distinct years in the R-file -- this is the ground truth
  # regardless of vintage, country, or whether RB066 is present.
  # RB066 presence alone is unreliable: IE 2021 has RB066 as a column
  # but with 0 valid values and only 4 years (still a 4-year panel).
  # IT switched to 6-year in 2021, IE in 2022.
  rotation_length <- data.table::uniqueN(register_files$R$RB010)
  message(sprintf("  Rotation length: %d years (from file content)",
                  rotation_length))
  
  # Correct longitudinal weight variable for this panel duration
  weight_var <- if (rotation_length == 6L) "RB066" else "RB064"
  
  # ---- Person + household merge ----
  # Cross-sectional: use RB030-derived HID (RB040 absent)
  # Longitudinal:    use RB040 (current household ID)
  if ("RB040" %in% names(person)) {
    hid_var <- "RB040"
  } else {
    person[, .derived_hid := substr(RB030, 1, nchar(RB030) - 2)]
    hid_var <- ".derived_hid"
  }
  
  # current_member filter (longitudinal only)
  if ("RB110" %in% names(person)) {
    person[, current_member := RB110 %in% c("1","2","3","4")]
    n_dropped <- sum(!person$current_member, na.rm = TRUE)
    person <- person[is.na(current_member) | current_member == TRUE]
    if (n_dropped > 0)
      message(sprintf("  Dropped %d non-current members (RB110=5/6)",
                      n_dropped))
  }
  
  hh_for_merge <- data.table::copy(household)
  tag_cols <- intersect(c("source_country","source_year"), names(hh_for_merge))
  if (length(tag_cols) > 0) hh_for_merge[, (tag_cols) := NULL]
  hh_for_merge[, .matched_hh := TRUE]
  
  merged <- merge(
    person, hh_for_merge,
    by.x = c("RB010","RB020", hid_var),
    by.y = c("DB010","DB020","DB030"),
    all.x = TRUE, suffixes = c("","_hh"))
  
  if (hid_var == ".derived_hid" && ".derived_hid" %in% names(merged))
    merged[, .derived_hid := NULL]
  
  n_hh_match <- sum(!is.na(merged$.matched_hh))
  merged[, .matched_hh := NULL]
  message(sprintf("  Merged: %d rows (%d matched to household, %d not)",
                  nrow(merged), n_hh_match,
                  nrow(merged) - n_hh_match))
  
  # ---- Add panel metadata ----
  merged[, ref_year        := ref_year]
  merged[, rotation_length := rotation_length]
  merged[, weight_var      := weight_var]
  merged[, wave_number     := as.integer(ref_year) - as.integer(RB010) + 1L]
  merged[, wave_number     := rotation_length - wave_number + 1L]
  
  # Convert longitudinal weight to numeric (analysis-ready)
  if (weight_var %in% names(merged)) {
    merged <- eusilc_to_numeric(merged, weight_var)
    n_complete <- sum(merged[[weight_var]] > 0,  na.rm = TRUE)
    n_dropout  <- sum(merged[[weight_var]] == 0, na.rm = TRUE)
    n_na_wt    <- sum(is.na(merged[[weight_var]]))
    message(sprintf("  %s: %d completers (>0) | %d dropouts (=0) | %d NA",
                    weight_var, n_complete, n_dropout, n_na_wt))
  } else {
    warning(sprintf("%s not found in merged file -- weight not converted.",
                    weight_var), call. = FALSE)
  }
  
  # Verify wave distribution
  wt <- table(merged$wave_number)
  message(sprintf("  Wave distribution: %s",
                  paste(sprintf("w%s=%d", names(wt), as.integer(wt)),
                        collapse = " | ")))
  
  # ---- Save ----
  out_path <- file.path(cfg$output_dir,
                        sprintf("EU_SILC_LONG_%s_%d.rds", country, ref_year))
  saveRDS(merged, out_path)
  message(sprintf("  Saved: %s", out_path))
  
  rm(register_files, household, person, hh_for_merge, merged)
  gc(verbose = FALSE)
  invisible(out_path)
}