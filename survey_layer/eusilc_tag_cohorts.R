eusilc_tag_cohorts <- function(cfg, release_type, countries) {
  # EUSILC_TAG_COHORTS  Add cohort_entry_year, wave_number, panel_id and
  # extended_trajectory to longitudinal merged files.
  #
  # APPROACH (derived from data investigation):
  #   Panel spells are identified at the HOUSEHOLD level using (RB020, RB040)
  #   as the household key, with year-gap detection to split re-entries.
  #   A new spell starts when the gap between consecutive observed years for
  #   the same household exceeds 1 (non-consecutive years = different panel
  #   entry). Wave numbers and cohort_entry_year are derived at household
  #   level and then propagated to all persons in that household, ensuring
  #   everyone in the same household gets identical panel tags.
  #
  #   Why household level rather than person level:
  #   - Households are the primary sampling unit in EU-SILC's rotation design
  #   - The same RB040 can be reassigned to different households across
  #     rotation cycles (confirmed empirically: gaps of 5+ years in what
  #     appears to be the same RB040 trajectory)
  #   - DB075 (rotation group 1-4) cannot disambiguate because group numbers
  #     are reused cyclically (group 1 in 2005 != group 1 in 2009)
  #   - Gap detection on the year sequence is the correct and sufficient
  #     identifier of a unique panel spell
  #
  # Variables added:
  #   hh_panel_id        -- integer distinguishing separate panel spells for
  #                         the same RB040 (1=first spell, 2=re-entry, etc.)
  #   wave_number        -- 1 (entry) to rotation_length (final year),
  #                         reset to 1 at each new household spell
  #   cohort_entry_year  -- calendar year of first observation in this spell
  #   extended_trajectory -- TRUE if wave_number > rotation_length even after
  #                         spell detection (rare genuine extended panels)
  #
  # ROTATION LENGTH: detected from RB066 (6-year weight) if populated.
  # IE and IT confirmed 6-year. ES and FR confirmed 4-year (RB066 absent).
  #
  # SOURCE OF WAVE NUMBER:
  #   DB076 (from 2021+): used directly where valid (1-9).
  #   Pre-2021: derived as consecutive rank within each household spell.
  #
  # Saves tagged files as EU_SILC_LONG_merged_<CC>_tagged.rds.
  
  rt <- toupper(release_type)
  
  for (cty in countries) {
    message(sprintf("\n--- Tagging cohorts: %s ---", cty))
    
    path <- file.path(cfg$output_dir,
                      sprintf("EU_SILC_%s_merged_%s.rds", rt, cty))
    if (!file.exists(path)) {
      warning(sprintf("Merged file not found: %s -- skipping.", path), call. = FALSE)
      next
    }
    
    m <- readRDS(path)
    m[, RB010_int := as.integer(RB010)]
    
    # ---- Rotation length ----
    if ("RB066" %in% names(m)) {
      rb066_vals <- suppressWarnings(as.numeric(m$RB066))
      has_6yr <- any(!is.na(rb066_vals) & rb066_vals != -5 & rb066_vals > 0,
                     na.rm = TRUE)
    } else {
      has_6yr <- FALSE
    }
    rotation_length <- if (has_6yr) 6L else 4L
    message(sprintf("  Rotation length: %d years", rotation_length))
    
    # ---- DB076 (wave number from data, 2021+) ----
    if ("DB076" %in% names(m)) {
      db076_num <- suppressWarnings(as.integer(m$DB076))
      has_db076 <- !is.na(db076_num) & db076_num >= 1 & db076_num <= 9
    } else {
      has_db076 <- rep(FALSE, nrow(m))
      db076_num <- rep(NA_integer_, nrow(m))
    }
    
    # ---- Household-level spell detection ----
    # Step 1: get one row per household-year (unique HH-year combinations)
    hh_years <- unique(m[!is.na(RB040),
                         .(RB020, RB040, RB010_int)],
                       by = c("RB020", "RB040", "RB010_int"))
    data.table::setorder(hh_years, RB020, RB040, RB010_int)
    
    # Step 2: detect gaps within each household's year sequence
    hh_years[, prev_year := data.table::shift(RB010_int, 1L, type = "lag"),
             by = .(RB020, RB040)]
    hh_years[, new_spell := is.na(prev_year) | (RB010_int - prev_year) > 1L]
    
    # Step 3: panel spell ID (increments at each gap)
    hh_years[, hh_panel_id := cumsum(new_spell), by = .(RB020, RB040)]
    
    # Step 4: wave number within each spell (rank within household-spell)
    hh_years[, wave_hh := seq_len(.N), by = .(RB020, RB040, hh_panel_id)]
    
    # Step 5: cohort entry year for each spell
    hh_years[, cohort_entry_year_hh := RB010_int - (wave_hh - 1L)]
    
    # Keep only what we need for the join
    hh_tags <- hh_years[, .(RB020, RB040, RB010_int,
                            hh_panel_id, wave_hh, cohort_entry_year_hh)]
    
    # ---- Merge household tags onto person rows ----
    m <- merge(m, hh_tags,
               by.x = c("RB020", "RB040", "RB010_int"),
               by.y = c("RB020", "RB040", "RB010_int"),
               all.x = TRUE)
    
    # ---- Final wave number: prefer DB076 where valid ----
    m[, wave_number := data.table::fifelse(
      has_db076,
      db076_num,
      wave_hh
    )]
    
    # For persons with no household match (RB040 NA), fall back to
    # person-level derivation as best effort
    m[is.na(wave_number), wave_number := 1L]
    
    m[, cohort_entry_year := data.table::fifelse(
      !is.na(cohort_entry_year_hh),
      cohort_entry_year_hh,
      RB010_int  # best effort: entry = observation year
    )]
    
    m[, hh_panel_id := data.table::fifelse(
      !is.na(hh_panel_id),
      hh_panel_id,
      1L  # best effort for unmatched persons
    )]
    
    # ---- Extended trajectory flag ----
    m[, extended_trajectory := wave_number > rotation_length]
    
    # ---- Summary ----
    # At household level
    hh_summary <- unique(m[!is.na(RB040)],
                         by = c("RB020", "RB040", "hh_panel_id",
                                "cohort_entry_year"))
    hh_summary[, max_wave := max(wave_number, na.rm = TRUE),
               by = .(RB020, RB040, hh_panel_id)]
    hh_spell_summary <- unique(hh_summary,
                               by = c("RB020", "RB040", "hh_panel_id"))
    
    n_complete   <- sum(hh_spell_summary$max_wave >= rotation_length)
    n_partial    <- sum(hh_spell_summary$max_wave <  rotation_length)
    n_reentrants <- sum(hh_spell_summary$hh_panel_id > 1)
    n_extended   <- sum(m$extended_trajectory, na.rm = TRUE)
    
    message(sprintf(
      "  %s: %d person-years | cohorts %d-%d",
      cty, nrow(m),
      min(m$cohort_entry_year, na.rm = TRUE),
      max(m$cohort_entry_year, na.rm = TRUE)))
    message(sprintf(
      "  Complete %d-wave HH spells: %d | partial: %d | re-entry spells: %d | extended rows: %d",
      rotation_length, n_complete, n_partial, n_reentrants, n_extended))
    
    message(sprintf("  Wave distribution (capped at %d+):", rotation_length))
    wt <- table(pmin(m$wave_number, rotation_length))
    msg <- paste(sprintf("    wave %s%s: %d rows",
                         names(wt),
                         ifelse(names(wt) == as.character(rotation_length) &
                                  any(m$wave_number > rotation_length,
                                      na.rm = TRUE),
                                "+", ""),
                         as.integer(wt)),
                 collapse = "\n")
    message(msg)
    
    # ---- Clean up and save ----
    m[, c("RB010_int", "wave_hh", "cohort_entry_year_hh") := NULL]
    
    out_path <- file.path(cfg$output_dir,
                          sprintf("EU_SILC_%s_merged_%s_tagged.rds", rt, cty))
    saveRDS(m, out_path)
    message(sprintf("  Saved: %s", out_path))
    
    rm(m, hh_years, hh_tags, hh_summary, hh_spell_summary,
       db076_num, has_db076)
    gc(verbose = FALSE)
  }
  
  message("\nCohort tagging complete.")
  message("Variables added:")
  message("  hh_panel_id        -- panel spell number within each household")
  message("  wave_number        -- 1 (entry) to rotation_length (final year)")
  message("  cohort_entry_year  -- first year of this panel spell")
  message("  extended_trajectory -- TRUE if wave_number > rotation_length")
  invisible(NULL)
}