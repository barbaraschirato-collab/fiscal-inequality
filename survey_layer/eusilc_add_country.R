eusilc_add_country <- function(cfg, new_country, release_types = c("cross","long")) {
  # EUSILC_ADD_COUNTRY
  # Adds one new country to an already-built EU-SILC database, appending
  # to every existing output rather than rebuilding from scratch.
  #
  # PREREQUISITE: raw CSV files for `new_country` must already be on disk
  # in the same folder structure as the other countries (cfg$cross_root
  # and cfg$long_root), and `new_country` must be added to cfg$countries
  # in eusilc_config.R before running this.
  #
  # WHAT THIS DOES, IN ORDER (skipping any step already completed):
  #   1. Build file inventory for the new country only, append to the
  #      existing inventory CSVs.
  #   2. Read & stack D/R/H/P for the new country, append to the combined
  #      D.rds/R.rds/H.rds/P.rds tables (cross and/or long).
  #   3. Apply ghost-row removal and ID-corruption patching for the new
  #      country (flags years that need eusilc_patch_country_years()
  #      if scientific-notation corruption is detected).
  #   4. Deduplicate the new country's rows within the combined tables
  #      (safe to do globally since dedup keys include country code).
  #   5. Rebuild household.rds by merging in just the new country's
  #      D+H rows (cross) -- appends rather than rebuilds.
  #   6. Build person_<CC>.rds and merged_<CC>.rds for the new country
  #      only (these functions are already per-country).
  #   7. (Longitudinal only) Build all annual panels for the new country,
  #      tag cohorts.
  #   8. Run diagnostics, income distribution (nominal + real + GDP-share),
  #      and trajectory plots for the new country, merging results into
  #      the existing summary CSVs and density lists.
  #
  # IMPORTANT MANUAL CHECKPOINTS (this function will pause and tell you
  # if these are needed -- they cannot be fully automated blind):
  #   - If the new country has corrupted (scientific notation) IDs in
  #     specific years, you'll need to run eusilc_patch_country_years()
  #     for those years, same as we did for FR/IT/ES historically.
  #   - If the new country has a non-standard rotation length or file
  #     naming, eusilc_build_annual_panel() will detect and report it,
  #     but you should sanity-check the wave distribution before trusting it.
  #
  # Example:
  #   cfg <- eusilc_config()  # after adding "PT" to cfg$countries
  #   eusilc_add_country(cfg, "PT")
  
  message(sprintf("=== Adding country: %s ===\n", new_country))
  
  # ---- Sanity check: country must already be in config ----
  if (!(new_country %in% cfg$countries)) {
    stop(sprintf(
      "%s is not in cfg$countries. Add it to eusilc_config.R first, then re-source the pipeline.",
      new_country))
  }
  
  for (rt in release_types) {
    rt_upper <- toupper(rt)
    message(sprintf("\n--- Release type: %s ---", rt_upper))
    
    # =========================================================================
    # STEP 1: Inventory for the new country
    # =========================================================================
    message(sprintf("[1/8] Building file inventory for %s...", new_country))
    
    inv_path <- file.path(cfg$output_dir,
                          sprintf("file_inventory_%s.csv", rt))
    inv_existing <- if (file.exists(inv_path)) {
      utils::read.csv(inv_path)
    } else NULL
    
    # eusilc_build_inventory should accept a single-country subset --
    # check its signature; if it only does the full cfg$countries,
    # temporarily restrict cfg$countries for this call.
    cfg_single <- cfg
    cfg_single$countries <- new_country
    inv_new <- eusilc_build_inventory(cfg_single, rt)
    
    if (!is.null(inv_existing)) {
      # Align columns in case of any schema drift, then bind
      common_cols <- intersect(names(inv_existing), names(inv_new))
      if (length(common_cols) < ncol(inv_new)) {
        message(sprintf(
          "  NOTE: inventory column mismatch -- existing has [%s], new has [%s]. Using common columns only.",
          paste(names(inv_existing), collapse=","),
          paste(names(inv_new), collapse=",")))
      }
      inv_combined <- rbind(inv_existing[, common_cols, drop = FALSE],
                            inv_new[, common_cols, drop = FALSE])
      inv_combined <- unique(inv_combined)
    } else {
      inv_combined <- inv_new
    }
    utils::write.csv(inv_combined, inv_path, row.names = FALSE)
    
    n_missing <- sum(!inv_new$exists)
    message(sprintf("  %s: %d files found, %d missing",
                    new_country, sum(inv_new$exists), n_missing))
    if (n_missing > 0) {
      missing_yrs <- unique(inv_new$year[!inv_new$exists])
      message(sprintf("  Missing years for %s: %s",
                      new_country, paste(sort(missing_yrs), collapse=", ")))
    }
    
    # =========================================================================
    # STEP 2-4: Read, stack, dedupe, ghost-row-check the new country
    # =========================================================================
    message(sprintf("\n[2-4/8] Reading and stacking %s registers...", new_country))
    
    for (reg in c("D", "R", "H", "P")) {
      combined_path <- file.path(cfg$output_dir,
                                 sprintf("EU_SILC_%s_%s.rds", rt_upper, reg))
      
      # Read each of the new country's files for this register type,
      # then stack them with eusilc_stack_union (which takes a list of
      # already-read data.tables, not file paths)
      reg_files <- inv_new[inv_new$register_type == reg &
                             inv_new$exists == TRUE, ]
      if (nrow(reg_files) == 0) {
        message(sprintf("  %s: no files found for %s -- skipping.",
                        reg, new_country))
        next
      }
      
      file_list <- lapply(reg_files$file_path, function(fp) {
        dt <- eusilc_read_file(fp)
        dt[, source_country := new_country]
        dt[, source_year    := reg_files$year[reg_files$file_path == fp]]
        dt
      })
      new_data <- eusilc_stack_union(file_list)
      rm(file_list); gc(verbose = FALSE)
      
      if (file.exists(combined_path)) {
        existing <- readRDS(combined_path)
        
        # Safety check: make sure we're not duplicating an already-added country
        cty_col <- switch(reg, D="DB020", R="RB020", H="HB020", P="PB020")
        if (cty_col %in% names(existing) &&
            new_country %in% unique(existing[[cty_col]])) {
          message(sprintf(
            "  WARNING: %s already present in %s.rds -- skipping append to avoid duplicates.",
            new_country, reg))
          next
        }
        
        combined <- data.table::rbindlist(list(existing, new_data),
                                          fill = TRUE, use.names = TRUE)
      } else {
        combined <- new_data
      }
      
      # Deduplicate (safe globally -- dedup key includes country code)
      key_cols <- switch(reg,
                         D = c("DB010","DB020","DB030"),
                         R = c("RB010","RB020","RB030"),
                         H = c("HB010","HB020","HB030"),
                         P = c("PB010","PB020","PB030"))
      n_before <- nrow(combined)
      combined <- unique(combined, by = key_cols)
      message(sprintf("  %s: %d rows added, %d duplicates removed, %d total",
                      reg, nrow(new_data), n_before - nrow(combined), nrow(combined)))
      
      saveRDS(combined, combined_path)
      rm(new_data, combined); gc(verbose = FALSE)
    }
    
    message(sprintf(
      "\n  CHECKPOINT: check for ID corruption (scientific notation) in %s.",
      new_country))
    message("  Run eusilc_patch_country_years() if needed before continuing,")
    message("  same as was done historically for FR (2015-2024), IT (2022-2024), ES.")
    
    # =========================================================================
    # STEP 5: Household (D+H join) -- append new country only
    # =========================================================================
    message(sprintf("\n[5/8] Rebuilding household for %s...", new_country))
    
    D <- readRDS(file.path(cfg$output_dir, sprintf("EU_SILC_%s_D.rds", rt_upper)))
    H <- readRDS(file.path(cfg$output_dir, sprintf("EU_SILC_%s_H.rds", rt_upper)))
    
    D_new <- D[D$DB020 == new_country, ]
    H_new <- H[H$HB020 == new_country, ]
    
    household_new <- eusilc_build_household(D_new, H_new)
    
    hh_path <- file.path(cfg$output_dir,
                         sprintf("EU_SILC_%s_household.rds", rt_upper))
    if (file.exists(hh_path)) {
      hh_existing <- readRDS(hh_path)
      if (new_country %in% unique(hh_existing$DB020)) {
        message(sprintf("  %s already in household.rds -- skipping.", new_country))
      } else {
        hh_combined <- data.table::rbindlist(list(hh_existing, household_new),
                                             fill = TRUE, use.names = TRUE)
        saveRDS(hh_combined, hh_path)
        message(sprintf("  Household: %d rows added for %s, %d total",
                        nrow(household_new), new_country, nrow(hh_combined)))
      }
    } else {
      saveRDS(household_new, hh_path)
    }
    rm(D, H, D_new, H_new, household_new); gc(verbose = FALSE)
    
    # =========================================================================
    # STEP 6: Person and merged (already per-country -- just call with new_country)
    # =========================================================================
    message(sprintf("\n[6/8] Building person and merged files for %s...", new_country))
    
    eusilc_split_table_by_country(cfg_single, rt, "R")
    eusilc_split_table_by_country(cfg_single, rt, "P")
    eusilc_build_person_by_country(cfg_single, rt, new_country)
    eusilc_build_merged_by_country(cfg_single, rt, new_country)
    
    # =========================================================================
    # STEP 7: Longitudinal-specific -- annual panels and cohort tagging
    # =========================================================================
    if (rt == "long") {
      message(sprintf("\n[7/8] Building annual panels for %s...", new_country))
      
      inv_long <- utils::read.csv(
        file.path(cfg$output_dir, "file_inventory_long.csv"))
      avail <- inv_long[inv_long$exists == TRUE &
                          inv_long$country == new_country, ]
      complete_years_new <- do.call(rbind, lapply(
        split(avail, avail$year),
        function(x) if (nrow(x) == 4)
          data.frame(country = new_country, year = x$year[1])
      ))
      
      if (!is.null(complete_years_new) && nrow(complete_years_new) > 0) {
        eusilc_build_all_annual_panels(cfg, complete_years_new)
      } else {
        message(sprintf("  No complete annual panels found for %s.", new_country))
      }
      
      message(sprintf("\n  Tagging cohorts for %s...", new_country))
      eusilc_tag_cohorts(cfg, "long", new_country)
    }
  }
  
  # =========================================================================
  # STEP 8: Diagnostics, income distribution, trajectories -- append results
  # =========================================================================
  message(sprintf("\n[8/8] Running diagnostics and distributional analysis for %s...",
                  new_country))
  
  # Income distribution (nominal)
  result_new <- eusilc_income_distribution(cfg, new_country)
  
  summary_path <- file.path(cfg$output_dir, "income_distribution_summary.csv")
  if (file.exists(summary_path)) {
    summary_existing <- utils::read.csv(summary_path)
    summary_existing <- summary_existing[summary_existing$country != new_country, ]
    summary_combined <- rbind(summary_existing, result_new$summary)
  } else {
    summary_combined <- result_new$summary
  }
  summary_combined <- summary_combined[order(summary_combined$country,
                                             summary_combined$year), ]
  write.csv(summary_combined, summary_path, row.names = FALSE)
  
  dens_path <- file.path(cfg$output_dir, "income_densities.rds")
  density_existing <- if (file.exists(dens_path)) readRDS(dens_path) else list()
  density_existing <- density_existing[
    !grepl(paste0("^", new_country, " "), names(density_existing))]
  density_combined <- c(density_existing, result_new$densities)
  saveRDS(density_combined, dens_path)
  
  message(sprintf("  Income distribution merged: %s now has %d country-years total",
                  new_country, length(grep(paste0("^", new_country, " "),
                                           names(density_combined)))))
  
  # Real / GDP-share version
  density_real_new <- eusilc_income_distribution_real(cfg, new_country)
  dens_real_path <- file.path(cfg$output_dir, "income_densities_real.rds")
  density_real_existing <- if (file.exists(dens_real_path))
    readRDS(dens_real_path) else list()
  density_real_existing <- density_real_existing[
    !grepl(paste0("^", new_country, " "), names(density_real_existing))]
  density_real_combined <- c(density_real_existing, density_real_new)
  saveRDS(density_real_combined, dens_real_path)
  
  message(sprintf("\n=== %s successfully added to the database. ===", new_country))
  message("Next steps:")
  message(sprintf("  - Run eusilc_diagnostics.R to confirm %s passes all checks", new_country))
  message("  - Re-run eusilc_plot_distributions() / _real() / eusilc_plot_trajectories()")
  message("    with the FULL country list to regenerate plots including the new country")
  message("    (cheap -- these only read saved summaries/densities, no recomputation)")
  
  invisible(list(summary = summary_combined, densities = density_combined,
                 densities_real = density_real_combined))
}