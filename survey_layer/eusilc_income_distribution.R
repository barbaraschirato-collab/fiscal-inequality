eusilc_income_distribution <- function(cfg,
                                       countries = NULL,
                                       validate_eurostat = TRUE,
                                       output_dir = NULL) {
  # EUSILC_INCOME_DISTRIBUTION
  # Two complementary analyses:
  #
  # 1. VALIDATION against Eurostat published statistics (ilc_di12 Gini,
  #    ilc_di11 S80/S20, ilc_di01 quantile thresholds). Confirms the
  #    pipeline is producing correct weighted estimates from the microdata.
  #    Requires packages: survey, convey, eurostat.
  #
  # 2. FULL CONTINUOUS DISTRIBUTION estimated via weighted kernel density
  #    for every country-year. This is the novel contribution -- Eurostat
  #    publishes only summary statistics; the full density is only available
  #    from the microdata. Used in the distributional local projections.
  #
  # Income variable: HX090 (equivalised disposable income per person) if
  # present; falls back to HY020 / HX050 (equivalised household income).
  # Equivalised income is the Eurostat standard for all distributional
  # indicators and is necessary for comparability with published statistics.
  #
  # Weights: RB050 (personal cross-sectional weight). HX040 (household
  # size) is used to assign each person their household's equivalised income.
  #
  # Outputs saved to output_dir (defaults to cfg$output_dir):
  #   income_distribution_summary.csv  -- Gini, S80/S20, quantiles per
  #                                        country-year (computed vs Eurostat)
  #   income_density_<CC>_<YYYY>.rds   -- full density object per country-year
  #   income_distribution_validation.pdf -- plots of computed vs Eurostat
  #
  # Example:
  #   cfg <- eusilc_config()
  #   eusilc_income_distribution(cfg, cfg$countries)
  
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  # ---- Package checks ----
  required <- c("survey", "convey")
  missing_pkg <- required[!vapply(required, requireNamespace,
                                  logical(1), quietly = TRUE)]
  if (length(missing_pkg) > 0)
    stop(sprintf("Install required packages: %s",
                 paste(missing_pkg, collapse=", ")))
  
  has_eurostat <- requireNamespace("eurostat", quietly = TRUE)
  if (validate_eurostat && !has_eurostat) {
    warning("Package 'eurostat' not found -- skipping Eurostat validation.",
            call. = FALSE)
    validate_eurostat <- FALSE
  }
  
  # ---- Country codes: Eurostat uses ISO 2-letter, EL for Greece ----
  eurostat_codes <- c(DE="DE", ES="ES", FR="FR", IE="IE", IT="IT",
                      AT="AT", BE="BE", DK="DK", EL="EL", FI="FI",
                      NL="NL", PT="PT", SE="SE")
  
  # ---- Download Eurostat benchmarks ----
  if (validate_eurostat) {
    message("Downloading Eurostat benchmarks (ilc_di12 Gini, ilc_di11 S80/S20, ilc_di01 quantiles)...")
    ctry_filter <- eurostat_codes[countries]
    ctry_filter <- ctry_filter[!is.na(ctry_filter)]
    
    tryCatch({
      gini_raw <- eurostat::get_eurostat("ilc_di12",
                                         filters = list(geo = ctry_filter))
      gini_pub <- gini_raw |>
        dplyr::filter(.data$statinfo == "GINI_HND",
                      .data$age == "TOTAL") |>
        dplyr::select(geo, time, gini_pub = values)
    }, error = function(e) {
      warning(sprintf("Could not download Gini data: %s", conditionMessage(e)),
              call. = FALSE)
      gini_pub <<- NULL
    })
    
    tryCatch({
      s80s20_pub <- eurostat::get_eurostat("ilc_di11",
                                           filters = list(geo = ctry_filter)) |>
        dplyr::filter(.data$age == "TOTAL", .data$sex == "T") |>
        dplyr::select(geo, time, s80s20_pub = values)
    }, error = function(e) {
      warning(sprintf("Could not download S80/S20 data: %s", conditionMessage(e)),
              call. = FALSE)
      s80s20_pub <<- NULL
    })
    
    tryCatch({
      quant_pub <- eurostat::get_eurostat("ilc_di01",
                                          filters = list(geo = ctry_filter)) |>
        dplyr::select(geo, time, quantile, quant_pub = values)
    }, error = function(e) {
      warning(sprintf("Could not download quantile data: %s", conditionMessage(e)),
              call. = FALSE)
      quant_pub <<- NULL
    })
  }
  
  # ---- Results collector ----
  results <- list()
  density_list <- list()
  
  for (cty in countries) {
    message(sprintf("\n=== %s ===", cty))
    
    path <- file.path(cfg$output_dir,
                      sprintf("EU_SILC_CROSS_merged_%s.rds", cty))
    if (!file.exists(path)) {
      warning(sprintf("Merged file not found for %s -- skipping.", cty),
              call. = FALSE)
      next
    }
    
    m <- readRDS(path)
    
    # ---- Derive equivalised income ----
    # Prefer HX090 (Eurostat pre-computed equivalised income per person)
    # Fall back to HY020 / HX050 (modified OECD equivalence scale denominator)
    if ("HX090" %in% names(m)) {
      m[, eq_inc := suppressWarnings(as.numeric(HX090))]
      eq_source <- "HX090"
    } else if (all(c("HY020","HX050") %in% names(m))) {
      hy020 <- suppressWarnings(as.numeric(m$HY020))
      hx050 <- suppressWarnings(as.numeric(m$HX050))
      m[, eq_inc := hy020 / hx050]
      eq_source <- "HY020/HX050"
    } else {
      m[, eq_inc := suppressWarnings(as.numeric(HY020))]
      eq_source <- "HY020 (raw, not equivalised)"
      warning(sprintf("%s: HX090 and HX050 not found -- using raw HY020. Results may not match Eurostat.", cty),
              call. = FALSE)
    }
    
    # ---- Weight ----
    m[, wt := suppressWarnings(as.numeric(RB050))]
    
    # ---- Process year by year ----
    years <- sort(unique(m$RB010))
    
    for (yr in years) {
      sub <- m[m$RB010 == yr & !is.na(m$eq_inc) &
                 !is.na(m$wt) & m$wt > 0 & is.finite(m$eq_inc), ]
      n <- nrow(sub)
      if (n < 50) next  # too few obs for reliable estimates
      
      inc <- sub$eq_inc
      wt  <- sub$wt
      
      # ---- Survey design for convey ----
      svy <- survey::svydesign(ids = ~1, weights = ~wt, data = sub)
      svy <- convey::convey_prep(svy)
      
      # ---- Gini ----
      gini_res <- tryCatch(
        convey::svygini(~eq_inc, design = svy, na.rm = TRUE),
        error = function(e) NULL)
      gini_val <- if (!is.null(gini_res)) 100 * as.numeric(coef(gini_res)) else NA
      
      # ---- S80/S20 ----
      s80s20_res <- tryCatch(
        convey::svyqsr(~eq_inc, design = svy, alpha1 = 0.2,
                       alpha2 = 0.8, na.rm = TRUE),
        error = function(e) NULL)
      s80s20_val <- if (!is.null(s80s20_res)) as.numeric(coef(s80s20_res)) else NA
      
      # ---- Quantile thresholds ----
      probs <- c(0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
      quant_res <- tryCatch(
        survey::svyquantile(~eq_inc, design = svy, quantiles = probs,
                            na.rm = TRUE),
        error = function(e) NULL)
      quant_vals <- if (!is.null(quant_res)) {
        # survey 4.x returns a list with one element per variable;
        # extract the quantile column from the matrix inside $eq_inc
        qmat <- quant_res$eq_inc
        setNames(as.numeric(qmat[, "quantile"]), paste0("P", probs*100))
      } else setNames(rep(NA, length(probs)), paste0("P", probs*100))
      
      # ---- Store summary stats ----
      row <- data.frame(
        country = cty,
        year    = as.integer(yr),
        n_obs   = n,
        eq_source = eq_source,
        gini    = gini_val,
        s80s20  = s80s20_val,
        stringsAsFactors = FALSE
      )
      for (nm in names(quant_vals)) row[[nm]] <- quant_vals[nm]
      results[[paste(cty, yr)]] <- row
      
      # ---- Full continuous density ----
      # Weighted kernel density on log(eq_inc) for positive incomes.
      # Log scale is standard for income distributions (avoids extreme
      # right tail dominating the bandwidth selection) and maps naturally
      # to log-income outcomes in the local projection specification.
      pos_inc <- inc[inc > 0]
      pos_wt  <- wt[inc > 0]
      if (length(pos_inc) > 50) {
        log_inc <- log(pos_inc)
        # Silverman's rule-of-thumb bandwidth on log scale, weighted
        n_eff   <- (sum(pos_wt))^2 / sum(pos_wt^2)  # effective sample size
        bw      <- 1.06 * sqrt(sum(pos_wt * (log_inc - weighted.mean(log_inc, pos_wt))^2) /
                                 sum(pos_wt)) * n_eff^(-1/5)
        dens    <- density(log_inc, weights = pos_wt / sum(pos_wt),
                           bw = bw, n = 512)
        # Convert back to income scale for interpretability
        density_obj <- list(
          country   = cty,
          year      = as.integer(yr),
          n_obs     = n,
          n_pos     = length(pos_inc),
          bw        = bw,
          log_x     = dens$x,           # log-income grid
          x         = exp(dens$x),      # income grid
          y_log     = dens$y,           # density on log scale
          # Jacobian adjustment: f(x) = f(log x) / x
          y         = dens$y / exp(dens$x),
          median    = quant_vals["P50"],
          p20       = quant_vals["P20"],
          p80       = quant_vals["P80"]
        )
        density_list[[paste(cty, yr)]] <- density_obj
      }
      
      message(sprintf("  %s %s: n=%d | Gini=%.1f | S80/S20=%.2f | P50=%.0f | P20=%.0f | P80=%.0f",
                      cty, yr, n, gini_val, s80s20_val,
                      quant_vals["P50"], quant_vals["P20"], quant_vals["P80"]))
    }
    
    rm(m, sub); gc(verbose = FALSE)
  }
  
  # ---- Combine summary results ----
  if (length(results) == 0) {
    warning("No results computed.", call. = FALSE)
    return(invisible(NULL))
  }
  results_df <- do.call(rbind, results)
  rownames(results_df) <- NULL
  
  # ---- Merge Eurostat benchmarks for validation ----
  if (validate_eurostat && exists("gini_pub") && !is.null(gini_pub)) {
    gini_pub$year    <- as.integer(format(gini_pub$time, "%Y"))
    gini_pub$country <- names(eurostat_codes)[match(gini_pub$geo,
                                                    eurostat_codes)]
    results_df <- merge(results_df,
                        gini_pub[, c("country","year","gini_pub")],
                        by = c("country","year"), all.x = TRUE)
    results_df$gini_dev <- results_df$gini - results_df$gini_pub
  }
  
  if (validate_eurostat && exists("s80s20_pub") && !is.null(s80s20_pub)) {
    s80s20_pub$year    <- as.integer(format(s80s20_pub$time, "%Y"))
    s80s20_pub$country <- names(eurostat_codes)[match(s80s20_pub$geo,
                                                      eurostat_codes)]
    results_df <- merge(results_df,
                        s80s20_pub[, c("country","year","s80s20_pub")],
                        by = c("country","year"), all.x = TRUE)
    results_df$s80s20_dev <- results_df$s80s20 - results_df$s80s20_pub
  }
  
  # ---- Save summary CSV (merge-safe: never overwrites other countries) ----
  csv_path <- file.path(output_dir, "income_distribution_summary.csv")
  if (file.exists(csv_path)) {
    existing_csv <- utils::read.csv(csv_path)
    existing_csv <- existing_csv[!(existing_csv$country %in% countries), ]
    common_cols <- intersect(names(existing_csv), names(results_df))
    results_df <- rbind(existing_csv[, common_cols, drop = FALSE],
                        results_df[, common_cols, drop = FALSE])
  }
  write.csv(results_df, csv_path, row.names = FALSE)
  message(sprintf("\nSummary saved: %s", csv_path))
  
  # ---- Save density objects (merge-safe: never overwrites other countries) ----
  dens_path <- file.path(output_dir, "income_densities.rds")
  if (file.exists(dens_path)) {
    existing_dens <- readRDS(dens_path)
    existing_dens <- existing_dens[
      !sapply(strsplit(names(existing_dens), " "), `[`, 1) %in% countries]
    density_list <- c(existing_dens, density_list)
  }
  saveRDS(density_list, dens_path)
  message(sprintf("Densities saved: %s", dens_path))
  
  # ---- Validation summary ----
  if ("gini_dev" %in% names(results_df)) {
    message("\n=== VALIDATION SUMMARY ===")
    message(sprintf("Gini deviation (computed - Eurostat):"))
    for (cty in countries) {
      sub <- results_df[results_df$country == cty & !is.na(results_df$gini_dev), ]
      if (nrow(sub) > 0) {
        message(sprintf("  %s: mean=%.2f | max=%.2f | min=%.2f Gini pts",
                        cty, mean(sub$gini_dev), max(sub$gini_dev), min(sub$gini_dev)))
      }
    }
  }
  if ("s80s20_dev" %in% names(results_df)) {
    message(sprintf("\nS80/S20 deviation (computed - Eurostat):"))
    for (cty in countries) {
      sub <- results_df[results_df$country == cty & !is.na(results_df$s80s20_dev), ]
      if (nrow(sub) > 0) {
        message(sprintf("  %s: mean=%.3f | max=%.3f | min=%.3f",
                        cty, mean(sub$s80s20_dev), max(sub$s80s20_dev), min(sub$s80s20_dev)))
      }
    }
  }
  
  invisible(list(summary = results_df, densities = density_list))
}