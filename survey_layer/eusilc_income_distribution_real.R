eusilc_income_distribution_real <- function(cfg, countries = NULL,
                                            base_year = 2015,
                                            output_dir = NULL) {
  # EUSILC_INCOME_DISTRIBUTION_REAL
  # Re-expresses income densities (built by eusilc_income_distribution())
  # in two additional ways that strip out general price/economic growth,
  # so that distributional changes over time reflect compositional and
  # policy effects rather than inflation or GDP growth:
  #
  # 1. REAL TERMS: nominal income deflated by national HICP (base year
  #    rebased to 100 in `base_year`). Answers "did purchasing power
  #    change". Standard approach for welfare comparisons over time.
  #
  # 2. GDP-NORMALISED: nominal income divided by national GDP per capita
  #    in the same year. Answers "did this household's position relative
  #    to the size of the national economy change" -- nets out both
  #    inflation AND real growth, isolating purely distributional shifts.
  #    A household whose income grows exactly with GDP per capita shows
  #    no change on this scale, even though their real income rose.
  #
  # REQUIRES: income_densities.rds and income_distribution_summary.csv
  # already built by eusilc_income_distribution().
  #
  # Saves: income_densities_real.rds (with x_real, y_real, x_gdpshare,
  #        y_gdpshare added to each density object)
  #
  # Example:
  #   cfg <- eusilc_config()
  #   eusilc_income_distribution_real(cfg, cfg$countries)
  
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  if (!requireNamespace("eurostat", quietly = TRUE))
    stop("Install eurostat: install.packages('eurostat')")
  
  # Country codes: EU-SILC country codes match Eurostat geo codes directly,
  # so build the lookup dynamically from cfg$countries rather than a
  # hardcoded list (which previously omitted newly-added countries).
  eurostat_codes <- stats::setNames(cfg$countries, cfg$countries)
  ctry_filter <- eurostat_codes[countries]
  ctry_filter <- ctry_filter[!is.na(ctry_filter)]
  
  # ---- Download HICP (annual average index, base varies by vintage) ----
  message("Downloading HICP (prc_hicp_aind)...")
  hicp_raw <- eurostat::get_eurostat("prc_hicp_aind",
                                     filters = list(geo = ctry_filter))
  message(sprintf("  Columns: %s", paste(names(hicp_raw), collapse=", ")))
  
  # Filter to all-items HICP, index unit
  hicp <- hicp_raw[hicp_raw$coicop == "CP00" &
                     hicp_raw$unit == "INX_A_AVG", ]
  hicp <- as.data.frame(hicp)  # force data.frame -- tibble subsetting
  # can silently return numeric(0) on scalar
  # comparisons like sub$year == base_year
  hicp$year <- as.integer(format(hicp$time, "%Y"))
  hicp$country <- names(eurostat_codes)[match(hicp$geo, eurostat_codes)]
  
  # Rebase to base_year = 100 per country
  hicp_clean <- data.frame()
  for (cty in countries) {
    sub <- hicp[hicp$country == cty, c("year","values")]
    base_val <- sub$values[sub$year == base_year]
    if (length(base_val) == 0 || is.na(base_val)) {
      warning(sprintf("%s: no HICP value for base year %d -- skipping deflation.",
                      cty, base_year), call. = FALSE)
      next
    }
    sub$hicp_rebased <- 100 * sub$values / base_val
    sub$country <- cty
    hicp_clean <- rbind(hicp_clean, sub)
  }
  message(sprintf("HICP rebased to %d=100 for %d country-years",
                  base_year, nrow(hicp_clean)))
  
  # ---- Download GDP per capita (current prices, national currency) ----
  message("\nDownloading GDP per capita (nama_10_pc)...")
  gdp_raw <- tryCatch(
    eurostat::get_eurostat("nama_10_pc",
                           filters = list(geo = ctry_filter,
                                          na_item = "B1GQ",
                                          unit = "CP_EUR_HAB")),  # current prices, euro per capita
    error = function(e) {
      warning(sprintf("Could not download GDP per capita: %s",
                      conditionMessage(e)), call. = FALSE)
      NULL
    })
  
  gdp_clean <- NULL
  if (!is.null(gdp_raw)) {
    gdp_clean <- gdp_raw[, c("geo","time","values")]
    gdp_clean$year <- as.integer(format(gdp_clean$time, "%Y"))
    gdp_clean$country <- names(eurostat_codes)[match(gdp_clean$geo,
                                                     eurostat_codes)]
    gdp_clean$gdp_pc <- gdp_clean$values
    message(sprintf("GDP per capita downloaded for %d country-years",
                    nrow(gdp_clean)))
  }
  
  # ---- Load existing nominal densities ----
  density_list <- readRDS(file.path(output_dir, "income_densities.rds"))
  
  density_list_real <- list()
  
  for (key in names(density_list)) {
    d <- density_list[[key]]
    cty <- d$country
    yr  <- d$year
    
    hicp_val <- hicp_clean$hicp_rebased[hicp_clean$country == cty &
                                          hicp_clean$year == yr]
    gdp_val  <- if (!is.null(gdp_clean))
      gdp_clean$gdp_pc[gdp_clean$country == cty & gdp_clean$year == yr]
    else numeric(0)
    
    d$hicp_index <- if (length(hicp_val) > 0) hicp_val else NA
    d$gdp_pc     <- if (length(gdp_val)  > 0) gdp_val  else NA
    
    # ---- Real terms: deflate by HICP ----
    if (!is.na(d$hicp_index)) {
      deflator <- d$hicp_index / 100
      d$x_real <- d$x / deflator
      # density transforms inversely: f_real(x_real) = f(x) * deflator
      d$y_real <- d$y * deflator
      d$median_real <- d$median / deflator
      d$p20_real    <- d$p20 / deflator
      d$p80_real    <- d$p80 / deflator
    }
    
    # ---- GDP-normalised: express as % of GDP per capita ----
    if (!is.na(d$gdp_pc) && d$gdp_pc > 0) {
      d$x_gdpshare <- d$x / d$gdp_pc       # income as multiple of GDP/capita
      d$y_gdpshare <- d$y * d$gdp_pc       # density transforms inversely
      d$median_gdpshare <- d$median / d$gdp_pc
      d$p20_gdpshare    <- d$p20 / d$gdp_pc
      d$p80_gdpshare    <- d$p80 / d$gdp_pc
    }
    
    density_list_real[[key]] <- d
  }
  
  out_path <- file.path(output_dir, "income_densities_real.rds")
  if (file.exists(out_path)) {
    existing_all <- readRDS(out_path)
    # Drop any keys for the countries just computed (in case of re-run),
    # then merge in the freshly computed ones -- never touches other
    # countries' entries.
    existing_all <- existing_all[
      !sapply(strsplit(names(existing_all), " "), `[`, 1) %in% countries]
    density_list_real <- c(existing_all, density_list_real)
  }
  saveRDS(density_list_real, out_path)
  message(sprintf("\nSaved: %s", out_path))
  
  # ---- Quick summary: how much does deflation matter ----
  message("\n=== Deflation impact summary (median income) ===")
  for (cty in countries) {
    cty_keys <- names(density_list_real)[
      grepl(paste0("^", cty, " "), names(density_list_real))]
    if (length(cty_keys) == 0) next
    
    first_yr <- min(sapply(density_list_real[cty_keys], function(d) d$year))
    last_yr  <- max(sapply(density_list_real[cty_keys], function(d) d$year))
    
    d_first <- density_list_real[[paste(cty, first_yr)]]
    d_last  <- density_list_real[[paste(cty, last_yr)]]
    
    if (!is.null(d_first) && !is.null(d_last)) {
      nom_growth <- 100 * (d_last$median / d_first$median - 1)
      real_growth <- if (!is.null(d_last$median_real) && !is.null(d_first$median_real))
        100 * (d_last$median_real / d_first$median_real - 1) else NA
      gdp_growth <- if (!is.null(d_last$median_gdpshare) && !is.null(d_first$median_gdpshare))
        100 * (d_last$median_gdpshare / d_first$median_gdpshare - 1) else NA
      
      message(sprintf(
        "  %s %d->%d: nominal %+.1f%% | real %+.1f%% | vs GDP/capita %+.1f%%",
        cty, first_yr, last_yr, nom_growth, real_growth, gdp_growth))
    }
  }
  
  invisible(density_list_real)
}