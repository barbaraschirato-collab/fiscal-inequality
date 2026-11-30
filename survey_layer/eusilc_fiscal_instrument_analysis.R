eusilc_fiscal_instrument_analysis <- function(cfg,
                                              fiscal_dataset_path,
                                              summary_df,
                                              density_list_real,
                                              countries = NULL,
                                              output_dir = NULL) {
  # EUSILC_FISCAL_INSTRUMENT_ANALYSIS
  # Three complementary analyses using the AFG-extended fiscal dataset
  # (Fiscal_Dataset_1994_2024_Extended.xlsx) merged with income distribution
  # statistics already computed by eusilc_income_distribution() /
  # eusilc_income_distribution_real().
  #
  # 1. TAX-BASED vs SPENDING-BASED consolidation composition: for each
  #    consolidation year (net impulse > 0), classify the plan as tax-based
  #    or spending-based depending on which side of the AFG Category
  #    classification dominates the net impulse, then compare mean Gini/
  #    S80S20 between the two plan types.
  #
  # 2. DECILE-LEVEL DISTRIBUTIONAL INCIDENCE: mean growth rate of each
  #    income decile (P10...P90, real terms) during consolidation vs
  #    expansion years, per country -- tests whether consolidations are
  #    progressive or regressive in incidence.
  #
  # 3. CONSOLIDATION INTENSITY vs GINI CHANGE: scatter of net fiscal
  #    impulse (% of GDP) against the contemporaneous year-on-year change
  #    in Gini, pooled across all country-years and separately by country.
  #
  # AFG CATEGORY -> TAX/SPEND MAPPING (per user-supplied table; a few codes
  # appearing ambiguously in the source LaTeX table were resolved to their
  # standard macro-fiscal classification -- see comments below):
  #   Spending: CONS, INV, SAL, RD, OTHEX, NYCEX, FCPO, FIRSUB, OTHSS,
  #             OTSUB, EDU, HLT, PENS, UNEM
  #   Taxes:    CDT, INDT, NYCPC, OTHTX, PIDT, PROPCP, PROPNYC, TCDCP,
  #             TCDNYC, TCDPT, TCDIND, NYCTX, PROPPT
  #
  # Outputs saved to output_dir:
  #   fiscal_instrument_gini_comparison.csv
  #   decile_incidence_by_regime.csv
  #   consolidation_intensity_gini_plots.pdf
  #
  # Example:
  #   result <- eusilc_fiscal_instrument_analysis(cfg,
  #     "/mnt/user-data/uploads/Fiscal_Dataset_1994_2024_Extended.xlsx",
  #     summary_df, density_list_real, cfg$countries)
  
  if (!requireNamespace("readxl", quietly = TRUE))
    stop("Install readxl: install.packages('readxl')")
  if (!requireNamespace("ggplot2", quietly = TRUE))
    stop("Install ggplot2: install.packages('ggplot2')")
  
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(output_dir)) output_dir <- cfg$output_dir
  
  country_map <- c(ITA="IT", FRA="FR", ESP="ES", DEU="DE", IRL="IE", PRT="PT")
  
  # ---- Tax/Spend classification ----
  spend_codes <- c("CONS","INV","SAL","RD","OTHEX","NYCEX","FCPO","FIRSUB",
                   "OTHSS","OTSUB","EDU","HLT","PENS","UNEM")
  tax_codes   <- c("CDT","INDT","NYCPC","OTHTX","PIDT","PROPCP","PROPNYC",
                   "TCDCP","TCDNYC","TCDPT","TCDIND","NYCTX","PROPPT")
  
  # ---- Load fiscal dataset ----
  message("Loading fiscal dataset...")
  fd <- readxl::read_excel(fiscal_dataset_path, sheet = "Data", guess_max = 1e6)
  fd$country <- country_map[fd$Country]
  fd <- fd[!is.na(fd$country) & fd$country %in% countries, ]
  fd <- fd[fd$Year >= 2004, ]
  
  fd$side <- ifelse(fd$Category %in% spend_codes, "Spending",
                    ifelse(fd$Category %in% tax_codes, "Tax", NA))
  n_unclassified <- sum(is.na(fd$side))
  if (n_unclassified > 0) {
    unclass_codes <- unique(fd$Category[is.na(fd$side)])
    warning(sprintf(
      "%d rows (%d categories: %s) not in the Tax/Spend mapping -- excluded from composition split.",
      n_unclassified, length(unclass_codes), paste(unclass_codes, collapse=", ")),
      call. = FALSE)
  }
  
  # ---- Aggregate to country-year level: net impulse, tax share, spend share ----
  agg <- stats::aggregate(`Impact t` ~ country + Year, data = fd, FUN = sum)
  names(agg) <- c("country", "year", "net_impulse")
  
  tax_agg <- stats::aggregate(`Impact t` ~ country + Year, 
                              data = fd[!is.na(fd$side) & fd$side == "Tax", ],
                              FUN = sum)
  names(tax_agg) <- c("country", "year", "tax_impulse")
  
  spend_agg <- stats::aggregate(`Impact t` ~ country + Year,
                                data = fd[!is.na(fd$side) & fd$side == "Spending", ],
                                FUN = sum)
  names(spend_agg) <- c("country", "year", "spend_impulse")
  
  fiscal_yr <- merge(agg, tax_agg, by = c("country","year"), all.x = TRUE)
  fiscal_yr <- merge(fiscal_yr, spend_agg, by = c("country","year"), all.x = TRUE)
  fiscal_yr$tax_impulse   <- ifelse(is.na(fiscal_yr$tax_impulse), 0, fiscal_yr$tax_impulse)
  fiscal_yr$spend_impulse <- ifelse(is.na(fiscal_yr$spend_impulse), 0, fiscal_yr$spend_impulse)
  
  # Plan classification: dominant side by absolute magnitude, only for
  # consolidation years (net_impulse > 0, rounded to avoid numerical noise)
  fiscal_yr$net_impulse_r <- round(fiscal_yr$net_impulse, 6)
  fiscal_yr$is_consolidation <- fiscal_yr$net_impulse_r > 0
  fiscal_yr$plan_type <- ifelse(
    !fiscal_yr$is_consolidation, "Expansion/Other",
    ifelse(abs(fiscal_yr$tax_impulse) >= abs(fiscal_yr$spend_impulse),
           "Tax-based", "Spending-based"))
  
  # =========================================================================
  # ANALYSIS 1: Tax-based vs Spending-based Gini/S80S20 comparison
  # =========================================================================
  message("\n=== ANALYSIS 1: Tax-based vs Spending-based consolidation ===")
  
  merged1 <- merge(fiscal_yr, summary_df[, c("country","year","gini","s80s20")],
                   by = c("country","year"), all.x = TRUE)
  
  comp1 <- do.call(rbind, lapply(split(merged1, merged1$plan_type), function(df) {
    data.frame(
      plan_type = df$plan_type[1],
      n_years   = nrow(df),
      mean_impulse_pctgdp = NA,  # not GDP-normalised here, raw billions
      mean_gini   = mean(df$gini, na.rm = TRUE),
      mean_s80s20 = mean(df$s80s20, na.rm = TRUE),
      stringsAsFactors = FALSE
    )
  }))
  comp1 <- comp1[order(comp1$plan_type), ]
  print(comp1)
  
  # Per-country breakdown too
  comp1_by_cty <- do.call(rbind, lapply(
    split(merged1[merged1$is_consolidation, ],
          list(merged1$country[merged1$is_consolidation],
               merged1$plan_type[merged1$is_consolidation])),
    function(df) {
      if (nrow(df) == 0) return(NULL)
      data.frame(
        country = df$country[1], plan_type = df$plan_type[1],
        n_years = nrow(df),
        mean_gini = mean(df$gini, na.rm=TRUE),
        mean_s80s20 = mean(df$s80s20, na.rm=TRUE),
        stringsAsFactors = FALSE)
    }))
  comp1_by_cty <- comp1_by_cty[order(comp1_by_cty$country, comp1_by_cty$plan_type), ]
  
  message("\nBy country:")
  print(comp1_by_cty)
  
  write.csv(comp1_by_cty,
            file.path(output_dir, "fiscal_instrument_gini_comparison.csv"),
            row.names = FALSE)
  
  # =========================================================================
  # ANALYSIS 2: Decile-level distributional incidence
  # =========================================================================
  message("\n=== ANALYSIS 2: Decile-level incidence (real terms) ===")
  
  # Build decile trajectory table from density objects (need P10...P90;
  # density objects currently store P20/P50/P80 medians only, so recompute
  # deciles directly from summary_df quantile columns if present, else skip)
  decile_cols <- paste0("P", seq(10, 90, 10))
  available_deciles <- decile_cols[decile_cols %in% names(summary_df)]
  
  if (length(available_deciles) < 3) {
    message("  Fewer than 3 decile columns found in summary_df -- using P20/P50/P80 only.")
    available_deciles <- intersect(c("P20","P50","P80"), names(summary_df))
  }
  
  decile_results <- list()
  for (cty in countries) {
    sub <- summary_df[summary_df$country == cty, c("year", available_deciles)]
    sub <- sub[order(sub$year), ]
    
    fiscal_cty <- fiscal_yr[fiscal_yr$country == cty, c("year","is_consolidation")]
    sub <- merge(sub, fiscal_cty, by = "year", all.x = TRUE)
    sub$is_consolidation[is.na(sub$is_consolidation)] <- FALSE
    
    for (dcol in available_deciles) {
      sub[[paste0("g_", dcol)]] <- c(NA, diff(log(sub[[dcol]])))
    }
    
    for (regime in c(TRUE, FALSE)) {
      rsub <- sub[sub$is_consolidation == regime, ]
      if (nrow(rsub) == 0) next
      row <- data.frame(
        country = cty,
        regime = if (regime) "Consolidation" else "Expansion/Other",
        n_years = nrow(rsub),
        stringsAsFactors = FALSE
      )
      for (dcol in available_deciles) {
        row[[paste0("growth_", dcol, "_pct")]] <-
          100 * mean(rsub[[paste0("g_", dcol)]], na.rm = TRUE)
      }
      decile_results[[length(decile_results)+1]] <- row
    }
  }
  decile_df <- do.call(rbind, decile_results)
  print(decile_df)
  
  write.csv(decile_df,
            file.path(output_dir, "decile_incidence_by_regime.csv"),
            row.names = FALSE)
  
  # =========================================================================
  # ANALYSIS 3: Consolidation intensity vs Gini change scatter
  # =========================================================================
  message("\n=== ANALYSIS 3: Consolidation intensity vs Gini change ===")
  
  # Need GDP to normalise impulse -- use nama_10_pc downloaded earlier if
  # available via eurostat, else use raw impulse (already roughly comparable
  # in scale within-country since same currency, but not cross-country
  # comparable without GDP normalisation)
  gdp_avail <- requireNamespace("eurostat", quietly = TRUE)
  if (gdp_avail) {
    eurostat_codes <- stats::setNames(countries, countries)
    gdp_raw <- tryCatch(
      eurostat::get_eurostat("nama_10_gdp",
                             filters = list(geo = eurostat_codes, na_item = "B1GQ",
                                            unit = "CP_MEUR")),
      error = function(e) NULL)
    if (!is.null(gdp_raw)) {
      gdp_raw <- as.data.frame(gdp_raw)
      gdp_raw$year <- as.integer(format(gdp_raw$time, "%Y"))
      gdp_raw$country <- names(eurostat_codes)[match(gdp_raw$geo, eurostat_codes)]
      names(gdp_raw)[names(gdp_raw) == "values"] <- "gdp_meur"
      fiscal_yr <- merge(fiscal_yr,
                         gdp_raw[, c("country","year","gdp_meur")],
                         by = c("country","year"), all.x = TRUE)
      # Impact t is in BILLIONS of national currency; gdp_meur (CP_MEUR) is
      # in MILLIONS of euro. Convert GDP to billions before dividing so the
      # ratio is a genuine percentage (previously off by a factor of 1000).
      fiscal_yr$gdp_bn <- fiscal_yr$gdp_meur / 1000
      fiscal_yr$impulse_pct_gdp <- 100 * fiscal_yr$net_impulse / fiscal_yr$gdp_bn
    } else {
      fiscal_yr$impulse_pct_gdp <- NA
      warning("Could not download GDP for impulse normalisation -- using raw impulse.",
              call. = FALSE)
    }
  } else {
    fiscal_yr$impulse_pct_gdp <- NA
  }
  
  # Compute contemporaneous Gini change (year-on-year, within country)
  gini_chg <- summary_df[, c("country","year","gini")]
  gini_chg <- gini_chg[order(gini_chg$country, gini_chg$year), ]
  gini_chg$gini_change <- ave(gini_chg$gini, gini_chg$country,
                              FUN = function(x) c(NA, diff(x)))
  
  scatter_df <- merge(fiscal_yr[, c("country","year","net_impulse","impulse_pct_gdp")],
                      gini_chg[, c("country","year","gini_change")],
                      by = c("country","year"))
  scatter_df <- scatter_df[!is.na(scatter_df$gini_change), ]
  
  # Use impulse_pct_gdp if available, else raw net_impulse
  scatter_df$x_var <- if (all(is.na(scatter_df$impulse_pct_gdp)))
    scatter_df$net_impulse else scatter_df$impulse_pct_gdp
  x_label <- if (all(is.na(scatter_df$impulse_pct_gdp)))
    "Net fiscal impulse (raw, national currency billions)"
  else "Net fiscal impulse (% of GDP)"
  
  # ---- Plots ----
  pdf_path <- file.path(output_dir, "consolidation_intensity_gini_plots.pdf")
  grDevices::pdf(pdf_path, width = 10, height = 7)
  
  p_pooled <- ggplot2::ggplot(scatter_df,
                              ggplot2::aes(x = x_var, y = gini_change)) +
    ggplot2::geom_point(ggplot2::aes(colour = country), size = 2, alpha = 0.7) +
    ggplot2::geom_smooth(method = "lm", colour = "black", linewidth = 0.6,
                         se = TRUE, formula = y ~ x) +
    ggplot2::geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
    ggplot2::geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50") +
    ggplot2::labs(
      title = "Fiscal consolidation intensity vs contemporaneous Gini change",
      subtitle = "Pooled across all six countries, 2004-2024",
      x = x_label, y = "Year-on-year change in Gini (points)",
      colour = "Country") +
    ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(panel.grid.minor = ggplot2::element_blank())
  print(p_pooled)
  
  p_facet <- ggplot2::ggplot(scatter_df,
                             ggplot2::aes(x = x_var, y = gini_change)) +
    ggplot2::geom_point(colour = "#457B9D", size = 2, alpha = 0.7) +
    ggplot2::geom_smooth(method = "lm", colour = "#E63946", linewidth = 0.6,
                         se = TRUE, formula = y ~ x) +
    ggplot2::geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
    ggplot2::geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50") +
    ggplot2::facet_wrap(~country, scales = "free") +
    ggplot2::labs(
      title = "Fiscal consolidation intensity vs contemporaneous Gini change, by country",
      x = x_label, y = "Year-on-year change in Gini (points)") +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(panel.grid.minor = ggplot2::element_blank())
  print(p_facet)
  
  grDevices::dev.off()
  message(sprintf("\nPlots saved: %s", pdf_path))
  
  # Pooled correlation
  pooled_cor <- cor(scatter_df$x_var, scatter_df$gini_change, use = "complete.obs")
  pooled_lm  <- lm(gini_change ~ x_var, data = scatter_df)
  message(sprintf("\nPooled correlation (impulse vs Gini change): %.3f", pooled_cor))
  message(sprintf("Pooled slope: %.3f (se=%.3f) | intercept: %.3f | n=%d",
                  coef(pooled_lm)[2], summary(pooled_lm)$coefficients[2,2],
                  coef(pooled_lm)[1], nrow(scatter_df)))
  
  message("\n=== Per-country regression: Gini change ~ impulse (%GDP) ===")
  cty_reg <- do.call(rbind, lapply(countries, function(cty) {
    sub <- scatter_df[scatter_df$country == cty, ]
    if (nrow(sub) < 4 || all(is.na(sub$x_var))) return(NULL)
    fit <- lm(gini_change ~ x_var, data = sub)
    cf <- summary(fit)$coefficients
    data.frame(
      country = cty,
      n = nrow(sub),
      correlation = cor(sub$x_var, sub$gini_change, use = "complete.obs"),
      slope = cf[2,1],
      slope_se = cf[2,2],
      slope_pval = cf[2,4],
      intercept = cf[1,1],
      x_min = min(sub$x_var, na.rm=TRUE),
      x_max = max(sub$x_var, na.rm=TRUE),
      stringsAsFactors = FALSE
    )
  }))
  print(cty_reg, digits = 4)
  
  write.csv(cty_reg,
            file.path(output_dir, "consolidation_intensity_gini_regression_by_country.csv"),
            row.names = FALSE)
  
  invisible(list(
    fiscal_yr = fiscal_yr,
    plan_comparison = comp1,
    plan_comparison_by_country = comp1_by_cty,
    decile_incidence = decile_df,
    scatter_data = scatter_df
  ))
}