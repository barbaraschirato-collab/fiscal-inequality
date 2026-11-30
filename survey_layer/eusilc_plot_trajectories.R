eusilc_plot_trajectories <- function(density_list_real,
                                     summary_df,
                                     countries = NULL,
                                     output_dir = NULL,
                                     years_highlight = NULL,
                                     base_year = 2015) {
  # EUSILC_PLOT_TRAJECTORIES
  # Two complementary outputs:
  #
  # 1. TRAJECTORY PLOT: median (P50), P20 and P80 over time, one panel per
  #    normalisation (nominal / real / GDP-share), per country. Makes the
  #    drift direction immediately legible (unlike overlapping densities).
  #    AFG consolidation years are shaded.
  #
  # 2. CONSOLIDATION VS EXPANSION DIAGNOSTIC: for each country and each
  #    normalisation, compares average year-on-year growth in median
  #    income during AFG consolidation years vs non-consolidation years.
  #    Also reports mean Gini and S80/S20 in each regime (these are
  #    IDENTICAL across normalisations within a year, since deflating by
  #    a constant -- HICP or GDP/capita -- does not change relative
  #    inequality; only the share-of-pie LEVEL is affected, not its
  #    dispersion).
  #
  # Saves:
  #   income_trajectories.pdf
  #   consolidation_vs_expansion_summary.csv
  #
  # Example:
  #   eusilc_plot_trajectories(density_list_real, summary_df, cfg$countries,
  #                            cfg$output_dir)
  
  if (!requireNamespace("ggplot2", quietly = TRUE))
    stop("Install ggplot2: install.packages('ggplot2')")
  
  if (is.null(countries))  countries  <- unique(sapply(density_list_real, function(d) d$country))
  if (is.null(output_dir)) output_dir <- getwd()
  
  # Full-sample narrative consolidation years (net fiscal impulse > 0)
  # Source: Fiscal_Dataset_1994_2024_Extended.xlsx, Data sheet, Impact t
  # summed per country-year; positive net impulse = consolidation.
  # All six countries computed identically from this single authoritative source.
  # FR 2015 excluded (value = 0.00, numerical zero).
  consolidation_default <- list(
    DE = c(2004, 2005, 2006, 2007, 2011, 2012, 2024),
    ES = c(2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2024),
    FR = c(2004, 2005, 2006, 2011, 2012, 2013, 2014, 2017),
    IE = c(2009, 2010, 2011, 2012, 2013, 2014),
    IT = c(2004, 2005, 2006, 2007, 2009, 2011, 2012, 2013),
    PT = c(2004, 2006, 2007, 2008, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017)
  )
  if (is.null(years_highlight)) years_highlight <- consolidation_default
  
  # ---- Build a tidy table of median/P20/P80 under all 3 normalisations ----
  traj <- do.call(rbind, lapply(density_list_real, function(d) {
    data.frame(
      country = d$country,
      year    = d$year,
      median_nom = d$median, p20_nom = d$p20, p80_nom = d$p80,
      median_real = if (!is.null(d$median_real)) d$median_real else NA,
      p20_real    = if (!is.null(d$p20_real))    d$p20_real    else NA,
      p80_real    = if (!is.null(d$p80_real))    d$p80_real    else NA,
      median_gdp = if (!is.null(d$median_gdpshare)) d$median_gdpshare else NA,
      p20_gdp    = if (!is.null(d$p20_gdpshare))    d$p20_gdpshare    else NA,
      p80_gdp    = if (!is.null(d$p80_gdpshare))    d$p80_gdpshare    else NA,
      stringsAsFactors = FALSE
    )
  }))
  traj <- traj[order(traj$country, traj$year), ]
  
  # =========================================================================
  # PART 1: TRAJECTORY PLOTS
  # =========================================================================
  pdf_path <- file.path(output_dir, "income_trajectories.pdf")
  grDevices::pdf(pdf_path, width = 14, height = 5)
  
  for (cty in countries) {
    sub <- traj[traj$country == cty, ]
    if (nrow(sub) == 0) next
    consol_yrs <- years_highlight[[cty]]
    
    make_panel <- function(median_col, p20_col, p80_col, y_lab, title) {
      df_long <- rbind(
        data.frame(year = sub$year, value = sub[[median_col]], stat = "P50 (median)"),
        data.frame(year = sub$year, value = sub[[p20_col]],    stat = "P20"),
        data.frame(year = sub$year, value = sub[[p80_col]],    stat = "P80")
      )
      df_long <- df_long[!is.na(df_long$value), ]
      
      consol_rects <- data.frame(
        xmin = consol_yrs - 0.5, xmax = consol_yrs + 0.5,
        ymin = -Inf, ymax = Inf)
      
      ggplot2::ggplot() +
        ggplot2::geom_rect(data = consol_rects,
                           ggplot2::aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
                           fill = "#E63946", alpha = 0.08, inherit.aes = FALSE) +
        ggplot2::geom_line(data = df_long,
                           ggplot2::aes(x = year, y = value, colour = stat), linewidth = 0.9) +
        ggplot2::geom_point(data = df_long,
                            ggplot2::aes(x = year, y = value, colour = stat), size = 1.6) +
        ggplot2::scale_colour_manual(values = c("P20"="#2a9d8f","P50 (median)"="#e9c46a","P80"="#e76f51")) +
        ggplot2::labs(title = title, x = "Year", y = y_lab, colour = NULL) +
        ggplot2::theme_minimal(base_size = 10) +
        ggplot2::theme(legend.position = "bottom",
                       panel.grid.minor = ggplot2::element_blank(),
                       plot.title = ggplot2::element_text(size = 11))
    }
    
    p1 <- make_panel("median_nom", "p20_nom", "p80_nom",
                     "Equivalised income (nominal)",
                     sprintf("%s: NOMINAL", cty))
    p2 <- make_panel("median_real", "p20_real", "p80_real",
                     sprintf("Equivalised income (real, %d prices)", base_year),
                     sprintf("%s: REAL (HICP-deflated)", cty))
    p3 <- make_panel("median_gdp", "p20_gdp", "p80_gdp",
                     "Income / national GDP per capita",
                     sprintf("%s: SHARE OF GDP PER CAPITA", cty))
    
    if (requireNamespace("patchwork", quietly = TRUE)) {
      combined <- p1 + p2 + p3 +
        patchwork::plot_annotation(
          title = sprintf("%s: Income quantile trajectories under three normalisations", cty),
          subtitle = "Shaded bands = AFG consolidation years")
      print(combined)
    } else {
      gridExtra::grid.arrange(p1, p2, p3, ncol = 3,
                              top = sprintf("%s: trajectories (shaded = consolidation years)", cty))
    }
  }
  grDevices::dev.off()
  message(sprintf("Trajectory plots saved: %s", pdf_path))
  
  # =========================================================================
  # PART 2: CONSOLIDATION VS EXPANSION DIAGNOSTIC
  # =========================================================================
  diag_rows <- list()
  
  for (cty in countries) {
    sub <- traj[traj$country == cty, ]
    sub <- sub[order(sub$year), ]
    consol_yrs <- years_highlight[[cty]]
    sub$is_consol <- sub$year %in% consol_yrs
    
    # Year-on-year growth rates for each normalisation's median
    sub$g_nom  <- c(NA, diff(log(sub$median_nom)))
    sub$g_real <- c(NA, diff(log(sub$median_real)))
    sub$g_gdp  <- c(NA, diff(log(sub$median_gdp)))
    
    # Match Gini/S80S20 from summary_df (identical across normalisations)
    gini_match <- summary_df[summary_df$country == cty,
                             c("year","gini","s80s20")]
    sub <- merge(sub, gini_match, by = "year", all.x = TRUE)
    
    for (regime in c(TRUE, FALSE)) {
      rsub <- sub[sub$is_consol == regime, ]
      if (nrow(rsub) == 0) next
      diag_rows[[length(diag_rows)+1]] <- data.frame(
        country = cty,
        regime  = if (regime) "Consolidation" else "Expansion/Other",
        n_years = nrow(rsub),
        mean_growth_nominal_pct  = 100 * mean(rsub$g_nom,  na.rm = TRUE),
        mean_growth_real_pct     = 100 * mean(rsub$g_real, na.rm = TRUE),
        mean_growth_gdpshare_pct = 100 * mean(rsub$g_gdp,  na.rm = TRUE),
        mean_gini   = mean(rsub$gini, na.rm = TRUE),
        mean_s80s20 = mean(rsub$s80s20, na.rm = TRUE),
        stringsAsFactors = FALSE
      )
    }
  }
  
  diag_df <- do.call(rbind, diag_rows)
  csv_path <- file.path(output_dir, "consolidation_vs_expansion_summary.csv")
  write.csv(diag_df, csv_path, row.names = FALSE)
  message(sprintf("Consolidation vs expansion summary saved: %s", csv_path))
  
  message("\n=== CONSOLIDATION vs EXPANSION: median income growth & inequality ===")
  for (cty in countries) {
    sub <- diag_df[diag_df$country == cty, ]
    if (nrow(sub) < 2) next
    cons <- sub[sub$regime == "Consolidation", ]
    expn <- sub[sub$regime == "Expansion/Other", ]
    if (nrow(cons) == 0 || nrow(expn) == 0) next
    
    message(sprintf("\n%s (consolidation years: n=%d | other years: n=%d)",
                    cty, cons$n_years, expn$n_years))
    message(sprintf("  Median growth -- nominal : consol %+.2f%% vs other %+.2f%%",
                    cons$mean_growth_nominal_pct, expn$mean_growth_nominal_pct))
    message(sprintf("  Median growth -- real    : consol %+.2f%% vs other %+.2f%%",
                    cons$mean_growth_real_pct, expn$mean_growth_real_pct))
    message(sprintf("  Median growth -- GDPshare: consol %+.2f%% vs other %+.2f%%",
                    cons$mean_growth_gdpshare_pct, expn$mean_growth_gdpshare_pct))
    message(sprintf("  Gini    : consol %.2f vs other %.2f (%+.2f)",
                    cons$mean_gini, expn$mean_gini, cons$mean_gini - expn$mean_gini))
    message(sprintf("  S80/S20 : consol %.2f vs other %.2f (%+.2f)",
                    cons$mean_s80s20, expn$mean_s80s20, cons$mean_s80s20 - expn$mean_s80s20))
  }
  
  invisible(list(trajectories = traj, diagnostic = diag_df))
}