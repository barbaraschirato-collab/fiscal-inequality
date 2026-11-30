eusilc_plot_distributions <- function(summary_df, density_list,
                                      countries = NULL,
                                      output_dir = NULL,
                                      years_highlight = NULL) {
  # EUSILC_PLOT_DISTRIBUTIONS
  # Two sets of plots:
  #
  # 1. VALIDATION PLOTS: computed Gini and S80/S20 vs Eurostat published,
  #    one time series per country. A well-functioning pipeline should show
  #    near-perfect overlap.
  #
  # 2. FULL DISTRIBUTION PLOTS: estimated income density for every country-
  #    year, stacked on one plot per country so evolution over time is visible.
  #    Consolidation/crisis years highlighted.
  #
  # Requires: ggplot2
  #
  # Example:
  #   result <- eusilc_income_distribution(cfg, cfg$countries)
  #   eusilc_plot_distributions(result$summary, result$densities,
  #     countries = cfg$countries,
  #     years_highlight = list(ES=c(2009:2014), IT=c(2011:2014)))
  
  if (!requireNamespace("ggplot2", quietly = TRUE))
    stop("Install ggplot2: install.packages('ggplot2')")
  
  if (is.null(countries))  countries  <- unique(summary_df$country)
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
  
  pdf_path <- file.path(output_dir, "income_distribution_plots.pdf")
  grDevices::pdf(pdf_path, width = 12, height = 8)
  
  # ---- 1. Validation: Gini ----
  if ("gini_pub" %in% names(summary_df)) {
    df_long <- do.call(rbind, lapply(countries, function(cty) {
      sub <- summary_df[summary_df$country == cty &
                          !is.na(summary_df$gini) &
                          !is.na(summary_df$gini_pub), ]
      rbind(
        data.frame(country=cty, year=sub$year, value=sub$gini,
                   source="Computed (microdata)", stringsAsFactors=FALSE),
        data.frame(country=cty, year=sub$year, value=sub$gini_pub,
                   source="Eurostat published", stringsAsFactors=FALSE)
      )
    }))
    p <- ggplot2::ggplot(df_long,
                         ggplot2::aes(x=year, y=value, colour=source, linetype=source)) +
      ggplot2::geom_line(linewidth=0.8) +
      ggplot2::geom_point(size=1.5) +
      ggplot2::facet_wrap(~country, scales="free_y") +
      ggplot2::scale_colour_manual(values=c("Computed (microdata)"="#E63946",
                                            "Eurostat published"="#457B9D")) +
      ggplot2::labs(title="Gini coefficient: computed vs Eurostat published",
                    subtitle="Equivalised disposable income | EU-SILC cross-sectional",
                    x="Year", y="Gini (0-100)",
                    colour=NULL, linetype=NULL) +
      ggplot2::theme_minimal(base_size=11) +
      ggplot2::theme(legend.position="bottom",
                     panel.grid.minor=ggplot2::element_blank())
    print(p)
  }
  
  # ---- 2. Validation: S80/S20 ----
  if ("s80s20_pub" %in% names(summary_df)) {
    df_long <- do.call(rbind, lapply(countries, function(cty) {
      sub <- summary_df[summary_df$country == cty &
                          !is.na(summary_df$s80s20) &
                          !is.na(summary_df$s80s20_pub), ]
      rbind(
        data.frame(country=cty, year=sub$year, value=sub$s80s20,
                   source="Computed (microdata)", stringsAsFactors=FALSE),
        data.frame(country=cty, year=sub$year, value=sub$s80s20_pub,
                   source="Eurostat published", stringsAsFactors=FALSE)
      )
    }))
    p <- ggplot2::ggplot(df_long,
                         ggplot2::aes(x=year, y=value, colour=source, linetype=source)) +
      ggplot2::geom_line(linewidth=0.8) +
      ggplot2::geom_point(size=1.5) +
      ggplot2::facet_wrap(~country, scales="free_y") +
      ggplot2::scale_colour_manual(values=c("Computed (microdata)"="#E63946",
                                            "Eurostat published"="#457B9D")) +
      ggplot2::labs(title="S80/S20 income quintile share ratio: computed vs Eurostat published",
                    subtitle="Equivalised disposable income | EU-SILC cross-sectional",
                    x="Year", y="S80/S20 ratio",
                    colour=NULL, linetype=NULL) +
      ggplot2::theme_minimal(base_size=11) +
      ggplot2::theme(legend.position="bottom",
                     panel.grid.minor=ggplot2::element_blank())
    print(p)
  }
  
  # ---- 3. Quantile evolution ----
  quant_cols <- c("P20","P50","P80")
  quant_cols <- quant_cols[quant_cols %in% names(summary_df)]
  if (length(quant_cols) > 0) {
    df_q <- do.call(rbind, lapply(countries, function(cty) {
      sub <- summary_df[summary_df$country == cty, ]
      do.call(rbind, lapply(quant_cols, function(q) {
        data.frame(country=cty, year=sub$year,
                   quantile=q, value=sub[[q]],
                   stringsAsFactors=FALSE)
      }))
    }))
    df_q <- df_q[!is.na(df_q$value), ]
    p <- ggplot2::ggplot(df_q,
                         ggplot2::aes(x=year, y=value, colour=quantile)) +
      ggplot2::geom_line(linewidth=0.8) +
      ggplot2::facet_wrap(~country, scales="free_y") +
      ggplot2::scale_colour_manual(values=c(P20="#2a9d8f", P50="#e9c46a",
                                            P80="#e76f51")) +
      ggplot2::labs(title="Income quantile thresholds over time",
                    subtitle="Equivalised disposable income (P20/P50/P80)",
                    x="Year", y="Equivalised income (national currency)",
                    colour="Quantile") +
      ggplot2::theme_minimal(base_size=11) +
      ggplot2::theme(legend.position="bottom",
                     panel.grid.minor=ggplot2::element_blank())
    print(p)
  }
  
  # ---- 4. Full income densities: one page per country ----
  for (cty in countries) {
    cty_dens <- density_list[grepl(paste0("^", cty, " "), names(density_list))]
    if (length(cty_dens) == 0) next
    
    consol_yrs <- years_highlight[[cty]]
    
    df_dens <- do.call(rbind, lapply(cty_dens, function(d) {
      data.frame(
        country = d$country,
        year    = d$year,
        x       = d$x,
        y       = d$y,
        is_consol = d$year %in% consol_yrs,
        stringsAsFactors = FALSE
      )
    }))
    
    # Cap x at 99th percentile of income for readability
    x_cap <- quantile(df_dens$x, 0.99, na.rm=TRUE)
    df_dens <- df_dens[df_dens$x <= x_cap & df_dens$x > 0, ]
    
    p <- ggplot2::ggplot(df_dens,
                         ggplot2::aes(x=x, y=y, group=factor(year),
                                      colour=is_consol, alpha=is_consol,
                                      linewidth=is_consol)) +
      ggplot2::geom_line() +
      ggplot2::scale_colour_manual(values=c("FALSE"="grey70","TRUE"="#E63946"),
                                   labels=c("FALSE"="Non-consolidation",
                                            "TRUE"="AFG consolidation year")) +
      ggplot2::scale_alpha_manual(values=c("FALSE"=0.4,"TRUE"=0.85),
                                  guide="none") +
      ggplot2::scale_linewidth_manual(values=c("FALSE"=0.4,"TRUE"=0.8),
                                      guide="none") +
      ggplot2::scale_x_continuous(labels=scales::comma) +
      ggplot2::labs(
        title=sprintf("%s: full income distribution 2004-2024", cty),
        subtitle="Weighted kernel density of equivalised disposable income | Red = AFG consolidation year",
        x="Equivalised disposable income (national currency)",
        y="Density",
        colour=NULL) +
      ggplot2::theme_minimal(base_size=11) +
      ggplot2::theme(legend.position="bottom",
                     panel.grid.minor=ggplot2::element_blank())
    
    # Add year labels at the mode
    modes <- do.call(rbind, lapply(cty_dens, function(d) {
      if (d$year %in% consol_yrs) {
        sub <- data.frame(x=d$x, y=d$y)
        sub <- sub[sub$x <= x_cap & sub$x > 0, ]
        if (nrow(sub) > 0) {
          mode_x <- sub$x[which.max(sub$y)]
          mode_y <- max(sub$y)
          data.frame(year=d$year, x=mode_x*0.85, y=mode_y, stringsAsFactors=FALSE)
        }
      }
    }))
    if (!is.null(modes) && nrow(modes) > 0) {
      p <- p + ggplot2::geom_text(data=modes,
                                  ggplot2::aes(x=x, y=y, label=year, group=NULL,
                                               colour=NULL, alpha=NULL, linewidth=NULL),
                                  size=2.5, colour="#E63946", fontface="bold")
    }
    print(p)
    
    # ---- 5. Log-scale version (shows distributional shape more clearly) ----
    df_log <- do.call(rbind, lapply(cty_dens, function(d) {
      valid <- d$x > 0 & is.finite(d$y_log)
      data.frame(
        year=d$year, log_x=d$log_x[valid], y=d$y_log[valid],
        is_consol=d$year %in% consol_yrs, stringsAsFactors=FALSE
      )
    }))
    
    p2 <- ggplot2::ggplot(df_log,
                          ggplot2::aes(x=log_x, y=y, group=factor(year),
                                       colour=is_consol, alpha=is_consol,
                                       linewidth=is_consol)) +
      ggplot2::geom_line() +
      ggplot2::scale_colour_manual(values=c("FALSE"="grey70","TRUE"="#E63946"),
                                   labels=c("FALSE"="Non-consolidation",
                                            "TRUE"="AFG consolidation year")) +
      ggplot2::scale_alpha_manual(values=c("FALSE"=0.4,"TRUE"=0.85),
                                  guide="none") +
      ggplot2::scale_linewidth_manual(values=c("FALSE"=0.4,"TRUE"=0.8),
                                      guide="none") +
      ggplot2::labs(
        title=sprintf("%s: income distribution on log scale 2004-2024", cty),
        subtitle="Log-scale shows distributional shape including tails | Red = AFG consolidation year",
        x="Log(equivalised disposable income)",
        y="Density",
        colour=NULL) +
      ggplot2::theme_minimal(base_size=11) +
      ggplot2::theme(legend.position="bottom",
                     panel.grid.minor=ggplot2::element_blank())
    print(p2)
  }
  
  grDevices::dev.off()
  message(sprintf("\nPlots saved: %s", pdf_path))
  invisible(pdf_path)
}