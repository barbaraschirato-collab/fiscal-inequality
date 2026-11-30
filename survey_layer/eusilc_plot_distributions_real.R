eusilc_plot_distributions_real <- function(density_list_real,
                                           countries = NULL,
                                           output_dir = NULL,
                                           years_highlight = NULL,
                                           base_year = 2015) {
  # EUSILC_PLOT_DISTRIBUTIONS_REAL
  # For each country, plots three versions of the income density side by
  # side: nominal (level), real (HICP-deflated, base_year=100), and
  # GDP-per-capita-normalised (income as a multiple of national GDP/capita).
  #
  # This decomposes distributional change over time into:
  #   Nominal  -- raw currency values (confounds inflation + growth + policy)
  #   Real     -- strips out inflation (shows purchasing power change)
  #   GDP-share -- strips out inflation AND real growth (isolates the
  #                household's position relative to the size of the
  #                national economy -- closest to a pure distributional
  #                measure, since a household whose income tracks GDP
  #                per capita exactly shows no shift on this scale)
  #
  # Requires: density_list_real from eusilc_income_distribution_real()
  # Requires: ggplot2, gridExtra (or patchwork if available)
  #
  # Example:
  #   density_list_real <- eusilc_income_distribution_real(cfg, cfg$countries)
  #   eusilc_plot_distributions_real(density_list_real, cfg$countries,
  #                                  cfg$output_dir)
  
  if (!requireNamespace("ggplot2", quietly = TRUE))
    stop("Install ggplot2: install.packages('ggplot2')")
  use_patchwork <- requireNamespace("patchwork", quietly = TRUE)
  if (!use_patchwork && !requireNamespace("gridExtra", quietly = TRUE))
    stop("Install patchwork or gridExtra to arrange multi-panel plots.")
  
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
  
  pdf_path <- file.path(output_dir, "income_distribution_plots_real.pdf")
  grDevices::pdf(pdf_path, width = 16, height = 6)
  
  build_panel <- function(df, x_lab, title) {
    ggplot2::ggplot(df,
                    ggplot2::aes(x = x, y = y, group = factor(year),
                                 colour = is_consol, alpha = is_consol,
                                 linewidth = is_consol)) +
      ggplot2::geom_line() +
      ggplot2::scale_colour_manual(values = c("FALSE"="grey70","TRUE"="#E63946"),
                                   guide = "none") +
      ggplot2::scale_alpha_manual(values = c("FALSE"=0.4,"TRUE"=0.85),
                                  guide = "none") +
      ggplot2::scale_linewidth_manual(values = c("FALSE"=0.4,"TRUE"=0.8),
                                      guide = "none") +
      ggplot2::labs(title = title, x = x_lab, y = "Density") +
      ggplot2::theme_minimal(base_size = 10) +
      ggplot2::theme(panel.grid.minor = ggplot2::element_blank(),
                     plot.title = ggplot2::element_text(size = 11))
  }
  
  # Log-scale panel builder: takes a level-scale data.frame (x, y, year,
  # is_consol), applies the Jacobian transform f_log(log x) = f(x) * x to
  # convert the existing level density into a log-x density, without
  # needing to re-run kernel density estimation.
  build_log_panel <- function(df, x_lab, title) {
    df <- df[df$x > 0, ]
    df$log_x <- log(df$x)
    df$y_log <- df$y * df$x   # Jacobian: dy/d(log x) = y * x
    ggplot2::ggplot(df,
                    ggplot2::aes(x = log_x, y = y_log, group = factor(year),
                                 colour = is_consol, alpha = is_consol,
                                 linewidth = is_consol)) +
      ggplot2::geom_line() +
      ggplot2::scale_colour_manual(values = c("FALSE"="grey70","TRUE"="#E63946"),
                                   guide = "none") +
      ggplot2::scale_alpha_manual(values = c("FALSE"=0.4,"TRUE"=0.85),
                                  guide = "none") +
      ggplot2::scale_linewidth_manual(values = c("FALSE"=0.4,"TRUE"=0.8),
                                      guide = "none") +
      ggplot2::labs(title = title, x = x_lab, y = "Density") +
      ggplot2::theme_minimal(base_size = 10) +
      ggplot2::theme(panel.grid.minor = ggplot2::element_blank(),
                     plot.title = ggplot2::element_text(size = 11))
  }
  
  for (cty in countries) {
    cty_dens <- density_list_real[grepl(paste0("^", cty, " "),
                                        names(density_list_real))]
    if (length(cty_dens) == 0) next
    
    consol_yrs <- years_highlight[[cty]]
    
    # ---- Nominal (log scale) ----
    df_nom <- do.call(rbind, lapply(cty_dens, function(d) {
      data.frame(year = d$year, x = d$x, y = d$y,
                 is_consol = d$year %in% consol_yrs,
                 stringsAsFactors = FALSE)
    }))
    
    p_nom <- build_log_panel(df_nom, "log(equivalised income), nominal",
                             sprintf("%s: NOMINAL (log scale)", cty))
    
    # ---- Real (HICP-deflated, log scale) ----
    has_real <- all(sapply(cty_dens, function(d) "x_real" %in% names(d)))
    if (has_real) {
      df_real <- do.call(rbind, lapply(cty_dens, function(d) {
        if (is.null(d$x_real)) return(NULL)
        data.frame(year = d$year, x = d$x_real, y = d$y_real,
                   is_consol = d$year %in% consol_yrs,
                   stringsAsFactors = FALSE)
      }))
      
      p_real <- build_log_panel(df_real,
                                sprintf("log(equivalised income), real (%d prices)", base_year),
                                sprintf("%s: REAL, HICP-deflated (log scale)", cty))
    } else {
      p_real <- ggplot2::ggplot() + ggplot2::theme_void() +
        ggplot2::labs(title = sprintf("%s: REAL -- not available", cty))
    }
    
    # ---- GDP-per-capita-normalised (log scale) ----
    has_gdp <- all(sapply(cty_dens, function(d) "x_gdpshare" %in% names(d)))
    if (has_gdp) {
      df_gdp <- do.call(rbind, lapply(cty_dens, function(d) {
        if (is.null(d$x_gdpshare)) return(NULL)
        data.frame(year = d$year, x = d$x_gdpshare, y = d$y_gdpshare,
                   is_consol = d$year %in% consol_yrs,
                   stringsAsFactors = FALSE)
      }))
      
      p_gdp <- build_log_panel(df_gdp,
                               "log(income / national GDP per capita)",
                               sprintf("%s: SHARE OF GDP PER CAPITA (log scale)", cty))
    } else {
      p_gdp <- ggplot2::ggplot() + ggplot2::theme_void() +
        ggplot2::labs(title = sprintf("%s: GDP-share -- not available", cty))
    }
    
    # ---- Combine three panels side by side ----
    if (use_patchwork) {
      combined <- p_nom + p_real + p_gdp +
        patchwork::plot_annotation(
          title = sprintf("%s: Income distribution under three normalisations", cty),
          subtitle = "Red = AFG consolidation year | Grey = other years",
          theme = ggplot2::theme(plot.title = ggplot2::element_text(size = 13)))
      print(combined)
    } else {
      gridExtra::grid.arrange(p_nom, p_real, p_gdp, ncol = 3,
                              top = sprintf("%s: Income distribution under three normalisations", cty))
    }
  }
  
  grDevices::dev.off()
  message(sprintf("\nPlots saved: %s", pdf_path))
  invisible(pdf_path)
}