# =============================================================================
# eusilc_variable_coverage.R
#
# Coverage & reliability audit of the key EU-SILC variables, per country-year.
# Produces (1) an ELSA-style coverage heatmap, (2) a "% non-zero" (effective
# sample) heatmap, and (3) a pooled reliability summary table.
#
# Wiring into the existing pipeline:
#   `load_country_year(country, year)` must return the SAME merged person-level
#   frame that eusilc_income_distribution() builds internally -- i.e. the R-file
#   (persons) merged with the P-file (personal income) and the H-file (household
#   income broadcast onto members), carrying the household id and the gross
#   income components plus their "_F" flags. If that merge is currently inline,
#   factor it into this small loader (or pass the frame directly).
#
# Example:
#   res <- eusilc_variable_coverage(cfg, load_country_year = my_loader)
# =============================================================================

eusilc_variable_coverage <- function(cfg,
                                     load_country_year,
                                     countries   = NULL,
                                     years       = NULL,
                                     key_vars    = NULL,
                                     hh_id       = "DB030",   # household id in the merged frame
                                     output_dir  = NULL) {

  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("install.packages('ggplot2')")
  if (is.null(countries))  countries  <- cfg$countries
  if (is.null(years))      years      <- cfg$years
  if (is.null(output_dir)) output_dir <- cfg$output_dir

  # ---- Key variables grouped by analytic role (edit labels/columns as needed)
  if (is.null(key_vars)) key_vars <- c(
    # household income received
    HY020  = "Disposable income (HY020)",
    HY040G = "Rental income (HY040G)",
    HY050G = "Family allowances (HY050G)",
    HY060G = "Social exclusion (HY060G)",
    HY070G = "Housing allowances (HY070G)",
    HY080G = "Inter-hh transfer recd (HY080G)",
    HY090G = "Capital income (HY090G)",
    # household taxes / transfers PAID  (central to fiscal incidence)
    HY120G = "Taxes on wealth (HY120G)",
    HY130G = "Inter-hh transfer paid (HY130G)",
    HY140G = "Income tax + SIC (HY140G)",
    # personal income received
    PY010G = "Employee income (PY010G)",
    PY050G = "Self-employment (PY050G)",
    PY090G = "Unemployment benefit (PY090G)",
    PY100G = "Old-age benefit (PY100G)",
    PY120G = "Sickness benefit (PY120G)",
    PY130G = "Disability benefit (PY130G)",
    # derived / technical
    HX090  = "Equivalised income (HX090)",
    RB050  = "Personal weight (RB050)",
    PB150  = "Sex (PB150)",
    PL031  = "Activity status (PL031)",
    PE040  = "Education (PE040)"
  )
  hh_level <- grepl("^H", names(key_vars))          # H-file vars -> dedupe to households

  # ---- EU-SILC flag handling -------------------------------------------------
  # Every gross income variable X carries a companion flag X_F. The exact codes
  # changed with the 2021 redesign, so VERIFY against
  # EUSILC_Dictionary_Methodological_guidelines.pdf for your delivery and edit
  # the two predicates below. Sensible defaults:
  #   missing  : flag < 0            (-1 missing, -2 n.a., -3/-4/-5 not selected...)
  #   imputed  : imputation-factor digit of the flag != 0
  flag_is_missing <- function(f) { f <- suppressWarnings(as.numeric(f)); !is.na(f) & f < 0 }
  flag_is_imputed <- function(f) { f <- suppressWarnings(as.numeric(f)); !is.na(f) & f > 0 & (floor(abs(f)) %% 10) != 0 }

  rows <- list()
  for (cty in countries) for (yr in years) {
    dat <- tryCatch(load_country_year(cty, yr), error = function(e) NULL)
    if (is.null(dat) || nrow(dat) == 0) next

    for (k in seq_along(key_vars)) {
      v   <- names(key_vars)[k]
      lab <- key_vars[[k]]

      # choose the unit of analysis: households for H-vars, persons otherwise
      d <- if (hh_level[k] && hh_id %in% names(dat)) dat[!duplicated(dat[[hh_id]]), ] else dat

      if (!v %in% names(d)) {                      # variable absent this wave
        rows[[length(rows)+1]] <- data.frame(country=cty, year=yr, var=v, label=lab,
          n=NA, pct_present=NA, pct_missing_flag=NA, pct_imputed=NA, pct_nonzero=NA)
        next
      }
      x  <- d[[v]]
      fv <- paste0(v, "_F"); f <- if (fv %in% names(d)) d[[fv]] else rep(NA_real_, length(x))
      is_flow <- grepl("^(HY0|HY1|PY)", v) & v != "HY020"   # component income flows

      rows[[length(rows)+1]] <- data.frame(
        country = cty, year = yr, var = v, label = lab,
        n                = length(x),
        pct_present      = 100 * mean(!is.na(x)),
        pct_missing_flag = 100 * mean(flag_is_missing(f)),
        pct_imputed      = 100 * mean(flag_is_imputed(f)),
        pct_nonzero      = if (is.numeric(x) && is_flow) 100 * mean(x != 0, na.rm = TRUE) else NA_real_
      )
    }
  }
  cov <- if (length(rows)) do.call(rbind, rows) else NULL
  if (is.null(cov) || nrow(cov) == 0)
    stop("No data assembled -- every load_country_year() returned NULL/0 rows. ",
         "Check D/R/H/P are in the global env and cfg$countries/cfg$years match the registers.")
  message(sprintf("Assembled %d rows across %d country-years.",
                  nrow(cov), length(unique(paste(cov$country, cov$year)))))
  write.csv(cov, file.path(output_dir, "variable_coverage_by_country_year.csv"), row.names = FALSE)
  
  # ---- Pooled reliability summary (robust; no aggregate/cbind formula) --------
  m   <- function(col) tapply(cov[[col]], cov$var, function(z) round(mean(z, na.rm = TRUE), 1))
  rel <- data.frame(var         = names(m("pct_present")),
                    pct_present = as.numeric(m("pct_present")),
                    pct_imputed = as.numeric(m("pct_imputed")),
                    pct_nonzero = as.numeric(m("pct_nonzero")),
                    stringsAsFactors = FALSE)
  rel$label <- unname(key_vars[rel$var])
  rel <- rel[match(names(key_vars), rel$var),
             c("var", "label", "pct_present", "pct_imputed", "pct_nonzero")]
  write.csv(rel, file.path(output_dir, "variable_reliability_summary.csv"), row.names = FALSE)
  message("Reliability summary (mean over waves):"); print(rel, row.names = FALSE)

  # ---- Heatmaps (ELSA-style): variable x year, faceted by country ------------
  cov$label <- factor(cov$label, levels = rev(unname(key_vars)))
  mk_heat <- function(fill_var, title, fname) {
    p <- ggplot2::ggplot(cov, ggplot2::aes(x = factor(year), y = label, fill = .data[[fill_var]])) +
      ggplot2::geom_tile(color = "white", linewidth = 0.3) +
      ggplot2::geom_text(ggplot2::aes(label = ifelse(is.na(.data[[fill_var]]), "\u2013",
                                                     sprintf("%.0f", .data[[fill_var]]))), size = 1.8) +
      ggplot2::facet_wrap(~country, ncol = 2) +
      ggplot2::scale_fill_gradient(low = "#fff5eb", high = "#08306b", na.value = "grey90",
                                   name = "%", limits = c(0, 100)) +
      ggplot2::labs(x = NULL, y = NULL, title = title) +
      ggplot2::theme_minimal(base_size = 8) +
      ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 90, vjust = 0.5, size = 5),
                     panel.grid = ggplot2::element_blank())
    ggplot2::ggsave(file.path(output_dir, fname), p, width = 13, height = 10)
  }
  mk_heat("pct_present", "EU-SILC key-variable coverage (% non-missing) by country-year",
          "variable_coverage_heatmap.pdf")
  mk_heat("pct_nonzero", "EU-SILC effective sample (% with non-zero value) by country-year",
          "variable_nonzero_heatmap.pdf")

  invisible(list(coverage = cov, reliability = rel))
}
