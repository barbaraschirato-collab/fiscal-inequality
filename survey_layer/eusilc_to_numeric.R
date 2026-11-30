eusilc_to_numeric <- function(dt, var_names) {
  # EUSILC_TO_NUMERIC  Convert selected character columns to numeric.
  # Converts the columns named in var_names from the all-character
  # representation produced by the loader into numeric. Values that
  # aren't valid numbers (including NA, i.e. the original "NA" tokens)
  # become NA, exactly as you'd want for numeric analysis.
  #
  # Example:
  #   D <- eusilc_to_numeric(D, c("DB090", "DB062"))

  for (v in var_names) {
    if (v %in% names(dt)) {
      dt[[v]] <- suppressWarnings(as.numeric(dt[[v]]))
    } else {
      warning(sprintf('Variable "%s" not found in table -- skipped.', v), call. = FALSE)
    }
  }

  dt
}
