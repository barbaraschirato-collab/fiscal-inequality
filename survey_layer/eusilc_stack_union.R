eusilc_stack_union <- function(dt_list) {
  # EUSILC_STACK_UNION  Vertically stack tables with mismatched columns.
  # Takes a list of data.tables (e.g. one per country-year) and stacks
  # them into one, even when they don't have identical columns: any
  # variable missing from a given table is filled with NA rather than
  # erroring out. This is needed because EU-SILC adds/drops/renames
  # variables across waves, so not every country-year file has exactly
  # the same column set.
  #
  # data.table::rbindlist(..., fill = TRUE) already does the
  # column-union + fill-with-NA logic natively, so this is mostly a
  # thin wrapper that also drops empty/NULL entries first (e.g. files
  # that failed to read upstream).

  dt_list <- dt_list[!vapply(dt_list, is.null, logical(1))]
  dt_list <- dt_list[vapply(dt_list, nrow, integer(1)) > 0]

  if (length(dt_list) == 0) {
    return(data.table::data.table())
  }

  data.table::rbindlist(dt_list, fill = TRUE, use.names = TRUE)
}
