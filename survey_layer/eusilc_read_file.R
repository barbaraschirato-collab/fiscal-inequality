eusilc_read_file <- function(filepath) {
  # EUSILC_READ_FILE  Read one EU-SILC UDB csv file robustly.
  # Reads with data.table::fread (handles quoting and delimiters
  # correctly, and is fast on large files), treating "NA" as the
  # missing-value token Eurostat actually uses (not a blank cell).
  #
  # Every column is forced to character AT THE FREAD CALL ITSELF, via
  # an explicit per-column colClasses, rather than letting fread guess
  # types first and casting to character afterward. That distinction
  # matters: if fread infers a column as numeric in one file (because
  # that file's values all happened to look numeric) and as character
  # in another (because they didn't), the numeric-inferred version can
  # silently lose information before any later cast gets a chance to
  # run -- most importantly, leading zeros in ID-like fields (e.g.
  # household ID "0012345" becoming integer 12345). Two files that
  # actually have the identical household ID can then fail to match on
  # a later join, because their string-of-the-ID is no longer the same
  # string. Forcing character at the source means that loss can never
  # happen in the first place, for any column.

  header <- names(data.table::fread(filepath, nrows = 0, encoding = "UTF-8"))
  col_classes <- stats::setNames(rep("character", length(header)), header)

  dt <- data.table::fread(
    filepath,
    colClasses = col_classes,
    na.strings = c("NA", ""),
    encoding = "UTF-8",
    showProgress = FALSE
  )

  dt
}
