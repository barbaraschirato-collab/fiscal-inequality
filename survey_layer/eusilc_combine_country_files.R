eusilc_combine_country_files <- function(cfg, release_type, table_name, countries) {
  # EUSILC_COMBINE_COUNTRY_FILES  Recombine per-country files into one table.
  # table_name is e.g. "person" or "merged" -- whatever was saved by
  # eusilc_build_person_by_country() / eusilc_build_merged_by_country().
  #
  # This loads ALL listed countries into memory at once to combine them,
  # so it's only really a good idea once you've trimmed down to the
  # columns you actually need (see eusilc_to_numeric() to convert what
  # you need, and consider subsetting columns before combining if you
  # don't need all ~1,000 of them). If this itself runs out of memory,
  # that's a sign to do your analysis per-country (e.g. loop over
  # countries, or read them one at a time with data.table::fread/
  # readRDS as needed) rather than forcing one giant combined object.
  #
  # Example:
  #   combined <- eusilc_combine_country_files(cfg, "cross", "person", countries)

  rt <- toupper(release_type)
  tables <- list()

  for (cty in countries) {
    path <- file.path(cfg$output_dir, sprintf("EU_SILC_%s_%s_%s.rds", rt, table_name, cty))
    if (!file.exists(path)) {
      warning(sprintf("Skipping %s -- missing %s.", cty, path), call. = FALSE)
      next
    }
    tables[[cty]] <- readRDS(path)
  }

  data.table::rbindlist(tables, fill = TRUE, use.names = TRUE)
}
