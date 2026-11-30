eusilc_load_register <- function(inv, register_type) {
  # EUSILC_LOAD_REGISTER  Load and stack all files for one register type.
  # inv is a file inventory from eusilc_build_inventory(), register_type
  # is one of "D","R","H","P". Reads every existing file of that type,
  # tags each row with its source country/year (in case the in-file
  # country/year columns are ever absent or inconsistent), and stacks
  # everything via eusilc_stack_union.
  #
  # Files that fail to read (corrupt, unexpected format, etc.) are
  # skipped with a warning rather than aborting the whole run.

  sub <- inv[inv$register_type == register_type & inv$exists, , drop = FALSE]
  n <- nrow(sub)
  message(sprintf("    %s-file: %d file(s) found to load...", register_type, n))

  dt_list <- vector("list", n)
  for (i in seq_len(n)) {
    fp <- sub$file_path[i]
    dt <- tryCatch(
      eusilc_read_file(fp),
      error = function(e) {
        warning(sprintf("Failed to read %s: %s", fp, conditionMessage(e)), call. = FALSE)
        NULL
      }
    )
    if (!is.null(dt)) {
      dt[, source_country := sub$country[i]]
      dt[, source_year := sub$year[i]]
      dt_list[[i]] <- dt
    }
  }

  out <- eusilc_stack_union(dt_list)
  message(sprintf("    %s-file: stacked into %d rows x %d columns.",
                   register_type, nrow(out), ncol(out)))
  out
}
