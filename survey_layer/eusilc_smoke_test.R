# eusilc_smoke_test.R
# Validate the core reader against the Italy public-use sample.
# Run this BEFORE build_eusilc_database(), against the public-use files
# you already have (IT_2004d_EUSILC.csv, IT_2005d_EUSILC.csv, etc).
# It does not use the production folder/naming convention at all -- it
# calls eusilc_read_file() / eusilc_stack_union() / eusilc_to_numeric()
# directly on these specific files, just to confirm your R install
# parses Eurostat's quoting and "NA" tokens the way we expect.
#
# Edit sample_dir below to point at the folder containing the
# public-use sample files, then run this script.

sample_dir <- file.path(Sys.getenv("EUSILC_PUF_DIR", "<path to EU-SILC public-use files>"), "IT")  

d_files <- c("IT_2004d_EUSILC.csv", "IT_2005d_EUSILC.csv",
             "IT_2006d_EUSILC.csv", "IT_2007d_EUSILC.csv", "IT_2008d_EUSILC.csv")

cat("--- Reading D-files individually ---\n")
d_tables <- list()
for (f in d_files) {
  fp <- file.path(sample_dir, f)
  d_tables[[f]] <- eusilc_read_file(fp)
  cat(sprintf("  %s: %d rows x %d cols\n", f, nrow(d_tables[[f]]), ncol(d_tables[[f]])))
}

cat("\n--- Stacking D-files across years (union of columns) ---\n")
d_stack <- eusilc_stack_union(d_tables)
cat(sprintf("Stacked D: %d rows x %d cols\n", nrow(d_stack), ncol(d_stack)))
print(head(d_stack))

cat("\n--- Converting DB090 (household weight) to numeric ---\n")
d_stack <- eusilc_to_numeric(d_stack, "DB090")
cat(sprintf("Mean household weight across all years: %.2f\n",
            mean(d_stack$DB090, na.rm = TRUE)))
cat(sprintf("Number of NA after conversion: %d (should be 0 if all rows parsed)\n",
            sum(is.na(d_stack$DB090))))

cat("\n--- Reading the H-file (2006 only in this sample) ---\n")
h_tab <- eusilc_read_file(file.path(sample_dir, "IT_2006h_EUSILC.csv"))
cat(sprintf("H-file (2006): %d rows x %d cols\n", nrow(h_tab), ncol(h_tab)))
print(h_tab[1:3, 1:8])

cat("\nSmoke test complete. If the row/column counts above look sane and\n")
cat("DB090 has no unexpected NA, the reader is working correctly and you\n")
cat("can move on to build_eusilc_database().\n")
