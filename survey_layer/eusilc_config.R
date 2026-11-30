eusilc_config <- function() {
  # EUSILC_CONFIG  Central configuration for the EU-SILC loading pipeline.
  # Edit the values below to match your machine and your sample. Nothing
  # else in the pipeline should need to change if the folder/file naming
  # convention stays the same.

  cfg <- list()

  # ------------------------------------------------------------------
  # ROOT FOLDERS
  # Cross-sectional and longitudinal releases live in separate trees.
  # Structure expected below each root:
  #   <root>/<COUNTRY>/<YEAR>/UDB_<t><COUNTRY><yy><D|R|H|P>.csv
  #
  # Using forward slashes here -- R on Windows handles "/" fine in
  # file.path()/file.exists(), and it avoids having to double-escape
  # backslashes in an R string literal. Swap in your real path; if you'd
  # rather keep backslashes, write them as "\\\\" in R.
  # ------------------------------------------------------------------
  cfg$cross_root <- file.path(Sys.getenv("EUSILC_MICRODATA_DIR", "<path to EU-SILC UDB>"), "EU-SILC_CROSS_EU27_25-12")
  cfg$long_root  <- file.path(Sys.getenv("EUSILC_MICRODATA_DIR", "<path to EU-SILC UDB>"), "EU-SILC_LONG_EU27_25-12")

  # ------------------------------------------------------------------
  # COUNTRY SAMPLE (Eurostat 2-letter codes, matching your subfolder names)
  # Starting with the 5 countries you already have fiscal data for
  # (DE, ES, FR, IE, IT), to keep the build lighter while we confirm it
  # runs cleanly. Expand back to the full 13-country PhD sample
  # (add AT, BE, DK, EL, FI, NL, PT) once this is solid.
  # ------------------------------------------------------------------
  cfg$countries <- c("DE","ES","FR","IE","IT","PT",
                     "NL","EL","FI","DK","BE","AT")
  # ------------------------------------------------------------------
  # YEAR RANGE
  # ------------------------------------------------------------------
  cfg$years <- 2004:2024

  # ------------------------------------------------------------------
  # FILENAME PREFIX LETTER PER RELEASE TYPE
  # t = "c" for cross-sectional, t = "l" for longitudinal (confirmed).
  # ------------------------------------------------------------------
  cfg$type_prefix <- list(cross = "c", long = "l")

  # ------------------------------------------------------------------
  # REGISTER TYPES (the 4 files per country-year)
  #   D = Household Register   R = Personal Register
  #   H = Household Data       P = Personal Data
  # ------------------------------------------------------------------
  cfg$register_types <- c("D", "R", "H", "P")

  # ------------------------------------------------------------------
  # OUTPUT
  # ------------------------------------------------------------------
  cfg$output_dir <- file.path(getwd(), "EU_SILC_Database")

  # ------------------------------------------------------------------
  # MISSING VALUE TOKENS used by Eurostat in these files
  # ------------------------------------------------------------------
  cfg$missing_tokens <- c("NA", "")

  cfg
}
