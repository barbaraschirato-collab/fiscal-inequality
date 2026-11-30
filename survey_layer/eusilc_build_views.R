eusilc_build_views <- function(db, filter_current_members = TRUE) {
  # EUSILC_BUILD_VIEWS  Build household/person/merged views from a loaded db.
  # db is the list produced by build_eusilc_database() and read back with
  # readRDS() (or any list with $D, $R, $H, $P data.tables -- one release
  # type, i.e. cross OR long, not both at once).
  #
  # Returns a list with:
  #   household -- D+H joined, one row per household-year
  #   person    -- R+P joined, one row per person-year, with current_member flag
  #   merged    -- person joined onto household via RB040=DB030
  #
  # Example:
  #   cfg   <- eusilc_config()
  #   cross <- readRDS(file.path(cfg$output_dir, "EU_SILC_CROSS_master.rds"))
  #   views <- eusilc_build_views(cross)
  #   saveRDS(views, file.path(cfg$output_dir, "EU_SILC_CROSS_views.rds"))

  required <- c("D", "R", "H", "P")
  missing <- setdiff(required, names(db))
  if (length(missing) > 0) {
    stop(sprintf("db is missing table(s): %s", paste(missing, collapse = ", ")))
  }

  message("--- Building household dataset (D + H) ---")
  household <- eusilc_build_household(db$D, db$H)

  message("\n--- Building person dataset (R + P) ---")
  person <- eusilc_build_person(db$R, db$P)

  message("\n--- Building merged person-household dataset ---")
  merged <- eusilc_build_merged(person, household, filter_current_members = filter_current_members)

  list(household = household, person = person, merged = merged)
}
