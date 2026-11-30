eusilc_build_inventory <- function(cfg, release_type = c("cross", "long")) {
  # EUSILC_BUILD_INVENTORY  Scan the expected folder tree and list every file.
  # inv <- eusilc_build_inventory(cfg, "cross") or "long". Returns a
  # data.frame with one row per (country, year, register type)
  # combination, the full file path, and whether the file actually
  # exists on disk. Lets you audit gaps (missing country-years) before
  # loading, rather than discovering them mid-run.

  release_type <- match.arg(release_type)

  if (release_type == "cross") {
    root <- cfg$cross_root
    prefix <- cfg$type_prefix$cross
  } else {
    root <- cfg$long_root
    prefix <- cfg$type_prefix$long
  }

  grid <- expand.grid(
    country = cfg$countries,
    year = cfg$years,
    register_type = cfg$register_types,
    stringsAsFactors = FALSE
  )

  yy <- sprintf("%02d", grid$year %% 100)
  file_name <- sprintf("UDB_%s%s%s%s.csv", prefix, grid$country, yy, grid$register_type)
  year_folder <- file.path(root, grid$country, as.character(grid$year))
  file_path <- file.path(year_folder, file_name)

  inv <- data.frame(
    country = grid$country,
    year = grid$year,
    register_type = grid$register_type,
    file_path = file_path,
    exists = file.exists(file_path),
    stringsAsFactors = FALSE
  )

  inv
}
