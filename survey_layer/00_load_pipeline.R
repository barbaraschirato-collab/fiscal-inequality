# 00_load_pipeline.R
# Set this to the exact folder containing the eusilc_*.R files
# (verify with list.files() if unsure -- see chat for why). Forward
# slashes avoid R's backslash escape-sequence problem.
pipeline_dir <- Sys.getenv("EUSILC_PIPELINE_DIR", getwd())

if (!requireNamespace("data.table", quietly = TRUE)) {
  stop("Package 'data.table' is required. Install it with install.packages('data.table').")
}

source(file.path(pipeline_dir, "eusilc_config.R"))
source(file.path(pipeline_dir, "eusilc_build_inventory.R"))
source(file.path(pipeline_dir, "eusilc_read_file.R"))
source(file.path(pipeline_dir, "eusilc_stack_union.R"))
source(file.path(pipeline_dir, "eusilc_load_register.R"))
source(file.path(pipeline_dir, "eusilc_to_numeric.R"))
source(file.path(pipeline_dir, "build_eusilc_database.R"))
source(file.path(pipeline_dir, "eusilc_build_household.R"))
source(file.path(pipeline_dir, "eusilc_build_person.R"))
source(file.path(pipeline_dir, "eusilc_build_merged.R"))
source(file.path(pipeline_dir, "eusilc_build_views.R"))
source(file.path(pipeline_dir, "eusilc_split_master.R"))
source(file.path(pipeline_dir, "eusilc_build_views_lowmem.R"))
source(file.path(pipeline_dir, "eusilc_split_table_by_country.R"))
source(file.path(pipeline_dir, "eusilc_build_person_by_country.R"))
source(file.path(pipeline_dir, "eusilc_build_merged_by_country.R"))
source(file.path(pipeline_dir, "eusilc_combine_country_files.R"))
source(file.path(pipeline_dir, "eusilc_patch_country_years.R"))
source(file.path(pipeline_dir, "eusilc_patch_nonstandard_file.R"))
source(file.path(pipeline_dir, "eusilc_tag_cohorts.R"))
source(file.path(pipeline_dir, "eusilc_fix_longitudinal_weights.R"))
source(file.path(pipeline_dir, "eusilc_build_annual_panel.R"))
source(file.path(pipeline_dir, "eusilc_build_all_annual_panels.R"))
source(file.path(pipeline_dir, "eusilc_profile_negative_income.R"))
source(file.path(pipeline_dir, "eusilc_income_distribution.R"))
source(file.path(pipeline_dir, "eusilc_income_distribution_real.R"))
source(file.path(pipeline_dir, "eusilc_plot_distributions.R"))
source(file.path(pipeline_dir, "eusilc_plot_distributions_real.R"))
source(file.path(pipeline_dir, "eusilc_plot_trajectories.R"))
source(file.path(pipeline_dir, "eusilc_add_country.R"))
source(file.path(pipeline_dir, "eusilc_fiscal_instrument_analysis.R"))

message("EU-SILC R pipeline loaded.")

