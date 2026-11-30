# =====================================================================
# verify_bridge_vars.R
# ---------------------------------------------------------------------
# Confirms which activity-status variable is populated in which years of
# your merged EU-SILC data, and what codes each one actually carries, so
# you know which pre-2011 bridge path to use (see bridge_patch.R header).
#
# Run AFTER your usual setup:
#   setwd(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()))
#   pipeline_dir <- getwd()
#   source(file.path(pipeline_dir, "00_load_pipeline.R"))
#   cfg <- eusilc_config()
#   source(file.path(pipeline_dir, "verify_bridge_vars.R"))   # <- this file
# =====================================================================

verify_bridge_vars <- function(cfg = NULL, country = "ES", rds_path = NULL) {

  # ---- locate the merged file ----
  if (is.null(rds_path)) {
    if (!is.null(cfg) && !is.null(cfg$output_dir)) {
      rds_path <- file.path(cfg$output_dir,
                            sprintf("EU_SILC_CROSS_merged_%s.rds", country))
    } else {
      stop("Provide either cfg (with $output_dir) or an explicit rds_path.")
    }
  }
  if (!file.exists(rds_path)) stop("File not found: ", rds_path)

  cat("=====================================================================\n")
  cat("Activity-status bridge verification\n")
  cat("File:", rds_path, "\n")
  cat("=====================================================================\n\n")

  m <- readRDS(rds_path)
  m <- as.data.frame(m)                       # works whether it's a data.table or df
  yr_col <- if ("RB010" %in% names(m)) "RB010" else if ("DB010" %in% names(m)) "DB010" else NA
  if (is.na(yr_col)) stop("No RB010/DB010 survey-year column found.")
  m$.year <- suppressWarnings(as.integer(as.character(m[[yr_col]])))

  status_vars <- c("PL031","PL030","PL040A","RB211","PL111A","HB110","RB080","RB081")
  present <- status_vars[status_vars %in% names(m)]
  absent  <- setdiff(status_vars, present)
  cat("Columns PRESENT :", paste(present, collapse = ", "), "\n")
  cat("Columns ABSENT  :", if (length(absent)) paste(absent, collapse = ", ") else "(none)", "\n\n")

  # ---- helper: non-NA count per year for one variable ----
  nonNA_by_year <- function(v) {
    if (!(v %in% names(m))) return(NULL)
    x <- m[[v]]
    tapply(x, m$.year, function(z) sum(!is.na(z) & trimws(as.character(z)) != ""))
  }

  cat("---------------------------------------------------------------------\n")
  cat("NON-MISSING COUNT BY SURVEY YEAR (0 = variable not collected that year)\n")
  cat("---------------------------------------------------------------------\n")
  yrs <- sort(unique(m$.year))
  avail <- sapply(c("PL031","PL030","PL040A","RB211"), function(v) {
    tab <- nonNA_by_year(v)
    if (is.null(tab)) return(setNames(rep(NA_integer_, length(yrs)), yrs))
    out <- setNames(rep(0L, length(yrs)), as.character(yrs))
    out[names(tab)] <- as.integer(tab)
    out
  })
  print(avail)
  cat("\n")

  # ---- helper: value distribution (share %) for a variable in a year ----
  code_dist <- function(v, year) {
    if (!(v %in% names(m))) { cat("   ", v, "not present.\n"); return(invisible()) }
    sub <- m[m$.year == year, v]
    sub <- sub[!is.na(sub)]
    if (!length(sub)) { cat("   ", v, "in", year, ": no non-missing values.\n"); return(invisible()) }
    tb <- sort(round(100 * table(as.character(sub)) / length(sub), 1), decreasing = TRUE)
    cat("   ", v, "in", year, "(share % of non-missing, n =", length(sub), "):\n")
    print(tb)
    # show value labels if the column is haven_labelled
    lbl <- attr(m[[v]], "labels")
    if (!is.null(lbl)) { cat("      value labels:\n"); print(lbl) }
    invisible(tb)
  }

  # ---- pre-2011 diagnosis ----
  pre_yrs  <- yrs[yrs <= 2010]
  cat("---------------------------------------------------------------------\n")
  cat("PRE-2011 CODEBOOK CHECK\n")
  cat("---------------------------------------------------------------------\n")
  verdict_pre <- "UNKNOWN"
  if (length(pre_yrs)) {
    ty <- if (2005 %in% pre_yrs) 2005 else pre_yrs[1]
    cat("Using reference year:", ty, "\n\n")

    pl031_pre <- sum(!is.na(m[m$.year %in% pre_yrs, "PL031"])) > 0 && "PL031" %in% names(m)
    if (pl031_pre) {
      cat("PL031 IS populated pre-2011.\n")
      code_dist("PL031", ty)
      verdict_pre <- "A: use PL031 directly pre-2011 (delete the PL030 branch)."
    } else if ("PL030" %in% names(m)) {
      cat("PL031 is NOT populated pre-2011; inspecting PL030.\n")
      d <- code_dist("PL030", ty)
      # heuristic: is code 7 tiny (old=military) or large (harmonized=retired)?
      s7 <- if (!is.null(d) && "7" %in% names(d)) as.numeric(d["7"]) else NA
      s5 <- if (!is.null(d) && "5" %in% names(d)) as.numeric(d["5"]) else NA
      maxcode <- if (!is.null(d)) suppressWarnings(max(as.integer(names(d)), na.rm = TRUE)) else NA
      cat("\n   -> PL030 code-7 share =", ifelse(is.na(s7),"NA",s7), "% ;",
          "code-5 share =", ifelse(is.na(s5),"NA",s5), "% ; max code =", maxcode, "\n")
      if (!is.na(s7) && s7 < 3 && !is.na(maxcode) && maxcode <= 9) {
        verdict_pre <- "B: PL030 uses the OLD codebook (7=military). Use the .PL031_TO_PL030 remap in bridge_patch.R (already the default)."
      } else if (!is.na(s7) && s7 > 10 && !is.na(maxcode) && maxcode >= 11) {
        verdict_pre <- "C: PL030 appears HARMONIZED to PL031 codes. Set the pre-2011 remap to identity."
      } else {
        verdict_pre <- "AMBIGUOUS: inspect the value labels above and set the remap by hand."
      }
    } else {
      verdict_pre <- "Neither PL031 nor PL030 present pre-2011 -- status conditions can't be evaluated for those years."
    }
  } else {
    cat("No pre-2011 years in this file.\n")
  }

  # ---- 2021+ diagnosis ----
  post_yrs <- yrs[yrs >= 2021]
  cat("\n---------------------------------------------------------------------\n")
  cat("2021+ CODEBOOK CHECK (target for the fixed bridge = RB211)\n")
  cat("---------------------------------------------------------------------\n")
  verdict_post <- "UNKNOWN"
  if (length(post_yrs)) {
    ty2 <- post_yrs[length(post_yrs)]
    cat("Using reference year:", ty2, "\n\n")
    has_rb211  <- "RB211"  %in% names(m) && sum(!is.na(m[m$.year %in% post_yrs, "RB211"]))  > 0
    has_pl040a <- "PL040A" %in% names(m) && sum(!is.na(m[m$.year %in% post_yrs, "PL040A"])) > 0
    if (has_rb211)  code_dist("RB211", ty2)
    if (has_pl040a) code_dist("PL040A", ty2)
    if (has_rb211) {
      verdict_post <- "RB211 available 2021+ -> fixed bridge will work (inactive statuses correctly identified)."
    } else if (has_pl040a) {
      verdict_post <- "RB211 NOT available but PL040A is -> you can only identify employee/self-employed 2021+, NOT retired/unemployed. Consider PL032 if present."
    } else {
      verdict_post <- "Neither RB211 nor PL040A populated 2021+ -- check the merge."
    }
  } else {
    cat("No 2021+ years in this file.\n")
  }

  # ---- also confirm RB080 (age) and HB110 exist where expected ----
  cat("\n---------------------------------------------------------------------\n")
  cat("SUPPORTING VARIABLES\n")
  cat("---------------------------------------------------------------------\n")
  cat("RB080 (year of birth) present:", "RB080" %in% names(m),
      "| non-NA total:", if ("RB080" %in% names(m)) sum(!is.na(m$RB080)) else 0, "\n")
  if ("HB110" %in% names(m)) {
    hb <- nonNA_by_year("HB110"); hb <- hb[hb > 0]
    cat("HB110 populated in years:", paste(names(hb), collapse = ", "), "\n")
  }

  cat("\n=====================================================================\n")
  cat("VERDICT\n")
  cat("  Pre-2011 :", verdict_pre, "\n")
  cat("  2021+    :", verdict_post, "\n")
  cat("=====================================================================\n")

  invisible(list(availability = avail,
                 verdict_pre = verdict_pre,
                 verdict_post = verdict_post))
}

# ---- run it for ES (the country in your example) --------------------
# Explicit path form (matches what you pasted):
res_ES <- verify_bridge_vars(
  rds_path = file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database", "EU_SILC_CROSS_merged_ES.rds")
)

# Or, equivalently, via cfg (uncomment if you prefer):
# res_ES <- verify_bridge_vars(cfg = cfg, country = "ES")

# To sweep every country at once (optional):
# for (cc in cfg$countries) {
#   cat("\n\n##################  ", cc, "  ##################\n")
#   try(verify_bridge_vars(cfg = cfg, country = cc))
# }
