# =====================================================================
# finalize_eligibility_shares.R   (v2 — with confidence + geo layer)
# ---------------------------------------------------------------------
# Joins the weighted eligible_pct from the six eligibility_corrected_<CC>.csv
# files onto Data_Corrected in the master workbook and appends SEVEN columns:
#
#   eligible_share_pct              weighted share, 0-100 (RB050)
#   eligibility_status              OK | PARTIAL | UNUSABLE | NO CONDITIONS | NO DATA FOR YEAR
#   eligibility_conditions_applied  the conditions actually evaluated (bridge notes kept)
#   eligibility_flag                status_token_all_recompute | HB110=1_placeholder_review
#                                   | income_threshold_suspect | (blank)
#   eligibility_confidence          ok | low | flagged   (usable rows only)
#   geo_scale_weight                NUTS2-within-NUTS1 population weight applied
#   eligible_share_pct_geo          region measures scaled to their NUTS2 footprint
#
# CONFIDENCE:
#   flagged = data problem: "=all" spurious 0, HB110=1 placeholder, or an
#             HY020 income threshold < EUR3,000 (likely unit/benefit error)
#   low     = structurally over-broad: age-only proxy, or NUTS1-region-only
#   ok      = everything else
# Use eligibility_confidence to down-weight (low) / exclude (flagged) in s_im.
#
# GEO WEIGHTS: read from region_nuts2_scaling.csv if it sits next to the
#   master or in output_dir (columns NUTS2 + a *within_NUTS1* share column);
#   otherwise the APPROX built-in defaults below are used. REPLACE the
#   defaults with exact Eurostat demo_r_pjangrp3 shares for the thesis.
#
# ONE-LINE ENGINE FIX for the "=all" token (add to apply_condition, right
# after `cond <- trimws(as.character(cond))`), then those rows self-heal:
#   if (tolower(cond) %in% c("all","any","*")) return(rep(TRUE, length(x)))
#
# Run after setup: setwd + source("00_load_pipeline.R") + cfg <- eusilc_config()
# =====================================================================

suppressWarnings(suppressMessages({
  if (!requireNamespace("openxlsx", quietly = TRUE))
    stop("Install openxlsx: install.packages('openxlsx')")
  library(openxlsx)
}))

# ---- APPROX NUTS2-within-NUTS1 population shares (2011-2020 avg). VERIFY. ----
.GEO_W_DEFAULT <- c(
  ITF1=0.094, ITF2=0.022, ITF3=0.417, ITF4=0.291, ITF5=0.041, ITF6=0.140,
  ITC1=0.273, ITC2=0.008, ITC3=0.097, ITC4=0.621,
  ITH1=0.045, ITH2=0.047, ITH3=0.422, ITH4=0.105, ITH5=0.384,
  ITI1=0.308, ITI2=0.073, ITI3=0.128, ITI4=0.489,
  ITG1=0.746, ITG2=0.254
)

load_geo_weights <- function(search_dirs) {
  for (d in search_dirs) {
    f <- file.path(d, "region_nuts2_scaling.csv")
    if (file.exists(f)) {
      tab <- read.csv(f, stringsAsFactors = FALSE)
      key <- names(tab)[grepl("NUTS2", names(tab), ignore.case = TRUE)][1]
      val <- names(tab)[grepl("within_NUTS1", names(tab), ignore.case = TRUE)][1]
      if (!is.na(key) && !is.na(val)) {
        w <- setNames(suppressWarnings(as.numeric(tab[[val]])), toupper(trimws(tab[[key]])))
        w <- w[!is.na(w)]
        message(sprintf("Geo weights loaded from %s (%d regions).", f, length(w)))
        return(w)
      }
    }
  }
  message("Geo weights: using built-in APPROX defaults (verify against Eurostat).")
  .GEO_W_DEFAULT
}

# ---- per-row string helpers (match the Python finalization exactly) ----
.binding_parts <- function(cond) {
  parts <- trimws(strsplit(cond, "&", fixed = TRUE)[[1]])
  parts[parts != "" & !grepl("^RB020=[A-Za-z]{2}$", parts)]
}
.age_only <- function(cond) { p <- .binding_parts(cond); length(p) > 0 && all(grepl("RB08[01]", p)) }
.region_only <- function(cond) { p <- .binding_parts(cond); length(p) > 0 && all(grepl("DB040", p)) }
.min_thr <- function(cond) {
  m <- regmatches(cond, gregexpr("HY020=?<=\\s*[0-9.]+", cond, perl = TRUE))[[1]]
  if (length(m) == 0) return(NA_real_)
  suppressWarnings(min(as.numeric(sub(".*<=\\s*", "", m)), na.rm = TRUE))
}
.geo_weight <- function(orig, W) {
  if (is.na(orig) || orig == "") return(1)
  toks <- unlist(strsplit(gsub(" ", "", orig), "[|,]"))
  toks <- toks[toks != ""]
  if (length(toks) == 1 && toks[1] %in% names(W)) return(round(unname(W[toks[1]]), 4))
  if (length(toks) >= 1 && all(nchar(toks) == 4) && all(toks %in% names(W)))
    return(round(min(sum(W[toks]), 1), 4))
  1
}

finalize_eligibility_shares <- function(cfg,
    master_path,
    out_path = file.path(dirname(master_path),
                         "Fiscal_Dataset_MASTER_FINAL_with_shares.xlsx"),
    countries = cfg$countries) {

  W <- load_geo_weights(c(dirname(master_path), cfg$output_dir, getwd()))

  # ---- 1. gather CSVs ----
  elig <- do.call(rbind, lapply(countries, function(cc) {
    f <- file.path(cfg$output_dir, sprintf("eligibility_corrected_%s.csv", cc))
    if (!file.exists(f)) { warning("missing: ", f); return(NULL) }
    d <- read.csv(f, stringsAsFactors = FALSE)
    d$eligible_pct <- suppressWarnings(as.numeric(d$eligible_pct))
    d[, c("row_id","country","status","conditions","eligible_pct")]
  }))
  message(sprintf("Loaded %d eligibility rows.", nrow(elig)))

  # ---- 2. read master, bring in DB040 for geo ----
  wb <- loadWorkbook(master_path)
  dc <- readWorkbook(wb, sheet = "Data_Corrected")
  stopifnot("row_id" %in% names(dc))
  geo_cols <- intersect(c("DB040_original","DB040_corrected"), names(dc))
  elig <- merge(elig, dc[, c("row_id", geo_cols)], by = "row_id", all.x = TRUE, sort = FALSE)

  # ---- 3. derived flags / confidence / geo ----
  cond <- ifelse(is.na(elig$conditions), "", elig$conditions)
  alltok <- grepl("=all\\b", cond)
  hb1    <- grepl("HB110=1(?![-,0-9|])", cond, perl = TRUE)
  thr    <- vapply(cond, .min_thr, numeric(1))
  thrbad <- !is.na(thr) & thr < 3000
  ageo   <- vapply(cond, .age_only, logical(1))
  rego   <- vapply(cond, .region_only, logical(1))
  usable <- elig$status %in% c("OK","PARTIAL")

  flag <- rep("", nrow(elig))
  flag[alltok] <- "status_token_all_recompute"
  flag[hb1 & flag == ""] <- "HB110=1_placeholder_review"
  flag[thrbad & flag == ""] <- "income_threshold_suspect"

  conf <- rep("", nrow(elig))
  conf[usable] <- "ok"
  conf[usable & (ageo | rego)] <- "low"
  conf[usable & (alltok | hb1 | thrbad)] <- "flagged"

  share <- round(elig$eligible_pct, 3)
  share[alltok] <- NA_real_                      # null spurious zeros

  gw <- if (length(geo_cols) && "DB040_original" %in% geo_cols)
          vapply(elig$DB040_original, .geo_weight, numeric(1), W = W) else rep(1, nrow(elig))
  geo <- round(elig$eligible_pct, 3)
  reg_rows <- grepl("DB040", cond) & !is.na(elig$eligible_pct)
  geo[reg_rows] <- round(elig$eligible_pct[reg_rows] * gw[reg_rows], 3)

  keep <- data.frame(
    row_id = elig$row_id,
    eligible_share_pct = share,
    eligibility_status = elig$status,
    eligibility_conditions_applied = elig$conditions,
    eligibility_flag = flag,
    eligibility_confidence = conf,
    geo_scale_weight = gw,
    eligible_share_pct_geo = geo,
    stringsAsFactors = FALSE
  )

  # ---- 4. join onto master (idempotent), write back ----
  dc <- dc[, setdiff(names(dc), names(keep)[-1]), drop = FALSE]
  dc <- merge(dc, keep, by = "row_id", all.x = TRUE, sort = FALSE)
  dc <- dc[order(dc$row_id), ]

  removeWorksheet(wb, "Data_Corrected")
  addWorksheet(wb, "Data_Corrected")
  writeData(wb, "Data_Corrected", dc)
  saveWorkbook(wb, out_path, overwrite = TRUE)

  message(sprintf("Saved: %s", out_path))
  message(sprintf("  shares: %d | OK+PARTIAL: %d | confidence ok/low/flagged: %d/%d/%d | geo-scaled: %d",
    sum(!is.na(dc$eligible_share_pct)),
    sum(dc$eligibility_status %in% c("OK","PARTIAL"), na.rm = TRUE),
    sum(dc$eligibility_confidence == "ok", na.rm = TRUE),
    sum(dc$eligibility_confidence == "low", na.rm = TRUE),
    sum(dc$eligibility_confidence == "flagged", na.rm = TRUE),
    sum(!is.na(dc$eligible_share_pct) & dc$eligible_share_pct != dc$eligible_share_pct_geo, na.rm = TRUE)))
  invisible(dc)
}

# ---- run ----
# EDIT base_dir to your EU_SILC_Database folder (where eligibility_corrected_*.csv
# were written). Paths are set explicitly so this does NOT depend on getwd()/cfg.
base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")

if (!dir.exists(base_dir))
  stop("base_dir not found -- set it to the folder holding eligibility_corrected_*.csv")
cfg$output_dir <- base_dir   # override any stale getwd()-derived path

master_path <- file.path(base_dir, "Fiscal Incidence", "Fiscal_Dataset_MASTER_FINAL.xlsx")
if (!file.exists(master_path))
  stop("master not found at: ", master_path,
       "\n  -> fix the 'Fiscal Incidence/Fiscal_Dataset_MASTER_FINAL.xlsx' part of master_path.")

# quick pre-flight: are the six CSVs where we expect them?
.missing <- Filter(function(cc) !file.exists(file.path(base_dir,
              sprintf("eligibility_corrected_%s.csv", cc))), cfg$countries)
if (length(.missing))
  stop("CSV(s) not in base_dir for: ", paste(.missing, collapse=", "),
       "\n  -> point base_dir at the folder where the engine saved them.")

if (!exists("SKIP_AUTORUN")) finalize_eligibility_shares(cfg, master_path)
