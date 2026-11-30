# =============================================================================
# eusilc_coverage_endtoend.R  (v2 -- no-merge design)
#
# Each key variable lives in exactly ONE register (H/P/R/D), and coverage is a
# per-variable, per-register calculation -- so we do NOT merge. We read each
# variable from its own register, filtered to the country-year. This removes the
# joins that caused every crash and makes the whole thing fast.
#
# Portugal lives in its own merged file; we read the same columns from there.
# Run top to bottom (source or paste). Edit only `pipeline_dir`.
# =============================================================================

## ---- 0. SETTINGS ------------------------------------------------------------
pipeline_dir <- Sys.getenv("EUSILC_PIPELINE_DIR", getwd())
countries    <- c("DE","ES","FR","IE","IT","PT")

suppressPackageStartupMessages(library(data.table))
if (!requireNamespace("ggplot2", quietly = TRUE)) stop("install.packages('ggplot2')")
source(file.path(pipeline_dir, "eusilc_config.R"))
cfg <- eusilc_config()

## ---- 1. KEY VARIABLES, each tagged with its register + unit -----------------
# reg: which register file holds it (R/P/H/D). unit: "person" or "hh"
# (hh vars are deduplicated to households before computing coverage).
key_tbl <- data.frame(stringsAsFactors = FALSE, rbind(
  c("HY020",  "H", "hh",     "Disposable income (HY020)"),
  c("HH021",  "H", "hh",     "Tenure status (HH021)"),
  c("HB110",  "H", "hh",     "Household type (HB110)"),
  c("DB040",  "D", "hh",     "Region (DB040)"),
  c("PL031",  "P", "person", "Activity status (PL031)"),
  c("PL030",  "P", "person", "Activity status old (PL030)"),
  c("PL111A", "P", "person", "Economic sector (PL111A)"),
  c("PE040",  "P", "person", "Education attained (PE040)"),
  c("RB211",  "R", "person", "Activity status 2021+ (RB211)"),
  c("RB081",  "R", "person", "Age new (RB081)"),
  c("RB080",  "R", "person", "Year of birth (RB080)"),
  c("RB090",  "R", "person", "Sex (RB090)")
))
names(key_tbl) <- c("var","reg","unit","label")

## ---- 2. LOAD MASTER (5 countries) + PT merged, force year to integer --------
master <- readRDS(file.path(cfg$output_dir, "EU_SILC_CROSS_master.rds"))
reg <- list(R = master$R, P = master$P, H = master$H, D = master$D)
rm(master); gc()
yr_col   <- c(R="RB010", P="PB010", H="HB010", D="DB010")  # year column per register
cty_col  <- c(R="RB020", P="PB020", H="HB020", D="DB020")  # country column per register
hid_col  <- c(R="RB030", P="PB030", H="HB030", D="DB030")  # id used to dedupe hh (HB030/DB030 = hh id)
for (rt in names(reg)) {
  setDT(reg[[rt]])
  reg[[rt]][[yr_col[rt]]] <- as.integer(reg[[rt]][[yr_col[rt]]])
  setkeyv(reg[[rt]], c(cty_col[rt], yr_col[rt]))
}

pt <- readRDS(file.path(cfg$output_dir, "EU_SILC_CROSS_merged_PT.rds"))
if (!is.data.frame(pt)) pt <- pt[[which(sapply(pt, is.data.frame))[1]]]
setDT(pt)
pt_year <- intersect(c("RB010","year","PB010"), names(pt))[1]
pt[[pt_year]] <- as.integer(pt[[pt_year]])
cat(sprintf("Loaded master (R=%d,P=%d,H=%d,D=%d rows) + PT (%d rows).\n",
            nrow(reg$R), nrow(reg$P), nrow(reg$H), nrow(reg$D), nrow(pt)))

## ---- 3. helper: pull ONE variable's vector for a country-year ---------------
# returns list(x = value vector, f = flag vector, n = length) at the right unit,
# or NULL if the register/wave is absent. Handles the duplicate/case-variant
# columns (e.g. PL030 vs pl030) by preferring the exact upper-case name.
pick_col <- function(nms, v) {
  if (v %in% nms) return(v)                     # exact match preferred
  alt <- nms[toupper(nms) == toupper(v)]        # case-variant fallback
  if (length(alt)) alt[1] else NA_character_
}

get_var <- function(country, year, v, rt, unit) {
  # choose data source: PT from its merged frame, others from the register
  if (country == "PT") {
    d <- pt[pt[[pt_year]] == year]
    if (!nrow(d)) return(NULL)
    idc <- if (rt %in% c("H","D")) intersect(c("DB030","HB030","RX030"), names(d))[1] else NA
  } else {
    r <- reg[[rt]]
    if (is.null(r)) return(NULL)
    d <- r[.(country, year), nomatch = NULL]
    if (!nrow(d)) return(NULL)
    idc <- hid_col[rt]
  }
  vc <- pick_col(names(d), v)
  if (is.na(vc)) return(list(x = NA, f = NA, n = 0L, absent = TRUE))
  # dedupe to households for hh-level variables
  if (unit == "hh" && !is.na(idc) && idc %in% names(d)) d <- d[!duplicated(d[[idc]])]
  fc <- pick_col(names(d), paste0(v, "_F"))
  list(x = d[[vc]],
       f = if (!is.na(fc)) d[[fc]] else rep(NA_real_, nrow(d)),
       n = nrow(d), absent = FALSE)
}

## ---- 4. flags (numeric-coerced; set imputation codes for your vintage) ------
flag_is_missing <- function(f){ f<-suppressWarnings(as.numeric(f)); !is.na(f) & f < 0 }
flag_is_imputed <- function(f){ f<-suppressWarnings(as.numeric(f)); !is.na(f) & f > 0 & (floor(abs(f)) %% 10)!=0 }

## ---- 5. main loop -----------------------------------------------------------
rows <- list()
for (cty in countries) {
  message(sprintf("  %s ...", cty))
  for (yr in cfg$years) for (i in seq_len(nrow(key_tbl))) {
    kv <- key_tbl[i, ]
    g  <- tryCatch(get_var(cty, yr, kv$var, kv$reg, kv$unit), error = function(e) NULL)
    if (is.null(g)) next                                   # register/wave absent
    if (isTRUE(g$absent)) {                                # variable not in this wave
      rows[[length(rows)+1]] <- data.frame(country=cty, year=yr, var=kv$var, label=kv$label,
                                           n=NA, pct_present=NA, pct_missing_flag=NA, pct_imputed=NA, pct_nonzero=NA)
      next
    }
    x <- g$x; is_flow <- grepl("^(HY0|HY1|PY)", kv$var) & kv$var != "HY020"
    rows[[length(rows)+1]] <- data.frame(country=cty, year=yr, var=kv$var, label=kv$label,
                                         n = g$n,
                                         pct_present      = 100*mean(!is.na(x)),
                                         pct_missing_flag = 100*mean(flag_is_missing(g$f)),
                                         pct_imputed      = 100*mean(flag_is_imputed(g$f)),
                                         pct_nonzero      = if (is.numeric(x) && is_flow) 100*mean(x!=0, na.rm=TRUE) else NA_real_)
  }
}
cov <- do.call(rbind, rows)
stopifnot(!is.null(cov), nrow(cov) > 0)
message(sprintf("Assembled %d rows across %d country-years.",
                nrow(cov), length(unique(paste(cov$country, cov$year)))))
write.csv(cov, file.path(cfg$output_dir, "variable_coverage_by_country_year.csv"), row.names = FALSE)

## ---- 6. reliability summary -------------------------------------------------
m <- function(col) tapply(cov[[col]], cov$var, function(z) round(mean(z, na.rm=TRUE),1))
rel <- data.frame(var=names(m("pct_present")),
                  pct_present=as.numeric(m("pct_present")),
                  pct_imputed=as.numeric(m("pct_imputed")),
                  pct_nonzero=as.numeric(m("pct_nonzero")), stringsAsFactors=FALSE)
rel$label <- key_tbl$label[match(rel$var, key_tbl$var)]
rel <- rel[match(key_tbl$var, rel$var), c("var","label","pct_present","pct_imputed","pct_nonzero")]
write.csv(rel, file.path(cfg$output_dir, "variable_reliability_summary.csv"), row.names=FALSE)
message("Reliability summary (mean over waves):"); print(rel, row.names=FALSE)

## ---- 7. heatmap -------------------------------------------------------------
cov$label <- factor(cov$label, levels = rev(key_tbl$label))
p <- ggplot2::ggplot(cov, ggplot2::aes(factor(year), label, fill=pct_present)) +
  ggplot2::geom_tile(color="white", linewidth=0.3) +
  ggplot2::geom_text(ggplot2::aes(label=ifelse(is.na(pct_present),"\u2013",sprintf("%.0f",pct_present))), size=1.8) +
  ggplot2::facet_wrap(~country, ncol=2) +
  ggplot2::scale_fill_gradient(low="#fff5eb", high="#08306b", na.value="grey90", name="%", limits=c(0,100)) +
  ggplot2::labs(x=NULL, y=NULL, title="EU-SILC key-variable coverage (% non-missing) by country-year") +
  ggplot2::theme_minimal(base_size=8) +
  ggplot2::theme(axis.text.x=ggplot2::element_text(angle=90, vjust=0.5, size=5), panel.grid=ggplot2::element_blank())
ggplot2::ggsave(file.path(cfg$output_dir, "variable_coverage_heatmap.pdf"), p, width=13, height=10)

## ---- 8. diagnostics ---------------------------------------------------------
cat("\nCountries assembled:", paste(sort(unique(cov$country)), collapse=" "), "\n")
cat("Waves per country:\n"); print(table(unique(cov[,c("country","year")])$country))
cat("\n% non-missing by variable x year (0 = code absent that wave):\n")
print(round(xtabs(pct_present ~ var + year, cov)))
cat("\nMean sample size (n) by variable x country:\n")
print(round(tapply(cov$n, list(cov$var, cov$country), mean, na.rm=TRUE)))
write.csv(as.data.frame.matrix(xtabs(pct_present ~ var + year, cov)),
          file.path(cfg$output_dir, "coverage_pivot_by_year.csv"))
cat("\nDone. Outputs in:", cfg$output_dir, "\n")