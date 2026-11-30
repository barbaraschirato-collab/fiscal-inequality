# =====================================================================
# hb110_validate_and_recode.R
# ---------------------------------------------------------------------
# RESOLUTION of the HB110 investigation.
#
# The variable was NEVER broken. The codebook in
# EU_SILC_Dictionary_Variables.xlsx is wrong. The authoritative codes
# (Methodological guidelines, 2024 Operation, p.131; "New, from 2021"):
#
#   1  One-person household
#   2  Lone parent with at least one child aged < 25
#   3  Lone parent with all children aged 25 or more
#   4  Couple without any child(ren)
#   5  Couple with at least one child aged < 25
#   6  Couple with all children aged 25 or more
#   7  Other type of household   (incl. ALL multigenerational households)
#
# Seven categories -- which is exactly why every country maxes out at 7.
# My earlier "children = 6,7,8,9,10" recode was therefore WRONG; the
# correct "has a child under 25" set is {2,5} (add {3,6} for adult
# children). "Childless" is {1,4}; 7 is ambiguous by construction.
#
# TWO SEPARATE PROBLEMS were found in the fiscal targeting:
#   (a) codebook error (above), and
#   (b) HB110=1 used as a PLACEHOLDER on 55 of 75 rows -- e.g. German
#       "Kinderbonus je Kind" and "Kindergelderhoehung" coded as
#       one-person households. Under the correct codebook this wrongly
#       restricts those measures to ~17-22% of the population.
#
# Italy: HB110 is 100% NA in the RAW UDB (confirmed), so it can never
# resolve there -- but no Italian measure uses an HB110 condition, so
# nothing is lost.
# =====================================================================

library(openxlsx)
base_dir <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")
fisc_dir <- file.path(base_dir, "Fiscal Incidence")

HB110_CHILD_U25 <- c(2, 5)          # lone parent / couple, >=1 child < 25
HB110_CHILD_ANY <- c(2, 3, 5, 6)    # incl. households whose children are 25+
HB110_CHILDLESS <- c(1, 4)
HB110_VALID     <- 1:7

## =====================================================================
## PART 1 -- validate the corrected codebook against composition
## =====================================================================
CCS <- c("DE","ES","FR","IE","IT","PT","NL","EL","FI","DK","BE","AT")
YEAR <- 2023
cat(sprintf("%-4s %8s %8s %9s %9s   %s\n",
            "CC","HB110=1","size1","HB110 2/5","kids<25","verdict"))
cat(strrep("-", 72), "\n")
for (cc in CCS) {
  f <- file.path(base_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cc))
  if (!file.exists(f)) next
  m <- as.data.frame(readRDS(f)); m <- m[as.integer(as.character(m$RB010)) == YEAR, ]
  if (!nrow(m)) next
  hb <- suppressWarnings(as.integer(as.character(m$HB110)))
  if (all(is.na(hb))) { cat(sprintf("%-4s  HB110 all NA at source (see IT)\n", cc)); next }

  hid <- intersect(c("RX030","RB040","HB030","DB030"), names(m))[1]
  w   <- suppressWarnings(as.numeric(m$RB050))
  sz  <- suppressWarnings(as.integer(m$HX040))
  age <- suppressWarnings(as.integer(as.character(m$RB010))) -
         suppressWarnings(as.integer(as.character(m$RB080)))
  # households containing someone under 25 who is NOT the only adult pair:
  n_u25 <- ave(as.integer(age < 25 & !is.na(age)), m[[hid]], FUN = sum)

  ws <- function(fl) { ok <- !is.na(w) & w > 0
                       100*sum(w[ok & fl %in% TRUE], na.rm=TRUE)/sum(w[ok], na.rm=TRUE) }
  a1 <- ws(hb == 1);        b1 <- ws(sz == 1)                 # test 1
  a2 <- ws(hb %in% HB110_CHILD_U25); b2 <- ws(sz >= 2 & n_u25 > 0)   # test 2
  ok <- abs(a1 - b1) < 3 && abs(a2 - b2) < 15
  cat(sprintf("%-4s %7.1f%% %7.1f%% %8.1f%% %8.1f%%   %s\n", cc, a1, b1, a2, b2,
              if (ok) "CONSISTENT" else "check"))
  rm(m); gc(verbose = FALSE)
}
cat("\n  TEST 1 (decisive): HB110==1 should equal the share in 1-person households.\n")
cat("  TEST 2 (indicative): HB110 in {2,5} vs households containing someone <25.\n")
cat("  Test 2 is only approximate -- a young childless couple both aged <25 has\n")
cat("  members under 25 but no children, so a modest gap is expected.\n\n")

## =====================================================================
## PART 2 -- apply the targeting corrections
## =====================================================================
# Driven by hb110_corrections_review.csv (75 rows):
#   DROP        56  non-restricting ranges (1-7, 1-8, 1-12, 1-14, 1..6)
#                   and HB110=1 placeholders on non-single-household measures
#   RECODE 2,5  17  child/family measures (Kinderbonus, Kindergeld, AKW,
#                   IACK, paternity leave, child/youth department lines)
#   KEEP         1  genuinely one-person targeted (NLD alleenverdieners)
#   REVIEW       1  NLD 1,2 -- decide by hand
REVIEW <- file.path(fisc_dir, "hb110_corrections_review.csv")
stopifnot(file.exists(REVIEW))
fx <- read.csv(REVIEW, stringsAsFactors = FALSE)
cat("actions:\n"); print(table(fx$action))

patch <- function(path) {
  if (!file.exists(path)) { cat("SKIP:", path, "\n"); return(invisible()) }
  wb <- loadWorkbook(path)
  d  <- readWorkbook(wb, sheet = "Data_Corrected", check.names = FALSE)
  if (!"HB110_corrected" %in% names(d)) { cat("no HB110_corrected in", basename(path), "\n"); return(invisible()) }

  n_drop <- 0; n_rec <- 0
  for (i in seq_len(nrow(fx))) {
    j <- which(d$row_id == fx$row_id[i]); if (!length(j)) next
    act <- fx$action[i]
    if (act == "DROP") {
      d$HB110_corrected[j] <- NA; n_drop <- n_drop + 1
      note <- sprintf("HB110: dropped (%s)", fx$reason[i])
    } else if (grepl("^RECODE", act)) {
      d$HB110_corrected[j] <- "2,5"; n_rec <- n_rec + 1
      note <- "HB110: recoded to 2,5 (lone parent / couple with child <25) per 2024 guidelines"
    } else next
    if (!"correction_notes" %in% names(d)) d$correction_notes <- ""
    d$correction_notes[j] <- paste0(ifelse(is.na(d$correction_notes[j]) |
                                    d$correction_notes[j] == "", "",
                                    paste0(d$correction_notes[j], "; ")), note)
  }
  removeWorksheet(wb, "Data_Corrected"); addWorksheet(wb, "Data_Corrected")
  writeData(wb, "Data_Corrected", d); saveWorkbook(wb, path, overwrite = TRUE)
  cat(sprintf("%s: dropped %d, recoded %d\n", basename(path), n_drop, n_rec))
}
patch(file.path(fisc_dir, "Fiscal_Dataset_MASTER_FINAL.xlsx"))
patch(file.path(fisc_dir, "Fiscal_Dataset_NEW6_MASTER.xlsx"))

cat("\nNEXT: restore_flag_by_rowid.R (openxlsx round-trip), then re-run the\n")
cat("engine, re-finalize, rebuild the rich file, re-merge.\n")

## =====================================================================
## ALSO UPDATE THE PREPARATION SCRIPT
## =====================================================================
# In prepare_fiscal_master.py, clean_value() currently maps
#     "with dependent children" -> '6,7,8,9,10'      WRONG
#     "no children"             -> '1,2,3,4,5'       WRONG
# Replace with:
#     "with dependent children" -> '2,5'   (or '2,3,5,6' incl. adult children)
#     "no children"             -> '1,4'
# and treat any code > 7 as invalid rather than expanding the range.
