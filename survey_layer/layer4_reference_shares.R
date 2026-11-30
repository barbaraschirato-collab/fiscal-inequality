# layer4_reference_shares.R
# -----------------------------------------------------------------------------
# Layer-4 validation, step 2: eligible shares.
#
# Computes the weighted share of the population satisfying
#   (a) the REFERENCE eligibility rule of each validation-subsample measure, and
#   (b) the pipeline's rule for the same measure, from the production file
#       Fiscal_Dataset_EUSILC_2004_2024_Eligibility.xlsx (as computed) and its
#       repaired copy _v2 (as the patched engine will read it),
# on the same EU-SILC merged files your engine uses, and reports the gap.
#
# Input: layer4_rules_long.csv (one row per condition)
#   source  : "reference" | "llm_production" | "llm_production_v2"
#   id      : COUNTRY_YEAR#row  (row = position of the measure in that country-year)
#   country : ISO-2 code used in the merged file names (EU_SILC_CROSS_merged_<CC>.rds)
#   year    : fiscal year = EU-SILC survey year used (RB010)
#   block   : OR-blocks; conditions inside a block are ANDed
#   var     : EU-SILC variable (empty when the rule is universal)
#   cond    : condition in the engine syntax (<=x, >=x, a-b, a|b, a,b, exact)
#   level   : "person" | "hh_any" (true if ANY household member satisfies it) | "universal"
#
# The evaluator follows eusilc_fiscal_eligibility_from_corrected_PATCHED.R:
# same apply_condition(), same PL031 year bridge (PL030 <= 2008, RB211/PL040A >= 2021),
# RB081 derived from RB010 - RB080, register-prefix equivalences, personal weights.
# Two additions, used only where stated:
#   - hh_any conditions (e.g. "a child aged 0-2 lives in the household"), evaluated per
#     household (RB040) and then applied to every member;
#   - allow_gt = TRUE also parses strict ">x" / "<x". The engine does NOT (so "PY090G >0"
#     is silently dropped there). The LLM rules are evaluated both ways:
#       llm_engine    : the production rule as the old engine applied it (no ">x")
#       llm_repaired  : the repaired production rule, ">x" parsed (patched engine)
# The reference uses HB110 in the OFFICIAL 2021+ codes (1-7), HB120 (household size),
# HY010 (gross household income), RB200, HS011/HS021/HS031 and PL040A: check that these
# are in the merged files; a missing variable is flagged, not silently ignored.
# Conditions with an unknown threshold ("<=?") are skipped and flagged: the reference
# share is then an UPPER bound.
#
# v4 (26 Sep): household id from RB030 (all persons, as in eusilc_build_merged.R); activity
# status harmonised to PL031 codes in every wave (PL030+PL040 <= 2008; PL032/RB211+PL040A+PL145
# >= 2021), which also corrects the RB211 code order (6 domestic, 7 military, 8 other);
# fallbacks PE020, PL140, HH020, HS010/020/030 for earlier waves (Methodological guidelines 2024,
# "Series' differences").
# v3 (25 Sep): household id = candidate present for the most persons (reported); PL111 read as
# grouped NACE Rev. 2 from 2009 (NACE 1.1 recode only up to 2008); HX040/HX060 used by the
# reference rules before 2021; NA household mapping -> not eligible.
# v2 (25 Sep): fallbacks for the reference and the repaired rules only -- household type and
# size derived from the register when HB110/HB120 are absent (HB110 exists only from 2021),
# RB211 bridged back to PL031 codes before 2021, PL040A -> PL040, PL111A -> PL111 (NACE 1.1:
# O->L, P->M, Q->N), HY010 -> HY020 (flagged in conditions_applied), household id detected
# among RB040/HB030/DB030/PX030; code lists matched case-insensitively. The llm_engine variant
# keeps no fallbacks, to mirror what produced the current shares.
#
# NOT TESTED on microdata (written in an environment without R or EU-SILC).
# A Python twin of the same logic was run on synthetic data. Please run it on one
# country first and eyeball the conditions_applied column.
#
# Example:
#   source("layer4_reference_shares.R")
#   res <- layer4_reference_shares(cfg, "layer4_rules_long.csv")
# -----------------------------------------------------------------------------

layer4_reference_shares <- function(cfg, rules_csv,
                                    out_csv = file.path(cfg$output_dir, "layer4_validation_shares.csv")) {

  rules <- read.csv(rules_csv, stringsAsFactors = FALSE,
                    colClasses = c(var = "character", cond = "character", level = "character"))
  rules$var[is.na(rules$var)]   <- ""
  rules$cond[is.na(rules$cond)] <- ""

  register_equiv <- c(DB010 = "RB010", DB020 = "RB020", DB030 = "RB040",
                      HB010 = "RB010", HB020 = "RB020", HB030 = "RB040",
                      PB020 = "RB020")
  PL031_TO_RB211 <- c("1"="1","2"="1","3"="1","4"="1","5"="2","6"="5",
                      "7"="3","8"="4","9"="6","10"="8","11"="7")
  PL031_TO_PL030 <- c("1"="1","2"="2","3"="1","4"="2","5"="3","6"="4",
                      "7"="5","8"="6","9"="8","10"="9","11"="7")

  split_codes <- function(cond) {
    x <- trimws(strsplit(gsub("[|]", ",", cond), ",")[[1]])
    x[x != ""]
  }

  apply_cond <- function(x, cond, varname, allow_gt) {
    cond  <- trimws(as.character(cond))
    if (varname == "DB040") {                 # NUTS: a NUTS-1 code selects all its NUTS-2 regions
      codes <- split_codes(cond)
      xs <- toupper(trimws(as.character(x)))
      return(Reduce(`|`, lapply(codes, function(cd) startsWith(xs, toupper(cd))), rep(FALSE, length(xs))))
    }
    x_num <- suppressWarnings(as.numeric(x))
    if (grepl("^(PY|HY)", varname)) x_num[is.na(x_num)] <- 0
    num <- "-?\\d+(\\.\\d+)?"
    if (allow_gt && grepl(paste0("^>\\s*", num, "$"), cond))
      return(!is.na(x_num) & x_num >  as.numeric(sub("^>\\s*", "", cond)))
    if (allow_gt && grepl(paste0("^<\\s*", num, "$"), cond))
      return(!is.na(x_num) & x_num <  as.numeric(sub("^<\\s*", "", cond)))
    if (grepl(paste0("^", num, "$"), cond))
      return(as.character(x) == cond | (!is.na(x_num) & x_num == as.numeric(cond)))
    if (grepl("^[A-Za-z]{1,3}$", cond))
      return(toupper(trimws(as.character(x))) == toupper(cond))
    if (grepl(paste0("^<=\\s*", num, "$"), cond))
      return(!is.na(x_num) & x_num <= as.numeric(sub("^<=\\s*", "", cond)))
    if (grepl(paste0("^>=\\s*", num, "$"), cond))
      return(!is.na(x_num) & x_num >= as.numeric(sub("^>=\\s*", "", cond)))
    if (grepl(paste0("^", num, "\\s*-\\s*", num, "$"), cond)) {
      p <- as.numeric(trimws(regmatches(cond, gregexpr(num, cond))[[1]]))
      p <- abs(p)   # "a-b" with a >= 0: the minus sign is the range separator
      return(!is.na(x_num) & x_num >= p[1] & x_num <= p[2])
    }
    if (grepl("^PL11", varname) || grepl("^PL110", varname)) {
      opts <- toupper(split_codes(cond))
      xs <- toupper(trimws(as.character(x)))
      return(vapply(strsplit(xs, "|", fixed = TRUE), function(z) any(z %in% opts), logical(1)))
    }
    if (grepl("[,|]", cond)) {
      opts <- split_codes(cond)
      xs <- trimws(as.character(x))
      xs <- sub("\\.0$", "", xs)
      return(toupper(xs) %in% toupper(opts))
    }
    rep(NA, length(x))
  }

  # value vector + (possibly translated) condition for one variable in one year
  # household id: the candidate present for the most persons (a P-file id such as PX030 is
  # missing for children, which would silently break household-level conditions)
  hh_id_col <- function(m) {
    cand <- intersect(c("RB040", ".HHID", "DB030", "HB030", "HH_ID", "hh_id", "hid", "household_id", "PX030"), names(m))
    if (!length(cand)) return(NA_character_)
    nna <- sapply(cand, function(x) sum(!is.na(m[[x]]) & as.character(m[[x]]) != ""))
    cand[which.max(nna)]
  }

  # household type (official 2021+ HB110 codes) and size derived from the personal register,
  # used when HB110 / HB120 are absent (HB110 exists only from 2021)
  derive_household <- function(m) {
    hc <- hh_id_col(m)
    if (is.na(hc) || !all(c("RB030", "RB010", "RB080") %in% names(m))) return(NULL)
    hh  <- as.character(m[[hc]]); pid <- as.character(m$RB030)
    age <- suppressWarnings(as.integer(m$RB010)) - suppressWarnings(as.integer(m$RB080))
    idin <- function(col) if (col %in% names(m)) { x <- as.character(m[[col]]); !is.na(x) & paste(hh, x) %in% paste(hh, pid) } else rep(FALSE, nrow(m))
    is_child   <- idin("RB220") | idin("RB230")          # father or mother lives in the household
    has_partner <- idin("RB240")                          # spouse/partner lives in the household
    size    <- ave(rep(1L, nrow(m)), hh, FUN = length)
    n_child <- ave(as.integer(is_child), hh, FUN = sum)
    n_child_lt25 <- ave(as.integer(is_child & !is.na(age) & age < 25), hh, FUN = sum)
    couple  <- ave(as.integer(has_partner & !is_child), hh, FUN = max) == 1
    type <- ifelse(size == 1, 1L,
            ifelse(!couple & n_child > 0 & size == n_child + 1, ifelse(n_child_lt25 > 0, 2L, 3L),
            ifelse( couple & n_child == 0 & size == 2, 4L,
            ifelse( couple & n_child > 0 & size == n_child + 2, ifelse(n_child_lt25 > 0, 5L, 6L), 7L))))
    list(HB110 = type, HB120 = size)
  }
  hh_cache <- NULL

  # grouped NACE values ("l - n", "b-e") -> first letter of each covered section, kept as a
  # "|"-separated string so that apply_cond can test membership letter by letter
  nace_letters <- function(x) {
    x <- toupper(gsub("\\s", "", as.character(x)))
    vapply(x, function(v) {
      if (is.na(v) || v == "") return(NA_character_)
      m <- regmatches(v, regexec("^([A-U])-([A-U])$", v))[[1]]
      if (length(m) == 3) return(paste(LETTERS[match(m[2], LETTERS):match(m[3], LETTERS)], collapse = "|"))
      v
    }, character(1), USE.NAMES = FALSE)
  }

  # RB211 / PL032 (2021+): 1 employed, 2 unemployed, 3 retired, 4 unable to work (health), 5 student,
  # 6 domestic tasks, 7 compulsory military/civilian service, 8 other   (Methodological guidelines 2024)
  RB211_TO_PL031 <- c("1" = "1,2,3,4", "2" = "5", "3" = "7", "4" = "8", "5" = "6", "6" = "10", "7" = "9", "8" = "11")

  # Harmonised PL031 (2009-2020 codes) for every year, from the variables of each wave:
  #   2004-2008  PL030 (1 FT, 2 PT, 3 unemployed, 4 student, 5 retired, 6 disabled, 7 military,
  #              8 domestic, 9 other) + PL040 (1,2 self-employed, 3 employee, 4 family worker)
  #   2009-2020  PL031 as is
  #   2021+      PL032 (or RB211) + PL040A (status in employment) + PL145 (1 full-time, 2 part-time)
  # Workers with no status in employment are counted as employees.
  harm_pl031 <- function(m, year) {
    num <- function(x) suppressWarnings(as.integer(as.character(x)))
    if (year <= 2008 && "PL030" %in% names(m)) {
      a <- num(m$PL030); a[!(a %in% 1:9)] <- NA
      out <- c(1L, 2L, 5L, 6L, 7L, 8L, 9L, 10L, 11L)[a]
      if ("PL040" %in% names(m)) { se <- num(m$PL040) %in% c(1L, 2L, 4L); out[a %in% 1:2 & se] <- out[a %in% 1:2 & se] + 2L }
      return(list(values = out, src = "PL030+PL040"))
    }
    if (year <= 2020 && "PL031" %in% names(m)) return(list(values = num(m$PL031), src = "PL031"))
    if (year >= 2021) {
      sv <- intersect(c("PL032", "RB211"), names(m)); sv <- sv[sapply(sv, function(x) !all(is.na(m[[x]])))][1]
      if (is.na(sv)) return(NULL)
      a <- num(m[[sv]]); a[!(a %in% 1:8)] <- NA
      out <- c(NA, 5L, 7L, 8L, 6L, 10L, 9L, 11L)[a]
      emp <- !is.na(a) & a == 1L
      se <- if ("PL040A" %in% names(m)) num(m$PL040A) %in% c(1L, 2L, 4L) else rep(FALSE, nrow(m))
      pt <- if ("PL145" %in% names(m)) num(m$PL145) %in% 2L else rep(FALSE, nrow(m))
      out[emp] <- ifelse(se[emp], ifelse(pt[emp], 4L, 3L), ifelse(pt[emp], 2L, 1L))
      return(list(values = out, src = paste0(sv, "+PL040A+PL145")))
    }
    NULL
  }
  ISCED11_TO_97 <- c("0" = "0", "00" = "0", "10" = "1", "20" = "2", "30" = "3", "34" = "3", "35" = "3", "39" = "3",
                     "40" = "4", "44" = "4", "45" = "4", "49" = "4", "50" = "5", "60" = "5", "70" = "5", "80" = "6")
  recode_cond <- function(cond, map) {
    x <- unique(unlist(strsplit(unname(map[split_codes(cond)]), ","))); x <- x[!is.na(x)]
    if (length(x)) paste(x, collapse = ",") else cond
  }
  NACE2_TO_NACE11 <- c(A = "A,B", O = "L", P = "M", Q = "N")   # public admin, education, health, agriculture

  resolve <- function(m, var, cond, year, fallbacks = FALSE) {
    v <- if (var %in% names(register_equiv)) unname(register_equiv[var]) else var
    if (v == "PB150" && !("PB150" %in% names(m))) v <- "RB090"
    if (v == "DEGURBA") v <- intersect(c("DEGURBA", "DB100"), names(m))[1]
    if (is.na(v)) return(NULL)
    present <- function(x) x %in% names(m) && !all(is.na(m[[x]]))
    if (v %in% c("RB081", "AGE")) {
      if (!all(c("RB010", "RB080") %in% names(m))) return(NULL)
      age <- suppressWarnings(as.integer(m$RB010)) - suppressWarnings(as.integer(m$RB080))
      return(list(values = age, cond = cond, var = "AGE[RB010-RB080]"))
    }
    if (fallbacks) {
      # activity status: evaluated on the harmonised PL031 in every year (see harm_pl031)
      if (v == "RB211" && !present("RB211")) { v <- "PL031"; cond <- recode_cond(cond, RB211_TO_PL031) }
      if (v == "PL031") {
        h <- harm_pl031(m, year)
        if (!is.null(h)) return(list(values = h$values, cond = cond, var = paste0("PL031[", h$src, "]")))
      }
      if (v == "PE021" && !present("PE021") && present("PE020"))       # PE020 before 2021; ISCED 1997 before 2014
        return(list(values = m$PE020, cond = if (year <= 2013) recode_cond(cond, ISCED11_TO_97) else cond, var = "PE020[fallback]"))
      if (v == "PL141") {                                              # PL140 before 2021: 1 permanent, 2 temporary
        codes <- split_codes(cond)
        if (!present("PL141") && present("PL140")) {
          nc <- if (all(codes %in% c("1", "2"))) cond else recode_cond(cond, c("11" = "2", "12" = "2", "21" = "1", "22" = "1"))
          return(list(values = m$PL140, cond = nc, var = "PL140[fallback]"))
        }
        if (year >= 2021 && all(codes %in% c("1", "2")))
          return(list(values = m$PL141, cond = recode_cond(cond, c("1" = "21,22", "2" = "11,12")), var = "PL141[2021 codes]"))
      }
      if (v == "HH021" && !present("HH021") && present("HH020"))       # HH020 before 2010
        return(list(values = m$HH020, cond = recode_cond(cond, c("1" = "1", "2" = "1", "3" = "2", "4" = "3", "5" = "4")), var = "HH020[fallback]"))
      for (a in c("HS011", "HS021", "HS031"))                          # HS010/HS020/HS030 before 2008
        if (v == a && !present(a) && present(sub("1$", "0", a)))
          return(list(values = m[[sub("1$", "0", a)]], cond = recode_cond(cond, c("1" = "1", "2" = "1", "3" = "2")), var = paste0(sub("1$", "0", a), "[fallback]")))
      if (v == "PL040A" && !present("PL040A") && present("PL040"))
        return(list(values = m$PL040, cond = cond, var = "PL040[fallback]"))
      if (v %in% c("HB110", "HB120") && !present(v)) {
        if (is.null(hh_cache)) hh_cache <<- derive_household(m)
        if (!is.null(hh_cache)) return(list(values = hh_cache[[v]], cond = cond, var = paste0(v, "[derived]")))
      }
      if (v == "HY010" && !present("HY010") && present("HY020"))
        return(list(values = m$HY020, cond = cond, var = "HY020[fallback for HY010]"))
      if (v == "PL111A" && !present("PL111A")) {
        codes <- split_codes(cond)
        if (year <= 2008) {                                          # NACE Rev. 1.1 (PL110 / PL111)
          src <- intersect(c("PL110", "PL111"), names(m)); src <- src[sapply(src, present)][1]
          if (!is.na(src)) {
            nc <- unique(unlist(strsplit(ifelse(codes %in% names(NACE2_TO_NACE11), NACE2_TO_NACE11[codes], codes), ",")))
            return(list(values = nace_letters(m[[src]]), cond = paste(nc, collapse = ","), var = paste0(src, "[fallback, NACE 1.1]")))
          }
        } else if (present("PL111")) {                               # NACE Rev. 2, grouped ("l - n")
          return(list(values = nace_letters(m$PL111), cond = paste(codes, collapse = ","), var = "PL111[fallback]"))
        }
      }
    }
    if (v == "PL031") {
      codes <- split_codes(cond)
      if (year <= 2008 && "PL030" %in% names(m)) {
        nc <- unique(unname(PL031_TO_PL030[codes])); nc <- nc[!is.na(nc)]
        return(list(values = m$PL030, cond = if (length(nc)) paste(nc, collapse = ",") else cond, var = "PL030[bridged]"))
      }
      if (year >= 2021) {
        in_work <- codes[codes %in% c("1","2","3","4")]
        if (length(in_work) == length(codes) && length(codes) > 0 && "PL040A" %in% names(m)) {
          nc <- c(if (any(codes %in% c("1","2"))) "3", if (any(codes %in% c("3","4"))) c("1","2","4"))
          return(list(values = m$PL040A, cond = paste(unique(nc), collapse = ","), var = "PL040A[bridged]"))
        }
        if ("RB211" %in% names(m)) {
          nc <- unique(unname(PL031_TO_RB211[codes])); nc <- nc[!is.na(nc)]
          return(list(values = m$RB211, cond = paste(nc, collapse = ","), var = "RB211[bridged]"))
        }
      }
    }
    if (!present(v)) return(NULL)
    list(values = m[[v]], cond = cond, var = v)
  }

  eval_rule <- function(m, rr, year, allow_gt, decode_html, fallbacks = FALSE) {
    flags <- character(0); applied <- character(0)
    if (all(rr$level == "universal")) return(list(mask = rep(TRUE, nrow(m)), applied = "(universal)", flags = ""))
    hc <- hh_id_col(m)
    hh <- if (!is.na(hc)) as.character(m[[hc]]) else NULL
    total <- rep(FALSE, nrow(m))
    for (b in sort(unique(rr$block))) {
      blk  <- rr[rr$block == b & rr$level != "universal", ]
      mask <- rep(TRUE, nrow(m))
      for (i in seq_len(nrow(blk))) {
        var <- blk$var[i]; cond <- blk$cond[i]
        if (decode_html) cond <- gsub("&gt;", ">", gsub("&lt;", "<", gsub("&amp;", "&", cond)))
        if (grepl("\\?", cond)) { flags <- c(flags, paste0(var, ": threshold missing (skipped)")); next }
        r <- resolve(m, var, cond, year, fallbacks)
        if (is.null(r)) { flags <- c(flags, paste0(var, ": variable missing")); next }
        res <- apply_cond(r$values, r$cond, if (grepl("^PL11", r$var)) r$var else var, allow_gt)
        if (all(is.na(res))) { flags <- c(flags, paste0(var, "=", cond, ": unparseable (dropped)")); next }
        res[is.na(res)] <- FALSE
        if (blk$level[i] == "hh_any") {
          if (is.null(hh)) { flags <- c(flags, paste0(var, ": no household id column found, hh condition skipped")); next }
          any_hh <- tapply(res, hh, any)
          res <- as.logical(any_hh[hh]); res[is.na(res)] <- FALSE
          applied <- c(applied, sprintf("B%d:%s=%s[hh-any]", b, r$var, r$cond))
        } else {
          applied <- c(applied, sprintf("B%d:%s=%s", b, r$var, r$cond))
        }
        mask <- mask & res
      }
      total <- total | mask
    }
    list(mask = total, applied = paste(applied, collapse = " & "), flags = paste(unique(flags), collapse = " | "))
  }

  wshare <- function(m, mask) {
    wcol <- intersect(c("RB050", "PB040", "RB050a"), names(m))[1]
    if (is.na(wcol)) return(100 * mean(mask))
    w <- suppressWarnings(as.numeric(m[[wcol]])); ok <- !is.na(w) & w > 0
    if (sum(w[ok]) == 0) return(NA_real_)
    100 * sum(w[mask & ok]) / sum(w[ok])
  }

  variants <- list(
    reference    = list(source = "reference",         allow_gt = TRUE,  decode = FALSE, fallbacks = TRUE),
    llm_engine   = list(source = "llm_production",    allow_gt = FALSE, decode = TRUE,  fallbacks = FALSE),  # what produced the current shares
    llm_repaired = list(source = "llm_production_v2", allow_gt = TRUE,  decode = TRUE,  fallbacks = TRUE)    # repaired file + patched engine
  )

  out <- list()
  for (cc in sort(unique(rules$country))) {
    mpath <- file.path(cfg$output_dir, sprintf("EU_SILC_CROSS_merged_%s.rds", cc))
    if (!file.exists(mpath)) { message("No merged file for ", cc, " - skipped"); next }
    message("Loading ", cc)
    m_all <- readRDS(mpath)
    rc <- rules[rules$country == cc, ]
    for (yr in sort(unique(rc$year))) {
      m <- m_all[as.character(m_all$RB010) == as.character(yr), ]
      hh_cache <- NULL
      if (nrow(m) == 0) { message("  no EU-SILC data for ", cc, " ", yr); next }
      # household id for every person: RB040, or, in cross-sectional files, the personal id RB030
      # without its last two digits (as in eusilc_build_merged.R). PX030 exists only for persons 16+.
      if (!("RB040" %in% names(m)) && "RB030" %in% names(m)) {
        pid <- if (is.numeric(m$RB030)) sprintf("%.0f", m$RB030) else trimws(as.character(m$RB030))
        m$.HHID <- ifelse(is.na(m$RB030), NA, substr(pid, 1, nchar(pid) - 2))
        nd <- sum(duplicated(pid[!is.na(m$RB030)]))
        if (nd > 0) message(sprintf("  %s %s  WARNING: %d duplicated RB030 (UDB note: some 2014 releases had redundant ids after anonymisation)", cc, yr, nd))
        if ("PX030" %in% names(m)) {
          px <- if (is.numeric(m$PX030)) sprintf("%.0f", m$PX030) else trimws(as.character(m$PX030))
          ok <- !is.na(m$PX030)
          message(sprintf("  %s %s  household id from RB030 agrees with PX030 for %.1f%% of persons 16+",
                          cc, yr, 100 * mean(m$.HHID[ok] == px[ok])))
        }
      }
      chk <- c("RB040", "RB030", "DB030", "PX030", "HB110", "HB120", "HX040", "HX060", "HY010", "PL111A", "PL111", "PL110",
               "PL030", "PL031", "PL032", "RB211", "PL040A", "PL040", "PL145", "PL140", "PL141", "PE020", "PE021", "HH020", "HH021", "HS011", "RB200")
      av  <- sapply(chk, function(x) x %in% names(m) && !all(is.na(m[[x]])))
      message(sprintf("  %s %s  available: %s | absent: %s", cc, yr, paste(chk[av], collapse = " "), paste(chk[!av], collapse = " ")))
      hc <- hh_id_col(m)
      message(sprintf("  %s %s  household id used: %s (%d of %d persons)", cc, yr, hc,
                      if (is.na(hc)) 0L else sum(!is.na(m[[hc]])), nrow(m)))
      if ("PL111" %in% names(m)) message("  PL111 values: ", paste(head(sort(unique(as.character(m$PL111))), 15), collapse = " / "))
      for (id in unique(rc$id[rc$year == yr])) {
        row <- list(id = id, country = cc, year = yr)
        for (vn in names(variants)) {
          v  <- variants[[vn]]
          rr <- rc[rc$id == id & rc$source == v$source, ]
          if (nrow(rr) == 0) { row[[paste0("share_", vn)]] <- NA; next }
          e <- eval_rule(m, rr, yr, v$allow_gt, v$decode, v$fallbacks)
          row[[paste0("share_", vn)]]      <- round(wshare(m, e$mask), 2)
          row[[paste0("applied_", vn)]]    <- e$applied
          row[[paste0("flags_", vn)]]      <- e$flags
        }
        out[[length(out) + 1]] <- as.data.frame(row, stringsAsFactors = FALSE)
      }
    }
    rm(m_all); gc(verbose = FALSE)
  }
  if (!length(out)) { message("Nothing computed."); return(invisible(NULL)) }
  res <- do.call(rbind, lapply(out, function(d) { d[setdiff(unique(unlist(lapply(out, names))), names(d))] <- NA; d }))
  res$gap_engine_pp   <- res$share_llm_engine   - res$share_reference
  res$gap_repaired_pp <- res$share_llm_repaired - res$share_reference
  write.csv(res, out_csv, row.names = FALSE)
  message("Saved ", out_csv)
  s <- res[!is.na(res$share_reference) & !is.na(res$share_llm_engine), ]
  if (nrow(s)) {
    message(sprintf("n = %d | median |gap| engine = %.1f pp | repaired = %.1f pp | within 5 pp: %d%% / %d%% | Spearman = %.2f",
                    nrow(s), median(abs(s$gap_engine_pp)), median(abs(s$gap_repaired_pp), na.rm = TRUE),
                    round(100 * mean(abs(s$gap_engine_pp) <= 5)), round(100 * mean(abs(s$gap_repaired_pp) <= 5, na.rm = TRUE)),
                    suppressWarnings(cor(s$share_reference, s$share_llm_engine, method = "spearman"))))
  }
  invisible(res)
}
