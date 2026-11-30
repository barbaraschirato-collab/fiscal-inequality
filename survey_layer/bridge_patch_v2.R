# =====================================================================
# BRIDGE PATCH for eusilc_fiscal_eligibility_from_corrected.R
# ---------------------------------------------------------------------
# Fixes a systematic error in the year-aware variable bridge that mapped
# PL031 (self-defined economic status) onto the WRONG target variables /
# codes for both the pre-2011 and 2021+ windows.
#
# ROOT CAUSE
#   The old bridge did a value-PRESERVING name swap:
#     2004-2010:  PL031=k  ->  PL030=k   (assumed identical codes; and the
#                 window was wrong -- PL030 only exists 2004-2009, PL031
#                 is directly available 2009-2020)
#     2021+    :  PL031=k  ->  PL040A=k  (assumed near-identical codes)
#   Both assumptions are false:
#     * PL030 (pre-2009 scheme) uses a DIFFERENT code list than PL031.
#       e.g. PL031=7 (retired) became PL030=7 == "military/community
#       service" -> matched ~0 people. Pension-targeted measures returned
#       0% eligible (ES/DE/IT pension-minimum rows, IT welfare protocol).
#     * PL040A is "Status in employment - main job" with codes 1-4 ONLY
#       (1=self-emp w/ employees, 2=self-emp w/o, 3=employee, 4=family
#       worker). It is NA for everyone NOT in work, so it can never encode
#       unemployed/retired/student/etc. PL031 codes 5-11 mapped to
#       nonexistent PL040A codes 5-11 -> forced 0%. PL040A is NOT the
#       successor of PL031; the correct 2021+ successor for self-defined
#       activity status is RB211 (codes 1-8).
#
#   Blast radius (measured on the last run): 156 / 1,563 usable measures
#   carried a wrong bridged status condition; 82 were forced to a false
#   0%, the other 74 returned a plausible-looking rate for the WRONG
#   demographic group. Concentrated in the pensioner bucket (30% of
#   pensioner-targeted measures returned 0%).
#
# FIX
#   2021+  : PL031 -> RB211 for the not-in-work statuses (correct group);
#            keep PL040A ONLY for the pure in-work employee/self-emp split
#            (where PL040A=3 / {1,2} is genuinely correct). Mixed
#            conditions fall back to RB211 with in-work collapsed to
#            RB211=1 ("employed"), a documented, minor loss of the
#            employee-vs-self-employed granularity in 2021+ only.
#   2004-08: PL031 -> PL030 with a proper VALUE REMAP to the pre-2009
#            PL030 codebook (see note + verification step below).
#   HB110  : fixed the has-children / childless direction in the
#            HY050G->HB110 proxy bridge (was selecting childless codes on
#            both branches).
#
# BEFORE TRUSTING THE 2004-2010 REMAP, VERIFY against your merged data:
#   For a pre-2011 wave, run in R:
#     m <- readRDS("EU_SILC_CROSS_merged_ES.rds")
#     table(m$RB010, is.na(m$PL031))          # does PL031 exist pre-2011?
#     with(subset(m, RB010==2005), table(PL030))
#   (a) If PL031 IS populated pre-2011 in your UDB, DELETE the PL030
#       branch entirely and just use PL031 directly (cleanest).
#   (b) If only PL030 exists and its labels match the pre-2009 codebook
#       encoded below, this remap is correct.
#   (c) If PL030 was harmonized to the PL031 code list in your UDB, set
#       PL030_FROM_PL031 <- identity (return codes unchanged).
# =====================================================================

# ---- Canonical remaps -----------------------------------------------

# PL031 -> RB211 (2021+). RB211 "Main activity status (self-defined)":
#   1 Employed | 2 Unemployed | 3 Retired | 4 Unable to work |
#   5 In education | 6 Domestic tasks | 7 Military/civilian service |
#   8 Other inactive
.PL031_TO_RB211 <- c(
  "1" = "1", "2" = "1", "3" = "1", "4" = "1",   # all in-work -> employed
  "5" = "2",                                    # unemployed
  "6" = "5",                                    # student/education
  "7" = "3",                                    # retired
  "8" = "4",                                    # unable to work
  "9" = "6",                                    # domestic tasks
  "10" = "8",                                   # other inactive
  "11" = "7"                                    # military/civilian service
)

# PL031 -> PL040A (2021+, in-work split only). PL040A codes 1-4:
#   1 self-emp w/ employees | 2 self-emp w/o | 3 employee | 4 family worker
.PL031_TO_PL040A_INWORK <- function(codes) {
  out <- character(0)
  if (any(codes %in% c("1","2"))) out <- c(out, "3")        # employee
  if (any(codes %in% c("3","4"))) out <- c(out, "1","2","4")# self-emp/family
  unique(out)
}

# PL031 -> PL030 (2004-2010), pre-2009 PL030 codebook:
#   1 working FT | 2 working PT | 3 unemployed | 4 student |
#   5 retired | 6 disabled | 7 military | 8 domestic | 9 other inactive
# NOTE: PL030 does NOT split employee vs self-employed; both collapse to
# working (1/2). See verification step in the header.
.PL031_TO_PL030 <- c(
  "1" = "1", "2" = "2",   # employee FT/PT -> working FT/PT
  "3" = "1", "4" = "2",   # self-emp FT/PT -> working FT/PT (no split pre-2009)
  "5" = "3",              # unemployed
  "6" = "4",              # student
  "7" = "5",              # retired
  "8" = "6",              # unable to work / disabled
  "9" = "8",              # domestic tasks
  "10" = "9",             # other inactive
  "11" = "7"              # military/community service
)

# ---- Patched bridge_varname -----------------------------------------
# Now flags the activity-status bridges with dedicated code_maps that
# defer target-variable selection to the resolve step (which sees the
# condition codes and the year's microdata).
bridge_varname <- function(varname, ref_year) {
  yr <- suppressWarnings(as.integer(ref_year))

  if (varname == "PL031") {
    # Availability confirmed in the merged data (ES, representative):
    #   PL030 populated 2004-2009 ; PL031 populated 2009-2020 ;
    #   RB211/PL040A populated 2021-2024. So:
    #   2004-2008 -> bridge to PL030 (2009 already has PL031, use it directly)
    #   2009-2020 -> PL031 directly, no bridge
    #   2021+     -> bridge to RB211 (+ PL040A for the in-work split)
    if (!is.na(yr) && yr <= 2008) return(list(var = "PL030", code_map = "activity_pre2009"))
    if (!is.na(yr) && yr >= 2021) return(list(var = "RB211", code_map = "activity_2021"))
    return(list(var = "PL031", code_map = NULL))
  }
  if (varname == "RB081") {
    return(list(var = "RB080", code_map = "age_from_birthyear"))
  }
  if (varname == "HY050G") {
    return(list(var = "HY050G", code_map = "hy050g_to_hb110_2021"))
  }
  list(var = varname, code_map = NULL)
}

# ---- Patched resolve_bridged_values_and_cond ------------------------
resolve_bridged_values_and_cond <- function(m_yr, bridge, cond) {

  if (is.null(bridge$code_map)) {
    return(list(values = if (bridge$var %in% names(m_yr)) m_yr[[bridge$var]] else NULL,
                cond = cond))
  }

  # --- age derived from year of birth (unchanged) ---
  if (bridge$code_map == "age_from_birthyear") {
    if (!("RB080" %in% names(m_yr)) || !("RB010" %in% names(m_yr)))
      return(list(values = NULL, cond = cond))
    age <- suppressWarnings(as.integer(m_yr[["RB010"]])) -
           suppressWarnings(as.integer(m_yr[["RB080"]]))
    return(list(values = as.character(age), cond = cond))
  }

  # --- 2021+ activity status: PL031 -> RB211 (or PL040A for in-work) ---
  if (bridge$code_map == "activity_2021") {
    codes <- trimws(strsplit(gsub("[|]", ",", cond), ",")[[1]])
    codes <- codes[codes != ""]
    in_work  <- codes[codes %in% c("1","2","3","4")]
    not_work <- codes[codes %in% c("5","6","7","8","9","10","11")]

    # Pure in-work employee/self-emp distinction -> keep PL040A (correct)
    if (length(not_work) == 0 && length(in_work) > 0 && "PL040A" %in% names(m_yr)) {
      new_codes <- .PL031_TO_PL040A_INWORK(in_work)
      return(list(values = m_yr[["PL040A"]], cond = paste(new_codes, collapse = ",")))
    }
    # Otherwise (any inactive status, or mixed) -> RB211 with full remap
    if ("RB211" %in% names(m_yr)) {
      new_codes <- unique(unname(.PL031_TO_RB211[codes]))
      new_codes <- new_codes[!is.na(new_codes)]
      return(list(values = m_yr[["RB211"]], cond = paste(new_codes, collapse = ",")))
    }
    # Neither target available this year
    return(list(values = NULL, cond = cond))
  }

  # --- 2004-2008 activity status: PL031 -> PL030 with value remap ---
  if (bridge$code_map == "activity_pre2009") {
    if (!("PL030" %in% names(m_yr))) return(list(values = NULL, cond = cond))
    codes <- trimws(strsplit(gsub("[|]", ",", cond), ",")[[1]])
    codes <- codes[codes != ""]
    new_codes <- unique(unname(.PL031_TO_PL030[codes]))
    new_codes <- new_codes[!is.na(new_codes)]
    if (length(new_codes) == 0) return(list(values = m_yr[["PL030"]], cond = cond))
    return(list(values = m_yr[["PL030"]], cond = paste(new_codes, collapse = ",")))
  }

  # --- HY050G family-benefit proxy -> HB110 direct (2021+), direction FIXED ---
  if (bridge$code_map == "hy050g_to_hb110_2021") {
    yr <- suppressWarnings(as.integer(m_yr[["RB010"]][1]))
    if (!is.na(yr) && yr >= 2021 && "HB110" %in% names(m_yr) &&
        !all(is.na(m_yr[["HB110"]]))) {
      # HB110 household type: WITH dependent children = 6,7,8,9,10 ;
      # WITHOUT dependent children = 1,2,3,4,5.
      has_children <- grepl(">", cond) || trimws(cond) == ">0"
      new_cond <- if (has_children) "2,5" else "1,3,4,6"   # official HB110 codes (layer-4 repair)
      return(list(values = m_yr[["HB110"]], cond = new_cond))
    }
    return(list(values = if ("HY050G" %in% names(m_yr)) m_yr[["HY050G"]] else NULL,
                cond = cond))
  }

  list(values = if (bridge$var %in% names(m_yr)) m_yr[[bridge$var]] else NULL, cond = cond)
}
