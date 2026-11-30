eusilc_profile_negative_income <- function(cfg, release_type = "cross",
                                            countries = NULL,
                                            check_longitudinal = FALSE) {
  # EUSILC_PROFILE_NEGATIVE_INCOME
  # Profiles households with negative HY020 (total disposable income) across
  # demographic, employment, housing, and wealth dimensions.
  #
  # Negative HY020 is NOT a data error. It arises when deductions exceed
  # gross income components. The main confirmed drivers are:
  #   - HY140G: taxes on income (large arrears or surcharge payments)
  #   - HY120G: regular taxes on wealth (property taxes exceeding income)
  #   - PY050G: self-employment losses (secondary driver, ~10-30%)
  #   - HY130G: large inter-household cash transfers paid (e.g. alimony)
  # These households are typically asset-rich but cash-poor (outright
  # homeowners with valuable property but modest current income).
  #
  # Variables profiled:
  #   HY140G  -- tax on income (deduction component)
  #   HY120G  -- regular taxes on wealth (deduction component)
  #   PY050G  -- self-employment income (can be negative)
  #   HY130G  -- transfers paid
  #   HH021   -- tenure status (1=owner outright, 2=owner w/ mortgage, 3-5=tenant)
  #   HH030   -- number of rooms (property size proxy)
  #   HH070   -- total housing costs
  #   HY030G  -- imputed rent (optional, proxy for housing wealth)
  #   HY090G  -- interest/dividends/capital income (financial wealth proxy)
  #   RB080   -- year of birth (age proxy)
  #   PL031/PL032/PL040A -- employment status (self-employment flag)
  #
  # Example:
  #   cfg <- eusilc_config()
  #   eusilc_profile_negative_income(cfg, "cross", cfg$countries)

  rt <- toupper(release_type)
  if (is.null(countries)) countries <- cfg$countries

  timestamp <- format(Sys.time(), "%Y%m%d_%H%M%S")
  log_path  <- file.path(cfg$output_dir,
    sprintf("negative_income_profile_%s_%s.txt", rt, timestamp))
  log_con <- file(log_path, open = "wt")

  tee <- function(...) {
    msg <- paste0(...)
    message(msg)
    writeLines(msg, log_con)
  }

  tee("=============================================================")
  tee(sprintf("NEGATIVE INCOME HOUSEHOLD PROFILE -- %s", rt))
  tee(sprintf("Run at: %s", format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
  tee("=============================================================")
  tee("Negative HY020 arises when tax/transfer deductions exceed gross income.")
  tee("Main drivers: HY140G (wealth taxes), HY120G (income taxes), PY050G (self-emp losses).")
  tee("These are typically asset-rich, cash-poor households -- NOT data errors.")

  summarise_var <- function(vals, label, neg_rows, type = "numeric") {
    vals_neg <- suppressWarnings(as.numeric(neg_rows[[vals]]))
    vals_all <- suppressWarnings(as.numeric(neg_rows[[vals]]))
    if (type == "numeric") {
      tee(sprintf("    %-35s neg=%d | pos=%d | NA=%d | med=%.0f | max=%.0f",
        label,
        sum(vals_all < 0, na.rm=TRUE),
        sum(vals_all > 0, na.rm=TRUE),
        sum(is.na(vals_all)),
        median(vals_all, na.rm=TRUE),
        max(vals_all, na.rm=TRUE)))
    }
  }

  for (cty in countries) {
    # Determine file path -- prefer cross-sectional merged files
    path <- file.path(cfg$output_dir,
      sprintf("EU_SILC_%s_merged_%s.rds", rt, cty))
    if (!file.exists(path)) {
      tee(sprintf("\n[%s] File not found: %s", cty, path))
      next
    }

    m   <- readRDS(path)
    inc <- suppressWarnings(as.numeric(m$HY020))
    neg <- m[!is.na(inc) & inc < 0, ]
    n_total <- nrow(m)
    n_neg   <- nrow(neg)

    tee(sprintf("\n\n### %s: %d negative-HY020 households (%.2f%% of %d) ###",
        cty, n_neg, 100*n_neg/n_total, n_total))

    if (n_neg == 0) {
      rm(m, neg, inc); gc(verbose=FALSE); next
    }

    neg[, year_int := as.integer(RB010)]

    # ---- Income drivers ----
    tee("\n  -- Income/deduction components (among negative-HY020 rows) --")
    for (v in c("HY140G","HY120G","PY050G","HY130G","HY090G")) {
      if (v %in% names(neg)) {
        vals <- suppressWarnings(as.numeric(neg[[v]]))
        tee(sprintf("    %-12s neg=%d | pos=%d | NA=%d | median=%.0f | max=%.0f",
            v,
            sum(vals < 0, na.rm=TRUE),
            sum(vals > 0, na.rm=TRUE),
            sum(is.na(vals)),
            median(vals, na.rm=TRUE),
            max(abs(vals), na.rm=TRUE)))
      }
    }

    # ---- HY020 summary ----
    tee(sprintf("\n  -- HY020 distribution (negative rows only) --"))
    tee(sprintf("    min=%.0f | p25=%.0f | median=%.0f | p75=%.0f | max=%.0f",
        min(inc[!is.na(inc) & inc < 0]),
        quantile(inc[!is.na(inc) & inc < 0], 0.25),
        median(inc[!is.na(inc) & inc < 0]),
        quantile(inc[!is.na(inc) & inc < 0], 0.75),
        max(inc[!is.na(inc) & inc < 0])))

    # ---- Tenure status (wealth proxy) ----
    tee("\n  -- Tenure status (HH021) --")
    if ("HH021" %in% names(neg)) {
      tenure_labels <- c("1"="Owner outright", "2"="Owner w/ mortgage",
                         "3"="Tenant market", "4"="Tenant reduced",
                         "5"="Tenant free")
      tn <- table(neg$HH021)
      for (code in names(tn)) {
        label <- if (code %in% names(tenure_labels)) tenure_labels[code] else code
        tee(sprintf("    %s (%s): %d (%.1f%%)",
            label, code, tn[code], 100*tn[code]/sum(tn)))
      }
      # Compare to positive-income households
      pos <- m[!is.na(inc) & inc > 0, ]
      if ("HH021" %in% names(pos)) {
        tn_pos <- table(pos$HH021)
        pct_owner_neg <- 100 * sum(tn[names(tn) %in% c("1","2")]) / sum(tn)
        pct_owner_pos <- 100 * sum(tn_pos[names(tn_pos) %in% c("1","2")]) / sum(tn_pos)
        tee(sprintf("    >> Owners among negative-income: %.1f%% vs %.1f%% positive-income",
            pct_owner_neg, pct_owner_pos))
      }
    }

    # ---- Property size (HH030) ----
    tee("\n  -- Number of rooms (HH030) --")
    if ("HH030" %in% names(neg)) {
      rooms <- suppressWarnings(as.numeric(neg$HH030))
      tee(sprintf("    median=%.1f | mean=%.1f | max=%.0f",
          median(rooms, na.rm=TRUE),
          mean(rooms, na.rm=TRUE),
          max(rooms, na.rm=TRUE)))
    }

    # ---- Imputed rent (housing wealth proxy) ----
    tee("\n  -- Imputed rent (HY030G, housing wealth proxy) --")
    if ("HY030G" %in% names(neg)) {
      ir <- suppressWarnings(as.numeric(neg$HY030G))
      tee(sprintf("    non-zero=%d | median=%.0f | max=%.0f",
          sum(ir > 0, na.rm=TRUE),
          median(ir[ir > 0], na.rm=TRUE),
          max(ir, na.rm=TRUE)))
    } else {
      tee("    HY030G not present in this dataset")
    }

    # ---- Age distribution ----
    tee("\n  -- Age (derived from RB080 year of birth) --")
    if ("RB080" %in% names(neg)) {
      age <- neg$year_int - suppressWarnings(as.integer(neg$RB080))
      tee(sprintf("    min=%.0f | p25=%.0f | median=%.0f | p75=%.0f | max=%.0f",
          min(age, na.rm=TRUE),
          quantile(age, 0.25, na.rm=TRUE),
          median(age, na.rm=TRUE),
          quantile(age, 0.75, na.rm=TRUE),
          max(age, na.rm=TRUE)))
      # Age groups
      age_grp <- cut(age, breaks=c(-Inf,30,45,60,75,Inf),
                     labels=c("<30","30-44","45-59","60-74","75+"))
      ag <- table(age_grp)
      tee(sprintf("    Age groups: %s",
          paste(sprintf("%s=%d(%.0f%%)", names(ag), as.integer(ag),
                        100*as.integer(ag)/sum(ag)), collapse=" | ")))
    }

    # ---- Employment status ----
    tee("\n  -- Employment status --")
    # Self-employment across periods
    n_se <- 0
    # PL031 (2011-2020)
    if ("PL031" %in% names(neg)) {
      se31 <- neg$PL031[neg$year_int %in% 2011:2020]
      n31  <- sum(se31 %in% c("3","4"), na.rm=TRUE)
      tee(sprintf("    PL031 self-emp (2011-2020): %d of %d (%.1f%%)",
          n31, sum(!is.na(se31)), 100*mean(se31 %in% c("3","4"), na.rm=TRUE)))
      n_se <- n_se + n31
    }
    # PL030 (2004-2010)
    if ("PL030" %in% names(neg)) {
      se30 <- neg$PL030[neg$year_int %in% 2004:2010]
      n30  <- sum(se30 %in% c("3","4"), na.rm=TRUE)
      tee(sprintf("    PL030 self-emp (2004-2010): %d of %d (%.1f%%)",
          n30, sum(!is.na(se30)), 100*mean(se30 %in% c("3","4"), na.rm=TRUE)))
      n_se <- n_se + n30
    }
    # PL040A (2021+)
    if ("PL040A" %in% names(neg)) {
      se40 <- neg$PL040A[neg$year_int >= 2021]
      n40  <- sum(se40 %in% c("1","2"), na.rm=TRUE)
      tee(sprintf("    PL040A self-emp (2021+): %d of %d (%.1f%%)",
          n40, sum(!is.na(se40)), 100*mean(se40 %in% c("1","2"), na.rm=TRUE)))
      n_se <- n_se + n40
    }

    # ---- Year distribution ----
    tee("\n  -- Year distribution of negative-income rows --")
    yr_tab <- table(neg$RB010)
    tee(sprintf("    %s",
        paste(sprintf("%s=%d", names(yr_tab), as.integer(yr_tab)),
              collapse=" | ")))

    rm(m, neg, inc); gc(verbose=FALSE)
  }

  # ---- Longitudinal check ----
  if (check_longitudinal) {
    tee("\n\n=============================================================")
    tee("LONGITUDINAL CHECK: are negative-income households persistent?")
    tee("=============================================================")

    for (cty in countries) {
      path <- file.path(cfg$output_dir,
        sprintf("EU_SILC_LONG_merged_%s.rds", cty))
      if (!file.exists(path)) next

      m   <- readRDS(path)
      inc <- suppressWarnings(as.numeric(m$HY020))

      neg_persons <- unique(m$RB030[!is.na(inc) & inc < 0])
      n_neg_persons <- length(neg_persons)

      # Among persons ever negative, how many waves are negative?
      ever_neg <- m[m$RB030 %in% neg_persons, ]
      ever_neg[, inc_num := suppressWarnings(as.numeric(HY020))]
      persistency <- ever_neg[, .(
        n_waves = .N,
        n_neg_waves = sum(inc_num < 0, na.rm=TRUE),
        all_neg = all(inc_num < 0, na.rm=TRUE)
      ), by = RB030]

      tee(sprintf("\n  %s longitudinal:", cty))
      tee(sprintf("    Persons ever negative: %d", n_neg_persons))
      tee(sprintf("    Of those, always negative across all waves: %d (%.1f%%)",
          sum(persistency$all_neg),
          100*mean(persistency$all_neg)))
      tee(sprintf("    Mean negative waves per person: %.1f of %.1f",
          mean(persistency$n_neg_waves),
          mean(persistency$n_waves)))

      rm(m, ever_neg, persistency, inc); gc(verbose=FALSE)
    }
  }

  tee("\n\n=============================================================")
  tee("PROFILE COMPLETE")
  tee(sprintf("Log saved: %s", log_path))
  tee("=============================================================")
  close(log_con)
  message(sprintf("\nFull log saved: %s", log_path))
  invisible(NULL)
}
