# =============================================================================
# eusilc_coverage_finalize.R
# Builds the final deliverables from the two objects you already have in memory:
#   cross_stats  (from the CROSS run)   and   long_stats (from the LONG run)
# Produces:
#   1. sample_size_persons.csv / sample_size_households.csv   (country x year)
#   2. coverage_reliability_table.csv   (core-variable % present, cross & long)
#   3. eusilc_coverage_heatmap.pdf      (ELSA-style, faceted by country, cross)
#   4. eusilc_samplesize_heatmap.pdf    (persons per country-year, annotated)
# =============================================================================

library(data.table); library(ggplot2)
folder <- file.path(Sys.getenv("EUSILC_PIPELINE_DIR", getwd()), "EU_SILC_Database")

cross <- as.data.table(cross_stats)[, design := "Cross-sectional"]
long  <- as.data.table(long_stats )[, design := "Longitudinal"]
both  <- rbindlist(list(cross, long), fill = TRUE)

## ---- 1. sample-size tables (persons = RB090, households = HY020) ------------
persons <- dcast(both[var=="RB090"], country + design ~ year, value.var="n")
hholds  <- dcast(both[var=="HY020"], country + design ~ year, value.var="n")
fwrite(persons, file.path(folder,"sample_size_persons.csv"))
fwrite(hholds,  file.path(folder,"sample_size_households.csv"))

## ---- 2. reliability table: % present per core var, cross vs long ------------
rel <- dcast(both, var ~ design, value.var="pct_present",
             fun.aggregate = function(z) round(mean(z, na.rm=TRUE), 0))
# order variables into logical groups and give readable labels
lab <- c(HY020="Disposable income (HY020)", HH021="Tenure (HH021)",
         HB110="Household type (HB110)", DB040="Region (DB040)",
         PL030="Activity -2008 (PL030)", PL031="Activity 2009-20 (PL031)",
         RB211="Activity 2021+ (RB211)", PL111A="Sector | employed (PL111A)",
         PE040="Education -2020 (PE040)", PE041="Education 2021+ (PE041)",
         RB080="Year of birth (RB080)", RB081="Age 2021+ (RB081)", RB090="Sex (RB090)")
rel <- rel[match(names(lab), rel$var)]; rel$label <- lab[rel$var]
setcolorder(rel, c("var","label","Cross-sectional","Longitudinal"))
fwrite(rel, file.path(folder,"coverage_reliability_table.csv"))
cat("Core-variable % present (cross vs long):\n"); print(rel, row.names=FALSE)

## ---- 3. coverage heatmap (cross), ELSA-style, faceted by country -----------
hc <- cross[var %in% names(lab)]
hc[, label := factor(lab[var], levels = rev(lab))]
p1 <- ggplot(hc, aes(factor(year), label, fill = pct_present)) +
  geom_tile(color="white", linewidth=0.3) +
  geom_text(aes(label = ifelse(is.na(pct_present) | pct_present==0, "\u00b7",
                               sprintf("%.0f", pct_present))), size=1.9) +
  facet_wrap(~country, ncol=2) +
  scale_fill_gradient(low="#fff5eb", high="#08306b", na.value="grey92", name="% present", limits=c(0,100)) +
  labs(x=NULL, y=NULL, title="EU-SILC core-variable coverage (% non-missing), cross-sectional",
       subtitle="Activity: PL030\u2192PL031\u2192RB211  |  Education: PE040\u2192PE041 (2021 redesign)") +
  theme_minimal(base_size=8) +
  theme(axis.text.x=element_text(angle=90, vjust=0.5, size=5), panel.grid=element_blank(),
        plot.subtitle=element_text(size=7, colour="grey40"))
ggsave(file.path(folder,"eusilc_coverage_heatmap.pdf"), p1, width=13, height=9)

## ---- 4. sample-size heatmap (persons per country-year, cross) ---------------
ss <- cross[var=="RB090", .(country, year, n)]
ss[, k := n/1000]
p2 <- ggplot(ss, aes(factor(year), country, fill = k)) +
  geom_tile(color="white", linewidth=0.4) +
  geom_text(aes(label = ifelse(is.na(k), "\u2013", sprintf("%.0f", k))), size=2.4) +
  scale_fill_gradient(low="#f7fbff", high="#08306b", na.value="white", name="N (000s)") +
  labs(x=NULL, y=NULL, title="EU-SILC persons per country-year (thousands), cross-sectional") +
  theme_minimal(base_size=9) +
  theme(axis.text.x=element_text(angle=90, vjust=0.5, size=7), panel.grid=element_blank())
ggsave(file.path(folder,"eusilc_samplesize_heatmap.pdf"), p2, width=13, height=3.4)

cat("\nDone. Four files written to:\n ", folder, "\n")
