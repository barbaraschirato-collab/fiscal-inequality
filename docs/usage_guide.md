# Usage guide

This guide covers the conventions you need to use the dataset correctly. Variable definitions are in the [codebook](codebook.md); the construction is described in the [methodology note](methodology.md) and in the paper.

## Unit of observation

One row is one **discretionary measure**: a decision that changes the general government balance relative to a no-policy-change baseline. Automatic stabilisers, financial transactions, transfers within general government, accounting reclassifications and aid to individual firms or banks are excluded. Each measure has a stable `measure_id` (`ISO3-YEAR-sequence`; Greece is `HEL`, as in AFG).

## Timing

- `year` is the year in which the measure is **first announced**: the budget for year *t* (usually enacted in autumn of *t−1*), or a mid-year decision taken in *t*.
- `impact_t` is the effect in that year. It may be **zero** for a measure announced for later years.
- `impact_t1` … `impact_t5` are **changes in level**: a permanent measure has an impact in its first year and none afterwards; a temporary measure shows a reversal in the year it lapses.
- The budgetary impact *in a given calendar year* is the first-year impact of the measures recorded that year plus the later impacts of the measures recorded earlier.

## Sign and units

- **Positive = improves the balance** (tax increase or spending cut); **negative = worsens it**.
- Levels are in `impact_unit`: EUR bn, or **DKK bn for Denmark**. Pre-euro amounts are converted at the irrevocable rates.
- Use the `*_pct_gdp` columns to compare across countries and years. They are in % of nominal GDP of year *t*.
- `country_year_stance_pct_gdp` is the net first-year impact of all measures of the country-year, repeated on each row.

## Building series

```python
import pandas as pd
df = pd.read_csv("fpi_measures_1994_2024_v0.9.csv")   # or the preview file

# 1. conventional narrative series: net first-year impact, % of GDP
net = df.groupby(["country", "year"]).impact_t_pct_gdp.sum()

# 2. structural consolidation (exogenous-to-the-cycle consolidation, as in the paper)
sc = df[(df.motivation_category == 1) & (df.cyclicality == 2)]
sc_series = sc.groupby(["country", "year"]).impact_t_pct_gdp.sum()

# 3. drop measures whose timing may respond to distributional conditions
exo = df[df.exog_cycle & df.exog_distribution]

# 4. gross flows: consolidating and expansionary sides separately
df["cons"] = df.impact_t_pct_gdp.clip(lower=0)
df["exp"]  = (-df.impact_t_pct_gdp).clip(lower=0)
```

Recommended robustness checks:

- drop `timing_measure == True` (pure shifts in tax collection);
- drop `target_subnational_govt == True` (transfers to regions and municipalities);
- start in 1998: measures before 1998 were checked only for the large entries.

## Stated motivation

| Code | Category |
|---|---|
| 1 | Fiscal consolidation |
| 2 | Economic expansion |
| 3 | Redistribution |
| 4 | Public investment |
| 5 | Administrative / regulatory |
| 6 | Foreign policy |
| 7 | Other |

`motivation_category` records the **dominant** motivation. Where a measure serves several purposes, `motivation_text` keeps all of them. `cyclicality` applies the Romer–Romer criterion to every measure: 1 = cyclical (invokes current macroeconomic conditions), 2 = structural, 3 = neither, 4 = non-economic shock, 9 = unclear. Deficit reduction is structural even when the deficit was opened by a recession.

## Targeting

- `targeted` is TRUE when the statute restricts the measure to part of the population. A measure that applies to the whole base of its instrument, such as a general VAT rate, is universal.
- Universal in the paper's sense is `n_target_dimensions == 0`, and income-tested is `"income" in target_dimensions`. The dashboard and the aggregates use these definitions.
- Income bounds are in the income concept of the statute (`target_income_type`) and are **not comparable across concepts**. Where a schedule has several tiers, `target_income_max` is the highest ceiling, and the tiers are described in `target_other_criteria`.
- `target_income_tested` flags means tests whose threshold the documents do not state.
- `criteria_completeness` (high / medium / low) tells you how fully the statutory criteria were recovered. `information_found` (A / B / C) tells you whether the measure was located in the documents and whether its enacting instrument is cited.

## Survey rules and eligible shares

- `survey_rule` writes the criteria as conditions on EU-SILC variables. `&` joins conditions; `OR` joins blocks, one per household type. For example, `PL031=1,2 & PY010G=<=26000` selects employees with gross employee income of at most 26,000.
- `eligibility_status` is `OK` or `PARTIAL` when a share was computed. `NOT OBSERVABLE` means the criteria have no survey counterpart, `NOT TARGETED` means a universal measure, and `NOT EVALUATED` applies to 1994–2003.
- `eligible_share_pct` is the **headline**: the weighted % of persons (or of households, for household rules) satisfying the rule, in the EU-SILC cross-section of year *t*. EU-SILC records **income of the previous calendar year**, so income conditions are evaluated on income of *t−1*.
- **Region-specific measures.** For 26 Italian measures (`regional_share == True`), EU-SILC identifies only the NUTS-1 macro-region, so `eligible_share_pct` is the share in the **macro-region** (for example the whole South for an Abruzzo earthquake measure). `eligible_share_region_pct` rescales it to the **region named in the statute**, as % of the national population. For all other measures the two columns are equal.
- Shares measure **statutory eligibility, not take-up**, and are an upper bound on recipients where take-up is incomplete. Where a criterion cannot be represented, the share is a bound: `eligibility_flags` says which conditions were not evaluated.
- Consumption taxes are routed to the HBS (`complementary_survey`, with the COICOP category) and have no population share.

## Known limits

- Measure counts are **not comparable across countries**: national documents itemise differently, for example the Dutch budget by ministry and the French by package. Compare budgetary impacts, not counts.
- Coverage of small measures is thinner before 1999.
- Amounts are those of the **first document** that quantifies a measure. Later re-estimates and outturns are not used, so the support measures of 2020–2022 can differ from what was spent.
- The dataset records central-government measures. Measures decided below the centre enter only when national documents quantify them.
