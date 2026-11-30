# Changelog

## Public v0.9 (November 2026): preliminary
Built from internal release 1.11 by `release/make_public_release.py`.
- One file for 1994–2024. Eligibility columns are filled for 2004–2024 and marked `NOT EVALUATED` before 2004.
- Superseded entries removed: 12,694 live measures.
- Columns renamed to snake_case and grouped in seven layers.
- Internal diagnostics dropped: secondary motivation, model-coding metadata, extraction confidence, mapping versions and flags.
- Two diagnostics kept, as in the paper: `information_found` and `criteria_completeness`.
- The eight vulnerable-group dummies merged into `vulnerable_categories`.
- `eligible_share_region_pct` and `regional_share` added for region-specific measures; `impact_t5_pct_gdp` added.
- IRL-2017-0036 (Help to Buy): no eligible share, as in the paper; none of its criteria has an EU-SILC counterpart (3,411 evaluated measures).
- Pipeline code (Python) and survey-layer code (R) published; survey mapping model recorded as Claude Sonnet 4.6.

## Internal releases
| Release | Main change |
|---|---|
| 1.11 | Income tests without a stated threshold flagged (`target_income_tested`). |
| 1.10 | Consistency screen across layers. |
| 1.9 | Audit of 1998–2003 against the official tables; timing convention for collection-only measures. |
| 1.8 | Audit of 2004–2019 against the official tables of each year. |
| 1.7 | Source check of the eleven countries other than Italy; missing measures added. |
| 1.6 | Energy-support measures of 2022–23 added; superseded entries flagged; Italian amounts re-read against the official tables. |
| 1.5 | 2020 COVID-19 measures added. |
| 1.4 | Means tests restored where the first extraction missed them. |
| 1.3 | French reference-income thresholds. |
| 1.2 | External validation and the resulting corrections. |
| 1.1 | Validation against the hand coding; first corrections. |

## Known open issues
- 1994–1997 is checked only for large entries and a sample; analyses can start in 1998 as a robustness check.
- A few entries rest on documents not yet in the corpus, for example the annex of the Belgian Stability Programme of April 2020 and the Finnish supplementary budgets of 2022.
- Known overlaps: Spanish pension-reform savings entered in each year 2017–2021; French health spending targets of 2015–2016.
- Amounts are those of first announcement, not outturns.
