# Fiscal Policy and Inequality: a measure-level narrative dataset

> **Preliminary release (v0.9).** The dataset is part of a PhD thesis in progress at Maastricht University. This repository documents the dataset and shares a preview, aggregate series and the code used to build it. The full measure-level dataset is available from the author on request. Please do not cite or redistribute the data without permission.

**[Explore the dataset in the dashboard](https://barbaraschirato-collab.github.io/fiscal-inequality/)**: series by country and year, the design and stated motivation of measures by episode, eligible shares, and a browser of every measure legislated in 2022–2023.

## What the dataset records

The dataset covers **12,694 discretionary fiscal measures** legislated by the central governments of **twelve EU countries** (Austria, Belgium, Denmark, Finland, France, Germany, Greece, Ireland, Italy, the Netherlands, Portugal, Spain) over **1994–2024**. Measures come from budget laws and reports, Stability Programmes, and IMF and OECD reports, 1,370 documents in all. Building on the measure-level record of Alesina, Favero and Giavazzi (2019), each measure is documented in four layers:

| Layer | What it records |
|---|---|
| **Measures, impact and timing** | The measure, its instrument (27 AFG categories), its budgetary impact from *t* to *t+5* in levels and % of GDP, and the year it was first announced. Covers consolidations and expansions. |
| **Stated motivation** | The motivation stated by the government for *each measure*: a free-text rationale, one of seven categories, its cyclicality (cyclical, structural, neither, non-economic shock) and any named trigger episode. |
| **Targeting** | The statutory eligibility criteria that define the target population: income bounds and concept, age, employment status, household type, sector, region and other criteria. |
| **Survey layer** | The criteria written as a rule on EU-SILC variables (ECHP before 2004), and the **share of the population that each measure legally reaches**, computed on EU-SILC for 2004–2024. |

Extraction of the motivation, targeting and survey layers is assisted by large language models under fixed prompts and recorded model versions. Each layer is validated against external benchmarks and an independent hand coding. See [docs/methodology.md](docs/methodology.md).

### Key numbers

| | |
|---|---|
| Measures, 1994–2024 | 12,694 |
| Measures, 2004–2024 (EU-SILC period) | 10,420 |
| Targeted by statute | 7,584 (59.7%) |
| Targeted measures with an eligible share evaluated on EU-SILC | 3,411 |
| Columns | 78, in seven layers (see the [codebook](docs/codebook.md)) |

## What is in this repository

| Path | Content |
|---|---|
| [`docs/index.html`](docs/index.html) | Interactive dashboard (served at the link above). |
| [`data/preview/`](data/preview) | Every measure of **2022–2023** and the four worked examples of the paper, with all 78 columns, in CSV, Excel and Stata. |
| [`data/aggregates/country_year.csv`](data/aggregates/country_year.csv) | Country-year series, % of GDP: net, consolidating, expansionary, gross, targeted, universal, income-tested and cyclical impact; impact by stated motivation; net tax and spending. |
| [`data/codebook/`](data/codebook) | Codebook of every column (CSV and Excel); also in [docs/codebook.md](docs/codebook.md). |
| [`docs/`](docs) | [Usage guide](docs/usage_guide.md), [methodology](docs/methodology.md), [roadmap](docs/ROADMAP.md), [changelog](docs/CHANGELOG.md). |
| [`release/`](release) | Script that builds this package and the full dataset from the internal release. |
| [`pipeline/`](pipeline) | Python pipeline: document search, extraction of motivation and targeting, survey mapping, motivation coding, and the build of the internal release. |
| [`survey_layer/`](survey_layer) | R code that evaluates the survey rules on EU-SILC microdata and computes the eligible shares, with its runbook. The microdata are not included. |

The full dataset (`measures_1994_2024_v0.9`, in CSV, Excel and Stata, with the long-format survey rules) has the same columns as the preview.

## Quick start

```python
import pandas as pd
df = pd.read_csv("data/preview/measures_preview_2022_2023_v0.9.csv")

# energy-crisis support: first-year impact (% of GDP) by stated motivation and country
energy = df[(df.trigger_episode == "ENERGY_CRISIS") & (df.impact_t_pct_gdp < 0)]
energy.pivot_table(index="country_name", columns="motivation_label",
                   values="impact_t_pct_gdp", aggfunc="sum", fill_value=0).round(2)

# income-tested measures (income bound or means test), as defined in the paper
income_tested = df[df.target_dimensions.fillna("").str.contains("income")]
```

```stata
use "data/preview/measures_preview_2022_2023_v0.9.dta", clear
* first-year impact by stated motivation, % of GDP
collapse (sum) impact_t_pct_gdp, by(country year motivation_label)
```

More examples, conventions and pitfalls are in the [usage guide](docs/usage_guide.md).

## Conventions in one paragraph

Impacts are **ex ante** budgetary estimates from the documents. They are **positive when a measure improves the balance** (consolidation) and negative when it worsens it (expansion). Each measure is recorded in the year it was **first announced**, and `impact_t1`–`impact_t5` are changes in level, so a permanent measure has no further impact. Compare countries in **% of GDP**, not in levels, because Denmark is in DKK and measure counts depend on how finely each country itemises its budget. Eligible shares measure **statutory eligibility, not take-up**.

## Data sources and confidentiality

Budgetary impacts and texts come from official national and international documents. The instrument classification and the overlapping measures follow Alesina, Favero and Giavazzi (2019). Eligible shares are computed by the author on **EU-SILC microdata (Eurostat)**. The microdata are confidential and are not included or redistributed. The dataset contains only the computed shares and the survey rules, that is, variable names and conditions. Eurostat has no responsibility for the results and conclusions.

## Citation

Schirato, B. (2026). *From Statutes to Households: A Measure-Level Narrative Dataset of Fiscal Targeting.* Working paper, Maastricht University. Dataset: preliminary release v0.9. See [CITATION.cff](CITATION.cff).

## Contact

Barbara Schirato, Maastricht University School of Business and Economics: [barbara.schirato@maastrichtuniversity.nl](mailto:barbara.schirato@maastrichtuniversity.nl). Requests for the full dataset, corrections and questions are welcome.

## Licence

Code: MIT. Data and documentation: all rights reserved during the preliminary phase; an open licence is planned for the first public release. See [LICENSE.md](LICENSE.md).
