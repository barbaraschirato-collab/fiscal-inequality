# Methodology

A summary of the construction and validation. The full account, with examples and every validation table, is in the paper: Schirato, B. (2026), *From Statutes to Households: A Measure-Level Narrative Dataset of Fiscal Targeting*, Maastricht University.

## Sample and sources

Twelve EU member states over 1994–2024: the members of the euro area in 2001 other than Luxembourg, plus Denmark, whose krone has been pegged to the euro since 1999. Membership of the Union is required because the survey layer relies on harmonised Eurostat surveys. The corpus has 1,370 documents of three types:

- Stability and Convergence Programmes (from 1999), and from 2014 the Draft Budgetary Plans and the Commission's assessments;
- IMF Article IV staff reports and OECD Economic Surveys, which are the main source for 1994–1998;
- national budget laws, explanatory reports and technical annexes, mid-year revisions, tax plans and reports of independent fiscal institutions.

A country-year is admitted only once its measures add up to the totals printed in its main source.

## The four layers

1. **Measures, impact and timing** are entered by hand from the documents, following the protocol of Alesina, Favero and Giavazzi (2019) and extending it to expansions. Completeness was then audited country-year by country-year, with a language model and an independent second reading. Corrections were applied after human review.
2. **Stated motivation** and 3. **targeting** are extracted together, in one model call per measure, from passages selected by a mechanical, inspectable search over all documents of the country-year. The model reads the passages in the original language and returns the rationale, its category and cyclicality, the recipient type and the eligibility criteria, each with the document, page and excerpt it rests on. The prompt was calibrated on 313 hand-coded Italian measures. Mechanical rules then re-read income and age figures independently of the model, route consumption taxes to COICOP categories, and code cyclicality a second time with a rule lexicon.
4. **Survey layer.** A second model call writes the survey rule from the recorded criteria, using a codebook of EU-SILC variables drawn from the public Eurostat dictionaries. Eligible shares are then computed by local code on the EU-SILC microdata. **The microdata are never passed to a language model.**

Reproducibility: prompts are fixed across the panel, the model version is recorded for each run, and every model output is stored, so the dataset can be rebuilt without calling a model again.

## Validation (summary)

| Layer | Benchmark | Result |
|---|---|---|
| Measures and impact | Alesina, Favero and Giavazzi (2019), 72 consolidation country-years | correlation 0.93; every benchmark consolidation ≥ 0.5% of GDP recorded as a net tightening |
| Timing | Adler et al. (2024), 95 country-years | correlation 0.90 with multi-year paths (0.63 on first-year impacts only) |
| Pass-through | Realised primary balance, local projections 1996–2019 | 0.93 within a year, not different from one |
| Motivation | Selection of the benchmark series; Granger tests | structural consolidation misses no benchmark consolidation; exogenous to the cycle conditional on the inherited deficit |
| Targeting | OECD, Bruegel, Commission and ECB classifications of 2022–23 energy support; LABREF; INSEE; Eurofound | within the range of the external estimates; agreement 83–96% on target groups |
| Survey layer | Administrative counts, statutory amounts, microsimulation | count and amount ratios close to one where take-up is complete; decile profiles match microsimulation |
| Extraction | Independent hand coding of 356 measures | agreement 97–99%, κ 0.95–0.97 |
