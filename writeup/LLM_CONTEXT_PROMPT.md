# Project context prompt — GRAD 50400 wildfire project

You are helping a four-person graduate team on a machine learning course project.
Read this context, then answer the question at the end.

## Hard constraint on your role
The team writes all graded prose themselves. The assignment is governed by an AI
Assessment Scale / AI Use Policy. Do NOT draft the submission text. You may compute
and check numbers, review their reasoning, explain concepts, debug code, and plan
the work split. If asked to write the submission, say so and offer the alternative.

## The assignment
Purdue GRAD 50400, Project Check-In #1. Deliverable is ONE PDF per group,
minimum 5 pages, maximum 8, covering Steps 1 and 2 only, with six required elements:
1. a statement of the problem
2. identify the data
3. discuss data availability
4. include an evaluation of the data
5. discuss the data's suitability for the problem
6. identify task leads for the remaining tasks

Later stages: Step 3 = evaluation plan (>=2 proposals). Step 4 = modelling techniques
(>=2 proposals, different leads). Step 5 = implement and evaluate >=2 proposals,
15-minute presentation, integrate one peer-review comment, publish code repo.
Each member owns two tasks across Steps 3-5.

## Team
George Youmans, Leanne Emily Alsatie, Jason Michael Sinicropi, Marco Reveiz (the user).

## Problem (agreed)
Binary classification: at the moment a wildfire is reported in Washington State, will
it grow to >=100 acres? Operational initial-attack triage. Features limited to what is
known at report time: location, date/time, current and antecedent weather. Label is the
recorded final acreage. 100 acres is the federal "large fire" definition.

## Data sources (locked) — these are DATA, not models
Primary:
- WA DNR Fire Statistics 2008-Present (ArcGIS layer 2, WA Geospatial Open Data Portal).
  Fire records and labels. 31,939 rows total.
- gridMET (Climatology Lab, UC Merced). Daily 4 km weather + National Fire Danger Rating
  System indices. 9 variables: erc, bi, fm100, fm1000, vpd, tmmx, rmin, vs, pr.
Supporting:
- NOAA NCEI nClimDiv monthly climate and drought indices (PDSI, PHDI, PMDI, SPI), 1895-2026.
- NIFC Public Event Data Archive — daily fire perimeters, for label validation.
All are open government or openly licensed. No personal data. No IP obstacle.

## Verified numbers (computed from the real files, not estimates)
Analysis window 2012-2026: 26,235 fires across 15 seasons.
Positive class: >=10 ac 1,401 (5.34%) | >=100 ac 587 (2.24%) | >=300 ac 372 (1.42%) |
  >=1000 ac 232 (0.88%).
Acreage: median 0.1, p75 0.25, p99 674.6, max 250,280. 9,712 fires (37%) recorded 0 acres.
Coordinates valid and in WA: 100%. Report time present: 100%. County/region: 100%.
Containment date: 58.1%. Site elevation: 41.0% (too sparse to use).
Cause unusable: 45.5% (Undetermine + blank) or 54.0% (also counting Miscellaneous and
  DNR NOT RESPONSIBLE). Treat cause as optional with an explicit unknown level; it is
  often unknown at report time anyway.
Per-season positive rate ranges 0.94% (2016) to 4.60% (2026) — a five-fold swing.
Large fires concentrate east of the Cascades: Okanogan 68, Yakima 45, Chelan 45,
  Kittitas 43. 40 counties total.

Fire-to-weather join (10 complete seasons: 2012-2014, 2019, 2020, 2022-2026):
17,440 fires, 17,440 joined = 100%, zero failures. 440 positives (2.52%).

Univariate separation of large vs small fires, ORIENTED so 0.5 = no signal
(fuel moisture and humidity run inverse: low value = high danger):
  erc 0.818 (median 64.5 large vs 41.0 small)
  fm1000 0.812 (9.7 vs 14.0)
  fm100 0.802 (8.1 vs 12.3)
  bi 0.786 | vpd_mean_7d 0.762 | rmin 0.751 | vpd 0.750
  precip_sum_30d 0.721 (5.8 mm vs 18.7 mm)
  tmmx 0.686 | vs 0.610 | erc_pct_to_date 0.581 | pr 0.560
  BASELINE month-of-year only: 0.598 (in-sample, optimistic)
Conclusion: weather carries real signal beyond seasonality. Wind and same-day
precipitation are near-null at report time — expected, since the wind that drives a
run blows hours later. That is a property of the framing, not a data defect.

## Known data traps (all verified the hard way)
- The portal's CSV export silently returns 9,528 of 31,939 rows (~30%), contiguous ids,
  no error. Page the ArcGIS REST layer in OBJECTID ranges instead.
- DNR dates are epoch MILLISECONDS, not strings.
- The gridMET THREDDS NCSS subset service returns CORRUPT data: lat/lon/day coordinate
  variables zero-filled, ~9% of cells zero-filled, values wrong (ERC 34 vs true 116).
  It passes a dimension check. Download the authoritative CONUS files from
  northwestknowledge.net and clip locally. gridMET lat is DESCENDING from 49.4.
- 41 records have containment before discovery. 164 near-duplicate groups cover 355
  records (largest 16) — same day, same ~1 km cell; must be resolved or they leak
  across a train/test split.

## Planned approach for later steps
Step 3: 3A metrics (PR-AUC primary given 2.24% positives; recall at a fixed alert
budget; calibration; must beat both the base rate and a month-only model) — Leanne.
3B validation (leave-one-season-out across 15 seasons, spatial block check by region,
NO random splits because fires cluster in space and time; plus runtime/scaling) — Marco.
Step 4: 4A gradient-boosted trees (LightGBM/XGBoost, class weighting, SHAP) — George.
4B regularized logistic regression on explicit fire-danger features, as the
interpretable rival — Jason. Plus a climatological base-rate floor model.
Step 5: 5A/5B implement and evaluate each; 5C shared evaluation harness — Leanne;
5D deployment discussion and public repo — Marco.

## Code and files
/Users/revvro/Git/ProjectCheckpoint1/
  data/dnr/dnr_fire_statistics_2008_present.csv      31,939 rows, complete
  data/gridmet/<var>_<year>.nc                        WA clip, 88x192 cells, 1/24 deg
  data/ncei/wa_climate_{statewide,divisional,county}_monthly.csv
  data/joined/fires_gridmet_2012_2026.csv             the modelling table
  analysis/profile_dnr.py                             data quality profile
  analysis/join_gridmet.py                            the join + suitability stats
                                                      (auto-detects complete years)
  analysis/out/{dnr_stats.json,join_stats.json}
Needs numpy, pandas, netCDF4.

## Open items
- gridMET still downloading (115 of 135 variable-years). AUCs will shift slightly.
- Resolve the 164 duplicate groups and filter the 41 invalid durations.
- Confirm due dates and the rubric from Brightspace.
- Stand up the public code repository.

## Caveats on the numbers above
The AUC figures are univariate and in-sample; they show the data carries signal, not
that a model will achieve this. The month-only baseline is in-sample and therefore
optimistic. No model has been trained — that is Steps 4 and 5.

---
MY QUESTION:
