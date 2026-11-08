# Methodological Validation Review

**Project:** GRAD 50400 — predicting whether a newly reported Washington wildfire reaches 100 acres
**Date:** 2026-11-08
**Scope:** three outstanding methodological questions ahead of finalizing Section 8

| Investigation | Status |
|---|---|
| 1 — Candidate vs closure-filtered cohort | **VERIFIED** |
| 2 — Historical predictor availability | **PARTIALLY VERIFIED** |
| 3 — Independent NIFC validation | **PARTIALLY VERIFIED** |

---

## Executive summary

**Investigation 1 is resolved and the answer is unambiguous: use the candidate cohort.** The closure
requirement is not a label requirement — all 943 excluded records carry valid positive acreage. It
removes fires 3.82× more likely to be large, and the missingness is a *recording-practice change*,
not a property of fires: the exclusion rate runs 0.1–2% for 2012–2018 and 6–12% for 2019–2026. It
also discards five of the six largest fires in the dataset, including LITTLE GIANT (172,912 acres,
2026) and COLD SPRINGS (140,000 acres, 2020). Applying it would bias the positive class toward
older, smaller fires.

**Investigation 2 cannot be fully verified, and the obstacle is documented in the data itself.**
gridMET's own global attributes state that slices after `last_permanent_slice` are provisional and
after `last_provisional_slice` are "early", both "subject to change with subsequent updates" — but
**neither marker is present in the files**, so the tiering cannot be applied. The 2020 file carries
`date = 07 April 2025`, direct evidence that historical years are regenerated years later. The d−2
convention is a reasonable safeguard and the leakage experiment shows it works, but point-in-time
availability is asserted, not demonstrated.

**Investigation 3 produced a working protocol and a 329-row pilot crosswalk, but undercuts the
premise.** `attr_FinalAcres` is **100% null** across all 2,574 WA perimeter records, so the field the
notebook intended to validate against does not exist. Using `poly_GISAcres` instead, the largest
fires agree with DNR to four or more decimal places — LITTLE GIANT 172,912.00 vs 172,912.000000.
That is not independent measurement; it indicates shared provenance. NIFC therefore **cannot
independently validate DNR acreage for exactly the fires that determine the label.**

---

## Current authoritative cohort and pipeline version

| Item | Value |
|---|---|
| Authoritative script | `analysis/merge_cohort_weather.py` |
| Authoritative stats | `analysis/out/merge_stats.json` (written 2026-11-08 13:34) |
| Seasons | 2012–2026 (15) |
| Weather lag | d−2 |
| Candidate cohort | **16,082 fires, 552 positives, 3.43%** |
| Closure-filtered | 15,139 fires, 446 positives, 2.95% |

**Stale outputs identified — do not cite:**

- `data/joined/fires_gridmet_2012.csv`, `fires_gridmet_2012_2013.csv` — superseded intermediates
- `analysis/out/join_stats.json` — from `join_gridmet.py`, which uses **lag d−1**, not d−2, and a
  different cohort definition (no event-class or closure filters). Its 19,272-fire figure is not the
  modelling cohort.
- `analysis/out/dnr_stats.json` — 2012–2026 window profile, no cohort filters; its "41 negative
  durations" and "164 duplicate groups" use looser rules than the pipeline (146 and 49 respectively).

**Reproducibility discrepancy (minor, unresolved):** this review's ad-hoc reconstruction yields
16,084 candidate fires against the pipeline's 16,082. Cause is filter ordering — the pipeline applies
`weather_season_unavailable` before `strict_duplicate_unresolved`, changing which row
`duplicated(keep='first')` retains. Two records. Worth pinning the order explicitly.

**The 2008–2011 backfill is still running** (4 of 36 files). On completion the cohort moves to roughly
19,100 fires / ~593 positives / 19 seasons, and the window aligns with the notebook's 2008–2025.
All counts in this review will shift; the AUCs are not expected to move materially.

---

## Investigation 1 — cohort comparison and recommendation

### Q1. What precise condition defines a valid closure date?

`analysis/merge_cohort_weather.py`:

```python
closure = f.FIRE_OUT_combined_utc.notna() & f.FIRE_OUT_combined_utc.ge(f.discovery_proxy_utc)
```

`FIRE_OUT_combined_utc` comes from `combine('FIRE_OUT')`, which requires **both** a parseable
`FIRE_OUT_DT` **and** a `FIRE_OUT_TM` matching `^(?:[01]\d|2[0-3])[0-5]\d$`. A present date with a
missing or malformed time would therefore fail.

**Verified:** that failure mode does not occur. Of the 943 excluded records, **0 have a FIRE_OUT date
present**; all 943 have no closure date at all. The filter is about genuine missingness, not time parsing.

### Q2. Is a closure date necessary to establish the label?

**No.** The label derives from `ACRES_BURNED`. Among the 943 excluded records, acreage is present and
positive for **943 of 943 (100%)**. Closure functions as a *finality proxy* — an assumption that an
unclosed record may still be revised — not as a label requirement.

### Q3 / Q4. Is missingness associated with fire characteristics?

| | Fires | Positives | Positive rate | Median acres | p90 | p99 |
|---|---|---|---|---|---|---|
| Candidate | 16,084 | 552 | 3.43% | 0.10 | 6.0 | 2,325 |
| Primary (closure) | 15,141 | 446 | 2.95% | 0.10 | 5.2 | 1,301 |
| **Dropped by closure** | **943** | **106** | **11.24%** | 0.25 | **125.6** | **12,728** |

**Relative risk of being large when closure is missing: 3.82×.**

**By season — the decisive evidence.** The exclusion rate is not stable:

| Season | Fires | Dropped | Dropped % |
|---|---|---|---|
| 2012 | 782 | 2 | 0.26% |
| 2014 | 880 | 2 | 0.23% |
| 2016 | 799 | 1 | 0.13% |
| 2017 | 846 | 1 | 0.12% |
| 2018 | 1,082 | 21 | 1.94% |
| **2019** | 1,167 | 111 | **9.51%** |
| 2020 | 1,163 | 94 | 8.08% |
| 2023 | 1,364 | 121 | 8.87% |
| 2024 | 1,165 | 122 | 10.47% |
| 2026 | 1,184 | 147 | **12.42%** |

A step change at 2019 from under 2% to 6–12%. This is an administrative practice change, not fire
behaviour. The filter therefore removes **recent seasons preferentially** — and the recent seasons
carry the highest large-fire rates (2026: 6.76%).

**By event class:** WF 10.16% dropped vs Classified 3.85% — and WF has the higher large-fire rate.
**By region:** 2.67% (Northwest) to 6.69% (Northeast); real but far weaker than the temporal effect.

### Q5. Records with missing closure but valid acreage?

All 943, of which **106 reached 100+ acres**. The six largest:

| Fire | Year | Acres | Class |
|---|---|---|---|
| LITTLE GIANT | 2026 | 172,912 | WF |
| SINLAHEKIN | 2026 | 166,007 | WF |
| COLD SPRINGS | 2020 | 140,000 | Classified |
| KAISER CANYON | 2026 | 138,293 | WF |
| WHITNEY | 2020 | 127,430 | Classified |
| MODRITE | 2026 | 57,594 | WF |

### Q6. Univariate weather discrimination

Oriented AUC is essentially identical across cohorts — the filter costs sample without improving signal:

| Feature | Candidate | Primary |
|---|---|---|
| fm1000 | 0.807 | 0.808 |
| erc | 0.805 | 0.807 |
| fm100 | 0.781 | 0.781 |
| vs | 0.514 | 0.507 |
| month-only baseline | 0.605 | 0.612 |

### Q7 / Recommendation

**Use the candidate cohort (no closure requirement).**

The prediction population is *every wildfire reported to DNR*, assessed at the moment of report.
Closure status is information that materialises weeks or months **after** the prediction point, so
conditioning the cohort on it is conditioning on the future. It is not a larger-dataset preference:
if the filter corrected a label-validity problem it would be worth the 943 records, but Q2 shows the
labels are already valid, and Q3/Q4 show the cost is a 3.82× depletion of the positive class
concentrated in recent seasons.

**Residual risk to state:** the finality concern is real. Unclosed records *may* be revised upward,
which would mean some current negatives become positives — biasing toward false negatives rather
than false positives. Mitigate by re-extracting labels at a later date and reporting label churn,
not by excluding the records.

---

## Investigation 2 — historical predictor availability

### Q1 / Q2. Timestamp construction and localization

`merge_cohort_weather.py`, `combine()`:

```python
date_text = f[prefix+'_utc_raw'].dt.tz_convert('America/Los_Angeles').dt.strftime('%Y-%m-%d')
tt        = f[prefix+'_TM'] ... .str.zfill(4)
valid     = tt.str.fullmatch(r'(?:[01]\d|2[0-3])[0-5]\d') & f[prefix+'_TM'].notna()
naive     = pd.to_datetime(date_text + ' ' + tt.str[:2] + ':' + tt.str[2:])
return naive.dt.tz_localize('America/Los_Angeles', ambiguous='NaT', nonexistent='NaT').dt.tz_convert('UTC')
```

**Verified correct.** DST is handled by `tz_localize` with `ambiguous='NaT'` / `nonexistent='NaT'`,
which maps the duplicated and skipped local hours to NaT rather than guessing. The ArcGIS layer
declares `timeZone: Pacific Standard Time`, `timeZoneIANA: America/Los_Angeles`,
`respectsDaylightSaving: true`, consistent with this treatment. Corroborating evidence: 28,947 raw
`DSCVR_DT` values sit at exactly 07:00 UTC — local midnight PDT — confirming a local-date encoding.

### Q3 / Q4. Predictor-availability matrix

All features are read at index `d = doy − 2`; antecedent windows are `[d−6, d]` and `[d−29, d]`, so
**every window ends at d−2 or earlier**. Verified in code (`prev = doy - LAG`, `LAG = 2`).

| Feature | gridMET description | Observation period | Window end | Availability basis |
|---|---|---|---|---|
| `erc` | ERC-G | daily index | d−2 | Convention only |
| `bi` | BI-G | daily index | d−2 | Convention only |
| `fm100` | 100 hour fuel moisture | daily, slow-response | d−2 | Convention only |
| `fm1000` | 1000 hour fuel moisture | daily, slow-response | d−2 | Convention only |
| `vpd` | mean vapor pressure deficit | daily mean | d−2 | Convention only |
| `tmmx` | Daily Maximum Temperature (2m) | **whole-day aggregate** | d−2 | Convention only |
| `rmin` | Daily Minimum Relative Humidity (2m) | **whole-day aggregate** | d−2 | Convention only |
| `vs` | Daily Mean Wind Speed (10m) | **whole-day aggregate** | d−2 | Convention only |
| `pr` | Daily Accumulated Precipitation | **whole-day aggregate** | d−2 | Convention only |
| `vpd_mean_7d` | derived | mean over [d−8, d−2] | d−2 | Convention only |
| `precip_sum_30d` | derived | sum over [d−31, d−2] | d−2 | Convention only |

No variable declares `cell_methods`, so the aggregation period is known only from the free-text
`description` field.

**Additional finding — a day-boundary offset nobody has accounted for.** gridMET `note5`:

> *Days correspond approximately to calendar days ending at midnight, Mountain Standard Time (7 UTC the next calendar day)*

gridMET days are **MST-based**, ending at 07:00 UTC. The pipeline maps a *Pacific* local day-of-year
onto that index. The two differ by one hour, so each gridMET day extends one hour past Pacific
midnight. At d−2 this is harmless, but it should be documented rather than discovered later.

### Q5 / Q6. Publication delay, revision, and demonstrability

From the authoritative CONUS file's global attributes (`erc_2020.nc`):

```
author  John Abatzoglou - University of California Merced
date    07 April 2025
note3   Data in slices after last_permanent_slice (1-based) are considered provisional
        and subject to change with subsequent updates
note4   Data in slices after last_provisional_slice (1-based) are considered early
        and subject to change with subsequent updates
```

Three conclusions:

1. **Revision is confirmed by the publisher.** A three-tier status — permanent / provisional / early —
   is declared, with the latter two explicitly "subject to change."
2. **The tiering cannot be applied.** Neither `last_permanent_slice` nor `last_provisional_slice`
   appears as an attribute or a variable in the file. Verified by enumerating all global attributes
   and all variables (`lon`, `lat`, `day`, `crs`, and the data variable). The file states a rule and
   omits its parameters.
3. **Historical years are regenerated.** The 2020 file is dated **07 April 2025** — five years after
   the observations. The values in hand are a 2025-vintage reconstruction of 2020 weather, not what
   was published in 2020.

**Q6 answer: no.** We cannot demonstrate the values used today were available at report time. We can
demonstrate only that the *observation periods* precede the report by ≥2 days.

**A gap in our own pipeline:** `merge_cohort_weather.py` writes only `subset_of`, `subset_bbox` and
`note` to the clipped files, discarding the source `date` and `note3`–`note5`. Provenance is
recoverable only from the original CONUS files, which the pipeline deletes after clipping. Preserve
these attributes.

### Q7. What rigorous point-in-time validation would require

Archived gridMET vintages (a file as published on a given date), which the publisher does not appear
to distribute, or a forecast product archived at issue time such as the HRRR or NDFD archives. Both
are outside Check-In 1 scope and should be named as future work, not claimed.

### Q8. Does the leakage experiment demonstrate a measurable effect?

**Yes.** Identical 19,272-fire set, same-day vs prior-day, oriented AUC:

| Feature | Same-day | Prior-day | Δ |
|---|---|---|---|
| `vs` wind speed | 0.599 | **0.519** | **−0.079** |
| `fm100` | 0.795 | 0.780 | −0.014 |
| `fm1000` | 0.803 | 0.795 | −0.008 |
| `erc` | 0.809 | 0.804 | −0.005 |
| `pr` | 0.558 | 0.553 | −0.005 |

Wind loses 0.079 — an order of magnitude more than any other feature. Mechanism: daily *mean* wind on
the report day averages hours during which the fire was already running, so the predictor partly
described its own outcome. The slow-response fuel variables barely move, confirming the core signal
was never leakage-driven.

**Three-way distinction required by the brief:**

- *Observations dated before the incident* — **established** for all features (d−2, verified in code).
- *Data published before the incident* — **not established**; no publication-date metadata per slice.
- *Retrospectively revised values currently in the dataset* — **confirmed present**; the 2020 file is
  dated 2025 and the publisher declares provisional/early tiers subject to change.

**Do not state that temporal leakage is eliminated.** The defensible claim: same-day leakage has been
identified, measured and removed; publication-time leakage remains unquantified.

---

## Investigation 3 — NIFC matching and validation

### Q1. Coverage

Source: `WFIGS_Interagency_Perimeters/FeatureServer/0`, filtered
`attr_POOState='US-WA' AND attr_IncidentTypeCategory='WF'`. Downloaded to
`data/nifc/nifc_wa_perimeters.csv`.

| Metric | Value |
|---|---|
| Records | 2,574 |
| Unique IRWIN incidents | **705** (≈3.7 perimeter versions per incident) |
| Discovery datetime present | 2,574 (100%) |
| Initial lat/lon present | 2,501 (97.2%) |
| `attr_FinalAcres` present | **0 (0.0%)** |
| `poly_GISAcres` present | 2,279 (88.5%) |
| Seasons covered | **2020–2026 only** |

Per year: 2020:128, 2021:198, 2022:254, 2023:298, 2024:384, 2025:681, 2026:631.

**Two findings that change the plan.** `attr_FinalAcres` — the field the notebook named for acreage
validation — is entirely null; `poly_GISAcres` must be used instead. And there are **no perimeters
before 2020**, so 2012–2019 cannot be validated by this source at all.

### Q2 / Q3. Matching protocol and pilot

Fields available for matching: `attr_IrwinID`, `attr_IncidentName`, `attr_FireDiscoveryDateTime`,
`attr_InitialLatitude/Longitude`, `poly_GISAcres`. DNR has no IRWIN identifier, so **no key join is
possible** — matching must be probabilistic.

Protocol implemented:

1. Restrict DNR to candidate-cohort fires ≥100 acres (553 fires) — perimeters effectively exist only
   for larger incidents.
2. Candidate generation: NIFC discovery within **±3 days** and **≤15 km** haversine of the DNR point.
3. Score each candidate on normalized-name similarity (`difflib` ratio on uppercased alphanumerics),
   distance, and day difference.
4. Collapse perimeter versions to one row per incident using **max `poly_GISAcres`** (final extent).
5. Tier: **A_high** = name ≥0.80, ≤5 km, exactly one candidate; **B_probable** = name ≥0.60, ≤10 km;
   **C_ambiguous** = everything else.

Result — `data/nifc/pilot_crosswalk.csv`:

| Tier | Matches |
|---|---|
| A_high | 234 |
| B_probable | 81 |
| C_ambiguous | 14 |
| **Total** | **329 of 553 (59.5%)** |

56 cases had more than one NIFC candidate in the window.

### Q4. Sources of ambiguity

- **Multiple nearby fires** — 56 cases; lightning outbreaks produce several ignitions within hours
  and a few km.
- **Merged perimeters** — complexes are mapped as one polygon while DNR records components separately,
  so acreage is not comparable one-to-one.
- **Perimeter versions** — 3.7 rows per incident, including early partial extents. Taking the maximum
  assumes the last is final, which is unverified.
- **Reporting conventions** — DNR `ACRES_BURNED` is an administrative total; `poly_GISAcres` is
  computed from polygon geometry.
- **No shared key** — name matching is fuzzy (`SWAWILLA I` vs `Swawilla I`).

### Q5 / Q6. Acreage comparison on reliable matches

Tier A with usable `poly_GISAcres > 0`: **n = 94**

| Statistic | Value |
|---|---|
| Median DNR / NIFC ratio | **1.000** |
| p10 / p25 / p75 / p90 | 0.812 / 0.997 / 1.050 / 2.162 |
| Agree within ±10% | 67% |
| Agree within ±25% | 74% |
| Within 2× either way | 85% |
| 100-acre **label disagrees** | **7 of 94 (7.4%)** |

Tier B (n=29): median 1.000, 83% within ±10%, label disagreement 0%.

Largest tier-A matches:

| Fire | Year | DNR acres | NIFC GIS acres | Ratio |
|---|---|---|---|---|
| LITTLE GIANT | 2026 | 172,912.00 | 172,912.000000 | 1.00 |
| SINLAHEKIN | 2026 | 166,007.00 | 166,007.198959 | 1.00 |
| WHITNEY | 2020 | 127,430.00 | 127,430.521560 | 1.00 |
| EVANS CANYON | 2020 | 75,817.00 | 75,693.344177 | 1.00 |
| PIONEER | 2024 | 38,730.00 | 38,729.828675 | 1.00 |
| VANTAGE HIGHWAY | 2022 | 30,659.00 | 30,659.000000 | 1.00 |

### Q7 / Q8. What can and cannot be concluded

**This is the critical finding.** Agreement on the largest fires is exact to four or more decimal
places — 172,912.00 vs 172,912.000000. Independent measurement does not produce that. It indicates
DNR ingests the interagency figure for large incidents rather than measuring independently.

**Therefore NIFC cannot independently validate DNR acreage for the fires that matter most.** For the
largest fires the comparison is circular. Where the two *do* disagree, it is at the small end —
TOOTHAKER 300 vs 0.1 acres, OSBORN 109 vs 1.0 — where the perimeter is an early partial snapshot
rather than a final extent, so the disagreement measures perimeter immaturity, not DNR error.

**Can be concluded:** a reproducible probabilistic matching protocol exists; 329 candidate matches
with tiered confidence are available for adjudication; 59.5% of large DNR fires in 2012–2026 have a
plausible NIFC counterpart; the 100-acre label disagrees on 7.4% of tier-A matches.

**Cannot be concluded:** that DNR acreage is independently corroborated; that labels are validated
for 2012–2019 (no coverage); that any match is confirmed — **zero have been manually adjudicated**.
Proximity is not identity, and the brief is right to insist on that.

---

## Evidence tables and reproducibility commands

```bash
VENV=/private/tmp/claude-501/-Users-revvro-Git-ProjectCheckpoint1/\
ccb63163-2a9d-4c72-b9af-8e1c7abce7d1/scratchpad/venv/bin/python

# authoritative cohort + weather join + univariate separation
$VENV analysis/merge_cohort_weather.py        # -> analysis/out/merge_stats.json

# DNR quality profile (window-level, no cohort filters)
$VENV analysis/profile_dnr.py                 # -> analysis/out/dnr_stats.json

# leakage experiment (same-day vs prior-day), lag d-1 variant
$VENV analysis/join_gridmet.py                # -> analysis/out/join_stats.json
```

Generated evidence from this review:

| File | Contents |
|---|---|
| `analysis/review/inv1_cohort.txt` | Closure-filter analysis, all seven questions |
| `analysis/review/inv2_availability.txt` | gridMET metadata, variable periods, provenance search |
| `analysis/review/inv3_nifc.txt` | NIFC coverage, pilot crosswalk, acreage comparison |
| `data/nifc/nifc_wa_perimeters.csv` | 2,574 WA perimeter records |
| `data/nifc/pilot_crosswalk.csv` | 329 tiered candidate matches, auditable |

---

## Outstanding blockers, ranked by severity

1. **Cohort decision not yet ratified by the team.** Evidence is conclusive (Investigation 1) but
   Sections 6, 7 and 9 will contradict one another until one definition is adopted. *Highest risk to
   the submission.*
2. **Publication-time leakage unquantifiable.** No per-slice publication metadata exists. Cannot be
   closed with available data; must be stated as a limitation.
3. **NIFC independence is doubtful.** Exact agreement on large fires suggests shared provenance.
   Do not present NIFC as independent validation without adjudicating matches and establishing
   whether DNR ingests interagency figures.
4. **Zero adjudicated crosswalk matches.** 329 candidates exist; none manually confirmed.
5. **2008–2011 backfill incomplete** (4 of 36 files). All counts will shift.
6. **Pipeline provenance loss.** Clipped files discard the source `date` and `note3`–`note5`.
7. **Filter-order non-determinism.** Two-record discrepancy from duplicate resolution order.
8. **gridMET day boundary is MST-based**, mapped from Pacific local dates. Harmless at d−2, undocumented.

---

## Proposed Section 8 wording (~300 words)

**CLASS IMBALANCE AND COHORT CONSTRUCTION.** The weather-joined candidate cohort contains 16,082
incidents, of which 552 (3.43%) reached 100 acres; a classifier predicting no large fires would score
96.57% accuracy while providing no discrimination, so evaluation prioritizes precision-recall AUC,
class weighting, and recall at a fixed alert budget. We do not require a valid closure date. That
requirement would exclude 943 incidents whose large-fire rate is 11.24% against 2.95% among retained
records, and its exclusion rate rises from under 2% before 2019 to 6–12% afterwards, reflecting a
change in administrative practice rather than fire behaviour. Because closure status is established
after the prediction point, conditioning on it would condition on the future.

**PREDICTOR AVAILABILITY.** All meteorological predictors are drawn from two days before discovery,
with antecedent windows ending at that date. A controlled comparison shows this matters: same-day
wind speed discriminated at 0.599 but falls to 0.519 when lagged, because daily mean wind averages
hours during which the fire was already spreading, whereas slow-response fuel moisture moves by under
0.015. Same-day leakage is therefore identified and removed. Publication-time leakage is not
resolved: gridMET declares provisional and early data "subject to change with subsequent updates"
but omits the slice markers needed to identify them, and the 2020 file is dated April 2025,
confirming retrospective revision. Rigorous point-in-time validation would require archived data
vintages.

**LABEL VERIFICATION.** Independent corroboration of acreage remains unestablished. Interagency
perimeters cover only 2020 onward, the final-acreage field is entirely null, and among 94
high-confidence matches the largest fires agree with DNR to four decimal places — indicating shared
provenance rather than independent measurement. The 100-acre label disagrees on 7.4% of these
matches. No match has yet been manually adjudicated.

---

## Final recommendation for Check-In #1

1. **Adopt the candidate cohort.** Evidence is conclusive; document the finality concern as a
   limitation with a label-churn re-extraction plan rather than an exclusion.
2. **Keep d−2 and claim only what it supports** — same-day leakage removed and measured; publication-time
   leakage open.
3. **Reframe NIFC as a planned validation task, not a completed one.** State the coverage limit, the
   null final-acreage field, and the independence doubt. The 329-row pilot crosswalk is a credible
   Check-In 2 deliverable.
4. **Wait for the backfill before fixing final numbers**, then re-run `merge_cohort_weather.py` once
   and freeze.
5. **Preserve source provenance attributes** in the clipping step before the pipeline is published.

No pipeline changes have been implemented. No production dataset or report file was modified.
