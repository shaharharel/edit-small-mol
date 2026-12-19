# v9.3 acceptance criteria — PRE-REGISTERED

**Written 2026-12-19, BEFORE the applicability audit verdicts were read and BEFORE any v9.3
extraction was run.** Thresholds and definitions are fixed here. They are not to be changed after
results are observed; if a criterion turns out to have been badly chosen, that is recorded as a
failed criterion with an explanation, not edited.

Frozen by hash at extraction launch: contract, checker, task builder, dispatch brief, validation
rubric, scoring scripts, sampling manifests.

---

## PRIMARY METRIC

**Independently validated, reasoning-bearing, usable examples per paper.**

v9.2 baseline: **9.4 per paper** = mean 25.34 pairs/paper x 37.0% strict-joint-with-reasoning
(weighted; after the E44 stereo_class and E46 coherence corrections).

| | threshold |
|---|---|
| **PASS** | >= 11.0 per paper on the FRESH 50 (a >=17% improvement on baseline) |
| **MARGINAL** | 9.4 - 11.0 (no regression, no clear gain) |
| **FAIL** | < 9.4 per paper (regression) |

The fresh-50 figure is the one that decides. The existing-50 paired comparison measures improvement;
it cannot establish generalisation, because defects were read off those papers for days and the
instructions may be overfitted to them.

---

## SECONDARY CRITERIA

| # | Criterion | Threshold | v9.2 actual | Note |
|---|---|---|---|---|
| 1 | Scientific faithfulness | >= 90% of populated levels supported | 92.5% | already passing; must not regress |
| 2 | Molecular identity accuracy | >= 95% | 92.3% | all v9.2 failures were ChEMBL registration errors, so this tests the CORRECTION LAYER, not extraction |
| 3 | Molecular identity coverage | >= 80% | 84.5% | reported separately from accuracy, always |
| 4 | Edit consistency | >= 92% | 86.8% | the ~9% representational share is normalisation-fixable; the ~6% corrupting share is the real target |
| 5 | **Product leakage** | **<= 10%, measured AFTER excluding degree-of-freedom-collapse pairs** | 14.6% (12.8% wtd) | **see the caveat below — this threshold is conditional and was stated as such before results** |
| 6 | Pair-selection agreement | >= 0.80 median Jaccard | 0.82 | on the 20 duplicates |
| 7 | Direction agreement | >= 95% | 98.9% | |
| 8 | Rationale applicability | >= 60% `implements_or_tests` per parent-episode | UNMEASURED | the audit now running sets the baseline; this threshold is a prior, not a retrofit |
| 9 | Checker errors | 0 across all submissions | 0/100 | |
| 10 | Isolation breaches | 0 | 0/100 | |
| 11 | Cost | <= 60 min/paper median | ~60 min | |

### Criterion 5 carries a condition, registered here in advance
4 of the 12 product-revealing items in v9.2 leak by **degree-of-freedom collapse**, not by naming a
group: a homologous series where only the methylene count varies, or a stereo-inversion set whose
only possible products are the two enantiomers. **No contract wording can fix these** -- the
reasoning does not reveal the answer; the answer space has one or two members. They are a sampling
and filtering decision, not an extraction defect. Criterion 5 is therefore assessed on pairs whose
product space has >= 3 defensible members, and the excluded count is reported alongside. Assessed on
all pairs without that exclusion, the same data would read ~14-15% and would fail for a reason
unrelated to extraction quality.

Leakage is also reported with its full sensitivity band (v9.2: 2.4%-23.2%), because only 2 of 12
revealing items were uncontested.

---

## VALIDATION DESIGN (fixed before results)

- **50 existing v9.2 papers**, stratified across the original five quintiles (10 per quintile).
- **50 entirely fresh papers**, same sampling methodology, DOI-deduped, pilot papers excluded.
- **10 independent duplicates from each cohort**, selected BEFORE extraction results are seen.
- **Fresh extractors, blind to previous submissions.** No extractor who worked on the v9.2 cohort
  receives one of those papers again.
- **No mid-run instruction changes.** v9.2's three brief versions (D40) are not repeated. Newly
  discovered defects are recorded separately and do not alter instructions in flight.
- **200 reasoning-bearing pairs** sampled across both cohorts, stratified by episode size,
  hypothesis availability and enumeration class; every quality axis scored on the SAME records;
  results reweighted to population frequency.
- **Confidence intervals clustered by paper.** Pairs within a paper are not independent -- one
  episode contributed 200 pairs in v9.2, which is 15.9% of the hypothesis-bearing pool by itself.
  Any unclustered interval on this corpus is wrong, and the v9.2 numbers reported so far carry no
  intervals at all.

## REPORTING (fixed)

Identity coverage and accuracy separately. Applicability per pair AND per parent-episode. Yield as
median, mean and trimmed mean. Enumeration distinguished at pair level. Cost per paper, per eligible
pair and per jointly validated pair. Paired v9.2-vs-v9.3 deltas for the existing 50; absolute
performance for the fresh 50, reported independently and never pooled with the paired figures.

## WHAT WOULD MAKE THIS A NO-GO

- Primary metric below 9.4/paper on the fresh 50.
- Any of criteria 1, 9, 10 failing.
- Rationale applicability below 40% per parent-episode -- at which point the reasoning cannot be
  attached to individual edits and the primary learning task is not supported by this corpus,
  whatever the yield.
