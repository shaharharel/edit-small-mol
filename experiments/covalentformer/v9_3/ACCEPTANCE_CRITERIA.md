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

---

# AMENDMENT 1 — 2026-12-19, recorded BEFORE any applicability verdict was read

The original criteria above are preserved verbatim in `ACCEPTANCE_CRITERIA.v1.frozen.md`
(sha256 prefix `42ef3cc83e12cefb`). This amendment was written while the applicability audit was
still running and **before any of its verdicts were inspected**, so it cannot have been tuned to the
result. Three corrections, all raised by the external reviewer, all accepted.

## A1.1 — the 9.4/paper baseline is PROVISIONAL, not a comparator

The v9.2 figure of 9.4 validated reasoning-bearing pairs/paper (25.34 x 37.0%) was computed under
eligibility criteria that **did not include a pair-level rationale applicability test**, because no
such test existed. v9.3's eligibility will include one. Comparing them directly would compare two
different definitions and would flatter v9.2.

**Correction:** both versions are recomputed under the SAME final eligibility definition, including
applicability, once that definition is fixed. The v9.2 applicability rate is measurable
retrospectively on the frozen cohort -- the audit now running does exactly that -- so a like-for-like
baseline is obtainable and will be computed before any PASS/FAIL judgement.

**The PASS threshold of 11.0/paper is therefore SUSPENDED until the common definition exists.** It
will be restated as a ratio against the recomputed v9.2 baseline (>= +17%), not as an absolute count,
because the absolute count depends on a definition that is still being fixed.

**A lower yield at substantially higher quality is a SUCCESSFUL outcome**, and the primary metric
must not be read in a way that punishes it. If applicability filtering cuts yield while raising the
share of pairs whose rationale genuinely explains the edit, that is the instrument working.

## A1.2 — the automatic <40% termination rule is WITHDRAWN

The original criteria said applicability below 40% per parent-episode would end the project. That
was wrong, for a reason I should have seen: **low aggregate applicability is most likely an artifact
of systematic enumeration, which is a SELECTION problem with a straightforward fix, not a property of
the literature.** If explicitly discussed pairs show high applicability and systematically enumerated
pairs show low applicability, the corpus supports the learning task and the remedy is to filter or
down-weight enumerated pairs -- not to abandon it.

**Correction:** applicability is reported SEPARATELY for `explicitly_discussed` and
`systematically_enumerated` pairs, and separately per pair and per parent-episode, before any
go/no-go reading. No aggregate applicability number triggers termination. The audit sample was
already stratified on exactly this axis (34 explicitly discussed, 91 enumerated across 9 strata), so
the split is available without re-sampling.

A no-go remains possible, but only on the DISAGGREGATED result: if applicability is low even among
explicitly discussed pairs, the reasoning cannot be attached to individual edits by selection, and
that would be decisive. The aggregate alone is not.

## A1.3 — leakage reported both ways, with the yield cost

Criterion 5 originally specified assessment only after excluding degree-of-freedom-collapse pairs
(homologous series, stereo-inversion sets). Reporting only the filtered number hides how much data
the filter costs.

**Correction:** leakage is reported BOTH before and after the exclusion, **with the number and share
of pairs the exclusion removes**, plus the full sensitivity band. The <= 10% threshold is preserved
and applies to the open-ended subset, as originally written.

## A1.4 — what did NOT change
The primary metric itself (independently validated, reasoning-bearing, usable examples per paper),
the 50/50 cohort design, the 20 duplicates, fresh blind extractors, no mid-run instruction changes,
paper-clustered confidence intervals, and secondary criteria 1-4 and 6-11 are unchanged.

---

# AMENDMENT 2 — 2026-12-19, joint measurement design for the 100-paper validation

## A2.1 — one sample, every axis, plus an overlap subset
The 200 reasoning-bearing pairs are sampled ONCE across both cohorts (stratified by episode size,
hypothesis availability, enumeration class) and **every quality axis is scored on the SAME records**:
applicability, faithfulness, informativeness, leakage, molecular identity. No axis gets its own
sample, so the intersection is computable without the reweighting that separate samples would force.

**A subset is scored INDEPENDENTLY BY TWO READERS to quantify reader agreement**, on every axis, not
just applicability. v9.2 has no such measurement: the auditors in workstream A scored disjoint halves,
so the strictness difference between them (A: 15 applicable items at confidence 3; B: 3; A found 2
`series_context_only`, B found 0) is **unattributable** -- it could be the readers or the items, and
nothing in the design can separate them. The overlap subset fixes that prospectively. Target: 40 of
the 200 double-scored.

## A2.2 — nominal and high-confidence applicability are reported SEPARATELY, with no gloss
Both figures are reported side by side. **Confidence is NOT to be interpreted as hypothesis
specificity, nor as a calibrated correctness rate.** It is the reader's certainty about their own
verdict, nothing more. An earlier reading of mine treated confidence-3 verdicts as evidence that the
hypothesis was too vague to constrain the edit and called the high-confidence figure "the defensible
number" -- that conflated two different things and is withdrawn. v9.2 reference values, reported
without interpretation: nominal 94.9% weighted, high-confidence 80.7% weighted.

**No third standalone audit and no specificity experiment** -- the question of whether vague
locus-level hypotheses constrain an edit is recorded as open and is NOT resolved here.

## A2.3 — structural anomalies trigger verification, never automatic rejection
`data/v9_3_applicability/STRUCTURAL_BENCHMARK.json` holds the seed cases, each a pair where the
recorded text and the COMPUTED structural edit disagree -- defects that quote verification cannot
catch by construction:

| case | kind | defect |
|---|---|---|
| A002 | negative | halogen/chlorine hypothesis; product installs OCF3, which the paper's own change_quote calls electron-DONATING |
| **A003** | **POSITIVE CONTROL** | same hypothesis; adds F at the meta position the hypothesis names. Correctly applicable AND a failed test |
| A044 | negative | quote describes only the C-4 aminoamide; the edit also deletes the chlorine from the 7-O-benzyl, against the paper's stated strategy |
| A090 | negative | right product, WRONG series parent: the edit adds a propanamide (MW 396->452) where the hypothesis argues for cutting ClogP |

A003 is the positive control and penalises over-triggering: a detector that flags A003 is wrong.
Note that A044's applicability verdict was `implements_or_tests` while its structure/text mismatch is
real -- **applicability and structural consistency are separate axes and a case can fail one and pass
the other.** The benchmark grows by adding cases, never by relaxing them.

## A2.4 — failed hypothesis tests are RETAINED explicitly
14.4% of audited pairs (18/125) are genuine negative results: the prediction was made, the edit
implemented it, the data went the other way. These are valid supervision and are flagged
(`is_failed_test`), never filtered. Several carry the authors' own reinterpretation, which is
scientifically the most informative content in the corpus.
