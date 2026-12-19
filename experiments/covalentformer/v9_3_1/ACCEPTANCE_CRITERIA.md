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

---

# AMENDMENT 3 — 2026-12-19: the pre-registered PASS threshold is NOT DECIDABLE as written

Workstream E added paper-clustered confidence intervals -- the first intervals computed anywhere in
this campaign. They invalidate the form of the primary test, and this is recorded BEFORE the
validation runs rather than discovered afterwards.

## A3.1 — the measurement
Cluster bootstrap over papers (4,000 resamples) on the frozen v9.2 validation sample:

| metric | point (weighted) | 95% CI clustered by paper |
|---|---|---|
| faithfulness clean | 88.8% | 81.9-95.0% |
| identity both verified | 73.7% | 60.0-83.3% |
| consistency | 88.8% | 81.0-94.3% |
| product leakage | 12.8% | **5.1-19.8%** |
| joint strict | 49.6% | 35.6-62.9% |
| **joint strict, reasoning-bearing** | **37.0%** | **25.4-50.0%** |
| joint practical, reasoning-bearing | 53.7% | 41.7-64.9% |

## A3.2 — two thresholds are not testable at the planned scale
**Primary metric.** v9.2 is 37.0%; a +17% relative improvement is 43.3%, a gap of **6.3 pp**.
Half-width of the interval by cohort size, same bootstrap:

| papers | 95% CI | half-width |
|---|---|---|
| 60 | 25.3-49.7% | +/- 12.2 pp |
| **100** | **28.1-47.0%** | **+/- 9.5 pp** |
| 200 | 30.7-44.0% | +/- 6.6 pp |
| 400 | 32.4-41.8% | +/- 4.7 pp |
| 800 | 33.8-40.4% | +/- 3.3 pp |

**A 6.3 pp effect cannot be resolved at +/- 9.5 pp.** Roughly 800 papers would be needed for an
UNPAIRED absolute test. That is not the plan and should not become the plan.

**Criterion 5 (leakage <= 10%).** The interval is 5.1-19.8%: it spans the target in both directions.
E43's "14.6% FAILS" and this cycle's 12.8% sit inside one interval. **The gate is neither
measurably failed nor measurably passed on 100 pairs**, and reporting it as failed was unjustified.

## A3.3 — why the PAIRED design rescues it, and the restated test
Variance decomposition of the per-paper strict-with-reasoning rate (60 papers): between-paper
variance 0.2153, mean within-paper variance 0.0278 -- **89% of the total variance is BETWEEN papers.**
31 of 60 papers score 0%, 22 score 100%, only 7 are in between: papers are nearly bimodal, so which
papers are drawn dominates everything.

An unpaired comparison of two 50-paper cohorts carries all of that. A **paired** comparison on the
SAME 50 existing papers cancels it, because each paper is its own control.

**Restated primary test:**
- **PRIMARY (powered): the PAIRED per-paper delta on the 50 existing papers**, v9.2 vs v9.3 on
  identical papers, tested with a paper-clustered paired bootstrap and reported as a median
  per-paper difference with its interval. PASS = the 95% interval of the paired delta excludes zero
  in the favourable direction.
- **SECONDARY (generalisation check, NOT a threshold test): the fresh-50 absolute rate**, reported
  with its clustered interval and explicitly NOT compared against a fixed cut. Its role is to show
  the fresh cohort is not systematically worse -- PASS = its interval overlaps the existing-cohort
  v9.3 interval.
- **Criterion 5 restated:** leakage is reported with its interval, before and after the
  degree-of-freedom exclusion, and judged on whether the interval's UPPER bound moves down relative
  to v9.2 -- not against a 10% point cut the data cannot resolve.

## A3.4 — what this does NOT change
The 50/50/20 design, the cohorts already drawn, joint measurement on one sample, the 40-pair
double-scored overlap, separate nominal and high-confidence applicability, the structural benchmark,
retention of failed tests, and criteria 1, 3, 9, 10 (faithfulness floor, identity coverage, zero
checker errors, zero isolation breaches) -- the last two being counts, not rates, and so unaffected.

**Standing rule from here: no threshold is pre-registered without first checking it is resolvable at
the planned sample size.** Three of mine were not, and all three were caught only because intervals
were finally computed.

---

# AMENDMENT 4 — 2026-12-19: Amendment 3's statistics were wrong. Restated

Amendment 3 is preserved above, unedited, as part of the amendment history. Two of its inferences do
not hold, and the reviewer was right to reject them. **Both errors were mine and both were in the
direction of making the criteria easier to pass.**

## A4.1 — "overlapping confidence intervals" is NOT a test of generalisation
Amendment 3 set the fresh-50 criterion as: PASS if its interval overlaps the existing-cohort v9.3
interval. **That is not a test.** Two wide intervals overlap easily regardless of whether the
underlying quantities are equal, so the criterion is passed by IMPRECISION -- the less data we
collect, the more certainly we pass. It rewards exactly the wrong thing.

**Restated:** the fresh-50 result is reported as an **estimate with its paper-clustered interval, and
no pass/fail attached.** If an equivalence claim is ever wanted, it needs a pre-stated equivalence
margin and a test against that margin (TOST or an interval wholly inside the margin) -- not overlap.
No such margin is set here, so **no equivalence is claimed.** The fresh cohort's job is to show what
v9.3 produces on papers nobody has studied; that is a description, not a hypothesis test.

## A4.2 — "the upper bound moves down" is NOT a leakage pass condition
Amendment 3 restated criterion 5 as: judged on whether the interval's upper bound falls relative to
v9.2. **An upper bound can fall while the rate is unchanged or worse, purely from a narrower
interval or a different sample.** As written the criterion is close to unfailable, which is the same
defect I was trying to correct.

**Restated:** leakage is reported as a **point estimate with its interval, before and after excluding
degree-of-freedom-collapse pairs, with the number and share of pairs the exclusion removes.** The
<=10% scientific target is **retained as a reference point, not as a gate the 100-paper run can
settle** -- the v9.2 interval (5.1-19.8%) spans it, and no 100-paper result will resolve it either.
Whether leakage is acceptable is a judgement to make on the reported estimate and its uncertainty,
explicitly, and not one to launder through a threshold.

## A4.3 — a variance decomposition is not a power calculation
Amendment 3 argued that because 89% of variance is between papers, the paired design "rescues" the
primary test. The decomposition is correct and the direction of the argument is right, but **it does
not establish power.** Paired power depends on the variance of the per-paper DIFFERENCE between v9.2
and v9.3, which cannot be known before v9.3 exists. Papers where both versions yield 0, or both
yield 100%, contribute nothing to a paired comparison, and 53 of 60 papers sit at one extreme or the
other.

**Restated:** the paired existing-50 delta is the **primary reported result** -- median per-paper
difference with a paper-clustered paired-bootstrap interval, plus the count of informative
(discordant) papers, which is the real effective sample size. **No PASS threshold is pre-registered
for it, because no honest power statement can be made in advance.** The result is reported with its
interval and its discordant-pair count, and the scale-up decision is made on that evidence. If the
interval is too wide to support a decision, the correct conclusion is "underpowered at 50 papers",
reported as such -- not a pass.

## A4.4 — value-column recall was reported without its condition
I reported "value-column recall 1.00 (13/13)" as a headline. **It is conditional on the table having
been recovered at all**: only 13 of 100 benchmark tables were recovered as structured objects, so the
honest statement is "of the 13 tables recovered, all 13 retained their value column", against an
existence recall of 0.13. **Numerical CORRECTNESS of recovered values has not been measured** beyond
a single spot-check. It is now part of the 200-pair joint audit, verified against the source PDFs.

## A4.5 — the scientific targets are retained as reference points
The original targets (criteria 1-11 in the pre-registration) stay in the report as reference points
with uncertainty shown against each. What changes is that **a target is no longer treated as a gate
where the measurement cannot resolve it.** Criteria 9 and 10 (zero checker errors, zero isolation
breaches) remain true gates: they are counts, not rates, and a single breach is decidable.

## A4.6 — identical quality definitions on both sides, verified
v9.2 and v9.3 must be scored by **the same code path on the same definitions.** This is checkable and
will be checked: `score_all.py` recomputes the v9.2 figures from the frozen verdict files, and a test
already asserts it reconciles with E46 to 0.1pp. The v9.3 run must go through that same function,
with applicability included in eligibility on BOTH sides -- which requires the retrospective v9.2
applicability measurement (E47/E47-bis) to be joined to the v9.2 cohort before any comparison is
reported.

**Standing rule, extending Amendment 3's:** no criterion is pre-registered unless it can be FAILED by
a plausible result. Three of mine could not be.

---

# AMENDMENT 5 — 2026-12-19: paired-comparison and target-reporting corrections

## A5.1 — a baseline of 0% or 100% does NOT make a paper uninformative. My claim was wrong
Amendment 4 said "papers where both versions yield 0, or both yield 100%, contribute nothing to a
paired comparison, and 53 of 60 papers sit at one extreme or the other." **The parenthetical was
right and the headline inference was wrong, and I stated it in the misleading order.** What makes a
paper uninformative is that its v9.2 and v9.3 values are EQUAL -- not that its v9.2 value is extreme.
A paper at 0% under v9.2 that reaches 50% under v9.3 is the single most informative kind of
observation we can get, and under my framing it would have been dismissed before being measured.

**Restated: compute the actual within-paper difference for every one of the 50 existing papers.**
No paper is excluded, screened out, or down-weighted on the basis of its v9.2 value. The
discordant-paper count is an OUTPUT of the comparison -- reported after the fact to characterise the
effective sample size -- never a filter applied before it.

## A5.2 — the original scientific targets are preserved and reported against explicitly
Amendments 3 and 4 progressively loosened criteria to the point where little could fail. Targets are
restored as targets. For EACH original criterion the report states:

1. the point estimate,
2. its paper-clustered confidence interval,
3. and a verdict in exactly one of three words: **MET** (the interval lies wholly on the good side of
   the target), **MISSED** (wholly on the bad side), or **UNCERTAIN** (the interval spans it).

`UNCERTAIN` is a real, reportable outcome and is not to be presented as a pass, a fail, or a reason
to move the target. v9.2 reference: leakage 12.8% [5.1-19.8%] against a <=10% target is
**UNCERTAIN** -- which is the honest verdict I should have given instead of first "FAILS" (E43) and
then a near-unfailable restatement (Amendment 3).

## A5.3 — v9.2 and v9.3 must BOTH be independently audited, under identical definitions
**Audited v9.3 quality must never be compared against an unaudited v9.2 proxy.** Every v9.2 quality
figure in this campaign comes from the 100-pair validation sample, independently scored on five axes;
the applicability figure comes from the separate 125-item audit (E47/E47-bis). The v9.3 side must be
audited the same way, on the same axes, with the same rubric, before any paired number is reported.

Concretely, and checkable before launch:
- The 200-pair joint audit samples from BOTH cohorts, scoring every axis on the same records.
- For the 50 existing papers the audit must cover **both** their v9.2 records and their v9.3 records,
  so the paired delta is audited-vs-audited. A v9.2 figure carried over from the earlier sample is
  usable only where the SAME pairs are re-audited under the v9.3 rubric.
- v9.2 applicability must be joined to the v9.2 cohort before eligibility is recomputed, or the two
  sides use different eligibility definitions -- which is the error Amendment 1 was written to stop.
- Both sides go through `score_all.py`, whose test already asserts reconciliation with E46 to 0.1pp.

**If a v9.2 counterpart for a given pair was never independently audited, that pair is reported as
unpaired and excluded from the paired statistic, with the count stated.** It is not back-filled with
a proxy.

---

# AMENDMENT 6 — 2026-12-19: the paired unit is the PAPER, and F7 claims nothing

## A6.1 — pair the comparison by paper, not by matched molecular pair
Amendments 4 and 5 left the paired comparison implicitly keyed on matching molecular pairs between
versions. **That silently discards the two effects the validation most needs to see**, because a pair
that exists in only one version has no counterpart to match:

- a pair v9.3 **newly recovers** (from repaired tables, mined below-floor design parents, or rule 4e's
  `pair_basis` admitting a supported comparison v9.2 dropped) has no v9.2 twin, and
- a pair v9.3 **removes** (quarantined on contradicted identity) has no v9.3 twin.

Matched-pair keying would drop both from the measurement -- so the headline improvement would be
computed over exactly the pairs v9.3 did NOT change. **The primary unit is therefore independently
audited, reasoning-bearing, usable examples PER PAPER**, under identical definitions on both sides.
Newly recovered and removed pairs are both inside that count by construction. Exact matched-pair
analysis is retained as a **supplementary** view, useful for asking whether the SAME pair improved,
and never as the headline.

## A6.2 — F7: no automated structural detector is claimed to exist
`STRUCTURAL_BENCHMARK.json` has four cases (A002, A003 as positive control, A044, A090) and **no
consumer**: no structural-anomaly detector exists. Preflight 3 executed the benchmark with a
reference probe to prove the fixture is well-formed -- all 8 SMILES parse, deltas and MCS compute --
and that is the whole of what has been demonstrated.

Development of a detector is **deferred**, and does not delay extraction. In its place, **structural
edit-versus-rationale consistency is scored by hand in the independent 200-pair audit**, as one of
its axes.

**No report, table or manuscript sentence may state or imply that automated structural-anomaly
detection exists.** The benchmark is a fixture awaiting a consumer, and is to be described as such.
Structural anomalies trigger verification, never automatic rejection -- so even a future detector
would gate a human look, not a discard.

## A6.3 — what the four preflight checks changed, for the record
All four passed, and three found defects that would have damaged the run:
- **F1 would have invalidated the repaired packets outright**: the checker hard-errored on exactly
  the below-floor design parents the repair had just rescued, so an extractor would have been told
  the paper's own design parent does not exist. Every component passed in isolation; the chain was
  unusable. This is the argument for the integration check having been required.
- **Five silent weighting fallbacks** removed, and `aggregate_faithfulness.py`'s weighted block is
  now known **never to have run** -- its 36-episode numbers are raw means, not corpus estimates.
- **Three absent-becomes-pass paths** removed, including one that printed "0.0% PRODUCT LEAKAGE" over
  zero judgements, vacuously passing the <=10% target. The same unfailable-criterion defect
  Amendment 4 corrects in prose was also present in code.
