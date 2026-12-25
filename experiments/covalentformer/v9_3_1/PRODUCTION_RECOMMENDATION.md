# Consolidated production recommendation

Date 2026-12-20. All nine analysis workstreams reported. Written against the three
decisions: (1) production extraction baseline, (2) whether the reasoning-completeness pass
earns its cost, (3) operational reliability.

Arms. A = v9.3.1 external (gpt-6.1-terra, high). B = v9.3 external (same executor, same 50
papers). H93 = v9.3 internal, the historical pilot. C = v9.3.1 internal, 15 of the same 50.
A-vs-B is the only clean version comparison; anything internal-vs-external confounds model
with budget and orchestration.

## Decision 1 — baseline: v9.3, with v9.3.1's cheap safeguards

### Where the two arms genuinely differ (same executor, same papers)

| | B (v9.3) | A (v9.3.1) |
|---|---:|---:|
| Unique directed pairs | 1,597 | 1,147 |
| Complete examples (hypothesis + both values) | 400 | 329 |
| — on the 915 shared pairs | 298 | 302 |
| — version-exclusive | 102 | 27 |
| Pooled directed Jaccard (10 duplicates) | **0.813** | 0.565 |
| Pairs anchored on a label absent from `compound_labels` | 10.5% | **0.0%** |
| Identity coverage, 50-paper cohort | 93.48% | 100% (by construction) |
| Pair rows without outcomes | 240 | **27** |
| Missing `hypothesis_role` | 98/119 | **0/91** |
| Cumulative worker time | **304 min** | ~601-748 min |
| Operator interventions | **0** | >= 9 papers |
| Submissions passing the checker | **60/60** | 50/60 |

### What the same-panel evidence says

- **Reasoning quality is equal.** The mixed blinded calibration (two readers, version
  concealed, uniform field set) returns Tier 1-like 35% for B and 35% for A. Reader
  agreement 95-100% on every axis. On the 915 shared pairs the two arms are
  indistinguishable (298 vs 302 complete examples).
- **B's entire advantage is its extra comparisons** (+75 of a +71 net). Those extra pairs
  are where its quality problem lives.
- **~23% of B's pairings are not comparisons the authors make** — two independent audit
  panels, 240 records: valid 77.1%, unsupported_parent 34, redundant_enumeration 14,
  incomplete_record 7. Agreement on the binary valid/not call 85%.
- Four unrelated methods converge on the same defect in the same papers: ChEMBL coverage
  (216 uncurated endpoints, 16 papers), two blinded panels (16 records pairing against
  untested intermediates), the orphan-anchor test (110 of 174 flagged
  `synthetic_relationship`), and three reasoning readers who flagged synthesis-step pairs
  unprompted.

### Why v9.3 still wins

Precision is equal, so B's 39% pair advantage would pass straight through if the pairings
were sound; and its pairing defect is **mechanically identifiable** — `before` absent from
`compound_labels`, or `relationship_type == synthetic_relationship`. Applying that filter:

| | valid | Tier 1 and valid | rows kept |
|---|---:|---:|---:|
| B, all audited | 77.1% | 14.2% | 1,656 |
| B, after filter | **89.2%** | **17.5%** | 1,333 (80%) |

The filter needs no judgement, no audit and no re-extraction. A's pair hygiene is better
but it buys that by construction — a closed label vocabulary — and pays for it in recall,
losing 501 pairs on the same 50 papers, with the gap largest on exactly the papers where
B used uncurated labels (doc_127024 17 vs 54; doc_12958 56 vs 91).

B also wins decisively on reproducibility (0.813 vs 0.565) and operational reliability,
and costs half the worker time. A's schema gains (`hypothesis_role`, outcome completeness,
`not_determined`) are real but cheap to port.

### Recommended production configuration

v9.3 contract and orchestration, unchanged, plus:

1. the patched value parser (comma and space grouping, censors, intervals) — **downstream only**
2. `hypothesis_role` required where a hypothesis exists, `unclear` permitted
3. outcome completeness, including a censored-value field (see the production-critical defect below)
4. `not_determined` for `observed_direction`
5. the mechanical pair filter above, applied as a validation pass, not an instruction
6. packet repair and page rendering, with the loss detector fixed
7. `pair_uid` hashed in any audit sample
8. structure resolution actually run for the cohort (see decision 3)

Reverted or kept out: the eight `9c-*` notation sub-rules, extractor-side value validation,
and the 32k words of supplementary guidance (45,189 words against v9.3's 8,037).

## Decision 2 — the reasoning-completeness pass does NOT earn its cost

261 additions over 892 frozen pairs, 15 papers, three independent readers, 7.7 hours.

| | |
|---|---:|
| Quote grounding | 100% traceable (184 exact, 58 fuzzy >0.9, 19 >0.75), **0 fabricated** |
| Scope | series_level 222 · pair_specific 39 · whole_study 0 |
| Prospective | yes 201 · no 60 |
| **Tier-1 eligible** (pair_specific AND prospective) | **16 of 261 (6.1%)** |
| Cost per Tier-1-eligible addition | **29 min** |
| Cost per grounded addition, any scope | 1.8 min |

**Recommendation: do not adopt it as a production pass.** 29 minutes per usable hypothesis
is roughly 20 extra hours per 50 papers for ~53 additions, moving audited yield by well
under one pair per paper.

The reason is not reader effort — all three refused to promote whole-study aims, and
declined to convert observed trends into design rationales. It is that **the literature
does not contain per-pair reasoning**: 217 of 307 empty pairs genuinely have none;
doc_13752 has one design hypothesis across 118 pairs; doc_36647 has zero prospective
per-pair reasoning by the authors' own statement; doc_108264 is a 940-compound library
screen with nothing anywhere. This reproduces the earlier v7 finding that the literature
reasons about series, not pairs. The ceiling is the papers.

**One open question that is yours, not ours.** 261 grounded, honestly-scoped additions at
1.8 min each is cheap if `series_context_only` records carry downstream value. They are
real author intent, correctly labelled; they fail only the applicability test as defined.
If series-level reasoning is useful training signal, this pass is good value and the
recommendation above flips.

## Decision 3 — operationally reliable, with two gaps to close first

Reliable, on evidence: 60/60 submissions passing, 0 operator interventions, 0 restarts,
304 min cumulative worker time, 33m49s wall clock across 12 extractors, 38/60 first-attempt
passes. Downstream validation is read-only (no code path overwrites a transcribed value)
and every flag carries an exact locator, so corrections route per record without
re-extraction. Arm B's numbers are clean: **0 of 3,932 outcome rows** fail the patched
validator.

Identity, on the real delivered artefact: coverage **98.97%** (5,980/6,042 endpoints, 62
unresolved across 11 of 97 papers), constitution accuracy **92/93 (98.9%)** on blind-first
reconstruction, **zero stereo-only mismatches** in either arm.

### Gap 1 — structure resolution was never run for the confirmation cohort

All ten answer keys overlap the 50 papers 0/50; `external_all_pairs.csv` carries 1,413 rows
with no structure column. The mapper is verified end-to-end (400/400 on two independent
paths, agreeing 400/400), so this is an unrun step, not a broken one. **It must run for the
final confirmation cohort**, otherwise identity is unauditable there.

### Gap 2 — censored outcomes are a production-critical defect in BOTH arms

Of 30 zero-outcome pairs read against the papers, 14 are valid comparisons whose outcome is
censored and the schema cannot hold it: `inact`, `> 5000 nM`, `(inactive)`, `no suppression`,
`inactive at 10 uM`. The extractor's own prose note already carries the right value. **This
loss is biased toward activity cliffs — the most informative edits for an edit-effect
model.** A's 27-vs-240 advantage is substantially just A writing the censored value down
(non-numeric `value_after` 42.9% vs 23.7%). Fixing this is worth more than any choice
between the two contracts.

### Accepted non-critical limitations

- One wrong mapped structure in 93 endpoints: doc_16794 label `II` is mapped as the
  1,10b-dihydro form (two extra hydrogens, two sp3 carbons) where the publication is the
  aromatic tricycle. The other endpoint of the same pair maps correctly, so it is a
  per-record defect, not a convention. ~1% rate, documented, not blocking.
- 5 endpoints where the mapping omits a stereo element the publication defines
  (doc_10903 `14b` anomeric C1'; doc_51825 `146`/`151` camphanoyl centres; doc_77115
  `21`/`35` adamantyl), each self-inconsistent within its own paper.
- 19/120 records carry a wrong unit inherited from text-layer mangling, all self-flagged
  `unit_suspect: true`; doc_45483 stores `mM` against a printed `IC50 (uM)`, a 1000x error.
  Mechanically detectable from the flag.
- Judgement axes carry +/-15 points of reader variance (applicability 62%, leakage 78%,
  omission 72%) against 100% on identity, attribution and all numerics. State this in the
  paper rather than smooth it.
- Five papers where the table-loss detector missed a real loss (doc_77115, doc_74365,
  doc_14647 Table 1, doc_13752, doc_12958).

## The gate needs remeasuring before the final confirmation

Under the full Tier 1 definition applied by today's panels, arm B scores **5.06 usable
pairs/paper [3.76-6.70]**, or 4.52 with invalid pairings removed, 4.67 after the mechanical
filter — all **below the pre-registered 6.93 boundary, upper bound included**.

That boundary came from the v9.3 baseline of 10.57, measured by a *different* panel under a
narrower rubric. The earlier arm A audit, on a rubric without a pair-validity axis, returned
Tier 1 = 57%. A 57%-vs-15.8% spread across rubrics is rubric, not quality, and on today's
panels **both arms would fail 6.93**.

So 6.93 is not transferable, and using it as the approval criterion for the final
confirmation would be measuring the panel, not the process. **Before the 90+10 confirmation,
rescore a sample of the original v9.3 baseline corpus with the same panel and rubric** —
the historical records are on disk and carry structures, so this is scoring work, not
extraction. Without it the confirmation produces a number that cannot be compared to
anything.

## Recommendation in one line

**Freeze v9.3 as the externally executable baseline with the eight additions above; do not
adopt the reasoning-completeness pass; close the structure-resolution and censored-outcome
gaps; and remeasure the baseline on today's rubric before the final 90+10 confirmation.**
