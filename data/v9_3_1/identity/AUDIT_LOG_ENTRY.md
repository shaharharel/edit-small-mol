# Audit-log entry — v9.3.1 workstream F: review-first molecular identity policy

**FOR MERGE INTO `experiments/covalentformer/v9/DATA_GENERATION_AUDIT.md` BY THE LEAD.**
Filed as a standalone entry rather than appended directly, because the audit log is shared across
the concurrent v9.3.1 workstreams and this one owns no part of it. Commit `8376ac6` (WS-E) already
swept this workstream's in-progress files into another workstream's commit, so a mid-flight append
to a shared markdown file would collide.

- **Date:** 2026-12-20
- **Workstream:** F (molecular identity screening), v9.3.1 production patch
- **Code:** `experiments/covalentformer/v9_3_1/identity_policy.py` (new),
  `experiments/covalentformer/v9_3_1/correction_layer.py` (patched),
  `tests/test_v9_3_1_identity.py` (new, 28 tests)
- **Artifacts:** `data/v9_3_1/identity/{POLICY_IMPACT.json, REVIEW_QUEUE.csv,
  correction_layer_run_LEGACY.json, correction_layer_run_REVIEW_FIRST.json,
  REGRESSION_repaired_LEGACY.json}`

---

## 1. Motivation

The blinded 200-pair audit scored the automated identity quarantine against independent
adjudication for the first time non-circularly. Population-weighted it is **16.9% precise and
17.0% sensitive**. Over the 3,021-pair run cohort that is ~146 true identity faults, of which the
detector catches ~25 and misses ~122, while removing ~122 sound pairs — for a **0.6-point**
identity-accuracy gain (95.15% → 95.77%).

The raw recall of 72.2% (13/18) is an artefact of a design that defines its strata by the
detector's own predictions and oversamples predicted-faulty 8.2×. It must never be quoted.

Lead's binding instruction: *use the detector to prioritise verification and reserve automatic
exclusion for demonstrated faults.* Major detector redevelopment was explicitly out of scope.

## 2. Method

A `--identity-policy {legacy,review_first}` switch in the correction layer. `legacy` reproduces
v9.3 bit for bit so the intended diff can be **shown** rather than asserted. `review_first`
splits every quarantine reason into:

- **demonstrated** — the record itself proves the fault; automatic exclusion preserved:
  `both_identities_contradicted`, `one_identity_contradicted`,
  `identity_materially_ambiguous__source_conflict`, `label_case_collision__no_structure_returned`,
  `null_edit__structures_identical_as_supplied`.
- **presumptive** — the flag says *look*, not *wrong*; routed to `review_queue`:
  `sweep_flagged_identity__tier_strong`, `..._tier_review`,
  `null_edit__counterion_or_salt_difference_only`, and the two new checks below.

v9.3's single `null_edit__salt_normalisation_declared` reason is split in two. It had lumped
"the two structures are the same" with "the two structures differ only by a counterion"; all 8
audited removals of the second kind were adjudicated structurally **consistent**, 7 of 8 with both
endpoints verified, and all 8 are one episode (doc_16893/e4).

## 3. Results

### 3.1 Yield impact (exact counts; every pair carries a decision, so these are not estimates)

| | legacy | review_first |
|---|---:|---:|
| records | 231 | 239 |
| **pairs removed** | **147** | **13** |
| pairs newly removed | — | 0 |
| `review_queue` | 29 | 172 |
| `normalise_only` | 55 | 54 |

**134 pairs return to the usable pool** (4.4% of the 3,021-pair cohort). Population-weighted,
137.4 of them, of which **118.5 (86.2%) are sound** and 18.9 (13.8%) carry a fault.

### 3.2 Measured performance — every rate raw AND population-weighted

| | legacy raw | legacy weighted | review_first raw | review_first weighted |
|---|---:|---:|---:|---:|
| TP | 13 | 24.85 | 3 | 5.93 |
| FP | 67 | 122.15 | 2 | 3.67 |
| FN | 5 | 121.60 | 15 | 140.53 |
| precision | 16.25% | **16.90%** | 60.0% | **61.72%** |
| recall | 72.22% *(artefact)* | **16.97%** | 16.67% *(artefact)* | **4.05%** |
| identity accuracy of the retained pool | 95.83% | **95.77%** | 92.31% | **95.33%** |

Identity accuracy before any quarantine: 91.0% raw, **95.15% weighted**.

**The trade, stated plainly:** weighted precision rises 3.7× (16.9% → 61.7%), weighted recall
falls from 17.0% to 4.1%, 134 pairs come back, and the retained pool's identity accuracy gives up
0.44 of the 0.62 points the automated quarantine was buying (95.77% → 95.33%, against an
unquarantined 95.15%).

**Weighting self-check (passes):** the design-weighted count of pairs the legacy policy removes is
**147.00** against an exact removal count of **147**. The weights are self-consistent, so the
weighted split of those 147 removals into 24.85 faulty / 122.15 sound is trustworthy. (The
dispatch brief's "~111 sound" appears to have been derived as 134 − 23 rather than from the
weighted FP column; 122.15 is the directly weighted figure and reconciles exactly with 147.)

### 3.3 HYPOTHESIS TEST — evidence provenance of the false positives: **HALF-CONFIRMED**

Hypothesis: the detector compares against mined answer-key labels while auditors read the PDF, and
three auditors independently found printed formula lines unreliable (a07: doc_129458 prints
C29H27N5O6 for five different compounds 10j–10n with five different masses; the masses match the
recorded structures to ±0.01 and the formulas are simply wrong — a00 and a05 found the same in
doc_129458, doc_52754 and doc_17246). If true, the false positives are an answer-key quality
problem, not detector logic.

Of the **61** identity-flagged pairs with **both endpoints verified** by auditors:

| evidence channel | n | share |
|---|---:|---:|
| formula-derived (prose formula ± shared-shape promotion; 1 table formula) | **33** | 54.1% |
| `duplicate_structure`, subtype `one_record_under_several_labels` | **28** | 45.9% |
| tabulated-mass-derived | 0 | 0.0% |
| IUPAC-name-derived | 0 | 0.0% |

Over all 72 sweep-flagged removals: 39 formula-derived, 33 structure-derived, 0 mass, 0 name.
Corpus-wide the MW/mass sweep read **zero** tables in this run
(`papers_with_a_table_the_mw_sweep_could_read: 0`) and the sweep has **no IUPAC-name channel at
all**.

**Verdict.** The *general* claim holds — every false positive traces to an answer-key artefact, and
not one flag anywhere in the 100-paper run came from a channel the auditors found reliable. The
*specific mechanism* does not: bad printed formula lines account for only 54% of them. The other
46% come from one ChEMBL molregno reused under several `compound_key`s, a mapping collision that
never reads a printed formula. **Repairing formula lines alone would leave 46% of the false
positives in place.**

Paper clustering confirms the brief and sharpens it — the two mechanisms are paper-disjoint:

| paper | removals | TP | FP | channel |
|---|---:|---:|---:|---|
| doc_16342 | 25 | 3 | **22** | prose formula (100%) |
| doc_47097 | 16 | 1 | **15** | duplicate structure (100%) |
| doc_129458 | 8 | 0 | 8 | prose formula |
| doc_16893 | 11 | 4 | 7 | duplicate structure |
| doc_8136 | 8 | 2 | 6 | duplicate structure + prose formula |
| doc_13344 | 5 | 0 | 5 | duplicate structure + table formula |

Two papers hold 37 of the 67 raw false positives, one per mechanism.

### 3.4 Two new mechanically detectable faults (a04's A-28) — both review-tier

**A-28a `outcome_values_not_from_parent_label_row`.** Asserts `values_before` comes from the
`parent_label`'s own table row, by **column position**: locate the column of the named table where
`values_after` sits *exactly* in the product label's own row, then read the parent label's own row
at that same column. The product-side exact match is the calibrator — it proves the row and column
reading works for that table, so an absence on the parent side is informative rather than a
parsing artefact. A footnote marker, `NA` or an empty parent cell is **unverifiable**, never a
fault.

Measured over all 3,021 pairs: 879 confirmed, 3,154 unverifiable, 1,211 not table-sourced,
**8 findings across 4 pairs in 2 papers** — including **doc_17246/e0/p14**, the wrong-parent 5×
error two auditors found independently, together with its two previously-unaudited siblings
**e0/p13 and e0/p15**, which carry the same substitution (compound **1**'s Table 6 value 3.5(2.7)
recorded against parent **14**, whose own Table 1 breast cell reads 0.7(2)). Plus
doc_12295/e1/p3.

Three looser formulations were measured and rejected before this one: "value absent from the
parent's row anywhere" gives 506 findings in 14 papers (the repaired table objects drop activity
columns, so absence is usually a parsing artefact); adding a product-side token-subset calibrator
gives 74; requiring an exact product-side match but matching columns by token subset gives 9, with
an R-group false positive (`values_after` of `2(2)` token-matches the substituent cell `NH2`).

**A-28b `conjugate_formula_breaks_series_arithmetic`.** Recomputes conjugate product formulas from
the paper's stated naming convention by exact formula arithmetic: where key label `L2` is the
conjugate of label `L`, the element delta `formula(L2) − formula(L)` must be constant across the
series cohort sharing `L2`'s arm. Multi-fragment entries (salts, metal complexes) and
SMILES-less entries are excluded — a written-out dianion shifts the delta by whole formula units.

Measured over 100 papers / 60 conjugate pairs: **2 findings, both in doc_16893, zero elsewhere.**

- **5R2** — delta `C5N2O1S2` where siblings 4R2 and 6R2 both give `C9H8N2O3S2`, a difference of
  C4H8O2. This is the fault two auditors independently showed by exact formula arithmetic: 5R2 is
  structurally 5Q2. Direct confirmation from the key itself — **5R2 and 5Q2 carry the same
  molregno 49430 and byte-identical SMILES.**
- **5M2** — delta off by H4 from 4M2/6M2: its recorded structure is the dearomatised
  2,5-dihydro-1,3,4-thiadiazole (`C1N=NC(...)S1`) where its siblings carry the aromatic
  thiadiazole (`c1nnc(...)s1`). Not previously reported.

### 3.5 Negative / corrective findings from this work

- **The one-line `parent == product` check that a07 and a09 both recommended is exactly equivalent
  to the chemistry-based `as_supplied` null-edit scan on this corpus: 13 = 13**, pinned by a test.
  It needs no RDKit, no canonicalisation and no tautomer model. All four confirmed cases
  (doc_8136/e5/p0, /p3, doc_8136/e7/p0, doc_47097/e1/p1) are in both.
- **A naive `parent == product` is WRONG, by 10 pairs.** Pandas reads an empty SMILES cell as NaN
  and `str()` makes it the four characters `"nan"`, so the naive form calls every pair with *no*
  structure on either side a null edit — 10 spurious hits in the run cohort (doc_72175 e6/e7,
  doc_118858/e0/p4) that would have been removed under a reason asserting the two structures are
  the same when in fact neither exists. `_NOT_A_STRUCTURE` guards it; a test pins it.
- **Two silent-join defects were introduced and caught during this work**, both instances of FIX
  3's documented hazard that the answer key (`16893`), the packets (`doc_16893.json`) and the
  pairs CSV (`doc_16893`) spell document ids three different ways. Unguarded, A-28a examined 0
  pairs and A-28b's findings reached 0 pairs — both silently, both exit 0. The layer now asserts a
  non-zero examination count for A-28a and reports `new_check_reach` for both.
- **The impact measurement must score all 200 audit rows, not only the 85 carrying a quarantine
  record.** The 115 rows with no record hold the false negatives; scoring only the recorded ones
  inflates weighted recall from 0.170 to 0.491 and raw recall from 0.722 to 0.929. A test pins it.

## 4. Regression evidence

`--identity-policy legacy` on identical inputs (`data/v9_3_packets_repaired/tasks`,
`data/v9_repr100/ANSWER_KEY_DO_NOT_SHIP.json`, `~/Downloads/res_pair/v9_2_all_pairs.csv`,
`data/v9_final_validation/identity_verdicts.json`) against the stored
`data/v9_3_applicability/correction_layer_report_repaired.json`:

- `quarantine.decisions` **identical** (all 248)
- `quarantine.scope_counts` **identical**, `quarantine.rule_hits` **identical**
- `paper_sweep` **identical**, `null_edits` **identical**,
  `recall_vs_adjudicated_contradictions` **identical**
- Only differences: three declarative keys added to `quarantine.policy` naming the policy
  (`identity_policy`, `identity_policy_version`, `review_first`), the new top-level report
  sections, and three `meta` fields that are `null` in the stored copy because it predates FIX 3
  (`n_answer_key_documents`, `key_documents_without_a_packet`, `coverage_assertions`) — present
  and identical in an unpatched run of the same code against the same inputs.

On the run cohort, `--identity-policy legacy` reproduces the frozen
`QUARANTINE_PREDICTIONS.run.frozen.json` with **0 of 231 decisions differing**, and identical
`scope_counts` and `rule_hits`.

Tests: `tests/test_v9_3_1_identity.py` — 28 pass. Every behaviour that changed carries an injected
mutation proven to fail via `_mutation_must_fail`, which fails the test if the broken variant
passes. Neighbouring suites (`test_v9_3_1_integrity.py`, `test_v9_3_1_flag_propagation.py`) still
pass: 60 total.

## 5. Residual limitations and deferred defects

1. **Recall is untouched and is the dominant residual problem.** The detector still finds ~17% of
   identity faults weighted; review-first does not improve that and, by removing less, lowers the
   share of faults actually excluded from 17.0% to 4.1%. ~140 faults (weighted) remain in the
   retained pool. Fixing it means detector redevelopment, which is out of scope.
2. **The 172-row review queue needs an owner and a disposition rule.** The policy converts a
   silent removal of ~122 sound pairs into a visible queue. Unworked, it is a backlog, not a
   finding. It is cheap to work: 3 papers hold 102 of the 172 rows (doc_16342 44, doc_47097 34,
   doc_16893 24), so clearing three papers clears 59% of it.
3. **`one_record_under_several_labels` is 46% of the false positives and is fixable without
   touching detector logic** — it is a `compound_key`→molregno mapping collision in the mined key,
   not a paper fault. Resolving labels by their own `compound_key` rather than by structure is the
   obvious candidate. Deferred: it is detector/mining work.
4. **A-28a is blind on 72% of table-sourced outcomes** (3,154 unverifiable of 4,041 examined),
   mostly where the repaired table objects dropped the activity columns and `tables_original` does
   not align by column either. Precision-first by design; the yield is not the point.
5. **A-28b reaches one paper.** Only 60 conjugate pairs exist across the 100-paper cohort, nearly
   all in doc_16893. The check is free but narrow.
6. **The demonstrated set is small on this cohort only because the verdict map is empty by
   construction** (the frozen predictions are detector-only, so nothing is adjudicated). With real
   adjudications the demonstrated set grows substantially — 85 of 248 records in the repaired
   corpus carry `one_identity_contradicted` or `both_identities_contradicted`.
7. **doc_12295/e1/p3's A-28a finding is not independently confirmed.** Its table glues the
   compound name and the IC50 into one cell, so it may be a column-attribution artefact rather
   than a wrong-parent fault. One row; recorded, not acted on.
