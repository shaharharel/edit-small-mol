# v9.3.1 release readiness

**Date:** 2026-12-20 · **Branch:** `rlhf-system` · **Release commit:** `0c1e152`

---

## 1. Release readiness

**READY WITH LIMITATIONS.**

Ready: every agreed fix is implemented, regression-tested and frozen by hash; the suite is green;
the frozen v9.3 is byte-untouched; the holdout is uncontaminated and undispatched; and the one
measurement that mattered most — whether the new rules reject correct records — came back **zero**.

The limitations are in §5. None blocks the confirmation run. Two are scientific decisions that are
yours, not ours, and are deliberately left open.

---

## 2. Agreed fixes and their measured impact

| fix | status | measured impact |
|---|---|---|
| **C-1** nine pair-level contract fields had no exporter home | DONE | exporter raised and stopped on the first conformant submission. 96 → **105 columns**; 0 pre-existing cells changed, 0 columns moved. `pair_units` is the only rename |
| **C1/C1-B** value parsing: one-sided inline units, `1.2 × 10⁻⁶`, U+2212 negatives | DONE | the correct record no longer takes a false direction error and **the 1000× inversion no longer passes clean**. All 5,822 slice-A outcomes keep byte-identical finding sets; hard errors 1,398 → 1,398 |
| **C2** `author_qualitative` accepted either sign | DONE | polarity checked against `direction_quote` only, never the extractor's note. Validated on the 24 comparative author quotes: **agrees 12/12 where it resolves, declines 12, contradicts 0** |
| **C2-A** `table_transcription` switched rule 5 off | DONE | a transcription that reads as prose is verified as a quotation. The invented-clause carrier is caught |
| **C2-F** rule 8c anti-gaming did not hold | DONE | the field must name a place **and** say what is there. Two drafts measured and **refused** for rejecting correct records: location-only 73/472, verified-quote-only 426/472 |
| **F-R67 / enumeration export** | DONE | 914 of 3,021 rows (30.3%, 86 papers) now export their enumeration class |
| **Rendered-page evidence** | DONE | 304 ms/paper; ~15 min CPU and 1.4 GB for 3,000. 13 of 15 confirmed direction faults sit downstream of a lost table |
| **Flag preservation** (`unit_suspect`, order fields, uncertainty) | DONE | consumer-facing read 1,565 → 379 (**4.1×**) on `outcome_unit_suspect` |
| **Schema / data-integrity assertions** | DONE | 70 tests, 19 injected-fault proofs; absent input cannot read as a pass |
| **Audit parser** (three representation defects) | DONE | all 240 readings and all 200 unique pairs recovered; 22 tests pinned to all ten real auditor dialects |
| **Recorded digests were never asserted** | DONE | new guard compares both stored digests and the field count against the live contract |
| **Identity detector** | DEFERRED by instruction | precision 16.9% → 61.7% available; used to prioritise verification, not to exclude |

---

## 3. Final test counts, failures, exclusions, mutations

```
702 passed · 0 failed · 10 xfailed · 30 xpassed
```

**One exclusion, stated explicitly:** `tests/test_baseline_integration.py` — a **pre-existing**
collection error (`ModuleNotFoundError: src.models.predictors.baseline_property_predictor`), present
before this work and unrelated to it. No v9.3.1 test is excluded.

**Mutation / fault proofs:** integration smoke — all boundaries reached, all assertions proved;
data integrity — 19 injected faults, all caught; external bundle — 9/9 guard plants refused;
adversarial — 19 passed, 21 xpassed after the fixes landed.

**On the xpassed count:** strict-xfail markers were removed as each defect was fixed rather than left
to report as failures. A permanently red suite is one in which the next real break is invisible.

---

## 4. Confirmed regressions against v9.3

**None.**

- v9.3 is byte-untouched: `git status --porcelain experiments/covalentformer/v9_3/` → 0 lines.
- The export is otherwise byte-for-byte what it was: strike the fourteen added columns and the
  header is the frozen 91 in order; the only differing pre-existing cells are `enumeration_class`
  on 914 rows plus all-empty collapses.
- All 13 reconciled baseline figures are unmoved after two regenerations.
- Three pinned constants moved, all schema growth, no value change: `n_columns` 96 → 105,
  `run_cells` 290,016 → 317,205, `all_cohort_cells` 575,520 → 629,475.

**Precondition P1 (replay triage), the direct test for regression on correct records:**

| class | count |
|---|---:|
| 1 — new required field, not a regression | 36 |
| **2 — genuine false positive** | **0** |
| 3 — true positive, checker right | 2 |

38 hard errors on 22 records the 200-pair audit adjudicated clean, from 1,487 hard errors over 32
submissions / 27 papers. Counts reconcile both ways: 1,385 + 64 + 38 = 1,487; residue 92 + 8 + 3 = 103.

**Zero false positives is the headline.** The dominant defect class found during development was *a
check that fires on a correct record, where the extractor's only workaround is to misreport* — six
instances, each found by a different agent than the one who wrote the rule. After all the rule
changes, none survives on an adjudicated-clean record.

**The 2 true positives are a genuine find, and they are the table-loss pathway again.**
`doc_129713/e5/p0` and `e5/p1`: endpoint *"5-HT2A receptor affinity"*, `observed_direction: increase`,
no values, and the record's own note reads *"affinity worse, so the measured dissociation constant
rises"*. As stored, the fields say affinity **increased** — the opposite of the paper. The audit
marked them clean on `numeric_direction` from **one reader whose `numeric_values` and `numeric_units`
are both `unknown`**, because the table had been lost from the packet. A reader affirmed a direction
they could not verify; the new rule catches it.

---

## 5. Remaining limitations

**Scientific decisions left for you — deliberately not taken:**

1. **Whether a polarity cross-check should exist on the qualitative path, and at what severity.**
   Needs a reviewed endpoint-polarity table, which is a scientific artifact, not a code change.
2. **Whether `both_values_censored_same_bound` stays an error.** It forces 60 outcomes to
   `not_determined`. "Both inactive at the ceiling" is a real selectivity result the vocabulary
   cannot currently express — a schema question, ruled out of scope.

**Operational:**

3. **Bundle custody.** `data/` is gitignored, so the candidate bundle is not version-controlled. The
   roll-up hash is only tamper-evident if the expected value reaches the candidate through a
   *different channel than the bundle*.
4. **The 172-row identity review queue needs an owner** (3 papers hold 102 of 172 rows).

**Accepted and documented, not fixed:**

5. `fold_change` is invisible to the numerical axis (197 outcomes) — now has a measured baseline of
   0 of 5,822 `not_determined`.
6. Rule 1's install-phrasing natural-language hard error (pre-existing).
7. Clause 5's 80-character window misses a coordinate and reader id placed far apart; the two
   executables are exempt from clause 6 alone. Nothing exploits it today — `page_render.py`, which
   carries fifteen auditor verdicts, is correctly outside the exempt list.
8. `one_record_under_several_labels` is 46% of identity-detector false positives.
9. Decimal commas (`1,250` → 1.0) are **named as not handled**, so absence is not read as coverage.
   9c-decies instructs the extractor to write `1250`.
10. `5.82 ± 0.26 × 10⁻⁶` parses as 5.82 and is **left on purpose**: its partner is `6.03 ± 0.48`,
    both mantissas under a header carrying the 10⁻⁶, so the record is correct as stored. Multiplying
    the annotated cell alone would hard-error a correct record.

**Unmeasured, and must not be projected:** nine of twenty ERROR codes never fire on the
120-submission run, because `observed_direction_basis` is empty throughout v9.3. That layer is
largely untested against the corpus it will govern. The confirmation run is where its false-positive
rate becomes honest.

---

## 6. External package readiness

Candidate-facing set builds, verifies and is byte-deterministic across separate processes.

```
ROLL-UP   0352bea94f3bee6aff1553a8ef36c7f28c7b1ea8f982b69e78e6029354b60563
edition   0d1504794e21a0c558fa43f1823a6e7ee99d29606f0c68bac40ccdd66768cd96
source    01777622ab815241cd7f2bb4a848cae2022d7d5160bfe2fc6f4bc542f6d629ed   stale: false
enum      fe6685c98bbab42cbb3996504a9494466406aad7879d942b5ad45474e84fffd9   19 fields
```

Contains: contract, extraction instructions, vocabulary reference, qualification exercise, README,
bundle manifest, verifier, and the two executables shipped byte-for-byte.

**Exclusion re-verified after the contract gained text:** no answer keys, no adjudications, no
quarantine predictions, no prior submissions, **0 verdict rows**, 0 holdout papers cited,
`page_render.py` absent. 9/9 guard plants refused.

**One real gap was found and closed:** the concise instructions had no routing row for a fold-only
table. `fold_change` appeared once, as a field, never as a basis value — so an extractor working
from the quick guide met a fold-only column with nowhere to go. 197 outcomes in our own corpus carry
a fold change; this was a first-attempt-failure generator. One row added from the contract's own
routing, and the table header changed from *"the sentence you have"* to *"the evidence you have"*,
because an extractor skimming for a sentence shape would skip the row added to catch a column.

---

## 7. Expected cost and throughput for 3,000 papers

Every figure is labelled. **None of these is a schedule.**

| quantity | per paper | at 3,000 | what it is |
|---|---|---|---|
| extractor time | 0.92 h median | ~2,760 h | **a floor from automated extractors**, excluding rendering. Task size, **not a human's hours** — it must not be quoted as a labour estimate |
| first-attempt checker pass | 76.7% (92/120) | — | MEASURED. 26 of 28 failures cleared in one correction round |
| contract ambiguities raised | ~4.0 | **~12,000** | MEASURED, by extractors who **could ask**. External extractors cannot: each is either answered in the materials before dispatch or **guessed 3,000 times** |
| rendering | 304 ms | ~15 min CPU, 1.4 GB | MEASURED |
| median pairs per paper | 24.5 (mean 30.2) | — | MEASURED |

**Cost is a model with named inputs, not a number we supply**: the buyer's hourly rate and the hours
on a median paper are the buyer's inputs, because our only time measurement comes from automated
extractors and is the wrong instrument for a human's hours.

**Dataset quality and yield are NOT projected to 3,000.** The pilot's papers were selected to satisfy
a compound-label coverage requirement with known-hard packets deliberately included; the audit
oversampled predicted-faulty records ~8×; and the extractors were not human contractors. The
~12,000 ambiguities line is the single largest operational risk.

---

## 8. Confirmation protocol and whether all 50 papers are necessary

**Protocol:** 25 previously-affected + 25 fresh, analytically separate, cohorts frozen and gated.
The dispatch gate stands at **40/49** assertions; the 9 open are the packet build, **fail-closed at
60/60 absent packets** — correct while the holdout is undispatched. Audit floors are pre-registered:
≥60 fresh records, ≥20 affected, 8 duplicates.

**Recommendation: run all 50.** Not because the affected arm is uncertain, but because the two arms
answer different questions and neither substitutes for the other.

- **The affected 25 cannot be replaced by replay.** Three fixes are unreachable by replay: the
  render/packet layer changes *what the extractor sees*, and no replay of a v9.3 submission shows
  what an extractor would have done with a rendered table in front of them. For those, 25 papers are
  the entire evidence base.
- **The fresh 25 are the only honest false-positive measurement.** The new required fields have no
  value in any existing record, so the 1,384 replay errors in those classes say nothing about how
  often the rules fire wrongly on records *written to the new contract*. Nine ERROR codes have never
  fired at all. Only fresh extraction measures that.

Reducing the cohort would save one of these at the cost of the question it answers.

---

## 9. Release commit and artifact hashes

```
0c1e152  re-point tests that pinned now-fixed defects; clean release state
445f55d  this readiness report
143c171  not_determined baseline; final suite 702 passed
fab785d  precondition P1 closed: 0 false positives, 2 true positives
09f72f4  external package freeze build, roll-up 0352bea9
72be46b  last four Criticals, vocabulary drift, digest guard
1e677bf  integration + scoring guards
9769795  external package built and guarded
0ee56f4  independent review + adversarial + confirmation protocol
0a785c1  data-integrity workstream
```

Bundle roll-up `0352bea94f3bee6a…` · edition `0d1504794e21a0c5…` · contract `01777622ab815241…` ·
enum block `fe6685c98bbab42c…` (19 fields).

---

## 10. Confirmation that no new extraction or holdout evaluation occurred

**Confirmed. None occurred.**

- No confirmation cohort dispatched. `prepare_confirmation.py --gate-only` reports **0 staged
  packets** and fails closed on all 60.
- The 25 fresh holdout papers were **not extracted, not re-extracted, and their scientific contents
  were not examined.** The replay triage asserted its target list disjoint from the pinned holdout
  **before opening any file**.
- `tests/test_v9_3_1_holdout_uncontaminated.py` — 4 passed. Both artifact assertions were previously
  **proven to fire** by planting and removing a holdout artifact.
- No auditors launched on new papers. No external extractors contacted. No GPU consumed, no external
  cost incurred.
- All work used existing v9.2/v9.3 artifacts, existing audit verdicts, previously examined
  publications and synthetic fixtures.

**The confirmation cohort remains uncontaminated and undispatched, awaiting explicit approval.**
