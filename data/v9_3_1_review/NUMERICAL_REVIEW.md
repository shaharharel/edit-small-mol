# Independent review — v9.3.1 numerical-integrity layer

**Reviewer:** independent review agent (does not own `outcome_semantics.py`, `check_my_submission.py`,
`CONTRACT.md` or `tests/test_v9_3_1_outcomes.py`).
**Date:** 2026-12-20. **Branch:** `rlhf-system`. **Env:** `quris`.
**Scope:** the final interaction between `outcome_semantics.py` (OSEM) and `check_my_submission.py`
— the ERROR/WARNING boundary on the direction, units and values axes.
**Method:** every rule was *run over the real corpus*, never reasoned about. Every number here is
recomputed by `tests/test_v9_3_1_numerical_review.py` (20/20 green), so no figure in this document
has to be trusted.

**Pinned at commit `0a785c1`**, which includes wsB's `6c9641f` ("classify_hedge widened 21/27 →
26/27; a ligature was hiding a known fault"). The file moved under this review: a first pass
measured `goal_interpretation_as_direction` at 19 and `direction_basis_missing` at 1,119; after
`6c9641f`'s ligature folding the figures are 21 and 1,117. **Both of the two rows that moved from
warning to hard error are triggered by the extractor's own `note`, not by anything an author wrote**
— see Major M6. Re-measure before quoting any figure here against a later commit.

**Nothing was extracted, dispatched or read from the 25 fresh holdout papers.** No agents, no GPU,
no external cost. Work used the 120 existing submissions, the OSEM/checker/contract sources, the
exporter and scorer, and synthetic fixtures.

---

## Corpus slices, named

The same rule reads a different number of cells on each slice, and this review never quotes one
without saying which.

| id | path | shape |
|---|---|---|
| **A** | `data/v9_3_run/workspaces/*/out/*.json` | **120 submissions over 102 distinct papers** (18 papers were assigned to two extractors), 725 episodes, **3,461 `pair_changes`** (3,262 carrying ≥1 outcome), **5,822 outcomes** |
| **B** | `data/v9_3_run_export/v9_2_source_records.jsonl` | 100 papers / 3,021 pairs / 5,081 outcomes — the cohort OSEM's own docstring measures. Not re-measured here. |

**"Pairs" is ambiguous on slice A** and the two readings differ by up to 11%: `direction_basis_missing`
sits on **905 submission-pairs** but **814 distinct-paper-pairs**. Both are given below. The checker's
header figure of "3,461 pairs" is *all* `pair_changes`; 3,262 carry an outcome; both are right.

---

## Question 1 — Can a legitimate scientific statement be rejected solely because a heuristic fails to interpret it?

**Yes. Four distinct ways, three of them measured on slice A and one latent with a prospective
footprint of 1,117 outcomes.** This is the same family as the three defects found today.

### 1a. Every ERROR predicate in OSEM, classified

20 codes can be raised; 17 are errors (3 are in `SEVERITY` as warnings). **11 of the 17 errors rest
on parsing or classifying free text** rather than on a structural fact.

| code | basis of the judgement | text-dependent? | slice-A footprint (outcomes / submission-pairs / papers) |
|---|---|---|---|
| `units_field_carries_prose` | `_UNITS_PROSE` + `_UNIT_SHAPED` regexes over a free-text field | **yes** | **398 / 266 / 7** |
| `endpoint_names_no_measured_quantity` | `QUALITY_WORD` vs `MEASURED_QUANTITY` regexes over the endpoint string | **yes** | **238 / 215 / 27** |
| `units_field_is_damaged` | `_DAMAGED_UNIT` (small closed pattern set) | semi | 94 / 52 / 3 |
| `both_values_censored_same_bound` | `parse_value` censor detection, incl. `_PROSE_CENSOR` ("or above", "at least") | **yes** | 60 / 57 / 15 |
| `goal_interpretation_as_direction` | `GOAL_INTERPRETATION` regex over `direction_quote` + `quote` + **`note`** | **yes** | 21 / 20 / 6 |
| `mixed_units_not_normalised` | inline-unit extraction + `units_field_names_two_units` token counting | **yes** | 9 / 9 / 6 |
| `direction_contradicts_values` | `parse_value` (censors, ranges, ±, counts, dispersion, inline units) + tolerance | **yes** | 7 / 7 / 4 |
| `unchanged_outside_tolerance` | `parse_value` + 1.2× / 0.10-log constants | **yes** | 0 on A (7 on B) |
| `measured_basis_without_numbers` | `parse_value` | **yes** | 0 today — **1,117 prospective** (§1d) |
| `not_determined_with_decidable_numbers` | `parse_value` | **yes** | 0 today |
| `qualitative_basis_with_numbers` | `parse_value` | **yes** | 0 today |
| `direction_without_evidence` | `classify_hedge` over `direction_quote` | **yes** | 0 today — latent (§1d) |
| `unit_suspect_without_correction` | field presence / equality | no | 567 / 386 / 11 |
| `endpoint_collapses_endpoints` *(warning)* | `_MULTI_ENDPOINT` / `_MULTI_SLASH` regexes | yes | 42 / 42 / 4 |
| `direction_not_in_vocabulary`, `direction_basis_not_in_vocabulary`, `qualitative_direction_without_quote`, `corrected_unit_without_flag`, `normalised_value_not_numeric`, `normalised_values_contradict_direction` | enum / field presence / type | no | 0 |

**825 of the 1,394 outcome-level hard errors on slice A (59.2%) come from a text-dependent
predicate.** Nine of the twenty codes never fire on slice A at all, because
`observed_direction_basis` does not exist in v9.3 records — the layer is largely untested against
the corpus it will govern.

### 1b. CRITICAL — the one-sided inline unit: a hard error on the correct record, a silent pass on the wrong one

`mixed_units_not_normalised` requires **both** value cells to carry an inline unit. With only one
annotated, the 1000× guard is blind, and the direction check then compares two numbers on different
scales:

| record | science | OSEM verdict |
|---|---|---|
| `value_before='0.892 μM'`, `value_after='864.1'`, `units='nM'`, `observed_direction='decrease'` | 892 nM → 864 nM — **a correct decrease** | **`direction_contradicts_values` [ERROR]** |
| `value_before='0.892'`, `value_after='864.1 nM'`, `units='μM'`, `observed_direction='increase'` | 892 nM → 864 nM called an increase — **a 1000× inversion** | **CLEAN** |

This is the most dangerous defect class in the dataset failing in both directions at once, in the
single rule written to catch it. Slice A carries **13 outcomes / 13 submission-pairs / 5 papers**
with exactly one inline unit that differs from the `units` field (`doc_64899`'s `'>1 mM' → '34.2'`
under `units='μM'` is the real instance: a genuine 30-fold decrease that the layer declines to
read). The *false-pass* half has no slice-A instance — which is the point: nothing would detect one.

> Fix shape (for wsB, who owns the file): when exactly one cell carries an inline unit, treat the
> annotated cell's unit as authoritative for that cell and the `units` field for the other, convert
> through `_UNIT_CANON`, and raise `mixed_units_not_normalised` rather than
> `direction_contradicts_values` whenever the two differ. Never decide a direction across an
> unreconciled scale.

### 1c. CRITICAL — `author_qualitative` accepts either sign for the same quote

The path built to preserve the 129 explicitly-supported qualitative rows checks the quote for
*being a comparison* and never for *which way it points*:

```
endpoint='hERG IC50', direction_quote='compound 7 was 10-fold less potent than 6'
   observed_direction='increase'  -> CLEAN
   observed_direction='decrease'  -> CLEAN     <- wrong: "less potent" means the IC50 ROSE
   observed_direction='unchanged' -> CLEAN
```

`classify_hedge` returns only `'comparative'`; it exposes no polarity, so no caller could
cross-check even if it wanted to. Rule 9c-quater was written for exactly this fault group — the
audit's largest, a06, 15 records over 12 papers, a sign inferred from prose — and the new path
licenses it in either direction. The asymmetry is stark: when numbers are present,
`direction_contradicts_values` hard-errors on precisely this polarity confusion (2 of its 7 slice-A
firings are an IC50/Kd read as potency); when numbers are absent, nothing checks it.

Footprint today 0 (no `author_qualitative` rows exist). **Prospective footprint: every qualitative
row on the 3,000-paper external run.** This is the gap that matters most for external extraction and
it is the one axis with no check at all.

> Methodological decision, documented and left: a polarity cross-check is itself a natural-language
> inference, so by the stated severity principle it should **warn**, not error. The minimum useful
> version needs (i) a polarity on `COMPARATIVE_STATEMENT` (more/less/higher/lower/loss/gain) and
> (ii) a small, explicit endpoint-polarity table (IC50/EC50/Ki/Kd/MIC/CL = lower-is-better;
> pIC50/solubility/t½/%F/AUC = higher-is-better), warning only when both are confidently resolved.
> The polarity table is a scientific artifact, not a regex, and should be reviewed as one.

### 1d. CRITICAL — filling `observed_direction_basis` converts the warning into a hard error on 100% of the rows it warns about

`direction_basis_missing` warns on **1,117 outcomes / 905 submission-pairs / 814 paper-pairs /
65 papers** (slice A) — 26.1% of the 3,461 `pair_changes`. The checker's message offers a choice:
*"Set `author_qualitative` with `direction_quote`, or record `not_determined`."* Measured on those
exact rows:

| the extractor complies by writing… | hard errors raised |
|---|---|
| `observed_direction_basis: measured_values` | **1,117 / 1,117 (100%)** — `measured_basis_without_numbers` |
| `observed_direction_basis: author_qualitative`, promoting the best quote already in the record | **1,095 / 1,117 (98.0%)** — `qualitative_direction_without_quote` (890) or `direction_without_evidence` |
| `observed_direction: not_determined` | 204, **none on the direction axis** (181 endpoint-naming, 20 unit_suspect, 9 prose-units, 4 mixed-units) |

So the first branch of the offered choice is unavailable for 98% of rows and
**`not_determined` — deleting the direction — is the only error-free answer.** The warning is not a
soft landing; it is a deferred hard error with one compliant response, and that response is
deletion. What the record actually contains:

| | outcomes | % of 1,117 |
|---|---|---|
| an outcome-level `quote` at all | 23 | 2.1% |
| a `quote` that classifies comparative (**the only cheap fix**) | **22** | **2.0%** |
| a comparative statement, but only in the extractor's own **`note`** (not an author's verbatim sentence, so rule 5 forbids promoting it to `direction_quote`) | 517 | 46.3% |
| a comparative statement sitting in **`fold_change`** | 131 | 11.7% |
| nothing comparative anywhere | 578 | 51.7% |

The lead's premise for warning holds and is in fact understated: on slice A only 2.0% can be fixed
without the PDF, not the ~8% implied by slice B's "849 of 918". But the 131 fold-change rows are a
*different* problem with a cheap fix — see Major finding M4.

---

## Question 2 — The axes, verified explicitly

| axis | verdict | evidence |
|---|---|---|
| **Qualitative comparisons** | **DEFECT (critical)** — preserved but unpolarised; see §1c. `COMPARATIVE_STATEMENT`'s widening is otherwise sound: it correctly admits "slightly more potent", "devoid of activity", "led to a reduction in cardioprotective potency". | `test_defect_qualitative_basis_accepts_either_sign_for_the_same_quote` |
| **Censored values (`>20 → >20`)** | **Correct and defensible.** 60 outcomes / 57 pairs / 15 papers on slice A, all recorded `unchanged`, all forced to `not_determined`. The *values survive* — only the direction field changes — so this is not information deletion. One-sided bounds pointing away from the other value stay decidable (`>5000 → 44` = decrease, clean). | `test_axis_censored_values` |
| **Missing observations** | **Correct.** `not_determined` with both values null is clean; a promoted comparative quote is clean; a non-comparative quote ("see Table 2") raises `direction_without_evidence`. | `test_defect_filling_observed_direction_basis_…` |
| **Endpoint polarity** | **CONFIRMED CORRECT — the contract does not conflate the number with the property.** `observed_direction` is the number, `desired_direction` the goal, and **no OSEM rule relates them**: 2,021 of the 4,701 slice-A outcomes carrying both (43.0%) have *opposite* signs and none is penalised for it. The three canonical contract examples (IC50 100→20, CLint 30→60, solubility 10→50) all come back clean. Caveat: the conflation re-enters through the unpolarised qualitative path (§1c), and `endpoint_names_no_measured_quantity` — the rule written to prevent it — is the layer's worst over-reach (M1). | `test_confirmed_no_rule_joins_the_number_and_the_property` |
| **Ratios / fold-changes** | **GAP (major).** 197 slice-A outcomes carry `fold_change` (171 pairs / 25 papers), 114 in the contract-prescribed shape (no absolute values). `fold_change_direction` is **null on all 114**, `fold_change_reference` on 15 of 163, and **no OSEM code mentions `fold_change` at all** — it is neither checked against `observed_direction` nor admissible as a basis. Count-scale handling (`5/5 → 4/4`, `9/4` refused, `260 (2/6)` = 260) is correct. | `test_axis_fold_change_has_no_home_on_the_basis_axis`, `test_axis_counts_and_ratios` |
| **Mixed units incl. the 1000× class** | **DEFECT (critical)** when only one cell is annotated (§1b). Correct when both are: `'0.892 μM' → '864.1 nM'` yields `unit_mismatch` and `mixed_units_not_normalised`, never a direction. Log-scale separation is correct — AChE pKinc 5.39→4.68 reads as a decrease on the 0.10-log band, not "unchanged" on a 1.15× ratio. | `test_axis_log_scale_and_the_1000x_class` |

---

## Question 3 — Original evidence and uncertainty, end to end

**All three properties hold.** This is the strongest part of the layer.

1. **A corrected unit never overwrites the printed one.** `units` and `units_verbatim` are separate
   keys in `OUTCOME_FIELD_MAP`, each rebuilt from its own source field by its own transform, and
   **no module in `experiments/covalentformer/v9_3_1/` assigns to either**. A disagreement without
   `unit_suspect` is raised (`corrected_unit_without_flag`) and asserted at zero by
   `integrity.py:391`; a flag without a correction is raised
   (`unit_suspect_without_correction`). `value_before`/`value_after` stay verbatim and the
   normalised numbers sit alongside, never instead.
2. **Per-outcome suspect flags are not collapsed to pair level.** All 3,262 slice-A pairs with
   outcomes were flattened through the real `outcomes_flat`: **0 token-count misalignments** across
   every `OUTCOME_FIELD_MAP` column. Per-pair counts (`n_outcomes_unit_suspect`, …) sit *beside*
   the index-aligned per-outcome columns, and the exporter asserts both the alignment
   (`require_alignment`) and the delimiter's reversibility (`require_delimiter_free`).
3. **A pair with one unreliable and three reliable measurements keeps the three.** 66 slice-A pairs
   carry both suspect and clean outcomes; **all 66** retain `pair_has_a_clean_outcome=True`, and
   the flagged outcome is identifiable by index rather than condemning the row.

One latent hazard: the ' || ' delimiter is guarded only *at export*. Nothing stops an extractor
writing it, and OSEM/the checker say nothing (0 collisions on slice A — the guard has never had to
fire). At 3,000 externally extracted papers a note containing `||` would desynchronise the
per-outcome flags and fail at export rather than at submission. → **Minor m3.**

---

## Question 4 — Can a rule be satisfied by deleting information?

**Yes, and this is the most consequential structural finding in the review.**

**Nulling the two value cells and blanking `note` and `quote` — adding nothing, explaining nothing,
and leaving `observed_direction` exactly as recorded — clears 92 of the 97 direction-axis hard
errors on slice A (95%).** Every values-based hard error degrades to a *warning* when the value is
removed:

```
value_before='0.083' -> value_after='12', observed_direction='decrease'   (Hsp90 ITC Kd)
   as submitted : direction_contradicts_values [ERROR]
   value deleted: direction_basis_missing      [warning]
```

The layer is strict exactly where the numbers are present and lenient where they are absent. For a
per-paper-paid external extractor this is the cheapest path past the entire numerical axis.

### Cheapest compliant response, per ERROR code, simulated on the rows it fires on

| code | cheapest response | deletes information? | clears |
|---|---|---|---|
| `direction_contradicts_values` | null `value_before` | **yes — the measurement** | 7/7 |
| `both_values_censored_same_bound` | `observed_direction → not_determined` | no (values kept) | 60/60 |
| `goal_interpretation_as_direction` | **blank the extractor's `note`** | **yes — the explanation** | **17/21 (81%)** |
| `endpoint_names_no_measured_quantity` | append a metric token to `endpoint` | **yes — 166/238 require asserting a metric the packet may not show** | 238/238 |
| `units_field_carries_prose` | strip the text to a bare unit | mostly no (387/398 are genuinely prose); **yes on 5** — see M2 | 398/398 |
| `units_field_is_damaged` | set `units` to the canonical unit | no | 94/94 |
| `unit_suspect_without_correction` | add `units_verbatim` + corrected `units` — **or, on v9.3 records where `units_verbatim` does not exist, DELETE `unit_suspect`** | **yes, in the cohort — the only record that a 1000× defect exists** | 567/567 either way |
| `mixed_units_not_normalised` | add normalised values (+ a non-empty `units`) | no | 9/9 |
| `measured_basis_without_numbers` *(latent)* | `observed_direction → not_determined` | **yes — the direction** | 1,117 prospective |
| `direction_without_evidence` *(latent)* | drop `direction_quote` and go `not_determined` | **yes — quote and direction** | latent |

### The sharpest instance: candour is punished

`_evidence_text` feeds `direction_quote` + `quote` + **`note`** to `GOAL_INTERPRETATION`. `note` is
the *extractor's own prose*. An extractor who quotes the author's hedge to explain their judgement
takes a hard error; an extractor who leaves the note blank takes a warning on the identical record.
**17 of the 21 slice-A firings (81%) are cleared by blanking the note alone**, with
`observed_direction` unchanged. Example (`doc_129493/e3/p4`):

> `note`: "'no further benefit in p-ERK inhibition capability was observed' — stated for 9f and 9g
> together. observed_direction is unchanged because 'no further …"

Delete that sentence and the submission passes. This is the same shape as today's third defect — a
rule that read candour ("members 1–2 are not given anywhere") as "nothing was available". It is
also the shape the v7.2 hedge clause took: it passed its own overreach check (5.1% vs 5.3%) while
usefulness collapsed 25→3, by deleting substance.

> Fix shape: restrict `GOAL_INTERPRETATION`'s trigger to `direction_quote` and `quote` — what the
> *authors* wrote — and never to `note`. A judgement about the author's language must not be made
> from the annotator's language.
>
> **Corroborating evidence from wsB's own change, observed live during this review.** Commit
> `6c9641f` added ligature folding to `classify_hedge`, which moved this code from 19 firings to
> 21. **Both newly-caught rows** (`doc_97455/e3/p0` and `/p1`, "provided no signiﬁcant increase in
> binding to STAT6") are triggered *only* by the extractor's `note`, which quotes the author's
> hedge in order to explain the judgement and then says why Table 3's rows were unreadable. Both
> clear completely if the note is blanked. A tightening meant to catch a known fault instead added
> two hard errors to the most candid records in the class — the exact pattern of today's third
> defect. The fix does catch the fault; the `note` channel is what turns it into a punishment for
> explaining.

---

## Findings by severity

### CRITICAL

**C1. One-sided inline unit: false hard error on a correct record, false pass on a 1000× inversion.**
§1b. 13 outcomes / 13 submission-pairs / 5 papers at risk on slice A; the false-pass half is
undetectable by construction. Same defect family as the `5/5` parse. *Fix before any external
dispatch.*

**C2. `author_qualitative` accepts either sign for the same comparative quote.** §1c. 0 today,
every qualitative row on the 3,000-paper run prospectively. The audit's largest fault group (a06,
15 records / 12 papers) passes clean through the path built to preserve it.

**C3. `direction_basis_missing` is a deferred hard error whose only compliant answer is deletion.**
§1d. 1,117 outcomes / 905 submission-pairs / 814 paper-pairs / 65 papers. `measured_values` errors
on 100%, `author_qualitative` on 98.0%; 2.0% have a promotable quote. The 3,000-paper severity must
*not* be raised to error on this evidence.

**C4. 95% of the direction axis is satisfiable by deleting content.** §Q4. 92 of 97 slice-A
direction-axis hard errors clear on nulled values + blanked note/quote, direction untouched.

### MAJOR

**M1. `endpoint_names_no_measured_quantity` ignores the `units` field that names the metric.**
238 outcomes / 215 submission-pairs / 212 paper-pairs / 27 papers. **72 (30.3%)** sit on records
whose `units` field names the metric outright — `nM (IC50)`, `pIC50`, `% TGI`, `% F` — and **52 of
those carry *both* values**. `endpoint_scale()` reads `units` for exactly this reason ("several
records name the scale only in the unit"); `endpoint_names_measured_quantity()` does not.
CONTRACT.md's own exemption (*"an endpoint that is genuinely categorical says so in its own name —
`% inhibition` … and those are exempt"*) is **unreachable when the % lives in `units`**:
`'Inhibition of carrageenan-induced paw oedema at 3 h'` with `units='%'` and `12.9 → 33.8` is a
complete, correct measurement and hard-errors. A free energy in `kcal/mol` errors too —
`MEASURED_QUANTITY` has no `kcal`. For the remaining **166**, the cheapest compliant response is to
*assert* a metric the packet may not show (`'PARP-1 enzyme potency (Table 2; values not
reconstructed in this packet)'` → write "IC50" and pass). Invention, rewarded.
*Fix: match `MEASURED_QUANTITY` against `endpoint + ' ' + units`, as `endpoint_scale` already does,
and add `kcal/mol` and free-energy units.* This alone retires 30% of the firings and makes the
contract's stated exemption real.

**M2. The `V93_COHORT_EXEMPTION` is declared in a dict nothing reads.** `check_my_submission.py`
mentions it in a comment and never imports it; it routes purely by `f.severity`. **1,059 of the
1,394 slice-A outcome-level hard errors (76.0%) are exempt by declaration and bounce in practice** —
`x12/doc_13344` alone reports **524 errors**, every one unfixable, which is what an extractor or
reviewer re-running the checker on a v9.3 record sees today. 6 of the 120 submissions have *only*
exempt errors. Worse, on records where `units_verbatim` does not exist the one response that clears
`unit_suspect_without_correction` is to **delete `unit_suspect`** — the sole record that a 1000×
defect exists. The exemption's own figures also name the wrong slice: it says
`applies_to: 'the 120-submission v9.3 validation run only'` but carries slice B's counts
(556 outcomes / 379 pairs / 10 papers); on slice A the figures are **567 / 386 / 11**.
*Fix: either implement the exemption (a cohort flag the checker honours) or re-label it as a scope
note and state plainly that the v9.3 cohort does not pass the v9.3.1 checker. A declaration the
tool does not honour is worse than no declaration.*

**M3. `fold_change` is invisible to the whole numerical axis.** 197 outcomes / 171 pairs /
25 papers carry one; 114 in the contract-prescribed no-absolute-values shape;
`fold_change_direction` is **null on 114/114**; `fold_change_reference` populated on 15 of the 163
that overlap `direction_basis_missing`. **No OSEM code mentions `fold_change`.** A fold-change is a
*measured comparison*, yet `OBSERVED_DIRECTION_BASIS` offers only `measured_values` (errors — no
values) and `author_qualitative` (needs an author's comparative sentence). 131 of the 1,117 warned
rows carry a comparative statement *inside `fold_change`* and cannot legally cite it.
*Fix: add `fold_change` to `OBSERVED_DIRECTION_BASIS`, require `fold_change` +
`fold_change_reference` with it, and check `fold_change_direction` against `observed_direction`
through the endpoint's polarity. This converts up to 131 forced `not_determined` downgrades into
recorded, checkable directions — the only finding here that **adds** information.*

**M4. `check_outcome` crashes on a non-string field.** `endpoint`, `units` and `direction_quote`
reach regexes and `.strip()` unguarded; a dict, list or int raises `AttributeError`/`TypeError`
instead of reporting a finding. Slice A already carries **46 dict-valued `fold_change`** fields, so
non-scalar outcome values are not hypothetical — `fold_change` simply happens to be a field OSEM
never touches. For a paid external extractor a traceback is an unactionable failure with no line to
fix. *Fix: coerce with `str(v or '')` at the three entry points, and raise a `*_not_a_string`
structural error.*

**M5. `not_determined` is unmeasurable downstream, so the deferred severity decision cannot be
made.** OSEM defers the 3,000-paper severity of `direction_basis_missing` to *"measuring whether
the warning causes mass downgrade to `not_determined`"*. The token appears **nowhere** in
`experiments/covalentformer/v9_3_1/` outside OSEM and one comment in the checker: `score_all.py`
has no counter, the exporter no audit, the integrity suite no assertion. The confirmation cohort
cannot answer the question it was reserved for.
*Fix: an `observed_direction` distribution (and a `not_determined` rate per paper) in
`score_all.py`'s outcome block, beside `n_outcomes_unit_suspect`. One counter, before the
confirmation cohort runs.*

**M6. The extractor's own `note` decides the severity of a direction finding.** `_evidence_text`
feeds `direction_quote` + `quote` + **`note`** to `GOAL_INTERPRETATION`; `note` is the annotator's
prose, not the author's. **17 of the 21 slice-A firings (81%) are cleared by blanking the note
alone**, `observed_direction` untouched, and the row lands on a warning. An extractor who explains
their judgement is rejected; one who leaves the note blank is not. Full argument and the live
corroboration from wsB's `6c9641f` in §Q4.
*Fix: restrict the trigger to `direction_quote` and `quote`.*

### MINOR

**m1. `units_field_carries_prose` punishes a candour annotation on 5 records.** 398 firings sit on
only **11 distinct strings**; 387 (262 `'10-8 mol as printed; see the note'` + 125
`'mM as printed; see the note'`) are genuinely prose and the ruling is right. But **5 outcomes on
`doc_57816` (4 pairs)** carry a *real* unit plus a candour marker — `'μM (IC50, as printed)'`,
`'ng 3 h/mL (AUC, as printed)'`, `'mL/(kg 3 min) (as printed)'`. The `3` in `ng 3 h/mL` is a
mangled `·`: the extractor is flagging OCR damage in-field, `unit_suspect` is **not** set on any of
them, and the cheapest compliant response is to strip "(as printed)" — deleting the only signal
that the unit is damaged. *Fix: strip a trailing parenthetical before the prose test, and when one
is stripped emit a warning asking for `unit_suspect` + `units_verbatim` rather than a hard error.*

**m2. `direction_within_tolerance` is in `CODES` and can never be raised.** `CODES` is documented
as "exactly the set `check_outcome`/`check_pair` can produce". It is also absent from `SEVERITY`,
so re-adding it would land as a hard error by default on what the module's own comment calls a
deliberately-removed warning that fired on 607 outcomes. *Fix: delete the entry, or move it to a
documented `RETIRED` tuple.*

**m3. The ' || ' join delimiter is guarded only at export.** §Q3. 0 collisions on slice A; a note
containing `||` written by an external extractor would desynchronise per-outcome flags and fail at
export rather than at submission. *Fix: one checker warning on `||` in any outcome field.*

**m4. `OSEM.check_pair` is dead code.** The checker iterates pairs itself and calls
`check_outcome`; `check_pair` is never invoked by any caller in `experiments/covalentformer/v9_3_1/`.
Harmless today, a drift risk if pair-level findings are ever added to one and not the other.

**m5. Slice labelling inside OSEM itself.** The module docstring, `SEVERITY`'s ruling block and
`V93_COHORT_EXEMPTION` mix slice-A and slice-B figures without always saying which
(`direction_basis_missing` "918 outcomes / 745 pairs / 24.7%" is slice B; slice A is 1,117 / 905
submission-pairs / 814 paper-pairs / 26.1% of 3,461). The checker header does this well; the module
should match it.

### ENHANCEMENT

**e1.** Report the 1.2×/0.10-log tolerance *decision* in the finding message as a machine-readable
field (`ratio`, `delta`, `scale` are already computed in `detail` and thrown away at the string
boundary), so a reviewer can re-sort borderline rows without re-running the parser.

**e2.** `_DISPERSION_IN_PARENS` suspends the tolerance for all 123 `doc_17246` occurrences and keeps
the point value — the right trade — but the record does not say the tolerance was suspended. A
consumer cannot distinguish "unchanged within tolerance" from "unchanged, tolerance not applicable".

---

## Methodological decisions documented and left (not acted on)

1. **Should a polarity cross-check exist on the qualitative path (C2), and at what severity?** It is
   a natural-language inference, so the stated principle says *warn*; but it is the only check on
   the audit's largest fault group, so warning may be too weak. Requires a reviewed endpoint-polarity
   table, which is a scientific artifact, not a regex.
2. **Should `both_values_censored_same_bound` stay an error?** It forces `>10,000 → >10,000` from
   `unchanged` to `not_determined` on 60 outcomes / 15 papers. The values survive, so no information
   is lost — but "both compounds inactive at the ceiling" is a real, reportable selectivity result
   that the vocabulary cannot express. A fourth value (`both_censored`) would record it; adding one
   is a schema decision.
3. **Whether the v9.3 cohort is re-run against the new rules (M2).** A cohort question, not a
   severity question, exactly as the lead's ruling says. This review only establishes that the
   exemption is currently unenforced and that 76.0% of slice A's hard errors depend on it.

## Reproducing every number here

```
conda activate quris
python tests/test_v9_3_1_numerical_review.py       # 20/20
pytest tests/test_v9_3_1_numerical_review.py -v
```

Each `test_defect_*` asserts the defect **as it behaves today**, so these footprints stay
reproducible. **When a defect is fixed, invert its test and close the finding in the same change** —
a defect test that quietly starts passing the other way is a lie.

---

## Addendum — findings closed 2026-12-20 (by the workstream that owns the file, not by the reviewer)

Appended, not edited: the analysis above stands as written and at the commit it names. Per this
review's own rule — *"when a defect is fixed, invert its test and close the finding in the same
change"* — the four findings below are closed and their tests in
`tests/test_v9_3_1_numerical_review.py` are inverted (20/20 still green). Re-measured on slice A.

| finding | status | what changed |
|---|---|---|
| **C1** one-sided inline unit | **CLOSED** | `one_sided_inline_unit` REFUSES the comparison instead of converting (the fix shape in §1b was overridden by the lead: which cell `units` governs is not in the record, so guessing the scale would be the same 1000x fault). Both mirror images now take `mixed_units_not_normalised` and nothing else; the normalised pair clears the correct one and traps the inversion via `normalised_values_contradict_direction`. Fires on 4 outcomes / doc_64899, all already erroring. The module's predicate is narrower than §1b's sweep of 13: it compares the inline unit against the TOKENS `units` names (so `'51%'` under `'% degradation'` agrees) and skips incommensurable cells |
| **C2** `author_qualitative` accepts either sign | **CLOSED** | `classify_hedge(..., with_polarity=True)` and `comparative_polarity` expose the polarity; `endpoint_polarity` is the explicit table §1c asked for; `qualitative_direction_contradicts_quote` is an ERROR, not a warning, on the argument that it reports an INTERNAL contradiction and that complying deletes nothing (recorded in `ERRORS_BY_ARGUMENT`). Fires only on a strict increase↔decrease opposition, reads `direction_quote` ONLY — never `note`, so M6 is not reproduced. Validated on the 24 real author quotes in slice A: agrees 12/12 where it resolves, declines 12, contradicts 0 |
| **M4** non-string field crashes | **CLOSED** | `outcome_field_not_a_string`, naming the field and the type; `quote` and `note` covered too. 0 firings on slice A |
| **M2** exemption declared but not implemented | **RESOLVED by re-labelling** | Not wired in, deliberately — the checker cannot tell a v9.3 record from a v9.3.1 one, so routing would need a submission-asserted flag; the one response that clears `unit_suspect_without_correction` on a v9.3 record is to DELETE `unit_suspect`; and the 1,059 findings are true. Now `enforced: False`, `documentation_only: True`, `effect_on_the_checker: NONE`, with slice A's 567/386/11 and slice B's 556/379/10 both carried and labelled. CONTRACT.md states the cohort does not pass the checker |

**Open, by decision:** C3 (`direction_basis_missing` stays a WARNING — the review's own evidence),
C4 (**re-measured: 96 of 101, still 95%** — the fixes move the denominator, not the ratio; the +4 is
doc_64899 entering it), M1, M3, M5, m1–m5.

**Footprints that moved** (re-measure any §1a figure against this): hard errors 1,394 → **1,398**;
`mixed_units_not_normalised` 9 → **13**; `direction_basis_missing` 1,117 → **1,110** (the
unit-defect rows the direction axis no longer second-guesses). Full record, including three
negative results found while validating the polarity reading, in
`experiments/covalentformer/v9/DATA_GENERATION_AUDIT.md` (2026-12-20, numerical layer).

**Round 2, same day:** the adversarial tester's C1-A…C1-E are closed in the same file (one glyph
fold for U+2212 and superscript exponents, the count and dispersion anchors widened, the suspended
tolerance reaching the contradiction, and `fold_change` added as a third `observed_direction_basis`).
**M3 is therefore half closed** — the provenance half; the `fold_change_direction` cross-check is
still open. **M1 is still open and gained a second instance** (`kcal/mol`). Slice-A hard errors stay
**1,398** and every outcome's finding set is byte-identical, so no §1a footprint in this document
moves. Enumerated notation table: `tests/test_v9_3_1_outcomes.py` section 9.
