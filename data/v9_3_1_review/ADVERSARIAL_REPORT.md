# v9.3.1 adversarial review — contract and checker

**Date** 2026-12-20 · **Scope** `experiments/covalentformer/v9_3_1/{CONTRACT.md, check_my_submission.py, outcome_semantics.py}`
**Evidence** the 120 existing submissions (`data/v9_3_run/workspaces/*/out/*.json`, 3,461 pairs / 5,822 outcomes),
the 200 audited pairs (`data/v9_3_audit200/`), and synthetic mutations carried on a real clean submission.
**Tests** `tests/test_v9_3_1_adversarial.py` — 19 passed, 38 xfailed, 0 failed (`pytest tests/test_v9_3_1_adversarial.py -q`).
Every defect below is a test that asserts the DESIRED behaviour and xfails today; it XPASSES when fixed.
No extraction was launched, no cohort dispatched, and the 25 fresh holdout papers were not opened.

**Posture.** I act as an external chemist paid per paper, with these three files and nobody to ask.
The question throughout is not whether a rule is wise but **what the tool does to a record, and what
the cheapest available response is.** Nine of the fourteen findings below have a cheapest response
that makes the record worse.

---

## 1. Headline

| | finding | class | severity |
|---|---|---|---|
| C2-A | `change_quote_kind: table_transcription` switches rule 5 OFF; the same invented clause that hard-errors as prose passes clean | 2 | **Critical** |
| C2-F | rule 8c's corroboration is satisfiable by content-free text — including the record's own two labels — while the honest answer draws a warning | 2 | **Critical** |
| C1-B | `1.2 × 10−6` parses as `1.2`, so a PK/permeability direction is inverted: correct records hard-error, wrong ones pass | 1+2 | **Critical** |
| C1-A | a value typed with U+2212 (logP, logD, ΔTm, ΔG) is unreadable, so the honest `measured_values` basis hard-errors | 1 | Major |
| C1-C | the `5/5` fix is anchored: `5/5 (100%)`, `5/5 mice`, `5 of 5` still hard-error | 1 | Major |
| C1-D | `unchanged` on a cell whose dispersion cannot be read still hard-errors, through a different code | 1 | Major |
| C1-E | a measured fold change cannot declare `measured_values`; the escape mislabels a measurement as the author's wording | 1 | Major |
| C1-G | run without a packet — a documented mode — every hyphenated compound label hard-errors as "a range or plural" (54 errors on a clean submission) | 1 | Major |
| C1-H | a structure-only (R-group) table transcription has no recordable form: it is required to supply numbers that do not exist | 1 | Major |
| C2-C | no outcome-level string is ever checked against `paper_text`, so `direction_quote` — the new and sole evidence for `author_qualitative` — is fabricable | 2 | Major |
| C2-D | `direction_quote`'s polarity is never compared with `observed_direction`: "much less potent than 13" supports `increase`, clean | 2 | Major |
| C2-B | a transcription's reported values are never placed in the table it cites, although `identity_policy.check_values_before_provenance` already does exactly that | 2 | Major |
| C1-I | the contract's ideal honest 8c record still draws a VERIFY warning whose remedy it has already applied | 1 | Minor |
| C1-F / C2-E / C2-G / C2-H | thousands separator; page furniture as an input-level quote; null edit by label; bare-number 1000x | 1/2 | Minor–Enh. |

---

## 2. Class 1 — a scientifically CORRECT record is rejected

### C1-B (Critical). `× 10−6` inverts the direction, in both directions
`outcome_semantics._NUM` understands `1.2 x 10-6` and `4.1e-4`. It does **not** understand
`1.2 × 10−6` — the spelling the module's own docstring quotes as a real corpus unit
(`'× 10−6 cm s−1'`). The cell parses as the **mantissa**:

```json
{"endpoint": "Caco-2 Papp", "observed_direction": "decrease", "units": "cm/s",
 "observed_direction_basis": "measured_values",
 "value_before": "1.2 × 10−6", "value_after": "3.4 × 10−7"}
```
→ `direction_contradicts_values` (ERROR): "1.2 → 3.4 is a increase". The record is right; the parse
is wrong. Flip the direction to `increase` and the same record passes **clean** — so this defect
rejects the correct record and accepts its reversal. The fix for `4.1e-4` (doc_9720, six outcomes)
covered the `e-` spelling only. Same root cause as C1-A: the exponent's sign must be ASCII.

### C1-A (Major). U+2212 makes a negative value unreadable
Rule 5 tells the extractor to copy the packet's own characters, and `check_my_submission._norm`
folds U+2212 inside quotes. `parse_value` does not: `parse_value('−0.5').point is None`.

```json
{"endpoint": "logD7.4", "observed_direction": "decrease", "units": "log units",
 "observed_direction_basis": "measured_values", "value_before": "1.2", "value_after": "−0.5"}
```
→ `measured_basis_without_numbers` (ERROR). The two cheapest responses are to delete the basis or
to record `not_determined` — deleting a measurement that is present. Hits logP, logD, ΔTm, ΔG, ΔΔG.

### C1-C (Major). The `5/5` fix is anchored, so one annotation re-breaks it
`_COUNT_FRACTION` is anchored to a cell that is *entirely* `n/m`. A table transcribed as it prints
— `5/5 (100%)`, `5/5 mice`, `5 of 5` — is read as the scalar 5 against 4, a 1.25x change, and
`unchanged` takes `unchanged_outside_tolerance` (ERROR). This is the exact defect fixed on
2026-12-19, surviving a parenthesis. The available workaround is to misreport the value.

### C1-D (Major). `tolerance_na` suspends the tolerance but not the contradiction
`_DISPERSION_IN_PARENS` exists so `6(1)` keeps its point value while the tolerance is suspended,
"because we cannot know whether a difference falls inside the stated dispersion". But
`numeric_direction` then returns `reason='sign_only'`, which is not `'outside_tolerance'`, so a
recorded `unchanged` falls past the `unchanged_outside_tolerance` branch into
`direction_contradicts_values` — an ERROR again, on the same doc_17246 record (MIC `4.9(4) → 6(1)`)
the fix was written to spare. Only the error's *name* changed.

### C1-E (Major). A measured fold change cannot be declared as measured
`check_my_submission` already treats `fold_change` as a reported measurement (rule 4b's `has_vals`),
but `check_outcome` reads only `value_before`/`value_after`. A table with only a relative-potency
column therefore gets `measured_basis_without_numbers` on
`observed_direction_basis: measured_values`, and the one escape that clears it is
`author_qualitative` + `direction_quote` — which **misdescribes a measurement as the author's
wording**, and lands the row in the class C2-C and C2-D show is unverified.

### C1-G (Major). Without a packet, every house-code label hard-errors
The checker documents running with no task file ("exactly how an extractor checks a draft before the
packet is to hand"). With `labels is None` the `lab in compound_labels` branch is skipped and the next
branch fires: any label containing `-` or `,` is reported as "a range or plural (rule 6)".

- `data/v9_3_run/workspaces/x02/out/doc_128818.json`: **0 errors** with its packet, **54 errors**
  without it, every one on a label the packet supplies verbatim (`AV-2`, `AK-1` … `AK-14`).
- The same fires on `(S)-17a` (doc_104622), `3, BAS 12756136` (doc_57829) — 124 instances across six
  submissions when the packet is not found.
- Visible remedies: retype `AV-2` as `AV2`, or drop `(S)-` from `(S)-17a`. Both destroy identity
  information, and both are exactly what rule 2's own comments say journals print (`SDZ-282967`,
  `BMS 986165`).

**Suggested fix (checker owner):** when `labels is None`, suppress the range/plural branch or demote
it to a warning that says the packet was not supplied.

### C1-H (Major). A structure-only table transcription has no recordable form
An R-group / substituent table with no activity column is the ordinary way a matched pair is
established. Rule 4b requires `change_quote_kind` on a table-derived pair; the quote is a reading of
a table, so `table_transcription` is the only honest value; that then demands "the ORIGINAL REPORTED
MEASUREMENTS", and this pair has none.

```json
{"change_quote_kind": "table_transcription", "pair_source": "table",
 "table_ref": "p. 4, Table 1, rows 6a and 10a", "row_before": "6a", "row_after": "10a",
 "column": "R / Y substituent columns", "outcomes": [],
 "note": "Table 1 carries no activity column for these two rows."}
```
→ ERROR, with a note that explains the absence. `verbatim_prose` fails rule 5 containment and
`pair_source: prose` contradicts the kind, so the three available responses are: invent numbers,
mislabel the kind, or drop the pair.

### C1-I (Minor, but it sets the gradient for C2-F). Candour is warned
The contract calls "nothing was available to check it against" plus `ambiguous: true` with an
`alternative` "a complete, correct and fully acceptable record". The checker tests `not _established`
*before* it consults the gap, so that record still draws **VERIFY**, and the warning's remedy
("set ambiguous=true with alternative") is already satisfied by the record it fires on. Compare C2-F:
nine content-free sentences draw nothing at all. The only route to a finding-free ordered pair is to
write something the regex recognises.

### C1-F (Minor). Thousands separator
`parse_value('1,250').point == 1.0`. `1,250 → 950 nM` recorded `decrease` → ERROR; `12,500 → 1,250`
passes by luck. Silent in one direction, a hard error in the other.

---

## 3. Class 2 — a scientifically INCORRECT record is silently accepted

### C2-A (Critical). `table_transcription` is a one-word escape from rule 5
Carrier: `x12/out/doc_129458.json`, pair 0, with a clause spliced into `change_quote`.

| declared kind | result |
|---|---|
| (none) — default path | ERROR `change_quote span not found in the paper` |
| `verbatim_prose` | ERROR `verbatim_prose but this span is not in the paper` |
| `table_transcription` + `table_ref`/`row_before`/`row_after`/`column` | **0 errors, 1 warning** |

The obligations that replace containment — a table number, two row identifiers, a column, some
numbers — are all copyable from the packet's own `compound_labels` and table headers without reading
the paper. The checker's own comment records that `pair_source: table` "used to skip verification
entirely — an escape hatch that would pass ANY invented change_quote"; that hatch is open again under
a new name, and the field was introduced because an auditor found constructed `change_quote` in
doc_76467 and doc_17443 and warned "a paid extractor can fabricate here with no detection".

Aggravating: the one *decidable* half of the locator requirement is weaker than it looks —
`re.search(r'tables?\s*S?\s*[0-9ivx]', ...)` is satisfied by the `i` of the next word, so
`table_ref: "the table is not numbered"` passes it.

**Suggested fix:** require a transcription's `row_before`/`row_after` to be findable in the named
reconstructed table (`task['tables']`), and its reported numbers to be placeable in it (C2-B) — as
warnings, since reconstruction truncates.

### C2-F (Critical). The anti-gaming property of rule 8c does not hold
The contract says inventing corroboration is a rule 5 violation and that corroboration is the only
mechanism that has ever caught a balanced-and-wrong ordered mapping.
`_corroboration_is_checkable` is satisfied by **any one** of:

1. a ≥2-word quoted string (`QUOTED_SPAN`) — never checked against `paper_text`;
2. one word from a 30-item vocabulary that includes `structures`, `substituents`, `precursor`,
   `prepared from`, `sentence`, `see/as for/per the … above`, and a bare `Table 1`;
3. **two label-like tokens** — which the record already carries in `before` and `after`.

Measured end to end on a balanced, uncorroborated ordered mapping (`order_counts: [4,4]`,
no `ambiguous`):

| `order_corroboration` | rule-8c findings |
|---|---|
| "There was nothing in the paper to check the order against." (the contract's ideal) | 1 WARN |
| "Checked and it is fine." / "I verified the mapping carefully." | 1 WARN |
| "The drawn structures agree with the printed order." | **0** |
| "Confirmed against the Experimental section." | **0** |
| "The substituents are printed beside each compound." | **0** |
| "As for the pair above, the order follows." | **0** |
| "Each product was prepared from the corresponding precursor." | **0** |
| "Table 1." | **0** |
| "The order follows from 'the two compounds named'." | **0** |
| "'the pyrrolidine 41 and the piperidine 42' fixes the order." (fabricated quotation) | **0** |
| "6a then 10a." (the pair's own two labels) | **0** |

Nine sentences, none naming a place a second reader can go and look, all clean. Path 3 is the worst:
it is satisfiable **mechanically on every ordered pair, from data already in the record**, with the
PDF closed. And the gradient runs the wrong way — candour costs a warning, plausible text costs
nothing.

**What the corpus says, and why it is not reassurance.** On the run's 472 ordered pairs the texts are
substantive: 61.9% quote a span *and* name a source, 30.7% name a source, 5.9% quote a span, 6 pairs
(1.3%) clear on labels alone, 1 is not checkable, 0 are empty. So the v9.3 "required, not advised"
change did land. But the 3,000-paper stage is run by **paid external extractors**
(`v9_external_extractors_not_us`), and internal-extractor behaviour is not evidence about them —
that is the standing constraint in CLAUDE.md. The predicate must be hard to satisfy with text, not
merely unsatisfied-by-text-so-far.

**Suggested fix, in priority order.** (a) Require the quoted span inside `order_corroboration` to be
findable in `paper_text` when one is present — the same containment test rule 5 already applies
elsewhere; it costs the 320 quote-bearing corpus pairs nothing if their quotes are real. (b) Drop
path 3, or require the labels to be accompanied by a located source. (c) Resolve C1-I so the honest
record is finding-free, since otherwise the incentive survives the fix.

### C2-C / C2-D (Major). The outcome level is unverified, in content and in sign
`check_my_submission` verifies the three input-level quotes, constraint quotes,
`intent_pair_link_quote` and a `verbatim_prose` `change_quote`. **It verifies nothing inside
`outcomes`.** `direction_quote` is the new and only evidence for
`observed_direction_basis: author_qualitative`, so the new rule opens a new fabrication surface on
the axis the audit measured as the weakest (direction, 15 wrong of 190).

- C2-C: an outright fabricated `direction_quote` ("compound 10a proved markedly more potent than 6a
  in every assay") → clean.
- C2-D: `classify_hedge` asks only whether the quote *is* a comparison, never which way it points:
  `observed_direction: increase` with `direction_quote: "compound 14 was much less potent than 13"`
  → clean.

**Suggested fix:** containment-check `direction_quote` against `paper_text` (cheap, structural), and
warn when a comparative's polarity opposes the recorded sign.

### C2-B (Major). A transcription's numbers are never placed in its table
`identity_policy.check_values_before_provenance` places `value_before` in the parent's own row at the
column where `value_after` sits exactly, and returns `confirmed | mismatch | unverifiable`.
`check_my_submission.py` never imports `identity_policy`. So wholly invented numbers
(`999.99 → 0.01`), or a neighbouring row's numbers, pass as long as they agree with the recorded
direction. Reconstruction truncates — in the carrier packet `69.30` is in the rendered table and
`7.72` is not — so this can only be a warning, and it would still have caught `999.99 → 0.01`.

### C2-E (Minor). Page furniture is a valid input-level quote
Rule 5 is containment and nothing else, and input-level quotes carry no content test. A contiguous
span of publisher furniture — `"† Electronic supplementary information (ESI) available. See DOI:
https://doi.org/"` — passes as the sole evidence for a stated objective: 0 errors, 0 warnings. This
is the measured 2.6%-of-spans class, now shown to be unflagged on the level that becomes model input.

### C2-H (Minor, expected). Bare numbers under a wrong unit
When the two cells carry their own units the 1000x class is caught (`mixed_units_not_normalised`).
With bare numbers it is invisible: relabelling the carrier's `μM` column as `nM` draws nothing,
although the cited table's header reads `IC50 (μM)`. Same mitigation as C2-B.

### C2-G (Enhancement). Null edit by label
`before == after` is accepted as a pair. `identity_policy.demonstrated_null_edit` is the audit's
confirmed test (doc_8136/e5/p0, /e5/p3, /e7/p0, doc_47097/e1/p1) but needs SMILES, which a
submission does not carry. The label-level subset is free and would reject **0 of the run's 3,461
pairs** — so it catches nothing today and would not have caught the four audited cases. Insurance for
the external run, not a live defect. Ranked last deliberately.

### Not detectable, and correctly so
Outcome attributed to the wrong parent, and episode-wide attribution error. Measured:
**0 of the 11 audited `attribution: incorrect` pairs raise any finding at all.** This is a known
limit, not a defect — but it is the limit that makes C2-B worth implementing, since a misattributed
outcome usually has numbers that do not place in the cited row.

---

## 4. What this round proved SAFE

Green tests, not absence of evidence.

- **Workstream B's widened `classify_hedge` landed.** All nine comparatives from the brief and the
  module's own list — "slightly more potent than", "improved potency relative to", "less potent",
  "much stronger fluorescence than", "led to a reduction in cardioprotective potency", "causes
  attenuation of antiischemic potency", "devoid of", "diminished potency relative to", "in the same
  range as" — classify as `comparative`, and "retaining good activity" still classifies as
  `goal_interpretation`. The 21-of-27 false-error problem is gone.
- **Uncertainty and range notation.** `22 +/- 3`, `22 ± 3`, `5-10`, `~5`, `140.0 (98.9-198)`, bare
  `5/5 → 4/4`, and `>20 → >20` recorded `not_determined` all pass clean.
- **Units a chemist actually writes.** `nM`, `μM`, `% at 10 μM`, `mg/kg`, `h·ng/mL`,
  `× 10−6 cm s−1`, `kcal/mol`, `nmol/min/mg protein`, `mL/min/kg`, `°C`, `s−1`, `log units`,
  `% F`, `μM·h`, `counts/min`, `pH units` — none mistaken for prose or for a damaged unit.
- **Glyph folding is glyph-deep only.** The U+FB01 ligature folds to `fi`; U+2212, en/em dashes,
  curly quotes, the prime and the tilde operator fold; the two micro spellings (U+00B5, U+03BC) fold
  together under NFKC; the micro sign, Greek letters and the degree sign are deliberately **not**
  transliterated, with `_translit_hint` naming them. A quote typed either way is found.
- **`stereo_class: unverifiable` reaches the scorer.** The new enum value is in both
  `check_my_submission.STEREO_CLASS` and `score_all.STEREO_ANNOTATIONS` — the two-places defect its
  own comment warns about did not happen.
- **Rule 1's hard error has no measured false positives.** Across all reasoning levels of the 120
  submissions, `check_rationale` raises **0** install-phrasing ERRORs. Its warnings fire 9 times
  (7 install-phrasing, 2 chemical-noun density).
- **The tightened direction rules do not misfire on audited-correct records.** Of 171 audited
  `numeric_direction: ok` pairs, exactly **3** raise a direction-class error, and all three are the
  declared v9.3.1 semantic changes, not bugs: `<0.5 → <0.5` and `>20 → >20` recorded `unchanged`
  (`both_values_censored_same_bound`, the value `not_determined` did not exist when they were
  written), and doc_52902/e2/p0's Hsp90 ITC Kd `0.083 → 12` recorded `decrease`, where the record
  gives the direction of the **affinity** and rule 9c now asks for the direction of the **number**.
  On that last one the checker is right and the audit label is stale.

**Also measured, for calibration:** the same rules catch **6 of 15** adjudicated direction faults
through a direction-class error. Four more raise only a units or endpoint error, which an extractor
can clear without touching the direction, so "10 of 15 caught" would overstate it.

---

## 5. Expected incompatibility — kept separate from regressions

A pre-v9.3.1 record cannot carry a field that did not exist when it was written. These failures are
**not** regressions. Pinned in `test_expected_incompatibility_bucket_on_the_120_submission_run` so
the bucket cannot drift silently. 120 submissions, 2,338 errors in total:

| count | finding | bucket |
|---:|---|---|
| 944 | `change_quote_kind is required` | **new field** — expected, confirms the brief's figure |
| 567 | `unit_suspect_without_correction` | **new field** (`units_verbatim`) — expected; covered by `V93_COHORT_EXEMPTION` |
| 398 | `units_field_carries_prose` | **new field** — expected; same exemption |
| 94 | `units_field_is_damaged` | **new field** — expected; same exemption |
| 60 | `both_values_censored_same_bound` | **new enum value** (`not_determined`) — expected |
| 238 | `endpoint_names_no_measured_quantity` | **real defect by ruling** — `endpoint` has always existed |
| 21 | `goal_interpretation_as_direction` | **real defect** |
| 7 | `direction_contradicts_values` | **real defect** |
| 9 | `mixed_units_not_normalised` (5) + inline mismatch (4) | **real defect** — the latent 1000x class |

**2,063 of 2,338 (88.2%) are new-field or new-enum incompatibility; 275 are real defects.**
Separately: the 124 "range or plural" errors reported in a first pass were an artifact of my own
harness failing to resolve `dup__`-prefixed task files — i.e. of running **without a packet**. They
are not a corpus regression, but they are C1-G, and an extractor drafting without the packet sees
exactly them.

---

## 6. Recommended order of work

1. **C2-A** — require a transcription's rows and numbers to place in the named reconstructed table
   (warnings). Closes the reopened rule-5 hatch and, with it, C2-B and most of C2-H.
2. **C2-F** — containment-check the quoted span inside `order_corroboration`; drop or qualify the
   two-label path; fix C1-I in the same change so candour is finding-free.
3. **C1-B + C1-A** — one change: accept U+2212 wherever `parse_value` accepts `-`, mantissa and
   exponent alike. Both are character-class defects of the kind v9.3.1 already fixed twice (F-R20,
   F-R21) on the quote side and not yet on the value side.
4. **C1-C, C1-D, C1-E** — the three remaining cases where a correct numerical record hard-errors.
5. **C1-G, C1-H** — the two shapes with no recordable form.
6. **C2-C / C2-D** — containment-check `direction_quote`, warn on opposed polarity.
7. **C2-G** — one line, free, no current effect.

Items 1–3 are the ones I would not send 3,000 paid papers without.
