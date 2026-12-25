# Production decision analysis — which process to freeze for external confirmation

Date: 2026-12-20. Status: items 1, 2, 4, 5 complete; item 3 pending the arm B audit,
the mixed calibration and the identity verification.

Arms, with the executor held explicit because it is the main confound:

| Arm | Process | Executor | Papers |
|---|---|---|---|
| H93  | v9.3   | internal (Claude) | v9.3's own fresh-50 |
| B    | v9.3   | external, gpt-6.1-terra high | the 50 fresh papers |
| A    | v9.3.1 | external, gpt-6.1-terra high | the same 50 |
| C    | v9.3.1 | internal (Claude) | 15 of the same 50, selected for sparsity |

A-vs-B is the only clean comparison: same executor, same papers, version differs.
Anything of the form internal-vs-external confounds model with budget and orchestration
and cannot separate them.

## 1. What the three sets of extractors actually received

| | v9.3 (B) | v9.3.1 (A) |
|---|---:|---:|
| `RULES.md` | 6,696 words / 723 lines | 13,293 words / 1,301 lines |
| Other extractor-facing docs | 1,341 words | 31,896 words |
| **Total before the first paper** | **8,037** | **45,189 (5.6x)** |
| Worked example folder | none | `example/WALKTHROUGH.md` |
| Checker | `check_my_submission.py` only | + `outcome_semantics.py` value validation |

Contract sections present in v9.3.1 and absent from v9.3 — nine, of which **eight are
`9c-*` numeric-notation sub-rules**:

- 9c-quater (tolerance, hedges, `not_determined`), 9c-quinquies (both values censored),
  9c-sexies (one endpoint per row), 9c-septies (non-scalar notations),
  9c-octies (ligatures), 9c-nonies (text fields hold text),
  9c-decies (how a number is printed), 9c-undecies (fold change is a measurement)
- 6b (stereochemistry you cannot settle)

Present in v9.3 only: Appendix B (its own changelog).

**Reading.** v9.3.1's contract expansion is almost entirely instruction on how to print
numbers so that a new parser will accept them. None of the nine additions concerns
reasoning, pair selection, or scientific judgement. The scientific task is unchanged;
the transcription burden is not.

Orchestration differed too, and not by design: arm A needed operator intervention on at
least 9 of 50 papers and several session restarts; arm B needed none and no restarts.

## 2. Is the internal reasoning advantage real, or a classification difference?

Measured on the 15-paper paired control, restricted to the **246 pairs both arms
recorded**, which is the only comparison immune to denominator effects:

| | External (A) | Internal (C) |
|---|---:|---:|
| Shared pairs carrying a hypothesis | 44 | 73 (+29) |
| both | 39 | |
| neither | 168 | |
| internal-only | 34 | |
| external-only | 5 | |

Grounding, checked against `paper_text` with typeset hyphenation closed:

| Arm | Hypothesis quotes | Verbatim in the paper |
|---|---:|---|
| Internal | 36 | 33 exact + 3 fuzzy > 0.9 = 100% |
| External | 23 | 23 exact = 100% |

**Answer: the recovered reasoning is real text from the paper, not invention.** Neither
arm fabricates. On pairs both arms selected, the internal arm found author-stated
reasoning that the external arm left empty, 34 times against 5 the other way.

**What this does NOT establish.** Quote-grounding rules out fabrication; it does not
establish that the quote motivates *that* pair rather than its series. Mis-slotting is
the dominant external defect AUD-A found, and the internal arm could have the mirror
fault — attaching a series-level aim to a specific edit. Only the applicability axis
settles it, and that is what the running audits measure. Until then the honest claim is
"recovered grounded reasoning of unverified applicability".

A correction carried forward: the internal arm's apparent rate advantage (30.1% against
17.0%) is mostly selection. Those 15 papers were chosen for sparsity; cohort-wide the
external v9.3.1 rate is 29.6%. The internal arm restored sparse papers to roughly the
cohort average and is not demonstrated to beat external execution cohort-wide.

## 3. Additional scientifically valid examples, v9.3 against v9.3.1

Pending. Structural position, independently verified:

| | A (v9.3.1) | B (v9.3) |
|---|---:|---:|
| Unique directed pairs | 1,147 | 1,597 |
| Shared | 915 | 915 |
| Version-exclusive | 232 | 682 |
| Hypotheses on the 915 shared | 311 | 329 |
| Unique pairs with hypothesis AND outcome | 338 | 401 |
| Pair rows without outcomes | 27 | 240 |
| Missing `hypothesis_role` | 0/91 | 98/119 |
| Pooled directed Jaccard (10 duplicates) | 0.565 | 0.813 |
| Cumulative worker time | ~601-748 min | 304 min |
| Operator interventions | >= 9 papers | 0 |

The decision turns on what the 682 v9.3-exclusive pairs are. If they are largely valid
comparisons, v9.3 dominates on absolute usable yield. If they are largely enumeration,
v9.3.1's smaller set may be no worse. BAUD-X/Y and EXCL are measuring exactly this.

## 4. Decision table for every v9.3.1 intervention

Evidence codes: [A/B] the paired external comparison; [C] the internal control;
[AUD] the v9.3.1 audit; [IC] internal extractor reports; [V] direct verification here.

| # | Intervention | Decision | Evidence |
|---|---|---|---|
| 1 | `outcome_semantics.py` value validation in the extractor's checker | **Move downstream** | New in v9.3.1, no v9.3 predecessor [V]. Produced 226 errors and 10 unresolved submissions against v9.3's 0 [A/B]. Nothing writes parsed values back, so validation can run after extraction without re-extraction [V]. |
| 2 | Contract sub-rules 9c-quater … 9c-undecies (8 sections) | **Move downstream** | They exist to pre-satisfy the parser in row 1. Doubling the contract co-occurs with -30% pairs and 2x worker time [A/B]. A normaliser enforces notation without spending extractor budget. |
| 3 | Thousands-separator / censor / interval parsing | **Retain, fixed** | Three independent readers hit the same silent 1000x error [AUD][IC]. Patched for comma and space grouping; shipped bundle still stale (`8d0cef25fd99` vs `ae0f8a9f3d2c`) [V]. |
| 4 | `hypothesis_role` mandatory | **Retain** | 0/91 missing against v9.3's 98/119 [V]. The one v9.3.1 completeness gain that is unambiguous and cheap. |
| 5 | Outcome completeness (pairs must carry outcomes) | **Retain** | 27 zero-outcome rows against 240 [V]. Pending EXCL's read of whether v9.3's 240 are real comparisons or incomplete records. |
| 6 | `not_determined` for `observed_direction` | **Retain** | Removes the forced-direction failure the audits found in both arms (disjoint SDs called unchanged) [AUD]. |
| 7 | `change_quote_kind` | **Retain, reword** | Reads as "where the numbers came from" rather than "where the change is established"; produced 58 errors on one internal paper before reclassification cleared 51 [IC]. The single instruction change the evidence supports. |
| 8 | Packet repair + page rendering | **Retain, fix** | Raises usable tables 68 -> 125 [V]. But the loss detector misses real losses: doc_77115 flagged `lost_tables: []` with Tables 1-2 absent; doc_74365 lost half of Table 1 with no render directive [AUD][IC]. |
| 9 | 32k words of supplementary guidance | **Revert** | 5.6x the reading before the first paper [V]; co-occurs with -30% pairs and 2x worker time [A/B]. No evidence any of it improved a scientific axis. |
| 10 | Worked example folder | **Retain** | Cheap, and v9.3 shipped none. No evidence of harm. |
| 11 | Parent-selection rewrite | **Suspended** | Rule 4e predates v9.3.1 and the causal claim was never verified [V]. doc_45483 scores 0.204 in A and 1.000 in B on the same paper, so selection instability is arm-specific, not rule-specific. |
| 12 | `pair_uid` carrying extractor identity | **Revert** | Blinding cannot be claimed from packets as shipped [AUD]. Already hashed in the two new samples [V]. |

## 5. Would a reasoning-first sequence help? (assessment only, not implemented)

The case for it. The failure is concentrated and consistent: 26-29 records per 120 carry
no reasoning at all, 47 carry series-level aims against a specific edit, and AUD-A names
the mechanism as mis-slotting — the explaining sentence sits in `change_quote` while a
whole-study aim occupies the objective field. That is what you get when reasoning is
filled in last, from whatever the transcription pass left behind. Both external arms
show it, so it is not version-specific.

The case against. Two risks, both real. Pair coverage could fall: pairs are currently
found by sweeping tables, and a reasoning-first sweep may only find pairs the prose
discusses, which is a subset. And reproducibility could fall: v9.3's 0.813 Jaccard comes
from a mechanical, table-driven sweep that two readers replicate; reasoning-first
sequencing makes selection depend on interpretation, which is where A lost its
reproducibility (0.565, doc_45483 at 0.204).

Cheapest discriminating test, if you want one later: keep v9.3's extraction order and
add a single reasoning pass *after* pairs are fixed, on 10-15 papers, measuring
hypothesis coverage on an unchanged pair set. That isolates the sequencing question from
the coverage question. Not run, not recommended yet.

## Provisional recommendation

Consistent with the stated preference, and subject to item 3:

**v9.3 as the externally executable extraction baseline**, plus interventions 3, 4, 5, 6,
7, 8, 10 and 12 from the table, with 1, 2 and 9 moved downstream or reverted.

It is the better-evidenced arm on every axis measured so far: 39% more unique pairs, more
hypotheses on the shared set, more pairs carrying both hypothesis and outcome,
substantially better reproducibility, half the worker time, and zero operator
interventions — under the same executor, on the same papers. v9.3.1's defensible gains
are schema completeness (`hypothesis_role`, outcome completeness, `not_determined`) and
packet repair, none of which require its contract expansion or its extractor-side value
validation.

The claim this analysis cannot yet support is precision: arm B has not been audited, so
"more pairs" is not yet "more valid pairs". That is item 3 and it is running.
