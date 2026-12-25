# SARsmith preflight — panel evidence

Bullet 2 of REPORTING.md. Every number below carries its denominator, and the five
kinds of absence are kept apart: **null** (present and empty), **zero** (a trial
happened and counted 0), **invalid** (present and unusable), **skipped**
(deliberately not attempted), **unobserved** (never attempted — a rate is `None`,
never `0.0`).

## Gates

| gate | result |
| --- | --- |
| Token budgets | **FAIL** — FAIL: 51 supervised targets exceed their budget |
| Cross-split leakage | PASS — PASS: no non-scaffold axis overlaps across splits |
| Held-out reference in a rendered input | PASS — PASS: no held-out reference, paper_id or doc identifier appears in any rendered input |
| Exclusion ledger closes | PASS — PASS |

## The failing gate, in detail

51 supervised targets exceed their contracted budget, over **19 distinct rows**
(0.486% of the population), concentrated in 3 papers: `doc_104678`, `doc_104959`, `doc_125277`.

> one row can exceed more than one task budget -- M1 and M3-M both emit the product, so a long product counts twice. Quoting only the overflow count overstates how many rows need attention; quoting only the row count understates the attempt cost

| task | budget | n | p50 | p99 | max | over budget |
| --- | --- | --- | --- | --- | --- | --- |
| M1 | 192 | 3911 | 44 | 142 | 526 | 19 |
| M2 | 384 | 3911 | 120 | 247 | 606 | 13 |
| M3-R | 256 | 3911 | 73 | 171 | 199 | 0 |
| M3-M | 192 | 3911 | 44 | 142 | 526 | 19 |

The full actionable list ships as `token_lengths.per_task.<task>.over_budget_records` with `pair_uid`, `paper_id` and token count — not a
capped sample. **No fix is proposed here:** truncating, dropping or
re-rendering are contract decisions, and the records are preserved as they are.

## Population and exclusion ledger

| step | from | removed | remaining |
| --- | --- | --- | --- |
| matched_core_train_v1 | 4026 | 0 | 4026 |
| product_disconnected | 4026 | 115 | 3911 |
| parent_disconnected | 3911 | 0 | 3911 |
| out_of_scope_peptide | 3911 | 22 | 3889 |
| reserved_cross_split_molecule_overlap | 3889 | 2 | 3887 |

Final: **3887 rows**, 432 papers, 491 episodes, 491 plans, 3705 distinct products.

Parent-disconnected rows are **flagged and kept**, not removed: `accept_generated`
is a generation-side rule and the parent is an input the model is handed.

## Monitor split — supplied, not measured

Status: `supplied_and_reconciled`. Supplied fit 3647 + monitor 240 = 3887, which matches this panel.

**Verified:** the supplied counts sum to the panel this module built, AND the monitor SELECTION was reproduced here by running the order's own prepare_e1.py against this panel -- rows, papers and episodes matched and the 24 monitor paper ids were identical. Molecule isolation was then measured at panel scope and, separately, at manifest scope

**NOT verified:** that the monitor is isolated from papers OUTSIDE the fit panel: 15 monitor molecules are shared with papers that have no fit rows, which are not leaks but are also not covered by the isolation claim

## Cross-split leakage

| axis | overlapping | denominator | |
| --- | --- | --- | --- |
| molecule_any_role | 0 | 121609 |  |
| parent | 0 | 34749 |  |
| parent_scaffold | 346 | 14985 | expected |
| product | 0 | 110046 |  |
| product_scaffold | 553 | 39044 | expected |
| rendered_prompt_XG | 0 | 45384 |  |

> scaffold overlap is EXPECTED and excluded from violations: the split groups by paper, so two papers may legitimately share a Murcko scaffold

## Held-out reference in a rendered input

112 prompts rendered over 16 queries, 693 reference comparisons, **0 leaks**.

**Coverage:** the verdict covers ONLY the tasks under tasks_actually_rendered. A task listed in tasks_NOT_rendered was never scanned, so this result says nothing about it -- 7 of 10 tasks rendered

- `M3-M` — FieldMissing: M3-M requires hypothesis as INPUT and the record has none
- `P-MH` — FieldMissing: P-MH requires hypothesis as INPUT and the record has none
- `P-MS` — FieldMissing: P-MS requires strategy as INPUT and the record has none

> a scan with nothing to scan reports OK, so the number of prompts rendered and references compared is part of the result, not context

