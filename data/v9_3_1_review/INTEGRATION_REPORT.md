# v9.3.1 END-TO-END INTEGRATION REPORT

**Workstream**: interface verification across the eight parallel v9.3.1 workstreams.
**Date**: 2026-12-20. **Branch**: `rlhf-system`. **Env**: `quris`, CPU only.
**Artifacts owned by this workstream**:
`experiments/covalentformer/v9_3_1/integration_smoke.py`,
`tests/test_v9_3_1_integration.py`,
`data/v9_3_1_review/INTEGRATION_REPORT.md`,
`data/v9_3_1_review/INTEGRATION_SMOKE.json` (machine-readable run record).

**Nothing was extracted, nothing was dispatched.** The 25 fresh holdout papers in
`COHORT_FRESH_25.json` were not read; the file was not opened at all, since the chain could be
driven entirely on the v9.2/v9.3 development artifacts and a synthetic fixture. No GPU, no agents,
no external cost. `experiments/covalentformer/v9_3/` is byte-identical (pinned by
`test_frozen_v9_3_is_not_touched_by_this_workstream`); `outcome_semantics.py`,
`check_my_submission.py`, `CONTRACT.md` and `tests/test_v9_3_1_outcomes.py` were read and imported,
never written.

---

## 1. Headline

**7 of 8 boundaries reached and asserted clean. 1 boundary FAILS, with one Critical defect.
13 of 13 mutation proofs fire.**

| | result |
|---|---|
| Boundaries verified | 8 |
| Boundaries PASS | B1, B2, B3, B4, B5, B7, B8 |
| Boundaries FAIL | **B6 (export integrity)** |
| Assertions proved by mutation | **13 / 13** |
| Findings | 1 Critical, 3 Major, 2 Minor, 1 Enhancement |
| This workstream's suite | `29 passed, 4 xfailed, 0 failed`, stable across every sweep |
| Full suite | `620 passed, 42 xfailed, 0 failed` at 01:33; see the churn note below |

`tests/test_baseline_integration.py` is excluded as instructed: it has a **pre-existing, unrelated
collection error** — `ModuleNotFoundError: No module named
'src.models.predictors.baseline_property_predictor'` — which predates this patch and has nothing to
do with v9.3.1.

**The repository is moving while this was measured, and the full-suite number moves with it.**
The clean `620 passed, 42 xfailed, 0 failed` sweep was taken at 01:33. By 01:40 another workstream
was mid-edit in `export_review_package.py` (+137 lines) and `integrity.py` (+38), neither of which
is owned here, and the full suite went to 3-4 failures, every one of them in
`tests/test_v9_3_1_export_values.py` (`test_the_export_is_otherwise_byte_for_byte_what_it_was`,
`test_mutation_a_single_rewritten_cell_is_caught`). Those are that workstream's in-flight state, not
an integration defect and not caused by this file: the failures appear **with
`tests/test_v9_3_1_integration.py` excluded** as well, and there were in fact *fewer* of them with
it included (3 vs 4), the two sweeps differing only because the file changed between them.
**This workstream's own suite was `29 passed, 4 xfailed` in every sweep, before and after that
edit.** Note also that the live edit does **not** add the nine pair fields (grep count 0 in the
edited file), so finding C-1 below stands against the current working tree.

**On the expected wsB failure.** The brief predicted 1 failure in wsB's in-flight
`tests/test_v9_3_1_outcomes.py`. That file is green now and was green at this workstream's baseline
(`476 passed` at start of work). What *was* seen during the run is churn from other live
workstreams, and it is worth recording so nobody mistakes it for an integration defect:
`tests/test_v9_3_1_numerical_review.py` (new, untracked, not owned here) failed 2 tests in one
sweep and passed 20/20 minutes later; `tests/test_v9_3_1_confirmation.py::test_gate_fails_closed_
when_packets_are_absent` failed **in isolation** for a period because its precondition artifact
`data/v9_3_1_confirm/REPLAY_TRIAGE.json` did not yet exist, then passed once it appeared. Neither is
caused by this workstream: both were reproduced with `tests/test_v9_3_1_integration.py` excluded,
and the final sweep with it included is clean.

---

## 2. Boundaries verified

Each boundary asserts the same four things: **the input is reachable and non-empty; the output
cardinality is what the input implies; nothing is silently dropped; a field present upstream is
present downstream.**

| | boundary | measured | status |
|---|---|---|---|
| **B1** | `packet_repair.py` → packets → `page_render.py` | 100 raw → 100 repaired packets (bijection on `doc_id`); 382 tables inventoried, 263 with a body (68.9%); every repaired packet keeps `doc_id`, `paper_text`, `compound_labels`, `tables` and its `repair` provenance block | PASS |
| **B2** | `CONTRACT.md` Appendix A ↔ `check_my_submission.ENUMS` | 19 enumerated fields, 71 values, agreeing **in both directions, field by field**; `EPISODE_ENUMS` (5) and `PAIR_ENUMS` (8) name only defined fields; all 13 fields added by this patch named by the contract and by the checker's enforcement surface | PASS |
| **B3** | 120 run readings → 100-paper primary cohort | 120 readings = 100 papers + 20 duplicate readings, 120 `.meta.json` sidecars accounted separately, 0 retired; 725 episodes / 3,461 pairs / 5,822 outcomes; cohort 100 papers / 625 episodes / 3,021 pairs / 5,081 outcomes; every collected record **byte-identical** to the run reading it came from | PASS |
| **B4** | `answer_key()` / `smiles_for()` | key covers 100/100 cohort papers; 2,969/3,021 pairs resolve both endpoints (98.3%); **1 case-collision group (`doc_16893` `7l`/`7L`) kept distinct** | PASS |
| **B5** | `identity_policy.py` / `correction_layer.py` | reason classes disjoint (5 demonstrated / 5 presumptive / 2 advisory); every demonstrated fault still removes, every presumptive flag goes to `review_queue`; recorded sweep reached **100/100 cohort papers with 0 unjoined**, tier counts (11 strong / 75 clean / 14 review) sum to papers swept | PASS |
| **B6** | `export_review_package.py` / `integrity.py` | 3,021 CSV rows = 3,021 pairs in source records; 96 declared columns all present in the header; 290,016 cells re-derived and compared, **0 disagreements**; reproduces the committed `v9_2_all_pairs.csv` row for row; 5/5 new **outcome** fields have columns — but **9 pair-level contract fields have none** | **FAIL** |
| **B7** | `score_all.py` / `v9_3/audit_normalise.py` | flags read from the submissions and flags rebuilt from the export agree on **3,021/3,021 pairs across 8 fields**; the 200-pair audit joins **200/200** exported pairs; the frozen normaliser reduced **2,000 audit verdicts with 0 unknown shapes** | PASS |
| **B8** | `joint_eligibility()` | positive control eligible; **6 negative controls** (identity absent / empty / stereo-only, consistency absent, leakage absent with reasoning, coherence absent with reasoning) all ineligible; an unjoined outcome block reads `outcome_scored: False`, never clean; declared `ABSENCE_POLICY` covers all 6 axes the function implements; cohort tally 2,482 eligible / 368 all-suspect / 171 outcomes-absent of 3,021 | PASS |

### Case-sensitive molecular identifiers — verified, not assumed
`doc_16893` prints `7l` and `7L` as **different compounds**:

```
7L  NS(=O)(=O)c1cc(S(N)(=O)=O)c(NC(=O)CN(CCN(CC(=O)O)c2ccccc2O)c2ccccc2O)cc1Cl
7l  NS(=O)(=O)c1ccc(NC(=O)CN(CCN(CC(=O)O)c2ccccc2O)c2ccccc2O)c(Br)c1
```

One bears Cl, the other Br, on different ring positions. `smiles_for` resolves them to distinct
structures; the fallback case-fold fires only for labels that collide with nothing. Proved by
mutation `fold_answer_key_case`.

---

## 3. Assertions PROVED by mutation — 13 / 13

An assertion nobody has watched fail is decoration. Each mutation breaks exactly one boundary and
must make its assertion raise.

| mutation | boundary | breaks | fired |
|---|---|---|---|
| `drop_repaired_packet` | B1 | the repair loses 1 paper of 100 | ✔ cardinality 99 ≠ 100 |
| `strip_packet_tables` | B1 | one repaired packet ships no tables | ✔ declares `n_tables=N`, inventories 0 |
| `drop_contract_enum_value` | B2 | `stereo_class` loses `unverifiable` in the contract only | ✔ 1 field disagrees |
| `drop_contract_enum_field` | B2 | `change_quote_kind` leaves Appendix A | ✔ different fields |
| `empty_cohort_dir` | B3 | the exporter reaches no submission | ✔ `IntegrityError`, empty glob |
| `half_cohort` | B3 | 50 of 100 papers collected | ✔ cardinality 50 ≠ 100 |
| `fold_answer_key_case` | B4 | `7l`/`7L` joined case-insensitively | ✔ collision group merged |
| `reprefix_correction_keys` | B5 | the sweep spells ids `doc_doc_36854` | ✔ joined 0/100 |
| `drop_a_csv_column` | B6 | `units_verbatim` loses its column | ✔ 1 upstream field has no home |
| `empty_cohort_glob` | B7 | the flag sweep reaches 0 submissions | ✔ 0 records |
| `drop_a_flag_row` | B7 | 1 pair lost on the export hop | ✔ joined 3,020/3,021 |
| `break_audit_uid` | B7 | the audit spells uids the export cannot supply | ✔ joined 0/200 |
| `absence_passes` | B8 | no identity verdict scores as strictly eligible | ✔ absent scored as pass |

**Two mutations were SILENT on the first attempt, and both exposed a real weakness.** They are
recorded because a mutation that does not fire is itself the finding:

* `strip_packet_tables` was absorbed: a **corpus-level** `tables_inventoried > 0` check cannot see
  ONE packet losing everything, because the other 99 supply 381 tables. The assertion is now made
  **per packet**, against what that packet's own `n_tables` declares. This is the same shape as the
  defects this patch exists to fix — an aggregate that stays plausible while a record is destroyed —
  and the same shape appears in the production reports' aggregate counters (see m-1).
* `drop_contract_enum_value` was silent because a first-occurrence string replace hit the
  contract's **prose**, which restates the `stereo_class` vocabulary, and never touched Appendix A.
  A mutation that does not reach the thing under test proves nothing. It is now confined to the
  `ENUMS:BEGIN/END` span and raises if it changed nothing.

### Two bugs in this workstream's own first draft, recorded as evidence

Both are instances of the failure classes being hunted, which is why they are not quietly deleted:

1. **B3 keyed submissions by basename and returned 102 for 120 files.** A paper read twice appears
   in two workspaces under the same filename, so the dict merged them — precisely the collision
   `collect_run_cohort.py` warns about ("a dict keyed (ws, pid) silently drops one of the two and
   misroutes the survivor"). Fixed by keying on `(workspace, name)`; pinned by
   `test_b3_readings_are_keyed_by_workspace_not_by_basename`.
2. **B8's positive control was built from guessed verdict shapes and failed.** Had the shapes been
   wrong in the *permissive* direction instead, all six negative controls would have passed
   **vacuously** and the boundary would have reported clean while asserting nothing. The shapes are
   now read from `score_all`'s own accessors and asserted before use.

---

## 4. Findings

### CRITICAL

**C-1. Nine pair-level contract fields have no exporter home; the export stage stops on the first
conformant submission.**

`CONTRACT.md` rule 4b requires, on the **pair**, when `change_quote_kind` is `table_transcription`:
`change_quote_kind`, `row_before`, `row_after`, `column`, `units`, `reported_before`,
`reported_after`. Rule 8c adds `order_reversed`; rule 9e adds `stereo_class` (and
`check_my_submission.PAIR_ENUMS` lists both). `check_my_submission.py` enforces every one of them,
reading them from the pair (`p.get('column')`, `p.get('units')`, `p.get(key)` for each row
identifier). **None of the nine appears in `export_review_package.PAIR_FIELD_SOURCES`, and eight of
the nine have no column in `PAIR_COLS`.**

Measured, on a synthetic submission that obeys the contract:

```
IntegrityError: pair schema at doc_999999/e0/p0: 9 populated field(s) have no column and would be
dropped silently by DictWriter(extrasaction='ignore')
  dropped = ['change_quote_kind', 'column', 'order_reversed', 'reported_after',
             'reported_before', 'row_after', 'row_before', 'stereo_class', 'units']
```

* **Impact**: the exporter **raises and stops**. A rule-4b table transcription — the evidence shape
  the contract adds precisely because the rule-2/rule-9 conflict was structural in 7 of 24 audited
  records — cannot traverse the chain end to end. This blocks the 3,000-paper external stage, where
  table transcriptions are expected to be common.
* **Why nobody saw it**: measured on the 120-submission validation run, **0 of 3,461 pairs and 0 of
  5,822 outcomes populate any of the 13 fields this patch added**. The real corpus predates them
  entirely, so today's export is clean and would break on the first conformant record. A synthetic
  fixture is the only way to reach this boundary before the external extractors do.
* **What is RIGHT about it**: `integrity.require_fields_exported` raises instead of letting
  `DictWriter(extrasaction='ignore')` eat them. Absent does not become a pass; the run stops. This
  is the correct behaviour and the direct, working guard on the defect that destroyed five outcome
  fields before. **The five new OUTCOME fields all have columns and survive** — verified.
* **Trap in the fix**: `units` is not simply missing. `'units'` already **is** a column, the
  outcome's. Adding a pair-level `units` to the row builder under that name would be silently
  overwritten, because `r.update(outcomes_flat(...))` runs after the row dict is built. The fix
  needs a distinct column name (`pair_units`, `pair_column`), not the bare field name.
* **Pinned by**: `test_b6_new_pair_fields_reach_a_csv_column` (`xfail(strict=True)` — it goes red
  the day the defect is fixed, forcing the test to be updated) and
  `test_b6_exporter_refuses_rather_than_dropping_in_silence` (green: the refusal is loud).

### MAJOR

**M-1. A zero-record outcome sweep does not raise; `joint_strict` is still reported.**
`score_all.load_cohort_rows` guards the outcome join with `if O:`, so a `cohort_glob` that matches
**nothing** skips the join check entirely. Measured against `data/v9_final_validation` with a glob
pointing at a directory that does not exist:

```
NO RAISE.  rows=100   outcome_source='cohort:data/NOTHING_HERE/*__a.json'   outcome_join=None
outcome_scored True on 0/100 rows      joint_strict_outcome_usable True on 0 rows
joint_strict True on 49 rows
```

The run **names a source it never reached** and prints `joint_strict` as 49/100 — a headline figure
produced from an input the stage could not read. Partly mitigated: the *enforced* tier
(`joint_strict_outcome_usable`) collapses to 0, which is conspicuous, and
`joint_eligibility`'s own absence handling is correct throughout (B8 passes). But the brief's rule
is explicit — **a sweep that reaches 0 records must RAISE**. Fix: when `cohort_glob` or
`outcome_csv` was given, require the join unconditionally; `if O:` should be
`if O or cohort_glob or outcome_csv:`.
Pinned by `test_zero_record_outcome_sweep_raises` (`xfail(strict=True)`).

**M-2. `load_outcome_flags` mis-keys the un-bridged run layout and reports success.**
Its pid derivation strips only `__a.json` / `__b.json`. Pointed at the raw run layout
(`data/v9_3_run/workspaces/*/out/*.json`, where files are `doc_122084.json`) it returns
**3,187 records, every one keyed `doc_122084.json/e0/p0`, 0 of them joinable** to the exported
`doc_122084/e0/p0`. It returns them as though fine. `collect_run_cohort.py` exists specifically to
bridge this naming, so the defect is one CLI argument away; a downstream `_require_join` catches it
only when a validation sample is in play. Fix: assert the key shape in the function
(`re.fullmatch(r'doc_\d+/e\d+/p\d+', uid)`), rather than relying on a later join to notice.
Pinned by `test_outcome_flag_keys_are_well_formed_pair_uids` (`xfail(strict=True)`).

**M-3. The cohort cardinality guard is opt-in, on both stages that could catch a lost paper.**
`export_review_package.load_records` asserts the paper count only when `--expect-papers` is passed
(default `None`), while the cohort ships `SAMPLE.json` declaring `n: 100` **beside the records** and
`load_records` never reads it. Measured: a 50-paper cohort loads with **no error** and exports a
plausible **1,476-row** CSV. Upstream, `collect_run_cohort.py` prints
`WARNING: primary cohort is %d, expected 100` **and exits 0**. The exporter's own docstring says
"Without it a half cohort exports a plausible CSV" — it knows, and the default leaves the hole open.
Fix: default `expect_papers` to the cohort's own `SAMPLE.json['n']` when present; make
`collect_run_cohort.py` exit non-zero on a count mismatch.
Pinned by `test_half_a_cohort_is_refused_without_being_asked` (`xfail(strict=True)`).

### MINOR

**m-1. Aggregate counters hide per-record loss.** Found in this workstream's own first draft
(mutation `strip_packet_tables` was absorbed by the other 99 packets) and fixed here by asserting
per packet against its declared `n_tables`. The same shape is present in the production reports:
corpus totals such as `n_tables_in_packets: 461` and `tables_inventoried: 382` stay entirely
plausible while any single paper is destroyed. Recommend the per-record form wherever a report
asserts on a total.

**m-2. `papers_with_a_table_the_mw_sweep_could_read: 0` is correct but reads as a dead channel.**
In `correction_layer_run.json` that 0 sits beside `n_tables_in_packets: 461` /
`n_table_rows_in_packets: 12306` and `mw_mismatch: 0`, which looks exactly like a sweep that cannot
reach its input. **Verified NOT a defect**: measured directly, the run packets carry 4 tables with an
MW header (repaired corpus: 8, 1 at row 0; `v9_repr100`: 5, 2 at row 0), all of the run's 4 below
row 0 and none resolving to a unique column, so `sweep_mw`'s deliberate guard
(`if hdr > 0 and col is None: continue`) rejects them as prose that happens to mention a molecular
weight. The channel is working as designed. Recommend reporting the **rejected** count alongside, so
"no evidence" and "evidence found and rejected" are distinguishable without re-deriving them.

### ENHANCEMENT

**e-1. The checker has no importable entry point.** `check_my_submission.py` does all of its work in
`main()`, reading `sys.argv` directly, so any integration driver must subprocess it or reimplement
its submission/packet loading. A `check(submission: dict, task: dict) -> (errors, warnings)`
function with `main()` as a thin wrapper would let the checker be exercised in-process against the
contract, which is where the enum agreement is already asserted.

---

## 5. Notes on coverage

* **Contract ↔ checker enum agreement is guarded for v9.3.1.** `tests/test_v9_3_contract.py` targets
  the **frozen `v9_3`** pair, not this one; `tests/test_v9_3_1_checker.py` covers the v9.3.1 pair.
  B2 re-verifies it independently, field by field and value by value, in both directions, and adds
  the placement registries and the 13 new field names.
* **The checker's enforcement surface is two files, not one.** `check_my_submission.py` imports
  `outcome_semantics as OSEM` and delegates the numerical-axis rules to it, deliberately, so the
  rules have one statement. Three of the five new outcome fields (`direction_quote`,
  `value_before_normalised`, `value_after_normalised`) are named **only** in the delegate. A
  boundary test that looked at `check_my_submission.py` alone would report three correctly enforced
  fields as unenforced — this one did, on its first run, and is now written against the union.
  Pinned by `test_b2_enforcement_surface_is_two_files_not_one`.
* **Not covered here, by scope**: no extraction was launched, no confirmation cohort dispatched, and
  the 25 fresh holdout papers were not read. The chain was driven on `data/v9_repr100`,
  `data/v9_3_packets_repaired`, `data/v9_3_run`, `data/v9_3_run_cohort`, `data/v9_3_run_export`,
  `data/v9_3_audit200`, `data/v9_final_validation` and one synthetic fixture.

## 6. Reproducing

```bash
conda activate quris
python3 experiments/covalentformer/v9_3_1/integration_smoke.py                    # 8 boundaries
python3 experiments/covalentformer/v9_3_1/integration_smoke.py --prove-mutations  # + 13 proofs
python3 -m pytest tests/test_v9_3_1_integration.py -v                             # 29 passed, 4 xfailed
python3 -m pytest tests/ -q --ignore=tests/test_baseline_integration.py           # 620 passed, 42 xfailed
```

The smoke exits 1 while B6 fails, which is intended: the break is the deliverable. The pytest suite
is green, with the four confirmed defects carried as `xfail(strict=True)` against the behaviour that
is wanted — so each goes red the day it is fixed, and a fixed defect cannot pass unnoticed.
