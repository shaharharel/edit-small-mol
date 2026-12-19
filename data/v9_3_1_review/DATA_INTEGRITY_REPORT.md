# Data integrity and reproducibility — CovalentFormer v9.3.1 release candidate

**Date** 2026-12-20 · **Branch** `rlhf-system` · **Env** `quris` (Python 3.11) · **Scope** data
integrity and reproducibility only. No extraction launched, no cohort dispatched, no agent spawned,
no GPU. The 25 fresh holdout papers in `data/v9_3_1_confirm/COHORT_FRESH_25.json` were read for
their `paper_id` list only, to assert disjointness from the v9.3 run; no scientific content was read.

**Deliverable** `tests/test_v9_3_1_data_integrity.py` — **70 tests, all passing**, of which **19 are
injected-fault proofs** that the corresponding guard actually fires.

## Test-suite status

```
python3 -m pytest tests/ -q --ignore=tests/test_baseline_integration.py
601 passed, 4 xfailed, 19 warnings in 49.0s        # 0 failures
# (552 passed on the first run of this workstream; other workstreams landed tests meanwhile)
```

`tests/test_baseline_integration.py` is excluded: it has a **pre-existing, unrelated collection
error** (`ModuleNotFoundError: No module named 'torch'` at import, line 8) that has nothing to do
with v9.3.1. Workstream B's `tests/test_v9_3_1_outcomes.py` was **green** at the time of the run, so
the expected in-flight failure did not materialise.

`experiments/covalentformer/v9_3/` is **byte-identical** (`git status --porcelain` on that tree is
empty, `git diff --stat` empty). The only file this workstream added is the test file above; the
only file it wrote is this report.

## Corpus slices (named beside every number below)

| tag | path | shape |
|---|---|---|
| RUN | `data/v9_3_run` | 22 workspaces, **122 assignments**, 120 submissions, 2 retired |
| COHORT | `data/v9_3_run_cohort` | 100 primary readings (50 fresh + 50 existing) |
| DUP | `data/v9_3_run_cohort_dup` | 20 independent duplicate readings |
| EXPORT | `data/v9_3_1/export_v93_run_fix45` | **the export to consume** — 3,021 pairs / 625 episodes / 100 papers |
| STALE | `data/v9_3_run_export` | the **pre-Fix-4** export — reference only, do not consume |
| AUDIT200 | `data/v9_3_audit200` | 240 readings over 200 unique pairs, 10 auditors |

---

## 1. Assertions written, and which were PROVED by injected fault

Each row names the defect class, the live assertion, and the fault that was injected to prove the
assertion fires. "PROVED" means the test deliberately breaks the invariant and asserts the guard
raises; a test that only passes on a compliant corpus is marked "live only".

| # | Invariant | Live assertion (slice) | Injected fault → proof |
|---|---|---|---|
| 1 | Every requested paper is processed exactly as assigned | RUN ledger is **122** = 50 fresh + 50 existing + 22 duplicate over 22 workspaces, asserted via `require_cardinality`, not inferred | **PROVED** — rebuilt the old `dict[(ws, pid)]` ledger on the real RUN slice: 122 → **120**, losing exactly `('x03','doc_99275')` and `('x08','doc_57829')`; `require_cardinality` raises "produced 120 rows, expected 122" |
| 1b | No assignment disappears | 122 = 100 primary + 20 duplicate + **2 retired, named** (`dup__doc_99275.json.NOT_INDEPENDENT`, `dup__doc_57829.json.NOT_INDEPENDENT`) | **PROVED** — dropped one paper from what the stage reached; `require_coverage` raises "reached 99/100 … is an ERROR, not a skip", and an exemption only passes when the paper is named on the record |
| 1c | No paper processed twice inside a cohort | COHORT 100 distinct pids / 100 distinct filenames, matching the files on disk; DUP 20/20 | live only |
| 1d | Confirmation cohort is disjoint from RUN | 25 fresh ids ∩ 122 RUN pids = ∅ | live only |
| 2 | Answer-key coverage asserted; a missing/empty key RAISES | `answer_key(RUN_KEY)` covers **100/100** COHORT papers; 2,969/3,021 pairs carry both SMILES | **PROVED** — three faults: missing path, 0-byte file, and `{}` each raise `IntegrityError`; a key that parses but resolves no structure raises "answer key label index produced 0 item(s)". `{}` is never a default |
| 3 | Duplicate assignments preserved and distinguishable | All 20 DUP readings exist in COHORT too, under different filenames carrying the workspace, and in a **different workspace** than the primary | **PROVED** — keyed the 120 submissions on `paper_id`: 120 → **100**, losing all 20 duplicate readings; cardinality guard raises |
| 4 | Failed joins raise — the `doc_doc_` class | One id spelled six ways (`36854`, `doc_36854`, `doc_36854.json`, `doc_36854__a.json`, `doc-36854`, padded) all normalise to `36854`; the real COHORT → key join is **100/100** | **PROVED** — rebuilt `'doc_%s.json' % doc` from already-prefixed keys, producing `doc_doc_*.json` that matches **0** packets; `require_join` raises "join hit 0/… " and names the misses. A 50/100 key raises "reached 50/100". An empty left side raises rather than reading 0/0 = 100% |
| 5 | Case-sensitive molecular identifiers stay distinct | AUDIT/COHORT key census: exactly **1 document, 2 labels** collide only under case folding — `doc_16893` `7l` vs `7L`, **different SMILES**. The one real export row (`doc_16893/e1/p129`, product `7L`) carries `7L`'s molecule, not `7l`'s. All 3,021 `pair_uid`s stay distinct under lowercasing | **PROVED** — lowercased the real `doc_16893` label index: 251 → 250 labels, both labels resolving to **one** structure; cardinality guard raises. `smiles_for` returns `None` rather than guessing on an ambiguous fold |
| 6 | Every scientifically relevant field survives export | Scanned **all 120 RUN submissions** for populated outcome fields and checked them against `OUTCOME_FIELD_MAP` **and** the EXPORT header — nothing populated is dropped. Fix-2 flags present; 379 pairs carry `n_outcomes_unit_suspect > 0` | **PROVED** — removed `unit_suspect` from the map: `require_fields_exported` raises and names `extrasaction='ignore'`; removed the column from the header: `require_columns` raises |
| 7 | Missing observations never become automatic passes | A `' || '` cell is read **only** through an explicit token parser; `None`, `''`, `'   '`, `' || '`, `' ||  || '`, and an absent key all yield **zero** observations; `verdict()` returns `None` (never `'correct'`) for all 7 null tokens | **PROVED, on the real corpus** — EXPORT carries **17,839** truthy-but-empty join cells, of which **1,186** in `outcome_unit_suspect`: `if row['outcome_unit_suspect']` reads 1,186 rows as flagged when **none** are. The honest reading agrees exactly with the exporter's own `n_outcomes_unit_suspect`. A zero denominator raises instead of printing a rate |
| 8 | All ten historical auditor dialects parse | 10 files, **240** readings, 0 unknown shapes, strict mode. Nested `{"recorded":…, "correct": bool}`, `status`-keyed identity, and `"false \|\| true"` all parse; `numeric_check.direction_correct = "false \|\| true"` → `bad`. Eleven vocabulary terms survive **as themselves**; `verified` ∉ `TRUE_TOKENS` | **PROVED, on the real corpus** — reimplemented the old None-returning attribution parser: it drops **exactly 72 of 240** readings, and the current normaliser recovers all 72. Separately, collapsing `verified`/`supported` onto `correct` reduces 4 identity outcomes to 3 and makes `verified` indistinguishable from `supported` |
| 9 | Unknown schema representations fail explicitly | `UnknownVerdictShape` for an unknown dict key, an unknown dict schema, free prose in a verdict slot (two forms), an unsupported type, and an unknown joined vocabulary; `numeric()` propagates the raise in strict mode and only softens when explicitly asked | **PROVED** — a loop asserts the normaliser never returns a value for three unrecognised shapes |
| 10 | Reported metrics reconcile with the v9.3 baseline | See §2 — 13 figures, each with its exact numerator and denominator | **PROVED** — reproduced the "empty strata in the denominator" defect (D8) on all three numeric axes and on the broad tier; `weighted()` makes it impossible because a `None` judgement leaves numerator and denominator together |
| 11 | The loader stage itself raises | `load_records(COHORT, expect_papers=100)` reaches all 100 and matches `SAMPLE.json` | **PROVED** — a truncated submission raises "could not be read … ERROR, not a WARN"; an empty cohort directory raises; a cohort short of its declared count raises |

---

## 2. Metric reconciliation against the independently verified v9.3 baseline

All thirteen figures reconcile. Every one is recomputed in the test file from
`AUDIT_CONSOLIDATED_200.csv`, `AUDIT_READINGS_240.csv` and the exports — never quoted.

| figure | baseline | recomputed | numerator / denominator | slice |
|---|---|---|---|---|
| pairs | 3,021 | **3,021** | rows of `v9_2_all_pairs.csv` | EXPORT |
| episodes | 625 | **625** | rows of `v9_2_all_episodes.csv` | EXPORT |
| papers with pairs / zero-yield | 97 / 3 | **97 / 3** | 97 distinct `paper_id` in pairs, 100 in episodes | EXPORT |
| audited pairs from readings | 200 from 240, 40 double-scored | **200 / 240 / 40** | 240 − 200 = 40; `n_readers=2` on exactly 40 rows; readings→consolidated join 240/240 | AUDIT200 |
| weighted **broad** joint usability | 53.35% | **53.3507%** | 1611.725 / 3021.0 — raw **115/200** | AUDIT200 |
| weighted strict **Tier 1** | 40.88% | **40.8822%** | 1235.05 / 3021.0 — raw **91/200** | AUDIT200 |
| weighted strict **Tier 2** | 27.97% | **27.9742%** | 845.10 / 3021.0 — raw **67/200** | AUDIT200 |
| identity verified among verifiable | 95.07% | **95.0742%** | 2826.65 / 2973.1 — raw **180/198** | AUDIT200 |
| detector weighted **precision** | 16.9% | **16.90%** | 24.85 / 147.00 — raw TP 13, FP 67 | AUDIT200 |
| detector weighted **recall** | 17.0% | **16.97%** | 24.85 / 146.45 — raw TP 13, FN 5 | AUDIT200 |
| numeric **values** | 98.9% | **98.90%** | 2319.00 / 2344.80 — raw **147/148** checkable | AUDIT200 |
| numeric **units** | 92.2% | **92.21%** | 2222.95 / 2410.85 — raw **141/149** checkable | AUDIT200 |
| numeric **direction** | 89.0% | **88.96%** | 2520.50 / 2833.40 — raw **175/190** checkable | AUDIT200 |
| retrospective | 15/200 = 7.5% | **15/200 = 7.5%** | all 15 also fail the strict tier | AUDIT200 |
| enumeration | 914/3,021 = 30.3% | **914/3,021 = 30.25%**, 86 papers | 638 + 193 + 83 (see note) | STALE vs EXPORT |

### Three reconciliation notes a reader must not mix up

1. **"Weighted broad joint usability 53.35%" is the `joint_usable` gate over the denominator of
   *all 200 sampled pairs*** (1611.725 / 3021.0). It is **not** the 47.1% figure in
   `TIER_RECONCILIATION.md` ("Tier 1 with applicability read broadly", 1421.85 / 3021.0, raw
   106/200), **not** the 54.21% figure (same gate over the **198** adjudicable, 1611.725 / 2973.1),
   and **not** the 50.0% fresh-cohort figure (697.0 / 1394.0). All four are correct for their own
   denominator; 53.35% is the one that shares the 3,021 denominator with Tier 1 and Tier 2 and is
   therefore the only one comparable with them. **53.35% does not appear anywhere in the
   repository** — it is derivable but not written down, which is itself a small reproducibility gap
   (F-5 below).

2. **Detector precision/recall: weighted and raw answer different questions and must never be
   averaged or swapped.** Weighted 16.9% / 17.0% vs raw 16.3% / 72.2% on the consolidated table.
   Every true positive sits in a predicted-faulty stratum of design weight ≈ 1.7–2.0 while the five
   false negatives sit in predicted-clean strata of weight ≈ 19, which is the entire gap between a
   raw recall of 72% and a population recall of 17%. Note also that the published
   `IDENTITY_STRATA.json` reports a **different raw confusion matrix** (TP 12 / FP 61 / FN 5 /
   TN 106, with 16 unadjudicable) because `score_identity_strata.py` adjudicates endpoint-by-
   endpoint from the per-auditor readings, whereas the consolidated table's resolved columns give
   TP 13 / FP 67 / FN 5 / TN 115 with 0 unadjudicable. Both are right for their own input. The
   weighted figures in the baseline come from the **consolidated table**.

3. **"Enumeration 914/3,021 = 30.3%" is the count of pairs whose exported `enumeration_class`
   *contradicted* `pair_basis`, not the size of either band.** The bands are a different pair of
   numbers: STALE `{explicitly_discussed: 835, systematically_enumerated: 2186}` → EXPORT
   (contract) `{1197, 1824}`, a shift of 362 pairs each way. The 690 compliant
   `stated_series → systematically_enumerated` rows are **not** violations; 914 + 690 = 1,604 is
   the wrong figure and two independent readers have already reached it.

---

## 3. Findings

### Critical
None.

### Major

**F-1 — The consumable export is stale relative to its own exporter: five declared columns are
absent.** `data/v9_3_1/export_v93_run_fix45/v9_2_all_pairs.csv` has **91** columns.
`export_review_package.py` as it stands today declares five more through `OUTCOME_FIELD_MAP`:
`values_before_normalised`, `values_after_normalised`, `units_verbatim`,
`observed_direction_basis`, `outcome_direction_quote`. **No value was lost** — measured on all 120
RUN submissions, **0** records populate the five source fields, which is consistent with workstream
B's own measurement that no record could carry `units_verbatim` before the map was extended. But the
artifact on disk is not what the current exporter produces, and the rule-9c-bis guard
(`require_unit_correction_flagged`) can only ever read 0 against a CSV that has no `units_verbatim`
column. **A reviewer handed 91 columns will take them for the whole schema.** Regenerate the three
`*_fix45` exports before freeze and re-register their hashes.
*Pinned by* `test_FINDING_the_shipped_export_predates_five_columns_its_own_exporter_declares`.

**F-2 — 17,839 exported cells are truthy and carry no observation, and nothing warns the
consumer.** The `' || '` joins place one token per outcome and `_tok(None) → ''` to keep index
alignment — correct by design. The consequence is that `' ||  || '` is a **truthy string with zero
observations**. Worst case: `outcome_unit_suspect` on **1,186 of 3,021 rows** (also
`outcome_fold_change_direction` 1,380, `outcome_quote` 1,379, `outcome_note_flags` 1,379,
`outcome_value_suspect` 1,354). A consumer writing `if row['outcome_unit_suspect']:` — the obvious
reading — sees 1,186 flagged rows where the true count is **379**, a 3.1× overstatement of the unit
problem. `EXPORT_DIRS_README.md` documents repeated tokens, footnote letters and non-numeric values
but says nothing about this. This is exactly the "`' || '` join of empty tokens is TRUTHY" trap the
workstream brief names, and it is **live in the shipped artifact**. Add one line to the export
README and the package README: *a `' || '` cell must be split and stripped; a non-empty cell may
still carry zero observations; the authoritative per-pair counts are the `n_outcomes_*` columns.*
*Pinned by* `test_INJECTED_the_naive_truthiness_reading_misreports_1186_rows_as_flagged`.

### Minor

**F-3 — `load_records` keys on `paper_id`, so a co-located duplicate reading collapses silently.**
`out[pid] = json.load(open(f))` overwrites. It is safe **only** because `collect_run_cohort.py`
routes duplicates to a separate directory; the moment a duplicate lands beside its primary, two
submissions become one and the only thing that notices is `expect_papers`, which is optional.
Reproduced on a synthetic cohort (3 files → 2 records). Mitigation is one line: key on the
submission filename and assert `len(files) == len(out)`.
*Pinned by* `test_FINDING_load_records_keys_on_paper_id_so_a_COLOCATED_duplicate_collapses`.

**F-4 — Two different raw confusion matrices circulate for the same detector.**
`IDENTITY_STRATA.json` (TP 12 / FP 61 / FN 5 / TN 106, 16 unadjudicable, precision 16.44%, recall
70.59%) and the consolidated table (TP 13 / FP 67 / FN 5 / TN 115, 0 unadjudicable) disagree because
they adjudicate from different inputs. Neither is wrong, but no artifact says which one the
headline weighted figures come from. State it in `AUDIT_FINDINGS.md`.

**F-5 — 53.35% is quoted as a headline but is written nowhere.** `TIER_RECONCILIATION.md` records
45.51%, 47.1%, 50.0% and 54.21% for neighbouring gates; the 3,021-denominator broad figure is
derivable but absent, which invites a reader to substitute the nearest one. Add it to the tier
table with its numerator and denominator (1611.725 / 3021.0, raw 115/200).

**F-6 — Float accumulation makes weighted sums order-dependent at the second decimal.** The same
weighted numerator sums to 1611.7250000000001 under one interpreter and 1611.7249999999983 under
another, so `round(x, 2)` flips between 1611.73 and 1611.72. Any assertion or published table that
pins a weighted sum to two decimals is interpreter-dependent. The tests use a 0.01 tolerance;
published tables should quote the rate, not the raw weighted sum, or quote it to one decimal.

### Enhancement
None proposed. (No wishlist, per the brief.)

---

## 4. What is NOT covered by this workstream

Stated so the gaps are on the record rather than implied by silence:

- **Scientific correctness of any extracted record** — this workstream verifies that what an
  extractor wrote survives to the export unchanged and that no stage processes a partial corpus.
  Whether the extraction is *right* is the audit's question, not this one.
- **The 25 fresh holdout papers** — read for `paper_id` only; nothing else about them was examined,
  and the standing constraint (no external extraction until the 100-paper pilot is approved) was
  not touched.
- **`outcome_semantics.py`, `check_my_submission.py`, `CONTRACT.md`,
  `tests/test_v9_3_1_outcomes.py`** — workstream B's files; read only, never imported into this
  suite, so a change there cannot make these tests flap.
- **Cell-by-cell value agreement of the export** — already owned by
  `tests/test_v9_3_1_export_values.py` (545,545 cells, 0 disagreements). Not duplicated here.
