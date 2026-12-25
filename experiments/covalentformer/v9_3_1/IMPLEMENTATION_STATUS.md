# CovalentFormer evaluation suite — implementation status

Generated 2026-12-23. **365 tests passing, 0 skipped, 0 failing.**

This document maps every scientific requirement in `CovalentFormer_evaluation_v2.md` (plus the
approved decisions that followed it) to the source that implements it, the tests that cover it,
and what is still outstanding.

## How to read the status column

| Status | Means |
|---|---|
| **implemented + tested** | Code exists and is covered by tests. Says nothing about scientific validity. |
| **provisional** | Implemented, but a constant or threshold in it has not been validated against reference data. |
| **not started** | No code. |

**Nothing in this suite is scientifically validated.** No model has been run, no real prediction
has been scored, and no threshold has been checked against reference complexes. Every number
produced so far comes from fixtures or from the frozen 3k corpus's own counts.

---

## Section-by-section

| Spec | Requirement | Source | Tests | Status |
|---|---|---|---|---|
| §1 | Generation modes A/B/C, model-visible field allowlist, leakage boundary | `generation/interface.py` | `test_generation.py` (16) | implemented + tested |
| §1 | Separate edit-revealing and product-revealing disclosure flags (approved 2026-12-23) | `generation/interface.py` | `test_generation.py` | implemented + tested |
| §2 | Group graph with explicit, tagged inseparability edges | `splits/groups.py` | `test_splits.py` (20) | implemented + tested |
| §2 | 75/10/15 assignment, leakage verification | `splits/assign.py` | `test_splits.py` | implemented + tested |
| §2 | D/E/S/P reference sets, nesting validated not imposed | `references/build.py` | `test_references.py` (14) | implemented + tested |
| §3 | Hit@K / Recall@K at every reference level | `scoring/metrics.py` | `test_metrics.py` (30) | implemented + tested |
| §3 | Episode level as the main literature benchmark (approved 2026-12-23) | `scoring/metrics.py` | `test_metrics.py` | implemented + tested |
| §4 | Hypothesis replacement, objective replacement, paraphrase, conflicting premise | `interventions/reasoning.py` | `test_interventions.py` (23) | implemented + tested |
| §5 | Historical programmes, echo guard, hindsight guard, frozen programme cards | `programs/historical.py` | `test_programs.py` (29) | implemented + tested |
| §5 | ZAP70 Mol1 leakage guard | `programs/historical.py` | `test_programs.py` | implemented + tested |
| §6 | Predictions JSONL contract, forbidden evidence fields | `io/predictions.py` | `test_predictions.py` (56) | implemented + tested |
| §6 | Attempt reconciliation, failure accounting, equal budgets | `io/predictions.py`, `stats/paired.py` | `test_predictions.py`, `test_stats.py` (33) | implemented + tested |
| §6 | Paired comparisons, bootstrap CIs, permutation tests, Holm correction | `stats/paired.py` | `test_stats.py` | implemented + tested |
| §6 | T1–T5 tables with provenance stamping | `report/tables.py` | `test_report.py` (33) | implemented + tested |
| §7 | MaxTan@K, parent baseline, paired gain, all-miss mask | `scoring/maxtan.py` | `test_maxtan.py` (22) | implemented + tested |
| §8 | Pocket omission, consensus geometry, alternative pose, counterfactual pocket | `interventions/pocket.py` | `test_pocket.py` (26) | implemented + tested |
| §8 | Falsification check (wrong protein vs no protein) | `interventions/pocket.py` | `test_pocket.py` | implemented + tested |
| §9 | Table-loss analysis | `data/v93_claude_cohort/shared300_table_dependence.csv` | — | preliminary result only; **not a module** |
| C1–C4 | Decomposed cascade, electrophile-centred angle, bonded/pre-reaction regimes | `scoring/cascade.py` | `test_cascade.py` (27) | **provisional** |

Supporting: `molkey.py` (canonicalisation, 2 tests inside other modules),
`adapters/v93_reference.py` (`test_reference_adapter.py`, 11).

---

## Outstanding limitations

These are real and should gate any scientific claim.

1. **No real inference has been run.** Every table produced to date is fixture data. The dry run
   exists to prove the pipeline executes, not to report performance.
2. **C3/C4 geometry thresholds are provisional.** `BURGI_DUNITZ_TARGET_DEG=107.0` with a ±30°
   primary tolerance, `BONDED_CS_BOND_A=(1.70, 1.95)`, `PREREACTION_APPROACH_A=(2.50, 4.50)`.
   The 2.10–2.50 Å band is currently a hard fail; that lower bound was an implementation choice,
   not a measured one, and needs validation against reference complexes before freezing.
3. **Splits are NOT frozen.** The current preliminary split (train 2,061 / validation 275 /
   test 412 papers, leakage-clean on every axis) was recomputed on the reconciled population and
   will move again when the Claude cohort lands.
4. **Series membership is unavailable.** The corpus carries no reviewed `series_id`. The S level
   is therefore `None` for nearly every query, and the episode (E) level is the main literature
   benchmark. S and E are kept distinct and are never substituted for one another.
5. **Target attribution is tiered and incomplete.** 40.1% of the quant+objective+hypothesis
   population is confidently attributed; 42.1% is `measured_in_paper_multi` and genuinely
   ambiguous on ChEMBL activity alone.
6. **§9 is an analysis, not a module.** The table-dependence result is preliminary: no
   statistically detectable raw-yield difference, which is NOT a claim of equivalence or of
   confirmed PDF use.
7. **One extractor-reported contract gap is unresolved by design.** Rule 4e does not say whether
   a table whose parent is not one of its rows establishes a parent–derivative mapping; on one
   paper this swings the pair count 4 → 57. Extraction methodology is frozen, so this is logged,
   not fixed.
8. **`page_evidence` under-detects lost tables.** At least one paper carried a sixth lost table
   that was neither listed nor pre-rendered, so `tables_intact` is an optimistic label.

---

## Approved decisions incorporated

- Episode (E) added as a named reference level; D/E/S/P distinct, absent levels are `None`.
- Adapter reconciliation: source eligibility flags returned unmodified; identity dedup is opt-in.
- Separate edit-revealing and product-revealing disclosure flags.
- C1–C4 decomposed cascade; both legacy CHR implementations preserved; QED and MW reported
  independently; missing geometry explicitly unscored; a bond imposed during construction never
  rewards productive geometry.
- Programme-specific configuration cards (ZAP70 first).

---

# Review round 2 — the nine acceptance tests (2026-12-23)

All nine independent acceptance probes were red on the delivered snapshot (`63da7f7c`) and are now
green, with the full suite at **456 passing**. Three were defects that silently inflate results.

| # | Requirement | Status | What was wrong |
|---|---|---|---|
| 1 | Mode C = parent + objective + supplied hypothesis; pocket an independent axis | FIXED | `hypothesis_text` was not on the generation allowlist, so Mode C could not accept a hypothesis at all. Pocket was effectively required. |
| 2 | Episode reference level built, objective-conditioned eligibility | FIXED | `ReferenceSets` had D/S/P and **no E**. Episode siblings — the strongest evidence of recovered design intent — could not be credited. |
| 3 | Invalid/failed/missing attempts cannot receive credit | FIXED | The declared status was discarded and `product_smiles_raw` re-parsed, so a row the method itself marked `invalid` scored a hit. |
| 4 | Validity and yield against scheduled K | FIXED | Denominator was the delivered count. One attempt of 50 reported validity 1.0 instead of 0.02 — the method returning least scored best. |
| 5 | Exact attempt-identity reconciliation; no implicit seed pooling | FIXED | `attempt_index=99` against a budget of 2 cancelled a genuinely missing slot (`all_accounted_for: true`). Mixed seeds were concatenated into one stream. |
| 6 | Nested-context leakage closed | FIXED | `payload.update(ctx)` let context override `parent_smiles`; the allowlist checked top-level keys only, so `pocket_residues=[{"outcome_quote": ...}]` passed review carrying source evidence. |
| 7 | Chronological replay separated from retrospective recovery | FIXED | Successors published after the cutoff were dropped as "hindsight" — inverting the experiment, so anticipation could never be credited. The date restriction belongs on INPUTS. |
| 8 | Intervention manifests; preapproved chemical design | FIXED | `hypothesis_replacement` passed the ORIGINAL strategy through, and the strategy restates the hypothesis, so the arm could not differ from its control. Generic arms demoted to diagnostics; §4 case cards implemented. |
| 9 | Paper-level macro aggregation, clustered CIs | FIXED | Did not exist. Query-level intervals treat many readings of one paper's series as independent facts. |
| 10 | T1–T5 layouts restored | FIXED | Pocket had its own T4, pushing programmes to T5 and leaving Mol1 with no table — folded in with the programmes it must never be averaged into. |

## The dry run

Replaced entirely. It previously assembled tables directly, hardcoding every per-query hit column
to `None` and deriving "intervention effects" from the length of each condition's name. It now
writes mock predictions plus a manifest and hands both to the ordinary CLI, so every figure is
computed by the code that will score a real model. Byte-identical across runs.

Bug found during that rewrite, worth recording because of how it fails: `build_reference_sets`
keys by **parent structure**, not query id. Looking up by query id returned `None` for every
query and rendered every hit column as "unavailable" — which reads as missing reference DATA
rather than a broken join, so a real run would have reported no references available while
looking perfectly orderly.

## CLI

`python -m src.covalentformer_eval.cli --predictions p.jsonl --manifest m.json --out dir/`

Ingests external predictions with no source edits. Refuses to run unless the manifest declares
`budget` and `source`; a caller who omits `source` gets an error rather than fixture output that
could be mistaken for a result.

## Statistical finding from the clustered implementation

On a fixture where one prolific paper carries the whole effect, micro = 0.73 and macro = 0.25,
and the clustered interval keeps zero inside it. **With four papers the sign-flip test cannot go
below p ≈ 0.12 whatever the effect size**, where a query-level test on the same 11 queries returns
p < 0.001. Corpus-level claims need more PAPERS, not more queries.

## Still outstanding

1. C4 pre-reaction geometry remains **unvalidated**; crystallography cannot observe it.
2. C–S window `candidate_2026_12_23` (1.60–1.95 Å) is selectable but NOT the default; thresholds
   are not frozen.
3. T1 `uniqueness`/`novelty` and the parent-distance IQR are wired but render `--` until a
   training set and distance distribution are supplied.
4. Case cards are implemented; no real card has been written or reviewed. The 3–5 cases require
   two blinded reviewers before generation.
5. Split membership is NOT frozen, pending the Claude cohort.
6. Incremental series/paper hits are computed per query but aggregate as means; the spec's
   "incremental hits" may intend counts. Flagged, not guessed.
