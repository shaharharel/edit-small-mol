# MANIFEST — SARsmith evaluation review package v7

Date: 2026-12-24. Supersedes `CovalentFormer_evaluation_review_v6.zip` (2026-12-24),
`..._v5.zip` (2026-12-24), `..._v4.zip` (2026-12-24),
`..._v3.zip` (2026-12-24) and `..._v2.zip` (2026-12-23). All five remain unmodified in place; v2,
v3, v4, v5 and v6 are the artifacts the first through fifth independent reviews were
written against.

**EVALUATION DEVELOPMENT IS FROZEN AGAIN WITH THIS PACKAGE.** v7 is a single approved exception to
the v6 freeze, taken to exercise prefix grids that v6 enforced only as declarations (§0, §13).
After v7 the evaluator changes only for a genuine defect encountered while baselines are actually
being scored — not for polish, not for additional tests, not for new variants. C3/C4 geometry
thresholds stay provisional and stay labelled provisional until specificity validation is done
(§2.3); v7 did not touch them.

---

## 0a. THE EVALUATOR IS COMMITTED. HEAD IS THE EVALUATOR OF RECORD.

**CORRECTED 2026-12-25.** This section previously stated that `git status --porcelain
src/sarsmith_eval` returns `?? src/sarsmith_eval/` and that the evaluator is
"untracked and has never been committed". **That is false and was false when it was written.**
Measured now, from a clean process:

* `git ls-files src/sarsmith_eval | wc -l` → **60 tracked files**.
* `git status --porcelain src/sarsmith_eval` → **empty**.
* `bfdbd1ad7b0c57d67d31192625be0e3e84027a84` is a real commit: *"One method, one checkpoint —
  and only one copy of the rule"*.

### What a reviewer needs instead

**HEAD is the evaluator of record.** The scoring path as committed — `cli.py`, `io/`, `report/`,
`scoring/`, `metrics`, `generation/`, `references/`, `adapters/`, `audit/`, `interventions/`,
`pocket/`, `programs/`, `stats/` — is **byte-identical** between the commit of record
`bfdbd1ad` and HEAD:

```
git diff --stat bfdbd1ad..HEAD -- src/sarsmith_eval/cli.py \
    src/sarsmith_eval/io src/sarsmith_eval/report \
    src/sarsmith_eval/scoring src/sarsmith_eval/generation
→ (no output)
```

Only two directories differ at all, and **neither is on the path that turns a stored
`predictions.jsonl` into a score**:

| path | what changed | on the scoring path? |
|---|---|---|
| `baselines/` (6 files) | readiness matrix, findings document, the package builder, and `writers.py` gaining `no_match_kind` | **No.** `writers.py` WRITES streams; replay re-scores stored ones. |
| `splits/groups.py` | refuses a non-string group key instead of admitting `nan` | **No.** |

That is the precise claim, and it is the one that was verified. It is **not** the same as "the
checkout was clean", and the difference matters: a reviewer who needs to know which bytes
produced a number needs the scoring path pinned, not the whole tree.

### DO NOT OVERLAY AN OLDER ZIP ONTO HEAD

The deleted sentence routed a reviewer into exactly the failure mode the execution order forbids
by name — *"Do not fix this by copying old v7 into HEAD"* — and which has already destroyed live
baselines work in this project once. **Reconcile nothing. Overlay nothing.** If an older review
ZIP disagrees with HEAD under `src/sarsmith_eval/`, HEAD wins, and the ZIP is a historical
artifact.

---

## 0. What v7 changes

**One change, in two places, and the second place was not expected to need it.**

v6 pinned the prefix grids and enforced them as *declarations*. §13 recorded honestly that T5
never *exercised* its grid. v7 exercises it — and checking whether T1/T2 exercised its own grid
found that it did not either, which §13 had listed as enforced "by construction".

**CHANGE 1 — T5 reports at each of the seven approved prefixes.** One row per method per prefix,
in a `T5-prefix` subpanel beneath T5, carrying distinct qualifying candidates, the C1–C4 pass
rates, geometry coverage, and `n_unscored` beside `n_failed`. The full-stream summary is
preserved and stays the headline result.

**CHANGE 2 — T1/T2 computes recovery at each declared prefix.** Measured on the v6 tree, a
manifest declaring `k_values = [1, 3, 5]` produced exactly one recovery result, at 5: the grid
was handed to the profile gate and to nothing else. T2 now carries `k` as its first column with
one row per group per prefix.

Both cut through `AttemptStream.prefix(k)` and nothing else — one slicing mechanism, unchanged.
**No prefix causes a generation, a docking or a cofold.** Neither change adds provenance
infrastructure: the limitation in §13's closing paragraph is unchanged and still stands.

§13 carries the measured before/after and the reasoning.

---

## 0b. What v6 changed

Two correctness fixes and one pinned schedule. Both fixes were reproduced against the v5 tree
before anything was changed; §11 and §12 carry the measured before/after.

**FIX 1 — the production budget gate reached only two of five tasks.** `check_profile` was wired
into `_prefix_budgets` (T4) and `_pocket_from_evidence` (T3b) and nowhere else, so a manifest
declaring `source: "real"` and `profile: "production"` with the other blocks removed had its
literature, reasoning and Mol1 schedules accepted at fixture size. Every task now routes through
one `_check_task_profile`.

**FIX 2 — support exclusion was per RECORD, not per MOLECULE.** Duplicating a reference and
marking only one copy `support` left the other fully eligible for a perfect recovery. Exclusion is
now per molecule, task-wide, on canonical identity.

**T5 prefix grid pinned:** 1, 10, 50, 100, 256, 512, 1024, superseding v5's `PREFIXES_UNPINNED`.

This package addresses the **five failing regression cases** the independent reviewer delivered
against v4, the four requirements behind them, and the three larger items ruled on the same day:
the retrospective T4 protocol, the pocket intervention experiment, and the production schedule
table. The governing constraint was: address them *without expanding the experimental scope* and
*without weakening what any test asserts*. A test that passes because its assertion was softened
is a failure, not a fix. Where an existing assertion had to change, §8 says which, why, and what
was preserved.

---

## 1. The five cases: exact v4 failures, and what each now asserts

The reviewer's file is bundled at the package root as `test_covalentformer_v4_review.py`,
**byte-identical to the delivered file** (`diff` is empty). Every case was run against the
unpacked v4 tree first and confirmed to fail for the stated reason before any source changed.

```
cd <unpacked v4>
python -m pytest -q test_covalentformer_v4_review.py
->  5 failed, 1 passed
```

| case | v4 failure, verbatim | now |
|---|---|---|
| `test_positive_controls` | *passed* (control) | passes |
| `test_uncertain_is_not_a_definite_outcome[{"relation": ">"}]` | `assert (1, 1, 1) == (0, 1, 2)` | passes |
| `test_uncertain_is_not_a_definite_outcome[{"value": "NaN"}]` | `assert (0, 2, 1) == (0, 1, 2)` | passes |
| `test_uncertain_is_not_a_definite_outcome[{"value": "Infinity"}]` | `assert (0, 2, 1) == (0, 1, 2)` | passes |
| `test_incompatible_pose_cannot_earn_credit` | `assert 1 == 0` | passes |
| `test_duplicate_encoding_is_one_proposal` | `assert 2 == 1` | passes |

All six pass in v5: `python -m pytest -q test_covalentformer_v4_review.py` → `6 passed`.

Note the two different v4 failure signatures, because they came from two different defects:

* `relation: ">"` produced `(1, 1, 1)` — v4 read `measurement["value"]` and **ignored
  `measurement["relation"]` entirely**, so ">10 nM" scored as a clean 10× improvement.
* `NaN`/`Infinity` produced `(0, 2, 1)` — these parsed as floats and survived into the ratio.
  `100/NaN >= 2` is `False` and `100/inf >= 2` is `False`, so each fell through to the
  `unsuccessful` branch: a **definite experimental verdict manufactured out of a broken number**.

### What each of the five now asserts

**(1) Censoring relations are preserved through improvement scoring.**
`programs/historical.py` now turns every measurement into the closed interval its readout
establishes (`measurement_interval`), and classifies from the two intervals (`_bound_outcome`):

* `improved` iff the criterion holds at the **least favourable** corner of both intervals;
* `unsuccessful` iff it fails at the **most favourable** corner;
* `unknown` otherwise — the interval straddles the threshold, so the evidence is consistent with
  both and settles neither.

">10 against 100 at 2×" is the reviewer's own case: the true value is anywhere above 10 nM, so the
ratio could be 10× or 0.1×, and the bound establishes nothing. **Censoring is preserved, not
feared** — `<10 against 100` *does* establish "at least 10×" and is scored `improved`, and
`>60 against 100` *does* establish "at most 1.67×" and is scored `unsuccessful`. Those two cases
are in the test file as controls precisely so the fix cannot be "call everything unknown"; both
happened to pass under v4 as well, by arithmetic coincidence, and both still pass.
`improvement_fold` now reports the **guaranteed** fold (the least favourable corner), not the
nominal ratio of the two printed numbers: a bound reported as an exact measurement is the same
error one level down. Unrecognised relations (`~`, `>>`) are **refused, not guessed** — treating
`>>` as `>` and as `=` are different scientific claims.

**(2) Non-finite measurements never become a definite outcome.** NaN, ±Infinity and non-numeric
values return `unknown` with the reason, and `improvement_fold` returns `None`. (The reviewer
accepted `ManifestEvidenceError` as an alternative. `unknown` was chosen because
`classify_outcome` is a classifier whose whole contract is to return a category and a reason, and
because an aborted report tells a reader less than a report that names the broken readout. The
reason text travels into `accounting.json`.)

**(3) Molecular identity is verified between candidate and pose before any geometric scoring.**
`scoring/cascade.py::check_pose_identity` runs **after C2 and before C3**. C3 and C4 measure the
*pose* and credit the *candidate*, and in v4 nothing connected the two: swapping `(F)` for `(Br)`
in the candidate SMILES left the fluorine pose earning productive-geometry credit for the
bromine. A mismatch now yields **UNSCORED on both geometric stages — never a pass, and never a
fail either**, because the candidate's own geometry was never tested.

The **approved adduct transformation** is the one allowed difference. A covalent adduct
legitimately differs from the free candidate, so each `ProgramCard` carries
`adduct_retro_smarts`; for acrylamide that is the retro-Michael
`[S:1][CH2:2][CH2:3][C:4](=[O:5])[NX3:6]>>[CH2:2]=[CH:3][C:4](=[O:5])[N:6]`, which recovers the
free candidate from a pose containing a whole cysteine and does **not** fire on a free
acrylamide. Anything else is a mismatch, including an adduct of a *different* candidate.
Stereochemistry is handled asymmetrically and deliberately: a 3D pose always perceives stereo from
its coordinates while a candidate SMILES often asserts none, so silence is not disagreement — but
where the candidate *does* assert a centre, a pose that contradicts it is refused.

A third unscored counter, `unscored_pose_mismatch`, is reported beside `unscored_no_pose` and
`unscored_imposed_bond`, with `pose_adduct` counting poses accepted via the transformation.
Missing evidence, uncreditable evidence and **misattributed** evidence are three different
findings about a run, and a mislabelled pose archive must not be able to hide inside "no pose" and
read as an honest absence.

**(4) Distinct C4 proposals are deduplicated on canonical identity.** `cli.py` keyed the set on
`r.candidate`, the raw SMILES as emitted, so one molecule written two ways counted twice — in the
single column the Mol1 case is read on. It is now keyed on `mol_key(...).key`. **`attempts` still
counts every draw**: two draws of one molecule are two attempts and one proposal, and conflating
those would hide a degenerate sampler.

---

## 2. No scored number in this package is a benchmark result

Unchanged from v4 and still the most important section.

1. **The bundled `dry_run/` is fixture output.** Its manifest declares `"source": "fixture"`,
   every table renders as `[FIXTURE - NOT A REAL RESULT]`, and the molecules are synthetic and
   deliberately not drawn from the corpus. The *machinery* is real — every figure was computed by
   the same functions that will score a real model — but the inputs are mock. This includes the
   geometry: the T5 `c3`/`c4` rates come from a committed pose fixture whose anchor sulfur was
   *placed analytically* at a stated distance and angle. It is a wiring and arithmetic test of the
   cascade, not a measurement of any pose predictor. It now also includes the pocket panel and the
   retrospective programme: `mock_retrospective_fgfr4` is a **fixture standing in for the FGFR4
   retrospective panel**, not FGFR4 data (see §9).

2. **Both rule-baseline vocabularies are `provenance.is_frozen: false`.** Unchanged.
   `baselines/READINESS.md` and `baselines/exclusions.py` both state it: *"provenance.is_frozen is
   False and no scored rule-baseline number may be published."*

3. **The C3/C4 geometry thresholds remain PROVISIONAL.** The 1.60–1.95 Å bonded C–S window is the
   provisional default with the legacy 1.70–1.95 Å window retained for sensitivity; pre-reaction
   geometry is scored on its own track and never shares a threshold with bonded-adduct geometry;
   and **specificity has still not been established** — positive reference structures demonstrate
   sensitivity only, and negative/decoy controls are outstanding. The identity gate added in v5
   narrows *what* gets scored; it does not validate the thresholds. A covalent bond imposed during
   complex construction still never earns productive geometry.

---

## 3. Measured test scope — every number with the command behind it

Run from the unpacked package root, `quris` environment, CPU only.

| scope | command | result |
|---|---|---|
| full bundled suite | `python -m pytest tests/sarsmith_eval -q` | **853 passed, 10 skipped** |
| reviewer's v4 file (byte-identical) | `python -m pytest -q test_covalentformer_v4_review.py` | **6 passed** |
| reviewer's 7 (byte-identical) | `python -m pytest tests/sarsmith_eval/test_v2_cli_independent.py -q` | **7 passed** |
| v3-review findings | `python -m pytest tests/sarsmith_eval/test_v4_review.py -q` | **30 passed** |
| v4-review findings | `python -m pytest tests/sarsmith_eval/test_v5_review.py -q` | **69 passed** |
| v5-review findings | `python -m pytest tests/sarsmith_eval/test_v6_review.py -q` | **21 passed** |
| v7 prefix reporting | `python -m pytest tests/sarsmith_eval/test_v7_review.py -q` | **20 passed** |
| prefixes exercised, not gated | `python bin/probe_prefixes_exercised.py` | T2 **[1, 3, 5]**, T5 **[1, 3, 5]**, exit **0** |
| the same probe, v6 tree (recorded) | same command, run in an unpacked v6 package | T2 **[]**, T5 **[]**, exit **1** |
| dry run, twice | `python bin/eval_dry_run.py --out A; ... --out B; diff -r A B` | empty |
| dry run vs committed | `diff -r A dry_run` | empty |
| developer paths | `grep -rn "/Users/" . --exclude=README.md --exclude=MANIFEST.md` | **no output** |

`bin/probe_prefixes_exercised.py` is the diagnostic that found the v7 defect, kept as the
regression's red state. It is not a unit test on purpose: it declares a nested grid on the
shipped fixture, runs the real CLI, and asks the REPORT what it computed, because a grid
that is checked and then discarded looks correct in the source. It exits 1 when any
declared prefix was only gated, so it reads as a check as well as a record.

**What the 10 skips are, honestly:** the `test_reference_adapter.py` exact-count regressions,
which require the full frozen reference corpus. That corpus is a large dataset and is deliberately
not bundled. They are skipped, not passing, and they were skipped in v3 and v4 as well.

**What "853 passed" does not mean.** It is the bundled suite only. It does not cover the frozen
reference corpus (above), it does not cover any GPU or network path, and no test in it evaluates a
model: every figure it checks is computed from fixtures.

Both delivered reviewer files are byte-identical to what was handed over:

```
diff <delivered>/test_covalentformer_v2_cli.py  tests/sarsmith_eval/test_v2_cli_independent.py
diff <delivered>/test_covalentformer_v4_review.py  ./test_covalentformer_v4_review.py
```

Both are empty.

**On the two excluded files.** `README.md` §8 and this file's §3 each quote the search string
`"/Users/"` while documenting the check, so a bare `grep -rn "/Users/" .` reports exactly two hits,
both of which are the documentation of the grep itself. They are the only two files in the package
that contain the string. No source file, test, fixture, manifest or dry-run artifact carries a
developer-home path, and where this file must refer to a repository path it abbreviates.

---

## 4. T4: two explicitly separate protocols

`programs/historical.py` now carries `PROTOCOL_CHRONOLOGICAL` ("chronological_replay") and
`PROTOCOL_RETROSPECTIVE` ("retrospective_analogue_recovery"), and T4 carries a `protocol` column.

| | chronological replay | retrospective analogue recovery |
|---|---|---|
| cutoff | `as_of`, **mandatory** | none; declaring one is **refused** |
| categories | known, future, improved, unsuccessful, unknown | improved, unsuccessful, unknown |
| dates | the experiment | **not read, not required, not inferred** |
| chronological cells in T4 | measured | `--` (absent, **not** `0`) |
| `evidence_coverage` (dated refs) | measured | `--` (a chronological diagnostic) |

**Chronology is never manufactured.** A chronological step with no `as_of` is refused with a
message naming the retrospective protocol as the alternative; the retrospective path **never falls
back** to the chronological one. Nothing derives an order from list position, file order or
identifier. Asking a retrospective step for a `known` or `future` score raises `ProgrammeError`
rather than returning `0`, because `n_future = 0` would assert that nothing was published after a
cutoff the run never had. The two protocols cannot share a programme row: `cli.py` refuses a card
whose steps disagree, since the chronological counts would otherwise be summed over steps that
have no chronology.

**Support compounds are excluded from recovery references**, under *both* protocols. A reference
carrying `"support": true` is served to the model as context, so it is held out of
`recovery_references()` and therefore out of every category, and counted in the new
`n_support_excluded` column. Scoring recovery of a compound the model was shown measures
transcription — the set-level form of the echo failure this corpus has already produced once.

The committed dry run exercises **both** protocols (`T4` has rows with each `protocol` value), and
the retrospective fixture includes a censored readout (`>10` against 100 at 2×) that lands in
`n_unknown`, so §1's fix and §4's protocol are demonstrated together.

---

## 5. The pocket intervention experiment

MaxTan is **kept and demoted to secondary**, labelled `[secondary MaxTan]` in every row it
appears in. The reason is in the code and in the table footer: MaxTan cannot distinguish the
*direction* of an edit, and the measured pocket ablation on this corpus moves it by about
**0.013 Tc** against the true_b noise floor. A scorer that cannot tell "grew" from "shrank" cannot
test the claim that a pocket tells the model which way to edit, however sensitive it is.

The five approved components, all in `interventions/pocket.py`:

1. **Approved directional edit predicates.** Fourteen frozen predicates over seven descriptors
   (HBD, HBA, cLogP, TPSA, heavy atoms, halogens, aromatic rings), each with a signed minimum
   effect size, and each one half of an **explicit opposed pair** (`OPPOSED_PREDICATES`, asserted
   total at import). The opposed arm is what separates direction from monotonicity: a generator
   that makes every molecule larger scores 1.0 on `grow_into_pocket` with no pocket information at
   all. Each query declares its `approved_edit` with a mandatory `prespecified_on` date — the same
   rule the improvement criterion already carried, because a direction chosen after seeing which
   way the arms moved describes the output instead of testing it. An echo returns `None`, not
   `False`: an echo is no edit, not an edit in the wrong direction.
2. **Appropriate unique edits per attempt.** `EditYield` counts attempts (scheduled), returned,
   unique edits (canonical identity), appropriate, opposed, undecidable and echoes separately.
   The rate divides appropriate unique edits by the **scheduled** attempts, never by what came
   back: a method that returns 3 of 50 draws produced 3 edits out of 50 chances. `pocket_experiment`
   must now declare `scheduled_attempts` explicitly — it is **not** the same number as `budget`
   (the MaxTan prefix K), and defaulting one to the other would rescale every rate in the panel.
3. **Consensus-versus-absent gain** — `consensus_geometry` against `pocket_omitted`. This needed a
   new pairing function: v4's `paired_arms` pairs everything against `pocket_given` and cannot
   express a contrast whose control is "no pocket". It is the prospective question, since
   prospective use never has a crystal, and it is explicitly *not* the crystal-versus-nothing
   comparison.
4. **Alternative-pose robustness** — `alternative_pose` against `pocket_given`. Near zero means
   the result survives a different plausible pose of the *same* pocket; a large magnitude either
   way means the measurement reads the pose, and the other contrasts inherit that instability.
5. **Counterfactual redirection** — `counterfactual_pocket` against `pocket_given`, reported both
   as the paired difference in approved-edit yield and as `edit_set_redirection`
   (1 − Jaccard of the proposed edit sets): whether the wrong protein changes *which* edits are
   proposed, not merely whether a similarity falls.

**Paired uncertainty** (`paired_contrast`): bootstrap CI plus sign-flip permutation over the
matched per-query differences. Paired because the arms are matched by construction — same query,
same parent, same budget, one input changed. An unpaired interval would be wider than the design
earns, and here that matters in the direction that hurts: a **null is the expected result on this
corpus** and has to stay reportable as a null rather than as lack of power. Fewer than two pairs
yields **no interval at all** rather than a point estimate dressed as one.

**Eligible case counts** travel with every contrast: `n_arms_paired`, `n_eligible`,
`n_ineligible_no_predicate`, `n_unscored`, plus panel-level `n_eligible_queries` /
`n_ineligible_queries` / `ineligible_queries`. Unscoreable queries are **counted, not dropped** —
a contrast computed on the three queries that happened to carry a predicate, printed beside a
subset of forty, is a different experiment. An arm with no asset has **no pairs and a `None`
effect**, reported as an unavailable arm rather than as a measured zero.

**The falsification verdict now rests on the directional panel**, not on two MaxTan deltas 0.013 Tc
apart. `falsification_from_panel` reads the counterfactual contrast's own paired interval: an
interval containing zero is `not_reading_pocket`; no interval at all is `unavailable`, which is a
statement about the subset and never a verdict. The v4 MaxTan verdict is retained beside it as
`falsification_maxtan_secondary`. The three contrasts are **never averaged into one "pocket
effect"**: one of them decides whether the other two may be believed, and averaging would let the
falsification arm be outvoted by the arms it governs.

---

## 6. Enforced production schedules

`src/sarsmith_eval/profiles.py`. These values close v4's open question: v4's
`cli.py::_prefix_budgets` was built to enforce membership in "the approved prefix budgets" and had
nothing to enforce, because no grid was documented anywhere in the repository.

| experiment | profile key | scheduled attempts | prefixes | seeds |
|---|---|---|---|---|
| T1/T2 literature | `literature` | 50 | 1, 10, 50 | 1 |
| T3 interventions | `interventions` | 50 | 50 | **3 matched** |
| T4 historical | `historical` | 100 | 10, 50, 100 | 1 |
| FGFR4 pilot | `fgfr4_pilot` | 100 | 1, 10, 50, 100 | 1 |
| T5 ZAP70 | `mol1_zap70` | 1024 | 1, 10, 50, 100, 256, 512, 1024 | 1 |

* **Declared, never guessed.** Each manifest declares `profile: "production" | "fixture"`.
  `source: "real"` with a fixture profile is **refused**: a real run on fixture budgets is a result
  nobody can compare to anything. Fixtures stay small and deterministic, which is what lets this
  package run on a laptop in a clean directory.
* **Rejected, not clamped.** A wrong production schedule raises `ProfileError` listing **every**
  mismatch at once, not just the first. Truncating silently relabels the result at a budget nobody
  asked for.
* **Nesting and achievability apply under every profile, fixtures included**, because they are
  properties of what a prefix means. This caught a real defect in our own fixture while it was
  being written: the pocket block declared a MaxTan prefix of 5 against 3 scheduled attempts.
* **A prefix is the first N of ONE ordered stream.** `assert_single_ordered_stream` refuses
  evidence supplying a separate candidate list per K (`generated_at_10`, `candidates_k50`, …).
  Separate runs per budget make Hit@K non-monotone in K — @10 could beat @50 — and turn every
  incremental-hits figure into a comparison of two samples rather than a measure of what the extra
  attempts bought.
* **Three matched seeds** on T3 means the *same* seeds across conditions, so the arms differ by the
  intervention and not by their sampling. Seeds are a **column, never a denominator**: three seeds
  on one query remain an n of one query.

**T5 pinned.** v5 shipped the T5 grid as `PREFIXES_UNPINNED = None` because the ruling then said
"as previously specified" and no prior specification existed in the package; inventing a ladder
would have put an unapproved number in a results table. The seven prefixes have since been given
and are now `ZAP70_PREFIXES`. §13 states exactly how far "prefix of one ordered stream" is
enforced for each schedule, including the one place it is enforced by declaration rather than by
construction.

---

## 7. T3a / T3b

T3 is now reported as **two named subpanels**, each rendering separately with its own columns and
its own caveats: **T3a reasoning** (a disturbed prompt) and **T3b pocket** (a substituted
structural input). They are never pooled with each other, and neither is ever pooled into the
primary results in T1/T2.

The substantive fix is the denominators. v4's T3 had **one column called `n`**: on a case row it
meant scheduled attempts per condition, on a pocket row it meant matched query pairs, and nothing
in the table said which. There are now three named columns, present on both subpanels and meaning
the same thing in each:

* `scheduled_attempts` — draws the schedule called for, per condition. The denominator of every
  yield; never what came back.
* `matched_queries` — query-level pairs that survived matching; the unit the paired interval is
  computed over.
* `seeds` — matched generation seeds per condition.

**Why T3 remains ONE top-level table.** Both delivered reviewer files index the report's table
list **by position** — the v4 file reads `t[4]` for T4 and `t[5]` for T5. Promoting T3a and T3b to
top-level tables would insert a sixth entry before T4 and silently repoint those indices at T3b and
T4, so assertions about T4 and T5 would be evaluated against the wrong tables and could pass or
fail for reasons unrelated to what they test. `Table` therefore gained a `subpanels` field: T3
renders its two subpanels beneath its own heading, `report.json` exposes them under
`tables[3]["subpanels"]`, and `["T0","T1","T2","T3","T4","T5"]` is unchanged. A test in
`test_v5_review.py` pins that ordering explicitly so the hazard cannot be reintroduced silently.
If the ruling intends two top-level tables, say so and both reviewer files need their indices
updated in the same change.

---

## 8. Assertions that changed, and what was preserved

Two tests in `tests/sarsmith_eval/test_v4_review.py` were retargeted. Neither claim was
weakened; both were re-pointed at the structure the ruling created.

1. `test_pocket_effects_are_computed_from_the_arm_predictions` — the pocket rows moved from T3 into
   the T3b subpanel and MaxTan became secondary, so the row is read as
   `[secondary MaxTan] pocket_omitted` and the columns are `matched_queries` and
   `appropriate_edits_control/arm` rather than `n` and `matched_yield/crossed_yield`. **The claim
   is identical**: both queries are paired, and the real pocket recovered the reference while the
   omitted arm did not — a measured difference, computed from the candidates.
2. `test_the_falsification_verdict_is_computed_not_declared` — reads
   `derived_sections["T3b"]` instead of `["T3_pocket"]`, and asserts the computed `contrasts` **and**
   that the secondary MaxTan effects are still recorded. Strictly more than it asserted before.

One test was **added** to the same file (`test_the_primary_pocket_measure_is_the_directional_edit_panel`),
pinning that the primary rows are the three directional contrasts and that eligible counts travel
with each.

No assertion in either byte-identical reviewer file was touched. `test_v2_cli_independent.py`
survives the T3 change untouched because it indexes `tables[0..2]` (T0–T2) and otherwise scans all
tables generically.

**A defect the new checks caught in our own fixture**, recorded because it is the kind of thing
this package exists to surface: the first version of the dry-run pocket block declared
`scheduled_attempts: 3` against a MaxTan prefix `budget: 5`. The profile check refused it — a
metric labelled @5 cannot be computed over 3 attempts.

---

## 9. What is NOT in this package, and what blocks it

* **The real FGFR4 retrospective card.** The protocol is implemented and demonstrated end to end,
  but on a fixture (`mock_retrospective_fgfr4`) with synthetic molecules. What is missing is the
  card itself: the FGFR4 analogues, their measurements, their assay contexts, and the designation
  of which compounds are support. Nothing in the evaluation code blocks it; it is data.
* **The T5 prefix grid** (§6).
* **C3/C4 specificity.** Negative and decoy controls are still outstanding, and the thresholds stay
  provisional with the legacy window retained for sensitivity (§2.3).
* **The frozen reference corpus**, hence the 10 skips (§3).
* **Any evaluation of a model.** No real predictions are scored anywhere in this package.

---

## 10. Standing constraints — checked, not assumed

* Scoring population from the scheduled query × method × condition × seed manifest; a wholly
  missing query contributes K failures and stays in the denominator; `unsupported` is held out and
  is never a miss. Per-cell reconciliation retained, with the sum of deficits.
* Aggregation stays separated by method, checkpoint, mode, split, condition, budget and seed
  grouping. Intervention rows carry `result_class` and are never pooled into primary results —
  now stated on T3 and on both subpanels.
* Mixed-checkpoint prediction streams rejected (`assert_single_checkpoint`).
* Reference isolation by paper, episode and target; accidental merging fails loudly; explicitly
  requested aggregation still allowed.
* Budgets rejected, not clamped (§6).
* T3–T5 are derived from artifacts through reproducible scoring functions; the dry run demonstrates
  all five tables end to end and is byte-reproducible across two runs.
* `NA ≠ zero`, `UNSCORED ≠ FAILED`. v5 adds two cases of this: the retrospective protocol's
  chronological cells render `--` rather than `0`, and a mismatched pose is UNSCORED with its own
  counter rather than FAILED or passed.
* Evidence-origin field stays downstream; the extraction contract is untouched by this package.

---

## 11. FIX 1 — the production budget gate now reaches every task

**Reproduced on the v5 tree first.** Dry-run manifest with `source: "real"`, `profile:
"production"`, programme and pocket blocks removed:

```
blocks left: ['case_scores', 'mol1']
scheduled: {'m_echo': 10, 'm_full': 10, 'm_partial': 10}   budget: 5
case n_attempts_per_condition: 5   seeds: 1
mol1 method candidate counts: [5, 3]
-> ACCEPTED, tables T0 T1 T2 T3 T5 written, no profile violation reported
```

T4 refused correctly in the same tree, which is what identified this as a wiring gap rather than a
missing check: `check_profile` was reachable only through `_prefix_budgets` (T4) and
`_pocket_from_evidence` (T3b).

Every task now routes through one `cli.py::_check_task_profile`, including the two that already
worked. Routing them all through a single function is the part that matters — it is what stops the
next task being added without a gate.

| task | profile key | where the gate fires | what it checks |
|---|---|---|---|
| T1/T2 literature | `literature` | `run()`, over the distinct per-cell budgets | 50 attempts, prefixes 1/10/50 |
| T3a reasoning | `interventions` | `_case_rows_from_evidence`, per case | 50 attempts, prefix 50, 3 matched seeds |
| T3b pocket | `interventions` | `_pocket_from_evidence` | 50 attempts, prefix 50, 3 matched seeds |
| T4 historical / FGFR4 | `historical` / `fgfr4_pilot` | `_prefix_budgets`, per programme | 100 attempts, 10/50/100 or 1/10/50/100 |
| T5 Mol1 | `mol1_zap70` | `_mol1_rows_from_evidence` | 1024 attempts, seven prefixes |

The literature check runs over **every distinct per-cell budget**, not a global total, so a
manifest cannot pass by averaging a short cell against a long one — the same reason the per-cell
reconciliation exists.

T5 additionally refuses a method that returns **more candidates than it was budgeted**. That check
is profile-independent: the budget is what was asked for and the candidates are what was
delivered, and a delivery beyond the budget counted in would make a short method read as complete.

**The gate keys on the declared profile, never on the size of the run.** "Enforce these in
production profiles while allowing small deterministic fixtures" means a two-attempt fixture stays
legal under `profile: "fixture"` and the identical evidence is refused under `profile:
"production"` with one field changed. There is a test that does exactly that — same manifest, same
candidates, one field — because it is the whole shape of the gate. Nesting and achievability
(`k <= scheduled_attempts`) are checked under **both** profiles, because they are properties of
what a prefix means rather than of how large the run was.

One regression test per task asserts the under-budget production manifest is REFUSED, mirroring
T4's, plus a test that a fully legal production manifest is still accepted — the gate has to refuse
the wrong schedule, not every schedule.

---

## 12. FIX 2 — support exclusion is per MOLECULE, task-wide, on canonical identity

**Reproduced on the v5 tree first.** An improved retrospective reference duplicated, with only the
duplicate marked `support: true`:

```
v5:  recovery_references: ['c1cc(F)c(CC(=O)N)cc1', 'CCOc1ccc(CC(=O)N)cc1']
     improved hit on a support molecule: True    <- perfect recovery of a held-out compound
     with the duplicate spelled 'NC(=O)Cc1ccccc1F' (same molecule): still True

v6:  recovery_references: ['CCOc1ccc(CC(=O)N)cc1']
     improved hit on a support molecule: None    <- nothing to recover
     alias spelling: None
```

The v5 exclusion was `[r for r in references if not r.get("support")]` — per record. A card
genuinely does carry one compound under several measurement records, so the duplicate row looks
innocuous, which is what made this quiet.

**Resolution chosen: exclude the molecule globally within the task.** `build_steps` collects the
canonical key of every molecule marked `support` across **all steps** of the programme card before
any step is built, and `recovery_references()` drops any record whose key is in that set.
Canonicalisation is `molkey.mol_key` — the same one the cascade's pose-identity check and the echo
check already use, so there is one standardisation policy rather than three.

**Why global exclusion rather than rejecting a conflicting card** — the other acceptable
resolution. `support` is a claim about what the model was *shown*. If any record of compound X was
served, the model saw compound X, whatever the other records say. Exclusion is therefore not merely
the safe reading but the logically correct one, and it keeps working on the legitimate card shape
where one compound carries two measurement records of which only one is served; rejecting would
hard-stop a well-formed card. The failure mode of excluding is a slightly smaller reference set,
visibly counted. The failure mode of not excluding is a shown compound inflating the headline
recovery number.

**The conflict is counted, not hidden.** `ProgrammeStep.support_conflicts()` returns the records
that are not themselves marked support but whose molecule is; T4 carries
`n_support_identity_conflicts` beside `n_support_excluded`, and the per-step detail lists the
SMILES. A reader can therefore tell a card with several measurement records from a card with a
duplication bug, which a silently smaller reference set would not let them do.

Scope is the **programme card**, i.e. the task: a molecule served at one decision point cannot
become a recovery target at another. It holds under both protocols — there is a test for the
chronological path as well as the retrospective one. The committed dry run exercises it: the
retrospective row reports `n_support_excluded 1`, `n_support_identity_conflicts 1`, from a fixture
carrying the support compound a second time under a different spelling.

A recovered-nothing reference set now yields `hit = None`, not `False`. There is nothing to
recover, which is not a failure to recover.

---

## 13. Is every prefix a prefix of ONE ordered stream? — the honest audit

The claim is that Hit@10 and Hit@50 are the same generation run cut at two points, never two runs.
Stated per schedule, by mechanism rather than by assertion.

**One mechanism does the cutting.** `scoring/metrics.py::AttemptStream.prefix(k)` is
`return self.attempts[:k]` — a single ordered list, sliced. `unique_non_parent(stream, k)` is the
only entry point to U_K, and it consumes `stream.prefix(k)`. There is no code path that builds a
different attempt list per K.

| schedule | how a prefix is taken | enforced by |
|---|---|---|
| T1/T2 literature | `AttemptStream.prefix(k)` over the cell's attempts, ordered by `attempt_index` | construction |
| T3b pocket | `max_tan_at_k` → `unique_non_parent(stream, k)` → `prefix(k)` | construction |
| T4 / FGFR4 | `score_step` does `list(generated)[:k]` on the step's one `generated` list | construction |
| T3a reasoning | prefix **equals** the schedule (50 = 50), so there is nothing to cut | identity |
| T5 Mol1 | `AttemptStream.prefix(k)` over the method's ordered candidates (`_mol1_prefix_row`) | construction |

**T1/T2** additionally rests on the attempts within a cell being a well-ordered stream, and that is
checked: `assert_unique_attempts` refuses a repeated `(cell, attempt_index)`, and `reconcile_cells`
raises `ScheduleError` when an index falls outside its own cell's budget. So the indices within a
cell are unique and in range, and the prefix is the first K of them.

**T3a** does not truncate at all, and should not: `p_family(..., n_attempts)` uses `n_attempts`
purely as the *denominator* of p(family | condition), and the interventions profile's only prefix
is 50, which is its schedule. There is no second K, so there is nothing that could be a separate
run.

**T5 was the one place the guarantee was weaker. v7 closed it, and so did T1/T2 — which had the
same gap and had not been recorded.** What v6 said here was: T5 renders one row over the full
candidate list, `_mol1_rows_from_evidence` iterates `cands` with no slice, no T5 metric is
labelled @K, so the seven prefixes are enforced as *declared* and not *exercised*. That was
accurate, and nothing was mislabelled by it — there was no @K in T5 to be wrong.

Checking it then turned up the same defect one table over, in the schedule this section had
listed as enforced "by construction". **T1/T2 cut its stream at one K, not three.** `cli.py` built
`lit_prefixes` from the manifest's `k_values`, handed it to `_check_task_profile`, and handed it
to nothing else; scoring took a single scalar `budget`. The row above was true of
`AttemptStream.prefix(k)` — the mechanism was right — but only one K ever reached it. Measured on
the v6 tree by giving the shipped dry-run fixture a nested grid of its own:

    T2  declared k_values : [1, 3, 5]
        title             : Historical literature recovery at k=5
        DISTINCT K COMPUTED: []
    T5  declared k_values : [1, 3, 5]
        DISTINCT K COMPUTED: []

Read the two T2 lines together. v6 *did* compute one recovery result and titled it correctly, `at
k=5`; the distinct-K count is empty because no T2 row carried a per-row `@K` label at all, and a
per-row label is what has to exist for three results to be distinguishable. The first version of
this probe counted K off `notes.budget` and printed `[5]` — the more flattering of the two
numbers, since it reports that the budget was recorded rather than that the grid was reported at.
Either way the finding is identical: of 1, 3 and 5, exactly one was computed.

So the budget gate proved both schedules were *declared* correctly, and nothing proved recovery
was *computed* at each K. The probe ships as `bin/probe_prefixes_exercised.py` and the figures
above are what it prints on the v6 tree, where it exits 1; here it prints `[1, 3, 5]` for both and
exits 0. The red state is reproducible rather than quoted. Both are now computed:

* **T5** reports one row per method per prefix, in the `T5-prefix` subpanel beneath T5 — a
  subpanel, not a sixth top-level table, because two reviewer test files index the table list by
  position. The whole-stream row is preserved above it and remains the headline result; the
  largest prefix reproduces it by construction.
* **T1/T2** computes recovery at every declared prefix, one row per group per K, with `k` as the
  first column. T0 and T1 stay at the primary budget: their quality columns are properties of the
  delivered run against its schedule, not recovery figures.

Both slice through `AttemptStream.prefix(k)` and nothing else, so there is still exactly one
slicing mechanism in the package. **No prefix causes a generation, a docking or a cofold.** T5
slices candidates already scored; T1/T2 rescores attempts already in the prediction file.

Two things the per-prefix rows are careful about, because slicing is where they get lost:

* **Unscored is not failed, at every K.** Each T5 prefix row carries `n_unscored` beside
  `n_failed`, and `n_qualified + n_failed + n_unscored = n_attempts` is asserted per row. Merging
  the two would report a pass rate about a population that does not exist, and it would flatter.
* **A prefix above what was delivered says so.** `n_delivered_short_of_k` is true where the method
  returned fewer candidates than K; the row is computed over what arrived and `n_attempts` states
  it. The dry run exercises this case deliberately (`m_echo` returns 3 against a top prefix of 5).

**Across all five schedules** the largest prefix equals the scheduled attempts (asserted in a
test). A grid whose top prefix fell short of its schedule would mean attempts were generated and
then never scored at any reported K.

**What none of this can prove.** The code can enforce that evidence *arrives* as one ordered list
per cell, and `assert_single_ordered_stream` refuses the shapes a per-budget run would arrive in
(`generated_at_10`, `candidates_k50`, …). It cannot prove that list was produced by one generation
call rather than concatenated from two. That guarantee lives in whatever writes the prediction
stream, and the evaluator can only refuse the shapes that advertise a violation.

## SARsmith-12K v1 and historical replay v1.1 · 28 December 2026

The official split adapter is `splits/sarsmith12k.py`. It verifies both historical source hashes, the complete proxy filter and all partition counts. Preserve publication assignments. Validation is for model selection, early stopping and diagnostics. Only the 520 test queries are eligible for future comparative generation, once model selection and the analysis protocol are frozen. The current configuration is sealed. E1Dev and E2Dev accept replay of existing outputs only.

Run `experiments/sarsmith_takeover/evaluation/prepare12k.py` with the project interpreter and src on PYTHONPATH for the locked draft schedule. The suite writes separate partition manifests, with no generation or scoring. The audit-only exposure universe extends `references/build.py` and uses `audit/corpus.py`. Direct references come from complete records. Episode and paper sets include resolved non-null, non-quarantined products, with parent copies removed. Overlap is evaluated in both pair directions independently. The shared draft mask removes a query with any such match. Report molecule and single-cut edit overlap separately. Never use this mask to choose training configurations.

### Retrospective v1.1

The CPU driver `bash experiments/sarsmith_takeover/evaluation/replay.sh` joins the recovered local audit tree and scored outputs for this campaign. Use `--refresh-historical` to recreate the prior panels and diagnostics from stored attempts. These adapters use the v9_3_1 readers, reference rules and reasoning instruments and the sarsmith_eval scoring, attribution, parsing and baseline packages. No paid judging or model inference is involved.

* Preserve directed isomeric identity and historical RDKit-parseable recovery. Also report connected-only hits and quality via score_query, and reference MaxTan via scoring.maxtan. Parent-relative historical similarity remains a separate measure.
* Apply the same sole-candidate fallback to all language outputs. Reparse M0-Y traces, retaining the prior permissive stream in the archive. Prefixes never exceed a stream's own budget. E2Dev subsets use the original full episode universe. A direct-reference exclusion does not establish clean episode or paper targets.
* Use 10,000 publication-level paired bootstrap draws per panel, preserving the historical seed and percentile indexing. The batched implementation shares the same draws across endpoints. Treat intervals as exploratory.
* Extract hypothesis and strategy separately on matched prefixes. The historical joint-text controls are archived. Each chained plan contributes one text per field irrespective of product count. Structural abstentions are separate from contradictions. Directional single-cut edits require a larger retained core. Semantic validation and full execution judgments remain open.
* Treat the historical token-limit abort flags as a limitation on interpretation. Do not rerun historical generation. Check truncation on validation diagnostics before the sealed test release.
