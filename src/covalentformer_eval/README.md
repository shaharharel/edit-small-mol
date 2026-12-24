# CovalentFormer evaluation — review package v7

Everything below runs **from this extracted directory alone**. No repository checkout, no network,
no GPU, no credentials. Python 3.11 with `rdkit`, `numpy`, `pandas`, `pyarrow` and `pytest`; the
project's own environment is the conda env `quris`.

```
src/covalentformer_eval/   the evaluation library under review
tests/covalentformer_eval/ the test suite, including the independent reviewer's seven
                           (test_v2_cli_independent.py, byte-identical), the eight v3-review
                           findings (test_v4_review.py), the v4-review findings
                           (test_v5_review.py), the v5-review findings
                           (test_v6_review.py) and the v7 prefix-reporting tests
                           (test_v7_review.py)
test_covalentformer_v4_review.py
                           the independent reviewer's v4 file, BYTE-IDENTICAL as delivered
tests/covalentformer_eval/fixtures/
                           the committed C3/C4 pose fixture (1 KB molblock + its anchor geometry)
bin/eval_dry_run.py        regenerates dry_run/ end to end
bin/make_pose_fixtures.py  regenerates the pose fixture (deterministic, run once)
dry_run/                   committed dry-run artifacts (the reproducibility baseline)
sample_reference/          small parquet sample for the reference adapter tests
MANIFEST.md                what changed, which test pins it, and the measured counts
```

## 1. Run the test suite

```bash
cd <this directory>
python -m pytest tests/covalentformer_eval -q
```

`PYTHONPATH=src` is not required: `tests/covalentformer_eval/conftest.py` locates the package
root by walking up for `src/covalentformer_eval` and runs the suite from there, so the invocation
works from any working directory and in both layouts (repository and unpacked package).

Expected: **`853 passed, 10 skipped`**. The 10 skips are the `test_reference_adapter.py`
exact-count regressions, which require the full frozen reference corpus; that corpus is a large
dataset and is deliberately not bundled. MANIFEST.md §2 states every scope measured.

## 2. Run the independent reviewer's v4 file, exactly as delivered

```bash
python -m pytest -q test_covalentformer_v4_review.py
```

Expected: **`6 passed`**. This file is **byte-identical** to the delivered
`test_covalentformer_v4_review.py` — no assertion in it has been edited. Five of its six cases
failed against v4; MANIFEST.md §1 records the exact failure text each produced, and
`test_positive_controls` passed in v4 and still passes here.

## 3. Run only the independent reviewer's seven regressions

```bash
python -m pytest tests/covalentformer_eval/test_v2_cli_independent.py -q
```

Expected: `7 passed`. This file is still **byte-identical to the delivered
`test_covalentformer_v2_cli.py`** — no assertion in it has been edited, in v3 or in v4.

## 4. Run only the eight v3-review findings

```bash
python -m pytest tests/covalentformer_eval/test_v4_review.py -q
```

Expected: `30 passed`. Every one of these was written RED against the v3 tree and confirmed to
fail for the reviewer's stated reason before anything was changed; MANIFEST.md §3 records the
failure each produced then. One test in it was retargeted in v5 (the pocket rows moved into the
T3b subpanel and MaxTan became secondary) and one was added; MANIFEST.md §8 states both, with the
claim each still pins.

## 5. Run only the v4-review findings

```bash
python -m pytest tests/covalentformer_eval/test_v5_review.py -q
```

Expected: `69 passed`. These pin the four reviewer requirements plus the retrospective protocol,
the pocket panel, the production schedule table and the T3a/T3b split.

## 5b. Run only the v5-review findings

```bash
python -m pytest tests/covalentformer_eval/test_v6_review.py -q
```

Expected: `21 passed`. These pin the production budget gate on every task (one refusal test per
task), per-molecule support exclusion on canonical identity, and the seven pinned T5 prefixes.

## 6. Reproduce the dry run (all five tables, end to end)

```bash
python bin/eval_dry_run.py --out /tmp/dry_run_check
```

Expected tail:

```json
"tables": [ "T0", "T1", "T2", "T3", "T4", "T5" ]
```

followed by `*** FIXTURE INPUTS - NOT A REAL RESULT ***`.

Byte-for-byte reproducibility against the committed baseline:

```bash
python bin/eval_dry_run.py --out /tmp/dry_run_a
python bin/eval_dry_run.py --out /tmp/dry_run_b
diff -r /tmp/dry_run_a /tmp/dry_run_b && echo "reproducible"
diff -r /tmp/dry_run_a dry_run && echo "matches the committed baseline"
```

Both `diff`s are expected to be empty.

**New in v6:** the production budget gate fires for T1/T2, T3a and T5 as well as T4 and T3b;
support exclusion is per molecule and task-wide, with `n_support_identity_conflicts` in T4; the T5
prefix grid is pinned at 1/10/50/100/256/512/1024.

**From v5:** T3 renders as two named subpanels (T3a reasoning, T3b pocket) and the pocket
subpanel's primary measure is the approved directional edit predicates, with MaxTan labelled
`[secondary MaxTan]`; T4 carries a `protocol` column and shows both `chronological_replay` and
`retrospective_analogue_recovery` rows, the latter with `--` in every chronological cell; T5
carries `unscored_pose_mismatch` and `pose_adduct`.

**From v4:** the dry run exercises geometry. `dry_run/report.md` T5 shows `c3` and `c4` as
measured rates rather than `--`, with `unscored_no_pose` and `unscored_imposed_bond` carrying the
two different reasons a candidate can be unscored. T4 shows the four recovery categories
separately and labels every rate with the K it was computed at. T3 carries pocket rows computed
from per-arm candidates.

## 7. Run the CLI directly on your own inputs

```bash
python -m src.covalentformer_eval.cli \
    --predictions dry_run/mock_predictions.jsonl \
    --manifest    dry_run/manifest.json \
    --out         /tmp/report
```

`dry_run/manifest.json` is the worked example of the manifest schema, including the
`pocket_experiment` block (with its separately declared `scheduled_attempts` and per-query
`approved_edit`), the retrospective programme card, the measured programme references and the
inline Mol1 poses. The schema
is documented in the module docstring of `src/covalentformer_eval/cli.py`.

## 8. Check for machine-specific paths

```bash
grep -rn "/Users/" . --exclude=README.md --exclude=MANIFEST.md
```

Expected: **no output**. Those two files are excluded because each quotes the search string while
documenting this check; they are the only two files in the package that contain it. No source
file, test, fixture, manifest or dry-run artifact carries a developer-home path, and `MANIFEST.md`
abbreviates where it has to refer to a repository path.

## What the numbers in `dry_run/` are and are not

They are **fixtures**. `manifest.json` declares `"source": "fixture"`, every table is stamped
`[FIXTURE - NOT A REAL RESULT]`, and the report carries a banner. The molecules are synthetic and
deliberately not drawn from the corpus. The point of the dry run is that the *machinery* is real:
every figure was computed by the same functions that will score a real model.

See MANIFEST.md, "No scored number here is a benchmark result", for the separate and more
important reason that applies even to real inputs.
