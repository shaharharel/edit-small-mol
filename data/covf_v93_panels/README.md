# CovalentFormer v9.3 training and development panels

Built by `src/covalentformer_model/data/` from the D5K source tables. Rebuild with:

```
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate quris
PYTHONPATH=src:. python -m covalentformer_model.data.cli          # --fast skips fanout
```

The raw tables are never modified. Everything here is derived and reproducible from them
plus the seed 20261222.

## Read these first

| file | what it is |
|---|---|
| `RECONCILIATION.json` | every handoff target recomputed on this snapshot, with its delta and the definition used. Where a target has no published definition, **all** admissible readings are listed, not only the one that lands. |
| `INSPECTION_NOTES.md` | twelve records read by hand, written up — including the two defects that reading found in this package itself |
| `POPULATIONS.json` | BROAD and PROXY_FILTERED with per-reason exclusion counts, and the tiny adjudicated AUDITED view |
| `SPLITS.json` | split fractions, the group-component report, and every cross-partition overlap measurement |

## Training inputs (JSONL, `tasks.Record` key set)

| file | rows | for |
|---|---|---|
| `overfit_v1.jsonl` | 12 | the real-weight overfit gate |
| `matched_core_train_v1.jsonl` | 4,026 | the matched core, identical for M1 / M2 / M3-R / M3-M |
| `matched_core_dev_v1.jsonl` | 584 | held-out dev, publications disjoint from the train side |
| `dev_regression_v1.jsonl` | 24 | frozen dev-only regression panel |
| `DEV_QUERIES.json` | 16 | first scoring run; reference products live here and never in an input |
| `ONETOMANY_PANEL.json` | 12 groups | 6 real multi-reference groups + 6 matched single-answer controls |

`handwritten_*_v1.jsonl` are the training owner's stopgaps, written before these existed.
They are left in place untouched. One of them is still needed: see `ONETOMANY_PANEL.json`'s
report for the sub-gate the corpus could not supply.

## Diagnostics

`LOAD_DIAGNOSTICS.json` (input hashes, enum vocabularies, join match rates, engine
asymmetries) · `QUARANTINE.json` (the 31 proposed corrections, none applied, resolved onto
pair_uids) · `DISCLOSURE_CALIBRATION.json` (the proxy against the W4 panel, and why its
sensitivity is low) · `SHARED_CORE.json` (how often a "matched pair" shares a core) ·
`FANOUT.json` (prompt groups, plans, completions, weights, token percentiles) ·
`SPLIT_ASSIGNMENT.json` · `manifest.csv` (one row per pair, 49 columns, hashes only — no
text) · `PANEL_MANIFEST.json` (what was written, from what, when).

## Three things to carry with any number taken from here

1. **Splits are PROVISIONAL.** Seed 20261222, grouped by publication, 75/10/15 achieved
   at 0.7501 / 0.0999 / 0.1501. No component was broken to reach it.
2. **PROXY_FILTERED is not validated.** Every predicate is a mechanical proxy read off the
   extraction's own evidence columns. A quote match is not scientific validation, and
   `unknown` is kept as its own status rather than resolved either way.
3. **The held-out programmes are gone, not hidden.** FGFR4 and ZAP70 closures (11
   publications, 456 rows) are removed from every partition before keys, groups, splits or
   sampling — not placed in a test fold, because this phase has no test-fold access and a
   fold would be an access path rather than a guard.

## Which of these files are in git, and which you must regenerate

`data/` is gitignored, so every file here was force-added individually — and **the two largest
were not**, because committing 3.7 MB of training rows into the repo is the wrong trade. The
split is by size and it was implicit until someone noticed that the panel the primary matched
comparison runs on is one of the two:

| file | in git | why |
|---|---|---|
| every `*.json` artifact | yes | provenance, contracts and stamps; small |
| `dev_query_inputs_v1.jsonl` (4 KB) | yes | the model's input; the smoke config resolves it |
| `overfit_v1.jsonl`, `dev_regression_v1.jsonl` | yes | small, and gates run against them directly |
| **`matched_core_train_v1.jsonl` (3.2 MB)** | **no** | **regenerate before the matched comparison** |
| **`matched_core_dev_v1.jsonl` (511 KB)** | **no** | **regenerate with it** |

**To regenerate either:** `python -m covalentformer_model.data.panels --config configs/covf_dev_smoke.json`
(~5 min). The run rebuilds every artifact here, and the `*.json` files come back byte-identical
apart from `PANEL_MANIFEST.json`'s `generated`, `elapsed_seconds` and `git_rev` — so a dirty diff
on anything else after a rebuild means an input moved, not that the rebuild is noisy.

**Why this is written down rather than fixed by committing them.** A consumer cloning this repo
gets every panel except the two the primary comparison needs, and nothing in the tree says so: the
files are simply absent, which reads as "not built yet" rather than "deliberately not tracked".
That is the stale-artifact family one step out — not a file disagreeing with its generator, but a
file *absent* where a reader expects the set to be complete. An absence with no note is
indistinguishable from an omission.
