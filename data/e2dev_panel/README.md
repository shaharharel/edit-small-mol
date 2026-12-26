# E2Dev — goal-conditioned development evaluation panel

**381 queries · 1,379 references · 124 publications · 169 episodes.**
Built from **VALIDATION publications only**. The held-out test split is never read by the builder.
**E1Dev's 46 queries are UNCHANGED**; E2Dev is additive and is reported as its own panel.

Builder: `experiments/covalentformer/v9_3_1/build_e2dev.py`
Waterfall and metadata: `E2Dev_WATERFALL.json`

## Policies, stated here and in every table header

```
fingerprint   Morgan radius 2, 2048 bits, chirality ON   (matches scoring/metrics._fp)
scaffold      Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED
```

These two **deliberately disagree on stereo**: `MolToSmiles` preserves it while the fingerprint is
explicit about it. That mismatch is the 102-vs-97 scaffold discrepancy and is recorded rather than
reconciled. Every similarity figure is a **(fingerprint, aggregation, chirality) triple** — after
the 0.914 episode, where an undeclared fingerprint reversed a conclusion rather than a decimal.

## Eligibility waterfall

```
all pairs, both cohorts                      157,468   papers 4,833  episodes 25,902
paper assigned to VALIDATION                  14,010   papers   470  episodes  2,379
parent_smiles present                         13,404   papers   466
product_smiles present                        13,335   papers   465
structures_resolved == "1"                    13,335
null_edit == "0"                              13,271
use_structural == "1" (proxy filter)          13,001   papers   464  episodes  2,217
duplicate_status == "first"                   12,620
objective present                             10,202   papers   425  episodes  1,574
both RDKit-parseable / canonical parent!=prod 10,202
hypothesis AND strategy present  <- BINDING    1,379   papers   124  episodes    169
```

**`strategy` is the binding field by an order of magnitude.** This reproduces the corpus-side
manifest finding (strategy non-empty on 6,122 of 31,355 episodes) from a **different population
and a different instrument** — two routes, same binding field.

### Two populations, and the metric set forces the choice

```
GOAL-ONLY          (objective; reasoning optional)   2,973 queries over 425 publications
REASONING-COMPLETE (objective+hypothesis+strategy)     381 queries over 124 publications
```

E2Dev uses **reasoning-complete**, because reasoning-design alignment is a required metric and
cannot be computed without reasoning. 381 falls inside the 250–500 target **without relaxing any
filter**. The goal-only ceiling is published beside it so the cost of the reasoning requirement is
visible rather than implied.

## Continuity with E1Dev: 45 of 46, and the one exception named

**45 of E1Dev's 46 queries reappear in E2Dev**, which makes it very nearly a superset and
preserves longitudinal comparison. The exception:

```
query_id   e1_573ea9bf6ff32dfc
paper      doc_13735        cohort CF-v93-GPT-3K        n_references 1
parent     Cn1ccc2cc3c(cc21)CCN3C(=O)Nc1cccnc1
objective  "Seek a potentially metabolically more stable analogue with enhanced
            5-HT2C/5-HT2A selectivity."
```

**It is excluded by `duplicate_status == "first"`.** Its single row is marked `dup_in_batch`, so
the dedup stage drops it. It is **not** excluded for its result, and not for missing reasoning:
`structures_resolved="1"`, `null_edit="0"`, `use_structural="1"`, and **both hypothesis and
strategy are present**. **The same parent and the same publication remain in E2Dev** through the
`first` row of the same pair, which carries a differently-worded objective:

```
"Obtain potentially metabolically stable analogues to address the formation of a less
 potent, less selective N-demethylated metabolite."
```

So the query unit changes because the **objective wording** differs between the duplicate rows,
while the chemistry and the publication are retained.

> **Correction recorded against the author of this file.** The first diagnostic printed the verdict
> "absent because its episode carries no strategy text" — on the line directly below its own
> evidence that strategy was present 1 of 1. The verdict had been written into the script before
> its output was read. **A conclusion printed next to the evidence that refutes it is this
> project's most frequently repeated failure**, and proximity is what caught it again here.

## What is refused rather than supplied

- **Series recovery is UNOBTAINABLE, not zero.** No series or congeneric field exists in `pairs`,
  `episodes`, `papers` or `hypotheses` (all four checked). A manufactured series level would be an
  invented measurement. Report it as unobtainable.
- **The inputs carry `parent_smiles` and `objective` and nothing else**, enforced by a structural
  assertion on key sets in the builder and by `tests/test_e2dev_panel.py`.

## Query-level composition, which is NOT reference-level recovery

```
125 all-scaffold-preserving | 60 MIXED | 196 all-scaffold-changing | 0 undefined
reference-level same-scaffold share   465 of 1,379 = 33.7%     (E1Dev: 32.9%)
references per query   median 1, p90 9, max 54; 185 queries carry >= 2
```

**60 mixed queries** are exactly the population a closest-reference rule silently converts into
whichever kind its nearest reference happens to be. Both quantities are published for that reason.

## Baselines and the vocabulary they were built from

**Rules RAN.** There is no "provisional / not a benchmark" disclaimer on these numbers, because
that string existed to cover a leak and the leak does not exist.

```
arm                 vocabulary / checkpoint                       build partition
mol2mol             mol2mol_mmp.prior (REINVENT4)                 ChEMBL 28 (self-declared)
rules frequent_edit data/baselines/vocab_train_only_v3.json        TRAIN only, VERIFIED
rules random_edit   data/baselines/vocab_train_only_v3.json        TRAIN only, VERIFIED
parent null         n/a -- the do-nothing floor                    n/a
```

**The build partition is recorded here beside the scores**, the way the fingerprint and scaffold
policies are, so a reader never has to re-derive which partition a rules baseline came from.

**"TRAIN only" is VERIFIED from the mechanism, not read off the filename.** A partition string is
a self-declared label. The contributing papers were recovered from the transforms' own paper
support and each was looked up in `SPLIT_ASSIGNMENT`:

```
contributing papers   146
split membership      {'train': 146}        0 validation, 0 test
```

`run_e2dev_baselines.py` performs that check on **every** rules run and **refuses** when any
contributing paper is validation or test — the guard lives where the mistake would be made, not
in this file.

### Scope of the rules vocabulary: partition-correct, NOT coverage-complete

```
built from      3,887 pairs over   432 papers   (528 transforms, FGFR4 component excluded)
available      97,588 pairs over 3,490 training papers
```

This is a **scope statement, not a caveat**. The vocabulary is clean against a validation panel;
it is simply built from a subset of the training data available. The full rebuild would only
**enlarge** it (528 transforms, likely to several thousand) and is **owed and priced**: 97,588
mineable pairs at the miner's own recorded 9.4 s/pair is 10.6 days single-process, 1.1–1.3 days at
`n_jobs` 8–10.

> **Recorded against the author of this file**: that cost was measured, and accepted, *before*
> anyone listed `data/baselines/` — the directory this panel's own baseline outputs are written
> to — where `vocab_train_only_v3.json` already sat. **List the directory before pricing the
> build.** Third instance in one night of measuring the cost of not having something we had.

**mol2mol's `ChEMBL 28` is self-declared**: it comes from the checkpoint's own metadata
(`origina_data_source`). That is the model attesting its own training source — better provenance
than the paper attesting it, and still a **claim rather than a membership record**.

## Results: CPU baselines, all 381 queries

```
fingerprint: Morgan r=2, 2048 bits, chirality ON   scaffold: Bemis-Murcko, stereo PRESERVED
series recovery: UNOBTAINABLE      reasoning-design alignment: N/A for every arm below

arm              K=50   exact         scaffold       parMaxTan  parentNull  U_K  divers
mol2mol                 69/381 18.1%  180/381 47.2%   0.8154     0.7170      22   0.353
rules_frequent          20/381  5.2%  167/381 43.8%   0.8500     0.7170      17   0.308
rules_random            18/381  4.7%  168/381 44.1%   0.8475     0.7170      17   0.316
parent null (floor)          -              -         0.7170        -         -     -

streams exact at 50 attempts x 381 queries for all three arms
```

`align` is **N/A for all three because none has a reasoning channel** — structurally incapable,
not incoherent. **No trained arm has yet been run on this panel**, so E2Dev currently has a strong
reference arm and a floor and cannot yet say anything about the models the project evaluates.

### The power is the PANEL, not the method

**mol2mol beats both rule controls family-wise at every K from 5 upward, to p = 5.19e-9, with 8 of
15 paired McNemar tests surviving Bonferroni (alpha 3.33e-03).** The same contrast on 46 queries
could not have reached those thresholds. **This justifies the panel independently of any arm's
score.**

### A reproduced pattern: K=1 is where significance evaporates

```
E2Dev  mol2mol vs rules     K=1   p = 0.092 / 0.039   survives no correction
E1Dev  M1 vs matched frozen K=1   p = 0.0436          survives no correction
```

**Two panels, two budgets, the same place where significance disappears.** Recorded as a
reproduced pattern rather than a per-panel caveat.

### The rule priors are indistinguishable — a result about our own instrument

```
rules_frequent vs rules_random   K=1..50   1-3 discordant pairs   p = 0.50 .. 1.00
```

The transform prior — paper-support weighting against uniform sampling — is the **only** thing
that differs between these arms, so this is a direct test of the weighting and **it returns
nothing**. **Both arms are reported, and neither is quietly dropped**: "indistinguishable" is more
informative than a single arm with no comparison. Whether to retire one is a decision, not a
cleanup.

### The parent null, demonstrated rather than cited

**mol2mol's `parMaxTan` at K=1 is 0.6829 — BELOW the 0.7170 parent null — while both rule controls
sit at 0.85, well above it, and mol2mol recovers 3.5x more.** The rule vocabulary applies single
local substitutions, so its products stay nearer the parent than the references do. **Printed
without the null in the same row, 0.85 would rank the arms backwards.** This is the clearest
instance this project has produced of why the null travels in the cell.

## Files

| file | contents |
|---|---|
| `E2Dev_inputs.json` | 381 records: `inputs{parent_smiles, objective}` + `join_keys{query_id}`. **No reasoning, no references.** |
| `E2Dev_scoring_only.json` | per-query references, paper, engine, pair/episode uids, and the scoring-side `reasoning{hypothesis, strategy}` |
| `E2Dev_WATERFALL.json` | the waterfall above, the policies, and the series-unavailable record |

**Generation is parent and objective only.** `E2Dev_scoring_only.json` must never be rendered into
a prompt.
