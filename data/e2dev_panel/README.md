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

## Files

| file | contents |
|---|---|
| `E2Dev_inputs.json` | 381 records: `inputs{parent_smiles, objective}` + `join_keys{query_id}`. **No reasoning, no references.** |
| `E2Dev_scoring_only.json` | per-query references, paper, engine, pair/episode uids, and the scoring-side `reasoning{hypothesis, strategy}` |
| `E2Dev_WATERFALL.json` | the waterfall above, the policies, and the series-unavailable record |

**Generation is parent and objective only.** `E2Dev_scoring_only.json` must never be rendered into
a prompt.
