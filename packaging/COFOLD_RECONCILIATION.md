# v9.3 cofold reconciliation — global, 2026-12-25

**My previous report of "2,066 built / 1,727 remaining" was A ALONE and is withdrawn.** The global
figure is **3,668 of 3,793**, consistent with W2's 3,530 plus subsequent progress.

## 1. Global completed manifest identities

```
MANIFEST_v5.tsv distinct keys                  3,793   (md5 d78069b6394e1457a2e9ae11ec310a45)
GLOBAL UNION of all stores, distinct keys     39,882   (A + B + every data/ store)
  manifest keys BUILT somewhere                3,668   = 96.7%
  manifest keys NOT built anywhere               125
```

Held where:

| store | manifest keys |
|---|---|
| local `data/` stores (8 of them, unbounded find) | **3,665** |
| A100-B (pre-release predictions, still on disk) | 1,631 |
| A100-A | 2,057 |

**The local mirror is already near-complete** — 3,665 of 3,793. B holds 1,631 from before its
release, which my A-only count ignored entirely.

## 2. Currently queued identities, and what the "other ~480" are

```
A queue, distinct keys                         3,129
A pending (queued, not built on A)               525
  manifest keys                                   42
  NON-manifest keys                              483   <- the "~480"
```

**The 483 are the approved +494 expansion** (415 queued as chunk_800-841) plus earlier non-manifest
union jobs. They are not manifest identities, which is why `2,066 + 524` was meaningless.

**My "~2,590" was a category error: I added a queue count to a manifest count.** The correct
statement is `2,057 built on A + 42 manifest pending on A = 2,099 manifest identities reachable
from A's queue` — and that figure is irrelevant anyway, because the campaign is the global union.

## 3. Already-built complexes still queued

```
A pending that is already in the global union       3
A pending genuinely unbuilt anywhere              522
```

**Three duplicates.** No material GPU waste, so no queue surgery is warranted; removing three jobs
costs more risk than the ~18 GPU-minutes it saves.

## 4. Documented exclusions and genuinely unexplained missing identities

The 125 unbuilt manifest keys split:

```
queued on A, not yet built                        44   of which >1,400 aa: 27
neither built nor queued                          81
```

The 44 are expected: chunks run in increasing length order, so long jobs are simply last.

**The 81 are NOT explained by the documented exclusions.** By length band:

```
>1,400 aa          1
1,188-1,400 aa     3
<=1,187 aa        77   <- the band with a 99.5% attempted build rate
```

All 81 carry `role=parent`, spread across tiers 2-6. The documented exclusions are 52 oversized and
25 unqueueable mixture/salt SMILES; **only 1 of the 81 is oversized**, so at most the 25 salts could
apply. **At least 56 short, parent-role manifest identities are neither built, nor queued, nor
covered by a recorded exclusion.** Stated as arithmetic; not yet traced to a decision.

## 5. The approved +494 expansion

415 queued as chunk_800-841, 52 oversized, 25 unqueueable — unchanged, and the 415 sit inside the
483 non-manifest pending above.

## 6. D5K / E1 coverage of usable parent-target complexes — NOT COMPUTABLE, and why

**The cofold keys and the E1 training population share no join key.**

Cofold identity is `<LIGAND_CHEMBL>__<TARGET_CHEMBL>`. The matched E1 population
(`matched_core_train_v1.jsonl`, 3,911 connected products / 436 papers; dev 551 / 52) carries
`engine, episode_uid, hypothesis, objective, pair_uid, paper_id, parent_smiles, partition, plan_id,
product, strategy` — **no ChEMBL ligand id, no target id, no target assignment.** Measured: **zero
`CHEMBL` tokens in any v9.3 panel artifact.**

So a coverage figure for "quantitative + objective + hypothesis pairs with a usable complex" cannot
be derived from the artifacts we hold. Producing one would require either a parent-SMILES to
ChEMBL-ligand map or a paper to target assignment, and **the standing constraint forbids assigning
a target merely because a ligand was measured against that protein elsewhere.** A number built by
matching SMILES through a mapping we do not have would be the day's recurring error at campaign
scale: measured one population, reported about another.

**What would close it**, in increasing cost: (a) canonical-SMILES join between E1 parents and the
ligand SMILES behind built keys, which needs a ligand-id to SMILES table we do not currently hold
locally; (b) an explicit paper to target table for the 436 + 52 papers; (c) neither, and E1 proceeds
without pocket conditioning, which is what the approved E1 design already specifies
("Use pinned ChemDFM, official template, **no pocket**").

**On (c): E1 as approved does not consume complexes at all.** No E1 arm is blocked by cofold
coverage. The coverage question is about later pocket variants, which the roadmap places after the
sampler, partial-data and reasoning-intervention work.
