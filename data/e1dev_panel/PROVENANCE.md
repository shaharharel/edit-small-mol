# E1Dev panel — supplied, and reproduced from our own sources

Supplied in `SARsmith_E1_handoff.zip`. **Do not trust these files because they were supplied;
they are kept because they were reproduced.**

## Reproduction check

`builder/build_panel.py data/covf_v93_panels <outdir>` was run against our own panel files:

| file | supplied vs rebuilt |
|---|---|
| `E1Dev_inputs.json` | **byte-identical** |
| `E1Dev_scoring_only.json` | **byte-identical** |
| `panel_stats.json` | differs in ONE field: `rdkit` |

The only difference is the RDKit version string — supplied `2026.09.3`, ours `2025.09.5`. Every
substantive field is identical: `split_papers`, `train`, `dev`, `panel`, `any_role_canonical_overlap`
and `excluded_groups`. **So the selection does not depend on the RDKit version across this gap** —
measured on this panel, which is not a general guarantee about canonicalisation across versions.

## Builder inputs match ours exactly

`panel_stats.json` records the hashes of the two files it was built from, and both are
byte-identical to the copies in `data/covf_v93_panels`:

```
matched_core_dev_v1.jsonl    b348436e36c23956fd9296211a84eec237e7125f18037ea6e725248c6c05e913
matched_core_train_v1.jsonl  00b506fc76c17a75cd9cc5f265661effb48e298e8dcf4617a91fdd202f21e6af
```

So the handoff's "if sources changed, reconcile membership and values by ID" branch does not apply.
`SHA256SUMS` verifies clean for all five supplied files.

## Which file goes where

* `supplied/E1Dev_inputs.json` — **generation workers get this and nothing else.** 46 records,
  `inputs` = `{objective, parent_smiles}`, `join_keys` a separate object. Only
  `inputs.parent_smiles` and `inputs.objective` may enter a prompt.
* `supplied/E1Dev_scoring_only.json` — **scoring side only.** 46 `e1_<hash>` query ids.

The nested `{inputs, join_keys}` shape makes the `paper_id` guarantee structural rather than
behavioural: a renderer reading `inputs` cannot reach a join key. `dev_query_inputs_v1.jsonl`
flattens them, which made it loadable and made the same guarantee depend on the renderer not
reading a field beside the ones it wants.

## Panel

46 queries · 46 papers · 121 pool queries · 295 references · 32 multi-reference ·
engines claude 32 / gpt 14. Splits 3,529 train / 470 validation / 706 sealed test.
Length-restricted: groups whose product, plan or joint targets exceed 192 / 256 / 384 tokens
including the end marker are excluded, and the excluded long cases are preserved in
`panel_stats.json` under `excluded_groups`. **A short alternative SMILES can exist — never claim a
chemical impossibility from token length alone.**

## My own "all 5 files OK" was measured somewhere this packet no longer is

I ran `shasum -a 256 -c SHA256SUMS` in the scratch directory where the five delivered files sat
together, reported "all 5 OK", and **then reorganised them into `supplied/` and `builder/` while
keeping the claim.** `START_HERE.md` I did not copy at all. So the manifest was not runnable as
shipped: an external reader following the handoff got **two FAILED lines and would reasonably read a
corrupt delivery.** Found by the training owner running `shasum -c` from inside `supplied/`, which I
had not done after moving anything.

**Measured where it was true, reported about where it now lives** — the same shape as my `174`.

**Fix, and why it is additive rather than a move.** `as_delivered/` now holds the delivery exactly
as shipped, all six files in one directory, and **its own manifest verifies in place**:

```
E1Dev_inputs.json: OK    E1Dev_scoring_only.json: OK    panel_stats.json: OK
START_HERE.md: OK        build_panel.py: OK
```

`supplied/` and `builder/` are left where they are **because a consumer adopted those paths after I
published them** — arm M0 is repointed at `supplied/E1Dev_inputs.json`. Moving a path a live
consumer just took up would be the stale-reference defect committed in the act of fixing a
provenance one. Content is identical across both; `build_panel.py` in `builder/` matches its listed
hash exactly.

## The paper-identity question is retired, not resolved

The supplied panel's `join_keys` carries **`query_id` only**, across all 46 records:

```
join_keys fields over 46 records : {'query_id': 46}
'paper_id' anywhere in the file  : False
'doc_' token anywhere            : False
```

So **the generation side cannot identify the paper because the identifier is not in the artifact at
any level**, and `e1_<hash>` does not encode `doc_NNNNN`. The R-arm's 85.4% channel is closed by
construction rather than by a renderer's discipline. **The flat-versus-nested argument applied only
to our own 16-query plumbing projection**, where the recommendation stands unchanged: stay flat,
keep the three independent pins, change nothing across owner boundaries.
