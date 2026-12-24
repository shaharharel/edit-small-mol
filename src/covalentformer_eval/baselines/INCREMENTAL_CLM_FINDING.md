# incremental-CLM: do legitimate pretrained weights exist, or does the method need training?

**Question put on 2026-12-24:** "establish whether legitimate pretrained weights exist or whether
the published method requires programme-specific training. Do not substitute PPARG demonstration
weights. If training is required, give me the proposed protocol and cost."

**Answer: BOTH, and the second half is the one that matters.** No general pretrained prior is
published anywhere. And even with one, incremental-CLM could not be run as a drop-in generator over
this benchmark's queries, because the published method generates only *after* an incremental
fine-tune on a potency-ordered SAR **series** — it has no inference mode that consumes a single
parent SMILES. A download would not unblock it.

Everything below is established from the repository and its own code at the pinned revision, not
from a handoff or from the paper's prose.

---

## 1. No general prior is published

| Evidence | Where it was checked |
|---|---|
| The clone's **entire git history** has ever added exactly **11 `.h5` files**, all under `example_workspace/`. | `git log --all --diff-filter=A --name-only` in `data/baselines_src/incremental-clm` |
| The **single GitHub release** (`AkMerk/incremental-clm` `v0.1.0`, titled *"Release for Zenodo"*) carries **zero assets**. It is a source snapshot for minting a DOI, not weights. | `gh api repos/AkMerk/incremental-clm/releases` |
| The README contains **no Zenodo DOI, no figshare link and no model-download step**. Pretraining is *step 4 of the pipeline* (`ift pretrain train`) — the user trains the prior. | `README.md` §4 |
| **Provenance correction:** the repo URL recorded in `adapters/sequence_based.py` was `ETHmodlab/incremental-clm`, which **404s**. The real repository is `AkMerk/incremental-clm` — the clone's own `origin` and its README both say so. Licence is **MIT**, read from the clone's `LICENSE`, not "unrecorded-upstream". A 40-character sha against a non-existent repository is decorative. | `git remote -v`; `gh api` 404 |

## 2. `pparg_2l_rnd.h5` is not a general prior misnamed

This mattered enough to check rather than assume, because the filename reads like a *target* plus
an *architecture* (`pparg`, 2 LSTM layers, randomized SMILES) and a plausible design would have been
"ChEMBL with PPARγ held out", which would make the file nearly general.

It is not. `ift prepare <target>` runs `src/ift/_assets/queries/query_target.sql`:

```sql
SELECT cs.canonical_smiles
FROM (activities ac JOIN compound_structures cs ... JOIN assays a ...)
WHERE tid IN (SELECT tid FROM target_dictionary
              WHERE TRUE AND (pref_name LIKE 'Peroxisome%') AND (pref_name NOT LIKE '%co%')
                AND tax_id = 9606);
```

The pretraining corpus for that filename is therefore **compounds with a measured activity against
PPARγ, and nothing else**. `pparg_2l_rnd.h5` is a **PPARγ-focused CLM**. Scoring it would report a
PPARγ model's opinion of a covalent-programme parent. The adapter already refuses it — on the
*path* (`example_workspace/`), deliberately, because a check that only asked "is a file present"
would make exactly the mistake `REGISTRY.md`'s `READY (asset)` row made.

## 3. The method is programme-specific by construction

This is the blocker a general prior would not clear, and it is a **design mismatch, not an asset
gap**. The contribution of incremental-CLM *is* the incremental fine-tune: README steps 5–7 require
a CSV of `identifier,smiles,value` for one SAR series, **with activity values in increasing order**,
which `ift setup` splits into *n* potency boxes and `ift run train` fine-tunes through in sequence.

There is no code path that takes a parent SMILES and samples. So incremental-CLM needs, **per
benchmark query**, a congeneric series with measured potencies — not a molecule. Whether that is
even constructible for our covalent programmes is a separate question, and it is a question about
the benchmark's data, not about weights or GPUs.

---

## Proposed protocol, if training is approved

**Not started. This is a proposal, not a plan in progress.** Two decisions are upstream of it, and
both belong to the user: (a) whether a model that must be fine-tuned per query can be a baseline in
this benchmark at all, and (b) if so, whether our frozen training partition may be used for the
fine-tune — which makes it a *different method* from the published one and cannot happen before the
split is frozen.

**Stage A — general prior (one-off).** On a machine with ≥30 GB free disk and a CUDA GPU:

1. `ift init`; `ift download chembl_db` (ChEMBL SQLite, 4.3 GB, ~5 min)
2. `ift prepare chembl` (~7 min) — note this is `prepare chembl`, **not** `prepare <target>`; that
   is the whole difference between a general prior and the PPARγ artifact above
3. `ift pretrain train -- chembl 2 -1` — 2 LSTM layers, randomized SMILES, 120 epochs. This is the
   configuration the demo prior's own filename (`2l_rnd`) says the authors used.
4. `ift pretrain eval -- chembl 2 -1`, then select the epoch from the loss plot

**Stage B — per-query incremental fine-tune.** For each benchmark query, a potency-ordered SAR
series must exist; then `ift setup <tag> <series.csv> <id> -1 values <boxes> 2` and
`ift run all <tag> <prior.h5>`.

**Environment:** python 3.10, TensorFlow 2.11 (Linux), plus `git sqlite3 sed pigz mawk pv`. On
Linux, `LD_LIBRARY_PATH` must be extended with the pip-installed NVIDIA lib directories on every
new shell, or TF silently falls back to CPU — the README gives the exact incantation.

### Cost

Runtimes are the **README's own benchmark table** (8 cores, 24 GB RAM), not our measurements, and a
V100 is a reasonable stand-in for its "Linux, CUDA" column:

| Item | Quantity |
|---|---|
| Pretrain, 2 layers, randomized, 120 epochs | ~3 min/epoch → **~6 h** |
| Per-epoch evaluation | ~1 min/epoch → **~2 h** |
| Data download + prepare | **~1 h** (4.3 GB ChEMBL; +~45 min if SureChEMBL is wanted for the final filtering step) |
| **Stage A total** | **~9 h of one GPU, once** |
| Stage B, per query | ~3–9 min fine-tune, plus 18–50 min if the final filtering step is used |

At Spot prices in `us-central1-c` (V100 ≈ $0.74/h plus a `custom-12-78848` instance ≈ $0.16/h, so
≈ **$0.90/h**), Stage A is roughly **$8–10 of compute**. 3-layer models would be ~3× that and the
demo prior's filename says 2 layers, so there is no reason to pay it.

**The money is not the cost.** The costs that matter are: ~30 GB of disk that `ai-gpu` does not
have (7.3 GB free on root after the DrugAssist download; the 196 GB second volume is 100% full with
research data that must not be deleted), and the two scientific decisions above. A prior trained on
our own partition is a different method and must be scored under a different id.

### What NOT to do

Do not substitute `pparg_2l_rnd.h5` or any `runs/*/models/*.h5`. The adapter refuses them by path
and `run()` raises rather than returning an empty result, because "generated nothing" and "was
never executed" must not be the same row in a results table.
