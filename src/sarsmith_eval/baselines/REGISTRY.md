# Baseline registry — 11 families, pilot 01

> **Readiness is tracked in `READINESS.md`, not here.** This file records what exists UPSTREAM.
> Whether an adapter exists, whether weights have been fetched, whether the method has ever run,
> and whether its predictions have been scored are four independent facts that no single status
> word in this table can carry. Three rows below are corrected there against evidence checked on
> 2026-12-24: `mol2mol`'s prior is already on disk, `incremental_clm`'s present weights are the
> upstream PPARG demo rather than a usable prior, and `drugassist`'s 17.3 GB double-counts a
> separate 4-bit GGUF (the fp16 weights are 13.48 GB). Exact revisions, per-file sha256 values,
> licences and staging paths for the four language models live in
> `lm/checkpoints.py` and `READINESS.json`.
>
> **`delete` and `diffleop` are no longer BLOCKED_ASSET.** Both sets of weights were fetched and
> hash-verified on 2026-12-24 — Zenodo 7985201 (`delete.pt`, CC-BY-4.0) and Zenodo 14210941
> (`diffleop_dec.pt`, `diffleop_linker.pt`, CC-BY-4.0) — into
> `data/baselines/checkpoints_upstream/`. The table's "ABSENT on disk" rows were right about the
> clones and simply looked in the wrong place: neither project ships weights in its repository.
> Note each carries TWO licences, MIT code over CC-BY-4.0 weights. Neither model has been run, and
> Delete's remaining blocker is a MaSIF surface-mesh toolchain, not a GPU.
>
> **`drugassist` has been downloaded and RUN (2026-12-24).** 13.48 GB fetched to
> `ai-gpu:~/_lm_checkpoints_baselines/blazerye__DrugAssist-7B`, both shards sha256-verified, and
> real inference performed on the V100 (fp16, batch 1): 4/4 forward passes, 4/4 parsed, measured
> peak 12.669 GiB of 15.77 GiB. It is the second of the 11 methods ever to generate from a real
> checkpoint and the first on a GPU. The `A100` requirement in its row below is therefore WRONG and
> is corrected in the table. Nothing has been scored.
>
> **`incremental_clm`'s `READY (asset)` row below is wrong, and the reason is now settled.** The
> 11 `.h5` files are the upstream PPARG demo. `ift prepare pparg` runs
> `_assets/queries/query_target.sql`, which selects compounds with a measured activity against
> `target_dictionary` rows matching `pref_name LIKE 'Peroxisome%'` and `tax_id = 9606`, so
> `pparg_2l_rnd.h5` is a PPARgamma-focused CLM and not ChEMBL with PPARgamma held out. NO general
> prior is published: the single GitHub release (`v0.1.0`, "Release for Zenodo") carries ZERO
> assets, and the README's step 4 is `ift pretrain train`, i.e. the user trains it. Beyond the
> prior, the method generates only after an incremental fine-tune on a potency-ordered SAR SERIES,
> so it needs a series per query rather than a parent SMILES — a design mismatch a download would
> not fix. See `READINESS.md` and `adapters/sequence_based.py::IncrementalCLMAdapter.blocker`.
>
> **`diffleop`'s "V100" column is optimistic.** Its `environment.yaml` pins python 3.8.13,
> pytorch 1.10.1+cu113 and pyg/scatter/sparse/cluster built against `torch_1.10.0_cu113`, and its
> `utils/data_leop.py` uses `np.compat.long` and `np.int`, both removed in numpy 1.24 — so it also
> needs numpy<1.24, and those lines sit inside the function that reads our anchor. No environment
> here satisfies that set and ai-gpu has 7.3 GB of root volume left.

Status 2026-12-24. Every row below was CHECKED, not copied from the handoff: HTTP reachability,
actual weight files and byte sizes from the HuggingFace API, and on-disk presence. A reachable
model page is not a working checkpoint, so "weights" means files that exist with a size.

Device verdicts are arithmetic against measured hardware, not datasheet optimism:
**ai-gpu is a Tesla V100-SXM2-16GB, compute capability 7.0, driver 535.309.01, torch 2.5.1+cu121,
12 vCPU / 75 GB RAM, SPOT.** 16 GB is the binding constraint and Volta means no BF16 and no
FlashAttention-2.

## Hardware verdict, stated once

FP16 weights alone, before any KV cache or activation:

| model | params | FP16 weights | fits 16 GB V100? |
|---|---|---|---|
| Qwen3-8B | 8.2 B | **16.4 GB** | **No** — weights alone exceed the card |
| ChemDFM-v2.0-14B | 14 B | **29.5 GB** | **No** — needs a 40 GB A100 |
| DrugAssist-7B | 7 B | **17.3 GB** | **No** |
| MolOptAgent-7B | 7 B | **15.2 GB** | **No** — 0.8 GB left for cache, batch 1 OOMs |

All four language models are A100-bound. That is not a tuning problem and no precision change
fixes it honestly: dropping to 8-bit or 4-bit produces a *different model*, which the spec requires
to carry a separate ID and its own approval before it can score. None is registered here.

## The 11

| ID | upstream | revision / artifact | weights | device | status |
|---|---|---|---|---|---|
| `random_edit` | local RDKit | n/a — train-only transform vocabulary, frozen pre-pilot | n/a | CPU | **IN PROGRESS** |
| `frequent_edit` | local RDKit | same vocabulary, paper-weighted sampling | n/a | CPU | **IN PROGRESS** |
| `mol2mol` | MolecularAI/REINVENT4 | pretrained Mol2Mol similarity prior | upstream download | CPU / V100 | **PENDING** |
| `delete` | OdinZhang/Delete | cloned `ba57693` (2026-01-30) | **ABSENT on disk** | V100 | **BLOCKED_ASSET** |
| `diffleop` | biomed-AI/Diffleop | cloned `186aa0a` (2025-02-20) | **ABSENT** — zenodo 14210941 | V100 | **BLOCKED_ASSET** |
| `incremental_clm` | AkMerk/incremental-clm | cloned `9e472ac` (2026-04-09) | **PRESENT BUT UNUSABLE** — 11 `.h5`, all PPARG demo runs; no general prior published anywhere | CPU / V100 | **BLOCKED** — needs a ChEMBL pretrain AND a potency-ordered SAR series per query |
| `probe` | yzf-code/PROBE | cloned `45f91f7` (2026-11-08) | none needed; needs a local OpenAI-compatible backend | CPU + GPU backend | **WAIT_A100** (backend) |
| `qwen3` | Qwen/Qwen3-8B | apache-2.0, 5 weight files, 16.4 GB | downloadable | **A100** | **WAIT_A100** |
| `chemdfm_base` | OpenDFM/ChemDFM-v2.0-14B | agpl-3.0, 6 files, 29.5 GB | downloadable | **A100** | **WAIT_A100** |
| `drugassist` | blazerye/DrugAssist-7B | llama2 licence, 2 fp16 shards, 13.48 GB (not 17.3 GB — that adds the separate 4-bit GGUF) | **ON DISK, sha256-verified** (ai-gpu) | **V100** (measured peak 12.669 GiB of 15.77) | **RUN 2026-12-24** — 4/4 forward passes, 4/4 parsed; not scored |
| `molact` | little1d/MolOptAgent-7B | apache-2.0, 4 files, 15.2 GB (stage-1 MolEditAgent-7B same size) | downloadable | **A100** | **WAIT_A100** |

Nothing is gated; all five HF repos carry a `config.json`. Licences differ and matter: ChemDFM is
**AGPL-3.0** and DrugAssist inherits the **Llama 2 community licence**, neither of which is the
apache-2.0 the others use. Recorded here because a redistribution decision cannot be made later
from a model name alone.

## Corrections to the previous registry

`experiments/baselines/REGISTRY.md` (2026-12-06) states Delete's weights are "in repo `models/`"
and marks it runnable. **`Delete/models/` contains Python modules, not checkpoints**, and a search
for weight files over 100 KB across the clone returns nothing. Diffleop is likewise code-only. Both
were listed as runnable on the strength of a link. They are `BLOCKED_ASSET` until a checkpoint is
actually fetched and loads.

That older file also predates PROBE being cloned (it records "code not found"); PROBE is now
present at `45f91f7`.

## Disk, which blocks downloads before VRAM does

ai-gpu has **no usable disk**: `/` 1.2 GB free of 291 GB, `/mnt/a3a` 0 of 196 GB, and the third
500 GB disk is 99% full (486/492 GB) with A3A/RNA-FM work from October. ~7 GB total free against a
15–30 GB download per language model. Nothing was deleted; the 500 GB volume was mounted read-only
to identify it and unmounted again.

This does not block the V100-eligible roster — Delete, Diffleop, Mol2Mol and incremental-clm are
all sub-gigabyte — but it does mean **the V100 cannot host a language model even if one fitted in
VRAM**. The A100s are also short: 22 GB and 27 GB free, against ChemDFM's 29.5 GB.

## A100 waiting list, in the order they should run

1. `chemdfm_base` — the fine-tuning base, so its unmodified checkpoint, template and sampling
   settings must be recorded first for later matched comparisons.
2. `qwen3` — needed by itself and as PROBE's backend, so it unblocks two rows.
3. `probe` — once a local Qwen3 engine exists.
4. `drugassist`, `molact` — independent of the above.
