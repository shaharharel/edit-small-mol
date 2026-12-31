# Release rehearsal only

No release or approval exists. All shell commands below are for the reviewed release after approval. V100 and every baseline remain outside this queue. Use a single central owner registry, with no ownership reassignment while a prior job or allocation is unresolved.

* Check SHA256SUMS with the locked split and model. Compare the six model shards, tokenizer files, code, trainer settings and environment on the selected destination. Hardware must match the approved GPU class. Test on GCP first and never debug on Slurm.
* Copy read-only code, verified model, both immutable encoder revisions and approved negative ledger via the existing transfer workflow. Do not copy test labels into generation inputs. Use the private root, never Git, for research material.
* Reconfirm group space and quotas, suspended claims and the aggregate eight-worker limit. Reserve two latest checkpoint generations, a best checkpoint, atomic write headroom and the validation stream per worker. A6 uses approximately twice the LoRA storage. Use at least 10 GiB per simultaneous worker, plus backbone, data, logs, exports and prediction reserve. Do not put production checkpoints on volatile shared memory.
* Use the matching matrix revision, implementation and population hashes plus explicit approved IDs in the separate release record. Missing approval blocks launch. Use one unique directory per arm. Release conditions for D1 are currently unmet.

Use this environment on a reviewed production host, replacing paths with verified mounted locations.

```sh
export PYTHONPATH=.:src HF_HUB_OFFLINE=1
export SAR_ROOT=/path/to/verified/data SAR_OUT=/path/to/checkpoints
export SAR_PYTHON=/path/to/approved/python SAR_MODEL=/path/to/pinned/ChemDFM
# A100-A uses A4, A100-B uses A5.
"$SAR_PYTHON" experiments/sarsmith_round2/train.py --mode production --root "$SAR_ROOT" --model "$SAR_MODEL" --out "$SAR_OUT/$ARM" --name "$ARM"
# BIU initial array from the committed directory, only with all eight slots clear
sbatch --parsable experiments/sarsmith_round2/production.sbatch
```

The unchanged command restores the latest resumable checkpoint, never the best snapshot. A USR1 warning requests an atomic save at the next safe boundary. Before resubmitting an expired shard verify job exit, remaining time, ownership and latest checkpoint integrity. Stop after repeated deterministic failures. Rollback preserves all evidence, holds submissions, and restores the prior approved revision in a fresh destination.

A4/A5 lead the queue. Compare on the identical 308 validation queries using alternative scaffold Hit@10, then Exact Hit@10, then lower product NLL. Start C1 and C2 on the selected architecture. Among B candidates require a higher alternative hit count with no loss of exact hits over the corresponding control. D1 additionally requires a passing independent critic. Freeze all selections, generation qualification and evaluation policy before revealing test results. Mol2Mol remains exclusive to its separate 428-query population.

The array is a dry-run template. No assumption is made that the requested resources are instantly available, that BIU hardware matches A100 throughput, or that a job has started until optimizer progress is observed.

## Measured development storage

Preflight checked the following paths through authenticated GCP IAP at approximately 08:45 Israel time on 31 December. The checks used a new file on each persistent filesystem, synchronized and renamed it, and computed its SHA-256 digest. Keep production data separate from the receipts. Recheck before every approved job.

| Host | Directory for receipt | Free bytes at probe | SHA-256 of receipt |
|---|---|---:|---|
| A | /mnt/aigpu/be/round2_preflight | 16606494720 | 055baadf949f8f1e068ca3c437a46d6f8d4f69fdcc6892425217d00010856412 |
| B | /mnt/covfout/sarsmith/round2_preflight | 13471248384 | 8d7a2bb79d592c71e98aba83f816f86dc9bc249a5b4999922a957910d79e5a68 |

Use the A alternative volume for production checkpoints. The separate A /mnt/covfout volume has insufficient space. Maintain explicit ownership of outputs and reserve space separately for caches and input data. BIU parity has not been established. The reviewed runtime must match runtime.json, including the exact package builds, weight and tokenizer digests and the release-approved device list.
