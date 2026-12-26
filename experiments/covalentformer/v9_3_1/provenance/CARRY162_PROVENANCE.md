# carry-to-162 diagnostic — source provenance

The run's own `source_fingerprint` records `git_commit: None`, because the deployment directory
`/mnt/bescratch/sarsmith_code_20261226_carry162` is a plain copy and not a git checkout. The
per-file SHA-256 hashes ARE recorded, which is the stronger instrument — a commit names a tree a
host may not be running, whereas a content hash names what was executed. This file supplies the
missing mapping from those hashes to the commit, verified rather than asserted.

## Verified identical, deployed (machine B) vs local, at launch

| file | sha256 (first 16) |
|---|---|
| `experiments/covalentformer/v9_3_launch/run_carry_to_162.sh` | `fc84db76e3c004c9` |
| `src/sarsmith_model/cli.py` | `8464be37a3729c1a` |
| `src/sarsmith_model/trainer.py` | `27c6ebf276bbfece` |

Local `HEAD` at launch: **`4f9a402f520c`** (branch `recovery/post-a60c185-v100`, pushed and
confirmed on the remote by `git ls-remote`).

## Run parameters, read back from the resolved configuration

    arm              M1
    data seeds       20261222 (first), 777 (second)
    eval_every       13
    no_early_stop    True          <- cli.py:2413 records the stop verdict and does NOT act on it
    early_stopping_enabled True    <- the MONITOR still runs; only termination is suppressed
    accum 16 · clip 1.0 · dropout 0.05 · dtype bfloat16 · epochs 3
    run dirs         /mnt/bescratch/covf_v93_carry162/M1_dataseed_<seed>   (separate, immutable)

`early_stopping_enabled True` alongside `no_early_stop True` is **not** a contradiction and the pair
must not be "fixed": the verdict is recorded so that "the rule did not fire" and "the rule fired and
was deliberately not acted on" remain distinguishable afterwards. Collapsing them into one flag
would destroy that distinction.

## Panels

Asserted as literals in the launcher's own test, so a run on the wrong data fails loudly rather than
proceeding: `7824b830dae6501c`, `d3c1750940e8385c`.

## What is NOT established by this file

The deployment is a copy, so a future `git checkout 4f9a402f520c` reproduces the SOURCE but not any
untracked file the host may hold. The hashes above cover the three files that matter for training
behaviour; they are not a whole-tree attestation, and the scope is part of the result.
