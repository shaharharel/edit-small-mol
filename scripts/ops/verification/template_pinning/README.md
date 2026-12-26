# Template-pinning verification — DrugAssist Mode B (E1Dev, 2026-12-25)

## What this proves

All 46 Mode-B queries held ONE constant prompt across their 50 attempts, and all 46
prompt sha256 values and character counts match the pinned template manifest:
46 compared, 0 mismatches, 0 missing, 0 extra.

So the generated data provably came from the declared template, even though the
template's commit (ae10266) was destroyed by the 2026-12-25 repo wipe before it was
ever pushed.

## The limit on that claim — DO NOT UPGRADE THIS WORDING

The manifest values in `manifest_hashes.json` were transcribed from a pre-wipe read of
the committed `data/baselines/DRUGASSIST_MODEB_TEMPLATE.json`. This therefore proves
that the generated prompts match the manifest AS IT WAS READ. It is NOT a cryptographic
proof against the destroyed commit object, and must not be described as one.

## Why the comparator can be trusted

`compare_hashes.py` runs the real comparison and then TWO negative controls against the
same comparator: one corrupting a hash, one dropping a query. Both are caught. A
comparator that has never been shown to fail is not evidence, which is the failure mode
this guards against.

Expected output: REAL = ALL MATCH; both NEG-CONTROLs = MISMATCH;
INSTRUMENT IS LIVE: True; RESULT TRUSTWORTHY: True; exit 0.

## Reproduce

    cd <this directory>
    cp ../out/drugassist_modeB.jsonl .
    python3 compare_hashes.py          # exit 0 only if real matches AND both controls fire

## Files

- `compare_hashes.py`   the comparison plus its two negative controls
- `manifest_hashes.json` the 46 pinned (query_id -> sha256, chars), transcribed pre-wipe
- `modeB_status.txt`    the generation watcher's log (attempt count over time, to 2300)

## Attempts this was run against

    drugassist_modeB.jsonl
    sha256 51e57830eeb2316a1494f39c5105b03161b0a2c3762e619b23c388b7ee574ed8
    2,300 rows / 46 queries / exactly 50 each / ok 1,958 / invalid 342
    independently corroborated byte-identical by base-owner

## Running it from version control (added when absorbed into the repo)

    python3 -I compare_hashes.py <path-to-attempts.jsonl>
    # or: TPV_ATTEMPTS=<path> python3 -I compare_hashes.py

The attempts stream is NOT in version control -- it is a large generation artifact.
Last known location: `edit-small-mol_RESCUE_20261225_modeB/out/drugassist_modeB.jsonl`.

Both input paths were originally RELATIVE, so the script ran only from a directory
where both happened to resolve; the committed copy raised `FileNotFoundError` on its
first run from here. It now resolves the manifest beside itself and **REFUSES with a
usage message when the attempts path is absent, rather than reading nothing and
reporting `compared=0` -- an absent input must never produce a clean zero that reads
as agreement.**
