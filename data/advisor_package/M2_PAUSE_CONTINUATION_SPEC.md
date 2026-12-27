# M2 E2Dev inference — PAUSED at a shard boundary, not abandoned

Authorized by the user via team-lead so that host B could be handed to training.
**Nothing was deleted, nothing was overwritten, and no process was killed.**

## How it was paused

The running loop is `run_arm_direct_v3.sh`, which carries a cooperative stop checked **only at
the top of the loop — strictly between shards**. A stop request was written to

    /mnt/covfout/sarsmith/workers/ai-gpu-a100-b_M2.STOP

so the shard that was generating **finished untouched** and the loop then exits reporting
`stopped_between_shards_by_request` with `next_shard` recorded. This is why no kill was needed:
a kill already cost 35 minutes on this campaign, and because `setsid` made the runner a session
leader, killing the parent tore the session down and SIGHUP reached the child anyway.

**To resume: remove that file BY EXACT NAME.** The runner refuses to start while it exists,
rather than starting and halting at the first boundary — in the worker record a halt at the
first boundary is byte-identical to a crash.

## Completed work — read from the scoreable stream, never a directory listing

A running shard has a directory from the moment it starts, which is how a completed-shard count
was inflated earlier today. Rows and attempts below are parsed from each artifact.

| shard | rows | attempts (K=10) | sha256 (16) |
|---|---|---|---|
| shard00_of12 | 32 | 320 | 4351d88638b9325b |
| shard01_of12 | 32 | 320 | 644203994e441504 |
| shard02_of12 | 32 | 320 | 97babe2f2e8d8048 |
| shard03_of12 | 32 | 320 | 2e49c2a130d5dcc0 |
| shard04_of12 | 32 | 320 | 87edd0d8b102db5d |
| shard05_of12 | 32 | 320 | c6795e0aad164dab |
| shard06_of12 | 32 | 320 | b4f111cced74fb56 |
| shard07_of12 | 32 | 320 | dfe7d60baa054e71 |

**8 shards complete = 256 queries = 2,560 attempts.** shard07 landed and is included above.

**THE BOUNDARY WAS CLEAN AND IT IS RECORDED, which is a different claim from "the artifact
looks complete" and is the one with a file behind it.** The loop's own worker record reads:

    {"arm":"M2","k":10,"state":"stopped_between_shards_by_request","shards_done":8,
     "next_shard":"shard08_of12","elapsed_s":39473,
     "note":"cooperative stop at a shard boundary; no generation was interrupted and
             no attempts were discarded"}

and `M2_run.log` carries the verbatim sequence, in this order:

    DONE shard07_of12 in 4352s
    STOP requested: finishing cleanly before shard08_of12 (shards_done=8)

The shard finished FIRST and the stop fired AFTER. The loop process has exited.

**Off-host verification:** 8 files pulled under distinct names, **8 files == 8 distinct hashes**
(a glob pull that collapses identically-named shard files into one has happened on this campaign
and exits 0), and every local hash matched its source, joined on shard index.

## Outstanding

**shard08, shard09, shard10, shard11.** shard07 DID finish before the stop was seen.
**shard09–11 carry 31 queries, not 32** (381 = 9×32 + 3×31), so a completeness check
keyed on a constant of 32 reports those three as permanently incomplete and re-dispatches
finished work. Expected attempts at completion are **381 × K**, never `12 × 32 × K`.

## Exact continuation specification

```
host     ai-gpu-a100-b   (identify by hostname or by /mnt/bescratch, NEVER by a remembered IP:
                           both hosts' SSH-config IPs were stale on 2026-12-27)
cwd      /mnt/covfout/sarsmith
command  ./run_arm_direct_v3.sh M2 /mnt/bescratch/covf_v93_runs/m2/snapshot_best_step_000054 10
         (verbatim from /proc/<pid>/cmdline of the running process)
SRC      /mnt/covfout/sarsmith/src/8e5a309/src        <- per-query flushing
PYTHONPATH=$SRC
model    /mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B
adapter  M2 = /mnt/bescratch/covf_v93_runs/m2/snapshot_best_step_000054
K        10        tasks ['M2']        queries /mnt/covfout/sarsmith/shards/shardNN_of12.json
```

**The revision matters and is not the latest.** This loop runs `8e5a309`, which predates
`229d4e3`, so **these M2 artifacts carry NO `tokens_generated` and NO `runtime_s`** on their
attempt records. Absent is not zero: those fields were never measured for this arm. Resuming
under `229d4e3` would give the remaining shards timing fields the first seven lack, making the
arm internally inconsistent — so a resume should either stay on `8e5a309` or record the split.

**A backbone copy now exists on our own volume** at `/mnt/covfout/sarsmith/ckpt/OpenDFM__ChemDFM-v2.0-14B`,
verified 31/31 by per-file hash against the bescratch source. Pointing a resume at it would
remove the dependency on another project's 99%-full disk — but it CHANGES the model path
recorded in the artifacts, so it is a declared change rather than a free one.

## How this must be reported

M2's E2Dev stream is **PARTIAL at 7 of 12 shards**. It is a **pause, not a result**: no zero,
rate or comparison involving M2 on E2Dev may be quoted as a panel figure, and the gap must be
described as outstanding shards rather than as a measurement. Four partial figures failed to
survive completion on this campaign, the last landing *below* its own final tick, and E2Dev
shards are **strided rather than a prefix**, so coverage of the index space says nothing about
the distribution of difficulty along it.

## Omission check — counted from the SOURCE, not from my own pass

A guard on duplication says nothing about omission, and a survey that truncates cannot tell
"nothing more to do" from "I stopped looking": an `ssh` inside a `while read` loop silently ate
a remote listing on this campaign and dropped 22 files while every local guard passed. So the
denominator comes from the other side of the connection.

    shards WITH an artifact at the SOURCE   8
    files at the DESTINATION                8
    joined on shard index                   8 of 8 MATCH, 0 absent, 0 differing
    files == distinct hashes                8 == 8

**M2 partial stands at 8 of 12 = 256 queries = 2,560 attempts at K=10, resume point
`shard08_of12`.**
