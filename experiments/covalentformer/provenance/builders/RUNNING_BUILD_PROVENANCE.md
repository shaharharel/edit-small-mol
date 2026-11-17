# steer_local30k — producer revision

## CURRENT (correct as of 03:05)

`data/steer_local30k/` is being written by **pid 95717, started 02:58:58**, running
**build_steer_pairs.2f8fa91c9e7b.py**. That revision stamps its own `source_sha`, so from this run
onward this file is a convenience, not the only record.

## THE EARLIER CLAIM IN THIS FILE WAS WRONG AND IS WITHDRAWN

It said the 30k dataset was being written by pid 93003 running `354e04235ebb`. Both halves are now
false and the second one mattered:

- **93003 is dead and produced ZERO BYTES.** It was killed at ~02:51; its 15 workers were reparented
  to init and kept burning CPU for another ~15 minutes toward output that could never exist, because
  the builder writes once at the end from the parent. ~4 CPU-hours lost. A second orphan set
  (90415-90428, from a 02:00:40 parent) was in the same state. 29 orphans total, all now killed.
  `pkill -f build_steer_pairs` CANNOT reach them: ProcessPoolExecutor children run as `spawn_main`
  with different argv. Killing a parent does not kill its pool.
- **354e04235ebb and 2f8fa91c9e7b are NOT interchangeable.** 91 changed lines of real behaviour:
  354e uses a PARENT-IDENTITY split plus a de-straddle pass; 2f8f replaces both with a UNION-FIND
  COMPONENT SPLIT over the parent<->variant graph. Attributing the 30k dataset to 354e would
  describe it as having a split rule it does not have.

## THE FIVE REVISIONS, IN ORDER

| sha | time | change |
|---|---|---|
| (unsnapshotted) | pre-02:22 | produced `steer_smoke2` (798 pairs). DEADBAND 0.5. No snapshot exists. |
| 354e04235ebb | 02:36 | DEADBAND 0.9, parent-side guard, G7 on scaffolds, G4 labelled tautological |
| b2a20a3269b2 | 02:37 | +`scope_limits` stamp. 42 lines, ZERO logic change (diff verified) |
| 2e14d022deec | 02:43 | +`source_sha` self-hashing. 22 lines |
| **2f8fa91c9e7b** | **02:58** | **+union-find component split replacing parent-split AND de-straddle; +pre-gate raw dump. 91 lines, REAL behaviour change** |

`steer_params.py` was UNCHANGED at 01:24:09 across all of it, so the label estimator
(`fragment_extent`, N_CONF=30, ETKDG_SEED=20260915) is identical to the one verified bit-exact to
1.8e-15 on shipped rows.

## SCOPE NOTE ON steer_smoke2

It is the product of a revision with **DEADBAND 0.5** and matches that labelling at 1.0000 (0.7719
at 0.9). Every snapshot on disk is 0.9. Descriptor-null and base-rate numbers computed from
steer_smoke2 are therefore NOT from any snapshotted builder.

## A HAZARD source_sha DOES NOT CATCH

Under `spawn`, a ProcessPoolExecutor child re-imports the main module BY PATH. If a worker respawns
after a mid-run edit, parent and worker execute different code and nothing records it. `source_sha`
catches file-vs-stamp divergence, not parent-vs-worker. The only real mitigation is not editing the
file while a build runs -- which was violated three times tonight.
