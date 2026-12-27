# Historical SPLIT_ASSIGNMENT.json — the governing reference

```
sha256   fad535588f312a56f2c08c9db29cc1ccb2affae06be5a5a8aea41d5b08f0cbd6
bytes    136928
seed     20261222
status   PROVISIONAL (the artifact's own field)
publications  train 3,529 · validation 470 · test 706  (= 4,705)
forced_reservations  188, ALL assigned test — verified per ID against the assignment, not read
                     off the label
                       175  W4 calibration / adjudication evidence
                        13  v9.3.1 external production-readiness cohort (FRESH_50)
```

## Why this file is in the repository

A guard whose reference lives only where somebody ran a copy by hand **refuses or skips on every
fresh clone**. This repository already carries five resume tests that skip by default for exactly
that reason, one of which guards a partial adapter restore — *a test that skips everywhere is a test
nobody has*, and **a build gate that refuses everywhere is a gate nobody can use.** It will be
bypassed rather than fixed the first time it blocks someone under time pressure.

Committing it also makes the preflight testable in the **accept** direction. `load_historical()`
verifies by hash, so without the real artifact a synthetic fixture is refused *by construction* and
the gate is proven only where it refuses — indistinguishable from one that refuses everything.

**The hash verification is what makes committing this safe: a wrong copy cannot pass.**

## Recovered from (listed by nested entry, not searched for by remembered name)

All three carry byte-identical copies at the same nested path, 136,928 bytes:

```
SARsmith_launch_candidate_v1.zip  ->  panel/SPLIT_ASSIGNMENT.json
SARsmith_gateA_v1.zip             ->  panel/SPLIT_ASSIGNMENT.json
SARsmith_preflight_v1.zip         ->  panel/SPLIT_ASSIGNMENT.json
```

And independently, the copy already recovered into the working tree is byte-identical to these:

```
SARsmith_recovery_20261225.zip    ->  E1/panel/SPLIT_ASSIGNMENT.json
```

## This ADDS the historical assignment; it does not replace the in-tree one

`data/covf_v93_panels_uncapped/{pair_level,publication_level}/SPLIT_ASSIGNMENT.json` is a DIFFERENT
artifact (`ef43021ff9f0ba9c…`) and stays exactly where it is. **Both are preserved.**

The two are **indistinguishable by shape** and only the hash separates them:

```
                        historical        in-tree
   seed                 20261222          20261222       IDENTICAL
   marginals            3529/470/706      3529/470/706   IDENTICAL
   forced_reservations  188 entries       {} EMPTY       <- the cause
   publications moved                     1,681 of 4,705 = 35.7%
   historical TEST now current TRAIN      520
```

So **nothing about the in-tree file's seed, proportions or size would reveal a path-based check
passing the wrong one** — which is why `load_historical()` verifies by hash and not by path.

Under the standing rule, the historical assignment is presumptively canonical: no commit, audit entry
or CLAUDE.md line records a deliberate re-split, and the cause is a `build_reserve` failure whose
handler wrote `[]`.
