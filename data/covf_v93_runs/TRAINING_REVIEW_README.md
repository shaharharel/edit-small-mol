# SARsmith training-half review — what is here, and what is NOT

> **v5 — THREE P0 LAUNCH BLOCKERS FIXED SINCE v4. Do not launch from v4.**
> 1. The documented invocation resolved to a **20-step run with ZERO trained evaluations**.
> 2. The stopper **ceilinged at 3 epochs** on improving losses, and truncated the schedule too.
> 3. The monitor is **contaminated against every expanded population** — 18 of its 24
>    publications are in the uncapped train panel. Its held-out status was a property of the
>    512-episode cap, not of the partition: every monitor row carries `partition: train`.
>
> All three produced runs that complete, log cleanly and report success. All three are fixed,
> each with a mechanical guard and no override flag. **No completed run is affected and no
> measurement is withdrawn** — `run_carry_to_162.sh` passes an explicit `--steps 0`, and the
> capped arms genuinely were monitor-disjoint.

Pairs the evaluation half (`SARsmith_E1_E2_review_v3.zip`). **Shipped now, with gaps stated,
rather than held for completion**: the next available A100 transitions to improved training on
your approval, so the hours this sits unreviewed are GPU hours that cannot be re-tasked.

## READY TO LAUNCH

- `extended_e2/E2_REFERENCE_CONFIGS_M1_M2_M3.md` — **M1, M2 and M3 reference runs (M3 at P0)**,
  on the uncapped panel, prioritized ahead of any hyperparameter search.
- `extended_e2/E2_EXTENDED_CONFIGS_A_TO_E.md` — configs A–E with measured budgets.
- `extended_e2/data/` — nested scaling subsets (realized fractions beside targets) and the
  frozen dev-probe query set with its manifest.
- `extended_e2/run_dev_generation_probe.sh` — the probe driver, guards proven to fire.
- `implementation/` — the full training tree, including the decoupled monitor (field weights
  pinned at the reference configuration), per-field validation logging, `selection.py`
  (smoothed selection), `plan_intervention.py`, and `early_stopping.py` with cadence-invariant
  patience and threshold calibration.
- `tests/` — **806 passed, 9 skipped, 0 failed** with the tokenizer resolvable, MEASURED at the
  shipped commit, not quoted from an earlier run. On a fresh clone where the tokenizer resolves
  at none of three candidate paths, 68 guards skip and the count becomes ~726 passed / 77
  skipped — that figure is INFERRED from the known skip count and is not a measurement.
- `extended_e2/scope_and_budget/` — the peptide rule applied (177 rows / 15 papers), rendered-
  target representability with tags and reasoning counted, the before/after budget table, and
  the scoped-panel budgets.
  **Run it with the invocation in `analysis/README_RUNNING_THE_SUITE.md`**; a pass count without
  its skip count is a rate without its denominator.

## NOT DONE — stated, not buried

1. **The plan-conditioning NLL diagnostic is READY BUT NOT RUN.**
   `extended_e2/tools/plan_conditioning_nll.py` needs the M3-M checkpoint loaded, which needs a
   GPU; all four were generating. Teacher-forced only, no generation. **Its result is diagnostic
   conditional likelihood and is NOT autonomous generation performance** — the artifact says so
   in its own output, because the two have already diverged once here.
2. **The dev generation probe has not been run.** No existing generation artifact records
   per-attempt timing and shard mtimes are copy times, so **its cost is `not_measured` rather
   than estimated**; the driver measures and prints its own rate. 39 queries × K=20 = 780
   attempts per checkpoint. One checkpoint on a GPU gives the real figure.
3. **Config D's repetition-aware loss has never been trained**, only unit-tested with its
   effective per-field coefficients measured. IMPLEMENTED AND TESTED, not validated.
4. **Config C cannot be made single-factor** — see below. Labelled two-factor.
5. **No publication-level subset flag exists in `data.cli`**; the subsets were built by
   `extended_e2/tools/build_scaling_subsets.py` and are shipped as files.

## The three findings a reviewer should not have to dig for

**Complete coverage is FEWER steps than five grouped epochs.** Exhausting all 106 coverage
rounds is **671 optimizer steps**; config A's five grouped epochs is **760**. So C at any pass
count is a smaller compute budget than A, and the sampler comparison cannot be made
single-factor. A also presents *more* examples (12,085) than complete coverage (9,626) while
covering *less* unique ground.

**Five grouped epochs is 1.251 ROW epochs.** A grouped epoch presents one product per prompt —
2,417 of 9,659 rows. **No configuration here is full-data training and none should be described
as such.**

**Smoothed checkpoint selection is WINDOW-DEPENDENT and is reported beside the argmin, never
instead of it.** At window 3 the smoothed choice differs from the argmin in 9 of 10 completed
runs, but the choice marches monotonically as the window widens, and the production arms carry
only 3–4 trained evaluations, so windows 5 and 7 are refused. **It does not establish that the
smoothed checkpoint is better** — the smoothed choice has a higher raw monitor value by
construction, so the monitor cannot decide it. That needs the generation probe.

## What the training is and is not being asked to fix

On 381 E2Dev queries at K=10 every trained-arm contrast spans zero: M1 is not separable from a
rules baseline, M3 is not separable from M1, and both lose to an off-the-shelf MMP model. The
frozen control generates valid chemistry on 87.7% of attempts and closes a tag on 0.1%, against
M1's 86.4%. **What training demonstrably installs is the output contract; the chemistry gain is
not established.** Expanded training is the right next move because the selected checkpoints saw
432 examples — **not because a deficit has been measured, because it has not.**

**Early stopping is ON for every forthcoming run, without exception.** Epoch counts are maximum
safety budgets. Degradation after an early minimum has seven replications, so early stops are
expected and are the system working.


## How to count the files in this archive

**A member walk gives 138 files; the manifest verifies 136. The difference is exactly two,
by construction, and it is not a gap.**

`MANIFEST.json` and `SHA256SUMS` are the archive's own self-describing artifacts and cannot
appear in their own verification set — each would have to contain its own hash. They are
therefore **present in the archive and absent from the verified count**.

```
manifest entries          136   all with bytes_match and sha_match true
+ MANIFEST.json, SHA256SUMS  2   self-describing, unverifiable against themselves
= zip file members         138
directory entries           22   not files; counted separately and each one WALKED
```

**Any difference other than exactly those two is an evidence gap rather than a convention**,
and the builder now prints this reconciliation and warns if the extra members are anything
else. The rule is also recorded under `COUNTING_RULE` in `MANIFEST.json` itself, so a reviewer
running their own count does not have to reconcile it against a message.

This is stated because file counts have mattered three times in this project: a 120-file tree
arriving as 240 through AppleDouble entries, five files collapsing into one at exit 0, and an
empty directory entry reported as populated.
