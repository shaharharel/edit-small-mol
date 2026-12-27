# E2 execution plan and GPU cost estimate

**Status: PROPOSED, for review. Nothing in Stages 1-5 launches before sign-off.**
Written 2026-12-26 by train-owner. Costs are measured, not estimated from spec.

## Measured throughput (A100-40GB, accum 16, rank 32, bf16)

| arm | s/step (median) | 162 steps | tok/s |
|---|---|---|---|
| M1 grouped | 10.9 | 36.0 min | 71 |
| M2 grouped | 11.1 | 36.8 min | 182 |
| M2 row_uniform | 12.8 | 42.2 min | 157 |

**~0.65 GPU-hours per 162-step arm; ~3.3 GPU-hours per 1,000 steps.** Row-uniform is 15%
slower per step than grouped at the same budget, because it draws longer and more varied
rows — so a wall-clock comparison between samplers is NOT a compute comparison, and the
budget that must match is optimizer steps.

## Panel sizes, and the rule that follows from them

| quantity | capped (current) | uncapped (E2) |
|---|---|---|
| train episodes | 512 | 1,255 |
| fit rows | 3,647 | 9,398 |
| grouped epoch (prompts) | 849 | ~2,188 |
| product_coverage epoch (products) | 3,467 | ~8,934 |
| row_uniform epoch (rows) | 3,647 | 9,398 |

**An epoch is a different quantity under every sampler AND under every panel.** Four of
the five numbers above change when the panel is uncapped, so `--epochs` is unusable as a
matched budget anywhere in E2. Every arm below specifies `--steps` explicitly; the
launcher refuses non-grouped samplers with `STEPS=0` (exit 79) so this cannot be
forgotten.

## Standing requirements for every E2 arm

- `--no-early-stop` with the verdict RECORDED, never suppressed. The LR arm logged
  `NEW MIN STOP` on one line — the production rule would have terminated a run at the
  moment it set its best value, and that is visible only because the verdict is recorded.
- **Two data seeds minimum.** The minimum's LOCATION is not reproducible across data
  orders (step 26 vs step 52 at 1.1% apart), and every generation result runs on a
  selected minimum. A single-seed argmin is not a defensible selection.
- Monitor pinned at the REFERENCE field weights, so every arm is measured on one ruler
  whatever it trains under.
- Progress reported against **unique product and reasoning exposure**, not rows.
- Checkpoint selection decided OFFLINE from logged per-field values, on a smoothed or
  averaged curve — not by argmin of a noisy half-epoch evaluation.
- Rendered prompt and contract version recorded in the artifact.

## Stage 0 — no GPU at all (do first)

| item | cost |
|---|---|
| Smoothed / averaged checkpoint selection over existing measurements | 0 |
| Paired paper-level clustered bootstrap: P4, both weighting ablations | 0 |
| Leave-one-paper-out stability over the monitor's 24 papers | 0 |
| Uncapped E2 manifests (needs the `data/cli.py:137` change below) | 0 |

The per-paper values are already exposed, so the intervals are exact arithmetic over 24
numbers rather than a re-measurement. **P4's status is "no valid uncertainty estimate was
computed", not FAIL** — within-trajectory max-to-min variation mixes learning dynamics
with measurement uncertainty and must not be used as a significance threshold.

**Blocking change, not mine:** `data/cli.py:137` calls `matched_core(...)` with no
`n_episodes`, so `CONFIG_CONTRACT['max_train_episodes']` is decorative. Verified by
mechanism — the parameter binds (50 -> 50 episodes, 10 -> 10) and no call site passes it
(ast, not grep). Uncapped manifests require passing it there.

## Stages 1-5 — proposed sequence, 2 seeds each, 324 steps each

324 steps = 5,184 examples, twice the E1 budget, chosen so both panels get the same number
of updates and the same number of examples. ~1.0 GPU-hour per arm.

| stage | question | arms | GPU-h |
|---|---|---|---|
| 1 | Does the WIDER POPULATION help at equal compute? | M2 grouped, capped vs uncapped, x2 seeds = 4 | 4 |
| 2 | Does COVERAGE-FIRST sampling help? | M2 uncapped, product_coverage vs grouped (grouped reused from S1), x2 seeds = 2 | 2 |
| 3 | Does MULTIPLICITY CORRECTION help? | best panel+sampler, alpha 0.5 and 1, x2 seeds = 4 | 4 |
| 4 | Is 3e-5 better at the LONGER budget? | best config at lr 3e-5, x2 seeds = 2 | 2 |
| 5 | MATCHED M1/M2 at the winning config | M1 and M2, x2 seeds = 4 | 4 |
| | | **16 arms** | **~16** |

**On two A100s that is ~8 wall-clock hours**, excluding generation.

Stage 1 is first because it is the only stage whose result can make the others moot, and
because the matched evidence inside a single E1 arm points AGAINST it: M1's exposure
doubled between step 27 and 54 — products 419 to 805 — and validation got WORSE, 0.2370 to
0.2410. **If Stage 1 is flat, "more data" is answered and Stages 2-3 become the question
rather than a refinement of it.**

## Generation, costed separately

E1 generation was 46 queries x K=50 per arm. At the measured shard rate that is roughly
**1.5-2 GPU-hours per arm**, so scoring the Stage 5 winners plus their frozen controls is
~6-8 GPU-hours. Do not budget generation for every training arm: select on the monitor,
generate only for the arms that will appear in a table.

## What this plan does NOT claim

It does not assume the wider population helps; Stage 1 tests it. It does not assume
coverage-first is better than grouped; P4 found grouped at least as good as row-uniform on
40% fewer distinct rows, which is evidence that balancing is not automatically good. And
it does not treat sampling and weighting as the last hypotheses — the expanded population
is Stage 1 precisely because it is untested.

---

# ADDENDUM (2026-12-26): M3 schedules, budget accounting, and the matrix

## 1. The two M3 arms have OPPOSITE repetition structure on the same panel

Measured on `fit_only_v3`, 3,647 rows, counting distinct SUPERVISED TARGETS:

    arm     rows    distinct targets   rows/target        targets seen once
    M3-R   3,647          465          mean 7.84 max 76      102 of 465
    M3-M   3,647        3,467          mean 1.05 max  4    3,308 of 3,467

**M3-R repeats its supervised target 7.84 times on average and up to 76 times; M3-M
essentially never repeats.** This is the quantitative form of "M3-R trains on deduplicated
reasoning supervision, M3-M consumes the full plan-conditioned molecular population", and
it is why the two arms get independent schedules rather than one shared budget.

It is also the arm-level version of the reasoning-memorization mechanism the reviewer
established: reasoning is re-presented while products keep arriving.

## 2. One mechanism delivers both schedules, because coverage keys on the task's TARGET

`coverage_rounds` keys on each task's own output fields. The first version hardcoded the
canonical product -- correct for M1/M2/M3-M and WRONG for M3-R, which carries no product in
its supervision at all. A product-keyed sampler would have presented M3-R's 465 reasoning
targets 7.84x each while reporting that it had deduplicated.

    task   rows   prompts   combos   rounds   round 0   rows/combo
    M1     3,647     849     3,626      64      849       1.01x
    M2     3,647     849     3,626      64      849       1.01x
    M3-R   3,647     849       861       2      849       4.24x
    M3-M   3,647     861     3,626      64      861       1.01x

Every task: all prompts reached, slots == distinct (prompt, target), no slot repeated.
**M3-R collapses to 861 and M3-M stays at 3,626 from the same panel, with no arm-specific
code.**

## 3. "3 EPOCHS" IS A DIFFERENT BUDGET UNDER EVERY SAMPLER

At accumulation 16, optimizer steps for three epochs:

    task   sampler            ex/epoch   steps/epoch   3 epochs   final batches
    M1     grouped                 849        54          162      [1, 1, 1]
    M1     product_coverage        849        54           98      [1, 15, 15]
    M1     row_uniform           3,647       228          684      [15, 15, 15]
    M3-R   product_coverage        849        54           55      [1, 12]   EXHAUSTS
    M3-M   grouped                 861        54          162      [13, 13, 13]

**grouped 162, product_coverage 98, row_uniform 684 -- for the same `--epochs 3`.**
product_coverage's rounds SHRINK (849, 415, 287, 226, 190, ...), so its epochs are not
equal-sized and three of them is 1,551 examples, not 2,547.

**M3-R exhausts after 2 rounds: full coverage of its deduplicated reasoning is 55 STEPS.**
There is no third epoch to run.

Consequence, already enforced: the launcher refuses ANY non-grouped sampler with STEPS=0
(exit 79) rather than deriving length from `--epochs`.

### Partial batches are NOT negligible and must not be equalised away

Measured on the production run: partial updates carry 2.9x the median gradient norm and
clip at 33.3% against 1.9%. They are full-weight means over few examples, not fractional
updates (`trainer.py:218` divides by the actual budget). Three of 162 steps, and at the
last one the cosine has annealed to 0.000e+00 so it applies nothing.

**So a grouped-vs-coverage comparison at matched steps differs in partial-batch count and
position, and that difference is stated rather than removed.** Changing accumulation to
make the remainders vanish would be tuning a parameter to tidy a comparison.

## 4. Fixed-budget AND full-coverage are SEPARATE experiments

    324 steps x 16 = 5,184 example-slots.  The panel holds 3,647 rows and
    9,398 eligible rows uncapped.  324x16 CANNOT cover 9,398.

    FIXED-BUDGET    equal optimizer steps, unequal data seen.
                    Answers: given this compute, which schedule is best?
    FULL-COVERAGE   each schedule runs to its own coverage point, unequal steps.
                    Answers: what does this schedule reach when not truncated?

A single number cannot answer both, and reporting one while describing the other is the
error this file exists to prevent. **Both are reported, each labelled with its own
denominator.** Full-coverage sizing for the uncapped panel is BLOCKED on the real
train/dev/test counts, which are not estimated from the capped panel.

## 5. Smallest informative matrix -- NOT every combination

Priorities, in order, with what each would settle:

    1. M1/M2 full-data               does scale fix the plateau?  The strongest
                                     counter-evidence is internal: M1's exposure doubled
                                     between step 27 and 54 and validation got WORSE.
    2. Repetition-aware reasoning    does the memorization mechanism have a remedy?
       supervision (M2, M3-R)        fixed_reference holds product at 0.2500 exactly, so
                                     the knob is not a product up-weighting in disguise.
    3. M3-R / M3-M independent       the 7.84x vs 1.05x asymmetry is measured; the arms
       schedules                     cannot share a budget honestly.
    4. Generation quality            the only thing E1 showed training buys is the output
                                     contract; loss curves have not predicted Hit@K.

DEFERRED, with the reason: the sampler grid (P4 showed location moves, value does not,
~3% inside wobble, and 7/13 vs 11/13 across seeds) and the LR grid (3e-5 met 1 of 3
pre-registered criteria). Neither earns GPU-hours ahead of the four above.

## 6. Selection protocol, from three arms showing the same thing

    1e-4 seed 1     min @ step 26    1e-4 seed 777   min @ step 52
    3e-5 seed 1     min @ step 104   3e-5 seed 777   min @ step 143
    P4 rowuni       min @ 26 both seeds   P4 grouped  min @ 52 both seeds

**The minimum's VALUE is reproducible within ~1.3%; its LOCATION is not.** Selection on a
single noisy minimum inherits winner's curse, and the generation results ran on exactly
those minima. Report the selected checkpoint WITH the curve, and treat location as a
property of the data order unless two seeds agree.
