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
