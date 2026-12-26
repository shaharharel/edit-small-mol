# Consolidated training runs — every completed SARsmith run (2026-12-27)

**Reconstructed from artifacts only. No GPU, no host access, no new runs.** Wall times and
peak memory are MEASURED from each run's own `train_log.jsonl` (`step_seconds`,
`cuda_max_mem_gib`, `tokens_per_s`), not the earlier estimates.

> **MONITOR COMPARABILITY.** Monitor values are comparable across the weighting arms ONLY
> because the monitor is PINNED at the reference field weights. Had it followed the training
> weights, each arm would have been scored by a differently weighted average of its own
> objective, and a lower number could mean a better model OR just a different ruler.

> **MINIMUM LOCATION IS A PROPERTY OF DATA ORDER, NOT OF THE ARM.** Grouped puts it at
> eval index 4 (step 52) in every arm measured; row-uniform at index 2 (step 26) in both
> seeds; M1's own runs moved 26 → 52 across seeds. The selected checkpoint is reported WITH
> its curve.

> **TRAJECTORY WOBBLE IS NOT AN UNCERTAINTY ESTIMATE** and is never used as a significance
> bar: it mixes the systematic post-minimum rise with measurement noise. Paired paper-level
> differences, clustered bootstrap intervals, seed replication, best-checkpoint and
> matched-budget comparisons are FIVE SEPARATE quantities, reported separately.

## 1. Configuration and measured cost

| run | task | sampler | lr | field weights (h/s/p/_st) | steps | wall h | s/step | ex/s | tok/s | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| `m1` | M1 | grouped | 0.0001 | not_reconstructable | 81 | 0.25 | 11.4 | 1.4 | 68.1 | 30.63 |
| `m2` | M2 | grouped | 0.0001 | not_reconstructable | 108 | 0.34 | 11.36 | 1.406 | 178.4 | 30.97 |
| `m3r` | M3-R | grouped | 0.0001 | not_reconstructable | 108 | 0.34 | 11.41 | 1.402 | 110.9 | 30.58 |
| `m3m` | M3-M | grouped | 0.0001 | not_reconstructable | 108 | 0.35 | 11.55 | 1.381 | 67.5 | 30.9 |
| `p4_grouped_s1` | M2 | grouped | 0.0001 | not_reconstructable | 162 | 0.5 | 11.08 | 1.428 | 182.1 | 30.97 |
| `p4_grouped_s777` | M2 | grouped | 0.0001 | not_reconstructable | 162 | 0.5 | 11.27 | 1.418 | 179.3 | 30.97 |
| `p4_rowuniform_s1` | M2 | row_uniform | 0.0001 | not_reconstructable | 162 | 0.58 | 12.82 | 1.249 | 157.0 | 30.95 |
| `p4_rowuniform_s777` | M2 | row_uniform | 0.0001 | not_reconstructable | 162 | 0.57 | 12.62 | 1.269 | 160.8 | 30.97 |
| `weighting_structure_only` | M2 | grouped | 0.0001 | -/-/-/- | 162 | 0.51 | 11.48 | 1.392 | 175.6 | 30.97 |
| `weighting_balanced` | M2 | grouped | 0.0001 | -/-/-/- | 162 | 0.55 | 12.43 | 1.276 | 160.9 | 30.97 |

**Total measured stepping time across all 10 runs: 4.49 GPU-hours.** This EXCLUDES model
load and panel build — it is stepping time only, which the table states rather than smooths.

## 2. Actual exposure and unique coverage

Parsed from `example_ids` — what entered the optimizer, not what a replay predicts — joined
on `pair_uid`, which is unique per panel record and so bypasses `rowN` entirely. **0
unresolved uids in every run.** Records, prompts, plans, products and papers move
INDEPENDENTLY, so all five are given; record coverage alone answers none of the questions.

| run | at | records | prompts | plans | products | papers |
|---|---|---|---|---|---|---|
| `m1` | selected | 432 | 432 | 289 | 419 | 272 |
| `m1` | stop | 1057 | 849 | 463 | 996 | 408 |
| `m2` | selected | 849 | 849 | 463 | 805 | 408 |
| `m2` | stop | 1267 | 849 | 465 | 1195 | 408 |
| `m3r` | selected | 849 | 849 | 463 | 803 | 408 |
| `m3r` | stop | 861 | 849 | 465 | 815 | 408 |
| `m3m` | selected | 861 | 849 | 465 | 817 | 408 |
| `m3m` | stop | 1274 | 849 | 465 | 1202 | 408 |
| `p4_grouped_s1` | selected | 832 | 832 | 456 | 789 | 405 |
| `p4_grouped_s1` | stop | 1554 | 849 | 465 | 1462 | 408 |
| `p4_grouped_s777` | selected | 832 | 832 | 458 | 792 | 402 |
| `p4_grouped_s777` | stop | 1554 | 849 | 465 | 1458 | 408 |
| `p4_rowuniform_s1` | selected | 416 | 255 | 227 | 413 | 215 |
| `p4_rowuniform_s1` | stop | 2592 | 723 | 428 | 2498 | 381 |
| `p4_rowuniform_s777` | selected | 416 | 234 | 205 | 410 | 194 |
| `p4_rowuniform_s777` | stop | 2592 | 721 | 439 | 2494 | 386 |
| `weighting_structure_only` | selected | 832 | 832 | 456 | 789 | 405 |
| `weighting_structure_only` | stop | 1554 | 849 | 465 | 1462 | 408 |
| `weighting_balanced` | selected | 832 | 832 | 456 | 789 | 405 |
| `weighting_balanced` | stop | 1554 | 849 | 465 | 1462 | 408 |

## 3. Curves, best and final

| run | frozen (step 0) | min | min at eval idx | final | n evals | selected checkpoint |
|---|---|---|---|---|---|---|
| `m1` | 1.310163 | 0.236983 | 1 | 0.249526 | 4 | snapshot_best_step_000027 |
| `m2` | 1.77116 | 1.31396 | 2 | 1.372363 | 5 | snapshot_best_step_000054 |
| `m3r` | 2.152441 | 1.614041 | 2 | 1.690153 | 5 | snapshot_best_step_000054 |
| `m3m` | 0.581791 | 0.219998 | 2 | 0.226406 | 5 | snapshot_best_step_000054 |
| `p4_grouped_s1` | 1.77116 | 1.308601 | 4 | 1.482506 | 14 | snapshot_best_step_000052 |
| `p4_grouped_s777` | 1.77116 | 1.319848 | 4 | 1.481549 | 14 | snapshot_best_step_000052 |
| `p4_rowuniform_s1` | 1.77116 | 1.355349 | 2 | 1.497472 | 14 | snapshot_best_step_000026 |
| `p4_rowuniform_s777` | 1.77116 | 1.362426 | 2 | 1.48048 | 14 | snapshot_best_step_000026 |
| `weighting_structure_only` | 1.77116 | 1.336066 | 4 | 1.504224 | 14 | snapshot_best_step_000052 |
| `weighting_balanced` | 1.77116 | 1.324207 | 4 | 1.492132 | 14 | snapshot_best_step_000052 |

Full per-eval curves are in `RUNS.json` under each run's `curve`.

## 4. Per-field VALIDATION losses (monitor re-score, 24 publications)

`control_reproduces_recorded_value` is `True` where the checkpoint was an eval point and the
re-score reproduced the value training itself recorded; `None` at steps 40/80, which were
never eval points and so have NO recorded value to reproduce. **A pass/fail scan must test
`is False`, or an uncontrolled checkpoint looks like one that passed.**

**m1**

| checkpoint | aggregate | control | _structure | product |
|---|---|---|---|---|
| frozen | 1.310163 | True | 2.05722 | 0.56311 |
| snapshot_best_step_000027 | 0.236983 | True | 0.01704 | 0.45693 |
| ck_step_000040 | 0.240801 | None | 0.01926 | 0.46234 |
| ck_step_000080 | 0.249824 | None | 0.0249 | 0.47475 |
| ck_step_000081 | 0.249526 | True | 0.02474 | 0.47431 |

**m2**

| checkpoint | aggregate | control | _structure | hypothesis | product | strategy |
|---|---|---|---|---|---|---|
| frozen | 1.77116 | True | 0.35485 | 3.22613 | 0.47309 | 3.03057 |
| snapshot_best_step_000027 | 1.336444 | True | 0.06165 | 2.57539 | 0.4319 | 2.27683 |
| snapshot_best_step_000054 | 1.31396 | True | 0.04524 | 2.54018 | 0.43006 | 2.24035 |
| ck_step_000040 | 1.323744 | None | 0.03757 | 2.53182 | 0.43554 | 2.29005 |
| ck_step_000080 | 1.423445 | None | 0.04886 | 2.8029 | 0.43528 | 2.40674 |
| ck_step_000108 | 1.372363 | True | 0.03382 | 2.69112 | 0.43016 | 2.33434 |

**m3r**

| checkpoint | aggregate | control | _structure | hypothesis | strategy |
|---|---|---|---|---|---|
| frozen | 2.152441 | True | 0.18598 | 3.21182 | 3.05952 |
| snapshot_best_step_000027 | 1.63584 | True | 0.05057 | 2.56209 | 2.29486 |
| snapshot_best_step_000054 | 1.614041 | True | 0.02843 | 2.55442 | 2.25926 |
| ck_step_000040 | 1.629254 | None | 0.02672 | 2.54161 | 2.31943 |
| ck_step_000080 | 1.771409 | None | 0.02978 | 2.82738 | 2.45706 |
| ck_step_000108 | 1.690153 | True | 0.02435 | 2.70678 | 2.33933 |

**m3m**

| checkpoint | aggregate | control | _structure | product |
|---|---|---|---|---|
| frozen | 0.581791 | True | 0.64838 | 0.5152 |
| snapshot_best_step_000027 | 0.229391 | True | 0.02277 | 0.43602 |
| snapshot_best_step_000054 | 0.219998 | True | 0.01449 | 0.4255 |
| ck_step_000040 | 0.226965 | None | 0.02034 | 0.43359 |
| ck_step_000080 | 0.235518 | None | 0.03219 | 0.43885 |
| ck_step_000108 | 0.226406 | True | 0.01547 | 0.43734 |

## 5. Paired publication-level uncertainty

The only paired clustered intervals computed so far, balanced − reference at step 52, 100,000
resamples, **resample unit = PUBLICATION** (240 monitor rows over 24 publications are not
independent):

| field | n | reference | balanced | paired diff 95% CI | W/L | leave-one-pub-out |
|---|---|---|---|---|---|---|
| `_structure` | 24 | 0.05206 | 0.13786 | [+0.06649, +0.10538] | 0/24 | stable |
| `hypothesis` | 24 | 2.53216 | 2.51686 | [−0.03619, +0.00133] | 12/12 | **FRAGILE** |
| `product` | 24 | 0.43042 | 0.42099 | [−0.01583, −0.00343] | 20/4 | stable |
| `strategy` | 24 | 2.21976 | 2.22112 | [−0.01972, +0.02414] | 12/12 | stable |

**The aggregate says balanced is worse; the product field says it is BETTER.** The aggregate
ordering is carried by `_structure`, which balanced down-weighted to 0.1 on purpose. One seed
per arm. `hypothesis` is FRAGILE — its sign depends on a single publication of 24 — and is not
counted as a second win.

**Not yet computed:** paired intervals for the four production arms' frozen→selected→later
product-loss changes. The per-paper values exist in the re-score artifacts, so this is exact
arithmetic over numbers already on disk, not a re-measurement.

## 6. Idle time over the last 24 h — `not_reconstructable`, with the reason

| machine | idle time | basis |
|---|---|---|
| ai-gpu-a100 (A) | `not_reconstructable` | ledger unusable (below); backup mtimes are COPY times |
| ai-gpu-a100-b (B) | `not_reconstructable` | no ledger in the artifact set |

**The health ledger cannot support this and saying so is the honest answer:**

    lines in A_ledger/health.jsonl               124
    lines beginning with `{`                      64   <- the rest are torn fragments
    records recovered by rejoining                 7
    unrecoverable fragments                       57
    UTC span covered            2026-12-25T20:58:20Z .. 21:05:02Z  = 6.7 MINUTES
    hosts / runs                ai-gpu-a100 only / m0hsy_shards only
    samples with gpu_util == 0                     0

The file is torn by concurrent appends — one record splits mid-value across two lines
(`"fault_hits":0` then `0,"checkpoints":0`). It covers **6.7 minutes on 2026-12-25**, one host,
one run, roughly 15 hours before the window of interest, and contains **no idle samples at
all**.

**Two traps avoided rather than fallen into.** The artifact files' mtimes are the times the
LEAD COPIED them off-host, not when the runs ran, so an idle gap computed from them would be
measuring the backup. And the logs give run DURATIONS (`step_seconds`) but no absolute start
times, so durations cannot be placed on a clock to find the gaps between them.

**What IS measurable: 4.49 GPU-hours of stepping across all 10 runs.** Total compute consumed
is not the same quantity as idle time and is not offered as a substitute.

**Clock note:** GCP hosts timestamp in **UTC**, the laptop is **IST (+2)**. The ledger's
window is 20:58–21:05 UTC = 22:58–23:05 IST. Reading a host timestamp as local is a silent +2 h
error in any derived figure.

## 7. New in this consolidation

**Row-uniform reaches FEWER prompts while consuming MORE records.** At matched steps:

    p4_grouped_s1      1,554 records -> 849 of 849 prompts
    p4_rowuniform_s1   2,592 records -> 723 of 849 prompts
    at the SELECTED step: grouped 832 prompts, row-uniform 255

Row-uniform consumes 1.67× the records and reaches 126 FEWER prompts, because uniform row
sampling never draws some prompts at all. This strengthens the grouped-vs-row-uniform reading
on a dimension the monitor curves do not show.

**M3-M has the lowest product loss of any arm: 0.4255 at step 54**, against M2's 0.43006 and
M1's 0.45693 — the arm handed the gold hypothesis and strategy in its prompt.

**The exposure reconstruction independently reproduces the recorded table**, e.g. M1 selected =
432 records / 432 prompts / 289 plans / 419 products / 272 papers, computed here from the
`example_ids` by a different route than the original. Agreement on five quantities across two
routes is a cross-check; agreement on one would not have been.

## 8. Artifact defects found while consolidating

- **`p4_grouped_s1`'s log holds TWO runs.** 208 rows, step decreasing 161 → 0 at row 162: a
  second dispatch entered the same run directory. Only run 1 (rows 0–161) is used here; summing
  both would have reported a 208-step run that never happened and inflated its wall time. The
  log was NOT edited in place, since truncating it destroys the evidence.
- **`task` is PRESENT AND None in every `resolved_config.json`**, and `arms` is the ADAPTER
  LIST — identical `['M1','M2','M3-R','M3-M']` in all ten runs. Reading `arms[0]` reports M1
  for every run including the M2 and M3 ones. The trained task is recoverable only from
  `run_dir`'s basename.
- **`resolved_config.json` is FLAT**, with no nested `config` key. An earlier version of the
  consolidator looked for one and reported every field as `not_reconstructable` — a defaulted
  lookup producing a clean, uniform absence that looked like missing artifacts rather than a
  wrong key.

## 9. Conclusions that CHANGED since the last review

**1. Undertraining is REFUTED for this configuration.** Carrying to 162 steps with the stop
rule recorded but not acted on: step 26 reaches 0.2375 and **117 further optimizer steps never
beat it**, drifting to 0.2538. The early stop did not cut off improvement; there was none to
cut off. This overturns the prior position — mine — that only "the stop rule fired" was
supported and "converged" was not. The distinction is real in general and empty here. The LR
arm then met **1 of 3** pre-registered criteria, so `FINDINGS.md` needed no correction.

**2. Both static reweightings land WORSE than reference on the aggregate** — REF 1.3086 <
balanced 1.3242 < structure-only 1.3361, all minima at step 52, one seed each. This could only
be learned by retraining: offline reselection reranks checkpoints that exist and cannot show
that a reweighting TRAINS to a worse minimum. **But §5 qualifies it: on the product field
balanced is BETTER, 20/4 and LOPO-stable.** Both statements ship.

**3. The sampler moves WHERE the minimum falls, not how low.** Minimum location reproduces per
sampler across seeds (grouped 52/52, row-uniform 26/26) while the value differs by ~3% inside
both arms' own spread, and the arms are indistinguishable by step 162. An earlier claim that
grouped led at 11 of 13 evals did NOT replicate — 7 of 13 on the second seed — because the
early portion of a curve is not a sample of the curve.

**4. The reviewer's reasoning-memorization mechanism SUPERSEDES my formatting-share account of
the plateau.** Epoch 2 adds 2 new hypothesis-strategy combinations against 390 new products;
training reasoning loss halves while held-out reasoning gets WORSE (hypothesis +0.15094 CI
[+0.08122, +0.22632], strategy +0.09399 [+0.03981, +0.14843], product +0.00010 spanning zero).
My account only ever explained why the stop rule fired, never why held-out reasoning
deteriorated.

**5. The 456-row shortfall was never missing data** — 139,360 headline rows minus 456
held-out-programme rows removed AFTER the population build = 138,904 exactly. Two STAGES, not
two amounts. BROAD is now 116,750 EXACT, so that shortfall genuinely was the degraded Claude
cohort.

**6. The approved publication-level quarantine is more aggressive than the original logic.**
All 17 structural records resolved `pair-level quarantine` and `quarantined_papers_both_engines`
is EMPTY: the original run escalated to paper level for nothing. 23 pair rows against 797.

## 10. Implementation readiness

Verified mechanically against the deployed tree — flag presence by `--help`, symbols by
definition count, coverage by test count. **A flag that does not exist is MISSING, not
prepared**: both weighting ablations were once reported prepared when neither was expressible.

| item | status | evidence |
|---|---|---|
| Uncapped training pipeline | **IMPLEMENTED AND TESTED** | `--max-train-episodes` present in `data.cli`; uncapped build RAN to completion (1,261 episodes / 9,659 rows, `cap_bound False`) |
| Corrected coverage sampler | **IMPLEMENTED AND TESTED** | `coverage_rounds`, `global_product_dedup_order`, `_target_key` defined; 849/849 prompts and 3,626/3,626 combinations verified on the real panel; 14 tests |
| Repetition-aware reasoning loss | **IMPLEMENTED AND TESTED** | `--reasoning-repetition-mode`, `--reasoning-multiplicity-alpha`, `--normalization` present; `repetition_weights`, `multiplicity_weights`, `exposure_decay_weight` defined; effective coefficients measured on the real panel; 37 tests |
| Alternative loss weighting | **IMPLEMENTED AND TESTED** | `--field-weight` present; **both arms trained to 162 steps**; gradient-level tests prove the knob changes the optimization and that a uniform rescale is a no-op |
| M1/M2 matched exposure | **IMPLEMENTED AND TESTED** | reconstructed from `example_ids`: at step 27 both consumed 432 records / 432 prompts / 289 plans / 419 products / 272 papers, identical on every quantity |
| M3 independent planner/generator schedules | **IMPLEMENTED AND TESTED** | one target-keyed mechanism yields M3-R 861 and M3-M 3,626 from the same panel; the fixture test fails against a product-keyed sampler |
| Matched-seed plan intervention | **PARTIAL** | `matched_seeds` exists only as a profile flag in `src/sarsmith_eval/profiles.py` (T3 interventions, 3 seeds). **No training-side or generation-side intervention is implemented**; the design is specified, the mechanism is not |
| Early stopping | **IMPLEMENTED AND TESTED** | `--no-early-stop`, `--eval-every` present; `--eval-every` is REFUSED without `--no-early-stop` because patience counts evaluations; integration tests present |
| Smoothed checkpoint selection | **MISSING** | `smooth` appears **0 times** in `trainer.py` and `cli.py`. Selection is still the single noisy minimum, which §9.3 shows is a property of data order |
| Checkpoint resume | **IMPLEMENTED AND TESTED** | `--resume-from` present; `test_checkpoint_resume.py` holds 5 tests including the partial-adapter-restore refusal — which **skips on a fresh clone**, see the test README |
| Multi-machine dispatch | **IMPLEMENTED UNTESTED** | launchers committed (`run_carry_to_162.sh`, `run_monitor_rescore.sh`, `run_monitor_rescore_weighting.sh`) with argument guards and distinct exit codes; **no automated test** — and a double-dispatch into one run directory really happened, which the run-dir reservation guard now refuses |
| Provenance and monitoring | **IMPLEMENTED AND TESTED** | `code_sha256` and `data_fingerprint` recorded per run and verified identical across hosts; rendered prompt + sha recorded; monitor decoupled from training weights with a sibling test asserting it does NOT follow them; run-dir reservation is atomic (12-process race test) |

**Not ready and on the critical path:** smoothed checkpoint selection (MISSING) and the
matched-seed plan intervention (PARTIAL) — the latter being the mechanism for the strongest
preliminary reasoning result, M3's plan-conditioned clustering.

## 11. Smoothed checkpoint selection, beside the argmin (offline re-selection)

Recomputed from each run’s own `early_stopping.json` with no retraining. The smoothed choice
is reported BESIDE the argmin, never instead of it. **The frozen untrained reference is
excluded** from both the choice and every smoothing window: letting M2’s 1.7712 into the first
trained point’s window would inflate it and could move the selection, which would look like a
finding.

| run | trained evals | argmin idx | argmin value | smoothed idx (w=3) | its raw value | agree | too short to smooth | idx at w=1/3/5/7 |
|---|---|---|---|---|---|---|---|---|
| `m1` | 3 | 1 | 0.236983 | 1 | 0.236983 | True | True | 1/1/refused/refused |
| `m2` | 4 | 2 | 1.313960 | 1 | 1.336444 | False | True | 2/1/refused/refused |
| `m3r` | 4 | 2 | 1.614041 | 1 | 1.635840 | False | True | 2/1/refused/refused |
| `m3m` | 4 | 2 | 0.219998 | 1 | 0.229391 | False | True | 2/1/refused/refused |
| `p4_grouped_s1` | 13 | 4 | 1.308601 | 3 | 1.325788 | False | False | 4/3/2/1 |
| `p4_grouped_s777` | 13 | 4 | 1.319848 | 3 | 1.327163 | False | False | 4/3/2/1 |
| `p4_rowuniform_s1` | 13 | 2 | 1.355349 | 3 | 1.380610 | False | False | 2/3/1/1 |
| `p4_rowuniform_s777` | 13 | 2 | 1.362426 | 3 | 1.391475 | False | False | 2/3/2/1 |
| `weighting_structure_only` | 13 | 4 | 1.336066 | 3 | 1.342606 | False | False | 4/3/2/1 |
| `weighting_balanced` | 13 | 4 | 1.324207 | 3 | 1.334115 | False | False | 4/3/2/1 |

**At window 3 the smoothed choice differs from the argmin in 9 of 10 runs.** That number
must not be read as "selection was unstable in 9 of 10 runs", for two reasons that belong in the
same breath as the figure:

- **The choice is WINDOW-DEPENDENT.** `p4_grouped_s1` marches 4 → 3 → 2 → 1 as the window
  widens from 1 to 7. Quoting one window without naming it is selecting on a free parameter.
- **Most of these curves are too short to smooth.** The production arms carry 3–4 trained
  evaluations, so a window of 3 already averages 75–100% of the curve, and a window of 5 or 7
  is REFUSED outright rather than silently clipped. `window_covers_most_of_curve` flags this
  per run instead of leaving a caller to notice.

**What this does NOT establish: that the smoothed checkpoint is BETTER.** The smoothed choice
has a higher raw monitor value by construction — the argmin is the lowest raw value by
definition — so the comparison cannot be made on the monitor at all. Deciding it needs held-out
generation per checkpoint, which is not authorized and is not claimed here. **The mechanism is
implemented and tested; which selection is better remains open.**
