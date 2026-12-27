# E2 reference training configurations — M1, M2 and M3 (M3 at P0)

**M3 is a PRIMARY E2 architecture alongside M1 and M2.** These reference runs are prioritized
ahead of any large hyperparameter search.

Panel: `data/covf_v93_panels_uncapped/pair_level/matched_core_train_v1.jsonl`, sha256
`b146f7dddbf56b0d`, **9,659 records / 1,261 episodes / 913 publications**, all eligible for all
four arms. Monitor: `data/covf_v93_panels/monitor_only_v3.jsonl`, 240 rows / 24 publications —
**unchanged across every run**, and verified to have zero publication overlap with M1's and M2's
consumed training papers.

> **EARLY STOPPING IS ON FOR EVERY RUN, WITHOUT EXCEPTION.** No diagnostic disables it unless
> separately authorized. Epoch counts are **maximum safety budgets, never targets and never
> minimum durations**. Degradation after an early minimum has seven replications across
> samplers, learning rates, seeds and field weights, so most runs are expected to stop early —
> that is the system working. A run that converges after one epoch with the best held-out value
> is a success, and **no GPU time is spent extending a deteriorating curve to reach an epoch
> number**; it goes to the next informative experiment.

## The three reference runs

| | M1 | M2 | M3-R (planner) | M3-M (generator) |
|---|---|---|---|---|
| inputs | parent, objective | parent, objective | parent, objective | parent, objective, **hypothesis, strategy** |
| outputs | product | hypothesis, strategy, product | hypothesis, strategy | product |
| sampler | grouped | grouped | grouped | grouped |
| LR | 3e-5 | 3e-5 | 3e-5 | 3e-5 |
| max budget | 5 epochs | 5 epochs | 5 epochs | 5 epochs |
| **optimizer steps (max)** | **760** | **760** | **760** | **775** |
| grouped prompt epochs | 5 | 5 | 5 | 5 |
| row epochs | 1.251 | 1.251 | 1.251 | 1.280 |
| coverage passes | 1.255 | 1.255 | **4.889** | 1.284 |
| examples presented | 12,085 | 12,085 | 12,085 | 12,360 |
| distinct supervision targets | 9,035 | 9,172 | **1,258** | 9,035 |

**The M3 asymmetry is the reason M3 is two runs and must be stated with any M3 result.** M3-R
has **1,258** distinct supervision targets against M3-M's 9,035, so five grouped epochs is
**4.889 coverage passes for the planner against 1.284 for the generator** — the planner re-sees
its supervision nearly four times more often. This is exactly the repetition pattern the
reviewer's memorization mechanism identifies: reasoning re-presented while products keep
arriving, with held-out reasoning deteriorating while held-out product does not.

## Invocation

```
PYTHONPATH=src python -m sarsmith_model.cli train \
  --records data/covf_v93_panels_uncapped/pair_level/matched_core_train_v1.jsonl \
  --monitor data/covf_v93_panels/monitor_only_v3.jsonl \
  --tasks <M1|M2|M3-R|M3-M> --sampler grouped \
  --lr 3e-5 --epochs 5 --accum 16 --warmup-frac 0.03 --clip 1.0 \
  --rank 32 --alpha 64 --dropout 0.05 \
  --run-dir <FRESH directory> --model <ChemDFM-v2.0-14B>
```

### P0 BUDGET DEFECT, FIXED — what this invocation would have run before

The invocation above passes `--epochs` and no `--steps`. Until commit `825f0d7`+1 that
resolved to a **20-step run with ZERO trained evaluation points**, because `--steps`
defaulted to 20, the epoch derivation required `steps <= 0`, and the reset that cleared it
was nested inside `if a.config` — which this invocation does not use.

| config | resolved steps AFTER | would have run BEFORE | stopper ceiling after / before | trained eval points after |
|---|---|---|---|---|
| M1 / M2 / D / E-planner reference | **760** | 20 | 5.0 / 3.0 | 10 |
| B conservative | **1,520** | 20 | 10.0 / 3.0 | 20 |
| E-generator | **775** | 20 | 5.0 / 3.0 | 10 |
| C coverage-first | 276 | 276 | 3.0 / 3.0 | 3 |

At 152 steps/epoch the first evaluation falls at step 76, so a 20-step run produced
`eval_at: []` — **it finished before its first trained evaluation, and completed, logged
cleanly and wrote checkpoints while doing so.** C was unaffected by the budget defect
because a non-grouped sampler requires an explicit `--steps`; it was still subject to the
3.0 ceiling.

**Every completed run is unaffected.** `run_carry_to_162.sh` passes `--steps "$STEPS"` with
`STEPS=0`, an explicit zero, which satisfied `steps <= 0` and fired the derivation; the
arms' `resolved_config.json` records `config_path: None` and the grouped P4 arm resolves to
`steps 162, eval_every 13`. The production and diagnostic paths used the **same** launcher
and the **same** mechanism, so the existing results stand unqualified.

Three independent protections now exist: the parser derives whenever `--epochs` is given
without `--steps` (with or without `--config`); a grouped run specifying **both** horizons
is **refused** as ambiguous; and the preflight **refuses any run whose schedule has zero
trained evaluation points**, printing the resolved horizon and the full schedule before the
model loads. The resolved values are written to `resolved_budget.json` in the run directory.

**`--run-dir` must be fresh.** `train` without `--resume-from` refuses a directory holding any of
`early_stopping.json`, `train_log.jsonl`, `train_*.json`, `ck_step_*` or `snapshot_best_step_*`,
with **no override flag** — a bypass would be reached for in exactly the hurried circumstances
that cause a collision. A second writer really did enter a run directory once and would have
overwritten checkpoints within five minutes.

**A step cadence needs `--patience-epochs`.** `--eval-every` is refused unless patience is in a
cadence-invariant unit (or stopping is off, which is not permitted here): patience counted in
EVALUATIONS means a denser cadence silently shortens training.

## What these runs are and are not being asked to fix

On 381 E2Dev queries at K=10 **every trained-arm contrast spans zero**: M1 is not separable from
a rules baseline, M3 is not separable from M1, and both lose to an off-the-shelf MMP model. The
frozen control generates valid chemistry on 87.7% of attempts and closes a tag on 0.1%, while M1
closes on 86.4%.

**So what training demonstrably installs is the output contract; the chemistry gain is not
established.** Expanded training is the right next move because the selected checkpoints saw
**432 examples** — but it must not be presented as fixing a measured deficit, because no such
deficit has been measured. The scaling curve is the experiment that tests whether more
independent publications, hypotheses, strategies and molecular contexts help; additional
exposure within the same capped population does not test that.
