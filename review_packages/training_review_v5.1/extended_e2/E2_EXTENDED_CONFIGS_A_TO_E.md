# Extended uncapped-E2 configurations A–E — budgets, measured

Panel: `data/covf_v93_panels_uncapped/pair_level/matched_core_train_v1.jsonl`
(sha256 `b146f7dddbf56b0d`, **9,659 records**, 1,261 episodes, all eligible for all four arms).
Accumulation 16, seed 20261222. Computed by `scripts/ops/e2_config_budgets.py`, which imports
the samplers the trainer itself uses rather than reimplementing them.

> **EVERY EPOCH COUNT BELOW IS A MAXIMUM SAFETY BUDGET, NEVER A TARGET AND NEVER A MINIMUM.**
> Early stopping is on in all five. Every arm measured so far degrades after an early minimum —
> seven replications — so most runs are expected to stop well short of these numbers, and that
> is the system working. A run that converges after one epoch with the best held-out value is a
> success. **GPU time is not to be spent extending a deteriorating curve to reach an epoch
> number**; it goes to the next informative experiment.

## The budgets — five quantities, because "epochs" names none of them

| config | task | sampler | LR | max budget | **optimizer steps** | grouped prompt epochs | row epochs | coverage passes | examples presented |
|---|---|---|---|---|---|---|---|---|---|
| A reference | M2 | grouped | 3e-5 | 5 ep | **760** | 5 | 1.251 | 1.255 | 12,085 |
| B conservative | M2 | grouped | 1e-5 | 10 ep | **1,520** | 10 | 2.502 | 2.511 | 24,170 |
| C coverage-first | M2 | product_coverage | 3e-5 | 3 passes | **276** | 1.816 | 0.454 | 3 | 4,389 |
| D repetition-aware | M2 | grouped | 3e-5 | 5 ep | **760** | 5 | 1.251 | 1.255 | 12,085 |
| E planner | M3-R | grouped | 3e-5 | 5 ep | **760** | 5 | 1.251 | 4.889 | 12,085 |
| E generator | M3-M | grouped | 3e-5 | 5 ep | **775** | 5 | 1.280 | 1.284 | 12,360 |

**Panel denominators**, which every percentage must carry: 9,659 distinct rows · 2,417 distinct
prompt groups · 106 coverage rounds · 9,626 coverage slots · 9,172 distinct M2 supervision
targets · **1,258 distinct M3-R supervision targets**.

## Three things the table makes visible that an epoch count hides

**1. Five grouped epochs is 1.251 ROW epochs.** A grouped epoch presents one product per prompt
— 2,417 examples, 25% of the 9,659 rows. So even config A at its *maximum* budget passes over
the rows about 1.25 times. **162 steps at effective batch 16 exposed at most 2,592 of 9,659
records and was not full-data training; A at 760 steps is not either.**

**2. C is NOT a single-factor change from A as specified, and cannot be made one.** 3 coverage
passes is 276 steps against A's 760 — a 2.75× smaller compute budget on top of the sampler
change. And it cannot be fixed by adding passes: **exhausting ALL 106 coverage rounds reaches
only 671 steps** (9,626 examples), still short of A's 760.

| coverage passes | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 106 (all) |
|---|---|---|---|---|---|---|---|---|
| examples | 2,417 | 3,579 | 4,389 | 5,546 | 7,165 | 8,565 | 9,486 | 9,626 |
| steps | 152 | 225 | 276 | 349 | 451 | 544 | 615 | **671** |

So the honest options are (a) run C as an **independently-optimized** arm and never call it
compute-matched, or (b) match on steps by wrapping into a second coverage cycle, which changes
what "coverage-first" means. **Labelled here as a two-factor comparison — sampler AND budget —
rather than shipped as one.** Note the striking consequence: A presents *more* examples (12,085)
than complete coverage (9,626) while covering *less* unique ground, because grouped repeats one
product per prompt per epoch.

**3. E is a different TASK, so it is not a single-factor change from A at all.** Its control is
the production M3-R / M3-M runs, not A. The two E arms are near-matched to each other (760 vs
775 steps). **And M3-R has only 1,258 distinct supervision targets against M2's 9,172**, so five
grouped epochs is 4.889 coverage passes for the planner — the planner re-sees its supervision
nearly five times where the generator sees its own 1.28 times. That asymmetry is the reason E
exists and it must be stated with the result, not discovered afterwards.

## Flag readiness — grepped, not assumed

Every flag A–E needs **exists in the deployed tree**:
`--sampler {grouped,row_uniform,product_coverage,global_product_dedup}` · `--lr` · `--epochs` ·
`--steps` · `--tasks` · `--accum` · `--reasoning-repetition-mode` ·
`--reasoning-multiplicity-alpha` · `--normalization` · `--field-weight` · `--structure-weight` ·
`--patience-epochs` · `--eval-every` · `--warmup-frac`.

Two I first reported as missing were a **wrong-name search**, not an absence: the flags are
`--steps` and `--tasks`, not `--max-steps` and `--task`. A grep for the wrong name returns a
clean zero and proves nothing.

**`--eval-every` now requires `--patience-epochs` or `--no-early-stop`** — with early stopping
mandatory, configs using a step cadence must pass `--patience-epochs`, or they will be refused.

**A non-grouped sampler must be given an explicit step count** (`run_carry_to_162.sh` exits 79
otherwise), so C must state `--steps` rather than deriving it from `--epochs`.

## What is NOT ready

- **D's repetition-aware loss has never been trained**, only unit-tested, with its effective
  per-field coefficients measured on the panel. It is IMPLEMENTED AND TESTED, not validated.
- Warmup exists at 3% in every run (measured from the LR trace: 4e-5 → 1e-4 over steps 0–3).
  **What is untested is a different fraction**, not warmup.
