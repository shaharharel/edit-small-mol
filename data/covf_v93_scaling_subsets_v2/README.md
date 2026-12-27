# Nested publication-level scaling subsets (uncapped E2)

Built by `scripts/ops/build_scaling_subsets.py` from
`data/covf_v93_panels_uncapped/pair_level/matched_core_train_v1.jsonl`
(sha256 `b146f7dddbf56b0d`, 9,659 rows, 913 publications), seed 20261222.

| subset | target | realized | rows | publications | prompt groups | distinct M2 targets | distinct products | steps / grouped epoch |
|---|---|---|---|---|---|---|---|---|
| `train_frac010.jsonl` | 10% | 10.4% | 1,004 | 97 | 256 | 939 | 903 | 16 |
| `train_frac025.jsonl` | 25% | 25.8% | 2,491 | 224 | 588 | 2,376 | 2,286 | 37 |
| `train_frac050.jsonl` | 50% | 50.0% | 4,833 | 446 | 1,172 | 4,574 | 4,472 | 74 |
| `train_frac100.jsonl` | 100% | 100.0% | 9,659 | 913 | 2,417 | 9,172 | 9,035 | 152 |

**The realized fraction is printed beside the target and the target is never quoted as achieved.**
A publication is indivisible, so a record-count target cannot be hit exactly.

## Nesting is a property of the construction, and is also verified

Publications are shuffled once under the seed; each subset is a PREFIX of that single order. So
nesting holds by construction rather than by luck — drawing each subset independently would train
the 25% run on data the 50% run never saw, and a curve built from those is not a curve.

Verified anyway, **by row membership and not only by publication set**:

```
frac010 subset of frac025: YES (1004 of 2491 rows)
frac025 subset of frac050: YES (2491 of 4833 rows)
frac050 subset of frac100: YES (4833 of 9659 rows)
publication overlap in each increment: 0, 0, 0
```

## This is an INDEPENDENTLY-OPTIMIZED comparison, not a matched-compute one

Early stopping runs independently per subset: each finds its own best checkpoint and they do not
share a budget. **The two framings answer different questions and collapsing them is how a scaling
claim gets made from a compute difference.**

The asymmetry is large and must travel with any result: **a grouped epoch is 16 steps on frac010
and 152 on frac100**, so the same `--epochs 5` gives the 10% run 80 optimizer updates and the
100% run 760. A matched-compute variant would have to equalize steps, which means many more
epochs on the small subset and therefore much heavier repetition — a different experiment, not a
fairer version of this one.

**The monitor and evaluation panels are untouched** by the builder: the subsets vary training
data only. Report at each run's SELECTED checkpoint: actual optimizer updates, unique examples,
prompts, reasoning fields and products consumed — parsed from `example_ids` and joined on
`pair_uid`, never on `rowN`.
