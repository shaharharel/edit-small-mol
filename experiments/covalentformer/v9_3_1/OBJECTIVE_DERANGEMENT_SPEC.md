# Objective-derangement experiment — specification

**Author**: base-owner · **Date**: 2026-12-27 · **Status**: spec only, nothing run, no GPU consumed.

## 1. The question, and what this experiment can and cannot answer

**Does a trained arm condition its proposed edit on the stated OBJECTIVE?**

Four measurements on existing generations have failed to establish this, each for a different
reason, and together they define what a new experiment has to do:

| Finding | Measurement | Why it cannot answer the question |
|---|---|---|
| F60 / F65 | shuffled-query derangement of the PARENT | passed by every arm, **hardest or equally by a goal-blind one** — it measures parent-anchoring |
| F63 | across-category spread of edit character | **two goal-blind nulls disagree by 4.0x**, more than any trained arm departs from either |
| F64 | distance from the literature's edit distribution | the arm closest to the literature (DrugAssist) **recovers 0 of 46** |
| F66 | hit-conditioned edit character | descriptive; the hit group is **selected by having matched** |

**This experiment answers**: whether substituting a different query's objective, with everything
else held fixed, changes what an arm generates.

**It does not answer**: whether the arm's use of the objective is chemically *correct*. A model
could respond strongly to the objective and respond wrongly. Correctness needs a chemist reading
rationale against transformation, which is out of scope here and must not be smuggled in.

## 2. Eligibility — structural, derived, and a REFUSAL

An arm that cannot read the objective returns a clean null under this intervention, and that null
reads as *"the objective does nothing"*. **That is the manufactured-zero failure this project has
now hit seven times, and it would appear here in the single cell the experiment exists to test.**

The rule is **mechanical and derived from the task table itself**, not a hand-maintained list:

```python
from sarsmith_model.tasks import TASK_SPECS
ELIGIBLE = 'objective' in TASK_SPECS[task][0]        # [0] is CONSUMES
```

Verified against the live table:

```
task    CONSUMES                                      eligible
M1      parent_smiles, objective                      YES
M2      parent_smiles, objective                      YES
M3-R    parent_smiles, objective                      YES
M3-M    parent_smiles, objective, hypothesis, strategy YES
P-XY    parent_smiles                                 NO  — the only task with no objective
```

**Structurally ineligible, to be REFUSED rather than scored:**

- `mol2mol` — `goal_blind: True` and `discarded_input_fields: ['objective']` on **19,050 of
  19,050 rows**; `READINESS.md:59` states it consumes the parent SMILES only.
- `rules_frequent`, `rules_random` — `generate(vocab, parent_smiles, *, query_id, method,
  condition, seed, k)` takes **no objective parameter**; `rules.py:19` states the point is "what a
  method with NO understanding of the objective recovers from the same parent".
- `P-XY` — no objective by design, and `tasks.py` records why: *"an absent objective must not be
  read as a blank one."*

**The driver must exit non-zero on an ineligible arm**, naming the field list that disqualified
it. It must not accept a flag to override: the override would be reached for in exactly the
circumstances that produce the wrong number.

## 3. The M3 chain has TWO objective consumers — "derange the objective" is ambiguous

`M3-R` consumes the objective and produces the plan; `M3-M` consumes the objective **and the
plan** and produces the product. A single instruction to derange the objective does not say where.
**Three distinct experiments, and the spec requires the arm to declare which:**

| Mode | Derange at | Question answered |
|---|---|---|
| `planner` | M3-R only, real plan then flows on | does the PLAN depend on the objective? |
| `generator` | M3-M only, real plan held FIXED | does the product depend on the objective **given** the plan? |
| `end_to_end` | both stages | does the chain's output depend on the objective? |

`generator` is the most informative and the least obvious: it asks whether the objective adds
anything **beyond** the plan it already produced. If it does not, the objective's whole
contribution in M3 is mediated by the plan — which would be a positive architectural result, not a
null. M1 and M2 are single-stage and take `end_to_end` only.

## 4. Derangement construction

A **derangement**, never a resample or a shuffle: `sigma(q) != q` for every query. A shuffle leaves
fixed points holding their own objective while being reported as the null, diluting it toward the
real condition — the same reason the plan-intervention null is a derangement.

```
build over the ELIGIBLE query set only, after every exclusion is applied
reject and redraw until no fixed point remains        (n >= 2; refuse below)
record the permutation itself in the artifact, so the pairing is auditable
```

**Objective derangement must not be confused with parent derangement.** The parent, and for
`generator` mode the plan, stay with their own query. Only the objective string moves.

**Required refusal**: if the eligible set has fewer than 2 queries, or if all queries share one
objective string, refuse — a derangement over identical strings is the identity in disguise and
would report a null as a negative result.

## 5. Matched seeds — ALREADY GUARANTEED for the trained arms, and I got this wrong first

**My first draft of this section required a change to seed derivation. That was wrong: the
guarantee already exists, deliberately, and is documented twice in the module.**

```python
# src/sarsmith_model/inference.py
def derive_seed(stream, root_seed, query_id, *parts):
    """...``condition_id`` is NOT a part: matched arms must differ by their
       prompt and by nothing else."""
    key = "|".join([stream, str(int(root_seed)), str(query_id)] + [str(p) for p in parts])
```

and in the module docstring: *"`condition_id` is deliberately OUT of the derivation (the same
choice `baselines.lm.backends.attempt_seed` makes and for the same reason): matched arms must
differ by their prompt and not by their draws."*

**The objective lives in the PROMPT, not in the seed, so real and deranged at the same root seed
share their draws by construction.** No change is required and none should be made.

**How I got it wrong**: I read `attempt_rng_seed` in `src/sarsmith_eval/baselines/ids.py`, which
*does* put `condition_id` in its payload, and generalised it to the trained arms. **Two seed
functions exist in this codebase with opposite choices**, and the one I read governs the baseline
arms — every one of which is structurally ineligible for this experiment. **The mechanism I needed
was in the other module, and it had a comment saying exactly what it does and why.** This is the
claim-versus-decision rule: the `condition_id` exclusion reads like an omission and is a recorded
decision with its rationale beside it.

**A spec is a claim about a mechanism, so every mechanism it asserts must be read, not recalled.**
Both seed functions are now named here so the next reader does not repeat the substitution.

**Measured rather than asserted, both functions run side by side:**

```
baselines attempt_rng_seed, condition real vs deranged : 4260289437 vs 1338475708
                                                         DIFFER -- condition IS in the seed
inference  derive_seed, no condition parameter at all  : 4225097510 vs 4225097510
                                                         IDENTICAL -- matched draws for free
```

### 5.1 Two consequences that follow from reading it properly

- **The existing E2Dev M1 stream CAN serve as the real condition**, if its root seed is recorded
  and reused. The module states: *"nothing uses `num_return_sequences`, so for the direct methods
  prefix(10) of a K=50 stream IS what a K=10 run produces."* **This drops the experiment from three
  generated conditions to two** — see §8. It must still be verified by re-deriving a handful of
  seeds and comparing, not assumed from the docstring.
- **For M3 the product seed derives from `(plan_index, product_index)`**, so `generator` mode —
  plan held fixed, objective substituted — keeps the seed identical for free as well. But
  `assert_prefix_compatible` exists because **the chain's slot map depends on `n_plans`**, so a
  chain prefix is NOT stable across a change in plan count. Any chain condition must hold `n_plans`
  fixed, or the prefix comparison is invalid for a reason unrelated to the objective.

**Batching remains out**: it changes the RNG draw, so a batched run is a different condition.
Batch size 1, the verified configuration.

## 6. Non-vacuity control — on the RENDERED prompt, with its own control

A config assertion proves only that the config was written. The control must read the **prompt
body the model receives**:

```
for every attempt in the DERANGED condition:
    assert substituted_objective in rendered_prompt          # the new objective is present
    assert original_objective not in rendered_prompt         # the old one is GONE
for every attempt in the REAL condition:
    assert rendered_prompt == unintervened_prompt            # byte-identical
```

**The second block is the control on the control.** Without it the whole test can pass vacuously:
a renderer that ignores the substitution entirely would satisfy a check that only looked at the
deranged side.

**Edge case that must refuse rather than silently pass**: if the substituted objective is a
substring of the original (or vice versa), the `not in` assertion is unsound. Compare on the
**objective field's rendered span**, not by substring search over the whole body — the same defect
as the non-leakage guard that matched the word `direct` inside an objective's own prose.

Every arm must store `prompt`, `prompt_sha256` and `attempt_uid` per attempt. The gate path
(`op_infer`) stores a hash only; the scored path writes `raw_log.jsonl` with prompt text. **A hash
fingerprints a prompt; only the text says what was asked**, and this experiment's entire claim is
about what was asked.

## 7. The measurement, and the bar it must clear

**Statistic**: per query, the distance between the arm's real-condition output and its
deranged-condition output — paired, equal query weighting, publication-clustered intervals.

```
per query q:  d(q) = distance( char(real_q), char(deranged_q) )
              over tanimoto, d_heavy, d_mw, scaffold retention, and set overlap of
              the generated molecules themselves (Jaccard of canonical SMILES sets)
```

The molecule-set overlap is the most direct read: **an arm ignoring the objective should return a
near-identical SET under derangement**, since only the objective changed and the draw is matched.

### 7.1 The resolution bar, and a correction to how it was stated

The between-null spread from F63 — two goal-blind arms differing by **4.0x** on scaffold retention
— is the floor for the **unpaired across-category family of measurements I used there**. It is
**not** automatically the floor here: this design is **paired and within-query**, which is a more
sensitive instrument, and importing the unpaired floor would set the bar wrongly high.

**So the experiment must establish its OWN noise floor, and that is a required arm, not an
optional one:**

```
REAL vs REAL replicate — same objective, DIFFERENT seed, everything else identical
```

That replicate measures how much the output moves when nothing semantic changes. **A
real-vs-deranged difference is evidence only insofar as it exceeds the real-vs-real difference on
the same queries.** Without this arm a difference has no bar at all, and the F63 lesson — that a
single null gives a ratio with no error bar on it — applies to this experiment exactly as it
applied to that one.

### 7.2 Pre-registered reading, fixed before any result

| Outcome | Reading |
|---|---|
| real-vs-deranged **>** real-vs-real, interval excludes 0 | the arm conditions on the objective |
| real-vs-deranged **≈** real-vs-real | **no detectable conditioning**; the objective is inert in this arm |
| real-vs-deranged **<** real-vs-real | instrument failure — investigate before reporting anything |

**A null here is a real result and must be reported as one**, not as a failed experiment. It would
be the first direct evidence on the user's question rather than another bound.

## 8. Cost, from measured throughput

Measured gross rates: **M1 6.963 s/attempt**, M2 ≈ 15.7 s/attempt (M3's shard carries ~15
generations per query against the direct arms' 10, so ≈1.5x M1 per query).

```
381 queries, K=10 -> 3,810 attempts per condition
conditions: real, deranged, real-replicate (different seed)

arm    s/attempt   per condition   3 generated   2 generated (real REUSED, see 5.1)
M1        6.963        7.4 h          22.1 h            14.7 h
M2       15.7         16.6 h          49.8 h            33.2 h
M3 chain  ~10.4       11.0 h          33.1 h            22.1 h
```

**The two-condition figure applies only if the existing stream's root seed is recorded and
re-derivation is verified.** If it cannot be, generate all three in one run — the saving is 7.4 h
and is not worth an unverifiable matched-seed claim.

**Reduced designs, with what each costs in interpretability:**

- **M1 only, K=10, three conditions — 22.1 h.** The minimum that answers the question for one arm,
  and M1 is the arm every retrospective finding concerns.
- **M1 only, K=5 — 11.1 h.** Halves cost; the molecule-set overlap statistic weakens because the
  sets are smaller, and K=5 is not a budget any existing panel arm used.
- **A stratified subset of queries.** Legitimate if declared, and preferable to a full panel at a
  wrong budget — **but the subset must be drawn before any outcome is seen**, and `isosteric` /
  `sim>=0.8` must not be over-weighted merely because those are the strata where M1 is competitive.

**Recommendation**: M1 alone, K=10, all 381 queries, batch size 1 — **22.1 h on one A100, or
14.7 h if the existing real stream's root seed verifies.** Add M3-M in `generator` mode second, because "does the objective add anything beyond
the plan" is the question whose answer we cannot guess.

## 9. Required refusals

| Exit | Condition |
|---|---|
| 1 | arm is structurally ineligible — `'objective' not in TASK_SPECS[task][0]`, or a recorded `goal_blind` / `discarded_input_fields: ['objective']` |
| 2 | fewer than 2 eligible queries, or all objectives identical |
| 3 | derangement has a fixed point |
| 4 | a rendered deranged prompt does not carry the substituted objective, or still carries the original |
| 5 | a rendered real prompt is not byte-identical to the unintervened prompt |
| 6 | the real-vs-real replicate arm is absent — there is no bar to clear |
| 7 | `prompt`, `prompt_sha256` or `attempt_uid` unpopulated on any attempt |
| 8 | M3 run without an explicit `--derange-at {planner,generator,end_to_end}` |

**No override flag for any of these.** Each refusal exists because its failure mode produces a
clean, well-formed, wrong number rather than an error.

## 10. What this does not change

No budget is raised. No parse policy is tuned. No eligibility is altered to improve any
comparison. The 381-query panel and its reference sets are untouched; this adds conditions, not
queries.
