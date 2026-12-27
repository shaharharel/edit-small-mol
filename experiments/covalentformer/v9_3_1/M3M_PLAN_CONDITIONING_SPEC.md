# M3-M plan-conditioning diagnostic — PREPARED, NOT LAUNCHED

Status: **prepared. No GPU has been touched. Nothing here has run.**

What it tests: M3's plan-conditioned clustering (+0.0301, 95% CI [+0.0219, +0.0390], 41 of 46
queries positive, shuffled null centred on zero) establishes that the plan changes **which**
molecules appear. It does not establish that the plan changes them **correctly** — a plan that
merely perturbs the sampling trajectory produces the same clustering. Substituting the plan while
holding the sampling seed and every decoding setting fixed is what separates the two.

## The arm is M3-M, and that is derived rather than chosen

`task_accepts_plan` over `TASK_SPECS`: **1 of 10 tasks accepts a plan.**

    M3-M   accepts_plan=True
    M1, M2, M3-R, P-XY, P-H, P-S, P-HY, P-MH, P-MS   accepts_plan=False

Running this on any other arm is vacuous **by construction**: the substituted text never reaches
the model, the run costs GPU hours, and it returns a clean null that reads as *"the reasoning does
nothing"* — the most expensive false negative available, because it is the answer a sceptic already
expects and so would not be checked. `intervened_prompt` refuses a task that does not accept a
plan, and asserts the substituted text is in the rendered prompt body rather than merely in a
config.

## The four conditions you named, mapped to what exists

| condition you named | mechanism | status |
|---|---|---|
| **gold** | `MODES.real` — the panel's own chemist plan | mode exists; **not yet generated on E2Dev** |
| **autonomous** | M3-R generates the plan, M3-M consumes it — the ordinary chain | **ALREADY ON DISK**: `e2dev_m3`, 381 queries, needs no GPU |
| **shuffled** | `MODES.shuffled` — deranged within the run | mode exists; not yet generated |
| **empty** | **no mode exists** | **needs a decision — see below** |

A fifth condition is available and worth taking: **`cross_parent`**, a plan drawn from a *different
parent*, which `shuffled` does not guarantee. It refuses outright when every record shares one
parent, rather than silently becoming the identity.

### `empty` is not a missing mode, it is an unmade decision with a confound

There is no `empty` mode. The module's nearest statement is a guard that a donor record carrying no
plan must not be *substituted* as an empty one — related, but not a decision about an intentional
empty condition.

Implementing `empty` is a new mode **and** it carries a confound that should be settled before it
is built: M3-M is trained to always receive a plan, so an empty-plan prompt is **out of
distribution**, and a degradation under it confounds *"the plan matters"* with *"the prompt is
malformed."*

**The in-distribution no-plan reference already exists and is free: M1.** It is trained for exactly
that input shape (`parent_smiles`, `objective`) and its complete 381-query E2Dev stream is on disk.
Recommendation: use M1 as the no-plan reference and build `empty` only if you specifically want the
out-of-distribution reading, labelled as such.

## The floor condition, without which no difference has a bar

**`real` against `real` at a different sampling seed.** A real-versus-substituted difference is
evidence only insofar as it exceeds real-versus-real.

This is not optional and it is not the across-category null from the objective-conditioning work:
that floor was measured in an **unpaired** family, and this design is **paired and within-query**,
hence more sensitive. Importing the unpaired floor would set the bar wrongly high and reject a real
effect. Absent the replicate, the experiment has no threshold at all.

Matched seeds already work as required and were **measured, not assumed**: `derive_seed` excludes
the condition id by design — *"matched arms must differ by their prompt and by nothing else"* —
and two conditions return an identical seed (4225097510 vs 4225097510). The baselines tree's
`attempt_rng_seed` does the opposite (4260289437 vs 1338475708); it governs arms that are
ineligible here anyway, and must not be the function this reads.

## What it needs from you

- **One GPU slot.** No preemption required; BIU's 4-hour wall is ample at either sizing below.
- **Arm:** M3-M only. **Panel:** the frozen `E2Dev_REASONING_100_v1`
  (`query_ids_sha256 ddbe10b2dc13b7cc`), or its declared 28-query complete-paired subset.
- **A decision on `empty`** (M1 as the in-distribution reference, or a new OOD mode).

### Sizing, with the condition named and the rate range stated rather than a point estimate

With the plan supplied, only the product stage runs: 10 product generations at 192 tokens per
query-arm. Measured per-attempt rates at 192 tokens bracket **1.96–2.20 s** (BIU RTX 6000 Ada,
M0-Y) and **6.963 s gross** (GCP A100, M1, model load amortised). Shard-to-shard variance on
identical work has measured 34.5%, so these are ranges, not forecasts.

| scope | GPU conditions | attempts | estimated wall |
|---|---|---|---|
| 28-query complete-paired subset | gold, real-replicate, shuffled, cross_parent | 1,120 | **0.6–2.2 h** |
| full frozen 100 | same four | 4,000 | **2.2–7.7 h** |

`autonomous` costs nothing — it is the existing stream. Adding `empty` adds one condition, +25%.

**Recommendation: the 28-query subset first.** It fits one allocation at the worst measured rate,
and it is the subset on which the paraphrase control — and therefore the whole intervention
suite — is interpretable.

## What this diagnostic will not settle

It tests whether the plan changes the product and whether a *wrong* plan changes it differently. It
does **not** establish that the reasoning is chemically correct; that needs a chemist or an external
judge reading the sentence against the transformation, which is the same split that keeps the
five-class scheme's classes 2 and 3 in one bucket.
