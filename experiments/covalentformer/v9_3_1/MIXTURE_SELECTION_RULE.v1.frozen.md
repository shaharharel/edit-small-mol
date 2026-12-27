# Matched-budget M1+M3 mixture — SELECTION RULE, frozen before any scoring

**Committed BEFORE computing any mixture result.** A mixture whose selection rule is chosen after
seeing which rule wins is the selecting-on-the-outcome failure; at 5+5 against each arm's own 10 the
comparison is matched only if the rule is blind. This file is the record that it was.

**Status when frozen**: M1 and M3 full 381-query panels exist and their unmixed results are already
published (M1 15/381, M3 19/381 at K=10). **No mixture number has been computed.**

## The rule

```
mixture(q) = interleave( M1.attempts[0:5], M3.attempts[0:5] )
             taken in attempt_index order, M1 first:
             M1[0], M3[0], M1[1], M3[1], M1[2], M3[2], M1[3], M3[3], M1[4], M3[4]
budget     = 10 attempts, matched to each arm's own K=10
```

**Prefix, not a sample.** Each arm's own generation order is preserved and truncated. The module
states that for the direct methods "prefix(10) of a K=50 stream IS what a K=10 run produces", and for
the chain the product seed derives from `(plan_index, product_index)`, so a prefix is the arm's own
stream rather than a re-draw.

## Why prefix(5) satisfies the plan-diversity constraint — measured, not assumed

```
M3 attempt_index   0  1  2  3  4  5  6  7  8  9
M3 plan_index      0  1  2  3  4  0  1  2  3  4
```

Slots are allocated **round-robin across plans in a fixed order**, so **prefix(5) carries exactly one
product from each of the five plans — the COMPLETE plan set, each represented once.** Plan diversity
is therefore preserved by construction rather than by selection. Any other 5-of-10 choice (last five,
best five, most-diverse five) either repeats plans or requires looking at outcomes.

**The rejected alternatives, named so the choice is auditable:**

- *best 5 by any score* — selection on the outcome, disqualified outright.
- *last 5* — also one product per plan, equally blind; **prefix chosen because it is the arm's own
  reported prefix**, so the mixture's components are the same molecules the published K=5 columns use.
- *5 highest-diversity* — requires a diversity computation over candidates, which is a choice made
  after seeing the molecules.
- *random 5* — blind but introduces a seed the arms do not have, and discards the plan guarantee.

## Interleaving order

**M1 first at every index.** It matters only for K<10 prefixes of the mixture: at K=1 the mixture is
M1's attempt 0. Fixed now rather than chosen later. **The reverse order (M3 first) is a separate
pre-registered variant and will be reported BESIDE it if computed at all, never instead of it.**

## What will be reported

Recovery at K=1/5/10 against D, with paired publication-clustered intervals versus **both** parent
arms, on all three exposure strata (381 / 360 / 337). **Both directions ship**: if the mixture is
worse than either arm, that is the result.

## What this cannot establish

A mixture is not an architecture. Beating both arms would show that their recoveries are
complementary **on this panel**, which the near-disjoint win sets already suggest (14 M3-exclusive,
10 M1-exclusive, 5 shared) — not that a combined model would behave this way. **The null is that a
mixture of two arms each recovering ~4-5% recovers ~4-5%**, and nothing here tests whether reasoning
caused any gap.

**Frozen 2026-12-27 before scoring. Any later change to this rule must be a NEW file with a new
version and must state what the previous rule produced.**
