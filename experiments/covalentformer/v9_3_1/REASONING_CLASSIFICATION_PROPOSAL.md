# Classifying reasoning across the production corpus — proposal

**Status: proposed, NOT launched.** Nothing here has been run. No extraction change is involved.

## The problem

The dataset exists to capture *why* a chemist made an edit. Four things wear that costume and only
one of them is the target:

| class | what it is | why it matters |
|---|---|---|
| `pair_specific` | reasoning about **this** edit | the target |
| `series_level` | reasoning about the series the pair belongs to | real reasoning, wrong grain |
| `retrospective` | an explanation written after seeing the result | not a design decision |
| `unsupported` | a claim the paper does not make | must never train a model |

The two audit panels separated these on **270 records**. At 3,000 papers the corpus carries a
projected **34,367 reasoning rows over 98,633 pairs** (measured: 11.5 reasoning rows per paper).
Repeating the audit unchanged would cover **0.8%** of them.

This is the largest unresolved quality question in the dataset, and it is the one the Tier-1
shortfall is mostly made of: `applicability=series_context_only` (144) and `no_reasoning_recorded`
(42) were **77% of all Tier-1 losses**.

## Why the cheap options do not work

Stated here so they are not re-proposed later.

**Lexical rules.** Already built, already measured, already known to be weak: the
`hypothesis_role` backfill classifies 821 of 1,031 rows by rule and returns `unclear` for a
quarter of them. Its precision per class **has never been measured** — the cohort held only 29
extractor labels, too few to measure against. Those rules are shipped flagged
(`role_provenance=inferred_downstream_v1`) precisely because they are unvalidated. Extending the
same approach to the production corpus would scale an instrument of unknown accuracy.

**Reuse the extractors' own field.** `hypothesis_role` was not required in the dispatched package —
my omission — so production will carry it at roughly the confirmation rate, about 20% of rows.
It cannot be made mandatory now without reopening a frozen contract.

**A length or vocabulary proxy.** Already refuted on this corpus: a content-free length oracle beat
the best arm on the hard null, and 85.4% of an apparent specificity gap turned out to be paper
identification rather than reasoning quality. Any proxy proposed here has to clear that null
before it means anything.

## Proposed approach: stratified classification with a measured instrument

Three stages, each gated on the previous one. The point of the design is that **the instrument's
accuracy is measured before it is trusted**, which is what the lexical rules never got.

### Stage 1 — build a gold set (650 rows)

Draw 650 reasoning rows stratified by the five extraction strata, by `role_provenance`
(extractor-labelled vs inferred), and by `change_quote_kind` (verbatim vs constructed). Classify
each **twice, independently**, into the four classes.

Two readers, not one. The duplicate-reading result is the reason: single-reader recall on *pair
discovery* was ≈79%, and disagreement was **100% omission, 0% fabrication**. We have no equivalent
figure for *classification*, and a one-reader gold set would hide exactly that.

Deliverable: a gold set, inter-rater agreement per class, and the per-class confusion that tells us
which distinctions are learnable at all. **If two careful readers cannot agree on
`series_level` vs `pair_specific`, no automated classifier can, and stages 2–3 are cancelled.**

### Stage 2 — measure candidate classifiers against the gold set

Three candidates, cheapest first: the existing lexical rules; a lexical+structural model using
`pair_evidence`, `change_quote_kind`, quote-to-pair overlap and series size; and a model classifier
reading the hypothesis with its surrounding paper context.

Each is scored on the held-out half of the gold set against **two nulls**: majority class, and the
content-free length oracle that has already beaten a real arm on this corpus. A candidate that
does not clear both is not reported as working.

### Stage 3 — apply, with abstention

Run the winner over all 34,367 rows, emitting a class, a confidence, and `abstain`. Abstention is
the design, not a failure: a classifier forced to choose on every row buys coverage with silent
error, and `unclear` has an honest downstream meaning while a wrong `pair_specific` does not.

Hold out 300 rows, never seen in stages 1–2, as the single reported accuracy figure.

## What it preserves

- Original annotations are never overwritten. New columns only: `reasoning_class`,
  `reasoning_class_confidence`, `reasoning_class_provenance`, `reasoning_class_evidence`.
- `series_level` is **never** promoted to `pair_specific`. The 144 audited series-level rows stay
  labelled series-level, as agreed.
- Audited rows keep their panel verdict; the classifier does not overwrite a human judgement, and
  the two are comparable because the classes are the same.

## Cost

Measured inputs: 11.5 reasoning rows/paper, 34,367 rows projected, 650-row gold set read twice.

| stage | unit | volume | note |
|---|---|---|---|
| 1 gold set | reading + classifying a row, twice | 1,300 readings | the dominant human cost |
| 2 bake-off | compute only | 3 candidates × 650 | hours, not days |
| 3 apply | one pass over the corpus | 34,367 rows | compute only |
| 3 holdout | reading + classifying | 300 readings | |

**Human effort: ~1,600 classification readings.** A reasoning row is a short judgement on text
already extracted — far lighter than the ~6 min/paper a full extraction reading took — but I have
**no measurement** for it, and I am not going to turn a guess into an hours figure. The honest
statement is 1,600 readings, with the per-reading time to be measured on the first 50.

**Compute**: stage 3 is one pass over 34,367 short texts. If the model classifier wins, that is the
only non-trivial compute cost; the lexical and structural candidates are negligible. A currency
figure needs the serving rate, which I do not have.

**The decision this buys**: whether the design-reasoning view is 8.23 pairs/paper of mixed grain or
some smaller number of genuinely pair-specific reasoning. At 3,000 papers that is the difference
between ~24,700 reasoning-bearing pairs and an unknown fraction of them.

## What I recommend

Run **stage 1 only**, then stop and look. It is the cheapest stage, it is the one that can kill the
whole plan, and its output (inter-rater agreement per class) is worth having regardless of whether
stages 2–3 ever run. Committing to all three stages before knowing whether two readers agree on the
central distinction would be buying an instrument before checking the thing it measures exists.
