# Representative chemical examples — SELECTION RULE, frozen before any example was selected

**Frozen 2026-12-27, committed BEFORE running `representative_examples.py`.** Seed `20261227`.

This project has chosen an illustrative case wrongly **twice**, both times by sorting:

- Sorting descending on Tanimoto picked from the only **4 of 617** pairs at exactly 1.000 —
  fingerprint-indistinguishable molecules, presented as the coherent example.
- The opposite tail was **0.110**, the model emitting a fragment rather than an edit.

**An example chosen from a sorted tail is an example chosen for being extreme.** So:

## The rule

1. **THE REPRESENTATIVE CASE IS THE MEDIAN.** For each case category below, build the candidate set,
   sort it by the named axis, and take the element at index `len(candidates) // 2`.
2. **Record, beside every example: the candidate-set size, the chosen index, the sort axis, and the
   axis value at the median** — so a reader can see the case was not chosen for being striking.
3. **Ties are broken by `query_id` ascending**, not by any chemical quantity, so a tie cannot
   smuggle in a second selection criterion. The seed exists only to make any future randomised
   variant reproducible; v1 uses no randomness.
4. **A category with fewer than 3 candidates reports the count and ships the case marked `THIN`**,
   because a median over 2 is not a median. It is never silently dropped.
5. **Every example carries its parse policy, its exposure label, and which of the four populations
   it belongs to** — the same discipline as every number in the cumulative table.
6. **No rationale is scored against its molecule.** Where a rationale is worth showing it is printed
   as text beside the molecule and **not adjudicated**; that split needs a chemist and belongs to
   `reasoning-owner`.

## The categories, with their axes fixed now

| # | Case | Candidate set | Sort axis |
|---|------|---------------|-----------|
| 1 | Trained-arm recovery | M3 or M1 attempts matching a direct reference, K=10 | parent→product Tanimoto |
| 2 | Frozen-arm recovery | M0-Y permissive attempts matching a direct reference, K=10 | parent→product Tanimoto |
| 3 | mol2mol recovery, **exposed** reference | mol2mol matches whose reference is labelled exposed | parent→product Tanimoto |
| 4 | mol2mol recovery, **unexposed** reference | mol2mol matches whose reference is labelled unexposed | parent→product Tanimoto |
| 5 | Parent copy | attempts whose canonical product equals the parent | parent molecular weight |
| 6 | Peptide query | the 28 parents caught by the approved backbone-bond rule | parent heavy-atom count |
| 7 | **Near-miss** | valid non-parent products matching NO reference exactly, whose best similarity to any reference **exceeds the parent null (0.7170)** | best similarity to any reference |

**Category 7's definition is the one that could be gamed, so it is fixed here.** A "near-miss" is
*not* the highest-similarity miss — that is the sorted tail again. It is the **median of the products
that clear the parent null and still match nothing**, and the parent-null threshold is what makes
"near" mean something rather than "whatever the best miss happened to be".

## What these examples are NOT

They are **illustrations, not evidence.** No rate, ranking or conclusion is drawn from them. Seven
molecules cannot support a claim that 381 queries could not, and the cumulative table is where every
quantitative statement lives.
