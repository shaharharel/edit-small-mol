# Rung-3 intent label versions

Each version uses the SAME measured evidence and the SAME three reviewer proposals
(`raw_proposals_3reviewers.tar.gz`). Only the adjudication step differs, so a v2/v3/v4 comparison
isolates adjudication rather than confounding it with changes to the evidence.

| version | adjudication | notes |
|---|---|---|
| **v2** | single pass, no panel | 7.6% gate-provably broken; 6 reviewers called it "not fit for training as-is" |
| **v3** | ROUTED: chair only where the 3 reviewers' *categories* disagreed (55.6% of train, 39.8% of test); the other rows had one reviewer's sentence picked by a specificity score | 1.8% gate-fail. Blind cohort: beats v2 on 77.9% overall, but **95.7% on chair rows vs 77.0% on rule-picked rows**. Non-uniform within a fold AND between folds. |
| **v4** | UNIFORM: every row chaired under one brief, chair may adopt / rewrite / reject, train+test pooled and interleaved, split applied after labelling | the version trained on |

## Why v3 was replaced
The router keyed on category agreement, but category agreement does not imply sentence agreement:
**all 1,192 "unanimous" rows had three different sentences — not one pair matched.** So the rows that
skipped the chair were not rows where the labellers agreed on the answer. The specificity score then
discarded real measured observations; on one row it dropped the only sentence that mentioned the
growth vector being sealed, because a rival sentence named more residues.

v4's chair writes its own sentence on ~31% of rows, which the v3 path could not do at all.
