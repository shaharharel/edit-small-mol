# Publication-vocabulary memorization, measured on GENERATIONS — scope only, NOT RUN

**The 85.7x finding is on the SOURCE vocabulary.** It shows the training targets' wording carries
publication identity; it does **not** show the model learned it. That has to be measured on outputs.

## The question, as the discriminating form

Does the model's generated vocabulary carry the **held-out publication's** identity, or only the
**training distribution's**? These predict opposite things and one measurement separates them.

## Design

E2Dev's 124 publications are **disjoint from training** (verified: 0 of 124 overlap with the papers
in any arm's `train_log.jsonl`), so a held-out publication's wording was never supervised.

For each generated rationale on a held-out query, two distances, both Jaccard over the token policy
already in use (lowercased alphabetic runs ≥ 3):

    A  to the reference reasoning of ITS OWN held-out publication
    B  to its nearest TRAINING text

    PREDICTION IF IT MEMORISED PUBLICATION VOCABULARY   A >> the shuffled-publication null
    PREDICTION IF IT REPRODUCES TRAINING PHRASING       B >> A, and A ~ null

## The null, which is the whole instrument

**Shuffle the publication assignment** (derangement, not a resample — fixed points would leave
rationales matched to their own publication while being counted as the null). A must beat its own
shuffled null, not merely be non-zero.

## Refusals and limits, fixed before running

- An arm emitting no reasoning is **INELIG**, never scored 0 — M1 is structurally incapable here.
- If the shuffled null and the real pairing coincide the measure has **no resolution**, and A is
  reported `not_examinable` rather than as a low number.
- **No significance test over the pairs**: each text appears in many, so a p-value would be
  manufactured. Report the distributions and the null.
- **This cannot separate "learned publication identity" from "inferred it from the molecule."** A
  model that reasons correctly about a congeneric series would also match that series' vocabulary.
  The within-paper chemistry instrument (+0.0199) is the companion measurement, not a substitute.
- Inputs are all on disk: M3/M2 E2Dev generations, the panel's reference reasoning, the training
  texts. **CPU only, no GPU, no new generation.**
