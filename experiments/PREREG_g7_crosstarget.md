# Pre-registration: does a frozen chemistry-LLM embedding help beyond fingerprints, across targets?

Written 2026-11-02, BEFORE the 88-target embeddings existed. Nothing below may be changed after the
first result is read. If something has to change, it gets appended with a date and a reason, and the
original stays.

## Why this document exists

This claim has already died twice, both times because a choice was made after seeing the numbers.

1. **Fingerprint choice.** The original "g7 complements Morgan on 7/7 targets, p=0.0156" used Morgan
   2048-bit BINARY. With substructure COUNTS at 4096 bits the same test gives 6/7, p=0.125. Two
   thirds of the measured LLM gain was slack in an under-specified fingerprint.
2. **Baseline strength.** On ZAP70, against a Tanimoto/MinMax multikernel over count fingerprints
   (MAE 0.4450), adding a g7 kernel helped in 0/10 seeds at every blend weight, loss monotone in
   weight. Against plain RidgeCV on counts the same embedding is worth +0.008.

So "beyond fingerprints" is not one question. It depends on how good the fingerprint model is, and
the honest version of this test has to ask it against both a generous and a strong baseline.

## Hypothesis

H1 (weak-baseline): concatenating g7 to a count-fingerprint feature vector reduces per-target MAE
    relative to the fingerprint alone, on a majority of targets.
H2 (strong-baseline): adding a g7 kernel to a fingerprint multikernel reduces per-target MAE
    relative to the multikernel alone, on a majority of targets.

H2 is the claim worth having. H1 alone, if H2 fails, supports only the weaker statement that **g7
substitutes for fingerprint engineering rather than adding to it.**

## Data

`data/affinity_bench/multitarget_shared_min300.csv` — 88 targets, >=300 molecules each, 45,269
molecules, absolute pIC50 (`y`). Derived from the canonical shared-pairs dataset. Targets are
included iff >= `--min-mols` (default 300) of their molecules have a g7 vector; the realised target
count is reported and any dropped target is listed with its coverage.

Embeddings: ChemDFM-v2.0-14B + the `chemdfm_pocket_g3g4_int_ext` LoRA, `hidden_states[-1]`,
mean-pooled over SMILES tokens only with the shared `INPUT SMILES: ` prefix and padding masked,
L2-normalised, 5120-d. Identical construction to the existing 7,447-molecule cache
(`experiments/covalentformer/v6/embed_mols_g7.py`, unmodified) so old and new vectors are poolable.
Note the adapter is kept only for construction-consistency; a previous experiment found base
ChemDFM reproduces the whole effect (+0.0248 vs +0.0269), so this is NOT a test of our fine-tune.

## Arms (fixed)

Fingerprint = Morgan radius 3, 4096 bits, COUNTS. Chosen because it is the strongest of the three
settings already measured, so the baseline is not strawmanned.

    A  ridge / morgan                      generous baseline
    B  ridge / morgan+g7                   H1
    C  ridge / g7                          is the embedding alone competitive
    D  ridge / morgan+g7shuf               width-matched null: g7 rows permuted, same spectrum,
                                           same scale, zero molecule-specific information
    E  krr / fp_multikernel_10              strong baseline: equal-weight mean of Tanimoto AND
                                           MinMax kernels over 5 fingerprints (morgan r2/r3 counts,
                                           atom-pair counts, topological-torsion counts, RDKit path)
    F  krr / fp_multikernel + g7 kernel     H2
    G  krr / fp_multikernel + g7shuf kernel null control for F
    H  trivial (train-fold mean)            floor, reported as an arm and never a footnote

Ridge = RidgeCV over a fixed alpha grid, fit on standardised features. KRR alpha chosen by exact
leave-one-out on the TRAINING kernel only (closed form via eigh). No test label touches any
selection step, anywhere. This is the bug that produced the fake ZAP70 0.469 and it is the one
thing this script must not do.

### The blend weight for F and G

g7 kernel = mean-centred cosine. Centring is mandatory: raw g7 off-diagonal cosine averages 0.906
(decoder hidden states occupy a narrow cone), so an uncentred kernel is near-constant. Centring is
feature-only and label-free.

    K(w) = (1 - w) * K_fp + w * K_g7,   w selected per fold from {0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5}

w is selected by exact LOO on the training kernel, never on test. **w=0 is in the grid**, so the
selector is free to decline the embedding entirely. This is deliberately the most favourable honest
design for H2: it removes both "you picked a bad weight" and "you tuned on the test fold". If F does
not beat E under this design, the embedding adds nothing on top of a proper fingerprint kernel.

## Splits

10-fold molecule-disjoint within each target, seeds 0, 1, 2. Every arm sees identical folds. Each
target is fit independently, so per-target molecule-disjoint folds are sufficient; there is no
cross-target pooling and therefore no cross-target leakage path.

Scaffold-disjoint (Murcko) folds are run as a SECONDARY split on all targets. ZAP70's random-split
result is known to be same-series interpolation (82% of molecules have a train neighbour at
Tanimoto > 0.8; the same kernel drops from 0.4450 to 0.5515 under a scaffold split), so the random
split alone cannot support a generalisation claim.

## Primary endpoint

Per target: mean MAE over 10 folds x 3 seeds, per arm. Then across targets:

    H1: two-sided binomial sign test on sign(MAE_A - MAE_B), plus Wilcoxon signed-rank on the
        per-target deltas, plus mean delta with a bootstrap CI.
    H2: the same on sign(MAE_E - MAE_F).

Declared in advance: **alpha = 0.05, and the primary split is RANDOM, primary metric MAE.** Spearman
and R-squared are reported for every arm but are secondary. With 88 targets a 0.65 win rate gives
p ~ 0.003 and 0.75 gives p ~ 1e-6, so the test is adequately powered for any effect near the
magnitude the 7-target pilot suggested (+0.0154 mean, 6/7).

Null controls D and G must NOT win. If g7shuf beats its baseline on a majority of targets, the
pipeline is broken and no other result from this run may be reported.

## Mechanism (secondary, and the part that makes it a finding)

Pre-registered covariate: per-target **series density** = median over test molecules of the max
Tanimoto (count Morgan r3/4096, MinMax) to any training molecule. Regress per-target gain
(MAE_A - MAE_B, and MAE_E - MAE_F) on density.

Directional prediction, recorded now so it can be wrong: **gain decreases with density** — the
embedding helps where fingerprints are thin and adds nothing on dense congeneric series. This is
the hypothesis that would reconcile ZAP70 (dense, zero gain) with EGFR (+0.0427). Also reported:
gain vs n_molecules, since the pilot's gain tracked n rather than protein family.

## What each outcome licenses

| F vs E | B vs A | conclusion that may be stated |
|---|---|---|
| wins | wins | "a frozen chemistry LLM embedding complements fingerprints across targets" — the claim |
| loses | wins | "g7 substitutes for fingerprint engineering; it does not add to a proper fingerprint kernel" |
| loses | loses | the claim is dead; stop paying for embeddings |
| wins | loses | implausible; treat as a bug and investigate before reporting anything |

No composite scores. No post-hoc target subsetting. If a kinase-only or family-level cut is reported
it is labelled exploratory, because the pilot already showed the effect is NOT kinase-specific
(kinases 3/4 mean +0.0143, non-kinases 3/3 mean +0.0169).

## Runner

`experiments/run_g7_crosstarget_test.py` -> `results/paper_evaluation/g7_crosstarget_test.json`

---

## Deviation 1 — 2026-11-02, before any result was read

The `chemdfm_pocket_g3g4_int_ext` LoRA is no longer on the GPU host (the instance is preemptible;
only the `covf_v6/sft_runs/*` adapters survive, and no `int_ext` variant among them). Two options:
embed the new molecules with base ChemDFM and pool them with 7,447 adapter vectors, or re-embed all
45,269 with base.

Taken: **re-embed all 45,269 with base ChemDFM-v2.0-14B, no adapter.** Pooling two different models'
vectors would confound the representation with which molecules happened to be embedded first, which
is the same class of error as the fingerprint artefact this document exists to prevent. Base is also
the better-posed claim: a previous experiment found base reproduces the whole effect (morgan+base
beats morgan 7/7, mean +0.0248 vs g7's +0.0269; g7-minus-base +0.0021 on the fused arm, 5/7,
p=0.297), so nothing is lost and the result no longer depends on our fine-tune. The existing
adapter cache is retained as a cross-check on the 7 pilot targets.

Everything else in this document is unchanged. Arms, splits, endpoint, alpha, and the mechanism
covariate were fixed before this deviation and are not revisited.
