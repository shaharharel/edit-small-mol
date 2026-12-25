# Result: does a frozen chemistry-LLM embedding help beyond fingerprints, across targets?

Run 2026-11-03. Pre-registration: `experiments/PREREG_g7_crosstarget.md`, written before any
88-target number existed and unchanged since (one dated deviation, also pre-result).
Raw: `results/paper_evaluation/g7_crosstarget_test.json`.

88 targets, >=300 molecules each, 45,269 molecules, absolute pIC50. 10 molecule-disjoint folds x
seeds 0,1,2, every arm on identical folds. Scaffold-disjoint (Murcko) folds as the secondary split.
Embeddings: base ChemDFM-v2.0-14B, no adapter, mean-pooled last hidden state, L2-normalised, 5120-d.

## The answer in one line

**Both pre-registered hypotheses were tested and they disagree.** H1 passes decisively: the embedding
helps a Morgan-fingerprint ridge model on 80/88 targets. H2 fails: it adds nothing to a properly
built fingerprint kernel. Per the pre-registered outcome table, the conclusion licensed is

> **g7 substitutes for fingerprint engineering; it does not add to a proper fingerprint kernel.**

## Arms (mean over 88 targets)

| arm | random MAE | random R2 | random Spr | scaffold MAE |
|---|---|---|---|---|
| A ridge/morgan | 0.4550 | 0.605 | 0.767 | 0.5432 |
| B ridge/morgan+g7 | 0.4363 | 0.632 | 0.783 | 0.5289 |
| C ridge/g7 | 0.4473 | 0.617 | 0.774 | 0.5472 |
| D ridge/morgan+g7shuf (null) | 0.5132 | 0.534 | 0.717 | 0.5857 |
| E krr/fp_multikernel | 0.4052 | 0.662 | 0.807 | 0.5082 |
| F krr/fp+g7 | **0.4050** | 0.663 | 0.807 | 0.5115 |
| G krr/fp+g7shuf (null) | 0.4056 | 0.662 | 0.806 | 0.5086 |
| H trivial (train mean) | 0.8537 | -0.026 | - | 0.8651 |

## Primary endpoint (positive = the g7 arm is better)

| test | random | scaffold |
|---|---|---|
| **H1** B vs A | **80/88, mean +0.0187, CI [+0.0154,+0.0222], p=4.6e-16** | 63/88, +0.0143, CI [+0.0084,+0.0202], p=6.3e-5 |
| **H2** F vs E | 25/86, +0.0002, CI [-0.0011,+0.0018], p=1.3e-4 | 27/81, **-0.0033**, CI [-0.0053,-0.0013], p=3.6e-3 |
| C vs A (g7 alone) | 56/88, +0.0077, p=0.014 | 41/88, -0.0040, p=0.59 |
| NULL D vs A | **0/88**, -0.0582 | **0/88**, -0.0424 |
| NULL G vs E | **1/17**, -0.0005 | **2/13**, -0.0004 |

Read the H2 row carefully: the mean delta on the random split is positive but the *sign test is
significant in the losing direction* — 61 of 86 targets get worse. The positive mean is one target
(CHEMBL243, +0.0353) carrying it. On the scaffold split both the count and the mean go against g7.

Both nulls pass, which is the licence to report anything else here. The width-matched shuffled
embedding is catastrophic in the ridge arm (0/88, -0.058) and is simply declined in the kernel arm:
the LOO selector set w=0 for the shuffled kernel on most folds, making G identical to E on 69 of 86
targets. The selector can tell real structure from a spectrum-matched permutation.

## What makes this a finding rather than a null result

The fingerprint multikernel with **no LLM at all** beats the LLM-augmented ridge model:

| exploratory comparison | random | scaffold |
|---|---|---|
| E vs B (fp multikernel vs morgan+g7) | 82/88, mean +0.0311, p=3.8e-18 | 68/88, +0.0207, p=2.8e-7 |
| E vs A (fp multikernel vs morgan) | 86/88, mean +0.0498, p=2.5e-23 | 68/88, +0.0351, p=2.8e-7 |

So the entire 14B-parameter embedding is worth +0.019, and doing the fingerprints properly is worth
+0.050 — **2.7x more, at no inference cost.** Anyone adding an LLM embedding to a Morgan-ridge
baseline will measure a real, highly significant gain and will be measuring the weakness of their
baseline. That is the same artifact that killed this claim twice before (binary-vs-count
fingerprints, then baseline strength); at 88 targets it is no longer anecdote.

g7 is genuinely informative — C vs A shows the embedding **alone** matches or beats a Morgan ridge
on the random split (56/88, p=0.014) — it is just not informative about anything the fingerprint
kernel has not already captured.

## The blend weight, which is the cleanest evidence

w was selected per fold by exact LOO on the training kernel, from a grid **containing zero**.

- mean selected w = 0.0849
- 38.6% of folds chose w=0 outright; median per-target decline rate 30%
- only 2/88 targets declined g7 on every fold
- 33/88 targets end with |MAE_F - MAE_E| < 0.001

The selector does admit the embedding most of the time, at a small weight, and the result is a wash.
This is not "we picked a bad weight" and not "we tuned on test" — the design removed both excuses in
advance, which is why the failure is informative.

## Mechanism: the pre-registered prediction was wrong

Recorded in advance: *gain decreases with series density* — the embedding should help where
fingerprints are thin. Measured:

| | spearman | p |
|---|---|---|
| H1 gain vs density | +0.016 | 0.88 |
| H2 gain vs density | -0.082 | 0.447 |
| H1 gain vs n_molecules | +0.068 | - |

No relationship, in either direction, on either hypothesis. Density ranges 0.73-0.84 across these
targets, so the bench may simply not contain a sparse regime; the prediction is unsupported here
rather than refuted in general, and it stays on the record as made.

This also removes the reconciliation I had hoped for. ZAP70's zero gain was explained as "dense
congeneric series"; that explanation is not supported — dense and sparse targets behave alike, and
ZAP70's result is just the H2 result.

## Scope

- ZAP70 (CHEMBL2803) is **not** in this bench: 257 molecules, below the 300 threshold. This run
  tests whether the claim generalises beyond the case study; it does not re-test the case study.
  The two target sets overlap in six targets, not seven.
- No target was dropped for any other reason (0 below threshold after the embedding join).
- Not kinase-specific, consistent with the 7-target pilot. No family subsetting was performed.
- Ran on a 32-vCPU host, 30 single-threaded workers, ~50 min. An earlier launch on an 8-vCPU host
  took 10 hours to finish zero targets: the `OMP_NUM_THREADS=1` block sat three lines *below*
  `import numpy`, where it is a silent no-op, so six workers each spawned eight BLAS threads.
  Fixed in the runner with a comment; no effect on any number above.
