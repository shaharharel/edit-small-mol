# CovalentFormer — HANDOFF (2026-09-16)

**Goal: a generative editor that follows a covalent-medchem steering instruction.**
Not "invent sophisticated covalent descriptors". Every param below is judged against
"would a medicinal chemist issue this instruction during hit-to-lead, and does the model
obey it in GENERATED molecules".

Supersedes `HANDOFF_prev.md` (2026-09-15).

---

## 1. STATUS PER STEERING PARAM

| param | train rows | verdict | evidence |
|---|---|---|---|
| **role** (WARHEAD/LINKER/SCAFFOLD/DECORATION) | large | **WORKS** | 82.0%/77.1% obedience on a contradicted token vs ~27% ignore-floor. **NOT yet replicated on the clean v2 corpus — do this FIRST, it is the anchor result** |
| **acyl_N_motif** | 180,000 | **WORKS** | BENEFIT +0.0077 (MPS) / +0.0068 (V100), GAP_perm +0.006, GAP_flip +0.005. Replicated on two devices. Labels NOT affected by the ring bug |
| **linker_atom_count** | 113,181 | **MUST RE-EARN** | +0.0103/+0.0111 was real but measured on BROKEN labels (§3). Relabelled; retrain pending |
| **warhead_planarity** | 216,550 | **NULL twice, CAUSE DIAGNOSED** | +0.0026 vs ~0.002 noise floor even on large-effect-only data. Cause is NOT saturation (§4) |
| **pocket_occupancy** | 1,374 | **BEST POCKET CANDIDATE** | v7 oversample arm clears ALL THREE bars: GAP_perm +0.0035, GAP_flip +0.0048, BENEFIT **+0.0052**. First pocket param to use the token, know the direction, AND beat its matched control. n=1 — REPLICATE before claiming |
| **buried_sasa** | 1,900 | responds but OVERFITS | GAP_perm +0.0049, GAP_flip +0.0065 (both directional) but BENEFIT −0.0068 |
| **d_cys_scaffold** | 1,251 | responds but OVERFITS | GAP_perm +0.0025, GAP_flip +0.0042, BENEFIT −0.0099 |
| **theta_bd** | 2,296 | **NULL under both treatments** | −0.0019/−0.0048 oversample, +0.0001/−0.0025 warmboth. Survived its falsifier (the geometry is real) but the instruction is not learnable at 2,296 rows |
| **polar_contacts** | ~5,700 | BUILT, NEVER TRAINED | 100% coverage, 69% moved, balance 0.77 |
| **buried_sasa_per_ha** | ~5,700 | BUILT, NEVER TRAINED | 100% coverage, 80% moved, size-normalised burial |

**DEAD, do not rebuild:** `warhead_span`, `warhead_linker_flex`, `d_cys` (electrophile→Cys IS
the formed bond, 1.797 A sd 0.106), `extent`/warhead_reach_3d, `michael_subst_class`
(99.3% of mass in two values — keep as a pair PRECONDITION only).

**Target is role + 2-3 ligand + 1-2 complex. Currently 1 proven, 1 solid, 1 recoverable,
1 diagnosed. THE GAP IS ON THE COMPLEX SIDE.**

---

## 2. WHAT THE TWO WORKING PARAMS MEAN

- **`linker_atom_count`** — atoms strictly between the warhead's electrophilic carbon and the
  first Murcko scaffold ring, walking TOWARD the scaffold. "How far the electrophile is held
  off the recognition core." Instruction is UP/DOWN, **direction only, magnitude unspecified**.
- **`acyl_N_motif`** — 9 classes for what hangs off the warhead's amide N. In one sentence:
  *take the N-H dangling off the warhead and tuck that nitrogen into a ring* — which stiffens
  the vector the warhead points along and makes the acrylamide more electrophilic.

---

## 3. THE BUG THAT INVALIDATES `linker_atom_count`'s NUMBER

A CYCLIC warhead **is** a ring, so the BFS from the electrophile terminated on the warhead's
own ring at distance 0. Measured per warhead class on the v2 labels:

    beta_lactam   814/814 = 100.0% zero, ONE distinct value
    epoxide       266/266 = 100.0% zero, ONE distinct value
    nitrile_act.  59.2% zero   ketoamide 52.6%   sulfonyl_fluoride 74.6%
    POOLED 25.6% of the corpus pinned at zero

1,140 molecules carried a CONSTANT label; those rows can only produce ties.

**FIXED** in `label_molecule_params.linker_atom_count` — excludes the ring system containing
or fused to the electrophile. Verified on 3,000 molecules: beta_lactam 100% → **0.0%** zero
with 7 distinct values; every class 0.0%. Full relabel **DONE** →
`data/labels/molecule_params_v3.csv`.

**HOW IT WAS MISSED:** QA printed POOLED distributions ("15 levels, 84% in {2,3,0}") which
looks healthy. The degeneracy exists only PER WARHEAD CLASS. **Always split the histogram by
class.** Same defect was found and fixed in `d_cys_scaffold` an hour earlier and not carried
across.

---

## 4. WHY PLANARITY DOES NOT STEER (diagnosed; fix designed, NOT run)

Headroom is NOT the problem — corpus planar_dev median 24.89 deg, p95 66.0, **41.9% over 30
deg**, only 21.4% under 5.

**UP and DOWN are applied to disjoint populations:**

    UP   (-> more twisted)  n=65,729   anchor planarity mean 13.90  median  8.03
    DOWN (-> more planar)   n=60,001   anchor planarity mean 44.02  median 36.90

An 8-deg anchor can only go UP; a 37-deg anchor can only go DOWN. **The token is REDUNDANT
given the anchor, not ignored.** That is why GAP ~ 0.

**FIX: anchor-stratified pairs** — within each bin of anchor planarity include both UP and
DOWN, so the token carries information the anchor does not.

---

## 5. RUNNING AT HANDOFF TIME

- **ai-gpu (34.57.253.170)** — `stage0/run_v7.sh`, 7/16 arms done, ETA ~22 min.
  Two rescues per pocket param: **matched warm-start** (BOTH arms init from the trained linker
  arm — v6 warm-started only `instr`, which is why it must be re-run) and **oversampling**
  (12 ep, bs16, lr5e-5 — is the null undertraining?). Results land in `ckpt_v7/*_history.json`.
- **ai-gpu2 (34.28.139.166)** — being provisioned, then planarity m25 arms → `ckpt_g2/`.
  Repo did not exist there; `xxhash` was missing (same as ai-gpu).
- **local** — idle; relabel finished.

**GPU IPs ARE EPHEMERAL AND `~/.ssh/config` IS STALE.** Get them from
`gcloud compute instances list`; connect by IP with `-i ~/.ssh/google_compute_engine`.

---

## 6. WITHDRAWN TODAY — DO NOT QUOTE

- **v6 pocket "BENEFIT +0.03..+0.08"** — the launch script warm-started ONLY the `instr` arm,
  so BENEFIT measured the WARM START. GAP_perm was ~0 in all four arms, i.e. the instruction
  was ignored. Unmatched control; best-looking worthless number of the run.
- **"generated MW 261 vs corpus 482, model is truncating"** — false twice over. The valid CSV
  is in MW-ASCENDING corpus order and `--n 60` took the 60 SMALLEST rows. Sampled correctly,
  train/valid/corpus are all ~480-490 Da. **There is no MW bug.**
- **"34/37 ties at generation"** — same unrepresentative head sample.

---

## 7. TRAPS (each cost real time today)

- **A full disk reports as file corruption.** ai-gpu hit 100% of 291 GB; torch.save died with
  `unexpected pos 128 vs 0`, killing 13 of 16 arms. Trainer now saves BEST-ONLY. Box is still
  at 98% and the 283 GB has NOT been traced.
- **`ssh host "job & sleep 50; check"` hangs the ssh session** and dies on the tool timeout
  even though the job launched. Fire-and-forget, poll separately.
- **zsh does not word-split unquoted expansions** — `set -- $pair` gives `$1`=whole string.
- **`scp host:dir/*.json` is glob-expanded LOCALLY by zsh** — quote the remote path.
- **REMARK 2:** `line.split()` grabs the `2` of "REMARK   2" before the resolution. Every
  structure came back 2.0 A. No real PDB set has one resolution — that is the tell.
- **A leak check does not check usability.** The first molecule-disjoint split asserted ZERO
  leak with **248 train rows against 575,777 valid**. Both assertions now exist.
- **A molecule-disjoint split is IMPOSSIBLE here** — all-vs-all puts 99.9% of pairs in ONE
  connected component. Scaffold-disjoint is used and is stricter.
- **Decoder:** EOS `$`=2, PAD `*`=0, BOS `^`=1. `vocab.decode` returns a token LIST; calling
  `.replace()` raised and a bare except made every molecule None — reported as 0.0% validity.
- **VALID CSVs ARE IN MW-ASCENDING ORDER.** Reshuffle them (`stage0/reshuffle_valids.py`,
  DONE: v5 head-MW 217 -> 472). This produced three unrepresentative-sample errors.
- **PGREP SELF-MATCH, FOURTH AND FIFTH OCCURRENCE.** `pgrep -fc train_steer_v5.py` over ssh
  matches the ssh command's OWN argv, because the pattern is inside the command string. The
  count never reaches 0. Anchoring the regex DID NOT FIX IT -- it hung a second time for 90
  minutes. The working fix is to POLL FOR THE ARTIFACT FILE, not the process: a file either
  exists or it does not, and that has no self-match failure mode.
- **THE RAW PRIOR HAS NO CONDITIONING TABLE.** Passing it as `--prior-ckpt` tripped
  cohort_shift's guard, which is correct: it IS the unconditioned baseline and must load with
  mode='none'. Without the guard it would have loaded a RANDOM embedding and every
  "prior cohort" number would have been noise.
- **cohort_shift had no `role` outcome**, so every role row was excluded and role.json came
  out empty. Role is categorical -- the cohort-level quantity that differs by role is how
  much of the molecule moved (|delta heavy-atom count| vs the anchor).

---

## 8. WHAT THE METRICS MEAN

- **GAP_perm** — same model, instructions permuted within batch. DEPENDENCE: does the model
  use the token? The arm's own null. Noise floor ~0.002.
- **GAP_flip** — same model, instruction replaced by its opposite. DIRECTIONALITY.
  **INVALID WHEN `SAME` DOMINATES** — flip leaves SAME rows unchanged, so at 65% SAME
  (d_cys_scaffold) and 66% (pocket_occupancy) GAP_flip collapses onto GAP_perm. They came back
  equal to 4 dp, which exposed it. v6 caps SAME at 20% of train AND valid.
- **BENEFIT** — `none`-arm valid loss minus `instr`-arm valid loss, both at their own best
  epoch on the same rows. Between models. **IT IS A PROXY AND IT MISLED HERE**: linker showed
  +0.0103 BENEFIT while its cohorts tied. Loss asks "does the token help predict the reference
  product", never "do UP and DOWN produce different molecules".
- **OBEDIENCE (generation)** — fraction of anchors where param(B_up) > param(B_down).
  **NULL IS 0.5, NOT 0.** This is the metric that decides, and it is barely exercised.

---

## 9. ORDER OF OPERATIONS FOR THE NEXT SESSION

1. **Rebuild instructions + splits from `molecule_params_v3.csv`.**
   RESHUFFLE IS ALREADY DONE (`stage0/reshuffle_valids.py`, seed 20260916): v5 head-MW went
   217 -> 472 against a corpus mean of 489; v6 files were already shuffled by their builder.
   Re-run the script after ANY rebuild -- it is idempotent and verifies corr(MW, row index).
2. **Replicate ROLE steering on the clean corpus** — the anchor result and the only proven one.
   `build_roles.py` + `train_phaseA.py --mode role`.
3. **Retrain `linker_atom_count`** on corrected labels.
4. **Read v7** — does any pocket param show GAP > noise under a MATCHED control?
5. **Build anchor-stratified planarity** (§4) and retrain.
6. **Train `polar_contacts` + `buried_sasa_per_ha`** — built, 100% coverage, never trained.
7. **5k cohorts** for survivors: obedience vs 0.5, tie rate, **steered-vs-unsteered cohort
   shift** (the comparison that answers "did steering help"), plus validity/uniqueness/
   novelty/QED and the manuscript panel. Also **base-mol2mol vs covalent-FT vs steered** on
   planarity — never run, and it is the comparison that matches the manuscript claim.
8. **FULL EVALUATION SWEEP — `bash stage0/run_full_eval.sh`** (PY=... N=5000). One command,
   one table for every steering param. It generates 5k cohorts per arm and scores:
     - COHORT SHIFT vs the unsteered `none` arm  <- THE PRODUCT CLAIM
     - COHORT SHIFT vs the raw mol2mol PRIOR      <- separates steering from covalent FT
     - generation panel (validity / uniqueness / novelty / QED)
     - manuscript panel (warhead retention, planarity)
   THE PRIOR COHORT IS GENERATED ONCE and reused for every param: it does not depend on
   which param is steered, so a per-param baseline would be 8x the compute for identical
   numbers AND would make cross-param comparison a SEED contrast rather than a PARAM one.
   ROLE RUNS FIRST because it is the only param with a known answer (82.0%/77.1% vs a ~27%
   floor). A harness that cannot reproduce role is not trustworthy on anything else.
   Summarise with `python3 stage0/summarise_eval.py results/full_eval`.
   READ IT AS: `UP_vs_none` / `DOWN_vs_none` are the product claim. `UP_vs_DOWN` is easier
   to move and is NOT the same statement -- a model can separate its own two instructions
   while neither cohort differs from an unsteered baseline. `none_vs_prior` tells you how
   much is the covalent fine-tuning rather than the instruction.
9. Only then: joint / alternating multi-instruction training.

## 9f. ALL FOUR POCKET PARAMS HAVE PLANARITY'S DISEASE — MEASURED, DATA BUILT

The four pocket nulls are ONE data-construction problem, not four dead params. Anchor
separation between UP and DOWN populations (planarity was ~1.5 sd; stratifying it took
GAP_flip +0.0033 -> +0.0290 on 12x FEWER rows):

    pocket_occupancy  UP 0.266  DOWN 0.341   1.42 sd   stratified: 514 train / 61 valid
    theta_bd          UP 105.9  DOWN 117.9   1.20 sd   stratified: 852 / 108
    buried_sasa       UP  67.8  DOWN  79.0   1.10 sd   stratified: 1419 / 180
    d_cys_scaffold    UP  4.25  DOWN  6.08   0.95 sd   too small after split

NOT MODE COLLAPSE -- targets are richly distributed (buried_sasa 1,257 distinct values,
theta_bd 892, IQR 11.7 pts and 8.1 deg). The LABELS are fine; the PAIRING taught the model
to ignore the token.

Data: `data/steer_v7_pocketstrat/`. Stratifying costs 70-80% of rows, which is why
d_cys_scaffold falls below a trainable split -- same trade that worked for planarity.

STATUS CORRECTION, two distinct claims that were run together earlier:
  * the v7 pocket_occupancy NUMBER (+0.0052) stays WITHDRAWN -- 0/3 seeds replicate
  * the PARAM is NOT dead -- it has a diagnosed cause and a built dataset

## 9e. PLANARITY — ITERATE UNTIL RESOLVED. LADDER, IN ORDER.

FIVE THINGS WE NOW KNOW, and every rung below uses one of them:
  1. HEADROOM IS LARGE. Corpus planar_dev median 24.89 deg, p95 66.0, 41.9% over 30, only
     21.4% under 5. "No room to steer" is REFUTED -- do not re-propose it.
  2. THE TOKEN IS REDUNDANT, NOT IGNORED. UP anchors average 13.90 deg, DOWN anchors 44.02.
     The direction is inferable from the input, which is what a GAP of ~0 looks like.
  3. THE MARGIN FILTER DOES NOT FIX IT. 216,550 large-effect rows (>=25 deg) still give
     +0.0026 against a 0.002 floor.
  4. planar_dev COLLAPSES s-cis AND s-trans (min(|d|,|180-d|)). Correct for "is the enone
     conjugated"; it throws away rotamer identity, which is what the POCKET actually picks.
  5. "UP" HAS A PATHOLOGICAL CHEAPEST EDIT. More twisted = less conjugated = less
     electrophilic. beta,beta-disubstitution satisfies UP and gives a dead warhead. So a
     model that obeys UP may be doing something a chemist would reject.

RUNG A -- ANCHOR-STRATIFIED (BUILT, see 9d). Tests (2) directly.
RUNG B -- DOWN-ONLY, ASYMMETRIC. Train only "make it more planar". This is the
  medicinally meaningful direction and it sidesteps (5) entirely. If DOWN alone steers, the
  product claim survives even if UP never does -- and "make the warhead planar" is the
  instruction a chemist would actually issue.
RUNG C -- ROTAMER AS A CATEGORICAL {s_cis, s_trans} instead of a continuous deviation.
  Tests (4). If the pocket picks the rotamer, rotamer is the steerable thing.
RUNG D -- 2D SUBSTITUTION CATEGORICAL, conformer-free: ortho substituents on the acylated
  N-aryl (0/1/2) + alpha-substituted (y/n) + beta-substitution pattern. Same chemistry, no
  ETKDG dependence, no 0/180 wrap. If THIS steers and the torsion does not, the conclusion is
  that the label was the problem, not the axis.
RUNG E -- THE DISAMBIGUATOR, run whenever a rung fails: retrain the m25 arm at the FAILING
  RUNG'S ROW COUNT. A null at 17k rows is ambiguous between "token useless" and "too few
  rows"; a matched-row m25 arm separates them. Do not skip this -- it is the difference
  between a finding and a shrug.

STOPPING RULE, stated in advance: planarity is CLOSED when either (i) some rung shows
cohort shift vs the unsteered `none` arm with KS p<0.01 in the DOWN direction, or (ii)
rungs A-D all fail AND rung E shows the failure is not row count. Anything else is an
unfinished investigation, not a negative result.

## 9g. PLANARITY RUNGS A AND B — RESULTS IN, RUNG A WORKS

    rung                         train   GAP_perm  GAP_flip   BENEFIT
    unstratified m25 (null)     216550    +0.0019   +0.0033   +0.0026
    RUNG A anchor-stratified     17403    +0.0117   +0.0290   +0.0017
    RUNG B DOWN-only             10041    -0.0002   +0.0900   +0.0015

GAP_flip rose ~9x on 12x FEWER rows. If this were data volume it would go the other way, so
the redundancy diagnosis is CONFIRMED. BENEFIT stays small -- the token is USED far more, but
is still worth little in held-out loss; the cohort eval decides whether it moves molecules.

RUNG B's +0.0900 is the largest directional number in the project and is NOT yet
interpretable: with only DOWN and SAME, GAP_flip and "does it no-op" are nearly the same
test. Separate those before anyone quotes it.

## 9d. PLANARITY FIX IS BUILT AND READY TO TRAIN

`data/steer_v6_strat/` — 17,403 train / 2,813 valid, ANCHOR-STRATIFIED over 8 bins
(`build_steer_v6.py --anchor-stratify warhead_planarity`). Within each bin of ANCHOR
planarity, UP and DOWN are equalised, so the direction is no longer inferable from the input
and the token must be read. Cost: 221,631 one-sided rows dropped to keep 25,198 balanced --
and that cost IS the fix, since those rows were teaching the model to ignore the instruction.

CAVEAT TO STATE UP FRONT: 17k rows is an order of magnitude below the 216k that produced the
null, so a failure here is ambiguous between "the token still does not help" and "too few
rows". Decide which by comparing GAP against the m25 arm at MATCHED row count.

---

## 9a. v7 READ IN FULL — 16/16 ARMS

    arm                          GAP_perm  GAP_flip   BENEFIT   verdict
    pocket_occupancy_over         +0.0035   +0.0048   +0.0052   USES + DIRECTIONAL + POSITIVE
    buried_sasa_over              +0.0049   +0.0065   -0.0068   uses + directional, overfits
    d_cys_scaffold_over           +0.0025   +0.0042   -0.0099   uses + directional, overfits
    theta_bd_over                 -0.0019   -0.0048   -0.0006   null
    ALL FOUR *_warmboth            ~0        ~0        ~0       null

TWO CLEAN READINGS:
  1. OVERSAMPLING IS WHAT WAKES THE POCKET CHANNEL. Every positive is an `over` arm
     (12 ep, bs16, lr5e-5); every matched warm-start arm is null. The pocket nulls were
     partly UNDERTRAINING, not absent signal.
  2. The matched-control `warmboth` arms CONFIRM the v6 withdrawal: with both arms sharing
     an init, BENEFIT collapses from +0.03..+0.08 to ~0. v6 measured the warm start.

pocket_occupancy is the FIRST complex-side candidate. n=1, 1,374 rows. Replicate across
seeds before it is quoted, and run cohort_shift on it.

## 9b. ROLE STEERING — WEIGHTS EXIST, TWO GOTCHAS

Weights are `ckpt_A_role/`, `ckpt_A_role_strat/`, `ckpt_A_role_conv/` (13 epochs) plus the
MATCHED CONTROL `ckpt_A0_strat/`. Role is the only param that already has its unconditioned
control trained.

  * THE FILES ARE `.ckpt`, NOT `.pt`. A `ls ckpt_A_role/*.pt` glob returns nothing and reads
    like the weights are gone. They are not.
  * THE KEY IS `model_state`, NOT `network_state`, and the conditioning table is `role_emb`
    (PhaseA), not `instr_emb` (SteerNet). Both loaders use strict=False, so feeding one to
    the other SUCCEEDS SILENTLY with a RANDOM embedding -- valid molecules, meaningless
    numbers. `cohort_shift.load()` now detects the type from the weights and ASSERTS the
    conditioning tensor came from the file.

  ROLE COHORT SHIFT MUST BE REPORTED PER ROLE. train_strat is
  WARHEAD 149,953 / DECORATION 73,967 / SCAFFOLD 35,993 / LINKER 3,335 (45x spread) and
  valid_strat is deliberately REBALANCED (LINKER ~10x enriched). Any pooled role number is a
  MIX ARTIFACT. Data: `data/roles/train_strat.csv` 263,248 rows, `valid_strat.csv` 3,169.

## 9c. FIRST COHORT-SHIFT RESULT (linker_atom_count, 120 anchors, OLD broken labels)

    cohort        mean   median
    instr_UP     3.635    3.0
    none         3.135    3.0     <- unsteered baseline
    instr_DOWN   2.711    2.0

    UP vs DOWN    mean +0.92   KS p 6.2e-13
    UP vs none    mean +0.50   KS p 0.0008
    DOWN vs none  mean -0.42   KS p 0.003

The steered cohorts BRACKET the baseline in both directions, near-symmetrically. This is the
strongest steering evidence in the project and it was produced on the BROKEN labels, so it
should improve after the relabel. Redo at n=5000 on `molecule_params_v3.csv`.

## 10. KEY FILES

    stage0/covalent_filter.py        warhead panel, 9/9 on named drugs
    stage0/build_covalent_union.py   BOTH branches gated (CovInDB was unfiltered: 50.8% dropped)
    stage0/label_molecule_params.py  ligand params — RING FIX HERE
    stage0/label_pocket_pairs.py     pocket params — RING FIX HERE TOO
    stage0/label_pocket_extra.py     polar_contacts, buried_sasa_per_ha
    stage0/build_steer_v5.py         scaffold-disjoint + random splits
    stage0/build_steer_v6.py         large-effect-only, SAME capped at 20%
    stage0/train_steer_v5.py         one arm per param, fine-tunes the mol2mol prior
    stage0/generate_and_score.py     cohort generation + both scoring panels
    stage0/theta_bd_falsifier.py     the pre-registered test theta_bd survived
    stage0/cohort_shift.py           COHORT-LEVEL eval: steered vs unsteered distributions,
                                     KS test, per-role mode, conditioning-load guard
    stage0/run_v7.sh                 matched warm-start + oversample pocket rescue
    data/covalent_final_v2/          1,101,089 pairs / 19,538 molecules, 0.00% contaminant
    data/labels/molecule_params_v3.csv   RELABELLED — USE THIS ONE

---

## 11. SETTLED NUMBERS

- Corpus v2: **1,101,089 pairs / 19,538 molecules**; contaminant match **37.69% → 0.00%**;
  terminal acrylamide **15.16% → 43.22%**; MW median 482.
- theta_bd survives its falsifier: sd **10.379 deg at <=1.8 A** vs 11.228 pooled, FLAT across
  four resolution bins. Not restraint slop.
- Pocket instruction yields (5,689 same-protein pairs): theta_bd 67.6% moved / balance 0.98 ·
  buried_sasa 66.5% / 0.94 · pocket_occupancy 37.7% / 0.96 · d_cys_scaffold 31.1% / 0.64.
- **280 proteins**, but **P0DTD1 is 38.5% of pairs**; 45 have >=20 pairs, 8 have >=100.
  (Bears on any per-protein or MAML plan.)
- Generation panel (linker arm, small sample): validity 96.7%, uniqueness 94.0%,
  novelty 94.6%, QED 0.758, warhead retention 75%.

---

# NIGHT RUN 2026-09-18 — FINAL RESULTS

## Verdict: 3 of 7 params carry the product claim, and all three are TOPOLOGICAL.

The product claim is ALWAYS `steered vs the model's own unsteered control` (`*_vs_none`),
NEVER `UP_vs_DOWN` (easier) and NEVER `*_vs_prior` (that measures the fine-tuning).

| param | product claim | KS p | status |
|---|---|---|---|
| linker_atom_count s20260916 | UP +0.9645 / DOWN -0.2150 vs none | ~0 / 3e-48 | **STEERS** |
| linker_atom_count s777 | UP +0.9220 / DOWN -0.2379 vs none | ~0 / 1e-53 | **REPLICATES** |
| acyl_N_motif | CHANGED +0.0764 / SAME -0.3191 vs none | 4e-12 / 4e-206 | **STEERS, asymmetric** |
| role (4 classes) | +1.55 / +1.62 / -1.41 / -2.34 vs none | 6e-74..8e-121 | **STEERS, all four** |
| warhead_planarity | UP +0.9198 vs none | **0.30** | NULL on distribution |
| buried_sasa, pocket_occupancy, theta_bd, d_cys_scaffold | — | — | UNSCOREABLE (see below) |

## Panels (n=5000 anchors)
| arm | validity | uniq | novelty | QED | warhead |
|---|---|---|---|---|---|
| acyl_N_motif | 0.934 | 0.956 | 0.998 | 0.655 | 0.996 |
| linker_atom_count | 0.947 | 0.967 | 0.999 | 0.644 | 0.998 |
| planarity instr | 0.927 | 0.948 | 1.000 | 0.645 | 0.998 |
| planarity none | 0.939 | **0.485** | 1.000 | 0.643 | 0.995 |

## JOINT MULTI-INSTRUCTION: NULL IN 5/5 CONFIGS
mixed -0.0016 | factorised -0.0023 | balanced -0.0035 | alternating -0.0011 | curriculum -0.0020
Mean -0.0021 against a ~0.002 noise floor, while GAP_flip runs +0.016..+0.026.
The instruction is USED (scrambling it costs 8-10x the floor) and NOT USEFUL (a two-model
contrast cannot clear zero). Representation (fused vs separate memory rows), sampling
(natural vs param-equalised) and batch order (pooled/interleaved/curriculum) all change
nothing. This is DEPENDENCE-without-BENEFIT, the pattern this project keeps rediscovering.

## THREE THINGS THAT ARE NOT WHAT THEY LOOK LIKE

1. POCKET PARAMS ARE STRUCTURALLY UNSCOREABLE AT COHORT LEVEL, not merely unimplemented.
   They come from `parse_pdb(PDB_DIR/<pdb>.pdb)` and need a crystal POSE. A generated SMILES
   has none. Scoring them would require docking every generation, which task #9 forbids.
   Their evidence stays at the held-out-loss level (GAP/BENEFIT) and cannot reach generation.

2. PLANARITY'S NULL IS REAL BUT ITS CONTROL IS DEGENERATE. `UP_vs_none` p=0.30 at n=5000 with
   4,583-4,677 usable molecules per arm -- properly powered. BUT the `none` arm it is measured
   against has uniqueness 0.485, i.e. 51.5% duplicates, while the steered arm has 0.948.
   So the INSTRUCTION NEARLY DOUBLES COHORT DIVERSITY even though it does not move the
   planarity distribution. "No difference from unsteered" is a weaker statement when the
   unsteered model emits ~2,400 distinct molecules out of 5,000. Carry this as a separate,
   smaller claim; do not file the param as simply dead.

3. THE COVALENT FINE-TUNING MAKES MOLECULES LESS PLANAR, NOT MORE. `none` 35.56 deg mean
   deviation vs prior 28.05 (p=5e-102). This CONTRADICTS the standing belief. And it is the
   fine-tuning, not the instruction, that does all the work: UP_vs_prior +8.43 (p=4e-114)
   against UP_vs_none +0.92 (p=0.30).

## HARNESS BUGS FIXED TONIGHT (all were silently producing plausible wrong numbers)
* `sample()` decoded ONE molecule at a time -- 635k GPU round-trips per arm. Now batched: a
  n=200 probe went from >10 min to 17 s. Numbers reproduce in sign/rank/significance but are
  a DIFFERENT DRAW (batching changes the shared generator's order), not bit-identical.
* `param_value()` had NO branch for warhead_planarity -- fell through to `return None`, so
  5000/5000 were logged "not computable" in every arm INCLUDING the untouched prior. The
  repo's four-levels-up path trap bit the fix too (three dirnames lands on experiments/).
* ETKDG costs 2.709 s/molecule on REAL molecules (mean MW 373), not the 0.092 s a toy
  benchmark suggested -- a 29x gap, because cost scales with rotatable bonds. 20,000
  molecules is 15 HOURS serial. `precompute()` now parallelises it across 7 workers. It was
  wired into cohort_shift FIRST and generate_and_score SECOND -- the panel path sat on the
  serial route for an hour looking "stalled".
* acyl_N_motif's vocabulary is CHANGED/SAME, NOT UP/DOWN. Sampling UP fed it a token it had
  never seen, in BOTH the contrast harness and the panel generator. That produced 4,171
  "invalid SMILES" that looked like a model result, and a panel (validity 0.581, QED 0.383)
  that looked like poor chemistry. Corrected: 0.934 / 0.655. Fixed in both places.
* `summarise_eval` tested `(ks_p or 1) < 0.01`. A KS p of EXACTLY 0.0 is FALSY, so the
  strongest possible evidence was replaced by 1 and printed as "no cohort shift" -- which is
  what linker_atom_count (mean +0.96, p=0) originally reported.

## PROCESS TRAPS RE-CONFIRMED
* `pkill -f X` over ssh matches the SSH COMMAND'S OWN ARGV, exactly like `pgrep -f X`. It
  silently kills nothing and returns nothing. Kill by PID.
* An ssh CLIENT timeout does not kill the REMOTE process. A "timed out" verification probe
  ran on for 51 minutes at 99% CPU, aimed at overwriting a verified artifact.
* py-spy is the right tool for "is it stalled or slow" -- it showed the planarity job was
  genuinely inside `_compute_2d_one`, which saved 61 minutes of real work from being binned.
* Two panels each using a 7-worker pool must run SEQUENTIALLY, not concurrently.

## CHECKPOINT/ARTIFACT HYGIENE
`results/full_eval/_dupes/` holds quarantined files that were polluting the summary table:
  * `linker_atom_count.VERIFIED.json` -- a backup copy, double-counted in the verdict list.
  * `warhead_planarity_panel.V5_UNSTRAT.json` -- generated from ckpt_steer_v5 (UNstratified)
    while the null it was being used to qualify came from ckpt_rungA (stratified). Citing it
    against that null was a CHECKPOINT STRADDLE. Its 0.499 novelty is a property of the v5
    model and says nothing about the stratified one, whose novelty is 1.000.
Rule: a panel and the null it qualifies must come from the SAME checkpoint. Check `ckpt` in
the JSON before quoting any panel beside any contrast.

## OPEN / NEXT
* Nothing is running. Both V100s idle. 11 result JSONs + 4 clean panels on disk.
* Tonight's five harness fixes are UNCOMMITTED (`git status` shows M on cohort_shift.py,
  generate_and_score.py, qa_sweep.py, summarise_eval.py, train_joint.py + new files).
* qa_sweep is 6/6; check 6 (joint valid SAME < 55%) was added tonight after the joint pool
  shipped at 83.9% SAME and collapsed GAP_flip onto GAP_perm.
* If joint training is retried: the null is about the CHANNEL, not the schedule. Four
  schedule/representation variants changed nothing. Make the instruction non-redundant given
  the anchor first, or expect the same result.
