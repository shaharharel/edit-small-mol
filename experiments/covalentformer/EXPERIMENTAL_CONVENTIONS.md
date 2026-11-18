# Experimental conventions — pocket-aware hit2lead

**This file is the only place a dataset size, a context level or a run name is defined.** It exists
because the same corpus has been called the 9k, 8,802 and 7,098 in three days, and because a change
to the pocket representation was briefly tested as "v2 of a literature corpus", which confounded it
with four unrelated filters. Nothing is quoted anywhere — report, paper, slide — unless it is here.

Written 2026-11-16. Every number below was measured, and the command that measures it is given.

---

## 1. The base model is the same in every arm

| | |
|---|---|
| base | **ChemDFM-v2.0-14B** (`OpenDFM/ChemDFM-v2.0-14B`), Qwen2 architecture, bf16 |
| adapter | LoRA r=16, α=32, dropout 0.05 on `q,k,v,o,gate,up,down` — 68.8 M trainable parameters in **every** SFT run below, so "trainable rows" and "trainable parameters" are never the same number |
| optimiser | lr 1e-4 cosine, per-device batch 1, grad-accum 8 (effective 8), gradient checkpointing |
| loss | completion-only. The prompt — instruction, SMILES, pocket — is masked; an unmasked objective would spend ~90% of the gradient regenerating a table the model is given |
| hardware | one A100-40GB, spot. Two machines, A (`ai-gpu-a100`, us-central1-a) and B (`ai-gpu-a100-b`, us-central1-b) |

`ether0` and `smiley` runs in `sft_runs/` are a **different base model** and are not comparable to
anything here. If an arm does not say ChemDFM-14B, it is not in this programme.

---

## 2. Pocket representation levels — P0 … P3

The pocket representation is a property of the **prompt**, not of a dataset. It applies to every
corpus at once, so it is numbered independently and an arm is named `<corpus>_<level>`.

| level | what the prompt contains | residues the model can see | median prompt tokens (21k) |
|---|---|---|---|
| **P0** `blind` | no pocket at all. TARGET name + INPUT SMILES only | 0 | — |
| **P1** `table` | **4 Å per-atom contact table**: one row per ligand heavy atom giving that atom's *single nearest* protein atom, plus a `NOTHING WITHIN 4.0 A` line so the table is provably complete | **11.5** of the 22.9 in range | 1,188 (p95 1,521 / max 2,410) |
| **P2** `table+block5A` | P1 **plus** `POCKET RESIDUES WITHIN 5.0 A of any ligand atom, with closest approach` — one row per *residue* | **22.9** — all of them | **1,426** (p95 1,810 / max 2,760) |
| **P3** `table+block5A+offsets` | P2, plus the per-target numbering offset applied to the **completion's** residue numbers so the paper's convention is translated into the structure's | same as P2 | ≈ P2 |

**Why P2 is not "just widen the table to 5 Å".** The table has one row per *ligand atom* and names
only that atom's nearest partner, so a residue that is never closest to any single atom cannot
appear at **any** cutoff. Measured over 60 pockets: 4 Å table 11.5 residues, 5 Å table 12.1,
P2 block 22.9, truth within 5 Å 22.9. Widening buys 0.6 residues; the second projection buys 11.4.

**P3 is a correctness fix, not a representation.** It touches **154 of 7,098 trainable rows (2.2%)**
in the 9k and 63 of 2,971 (2.1%) in the 5k — 16 targets. It cannot move a training curve and must
never be tested as one; its payoff is in grounding, where it lifts supportable residue claims from
28% to 66%. **It applies to the literature corpora only**: the 21k's reasons are written against
our own structures, so there is no foreign convention to translate.

Levels are *cumulative and additive*: P2 = P1 + one block, with the instruction, TARGET line, INPUT
line and contact table byte-identical. That is what makes an A/B at this level interpretable.

```bash
# P1 -> P2 on any corpus, changing nothing else
python experiments/covalentformer/add_residue_block_to_corpus.py \
    --in sft_out_potency_21k/sft_pocket.jsonl --out sft_out_21k_P2/sft_pocket.jsonl --radius 5.0
# the offsets P3 applies
python experiments/covalentformer/build_residue_offsets.py
```

---

## 2b. W4 — the labelling process, and the only one there is

**W4 is our agent-driven labelling of ChEMBL matched pairs.** It is the process that produced the
21k, it is still the process, and as of 2026-11-17 it shows labellers a **5 A contact table and the
residue block** — the same pocket the model is given at inference. There is no other active
labelling track.

W-numbers and P-numbers are different axes and must not be confused:

| | |
|---|---|
| **W4** | the labelling PROCESS — what an external labeller is shown and asked for |
| **P0 … P3** | the pocket REPRESENTATION — what the model is shown in its prompt |

They were independent until now. The current W4 round is the first time they are deliberately
aligned, and that is its whole point: measured on the 21k, **100% of the residue mentions in the
existing labels are residues the old 4 A table named — 5,963 of 5,963, zero from the block.** A
labeller cannot cite what they were never shown, so the supervision could not reference the block,
and a model trained on those labels names a block-only residue **0% of the time even when the block
is in its prompt**. Widening what the labeller sees is the only thing that fixes that.

**W5 is CANCELLED.** `w5_CONTRACT.md` and `w5_build_package.py` remain in the tree as a record of
what was specified (`growth_opportunities`, `tight_contacts` — a growth-vector block) and are not
to be built or shipped. Do not read W5 as "the next round"; the next round is W4 again, with a
higher contract version.

### W4 rounds, in order

| round | packets | tasks | contract | pocket shown | where it went |
|---|---|---|---|---|---|
| T1 | 1,172 | 10,000 | v11 (residue citation REQUIRED) | 4 A table | relabelled as `t1relabel` under v12; **not in the 21k** |
| T2 | 2,212 | 10,000 | v12 | 4 A table | 11,468 rows of the 21k |
| T3 | 2,486 | 10,009 | v12 + the v13 patch | 4 A table | 11,509 rows of the 21k |
| `t1relabel` | 1,172 | 10,000 | v12 | 4 A table | 1,348 submissions, **unused** — worth revisiting |
| **5A (current)** | **3,234** | **13,350** | **v14** | **5 A table + residue block** | built 2026-11-17, ready to send |

Plus `pocketpair_stereo_1.5k`, 1,404 rows, built by a different script
(`pocketpair_stereo_task_package.py`) and still at the 4 A table.

Constant across every round: **one packet is one cofolded pocket**, not one pair (426 inputs carry
~11,500 pairs, a median of 24 analogues each, so a pair-per-file layout would show the same contact
table 24 times); **5 labellers**; **15% of packets double-labelled**, with agreement recorded rather
than used to drop rows; **no analogue structure is ever shown** (in v10 it was, and 24% of the first
2,000 labels named a residue that existed only on that side — claims the model can only fabricate);
and **the potency delta IS shown**, because it is how the labeller finds the reason, while the
contract forbids the sentence from stating it.

### The current round, v14

`~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_5A` — built by
`experiments/covalentformer/w4_rebuild_packets_5A.py`, which rebuilds the T2+T3 packets from their
own cofolds rather than re-deriving them, so every field except the pocket is byte-identical to what
was already validated. What changed:

  pocket_contacts    recomputed at 5.0 A. 15.5% of contact rows now sit in the new 4-5 A band and
                     95% of packets carry at least one row no previous round could show.
  pocket_residues    NEW, 23.9 residues per packet. Verified identical -- residue set and
                     distances -- to the block the model gets at inference.
  site_of_change     recomputed, because its `faces` and `dist_A` are read off the table.
  CONTRACT.md        amended, not rewritten: one row added to the table of what they are given,
                     one section saying the two are ONE pocket projected two ways, and the
                     operative sentence that a residue appearing only in `pocket_residues` may
                     now be cited.

**13,350 tasks, not 24k.** The 24,381-row corpus came from T2 and T3 labelling overlapping packet
sets plus doubles; the distinct content is 3,234 pockets and 13,350 analogues, and this round covers
each exactly once under one convention. Raising `--double-frac` is the lever if volume is wanted,
and it buys agreement data rather than accidental repetition.

## 2c. The comparison the programme is actually about: who wrote the rationale

Two label sources, trained SEPARATELY, competing on the same task. This is the axis; the pocket
representation and the training recipe are held fixed across both so that the comparison means
something.

| | label source | corpus | model |
|---|---|---|---|
| **literature** | the paper authors' own stated reasons, extracted from 2,392 papers | 23,728 within-assay triplets, 15,630 single-protein | the M1/M2/M3 family |
| **machine** | agent-driven W4 labelling of ChEMBL matched pairs | W4 v14, 3,293 pockets / 13,983 analogues / 24,383 labels | **chemdfm-21k-v2** |

They are NOT variants of one corpus and must never be merged into one training set without saying
so: the whole point is which kind of rationale produces the better model. The literature reasons are
`design_reason` 64% of the time -- stated before the result was known -- which is the signal the
machine labels structurally cannot contain. The machine labels are uniform, complete, and available
at any volume, which the literature is not.

BOTH SOURCES GET THE 5 A CONTACT TABLE AND THE RESIDUE BLOCK. That is settled and applies
everywhere from 2026-11-18: the literature corpora are built with `--table-radius 5.0
--residue-block-A 5.0`, and the W4 v14 packets show labellers `pocket_contacts` at 5 A plus
`pocket_residues`. No arm is built at 4 A again.

P3 IS IN THE PIPELINE FOR EVERY MODEL. It fixes a real defect and there is no argument for leaving
it out. What differs is how much it finds to fix, and that is a property of the label source rather
than a decision: P3 translates a PAPER's residue numbering into the
structure's, and only the literature rationales have a foreign convention to translate: a
serine-protease paper writes Ser195 where our folded sequence says 419. The W4 labels are written
by someone reading OUR contact table, so their numbers are already the structure's numbers --
measured, 100% of the 21k's 5,963 residue mentions are residues that table named. So P3 on the machine-labelled side is a measured NO-OP: it will rewrite 0 rows. It is still run
there, both so the two pipelines are identical and so the build log records a zero rather than
leaving a future reader to wonder whether the step was skipped. On the literature side it moves the
share of cited residues the prompt can support from 28% to 66%.

Held fixed across both so the comparison is about the labels and nothing else:
  pocket representation   5 A contact table + 5 A residue block
  base model              ChemDFM-v2.0-14B, LoRA r=16 alpha=32
  training recipe         --reason-weight inv_k, eval every 50 steps, warmup 60 absolute,
                          run to convergence rather than to an epoch count
  evaluation              the same 202-prompt common eval, the same pocket-swap null, the same
                          block-uptake and reason-to-molecule coupling checks

### The four models, settled 2026-11-18

| | label source | corpus | depends on |
|---|---|---|---|
| **M1** | literature | all single-protein, 15,630 triplets | the round-2 folds |
| **M2** | literature | single-protein AND more potent, 6,569 | the round-2 folds |
| **M3** | machine | the W4 v14 round, 24,383 labels | **the labelling round coming back** |
| **M4** | both, in sequence | M3's weights, then fine-tuned on M2's data | M3 |

All four at the 5 A contact table + residue block, all four with P3 in the pipeline.

M4 is the question neither M2 nor M3 can answer alone: whether an author's own reasoning transfers
onto a model that already knows the task from uniform machine labels. M2 and M3 compete; M4 asks
whether they compose.

M1 and M2 are gated only on compute. M3 is gated on EXTERNAL WORK -- the v14 packets have to be
labelled and returned, which is days, not hours. The existing 21k cannot stand in for M3: it was
labelled at a 4 A table with no residue block, so using it would break the one thing being held
fixed across the comparison. That is the whole reason the v14 relabelling round exists.

## 3. Datasets

Two label sources. Everything else is a filter on one of them.

### 3a. PocketPair-21k — labeller-written reasons on ChEMBL matched pairs

| | |
|---|---|
| id | `sft_out_potency_21k` (P1), `sft_out_21k_P2` (P2) |
| rows | **21,279 train / 2,795 val**, identical in both levels, with identical completions (label tokens 3,421,522 / 429,677 in both) |
| reason | written by a labeller *after* seeing the pair and its potency delta — a reconstruction |
| direction | potency-ordered by construction: the analogue is the more potent compound |

### 3b. PocketPair-literature — the authors' own reasons, from papers

Built from `data/lit_triplets/lit_triplets_retargeted.jsonl` (**13,502 triplets**, 98+ papers).
Upstream: `lit_triplets_v53.jsonl` holds **16,791**; the 3,289 lost at `withassay` are pairs for
which no single ChEMBL assay carries a value for *both* compounds, so they have no potency delta.

**There is exactly one triplet per (paper, pair)** — checked at both stages, 16,791 of 16,791 and
13,502 of 13,502. A pair is therefore never represented twice under different targets, which means
(a) the 4,700 non-single-protein rows are 4,700 pairs we lose outright, not alternate readings of
pairs we already hold, and (b) if a paper measured one pair against several proteins, we currently
keep one of them. That second one is an unexploited source of triplets and has not been sized.
A triplet is (input molecule, analogue, the author's reason) + target + potency delta in that paper's
own assay. 8,847 are `design_reason` (stated before the result was known), 4,655 `post_hoc`.

**We train on the `reason` field — the normalised design intent, ~25 words.** Not
`reason_verbatim` (the paper's raw sentence, ~37 words, line-broken) and not `evidence_quote`
(the surrounding paragraph, ~58 words). `reason == reason_verbatim` in **0 of 13,502** rows, so
this is checkable, not assumed. The completion is `reason + "\nSMILES: " + analogue`.

| corpus | gate | triplets | trainable | the name it should have |
|---|---|---|---|---|
| **"the 9k"** | SINGLE PROTEIN + a cofold exists | 8,802 → | **7,098** | `lit7k` |
| **"the 5k"** | the above + analogue is MORE potent | 3,662 → | **2,971** | `lit3k` |
| **"the 4k v2"** | the 9k + 4 extra filters (below) | | **4,113** | `lit9k_v2` ← the name lies in both directions |

The 9k/5k names come from the *pair* count before the cofold gate and should be retired.

### 3c. Why the numbers shrink — one filter, charged once, in order

`python experiments/covalentformer/lit_triplet_inventory.py` prints this and emits the gap queue.

```
SINGLE PROTEIN ("the 9k"): 8,802 triplets
  trainable, v1 (the corpus in training; cofold gate only)    7,098   80.6%
  lost: NO COFOLD of this molecule against this target        1,704   19.4%

  and if the four v2 filters are also applied:
  reason forbids what the analogue does  1,261 (14.3%)   counterion/solvate   350 (4.0%)
  input too large for hit-to-lead          483 ( 5.5%)   no cofold          1,359
  -> trainable 5,349
```

**What SINGLE PROTEIN means, and why it is not "one target".** It is ChEMBL's `target_type` on the
*assay* each triplet was measured in — one value per pair, not per protein. `SINGLE PROTEIN` means
that assay's target is **one defined protein**; there are **527 distinct proteins** behind the 8,802
rows. The gate is not about having few targets, it is about being able to build a pocket at all:
the prompt's contact table is per-ligand-atom against a specific chain, so a target that is an
ORGANISM (1,564 rows), a CELL-LINE (1,175) or NON-MOLECULAR (273) has no sequence and therefore no
pocket, at any effort.

Of the 4,700 non-single-protein rows:

| | rows | recoverable? |
|---|---|---|
| PROTEIN COMPLEX / COMPLEX GROUP / PPI / CHIMERIC | **704** | **yes, but by re-folding** — ChEMBL gives 2–16 definite chains and Boltz folds multi-chain receptors. 485 already have a pose keyed to the target, but **checked: those poses are single-chain** (chain A protein, chain B ligand), folded against one component only. They are usable only where the site lies entirely on the folded chain, which is exactly what a complex target makes doubtful. Treat them as needing a multi-chain re-fold, not as free rows |
| PROTEIN FAMILY | 277 | only per-row, by going back to the paper. ChEMBL gives 2–11 sequences and nothing says which member was assayed; folding one is a guess dressed as data |
| UNCHECKED | 689 | no — 0 sequences in ChEMBL for all 689 |
| ORGANISM / CELL-LINE / NON-MOLECULAR / ADMET / TISSUE / NUCLEIC-ACID | 3,030 | no — phenotypic readouts, there is no protein |

**The 9k is not direction-filtered** — 58.8% of its edits did *not* improve potency, which is the
honest distribution and the part the 21k structurally cannot contain. The 5k is the direction-
filtered subset, built so a head-to-head against the 21k measures the *label source* rather than
the task.

---

## 4. Runs — what is trained on what

| run | corpus | level | max_len | rows (train/val) | epochs | best val | note |
|---|---|---|---|---|---|---|---|
| `chemdfm_potency_21k_blind` | 21k | **P0** | 2560 | 21,279 / 2,795 | 4.00 | **0.9412** @ 2.00 | the no-pocket control |
| `chemdfm_potency_21k` | 21k | **P1** | 2560 | 21,279 / 2,795 | 3 of 10 | **0.8685** @ 3.0 | **truncated, not converged** — best is the LAST checkpoint |
| `chemdfm_21k_P2` | 21k | **P2** | 3072 | 21,279 / 2,795 | 3 (matched) | *running* | the controlled A/B |
| `chemdfm_lit9k` | lit7k | P1 | 2560 | 6,442 / 424 | 2.24 | 1.2465 @ **0.25** | early-stopped, patience exhausted |
| `chemdfm_lit5k` | lit3k | P1 | 2560 | 2,741 / 157 | 2.51 | 1.3243 @ **0.50** | early-stopped |
| `chemdfm_lit4k_v2` | lit9k_v2 | P1+block | 3328 | 3,885 / 228 | 2.49 | 1.1428 @ **0.50** | the tangled run; cleaning did NOT move the peak |
| `chemdfm_21k_R` / `_M` | 21k, split | P1 | 2560 | 21,279 / 2,795 | | | reason-only / molecule-only halves. **`_M` is NOT the 21k model** — its prompts contain `DESIGN REASON (given):` and its completions are bare SMILES. Using it as the 21k arm produced 62.9% input echo and 0 residue mentions |

**The 21k arm is `chemdfm_potency_21k`.** Written here because it has been got wrong twice.

**Pocket is worth ~0.07 nats at P1**: P0 0.9412 → P1 0.8685. Both on identical completions, so the
difference is the prompt. P1 was still improving when it was cut off, so this is a floor.

### Why the literature runs peak in their first half epoch — measured 2026-11-17

Three causes, in the order the evidence supports them. Two earlier explanations of mine are
**withdrawn** at the bottom; they were wrong in a way that pointed at the wrong fix.

**1. REASON MULTIPLICITY k = 7.73.** One extracted design episode is attached to several pairs from
the same paper, so the 9k's 6,674 training rows carry only **2,391 distinct rationales** (mean 7.7
rows per rationale, median 4, max 60). The 21k's multiplicity is **1.00** by construction. So at its
first evaluation — epoch 0.25 — the 9k model has already seen each unique rationale **1.93 times**,
while the 21k has seen each 0.25 times. *The literature runs are not stopping early. They are on
their second pass through the prose when the first measurement is taken.* The answers inside a
degenerate group are near-duplicates (same input molecule, mean pairwise Tanimoto 0.749, only 0.6%
of groups differ in scaffold) — an author's analogue series under one stated reason, not noise.

**2. THE BEST CHECKPOINT FALLS INSIDE LR WARMUP.** `warmup_ratio` is 0.03 of the *configured*
schedule, and these runs are configured for 10 epochs:

| run | max_steps | warmup steps | best checkpoint | peak LR reached? |
|---|---|---|---|---|
| `chemdfm_lit9k` | 8,060 | **242** | **step 201** | **no — ~83% of peak** |
| `chemdfm_potency_21k` | 26,600 | 798 | step 7,980 | yes |

We have never observed the literature corpus trained at a settled learning rate. And because the
eval grid is 0.25 epoch = 201 steps, the 9k's minimum is **censored**: it is somewhere in (0, 201],
and the grid cannot tell 60 steps from 200.

**3. THE TWO VAL SETS MEASURE DIFFERENT THINGS, and the 21k's is the flattering one.** 21k val is
split by ROW: 48.3% of its input molecules and 31.7% of its analogues also appear in training. 9k
val is split by PAPER: 0.7%, zero shared papers, zero shared reasons. A rise on held-out papers is
real generalisation decay; the 21k's monotone curve partly measures fit to molecules it has seen.
Absolute losses are not comparable either — the 21k's reasons come from one labeller and are
stylised and lower-entropy than 664 papers' prose.

**WITHDRAWN.** (i) *"A 1.1-nat degeneracy floor stops the loss improving."* The figure is per ROW;
`eval_loss` is a per-TOKEN mean, so over ~50-70 SMILES tokens it is about **0.02 nats/token**
against a val loss of 1.25 — and a constant floor cannot make a loss *rise*. (ii) *"Compare at
label-token budget, not epochs."* With per-device batch 1 the loss is a mean over each row's own
completion tokens, so every row contributes a similar gradient norm regardless of length; the
budget that matters is **optimizer steps**. In those units the three literature peaks are 208, 176
and 242 steps — **near-constant regardless of corpus size**, which is what a schedule or
multiplicity explanation predicts and a token-budget one does not. Every arm is therefore scored on **generated molecules over one common eval set**:
`data/pocketpair_lit/lit_common_eval.jsonl` (202 prompts), plus
`lit_common_eval_swap.jsonl` — the same 202 with another protein's residues substituted into the
table, geometry and distances kept. The swap is the pocket's null.

---

## 5. Naming rules, going forward

0. **W** is the labelling process, **P** is the prompt. W4 is the only active labelling track
   (W5 is cancelled); a W round is identified by its contract version, so the current one is
   "W4 v14". A model name never carries a W number -- what reaches the model is the P level and
   the corpus.
1. A corpus is named for its **trainable row count**, rounded down to the nearest thousand:
   `lit7k`, `lit3k`, `pp21k`. Never for a count taken earlier in the funnel.
2. A run is `<base>_<corpus>_<level>[_<seed>]` — `chemdfm_pp21k_P2_s0`. The level is always present.
3. A **representation** change (P-level) is tested by changing the level and **nothing else**, on
   the largest corpus, against the same level-minus-one run at a matched budget.
4. A **data** change (a filter, a relabel, an offset) is tested on the corpus it belongs to, and is
   never bundled with a representation change. `chemdfm_lit4k_v2` is the counter-example: four
   filters and a pocket block moved together, and it answered neither question.
5. An arm whose best checkpoint is the last one is **truncated, not converged**, and must say so
   wherever it is quoted.

---

## 6. Open gaps as of 2026-11-16

| | |
|---|---|
| cofold gap | **873 (molecule, target) jobs** missing, covering **1,923 triplets**. 536 jobs (1,112 triplets, 480 of them potency-gain) are under the 1,187-residue queue cap and are **running on B now** (`~/lit_gap_driver.sh`, 52 chunks, resumable). 337 jobs (811 triplets) are over the cap and need a raised cap |
| multi-chain | 704 complex/PPI/chimeric triplets are foldable but need a multi-chain queue, which `w4_make_cofold_jobs.py` cannot emit (one protein entity per YAML). 485 have a single-chain pose already; whether that pose's site is complete has to be decided per target |
| ceiling | if the queue runs dry: 9k arm 7,098 → **8,185**; 5k arm 2,971 → 3,451 |
| P3 | measured and correct, not yet applied to a corpus |
| **unextracted papers** | the 16,791 triplets come from **1,330 papers: 537 from `paper_extract/pdfs_top1000` and 793 from `pdfs_next1k`**. `pdfs_next2k` (690 ChEMBL papers) and `pdfs_v4` (684) have produced **zero** triplets — they were downloaded and never fed in. They sit at the SAME median rank (13.6k / 12.6k vs next1k's 12.7k) and the same median `est_sar_pairs` (76 / 82 vs 82), so at next1k's observed yield (83% of papers, 10.6 triplets each) they are worth **≈12,000 more triplets ≈ 5,000 more trainable rows** — more than the cofold gap buys. Extraction is LLM work, not GPU work, so it does not compete with training |

### Paper provenance, measured 2026-11-16

| pool | PDFs | ChEMBL papers | median rank | median est_sar_pairs | papers that yielded | triplets | per paper |
|---|---|---|---|---|---|---|---|
| `pdfs_top1000` | 988 | 972 | 497 | 773 | 537 | 8,135 | 15.1 |
| `pdfs_next1k` | 997 | 957 | 12,686 | 82 | 793 | 8,396 | 10.6 |
| `pdfs_next2k` | 695 | 690 | 13,603 | 76 | **0** | 0 | — |
| `pdfs_v4` | 690 | 684 | 12,625 | 82 | **0** | 0 | — |

### Which ranking, and the one that is dead

| file | papers | metric | status |
|---|---|---|---|
| `data/literature_intent_papers_ranked.csv` | 41,622 | `est_sar_pairs`, i.e. compound count | **DEAD.** Spearman **+0.03, p=0.74** against measured extraction yield on the 98-paper run — its top N is a random N. Its own head is reviews: "Recent advances in… USP7 inhibitors", 8,700 est pairs, whose authors made nothing |
| `data/literature_intent_papers_reranked_full.csv` | **41,622** | `intent_score`: title evidence of original med-chem synthesis, penalising review/in-silico framing | **current**, full depth |
| `data/literature_intent_papers_reranked_top6000.csv` | 6,000 | same | the top-6,000 slice that was actually used (`--take 6000`); identical to the first 6,000 rows of the full file |

**`intent_score` has a usable depth of about 8,800 papers, not 41,622.** It is a regex over the
title, so it only sorts papers whose title carries evidence either way:

```
score >=16   1,765 papers      score 11   2,102 (cumulative 5,975)
score >=13   3,727             score 10     646  <- the 6,000 cut falls INSIDE this tie
score >= 8   8,777             score  0  12,728  <- title carries no evidence; unsortable by this method
negative     1,486 (review / in-silico framing)   median over all 41,622: 4.0, range -36..32
```

Below score 8 the ordering stops being informative rather than becoming wrong: 12,728 papers score
exactly 0 because the heuristic found nothing to score. Extending the file deeper gives an arbitrary
order, not a worse one. Deciding those papers needs full text, not a title.

The old ranking is kept, not deleted, because `rank_old` is carried in both rerank files so the two
orderings can still be compared on yield after the fact — the validation the reranker asks for and
that has not been run.

Ranking (historical, for `pdfs_top1000`) is `data/literature_intent_papers_ranked.csv` (41,622
papers, ordered by estimated SAR pairs). `pdfs_top1000` is its head; the other pools were filled by what was downloadable, which is
why they spread to rank 41k. 31 papers that DID yield triplets have no PDF on disk under a matching
DOI, and 598 papers in the two used pools yielded nothing — attempted and empty, or never reached;
the v53 run left no per-paper log to tell them apart, and `data/source_papers/batches*` is an
earlier covalent stream (134 ChEMBL papers, 4 of which produced triplets), not this provenance.
