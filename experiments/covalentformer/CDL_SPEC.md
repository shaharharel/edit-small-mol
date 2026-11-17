# CDL — a Covalent Design Language for hit-to-lead

Revised after reading ReactSeq (NMI'25), ConfSeq (NMI'26), HME/Chain-of-Fragment (NatComm'26),
CovaGEN (CommBio'26), CovDocker (KDD'25). Every change below is forced by something in those
papers, and each is named.

---

## 0. The rule the precedent imposes, and what it deletes

**In all three successful cases the intermediate is an abstraction of the OUTPUT, not a plan about
the input.** ReactSeq's edit string is a lossless reparameterisation of the reactants — given
(product, edits) the answer is deterministic. ConfSeq *is* the conformation, discretised.
Chain-of-Fragment is a lossy coarsening of the target molecule. None of them "reasons about" its
input.

Measured against that rule, most of the originally proposed CDL fields are decoration:

| proposed field | verdict | where it goes |
|---|---|---|
| reactive residue | input-derivable (hit's own residue; usually one Cys in the pocket) | **input side** |
| reactive atom | input-derivable given the warhead | **input side** |
| reaction class | deterministic function of (warhead, residue) — ReactSeq puts class on the SOURCE side for exactly this reason | **input side** |
| nucleophile–electrophile distance | ~0 bits. It is a bond length, ~1.8 Å. CovDocker §3.4 *samples* it from N(μ,σ) rather than predicting it | **DELETED** |
| attack angle | ~0 bits. Bürgi–Dunitz, ~105°. Also unavailable at inference | **DELETED** |
| preserved scaffold | target-dependent but near-degenerate ("almost all of the hit") | **input side**, as the mask |
| **editable region / exit vector** | genuinely target-dependent and informative — this is ReactSeq's `!` | **KEEP** |
| **warhead change** | target-dependent *only if our pairs contain swaps* — measurable, see G-CDL1 | **KEEP, conditionally** |

Deleting the geometry fields is not a retreat. It is the third independent route to the same
conclusion: our own crystal measurement, CovDocker's sampling concession, and the Bürgi–Dunitz
constant all say the post-covalent geometry has no design entropy.

---

## 1. What makes CDL more than "ReactSeq with a protein"

A three-field edit grammar would be ReactSeq transplanted, and a reviewer would say so. The element
that is **not** in any of the five papers is a **mechanistic intent axis supervised by an observed
Δ-interaction fingerprint between two crystal complexes of the same target.**

Covalent SAR has two separable levers — reversible recognition (K_I) and the covalent step
(k_inact). CDL states **which lever an edit pulls**, and that label is derived from data, not
asserted: take the ProLIF-style interaction fingerprint of the hit complex and of the analogue
complex, and diff them.

```
<INTENT: RECOGNITION>   contacts change, warhead class unchanged
<INTENT: REACTION>      warhead class changes, contact set largely preserved
<INTENT: BOTH>          both change
```

with the specific contacts named:

```
<CONTACT_ADD: GLU166_hbond> <CONTACT_DROP: MET49_hydrophobic>
```

This is target-dependent, observed, has real entropy, and is the thing a covalent medicinal chemist
actually reasons about. **It is also the same object PoseCheck uses as an evaluation metric**
(IFP-Tanimoto to the reference), so one quantity serves as both training target and published-scale
evaluation.

---

## 2. The grammar

Following ReactSeq's character-level tokenisation with reserved tokens, and its convention of
putting known context on the **source** side.

```
SOURCE (all input-derivable, given, never generated):
  <RES:CYS> <RXN:michael_addition> <WCLASS:acrylamide>
  Cc1ccc(cc1)C(=O)N!CCC(=O)C=C
                    ^ mask marks the editable region, ReactSeq's `!`

TARGET (generated, in this order):
  <CDL>
    <LOCUS: 14>                      edit site, ReactSeq's `!` as a token
    <OP: LINK_EXTEND>                GROW | REPLACE | LINK_EXTEND | LINK_SHORTEN | RING_FUSE
    <WARHEAD: KEEP>                  KEEP | SWAP_TO:<class>
    <INTENT: RECOGNITION>            the new axis
    <CONTACT_ADD: GLU166_hbond>
  </CDL>
  Cc1ccc(cc1)C(=O)NCCCCC(=O)C=C      product SMILES
```

The model emits `<CDL>…</CDL>` then the SMILES, autoregressively, conditioned on both.

---

## 3. Gates on the grammar itself — run BEFORE training

**G-CDL1 — the entropy audit.** For every CDL field, estimate `H(field | pocket, hit)` empirically
on our own pairs. **Any field under ~0.2 bits is decoration and moves to the source side.** This is
the defence against the reviewer's obvious objection that the plan restates the prompt. It is a
CPU job over 5,689 pairs.

**G-CDL2 — does the warhead ever change?** If <10% of pairs swap warhead class, `<WARHEAD>`
collapses to a copy token and must be dropped. Measure, do not assume.

**G-CDL3 — is `<INTENT>` balanced?** If one class is >80%, the axis carries nothing.

---

## 4. Training — the ConfSeq/ReactSeq recipe, not the LLM recipe

**SMILES-enumeration augmentation is the single highest-value decision here.** ReactSeq: 40k
reactions × **100×**. ConfSeq: 39,990 molecules × 100×, and reached SOTA conformation prediction
from that. Re-deriving CDL per randomised atom rooting turns our 5,689 pairs into ~500k sequences.

**Stage 1** — teacher-forced: source → `<CDL>` + SMILES, jointly.
**Stage 2** — end-to-end on self-generated CDL (scheduled sampling).
**Splits** — leave-protein-out. **Mpro is always its own fold** (38.5% of pairs).

### Arms

| arm | model | rationale |
|---|---|---|
| **B1** Qwen2.5-7B + LoRA | 7B, ~20M trainable | does general-language pretraining help a chemical grammar? |
| **B2** enc-dec 6+6 d=256 (~10–30M) | scratch | the ReactSeq/ConfSeq calibrated choice at this data scale |
| **B3** same, ZINC/ChEMBL warm start | ~10–30M | ReactSeq ships both; the comparison is a reported result |

**The literature does not support B1 at our scale** — HME is the only LLM case and needed >1M
molecules on 8×A100-80GB, having first trained its 800 new fragment tokens on 299K alignment pairs.
B1 runs because the question deserves an answer rather than a prior, not because it is favoured.

### Ablations — and the one that is ours

| ablation | status in the literature |
|---|---|
| CDL **removed** (source → SMILES directly) | HME ran it (Exact 0.261→0.334). A replication, not a contribution. |
| CDL **shuffled/corrupted** | **UNRUN IN ALL FIVE PAPERS.** This is ours. |
| CDL fields ablated one at a time | unrun |

HME does removal but never corruption, so it cannot separate *"the plan's content matters"* from
*"extra decoding budget helps."* And HME's own Chain-of-Fragment **loses on 2 of 6 targets** in
multi-objective. The corruption control is therefore both novel and the one that decides whether
CDL is real.

---

## 5. Novelty statement

**Unclaimed:** covalent **hit-to-lead analogue generation** as a task (CovaGEN is de novo, sequence-
conditioned, never sees a covalent complex; CovDocker is docking and product prediction); a
**generated intermediate design plan** in the covalent setting; the **mechanistic intent axis**
supervised by an observed Δ-interaction fingerprint; and the **corruption ablation**.

**What a reviewer will call incremental:** the edit-locus grammar is ReactSeq's `!`; plan-then-
generate is Chain-of-Fragment; reactive-residue and pre/post-covalent modelling are CovDocker's.
Lead with the intent axis and the hit-to-lead task, not with the grammar.

**Data ceiling, stated up front:** CovalentInDB 2.0 has **3,445 co-crystals** (8,303 is *inhibitors*);
CovDocker's dedup of three sources gives 2,754. Our **5,689 is pairs**, and must always be named as
pairs.

---

## 6. Evaluation

Primary: **top-K analogue recovery** (K=1/3/5/10) on leave-protein-out folds — deliberately
CovDocker Table 3's metric so the number is comparable (Chemformer 76.7/83.0/83.1/83.7).
Secondary: **IFP-Tanimoto to the reference hit**, clash count, UFF strain (PoseCheck §3).
Plus **AA_accuracy** for the residue head (CovDocker's bar: 63.5%).
Never score by docking score — |r|<0.2 vs pIC50 across 17 covalent targets (Leng et al. §3.2).
