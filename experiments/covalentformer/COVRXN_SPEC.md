# CovRXN — a covalent reaction adapter with an explicit pre/post state

Clean-sheet design. Evaluated **against** the current steering model, not built on top of it.
The current model is the baseline arm; nothing here inherits its assumptions.

---

## 0. The one design change that makes the pre-state trainable

The proposal's distinctive claim is joint modelling of the **pre-covalent recognition state** and
the **post-covalent adduct**. The obvious implementation — synthesise the pre-covalent pose by
breaking the bond and relaxing — makes the pre-state label a deterministic function of
(post-covalent coordinates, molecular graph, our own minimiser). Training a head on it teaches
the model our relaxation protocol.

**CovRXN defines the pre-covalent state by what is OBSERVED in the crystal instead.**

Pre-covalent recognition is carried by the **non-covalent interaction fingerprint** — which pocket
residues contact which ligand atoms, by interaction type — computed on the crystal complex with the
covalent bond and its two flanking atoms excluded. Those contacts are measured, not synthesised, and
they are what a medicinal chemist actually optimises when improving reversible affinity before the
covalent step. The post-covalent state stays what it always was: the bond geometry.

The synthesised pre-covalent pose is retained as **an optional arm (A4)**, so the question "does a
relaxed pre-pose add anything over the observed contact map?" is answered by measurement rather
than assumed either way.

---

## 1. Architecture

Three modules. The generator is a **new** scaffold-infilling decoder, not the Mol2Mol editor.

```
 (pocket, reactive residue, hit ligand, reaction class)
                    |
        [1] Reaction Site Encoder  (SE(3)-invariant by FRAME, not by equivariant layers)
                    |
            Z_cov = [z_rxn, z_pre, z_post]        3 tokens, d=256
                    |
        [2] Dual-state auxiliary heads  (supervise Z_cov directly)
                    |
        [3] Scaffold-infilling SMILES decoder  <- cross-attends to Z_cov
                    |
              analogue SMILES
```

### [1] Reaction Site Encoder (RSE)

**The reaction-centric frame is the core trick, and it removes the need for equivariant layers.**
Build an orthonormal frame from the reaction itself:

- origin `C_E` — the electrophilic carbon
- `z` — unit vector `C_E -> S_gamma` (or O/N for Ser/Lys/Thr nucleophiles): the attack vector
- `x` — the `C_E -> O_carbonyl` direction, Gram-Schmidt orthogonalised against `z`
- `y = z cross x`

Every pocket and ligand atom is expressed in this frame. Coordinates are then **invariant to global
rotation and translation by construction**. This is strictly simpler than an SE(3)-equivariant
network and has no learned invariance to get wrong — the frame is defined by the chemistry.

Inputs, all within 12 Å of `C_E`:
- pocket atoms: element, residue type, backbone/sidechain flag, is-the-reactive-residue flag, `(x,y,z)` in frame
- ligand atoms: element, aromaticity, formal charge, is-electrophile flag, `(x,y,z)` in frame
- scalars: reaction class (one-hot), nucleophile residue type, resolution

Body: 4 transformer blocks, d=256, 8 heads, over the joint atom set (~250 atoms), with a learned
atom-type embedding plus a radial-basis expansion of `|r|` and the frame components as continuous
features. Three learned query tokens read out `z_rxn`, `z_pre`, `z_post`.

~3.2M parameters. Small on purpose: 5,689 pairs.

### [2] Dual-state auxiliary heads

| head | input | target | source | note |
|---|---|---|---|---|
| `H_rxn` | `z_rxn` | reaction class, nucleophile residue type | observed | the only label with large entropy |
| `H_pre` | `z_pre` | **non-covalent interaction fingerprint**: per-pocket-residue contact vector (H-bond donor/acceptor, hydrophobic, pi-stack, salt bridge), covalent bond + flanking atoms EXCLUDED | observed | this is the recognition state |
| `H_post` | `z_post` | covalent bond **angle** `C_E–S–C_beta` + dihedral. **`d(C_E–S)` is DROPPED** — it is a bond length (sd ~0.11 Å), and CovDocker independently concedes the point by sampling it from N(μ,σ) rather than predicting it (§3.4) | observed | see §5b |

`H_pre` is a multi-label classification over (residue, interaction-type) cells, not a coordinate
regression. That is what makes it a recognition objective rather than a pose-reconstruction one.

### [3] Scaffold-infilling decoder

New, not the Mol2Mol editor. Input is the hit with one or more regions masked:

```
[BOS] c1ccc(cc1)C(=O)N [MASK_LINKER] [ELECTROPHILE] C(=O)C=C [EOS]
```

- `[MASK_*]` marks the region to regenerate — warhead, linker, or decoration.
- `[ELECTROPHILE]` tags the electrophilic atom in the sequence, binding `Z_cov` to a specific
  substructure. **This tag carries no new information** (the electrophile is usually recoverable by
  substructure match) — it is a positional/alignment inductive bias, and arm A2 measures whether
  alignment alone is worth anything.
- 6 decoder layers, d=256. Cross-attends to `[Z_cov ; encoder memory]`.

---

## 2. Training data

### Tier 1 — per-complex records (the new asset)
From 1,749 PDB structures (union of both sides) behind 5,689 covalent pairs, 280 proteins.
Per complex: reactive residue + atom, electrophile atom, reaction class, pocket atoms in frame,
interaction fingerprint, covalent bond geometry, ligand graph, SMILES.
**Expected yield 60–80% after parse/ligand-match failures — the manifest gives the real number.**

### Tier 2 — edit pairs
The 5,689 covalent pairs give (anchor, target) with a masked region and Δ labels.

### Tier 3 — generator pretraining
The existing 1.1M ligand-only pairs pretrain the infilling decoder. No structure needed.

### The data facts that shape every split
- **P0DTD1 (Mpro) is 2,191 / 5,689 = 38.5%.** Random splits are invalid here.
- 280 proteins; the next largest are P25043 (301), P0C6X7 (190), P00533 (189).
- Splits are **leave-protein-out**, and **Mpro is always its own named fold**, reported separately.

---

## 3. Training procedure

**Phase 0 — gates (CPU, before any GPU spend).** §5.

**Phase A — RSE pretraining, no generator.**
Train RSE + the three heads alone on Tier 1. This is the deliberate departure from how the current
model was built: *verify the encoder learns real structure before wiring it to a decoder.* If the
encoder cannot beat the 2D control here, nothing downstream can rescue it.
~20 epochs, AdamW 3e-4, bs 32, leave-protein-out.

**Phase B — generator pretraining, no structure.**
Infilling decoder on Tier 3, `[MASK_*]` + `[ELECTROPHILE]` tags, no `Z_cov`. Gives validity and
chemical priors. ~2 epochs on 1.1M pairs.

**Phase C — adapter wiring.** Freeze RSE and most of the decoder; train only cross-attention
adapters + the top decoder block on Tier 2.
`L = L_SMILES + λ_rxn·L_rxn + λ_pre·L_pre + λ_post·L_post`
λ set so each auxiliary gradient norm is a **measured** fraction of `L_SMILES` at init
(λ_rxn ≈ 10%, λ_pre ≈ 5%, λ_post ≈ 2%) — measured, not guessed.

**Phase D — joint fine-tune,** LR 1e-5, 1 epoch, only if C improves on held-out proteins.

---

## 4. Arms — controls are arms, not afterthoughts

| arm | what it isolates |
|---|---|
| **A0** current steering model | the incumbent baseline |
| **A1** generate-and-filter | the compute-matched non-model baseline |
| **A2** tag + reaction class only, no 3D | is the win alignment rather than geometry? |
| **A3** full CovRXN | the proposal |
| **A4** A3 + synthesised pre-covalent pose | does a relaxed pre-pose beat the observed contact map? |
| **C1** 2D control: ECFP4 into the same heads | is the 3D encoder decoration? |
| **C2** protein-one-hot conditioning only | is "pocket" just a protein-identity code? |
| **C3** A3 with `Z_cov` permuted after training | does the decoder actually use the channel? |
| **C4** A3 with all λ = 0 | does the auxiliary loss do any work? |

**C2 and C3 are the two that can end the programme**, and both are cheap.

---

## 5. Pre-registered gates

- **G1 label reliability** — regenerate each label under 10 perturbations; require ICC ≥ 0.6.
- **G2 dynamic range** — per target, require ≥ 3 effective bits. `d(C_E–S)` is expected to FAIL
  (it is a bond length); if it does, `λ_post = 0` and `H_post` is dropped to bond-angle/dihedral only.
- **G3 descriptor null** — nested models under leave-Mpro-out:
  `(0) constant → (1) +reaction class → (2) +protein one-hot → (3) +2D descriptors → (4) +post-geometry → (5) +full 3D`.
  **Build the adapter only if `R²(5) − R²(3) ≥ 0.15` with a bootstrap CI excluding zero.**
- **G4 decoder usage** — after Phase C, permuting `Z_cov` must cost ≥ 0.01 held-out loss. A prior
  version of this project measured that cost at **−0.000188** on a correctly wired channel.

G3 is the one with real risk: six independent constructions in this project have found 3D geometry
labels collapse to topology. It is ~4 CPU-hours and it runs before the GPU spend, not after.

---

## 5b. Novelty — what survives a literature check, and what does not

Checked against CovDocker (KDD'25), Leng et al. PCCP 2026 (CovMTL-DTA), PoseCheck (2023).

**Already claimed by others — do NOT write the paper around these:**
- **Pre/post covalent state modelling is CovDocker's framing** (§3.3): their Task 2 maps pre-reactive
  ligand + reactive residue → post-reactive ligand. The pre/post vocabulary is theirs.
- **Interaction fingerprints as generation conditioning** — DeepICL (Nat Commun 2024) already
  conditions 3D generation on a specified interaction profile. Non-covalent, de novo.
- **Reaction-centric frame** — frame-based SE(3) invariance is standard (AF2 IPA, FrameDiff, GVP).
  Choosing the reaction atoms is a parameterisation, not a new mechanism. It is good engineering;
  it is not a contribution.
- **Scaffold infilling** (SAFE-GPT, Lib-INVENT, Link-INVENT), **adapter cross-attention on a SMILES
  LM**, and **warhead SMARTS tagging** (CovMTL-DTA §2.5) are all off-the-shelf.

**The one element that survives as unclaimed:**
> Using the **observed non-covalent recognition fingerprint** of a covalent complex as a supervised
> conditioning channel **explicitly decoupled from the covalent-reaction channel**, to drive
> scaffold-constrained analogue generation.

Nobody has separated *recognition* from *reaction* as two conditioning signals for a generator.
**This is a task + conditioning-signal claim, not an architecture claim.**

**The positioning that is strongest, because it is a gap rather than a variation:** none of the three
addresses **hit-to-lead**. CovDocker is docking + product prediction (ligand given). CovMTL-DTA is
affinity ranking over a fixed library. PoseCheck critiques de novo generation. In all three the
molecule is either given or invented from scratch; **none optimises an existing hit under a scaffold
constraint** — the step medicinal chemists actually perform.

**Competitive warning:** Leng et al. name "explicit 3D pocket features and reaction-related
descriptors" as their future work (§4). A funded group has publicly declared the adjacent direction.
The recognition/reaction decoupling is the part they have not stated. Lead with it.

**Independent confirmation of gate G2:** CovDocker post-processes covalent bond length by *sampling*
from N(μ,σ) rather than predicting it (§3.4). That is a published group conceding the quantity is
not learnable. `H_post` is angle/dihedral-only from day one; `d(C_E–S)` is dropped without waiting
for G2 to fail.

---

## 6. Success criterion

Not held-out loss. The primary task is **retrospective analogue recovery** on leave-protein-out
folds: from the 5,689 covalent pairs, mask the varied region of the earlier compound and measure
**top-K recovery of the actual later analogue** (K = 1/3/5/10). CovRXN must beat A1
(generate-and-filter at matched compute) and A2 (tag-only). Mpro reported separately.

**Two rows of the results table must be comparable to published work, not self-defined:**

| metric | source | published bar |
|---|---|---|
| top-K exact match (K=1/3/5/10) | CovDocker Task 2, their released split | Chemformer 76.7 / 83.0 / 83.1 / 83.7 |
| AA_accuracy (nucleophile residue) | CovDocker §4.3 — a Phase A bar for the encoder | 63.5% |
| IFP-Tanimoto to reference / clash count / UFF strain | PoseCheck §3 | the field-standard triad |
| warhead-class stratified reporting | CovMTL-DTA, 9 SMARTS classes | — |

**Never score A1 by docking score.** Leng et al. §3.2 measure docking-score-vs-pIC50 correlation at
|r| < 0.2 across 17 covalent targets, strongly negative for several (CTSK −0.74). Docking score does
not rank covalent potency, and our own 292-cofold campaign already found covalent-fit metrics null.

**Control C2 is an ESM sequence embedding, not a protein one-hot** — a far stronger protein-identity
baseline. If ESM-only matches CovRXN, the pocket adds nothing and the programme ends there.
