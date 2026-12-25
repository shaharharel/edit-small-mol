# C1–C4 covalent cascade — predicate specification

**Status: FOR REVIEW. Not frozen. Do not score with these until approved.**

Per section 5 of `CovalentFormer_evaluation_v2.md` and the 2026-12-23 decision: implement a
decomposed C1–C4 cascade as the primary scientific evaluation; preserve both existing CHR
implementations unchanged as legacy metrics; report QED and MW separately; mark missing geometry
explicitly unscored; never award productive geometry merely because a covalent bond was imposed.

Everything below reuses criteria already implemented and validated in
`experiments/eval_lingo3dmol_plans.py`. Nothing here is a new threshold except where marked
**OPEN**.

---

## What the legacy metric was, and why it is not the cascade

`CHR_GATES` is a **seven-gate composite**:

```
connectivity_largest, acryl_largest, body_atom_C, d_SG_in_range,
body_atom_validity, QED_passing, MW_in_drug_range
```

Three properties make it unusable as the primary covalent evaluation:

1. **It blends axes.** `QED_passing` (QED ≥ 0.4) and `MW_in_drug_range` (MW ∈ [320, 480]) are
   drug-likeness filters. A molecule with correct covalent chemistry fails "covalent hit rate" on
   molecular weight alone.
2. **It silently skips missing geometry.** `d_SG_in_range` is skipped when no pose exists, so one
   label covers both scored and unscored geometry, and the denominator shifts between cohorts.
3. **A second definition exists.** `Covalent_Hit_Rate_v2` is built on a different metric set
   (hinge-clamp SMARTS, `LINKER_LENGTH_MAX = 4`, donor-arm geometry) and treats `None` as a fail.
   Both were computed and both were reported.

Both stay in the codebase untouched, reported as `legacy_CHR` and `legacy_CHR_v2`, for
reproducibility of previously published numbers only.

---

## The cascade

Each stage is evaluated independently and reported with its own denominator. A candidate reaches
stage *n* only if it passed stages 1…*n*−1, but **each stage's pass rate is also reported
unconditionally** over all valid candidates, so a low C4 cannot be hidden behind attrition.

### C1 — valid ligand

Reuses `m_connectivity_largest`.

| predicate | source | threshold |
|---|---|---|
| parses as a molecule | RDKit `smiles_to_mol` | non-null |
| not the parent | canonical isomeric key ≠ parent key | exact |
| single dominant fragment | `m_connectivity_largest` | largest fragment ≥ **80%** of heavy atoms |
| sane valence/charge | RDKit sanitisation | passes |

Invalid, disconnected and empty outputs are **rejected**, never backfilled (spec §3).

### C2 — required warhead retained

Reuses `m_acryl_largest` in preference to `m_acryl_strict`.

| predicate | source | threshold |
|---|---|---|
| programme warhead present | programme-specific SMARTS | ≥ 1 match |
| warhead on the **largest** fragment | `m_acryl_largest` | boolean |

The anywhere-in-SMILES form (`m_acryl_strict`) is **not** used: a warhead on a stray fragment is
not a retained warhead. This follows the standing project rule to report
`acryl_largest_frag_pct` and never an anywhere-SMARTS match.

### C3 — appropriate warhead geometry

**Requires a pose. Without one the candidate is `unscored`, never a failure.**

| predicate | source | threshold |
|---|---|---|
| electrophilic carbon identified | `_warhead_cb_pos` | non-null |
| attack distance | `m_d_SG_in_range` | d(Cβ, SG) ∈ **[1.7, 3.0] Å** |
| body atom is carbon | `m_body_atom_C` | atom on amide-N, not C=O, is C |
| body atom not over-substituted | `m_body_atom_validity` | as implemented |

### C4 — productive placement

**This is the stage the decision turns on.** Two Bürgi–Dunitz implementations exist and they are
not interchangeable:

- `m_burgi_dunitz_angle` measures the angle **at SG**, between (SG→Cβ) and (SG→Cα_cys). Its own
  docstring records that it *"will pass by construction whenever CB sits at 1.85 Å along the
  (SG->CB) attack vector defined in the anchor JSON"* and that it **did not catch the
  BD-collinear bug** in the pre-fix Lingo3DMol pipeline. **This metric awards productive geometry
  for an imposed bond. It is excluded from C4.**
- `m_burgi_dunitz_angle_at_atom0` measures the angle **at the electrophilic Cβ**, between
  (Cβ→SG) and (Cβ→Cα_vinyl). Its docstring records this as *"the chemistry-standard convention
  and … the metric that exposed the collinear rotation bug"*. **C4 uses this one.**

| predicate | source | threshold |
|---|---|---|
| Bürgi–Dunitz approach angle | `m_burgi_dunitz_angle_at_atom0` | \|θ − **107°**\| ≤ **30°** |
| attack distance (carried from C3) | `m_d_SG_in_range` | [1.7, 3.0] Å |
| pose accepted at the right site | existing site/chain checks | boolean |

Per the decision, C4 is scored **only on the pre-reaction track**. Where a bond was imposed, the
covalent edge is excluded and post-reaction plausibility is assessed separately.

---

## Reported separately, never inside the cascade

`QED` (continuous, plus the legacy ≥ 0.4 flag), `MW` (continuous, plus the legacy [320, 480]
flag), heavy-atom count difference from parent, and SA. Diagnostics only — never a success
criterion, never a ranking key (spec §3).

## Pose coverage, mandatory alongside C3/C4

| figure | meaning |
|---|---|
| `n_valid` | candidates passing C1 |
| `n_pose_attempted` / `n_pose_accepted` | pose coverage |
| `C3_conditional` / `C4_conditional` | pass rate among posed candidates |
| `C3_unconditional` / `C4_unconditional` | pass rate over all C1-valid candidates, unscored counted as not-passed |
| `n_unscored_no_pose` | explicit, never folded into either rate |

Unscored molecules are **never counted as failures** in the conditional rate and **never counted
as successes** in the unconditional rate. Full-budget C4 counts are not claimed when only a
subset was posed (spec §5).

---

## OPEN questions for your review, before freezing

1. **The ±30° Bürgi–Dunitz tolerance is wide.** It admits 77°–137°. The ideal is ~107° and
   crystallographic acrylamide adducts cluster far more tightly. Keeping ±30° preserves continuity
   with the legacy metric; tightening (±15°?) makes C4 a real geometric test. **Which do you
   want — continuity, or a stricter primary with ±30° reported alongside?**
2. **d(Cβ,SG) ∈ [1.7, 3.0] Å spans bonded and non-bonded.** A formed C–S bond is ~1.8 Å; 3.0 Å is
   a contact, not a bond. On the pre-reaction track an approach distance is the right thing to
   measure, but this range cannot distinguish "poised to react" from "already bonded". Given the
   standing rule never to call a complex covalent on distance alone, **should C3 use a narrower
   pre-reaction window (e.g. [2.5, 4.0] Å) and leave [1.7, 2.1] Å to the post-reaction track?**
3. **`body_atom_C` and `body_atom_validity` are acrylamide-specific** (they inspect the amide-N
   substituent). For non-acrylamide warheads — nitrile, boronic acid, the 184 nitriles and 29
   boronic acids in the cofold queue — these predicates have no meaning. **Confirm C3 should
   drop them for non-acrylamide programmes rather than return `None` and skip.**
4. **Programme-specific warhead SMARTS are not yet frozen per programme.** Section 5 requires one
   reviewed card per programme. Those cards do not exist yet.

---

## STATUS: IMPLEMENTED 2026-12-23 — `src/covalentformer_eval/scoring/cascade.py`

Approved 2026-12-23 with six decisions. All six are implemented and under test
(`tests/covalentformer_eval/test_cascade.py`, 27 cases). The four OPEN questions above are now
resolved as follows.

### Decision 1 — electrophile-centered attack angle
`c4_productive_placement` measures the angle **at the electrophilic Cβ**, between
(C_elec → SG) and (C_elec → C_alpha). The SG-centered `m_burgi_dunitz_angle` is **excluded**: its
own docstring records that it passes by construction whenever Cβ sits at 1.85 Å along the
(SG→CB) attack vector, and it did not catch the collinear rotation bug.

±30° is retained as the **primary** tolerance, provisionally. Every result also carries
`bd_within_15deg`, `bd_within_20deg`, `bd_within_30deg` and the continuous
`bd_angle_at_electrophile_deg` / `bd_deviation_deg`, so the sensitivity is reported rather than
assumed. **Thresholds are NOT frozen**: validation against reference complexes is still owed, and
the measured distributions go to review before any freeze.

### Decision 2 — pre-reaction geometry separated from bonded-adduct geometry
1.7–3.0 Å is **no longer used as a universal criterion**. `classify_bond_regime` splits:

| regime | criterion | scored on |
|---|---|---|
| `bonded` | bond declared in the complex, or d ≤ 2.10 Å | C–S bond length 1.70–1.95 Å |
| `prereaction` | 2.50 ≤ d ≤ 4.50 Å | approach distance, then C4 angle |
| `ambiguous` | the 2.10–2.50 Å gap | **fails** C3 — neither a bond nor a plausible approach |

A bonded adduct is **never scored at C4**: the stage returns `unscored` with `imposed_bond = 1.0`
and the measured angle retained for inspection. This is the direct implementation of "never reward
a geometry imposed during complex construction", and it is the one behaviour with two dedicated
regression tests — one where the complex declares the bond and one where it does not.

### Decision 3 — warhead-specific predicates
Acrylamide only. `ProgramCard.supported` is false for any other warhead, and C2/C3/C4 then return
`unscored` with the reason recorded — **not fail**. This resolves the `body_atom_C` /
`body_atom_validity` problem: those predicates were acrylamide-specific and meaningless for the 184
nitriles and 29 boronic acids, which are now explicitly out of scope with coverage reported.
No warhead-methodology project is being started.

### Decision 4 — program cards
`PROGRAM_CARDS` ships `ZAP70` (anchor CYS346 — anything labelled Cys560 predates the May-2026 fix)
and `historical_covalent`. The latter's note records that 15 of 18 historical programme inputs had
no electrophile in the extracted input, so they are **unscored at C2, not failed**.

### Decision 5 — legacy CHRs preserved, QED/MW independent
Neither legacy implementation in `experiments/eval_lingo3dmol_plans.py` is touched. QED and MW are
**not cascade criteria** and appear nowhere in `cascade.py`; they are reported separately.

### Decision 6 — regression tests
`test_angle_by_construction_imposed_bond_is_unscored_not_passed` builds the exact pathological
geometry (Cβ at 1.85 Å from SG with a textbook-perfect 107° angle) and asserts the cascade does
**not** award it. `test_c4_fails_a_collinear_approach` covers the rotation case the legacy metric
missed.

### Reporting rule
`summarise` reports conditional rates (over scored candidates), unconditional rates (over all
C1-valid candidates) and explicit `n_unscored_*` counts, plus `pose_coverage`. An unscored
candidate is never a failure in one and never a success in the other, so a low C4 cannot hide
behind attrition.

### Still owed before freezing
1. Threshold validation against reference covalent complexes, with measured distributions brought
   to review.
2. Confirmation that 2.50 Å is the right lower bound for the pre-reaction window; the 2.10–2.50 Å
   ambiguous band is currently a hard fail and may be too punitive.

---

# THRESHOLD VALIDATION AGAINST REFERENCE COMPLEXES — 2026-12-23

Per the decision *"validate atom definitions and thresholds against reference complexes before
freezing"*. Reference set: `data/covbinder_inpdb/PDB`, **593 experimentally-determined covalent
complexes**. Script: `validate_c3_c4.py`.

## A parser bug, recorded because the first result was published internally and withdrawn

The first run reported a 0.06 Å minimum S–C distance and a 1.09 Å median, against a real C–S bond
of ~1.8 Å. NMR entries hold 20+ `MODEL` records with identical atom names, so distances were
measured **between models** — the same atom in two models sits ~0 Å from itself. Alternate
conformations (`altloc`) double-counted the same way.

Fixed to first model and primary altloc only, with a `MIN_BOND_A = 1.50` physical floor so the bug
cannot recur silently. **The corrected median is 1.80 Å, the textbook C–S single-bond length — a
parser that recovers a known constant unprompted is working.** First result withdrawn.

## An acrylamide SMARTS cannot match an acrylamide adduct

The repo's validated warhead pattern `[CH2]=[CH]-C(=O)-[N;!H2]` returns **zero** on
crystallographic evidence, because the Michael addition consumed the C=C. Searching for the warhead
in the adduct would return 0 hits and read as "no acrylamide structures available".

The correct positive definition for post-reaction evidence is the **product** motif — a thioether
propanamide, `S–CH₂–CH₂–C(=O)–N` — matched by graph walk from the bonded sulfur.

## C3 — bonded C–S window: the LOWER bound is wrong, not the upper

| Sample | n | median | current `[1.70,1.95]` | `[1.60,1.95]` |
|---|---:|---:|---:|---:|
| general covalent | 456 | 1.80 Å | 84.0% | 97.1% |
| cofactors excluded | 359 | 1.80 Å | 85.5% | 97.5% |
| **acrylamide adduct** | 96 | 1.82 Å | 82.3% | 94.8% |

On the cofactor-excluded sample the misses split **47 below 1.70 Å (13.1%) against 5 above 1.95 Å
(1.4%)** — the lower bound rejects real chemistry **nine times** more often than the upper.

An earlier recommendation to widen the *upper* bound toward 2.35 Å was **withdrawn**: that tail came
entirely from heme thioethers and nucleotide linkages, not warhead chemistry. Excluding cofactors
drops p99 from 2.35 Å to 1.98 Å while the median holds at 1.80 Å — it removed a tail, not a
population.

**Recommendation: widen the lower bound to 1.60 Å, leave the upper at 1.95 Å. NOT APPLIED** — the
threshold is the user's to set.

## C3/C4 — Bürgi–Dunitz angle: VALIDATED, ±30° justified by measurement

| Sample | n | median | ±15° | ±20° | ±30° |
|---|---:|---:|---:|---:|---:|
| general covalent | 416 | 110° | 83.9% | 90.9% | 95.7% |
| cofactors excluded | 349 | 111° | 81.7% | 89.1% | 94.6% |
| acrylamide adduct | 96 | 114° | 79.2% | 88.5% | **95.8%** |

The measured median sits within 3–7° of the 107° target on every sample. **±30° is retained on
evidence, not convention**; ±15° would reject ~20% of real covalent adducts.

## C4 — pre-reaction approach: STILL PROVISIONAL, deliberately

A crystal structure is a **post-reaction adduct**. It bounds bonded geometry and says nothing about
the pre-reaction approach window, which describes a state crystallography does not capture. Any C4
number derived from this set would be circular. `PREREACTION_APPROACH_A = (2.50, 4.50)` remains
**unvalidated**, and is reported as such rather than quietly blessed by an adjacent result.

## Sample limitation

96 acrylamide-adduct matches across 43 structures is modest, and the graph walk identifies the
propanamide **product** — a vinyl ketone forming the same product would also match. It is a
positive chemical definition, which cofactor exclusion was not, but it is not proof of the parent
warhead.
