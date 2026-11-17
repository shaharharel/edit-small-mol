# Defects found after the freeze, while labelling was live

Written 2026-10-27. Every item here was found by a labeller or the chair on `batch_0001` and then
measured against the whole 3,135-page pool. **Nothing in this file has been fixed on the pages** —
the pool is frozen and 36 agents are reading it. Each item says what it costs and what fixing it
costs.

## 1. Target accession is wrong on the 14-3-3 glue family — 288 pages (9.2%)

Found by `chair-0001`, after labeller B noticed `GI00111` and `GI00116` carry a **byte-identical**
contact table under **different accessions** without being able to say which was right.

The pocket is `CYS38 / ARG41 / ASN42 / GLU115 / PHE119 / LYS122 / PRO167 / ILE168`. That is
**14-3-3σ, P31947**. Chain-B `VAL595` is oestrogen receptor α's C-terminal residue, so `P03372` is
the accession of the *client peptide*, not of the protein whose pocket was measured.

Measured corpus-wide — pages carrying ≥6 of the 8 signature residues:

| accession on the page | pages |
|---|---|
| **P03372 (wrong — the client peptide)** | **288** |
| P31947 (right) | 126 |
| P04049, P04637 (unrelated, signature coincidence) | 5 |

**Cost on the page: near zero.** Labellers cite residues, not accessions, and the residue numbering
is the protein's own. No label written against these pages is wrong because of this.

**Cost downstream: not zero, and this is the part that matters.** The same protein appears in the
corpus under two accessions, so *any* grouping by target is wrong for this family — including:

* **the benchmark-leak guard.** 547 pairs were dropped on target / PDB entry / input SMILES. The
  target guard matches on accession. A 14-3-3σ pair recorded as `P03372` and one recorded as
  `P31947` do not match each other, so a contaminated target cannot have taken all of its pairs.
  The drop list records only `{"why": ["target"]}` and not which accession fired, so it cannot be
  checked from the drop list. **RESOLVED NEGATIVE — measured a different way, see below.**

### The leak question, settled

The drop list was the wrong place to look. The question is answerable directly from the val split
and the shipped pages, and the answer is that **the aliasing did not defeat the guard**:

| check | result | positive control |
|---|---|---|
| pages whose `target` is one of the 73 `val_targets` | **0** | relabel one pair to a real val accession → reports 1, **FIRES** |
| byte-identical atom tables spanning >1 accession | 21 groups | — |
| …of those groups, any touching a val target | **0** | force a table collision including a val accession → reports 1, **FIRES** |

Neither `P03372` nor `P31947` is in `val_targets` at all, so for the 14-3-3σ family the target guard
never fired under either accession and splitting the family across two could not let anything
through. The 21 aliasing groups are 19× `P03372`/`P31947`, plus `P18124`/`Q9EY50` and one
`A0A4D6GPC4`/`not resolved`. None is a val target.

Both controls were run in the same pass as the checks they validate, because a check that reports
zero without demonstrating it can report non-zero is not a result — the failure mode this round has
hit three times. Controls: `scratchpad/ctrl_alias.py`; checks: `scratchpad/scan_alias.py`.

So item 1 is a **metadata correctness bug, not a contamination bug.** It still needs the re-map —
any per-target split, grouping or metric over the 14-3-3 family is wrong until it lands — but no
pair needs to leave the corpus and no label is affected.
* any per-target split, any per-target metric, any claim that a target is held out.

**Fix**: re-map in the manifest and in both builders, not on the page. It is a metadata correction,
so it does not move a serial and does not need a re-cut.

## 2. Insertion codes are stripped from residue labels — 173 pages (5.5%)

Found by `chair-0001` on `GI00017` (thrombin). Chymotrypsin numbering uses insertion codes — 60,
60A, 60B, 60C, 60D — and the renderer drops the letter, so one page prints **five physically
distinct residues as TYR60, TRP60, LYS60, PRO60 and LEU60** on a single chain, with no `(X)` flag
to suggest they are anything other than five separate numbers.

| | pages |
|---|---|
| ≥2 distinct residue *names* sharing one residue number | **173** |
| ≥3 names on one number (the severe form) | 15 |

The 15 severe pages are all the same thrombin 60-loop: `GI00017, GI00226, GI00880, GI00940,
GI01200, GI01299, …`

**Cost: bounded but real.** A citation stays unambiguous as long as the labeller writes
`RESNAME+NUMBER`, because the names differ — `TYR60` and `TRP60` are still distinguishable. The
dangerous case is two residues with the **same** name and number differing only by insertion code;
the collision scan above cannot see those, because they render as the same string. That case is
undetectable from the pages and needs the source cif.

**Fix**: `evidence_v4`'s residue label must carry the insertion code. This changes page text, so it
needs a re-render — deferred to the next full render with the section 6/7 convergence.

## 3. `QUALITY_FLAGS.json` tests the input molecule only

My own gate. It flags nucleotide/cofactor-like **inputs**, so it misses pairs where the *analogue*
is the problem, and it false-positives where the analogue is a designed mimic.

* missed: `GI00055`, `GI00076` — phosphate-free nucleosides, both correctly rejected by the chair
  without the flag's help
* false positive: `GI00030` — B is a designed nicotinamide mimic, a legitimate medicinal-chemistry
  analogue. Kept.

**Fix**: run the flag over both molecules and record which side fired. Cheap; no re-render.

## 4. The contract moved mid-batch, and it cost exactly two rows

`briefs/REVIEWER.md` went v6→v10 at 04:49. `batch_0001_labB` was written at 04:45 and `labA` at
04:52 — so **one labeller worked the whole batch on a superseded contract**. The header's
"finish on the contract you read" rule worked as designed and the chair recovered both affected
rows: `GI00044` N15→LYS68.NZ 2.91 Å (the pair's strongest row) and `GI00069` O29→SER97.O 3.36 Å.

Two rows is a cheap outcome for a mid-flight contract change, and it is cheap *because* the hash is
in the header. It is not an argument that the next change will be as cheap. **No contract edits
while labellers are live** unless a rule is unsatisfiable, which is what forced this one.

## 5. `spent` vs `at_edit_site` still overlap on `MOVED` atoms

v10 fixed `fate` against all four `site_of_change` roles but did not disambiguate these two for a
`MOVED` atom, where both are arguable. The chair resolved 19 citations to `spent` by fiat. Needs a
rule, not a convention.

## 6. `retained` is one batch away from the rule-1e threshold

**48.8% of `batch_0001`'s 332 citations are `fate: retained`** — the fate the brief itself calls
"the weakest thing you can write" and "the path of least resistance". The chair judged it justified
on 9 of the 13 all-retained pairs (unmodelled atoms, or every changed atom carrying a barred tag),
so this is not yet gaming. But the brief says a batch that is mostly `retained` gets sent back, and
this one is at the line. **Watch per batch; if wave 2 comes in above ~55%, the rule needs teeth.**

## 7. Two instances of the covalent-extraction bug, not one

* `GI00074` — cathepsin L peptide aldehyde modelled as its CYS25 hemithioacetal, extracted back as
  a primary alcohol. The 1.76 Å C–S is a **measured fact about A** and survives as a rule-1c
  consequence (C22 exists in A, `MOVED`); what dies is any clause calling it a warhead. Neither
  labeller wrote one.
* `GI00104` — CAV omitted as a CYS218 clash. Also the REJECT in item 8.

This is the known `covalent_adduct_extraction_bug`, now with a second confirmed instance.

## 8. One mis-typed chalcogen bond

`GI00058` prints "probable covalent bond to GLN115.OE1 [2.41 vs 1.60]". It is a thiourea S to amide
O chalcogen bond, not a covalent bond. The typing threshold does not know about S···O.

## The thing that went right, and why

**Rule-breaking was near zero on `batch_0001` — ADOPT 80/120 against a brief that told the chair to
expect to rewrite most of the batch.** The previous shape change produced 92% forbidden-distance
citations and 24% off-table residues. The difference is that this round **removed compound B's
crystal data from the packet instead of forbidding labellers to cite it.** A rule you can't break
beats a rule you're told not to break. That is the transferable result of this round.

## TODO, in priority order

1. **Re-map the 288 P03372 → P31947 in the manifest**, then re-run the target leak guard and report
   whether any 14-3-3σ pair survived because it was filed under the other accession. This is the
   only item that can change what is in the corpus.
2. Run `QUALITY_FLAGS` over both molecules.
3. Insertion codes into `evidence_v4`'s residue label — next full render.
4. A rule for `spent` vs `at_edit_site` on `MOVED`.
5. S···O chalcogen typing.

## 9. An edit that destroys a charge-pair interaction has no legal `fate`

Found by `lab-0010-B`, independently on two pairs of one batch — `GI01089` (carboxylate → primary
amide; the O carries a 2.77 Å SALT BRIDGE to LYS68.NZ) and `GI01158` (tertiary amine → amide; N31
carries 3.53 Å to ASP678.OD1).

The mechanics: neither charged atom is listed in `site_of_change`, so `retained` is false — but v10
widened `spent` only to atoms that *are* listed. The loss is the most important thing about both
edits and the enum has no value for it. Rule 1c licenses the *prose* (the atom exists in A and has
the row), so both labels state the loss in words and anchor the structured citation on a `CHANGED`
atom elsewhere, with the gap recorded in `notes`. The label is fine; the audit field lies.

Scale, measured:

| | pages |
|---|---|
| carrying ≥1 `SALT BRIDGE` row | 625 |
| …where **every** salt-bridge atom is absent from `site_of_change` | **556 (17.7%)** |

556 is the **upper bound on the class, not its incidence** — on most of those pages the charged
group is untouched, which makes `retained` both legal and correct. The gap bites only where the edit
neutralises or acylates the charge, which cannot be detected without diffing the two SMILES. Two
hits in 120 pairs puts the real rate near ~1.7%, i.e. of order 50 pairs corpus-wide.

**This is the third `fate` vocabulary gap this round** (`gained` uncheckable → removed; rule 1e
unsatisfiable on growth → `at_growth_point`; then unsatisfiable for `SUBSTITUTION BOUNDARY`/`MOVED`
→ `at_edit_site`). The pattern is that `fate` is defined over `site_of_change` membership while the
chemistry it describes is defined over what the edit *does*. A fourth patch is not the fix.

## 10. `site_of_change` omits the atom that actually moves

`GI01175`: the fluorine migrates ortho→meta, and **the fluorine is not listed** — only ring carbons
C4/C5 are marked `MOVED`. Its 3.02 Å row to MET221.CE therefore carries no legal fate and went
uncited, although that migration is the entire edit. The label anchors on C4's `at_edit_site` row
instead.

Same root as the `GI00093` zinc mis-mapping the chair confirmed: `conserved_map` decides membership,
and when it mis-assigns, the audit fields and the chemistry disagree with no symptom. `MOVED` at
5.4% crystal / 6.6% literature across two independently built streams remains the only regression
baseline this module has.

## 11. The packet bars the business end of the ligand on four pairs

`GI01122`, `GI01187`, `GI01188` — the catalytic metal, plainly what each ligand is built around, is
the one row the caveats forbid building on (`[SUSPECT MN202 x2]`, `[SHORT 2.03/2.05 uncertain]`,
`RESIDUE IDENTITY UNVERIFIED -- MG402`). And `GI01195` (P00918, carbonic anhydrase): the primary
sulfonamide head sits entirely inside `NOTHING WITHIN 4.0 Å` with **no metal in the table or the
envelope**, so that ligand does not appear to be modelled in the canonical zinc site at all.

No reasoning leans on the metal in any of the four, which is the brief working as intended. But a
corpus that systematically bars the pharmacophore on metalloenzyme pairs will teach the model to
write around the metal, and that is a bias worth measuring rather than discovering later.

## 12. `QUALITY_FLAGS.json` under-flags and over-flags, now with counts

`lab-0010-B` found **nine** non-medicinal-chemistry pairs in one batch, several absent from the
flags file: an RNA modification mark (`GI01084`), halomethylene dNTP sets differing only in
nucleobase where the correct base is set by a templating strand not in the packet (`GI01098`,
`GI01184`, `GI01188`), O-methyltransferase biosynthetic intermediates with SAH bound 3.26 Å from the
edited oxygen (`GI01117`), a nucleotidyl-transfer catalytic species (`GI01119`), a
phosphoroselenoate (`GI01187`). Plus `GI01126` as structurally broken: tanimoto 0.122, B carries a
conjugated triene with no counterpart in A's saturated butyl chain.

It also argued **against** two of my flags and I accept both: `GI01156` (cyclic dinucleotide →
bis-phosphorothioate, nuclease resistance) and `GI01193` (26-atom delta, but one decision — a
bis-amidate phosphonate prodrug). The heavy-atom guard measures size, not whether the change is one
decision.

## 13. 58 pairs where the "edit" may be the covalent reaction itself

Found by `lab-0003-A` on `GI00321` (EGFR, P00533): compound A is modelled as a **propanamide whose
terminal carbon is covalently bonded to CYS797.SG at 1.77 Å** — which is precisely the Michael
adduct of compound B, an acrylamide. B must therefore exist *before* A's crystal whatever the
deposition dates say. The two may be the same compound, before and after reaction.

This matters more than a single bad pair, because **direction is this round's central premise.**
Deposition order is the evidence for 1,762 crystal pairs; where the pair is adduct-vs-warhead, that
evidence is not just weak but inverted, and a labeller told "direction is evidence, not a coin flip"
will write an intent sentence in the wrong direction with full confidence.

Measured corpus-wide:

| | pages |
|---|---|
| carrying a `COVALENT BOND` row in A's table | 518 |
| …where B carries an unreacted warhead (acrylamide / chloroacetamide) that **A lacks** | **58** |

58 is 1.9% of the pool and 3.3% of the crystal half. The test is a SMILES-pattern heuristic over four
warhead motifs, so treat it as a floor, not a count. `lab-0003-A` set `direction_conflict: true` and
left the stated order in place, which is what the brief asks for.

**Recommended**: the chair treats `direction_conflict` on a covalent pair as a strong REJECT
candidate, and the next round's direction recovery excludes adduct/warhead pairs from
deposition-order inference entirely rather than disclosing them as weak.

## 14. `site_of_change` understates the edit — now 8 named pairs across 3 batches

`GI00243, GI00246, GI00256, GI00269, GI00330` (`lab-0003-A`), `GI03124` (`lab-0027-A`),
`GI01922, GI01956` (`lab-0017-A`), plus `GI01175` (item 10) and `GI00093` (the chair's zinc
mis-mapping). On several, **no `TWO TRANSFORMATIONS` flag fires** although the two SMILES differ in
more than one place, so the packet would let a labeller describe one edit on a two-edit pair.

Related: `GI00287` creates a new stereocentre with **no `STEREO` flag printed**. `GI00330` and
`GI00295` have whole halves of the molecule `NOT MODELLED` (4 ester atoms; 19 atoms of a second
nucleoside), so a clause about that half rests on the SMILES alone.

Three independent labellers reached this from three different batches. `conserved_map` is the common
root of items 9, 10, 13 and 14, and it is the module with no ground truth and one named regression
baseline (`MOVED` at 5.4% crystal / 6.6% literature).

## 15. A recurring analogue-SMILES corruption signature — 24 pairs, 14 strong

Four labellers independently flagged the same shape of pair without seeing each other: compound B
carries a **new macrocycle containing a non-aromatic `C=C-C=C-C=C` chain and/or a ring `N=N`**, at
low Tanimoto, with no counterpart anywhere in A. `lab-0010-B` called it a "ring-closure/valence
artifact"; `lab-0005-B` a "kekulisation/ring-closure failure"; the chair's RDKit analysis of
`GI00104` found a bridged pentacycle with 7-, 7-, 9- and 11-membered rings and two ring `N=N`
against A's acrylamide, Tanimoto 0.298, **no ring of A surviving**.

Measured over all 3,135 analogue SMILES with RDKit:

| signature | pairs |
|---|---|
| non-aromatic triene inside a ring | 17 |
| azo / triazene inside a ring | 17 |
| new macrocycle ≥12 atoms with no macrocycle in A | 4 |
| analogue unparseable | 0 |
| **≥1 signature** | **24 (0.77%)** |
| **≥2 signatures — the strong candidates** | **14** |

The 14: `GI00104, GI00373, GI00406, GI00430, GI00485, GI00511, GI00803, GI00810, GI01126, GI01904,
GI02353, GI02694, GI02712, GI02986`.

This is a **floor, not a count** — `GI00418` (an 8-membered all-carbon ring with alternating double
bonds bearing a hydroxyl) is plainly the same artifact and falls below the triene/azo threshold, and
`GI00579` was flagged on rings 2→5 at Tanimoto 0.13. A tighter test would add a Tanimoto gate and a
ring-count delta.

**Good news in the size**: 24 pairs is 0.77%, so this is a drop list, not a rebuild. Every pair a
labeller flagged on sight is in it. **Recommended**: drop the 14 strong candidates outright, send the
other 10 plus `GI00418`/`GI00579` to the chair, and fix the generator before the next round —
RDKit parses all of these, so `MolFromSmiles` is not a sufficient gate on a generated analogue.

### 15b. The corruption is localised to TWO targets

A tighter detector — Tanimoto < 0.40 **and** ≥2 new rings **and** aromatic rings *lost* — returns
**18 pairs, and every single one is on one of two targets**:

| target | pairs | Tanimoto range | signature |
|---|---|---|---|
| **O14733** (MAP2K7) | 10 | 0.286–0.364 | 3→5 rings, one aromatic ring lost |
| **P9WQD9** (M. tuberculosis) | 8 | 0.117–0.143 | 2→4/5 rings, one aromatic ring lost |

`O14733`: GI00104, GI00373, GI00406, GI00430, GI00485, GI00511, GI00803, GI02694, GI02712, GI02986
`P9WQD9`: GI00433, GI00579, GI00822, GI01067, GI01126, GI01709, GI02075, GI02744

The uniformity is the finding. Ten pairs on one target with **identical** ring deltas and Tanimoto
inside 0.02 of each other are not ten independent chemistry failures — they are one generator
failure applied ten times to the same input scaffold. `lab-0004-A` independently noticed the
clustering ("four on one target") before this scan ran.

That also means a per-target drop is the right surgery and costs 18 pairs, not a rebuild. Union with
the signature scan in item 15 gives the full candidate list; `GI00418` (P9WPP7, a fused
eight-membered carbocycle with an enol hydroxyl) is a third target and sits below both thresholds,
so the union is still a floor.

## 17. Direction — the round's own premise — is weak on a quarter of the corpus

Found by `chair-0012`, which noticed that `GI01375`/`GI01434` are the **same two compounds mined
twice in opposite directions**: one with `direction_basis: explicit`, the other from a 6-day
deposition gap after re-orientation. It kept the explicit one and rejected the other, on the ground
that source order beats within-batch deposition order — and observed that the twin is only visible
because this pair happened to be mined twice. Measured corpus-wide:

| | pages | share |
|---|---|---|
| `direction_basis: explicit` (the paper's own order) | 1,361 | 43.4% |
| `direction_basis: deposition_date` | 1,762 | 56.2% |
| …with a deposition gap of ≤7 days | **872** | **27.8%** |
| …**and** RE-ORIENTED as well — the weakest tier | **412** | **13.1%** |
| RE-ORIENTED (any basis) | 855 | 27.3% |

**412 pages carry an intent sentence whose direction rests on an arbitrary few-day gap in a packet
that was already rebuilt in the other orientation.** This round's framing tells the labeller
"direction is evidence, not a coin flip" — which is right for the 1,361 explicit pairs and for a
wide deposition gap, and overstated for these 412. They are disclosed on the page, so no labeller
was misled, but the corpus cannot distinguish a confident aim written on strong direction from one
written on weak direction unless the manifest's `direction.days_between` band is carried into
training.

**Recommended**: ship `direction_basis` and the gap band as a per-row column, and weight or hold out
the 412 rather than discovering after training that a slice of the corpus is direction noise. Item
13's 58 inverted covalent pairs are the subset where the direction is not merely weak but wrong.

## 18. Two more typing and schema faults

* **`GI01408`: the covalency typing fired twice on a singly-reactive ligand.** Two `COVALENT BOND`
  rows at 1.43 Å (C01→LYS122.NZ, C12→ASN42.ND2) on an input with exactly **one** carbonyl carbon
  (`COc1cc(-n2ccnc2-c2ccccc2)ccc1C=O`). One row is a mis-typed close contact. Both labellers
  reported "doubly linked" as an oddity; neither checked it against the SMILES. Same family as
  item 8's chalcogen mis-typing, and `GI00564` is a third instance.
* **`intent_kind_secondary` is in v10's contract but only one labeller used it** — 41 of A's records
  carry it, 0 of B's 120 do (B put the second aim in free-text `notes`). Any downstream count of
  two-aim edits reads 41 where the real figure is near 80. The field needs to be required or
  removed, not optional.

## 19. The errors that survive every machine check are structural, in unparsed fields

Three in one batch, one per labeller plus one more, each caught only by reading the analogue SMILES:
a fluorine called *meta* that is *para* (`GI01111`), one called "next to the nitrogen that
coordinates the haem" that is meta to it (`GI01344`), "3-pentyl" for hexan-3-yl (`GI01437`), and
2-hydroxy-**4**-methoxyphenyl for the **5**- isomer (`GI01366`).

All four live in `changed_group`, which is free text, unparsed, **and carries claims about compound
B** — the one field where a false structural statement passes every gate. The citation checker
cannot see it because it checks only `contacts_cited` against A's table.

**Recommended**: machine-check `changed_group` against an RDKit diff of the two SMILES, at least for
substituent position and carbon count. Until then it is the corpus's weakest field, and it is the
one a reader trusts most because it reads like a fact.

## 20. Item 5 RESOLVED — `spent` vs `at_edit_site` on a `MOVED` atom

`chair-0027` turned the open question into a rule that is decidable from the two SMILES alone, with
no compound-B geometry — which is what makes it legal under rule 5:

> **`spent`** where compound B's SMILES bonds the atom to a **different neighbour set**: it has left
> the position the contact was measured at.
> **`at_edit_site`** where connectivity is unchanged and only bond order or hydrogen count differs.
> In that case `MOVED` is a bond-order artifact, and `spent` would be a claim about B's geometry.

This **reconciles** batch_0001 rather than overruling it: its 19 by-fiat `spent` citations were
genuine relocations. And it exposes a new `conserved_map` instance — `GI03125`'s `MOVED` annotation
is simply wrong. A's bonds are C1–C2, C2–C1', C2=C3, C3–C4, C4–O; B's are C1=C2, C2–C1', C2–C3,
C3–C4, C4–O. **Identical connectivity**, so neither atom has a different attachment point and
nothing moved. Add to the item 10/14 family.

## 21. `intent_target` is being used in two incompatible senses

`chair-0027` found labellers filling the field with (a) the residue whose contact the edit **spends**
or that the attachment point **already touches**, and (b) the residue the replacement group is built
to **re-engage**. Both are defensible readings of "target", the field cannot record which was meant,
and so the same-rate conflates *"we disagreed about the pocket"* with *"we disagreed about what this
field is for"*.

That, plus the finding that **34 of 74 non-empty targets on batch_0012 name a residue the record
already cites as its own anchor**, means the field is absorbing the consequence half of the sentence
instead of naming an aim. It needs splitting into `aim_target` and `spent_contact`, or dropping —
the prose already carries the information at 96.7–98.3% agreement.

## 22. One labeller cited a brief example that does not exist

On `GI03133` a labeller justified its handling by appealing to "the brief's own GI00050 example".
**There is no such example** in REVIEWER.md v10 (`ef1dc3588630`) or in any brief in this task. The
chemistry was right on its own evidence and the chair adopted it, but a labeller reasoning from a
rule it believes it read is a failure mode no citation checker can see — the same class as item 19,
one level up: fabricated *authority* rather than fabricated structure.

## 23. `OMITTED AS CLASHES` is on the pages and NOT in the brief's caveat legend

Found by `chair-0004`. The block fires on **32 of 3,135 pages (1.0%)** and is **absent from
REVIEWER.md's caveat legend** — yet it is the only thing on the page saying that a named residue's
*other* rows are unreliable.

Consequence, observed: on `GI00401` one labeller's headline anchor (N17→GLU444.OE1, 2.57 Å, `spent`)
sits on exactly the residue the block condemns. It passes every machine check and is still unsafe.
The other labeller honoured the block and anchored elsewhere. Also fires on `GI00406`/`GI00430`
(CAV/CYS218 — the same omission as `GI00104` in item 7).

This is the inverse of every other defect here: not a bad datum, but a **good disclosure the
contract forgot to teach**. The caveat legend was cut from 31 disclosures to 15 for v6; this is one
of the cuts, and it should go back.

## 24. A fourth vocabulary gap: `intent_kind` has no value for "reversible instead of covalent"

`GI00403` and `GI00458` were both filed under `selectivity` with an apologetic note, by **different
labellers in different batches**, and `GI00219`/`GI00227`/`GI00221`/`GI00171` had the same problem
for mechanistic aims (chain termination, non-hydrolysable triphosphate, deleting a mechanism-based
inactivator).

Counting the three `fate` gaps and this, **four enum fields have now proved unsatisfiable on real
pairs.** The pattern is identical each time: the vocabulary was fixed before the chemistry was
surveyed. For the next round the enums should be derived from a sample of the actual corpus, not
drafted and patched.

## 25. The bound on item 14, which matters as much as the instances

`chair-0004` checked three of one labeller's "possible unnamed second site" worries against the two
SMILES — `GI00438`, `GI00452`, `GI00475` — and **all three are genuinely single-site.** Recorded
because it bounds the `conserved_map` omission rate rather than inflating it: labellers' suspicion
of the mapper is now running ahead of its actual error rate, which is its own risk.

## 26. A new class: two co-present molecules from one crystal, which no design decision relates

`chair-0008` accepted a labeller's reading in full and then found the signature generalises. On
`GI00873/0886/0899/0952` (P06746, DNA pol β) compound A is on **chain P — the primer strand** — is a
2',3'-dideoxy chain terminator with a terminal phosphate `NOT MODELLED`, and the decider is the
pocket: A's table carries 7-16 rows against a 5-6 residue envelope, while the genuine dNTP-analogue
pages **at the same target** carry ~29 rows against 17-18 residues with MG402 and the
ASP190/192/256 triad.

**Same protein, different subsite — which no analogue pair can have.** The two molecules are
co-present in one crystal and neither derives from the other by a design decision. This is **not**
the substrate/product class: there, one molecule becomes the other.

Measured corpus-wide — ligand on chain P plus a small nucleoside-monophosphate input:
**13 of 3,135 pages**. `GI00227, GI00643, GI00778, GI00873, GI00886, GI00899, GI00952, GI00992,
GI01037, GI01559, GI01604, GI02295, GI02407`. Eleven are primer-terminus-vs-incoming-dNTP,
`GI00643` is two primer termini differing only in base, and `GI01559`/`GI01604` are the HIV-1 RT
(P04585) version. `QUALITY_FLAGS.json` flags **none** of them while flagging the two legitimate
dNTP pages — item 3 inverted.

## 27. Rule 1c opens a route around rule 9a — available on 118 pages

A residue barred from a *consequence* because its only row is `uncertain` can still be named as an
*aim* from the envelope, and the aim can then be that barred row restated. Taken once, on `GI00842`:
the labeller's `intent_target LYS333` rests on `CL···LYS333.NZ 2.71 Å [CLOSE 2.71/3.3 uncertain]` —
0.59 Å inside the vdW sum. Rewritten to the other labeller's no-target reading.

**Available on 118 of 3,135 pages (3.8%)**: at least one residue appears only in an uncertain row yet
sits inside a ≤6.0 Å envelope band. **Fix**: bar uncertain-only residues from `intent_target`, or
mark them in the envelope.

## 28. The "unusually close" threshold is ~0.5 Å and the band beneath it is unwarned

**105 untagged `polar/apolar packing` and `hydrophobic contact` rows on 94 pages (3.0%)** sit ≥0.40 Å
inside the van der Waals sum, with the worst deficits 0.45-0.50 Å — just under the disclosure
threshold. One row (`O20···LEU110.CD2 2.77 Å`, O···C, vdW 3.22) recurs on six pages: `GI00536,
GI00671, GI00905, GI01466, GI01480, GI01743`. Confirms and quantifies the carbon-oxygen gap
`chair-0002` found: the threshold needs re-deriving against the element-pair vdW sum, not a constant.

## 29. `check_contacts_against_evidence.py` is stale against v10

On `GI00897` both labellers independently marked `O29` as `spent` although `site_of_change` calls it
an `ATTACHMENT POINT`, both citing the "hydroxyl's hydrogen becomes a methyl" case the **v10
changelog explicitly names**. The tool flags it. **The tool is wrong, not the labels** — it does not
implement v10's widened `spent`. It also false-positives on a `SALT BRIDGE` row that rule 2
licenses. Anyone reading its output as authority will reject correct work.

## 30. Correction to item 8 / my own earlier report: `GI00959`/`GI00926` are NOT an inverted pair

I reported these as the same transformation run in opposite directions. `chair-0008` checked the
canonical SMILES: they differ at the indanol carbinol (`CC[C@H]2O` vs `CC[C@@H]2O`) — **epimers, two
different compounds, both deposited 2025-08-13.** The five P12497 pages read as one chronology in
which the alkyl went down and back up on *different aryl tails*: iteration on two independent
vectors, not a contradiction. `direction_conflict: false` is correct on both.

Recorded because the claim crossed into this file from an agent report without being recomputed —
the exact failure mode item 3 of HANDOFF.md names.

## 31. `intent_kind` needs a covalency value — the fifth enum gap

`GI00900` (tethered fumarate warhead) and `GI00943` (propargyl→propyl, abolishing mechanism-based
inactivation) forced coin flips: one labeller chose pocket/metabolism, the other selectivity, and
said in `notes` that none of the five values fits. With items 24 and 9 this is the fifth
demonstrated enum gap.

## 32. The covalent-bond length is being ASSERTED, not measured — 92 pages

`chair-0005` noticed that `GI00564`'s two `COVALENT BOND` rows are both **exactly 1.43 Å — the ideal
C–N length** — so one geometric criterion fired twice rather than two distances being measured. One
of the two is an aromatic imidazole carbon to an asparagine ND2, which is not chemistry.

Measured corpus-wide:

| | pages |
|---|---|
| carrying a `1.43 Å` covalent row | **92** |
| carrying more than one covalent row | 9 |
| …where **every** such row has the identical distance | **7** |
| carrying an `[INDEP …]` suppression row | 559 |

`GI00136, GI00564, GI01408, GI02142, GI02394, GI02602` and one more all print two covalent rows at
1.43/1.43. And the artifact **propagates**: on `GI00564` four further atoms carry
`[INDEP, ASN42 excl]`, so their true nearest neighbours were suppressed because of the false bond.
With 559 pages carrying an `[INDEP …]` row, the suppression mechanism is wide even though the
duplicate-covalent trigger is narrow.

## 33. A third of a batch sits in a shared-molecule cluster

`chair-0006` mapped it: seven groups share an identical `analogue_smiles` ({604,630} {623,651}
{626,665,702} {628,649} {647,714} {659,699,713} {674,719}) plus twelve groups sharing an identical
compound A — **40 of 120 pairs (33%) in a shared-molecule cluster.** Individual labellers caught six
cross-links; nobody had the shape.

Two consequences. **These are not independent labelling events for any agreement statistic.** And a
dedupe on the analogue at training time would silently halve each group.

## 34. `check_label_rules.py` penalises three behaviours the brief MANDATES

- `r2` fires on "hydrogen bond" inside its own **negation** — "typed poor geometry and so not a
  hydrogen bond" — which is exactly what rule 2 requires.
- `r1b` fires on the digits in the IUPAC name `spiro[3.3]heptane`.
- `r4` fires on "contacts nothing within 4.0 Å in this crystal" where the atom IS in the
  `NOTHING WITHIN 4.0 Å` list — the one absence claim rule 4 licenses — because the exemption only
  triggers for a *cited* atom's row, and an atom with no row cannot be cited.

One labeller's notes show it **rewording around the r2 check deliberately.** A checker that trains
labellers away from saying the true thing plainly is worse than no checker. With item 29 (the stale
`spent`) and the dead `_no_distance` metric, three of our four tools mis-score correct work.

## 35. `contacts_cited` has no chain field

On a `MULTI-CHAIN POCKET` page (`GI00683`) two citations both read `ASP366.O` while being rows on
**different chains** at 3.16 and 3.58 Å — indistinguishable in the audit column, different residues
in fact. The schema cannot express the pocket it documents.

## 36. A sixth fate gap: conserved by bookkeeping, destroyed in chemistry

Distinct from items 5, 9 and 10. An atom the mapper keeps, whose **chemical role** the edit
destroys: `GI00664` (`N15`'s LYS68 bond marked `retained` across a 3-N N-linked triazole → 4-N
C-linked tetrazole swap, where no ring nitrogen keeps its position) and `GI00693` (a contact marked
`retained` across a pyrazole N-methylation that fixes the tautomer). Both declined by the chair.

The same labeller had **itself refused this move** on `GI00643` — "a purine N3 and a pyrimidine N3
are not the same position" — which is the clearest statement anyone has made of the common root of
items 5, 9, 10, 13, 14 and this: **`fate` is defined over `site_of_change` membership while the
chemistry is defined over what the edit does.**

## 37. Two measured holes in the item-15 detector, and a new instance

* `GI00579` closes its macrocycle through **N=C, not N=N**, so the azo test cannot see it.
* `GI00614` (P9WQD9, tanimoto 0.132 — inside item 15b's 0.117–0.143 band for that exact target) has
  one aromatic ring lost and an 8-membered ring where A has none, but only **+1** ring, so it falls
  below 15b's "≥2 new rings" gate.

Both are real corruption. The 18 is a floor and the per-target drop remains the right surgery.

## 38. `intent_source` disagreement is a cheap defect detector

`chair-0005`: **all six** `intent_source` splits in its batch landed on pairs that are defective or
direction-suspect (`GI00485, 487, 507, 511, 561, 581`), and the labeller who abstained was right on
five of six. Where two chemists disagree about whether an aim exists at all, the pair is usually the
problem. Worth using as triage before a chair ever reads the batch.

## 39. Rule 6's wording is too narrow, and it cost a flag

Rule 6 lets a labeller set `direction_conflict` when **the pocket** argues against the stated order.
On `GI00561` the stated order makes a hydrolytically labile Schiff base out of a stable amine —
nobody runs that step — and the composition is identical, so "one density modelled two ways" is
live. The two labellers reached **identical chemistry** and split only on the flag, because the
pocket does not argue and the chemistry does. The chair upheld the flag.

**Rule 6 should read "the evidence argues against the stated order", not "the pocket".**

## 40. Compound B's withheld pocket is reconstitutable from the pool itself — 901 pages (28.7%)

Found by `chair-0009` on four pairs, then measured corpus-wide. The analogue of one page is the
**input** of another page, so that other page carries B's own crystal, contact table and envelope:

| | pages |
|---|---|
| pages whose `analogue SMILES` is another page's `input SMILES` (canonical) | **901 (28.7%)** |
| distinct molecules forming the bridge | 379 |

**No labeller saw it** — each reads one page, and the pages are clean. The exposure is at
**training time**: a SMILES join across the pool puts back exactly the B-side geometry that rule 5
and the whole packet design exist to remove, which is the `3.45 Å` failure in a new currency.

This is not an argument against the withholding — the withholding is what made ADOPT 85.6% — but it
means the *corpus* needs the same discipline the *page* got:

* a training-time split must not place a page and its bridge page on opposite sides, or the model
  can see B's pocket for a pair it is being asked to reason about blind;
* the held-out measurement on the 1,373 literature pairs must exclude bridged pairs, or it measures
  recall of a visible structure rather than inference from A alone.

Related: `chair-0006`'s item 33 found 33% of a batch in shared-molecule clusters, and `chair-0009`
found 18 of 102 pairs in such clusters with one five-pair lineage off a single purine. Same root,
and this is the consequence that matters.

## 41. Item 32 sharpened: EVERY LYS covalent bond length in the pool is asserted

`chair-0014` measured the distribution:

| rows | range | distinct values |
|---|---|---|
| **133 LYS covalent rows** | **1.41–1.43 Å** (92 at exactly 1.43) | ~3 |
| 394 non-LYS covalent rows | 1.35–2.07 Å | 32 |

The LYS rows are not measurements, they are the ideal C–N single-bond constant. And for a **lysine
imine** — which is what these pages model — the constant is the **wrong bond order**: an imine C=N
is ~1.28 Å. So the number is both asserted and chemically wrong, on every LYS adduct in the pool.

It stays in `contacts_cited` because the contract requires the table's own figure, but no reasoning
should rest on it, and the typing needs re-deriving before the next round.

## 42. The de-warheading builder bug, bounded to 3 pages

`chair-0014` confirmed the suspected builder bug and then bounded it, which is the more useful half:

| | pages |
|---|---|
| carrying a `COVALENT BOND` row | 518 |
| …omitting the bonded atom from `site_of_change` | 495 |
| …**and the electrophile is destroyed in compound B** | **3** |

`GI01631`, `GI02666`, `GI03077` — all P31947, all the same aldehyde→methyl de-warheading, where A's
aldehyde oxygen is `NOT MODELLED` so the lost electrophile can never appear in a site list. The
other 492 are benign (warhead untouched). **A 3-page surgery, not a corpus-wide defect.**

The same chair ruled these are **not** item 13 inversions: item 13 needs B to carry an unreacted
warhead A lacks, and this is the mirror image — B has no warhead and cannot react, so de-warheading
to a reversible analogue is an ordinary forward step. Direction is weak here, not inverted.

## 43. Item 26 is twice as large as its detector sees

**26 pages have every envelope residue on a chain other than the ligand's, and `MULTI-CHAIN POCKET`
fires on none of them** — a strict superset of item 26's 13 chain-P pages, plus 13 more on chains
T, B, DA and G. Item 26's detector keys on chain P and so misses half the class. The ligand is
sitting against a different chain from the protein the page is about.

## 44. Corrections to this file

* **Item 18 is batch-specific, not a schema failure.** `intent_kind_secondary` was used 39×/40× by
  the two labellers on batch_0014 and 67×/56× on batch_0009. The 41-vs-0 asymmetry was one
  labeller on one batch, not the field being optional in practice.
* **Item 35 is worse than stated.** The envelope prints the same residue number on two chains
  (`TYR268`/`TYR268(C)`, `ARG166`/`ARG166(C)`, `ASP218`/`ASN218`), so the missing chain field breaks
  `intent_target` auditing as well as `contacts_cited`. `chair-0014`'s first pass wrongly condemned
  8 targets on that basis; all 8 were legal.
* **One unfixed labeller slip found by a chair**: `GI01611`, where a 3.84 Å value belongs to C25 in
  a column of six consecutive ALA126.CB contacts. The *other* labeller's two self-corrections on
  that batch both verify. Transposition inside a column of near-identical rows is the error this
  corpus produces most.

## 45. Item 18 corrected AGAIN, and the correction is the finding

On batch_0011 labeller A used `intent_kind_secondary` on **0** of 74 records (second aim in `notes`)
and labeller B on **39**. On batch_0012 it was the **other way round**. On batch_0009, 67 vs 56; on
batch_0013, 46 vs 34; on batch_0014, 39 vs 40.

So the field is not "optional and underused" as item 44 said — **which labeller fills it is
arbitrary.** Any corpus-wide count of two-aim edits is noise, not an undercount. It must be required
or removed; leaving it optional makes a per-pair property into a per-labeller artifact.

## 46. The prose-agreement headline is inflated by shared-molecule clusters

`chair-0011` states it plainly: its batch's 98.6% prose-shares-a-residue figure **is inflated** by
the clusters item 33 measures. Roughly a third of that batch's pairs are same-target or same-input
siblings — one 14-3-3 glue series of five, several same-target sibling groups — and two labels on
two pairs from one series are not two independent observations.

This applies to **every** agreement number in this file and in every chair report: anchor overlap,
`intent_source`, `intent_kind` and the prose figure alike. The honest statement is that agreement was
measured over 1,885 **pairs** but a materially smaller number of independent **series**. Before any
of these numbers reaches a paper, recompute them with one pair sampled per shared-molecule cluster.

## 47. Wrong-atom attribution, caught twice more

The 29% failure class, each passing every machine check because residue and distance are real:

* `GI01232` — one labeller credits the new benzyl's growth point with C02's GLU481 packing. The
  methylamino N is N27 and the atom bonded to it is C28, whose nearest neighbour is ASP377.OD2 — so
  C28 is the N-methyl and C02 belongs to a different growth group.
* `GI00296` (batch_0003) — a labeller cites N4 as the amide NH; the amide N is N2, contactless, and
  N4 is the untouched indole NH.

Both were caught by a chair reading the atom table against the SMILES, which is the only check that
can. Against that, **the distance match caught a real error on `GI01213`** (3.64 Å belongs to C21;
C23's row is 3.41), so the machine check earns its keep on transpositions while being structurally
blind.

## 48. Pair-level `***` flags are printed glued to the boilerplate — 356 pages, sole flag on 303

`chair-0007`. The `***` block is normally set off by blank lines, but on **356 of 3,135 pages (11.4%)**
the first flag is printed on the line immediately after the eight-line "Compound B's crystal data is
NOT in this packet" paragraph, with no blank line, so it reads as the paragraph's last sentence. On
**303 of those (9.7% of the corpus) it is the only flag on the page**, so a reader who skims the
boilerplate sees no flag at all.

Measured cost: one labeller recorded "no MULTI-CHAIN POCKET flag fires" on **4 of this batch's 105
pages** (`GI00746, GI00779, GI00796, GI00801`) where the flag is present — and all 4 are in the
303. On the two pages of the same batch where other flags preceded it with blank lines
(`GI00727, GI00760`) the same labeller read it correctly. **No label is wrong**: the misreading made
it refuse to name corroborated cross-chain residues, i.e. it erred conservative. Fix is one blank
line in the renderer.

## 49. The `[INDEP]`/`[SUSPECT]` exclusion pushes the reported contact PAST the 4.0 Å cutoff, and it still renders as a contact row

`chair-0007`, from a labeller flag repeated on 7 pages of one batch (`GI00770` 5.47/5.20/5.17 Å,
plus `GI00772, GI00785, GI00802, GI00809, GI00811, GI00818`). Measured corpus-wide:

| | |
|---|---|
| rows reading `no contact within 4.0 A (nearest protein atom is … away)` | **305 on 169 pages (5.4%)** |
| …caused by `[INDEP, <RES> excl]` (the covalent-residue suppression of item 32) | 253 |
| …caused by a `[SUSPECT RES]` exclusion | 52 |
| …with no exclusion to explain them | **0** |
| farthest | 6.25 Å (`GI03092` C5→PHE476.CB) |

So this is **item 32's suppression mechanism, one step further on**: when the mechanical nearest
neighbour is excluded, the next-nearest may exceed the table's own 4.0 Å cutoff, and the renderer
prints it as a row — naming a residue (nameable under rule 1) and carrying a decimal (citable under
rule 1b) — instead of demoting the atom to `NOTHING WITHIN 4.0 Å`. The page therefore carries two
renderings of "this atom touches nothing", one of which looks exactly like a measurement. Both
labellers refused all of them, so no label is affected; the next batch may not. **Fix**: demote these
atoms to the `NOTHING WITHIN 4.0 Å` list, or print the row without a residue name.

## 50. Item 28 reconfirmed independently — and one labeller's version of it is WRONG

Recomputed from scratch against element-pair vdW sums: **92 untagged `polar/apolar packing` /
`hydrophobic contact` rows on 81 pages (2.6%) sit ≥0.40 Å inside the sum, worst deficit 0.45 Å**, and
`O20···LEU110.CD2 2.77 Å` recurs exactly as item 28 reports. Item 28 stands; the disclosure threshold
is ~0.46 Å.

**Correction, recorded because it crossed into a chair report once already (item 30's lesson).** A
labeller reported `GI00825` as carrying "several C···C rows far inside the vdW sum without the
`unusually close` suffix — C10 2.44, C8 2.68, C1 2.72, C11 2.77 — yet only O1 is flagged." **All five
rows carry `[CLOSE d/sum uncertain]`**, including the O1 row said to be the only flagged one. The
disclosure is working on that page. The labeller read the compact row tag as absent because
REVIEWER.md documents the same disclosure twice — once as the inline suffix
`-- unusually close (… vs … vdW sum)` and once as the row tag `[CLOSE d/sum uncertain]` — and only the
inline form is described under "Any row may additionally carry". Claim withdrawn; the duplication is
the defect.

## 51. Defect 12's non-medicinal-chemistry class is 5.7% of one batch, and `QUALITY_FLAGS` flags none of it

`chair-0007` rejected 5 of 105 pairs on this ground, none flagged:

* `GI00756`, `GI00773` (P06746) — pure nucleobase swaps (adenine→thymine, adenine→cytosine) on an
  otherwise identical halomethylene dNTP. The base is set by a templating strand absent from the
  packet. `GI00768` is the near-miss and was **kept**: it swaps the base *and* the β,γ-bridging
  CFCl→CBr₂, and the halogen swap is a real decision, so the aim is scoped to that half.
* `GI00778` (P06746) — **item 26's class, and item 26 already names this page.** Ligand on chain P
  (primer strand), a 2′,3′-dideoxy chain terminator with OP3 `NOT MODELLED`, 11 table rows against a
  6-residue ≤4.5 Å envelope, no metal and no Asp triad — against 25–27 rows / 18–19 residues with
  MG402 and ASP190/192/276 on the genuine dNTP pages **at the same target in the same batch**. Same
  protein, different subsite.
* `GI00807` (Q99312) — inosine → inosine 5′-monophosphate: substrate and product, related by
  phosphate transfer, not by a design decision.
* `GI00819` (Q8U093) — 4-chlorotryptophan → tryptophan, i.e. back to the natural amino acid, with
  six backbone atoms `NOT MODELLED`.

On `GI00819` **both** labellers independently recorded `intent_source: none`, and on `GI00756`/
`GI00773` one did — defect 38's triage signal firing on 3 of the 5.

### 43b. Two more single-instance faults from the same batch
* **`changed_group` regiochemistry, item 19's 5th instance.** `GI00752`: one labeller wrote
  "4-O-benzyl", the other "3-O-benzyl". Tracing the galactoside ring from the anomeric carbon —
  C1(OAr), O5, C5(CH₂OH), C4(OH), C3(OBn), C2(OH) — gives **3-O-**. Free text, unparsed, carrying a
  claim about compound B: the one field where a false structural statement passes every gate.
* **An N–H···S typed as a hydrogen bond at 2.62 Å.** `GI00788` S1→LYS34.NZ is typed
  `H-bond, good geometry` at a distance far shorter than any real N–H···S; one labeller cited it as a
  retained anchor, the other refused it and used the O6 row to the same donor at 2.66 Å instead. Same
  family as item 8's S···O chalcogen mis-typing: the typing has no sulfur-acceptor threshold.
* **`intent_kind_secondary` is per-labeller, not per-role.** Item 18 found labeller A using it 41
  times and B zero on one batch; here it is the mirror — **A 0 of 105, B 58 of 105**. The field is
  unusable for any downstream count either way.

## 52. Two corrections, one of them to this file

* **Item 28's `GI00825` instance is WITHDRAWN.** `chair-0007` recomputed it: all five rows on that
  page carry `[CLOSE d/sum uncertain]`, *including* the O1 row a labeller called the only flagged
  one. The labeller read the compact row tag as absent because REVIEWER.md **documents the same
  disclosure twice** and describes only the inline `-- unusually close` form under "Any row may
  additionally carry". **The duplication in the brief is the defect**, not the page. Item 28 itself
  stands on independent recomputation: 92 untagged rows >=0.40 A inside the vdW sum on 81 pages.
  Recorded explicitly because an unrecomputed claim crossed into this file once before (item 30).
* **`intent_kind_secondary`, third measurement, mirror again**: A 0/105, B 58/105 on batch_0007.
  With item 45's five batches the conclusion is firm and the field is unusable for any downstream
  count in either direction.

## 53. A typing family with no sulfur threshold

`GI00788` carries an N-H...S typed **`H-bond, good geometry` at 2.62 A** - shorter than any real
N-H...S contact. One labeller cited it as a retained anchor; the other refused it and used the
2.66 A O6 row to the same donor, which the chair took. Same family as item 8's chalcogen mis-typing
and item 41's LYS constant: `evidence_v4`'s H-bond typing has thresholds for N and O acceptors and
none for S.

## 54. Agreement can be CONSENSUS ON AN ERROR — and it was, at least once

`chair-0017` ran 25 REWRITEs on 84 pairs, and item 19's class is the dominant cause. Crucially, the
errors are **in `reasoning` — the trained field** — not only in the unparsed `changed_group`:

`GI01959` "phenethyl" for benzyl (one carbon) · `GI01988` a ring contraction described as an atom
substitution · `GI01983` "butanamide" for pentanamide · `GI02004` "two carbons" for one ·
`GI01951` "3-(methylsulfonyl)propyl" for the 2-ethyl · `GI01954`, `GI01976` wrong-nitrogen
attributions decidable from the typing string alone.

**And `GI01944`: both labellers converged on the same wrong fusion locant** —
`pyrazolo[3,4-b]pyridine` for `[4,3-c]`. A same-rate statistic scores that as **consensus.**

That is the hardest limitation on every agreement number in this file. Two independent chemists
agreeing is evidence that a reading is *reproducible*, not that it is *true*, and on structural
naming they can be reproducibly wrong. Only a chair reading the SMILES catches it — and only an
RDKit diff catches it at scale. Item 19's proposed check must therefore include **ring count and
ring-size multiset**, and a **donor/acceptor-role check of the cited atom against the prose's noun**,
not just substituent position and carbon count.

## 55. The `STEREO` flag is CIP-based and blind to a parity flip that coincides with a rank swap

`GI01958`: compound B is the **exact enantiomer** of the sugar you get by deleting A's 3'-OH — the
L-nucleotide, not beta-D-ddCTP. The flag prints `C1' R->S, C4' R->R`: it discloses one inversion and
reports the other centre's descriptor as *unchanged* although its geometry flipped, because
deoxygenation swaps the C3'/C5' ranks at C4'. **Both labellers concluded the opposite of the truth
at both centres.** The pair is now REJECTed.

Measured: 100 pages carry an R/S-annotated `STEREO INVERTED` flag, and **9** print the same
descriptor on both sides for a centre they simultaneously call inverted — `GI00147, GI00487,
GI00541, GI00873, GI01213, GI01679, GI01958, GI02180, GI02863`. **A floor**: a page whose only
flipped centre carries a rank swap prints no flag at all and this scan cannot see it.

Consequence worth stating plainly: on such a page, **`retained` citations on the far side of the
molecule stop being safe**, because the molecule is not the one the label describes.

## 56. One carboxyl, two mutually exclusive protonation states — 51 pages

Found by a labeller on `GI01972`: `O` is typed "donor the ligand atom" (a neutral COOH donating to
GLY78.N) while `O1` is typed `SALT BRIDGE ... anionic ligand atom` to HIS333.NE2. **Both cannot be
true of one carboxyl.**

| | pages |
|---|---|
| carrying both typings on ligand oxygens | 182 |
| …where RDKit says the molecule has exactly **one** carboxylic acid and no other O-H | **51** |

On those 51 the two oxygens *must* be the same group, so **rule 2's "obey the typing" is
unsatisfiable** — the labeller must choose which half to disbelieve. The safe choice (call it a
polar contact and cite neither typing) is the one that labeller made.

## 57. Ligand atom names collide between a zero-padded and an unpadded series — 28 pages, 17 severe

On `GI01956` the table carries rows for `C06`/`C07` while `NOT MODELLED` lists `C6`/`C7`: **four
physically different atoms rendered as two near-identical strings.** In the 17 severe cases one
member of a colliding pair has a row while the other is declared absent from the coordinates, so a
labeller can cite a row for an atom it believes unmodelled, or discard a real one.

This is item 2 (stripped residue insertion codes) one level down — **ligand** atoms, not residues —
and like item 23 it is **not in the brief's caveat legend**. Severe: `GI00053, GI00107, GI00195,
GI00329, GI00330, GI01123, GI01139, GI01237, GI01271, GI01378, GI01389, GI01784, GI01956, GI02441,
GI02495, GI02682, GI02720`.

## 58. Item 21 is far worse than first measured, from an independent batch

**37 of one labeller's 52 non-empty `intent_target`s and 38 of the other's 53 — about 71% — name a
residue the same record already cites as its own anchor**, against 46% on batch_0012. Every one of
that chair's slices reported it unprompted.

With the 22.6% exact same-rate against **100%** prose agreement on the same batch: the number this
round was built to produce is measuring the schema, not the chemistry. Split the field into
`aim_target` and `spent_contact`, or drop it.

## 59. Item 15b's per-target drop is the WRONG surgery

`GI01977` is on `P9WQD9` — one of the two accessions item 15b says to drop wholesale — and it is
butyl→hexyl at **Tanimoto 0.902**, rings unchanged, no corruption signature. The corruption on that
target is a tight low-Tanimoto/ring-delta cluster, so dropping by accession costs clean pairs.
**Use the signature scan, not the accession.** Correction to item 15b's recommendation.

## 60. Correction: `GI01973` is not in item 17's weakest tier

I briefed a chair that `GI01973` sits in the 412-page tier. It does not: it has a <=7-day gap but is
**not** RE-ORIENTED, so it is in the 872-page (27.8%) band. The 412-class members of that batch are
`GI01921, GI01930, GI01949, GI01950, GI01956, GI01958, GI01982, GI01986`. Third time a number of
mine reached a brief without being recomputed on the receiving side.

## 61. A cheap direction-inversion detector, orthogonal to both existing ones

`chair-0018` built and measured it: `direction_basis: deposition_date` **and** the edit removes >=7
heavy atoms **and** >=3 `CHANGED` atoms carry a measured non-barred row.

| | pages |
|---|---|
| tripped | **38 (1.2%)** |
| also in item 17's <=7-day tier | 10 |
| also in item 13's 518 covalent pages | 1 |

It found `GI02043` and `GI02117` independently, and **both sit at 15 and 10 days**, so the gap bands
cannot catch them. Nearly disjoint from both existing signals. **Ship it as a third column** beside
`direction_basis` and the gap band.

`GI02043` is the clearest case in the corpus: compound B *is* acetazolamide, the parent carbonic
anhydrase inhibitor. Nobody reaches acetazolamide by stripping a tail that makes seven measured
contacts. `GI02117` is the same shape with a synthetic argument — B's free acid is the **precursor**
of A's amide, so B->A is a coupling and A->B is a de-synthesis.

## 62. Two first-party tools disagree about the same citations — 22 false rejections

`_intent_packets.match_citation` **never reads the `polar partner:` continuation line**, although the
brief licenses citing it. Over all 5,743 delivered labels / 14,286 citations, 25 score non-ok and
**22 are polar-partner lines**, spread across 9 files including 7 chair files, while
`check_contacts_against_evidence.py` accepts them.

The **3 genuinely wrong** citations in the entire corpus:

| pair | cited | true |
|---|---|---|
| `GI00739` | CAR/GLN589.CG 3.64 | 3.51 |
| `GI01213` | C23/THR253.O 3.64 | 3.41 |
| `GI01611` | C29/ALA126.CB 3.84 | 3.42 |

**All three are in raw labeller files, all three were caught by the other tool, none propagated to a
chair file.** That is the gate working — and 3 bad citations in 14,286 is the number to quote, not
any per-tool failure count. With items 29, 34 and 44 this is the **seventh** tool mis-scoring:
`r1` also conflates "named an off-packet residue" with "named no residue at all", so it fails
exactly the labels whose only nameable partner is a cofactor the brief bars from `intent_target`.

## 63. Rule 1 in prose is at 100%, against 24% violation in the previous round

`chair-0018` scanned `reasoning`, `changed_group` and `intent_target` against each packet's own
residue set across all 154 labeller labels of its batch: **0 off-packet residue mentions.** The
previous round ran 24% off-table residues.

This is the cleanest single measurement supporting the round's conclusion: **the envelope was given
to labellers as legitimate naming material and B's crystal was removed, rather than labellers being
forbidden to stray.** Nobody strayed.

## 64. `intent_target` cannot hold a cofactor-directed aim

On `GI02097` and `GI02112` the aim points at `HEM801` — nameable in prose from its own row, barred
from the field by the `*` flag. One labeller left it empty twice; the other substituted a protein
residue once. Distinct from items 21 and 27, and with item 11's 696 cofactor pages it is not rare.

## 65. A new typing fault: an aromatic N-H is treated as an acceptor

`GI02064`: the row types TYR628.OH as donor and the ligand nitrogen as acceptor, but that nitrogen
is the indazole **N1-H**, which has no acceptor lone pair. The H-bond is real and the **direction is
reversed**, and the `INCOMPAT` tag cannot see it because the test treats an aromatic N-H as an
acceptor. One labeller wrote "the NH that accepts". Same family as items 8, 41 and 53 — four
independent faults now in `evidence_v4`'s H-bond typing.

## 66. Two more bounds, which are worth as much as the instances

* **Tanimoto >=0.99 does not mean duplicate.** 3 pages corpus-wide reach it and **all three are
  ring-size edits, none a duplicate** (`GI00993` cyclododecyl→cyclooctyl at 1.000, `GI02091`
  cyclohexyl→cycloheptyl, `GI02638` azepane→piperidine). A dedupe at that threshold has a 3/3
  false-positive rate — the fingerprint is blind to ring size.
* **Item 11's bar is per-RESIDUE, not per-target.** `GI02100` has both Mn `SUSPECT` *and* every
  metal row `CLOSE`/`SHORT`, so the chelation is uncitable entirely; `GI02117` at the **same target**
  has only MN201 suspect and two clean MN202 rows. A per-target measurement of item 11 would miss it.

## 67. Correction: my brief inherited a labeller's error on `GI02065`

I briefed `chair-0018` with labeller B's framing that the geranyl methyl sits on C2. It sits on
**C3** — (2E)-3,7-dimethylocta-2,6-dien-1-yl. Labeller A was right, B wrong, and I propagated B's
version into the brief. Fourth instance of a number or claim of mine reaching a brief without being
recomputed on the receiving side; the chair caught it each time, which is the system working, but
the error is mine each time.

## 68. A SECOND accession family — SOS1 — and this one DOES defeat a benchmark split

`chair-0015` found it; I recomputed it and it is worse than reported.

The SOS1 CDC25 pocket (MET878/ASN879/TYR884/PHE890/LEU901/GLU902/HIS905) is filed two ways:

| filed as | pages | |
|---|---|---|
| **`P01112` (HRAS — the PARTNER protein)** | **80** | wrong |
| `Q07889` (SOS1) | 18 | right |

98 pages, 3.1% of the pool. All 80 match >=5 of the 7 signature residues, **zero look like HRAS**,
and all 80 have their entire atom table on chain B (34) or S (46). The aliasing is **100%**, not a
partial mix — unlike item 1's 14-3-3 case.

**And unlike item 1, this one is not resolved negative.** Checking every `sft_out_*` val split:

```
sft_out_g1g2/split_stats.json        95 val targets -> contains P01112
sft_out_1k_g1_860/split_stats.json   40 val targets -> contains Q07889
```

**Two different splits each hold out ONE of the two accessions**, so under either one the same
protein's pocket sits on **both sides of the split**:

* under `sft_out_g1g2`, the 80 mis-filed pages are held out while the 18 correct pages train;
* under `sft_out_1k_g1_860`, the 18 correct pages are held out while the 80 mis-filed pages train.

A target-held-out claim over SOS1 is false in either direction until the re-map lands. **This is the
one metadata defect found today that changes a benchmark result rather than only a grouping.**
`ACCESSION_FIX_14_3_3.json` must be extended to `P01112 -> Q07889` for the 80 pages, and the leak
guard re-run against every split, not just the canonical 73-target one.

## 69. A field disagreement that is provably UNCHECKABLE

`GI01695`: one labeller calls NAA (GLU121.OE2, 2.92 A) the ring nitrogen and NBB (ASP182.OD2,
3.34 A) the primary amine; the other says the reverse. **The structured citations are identical.**
The CCD atom names are not connectivity-ordered and nothing in the table or `site_of_change` settles
it, so the two readings are a measured 50/50 split on a claim the packet cannot adjudicate.

First case where a disagreement is not merely unchecked but **unresolvable from the page** — item 19
with no remedy available to the labeller. The chair's reasoning names neither nitrogen, which is the
only safe output.

## 70. Measured bound: corruption is 1.1% in a 91-pair window

`chair-0015` cleared three suspects with RDKit — `GI01747` (tanimoto 0.419 but aromatic rings go
**up** 1->2, benzoxaborole intact), `GI01770` (0.463, rings unchanged, **A is an exact substructure
of B**), `GI01716` (0.551, textbook click on O14733) — leaving **1 of 91 (1.1%)** genuinely corrupt.
Consistent with item 15's 0.77% corpus figure and it confirms item 59: low Tanimoto alone convicts
nothing.

## 71. A checker is shaping prose, with the labeller saying so

Item 34 now has direct evidence from the labeller side: on `GI01759` a labeller states it kept the
spiro ring's von Baeyer locants **out of the sentence because they read as a decimal** — i.e. it
wrote around `r1b`. The checker is no longer only mis-scoring; it is changing what the corpus says.

## 72. Item 1 was wrong about the "coincidence" pages — P04049 is a third client-peptide accession

Item 1 dismissed `P04049` (3 pages) and `P04637` (2 pages) as "unrelated, signature coincidence".
`chair-0016` checked `GI01831`: the measured pocket is 14-3-3's
(CYS38/ARG41/ASN42/LYS122/PHE119/PRO167/ILE168/LEU218/ILE219) and **chain P carries
THR260/PRO261/ASN262/VAL263 — RAF1 around its pSer259 motif.** So P04049 is the *client peptide's*
accession, exactly as P03372 is. Not a coincidence.

The re-map must cover `P04049 -> P31947` as well, and `P04637` (p53, another 14-3-3 client) must be
re-checked the same way rather than assumed coincidental. My own dismissal of those five pages was
an assertion, not a measurement — the failure mode this file names four times.

## 73. Item 32, now with its control: the C-S lengths vary, the C-N lengths do not

Inside one batch:

| rows | values |
|---|---|
| 4 LYS122.NZ covalent (C-N) | **1.43, 1.43, 1.43, 1.41** |
| 8 CYS38.SG covalent (C-S) | 1.70, 1.71, 1.77, 1.78, 1.84, 1.85, 1.86, 1.90 |

The C-S rows vary, i.e. they are measured. Three identical C-N values beside one different one is
direct evidence the 1.43s are a criterion firing rather than a distance. The control sits on the
same pages as the fault, which is what makes it conclusive.

## 74. Two `conserved_map` failures only visible by reading two pages together

* **`GI01849` vs `GI01878` — the mapper contradicts itself.** Byte-identical input SMILES, identical
  atom table, both analogues decorating the same two ring carbons, and `site_of_change` names
  **CAK/CAM on one page and CAL/CAN on the other.** One is wrong; nothing on either page alone shows
  it.
* **`GI01847` — a chlorine in the table the SMILES does not have.** `CL2` sits 3.31 A from
  LYS122.CD, and three siblings (`GI01817` 3.40, `GI01818` 3.32, `GI01846` 3.31) put CL2 in the same
  place as a 4-chloroanilide chlorine. So compound A almost certainly already carries the para
  chloride and the reported "+1, a chlorine added" is partly an extraction artifact — which also
  explains the three attachment points for a one-atom edit.

Both found by cross-pair reading, which item 33's clustering makes possible and which no single-page
check can do. **The same mechanism cuts the other way**: `GI01853`'s HIS158 and `GI01872`'s LEU380
aims are each corroborated by *measured* rows on sibling pages, which is otherwise impossible under
rule 1c. Cross-pair reading is both a defect detector and a grounding source.

## 75. Item 38 is now 8 out of 8 and is the cheapest signal in the task

On batch_0016 **every** `intent_source` split — `GI01808, 01811, 01830, 01865, 01870, 01873, 01882,
01889` — landed on a pair the chair rejected (7) or flagged for direction (1), and the **abstaining**
labeller was right 8 times out of 8. With batch_0005's 6/6 and batch_0014's 4/4 the rule is:

> **Where two chemists disagree about whether an aim exists at all, the pair is the problem.**

Compute it before a chair reads anything and triage on it.

## 76. The "unusually close" detector appears to exempt polar typings entirely

`GI01888` carries **two untagged polar rows under 2.51 A** — N...GLY863.O 2.50 and O...HIS862.ND1
2.48. With item 28 (packing rows >=0.40 A inside the vdW sum, untagged) and `GI01489`'s 2.43 A O...O,
the pattern is that the disclosure never fires on a polar row, which is the band where a polar
contact becomes physically implausible rather than merely tight.
