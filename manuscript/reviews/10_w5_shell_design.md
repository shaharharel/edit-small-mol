# The reachable-shell block (w5): med-chem design review

Practising medicinal chemist, 2026-11-14. Reviewing the proposal to append a 4-7 A "shell" block
to the contact table so that growth reasoning can enter the labels.

## Verdict

**The idea is right, the fields were wrong.** A residue list is not a growth prompt. Growth is a
VECTOR problem and every field in the first draft was a scalar. Keep the second block, but key it on
LIGAND ATOMS, not residues.

## What a chemist needs to decide "grow from C11 toward GLU166"

| field | why |
|---|---|
| **free valence on the anchor** | is C11 a CH3, an aromatic CH, a CH2, or fully substituted? No replaceable H, no row. *"The single most important field and you don't have it."* |
| **exit-vector angle** | between the anchor's substitution direction and anchor->target. 30 deg is interesting; 140 deg points back through the ligand core and no 1-2 atom linker gets there |
| **path clearance** | sample the segment every ~1 A; report the minimum distance to any protein AND any other ligand heavy atom. Clear is >2.6 A. *"A 5 A gap with a Phe ring across it is not 5 A."* |
| **which ATOM of the residue** | you grow toward GLU166.OE2, not GLU166.CB; half the time the near atom is the greasy stem while the carboxylate points away |
| **is the target polar atom already satisfied** | count protein donors/acceptors within 3.2 A with sane geometry; a salt-bridged OE2 is not an opportunity |
| **enclosed or solvent** | protein heavy atoms within 5 A of the segment midpoint. High = subpocket worth filling; ~zero = growing into bulk water |

**Dropped as actively harmful:** "number of ligand heavy atoms within 7 A" — a proxy for proximity to
the ligand centroid, so it REWARDS the buried-middle case we are trying to exclude.

**Anchor set** (amended): heavy atoms with >=1 H, **plus terminal monovalent substituents**
(F, Cl, Br, I, CN, OH, CH3) treated as replaceable units with exit vector parent->substituent —
otherwise a hard free-valence filter drops the most common growth handle in a real series, a halogen
or nitrile pointing straight at the shell residue. Carry the anchor TYPE so the implied move is
explicit: `free CH` (add), `replace Cl` (swap for something longer), `extend CH3`.

## Row format

    GLU166.OE2  <- from C11 (free CH)  d 5.1 A  vector 28 deg  path clear (min 3.1 A)  ~1-2 atoms  OE2 unsatisfied  gap enclosed (9 protein atoms)
    LYS72.NZ    <- from C7  (free CH)  d 5.4 A  vector 141 deg path blocked by PHE80.CZ  -> NOT REACHABLE

Each row ends in **REACHABLE / BLOCKED / WRONG-VECTOR**, and carries an estimated linker size,
`ceil((d - 1.5) / 1.3)` atoms. This compresses to LESS than the first draft emitted, because the
reachability filter cuts 20+ shell rows to roughly 3-6.

## Window: 4.0-6.5 A, banded

A C-C bond is 1.54 A; one added heavy atom sits ~1.5 A beyond the anchor and makes a good contact at
3.3-3.8 A, so the anchor can be at most ~5.0-5.5 A away. Two atoms on a zig-zag extend ~2.5 A, so
~6.0-6.5 A. Past 7 A you need 3+ rotatable atoms and the entropy penalty usually eats the enthalpy,
at which point the claim stops being predictive.

**4.0-5.5 A = "one atom" · 5.5-6.5 A = "two atoms" · nothing beyond 6.5.** 4-8 would be fantasy;
4-6 would cut off real two-atom growth. (Our first draft used 7.0.)

## Filters, applied in order, each reporting how many it dropped

1. **reachable from at least one substitutable anchor** (clearance + vector) — takes 20+ rows to ~3-6
2. **side chain faces the ligand**: angle(CB->side-chain centroid, CB->ligand centroid) < 90 deg
3. **backbone kept, but only if directional and unsatisfied** — hinge carbonyls and backbone NH are
   prime growth targets in kinases, so no blanket exclusion; gate on the N-H / C=O vector pointing
   into the gap with no partner within 3.2 A
4. **hydrophobics kept, gated on enclosure** — a buried Leu/Ile/Val/Phe/Met wall bounding an empty
   void is frequently the best ligand efficiency per atom available (back pockets, selectivity
   pockets). Drop only when the gap is solvent-facing, where a greasy group is a logP penalty with
   no binding gain. **Enclosure gates hydrophobics; satisfaction gates polars.**
5. **drop polar targets already partnered** within 3.2 A with sane geometry — but count them as
   *suppressed*, never delete silently
6. **sort by reachability, cap at 6**, and print `N suppressed (M blocked, K satisfied, J facing
   away)` — the labeller must know the list is truncated or they will read absence as "nothing else
   is there"

## The anti-speculation contract, to be handed to labellers verbatim

> The contact table lists residues the ligand **already touches**. The reachable-shell block lists
> residues it does **not** touch, together with the ligand atom you would have to grow from to reach
> each one.
>
> 1. Explain the measured potency difference between A and B using **contact-table residues only**.
>    Shell residues may not appear in that explanation.
> 2. You may add **at most one** sentence proposing a next design step. If you do, it must name all
>    four of: (a) the ligand atom you would grow **FROM**, spelled exactly as the shell block spells
>    it; (b) the target **residue and atom** (GLU166.OE2, not GLU166); (c) what you would add, in one
>    or two atoms; (d) the interaction you expect to form.
> 3. Use only (anchor -> target) combinations the block marks **REACHABLE**. If none is REACHABLE,
>    write no such sentence. "No reachable growth vector" is a correct answer.
> 4. "Could reach", "may extend toward", "is nearby" without all four elements will be rejected.
>
> **Accepted:** "B's added hydroxyl picks up the ASP116.OD1 contact at 2.86 A, consistent with the
> 0.8 log gain. Next step: from C11 (free CH, vector 28 deg, path clear) a one-atom OH would reach
> GLU166.OE2 at 5.1 A for a new H-bond."
> **Rejected:** "The pocket also contains GLU166 nearby, which could be reached with a suitable
> substituent." — no anchor, no target atom, no size, no interaction.

## Two structural safeguards beyond wording

- **Store the proposal in its own column** (`growth_proposal`), never appended to the retrospective
  `reason`. Mixing tenses in one field is precisely how 60.7% of our existing reasons ended up being
  outcomes rather than intents. Separate columns also allow training and evaluating with the
  prospective sentence switched off.
- **Machine-check the triple** the way the residue-existence check already runs: parse
  (anchor, target, size), verify the anchor is in that packet's anchor list and that the
  (anchor, target) row is marked REACHABLE. **Run it on ~100 rows before paying for 24k.**
