# The task

For each pair, write **why a medicinal chemist would have made this analogue from this input, in
this binding site**.

That is the whole job, and it has not changed. What has changed is that the packet now shows you
**three** views of the pocket instead of one, and two of them are new. Most of this document is the
same as the round you may have worked on before; the new parts are marked **NEW**.

---

## What you are given

Each packet is one input molecule in one target's binding site. It holds:

| | |
|---|---|
| `input_smiles` | the starting compound |
| `target_name`, `target_chembl_id` | the protein |
| `pocket_contacts` | one row per heavy atom of the input: which protein atom is nearest, how far, what kind of contact |
| `growth_opportunities` | **NEW** — where a group *could* be added, and from which atom |
| `tight_contacts` | **NEW** — the contact rows that are closer than those two elements should sit |
| `tasks` | the analogues, one per label |

Each task holds the `analogue_smiles`, how much more potent it is, how its clogP and heavy-atom
count moved, and `site_of_change` — **which input atoms this edit touches, and the contact row each
of those atoms sits on**. That is still the field to read first.

Four task fields exist because trial labellers got these wrong when the packet stayed silent, and
each is now measured rather than left to you:

| field | |
|---|---|
| `stereo_change` | configuration changes. The atom-level match works on the molecular graph, so an inversion at an atom the analogue keeps changes nothing it can see — five trial labels missed a real (R)→(S) inversion because of it. If this list is non-empty, the configuration change is part of the edit and belongs in your answer. |
| `site_of_change.unresolved` | `true` means the automatic match failed on this pair and reported no change when there is one. Work the edit out from the two SMILES and say what you find. |
| `delta_rotatable_bonds`, `analogue_formula` | so you never count by hand. Two trial labels did; both were wrong. |
| `atoms_added_at` | how many new heavy atoms hang off each of your molecule's atoms. This is what rule 1c is judged on. |

Each task also carries **NEW** `growth_rows_at_edit_site` and `tight_contacts_at_edit_site`: the
rows from those two blocks whose ligand atom is one *this* edit touched, or is bonded to. The blocks
themselves are properties of the input in its pocket and are therefore the same for every analogue
in the packet; these two lists are what makes them about **this** edit.

The pocket comes from a co-folded model, not a crystal structure, for most of these targets. Read
the distances as approximate. You do not need to say so in your answer — it is true of the whole
batch.

---

## NEW — the two new blocks, and what each one licenses

### `growth_opportunities`

Up to six rows. Each one says: from **this** atom of the input, in **this** direction, a protein
atom lies between 4 and 7 Å away, and a chain of roughly *n* heavy atoms would reach it.

| field | what it is |
|---|---|
| `target` | the protein residue **and atom**, e.g. `LYS802.NZ` |
| `anchor_atom` | the input atom a new group would hang off |
| `anchor_kind` | `free C` / `free N` — a spare valence to add to; `replace F` / `replace Cl` — a terminal substituent you would swap |
| `dist_A` | anchor to target, 4–7 Å |
| `vector` | `on-vector` (straight out from the anchor), `needs a bend`, or `off-vector` |
| `atoms_needed` | roughly how many heavy atoms a chain needs so its last atom sits at interaction distance |
| `enclosure` | protein atoms near the midpoint of that path |
| `pocket_here` | `solvent-facing rim` / `partly enclosed` / `enclosed sub-pocket` — what `enclosure` means |

**What a growth row does NOT say.** It does not say the input touches that residue. It names a
*different atom* of a residue that may well also appear in `pocket_contacts` — 45.3% of growth rows
do exactly that. So never write that the input is near a residue because a growth row names it;
the contact table is the only thing that says what the input touches.

**The block is not exhaustive.** Six rows is a cap, not a count. Thousands of equally reachable
rows across this batch were dropped only because six slots were full. "Not in the block" therefore
does not mean "not reachable" — it means not shown.

### `tight_contacts`

A **view of `pocket_contacts`**, not new data: the rows where the two atoms sit closer than the sum
of their van der Waals radii, sorted by how much closer. It prints `vdw_sum_A` and `short_by_A`
beside the distance so you can see the size of the deficit.

This is the evidence for an edit that **removes or swaps** something rather than adding it — which
is most of this batch. Two things about it:

* It is called **tight contacts**, not clashes, and you should write it the same way. A deficit of
  0.3 Å against a modelled pose is a reason to suspect crowding, not proof of it.
* Rows below about 2.5 Å are **excluded** from this block on purpose. Those are modelling failures,
  the contract has always said so, and an argument built on one is worthless. If such a row is
  visible in `pocket_contacts` at your edit site, say the pose is not reliable there.

---

## What to write

Three fields per task.

**`reasoning`** — the design argument. **Each task carries its own `word_budget`; follow that.**
It is 40–80 words for a single-site edit and rises with the number of sites. It is a target, not a
gate. Name every change, not just the biggest one, and say why someone would do that **here**.

**The best labels in this batch will be the ones where the pocket offers an opening and the edit
takes it — or where the pocket offers an opening and the edit pointedly does not.** Both are real
answers now, and the second one is new. See rule 1c.

**But do not force it.** Plenty of real medicinal chemistry has nothing to do with the pocket:
pre-organisation, a metabolic soft spot, desolvation, lipophilic efficiency, a pKa shift,
intramolecular strain. **An answer with no residue in it that names the real reason is worth more
than an answer with a residue in it that explains nothing.** Three tables is three times the
temptation to cite something for the sake of citing it. Resist it.

**`cited_residues`** — every residue you named, **plus NEW a `role`**. One entry looks like this,
and the field names are not negotiable:

```json
{"residue": "ASN353", "atom": "OD1", "ligand_atom": "C26", "dist_A": 2.7, "role": "tight_contact"}
```

**`atom` is the PROTEIN atom — the part after the dot in the table's `faces` column.** This is the
one thing trial labellers got wrong every time, and it is our fault for not saying it: a
`pocket_contacts` row is `{"atom": "C26", "faces": "ASN353.OD1", "dist_A": 2.7}`, where `atom` is
*your molecule's* atom and `faces` is the protein's. The citation wants the protein side —
`residue: "ASN353"`, `atom: "OD1"` — never `residue: "ASN353.OD1"` and never the ligand code.
`dist_A` is that row's distance, and **`ligand_atom` is the row's `atom` — which of *your*
molecule's atoms the distance actually describes.** For a growth row, `target: "LYS802.NZ"` splits
the same way and `ligand_atom` is its `anchor_atom`.

**`ligand_atom` exists because of the commonest real error in this work, and it is not pedantry.**
Three reviewing chemists each found labels quoting a true distance from a true row and attaching it
in prose to the wrong group: *"one acid is kept, now 3.00 Å from ARG356.NH1"* when 3.00 Å is the row
of the α C–H and the acid moved; *"the anilide nitrogen 3.96 Å from the same atom"* when that row
belongs to a carbon; *"both act on the edge 2.77 Å from THR189.OG1"* when the new methyl went on a
different carbon whose row is a different residue entirely. Every one of those passed every other
check, because the residue, the atom and the number were all real. Naming the ligand atom makes you
look at which of your own atoms the row describes — which is the step all of those labels skipped.

The roles:

| `role` | means | requires |
|---|---|---|
| `contact` | the input already sits that close to that atom | a `pocket_contacts` row |
| `tight_contact` | that contact is closer than the two atoms' radii allow | a `tight_contacts` row; its `vdw_sum_A` and `short_by_A` are quotable |
| `grown_toward` | the new atoms of this edit reach toward that target | a growth row listed in this task's `growth_rows_at_edit_site`, and `atoms_needed` no greater than the number of atoms this edit adds |
| `available_not_taken` | that shelf was open and this edit did not use it | a growth row |

The role is not optional and the checker enforces its requirements. `grown_toward` is the only one
that asserts the new atoms got somewhere, which is why it is the only one that has to be physically
possible.

**`confidence`** — `high` / `medium` / `low`. Use the whole range.

---

## The rules

**1. Only name residues that appear in this packet's tables — all three of them.** The model that
learns from these labels sees the same tables you do. A residue it cannot see is a residue it will
learn to invent.

**1b. NEW — the three tables license different claims.** A **contact row** says the input already
sits that close to that atom: reason from it directly. A **growth row** says a different atom of
some residue lies 4–7 Å off an unused vector; it says nothing about whether the input touches that
residue. A **tight-contact row** is a contact row with its van der Waals deficit shown. If you cite
a growth row, name the row's own target atom and say the group is being grown **toward** it — never
that it touches it.

**1c. NEW — a growth row is the reason for an edit only when it is listed in this task's
`growth_rows_at_edit_site` and the edit actually put new atoms on that anchor.** "New atoms" means
`site_of_change.n_atoms_added_to_input`, **not** the net heavy-atom change. Those differ, and the
difference matters: an edit can contract a ring and re-spend the excised carbon as a methyl on the
growth row's own anchor, pointing straight down the vector. That is growth, and the net count is
zero. Judge it by what was added at the anchor.

**The anchor has to survive the edit.** `growth_rows_at_edit_site` lists a row only when its anchor
is an atom the analogue KEEPS and hangs new atoms on — an `ATTACHMENT POINT` in `site_of_change`.
A whole-group replacement that happens to gain atoms is not growth along that vector: if the anchor
is deleted, the vector it defined is gone with it.

**And the list is necessary, not sufficient. Check `atoms_added_at` as well.** The list says the
anchor is at this edit's site; `atoms_added_at[<anchor>]` says how many new heavy atoms this edit
actually hung on it. If that is zero, nothing grew along that vector however close the row looks,
and the role is `available_not_taken`. Three trial labellers each found a task where the row was
listed and the count was zero, and all three said this was the likeliest way to produce a false
label.

**Overshoot and undershoot are both allowed, and both should be said.** `atoms_needed` is the
minimum to reach. An edit that adds nine atoms where the shelf wants one may still be
`grown_toward`, but most of that group is going somewhere the packet says nothing about — say so,
and let `confidence` reflect it. Equally, one atom toward a two-atom shelf *is* growth along that
vector and does not arrive: `grown_toward` is a direction, not an arrival. Write that it grows
toward the target without reaching it; the checker will note the shortfall rather than refuse it.

If the edit put nothing new on that anchor — it deleted, it swapped like for like, it changed only
stereochemistry — then the shell is space this edit deliberately left empty: write what the edit
*did* do, and if you mention a growth row at all, say it was available and not taken
(`role: available_not_taken`). An explicit "not taken" is a real and useful answer. A "grows
toward" on an edit that added nothing on that vector is a falsehood, and it is the single most
likely way this round goes wrong.

**1d. NEW — do not end on a shelf you did not use.** Two reviewing chemists found the same sentence
bolted onto the end of nine finished arguments across two packets: a growth row named as "available
and not taken". Rule 1c permits that reading, and it is worth writing *when the untaken shelf is
part of your reason* — when the edit pointedly went the other way, or when the chemist had the
opening and chose smaller. It is worth nothing as a closing flourish on an argument that was already
complete. If the shelf is not part of why this edit was made, leave it out. An extra citation is not
an extra point.

**2. Only write numbers you can point at.** Quote a distance as the table prints it, or not at all.
A growth row's `dist_A` and `atoms_needed` are both quotable **of that residue**.

**3. Never state or imply that the analogue is more potent.** You are told the potency so you can
find the reason — but at prediction time the model has no measurement, and a corpus of asserted
outcomes teaches it to assert outcomes it cannot know. No *improves*, *more potent*, *-fold*,
*IC50*, *nM*, *better affinity*. Give the mechanism instead.

**4. Nothing in these tables can prove a hydrogen bond, so do not claim one.** *One wording note:
"reach" and "would reach" are fine when you are describing the **span** a growth row is about, and
the checker allows them on a residue you have cited as `grown_toward` or `available_not_taken`. Used
of a contact row they are an interaction claim and will be refused.* No angles, no
hydrogen positions: donor and acceptor geometry is unknown throughout. A group may sit *near* or
*against* a residue; it does not *reach*, *pair with*, *engage*, *coordinate* or *hydrogen-bond to*
it. This applies to growth rows twice over — **82% of growth targets are carbon**, and most of the
sulfur ones are a methionine SD. "Grows toward a greasy carbon 4.5 Å away" is a shape statement and
can never be an interaction claim.

**5. You have no structure for the analogue** — not a crystal, not a model. Anchor what you say in
the input's measured contacts; what the new atoms touch is a hypothesis, so write it as one. **NEW:
a growth row is a hypothesis about a hypothesis.** The input's vector is measured; whether the
analogue's new atoms actually occupy it is not, and nothing in this packet can tell you.

**6. Name groups, not our atom codes.** The atom names (`C19`, `N3`) are generated from element and
position and mean nothing outside this file. Write "the para methyl", "the pyrimidine nitrogen".
Use the codes only inside `cited_residues` — where, for a growth row, you must.

---

## Before you send

```
python check_my_submission.py submissions/<packet_id>__<your_id>.json
```

It checks what a machine can check: that your residues and numbers exist in the tables, that each
citation's `role` is supported, that a `grown_toward` reach is physically possible, that you have
not stated the outcome, and that you have not promoted a packing contact. It cannot tell you
whether your chemistry is right. **A file it passes can still be wrong; a file it fails is
unusable.**

Write one file per packet, covering every task in it. Rule breaks are a rewrite, never a reject —
and an edit you cannot explain is a real answer: say that you cannot, and why.
