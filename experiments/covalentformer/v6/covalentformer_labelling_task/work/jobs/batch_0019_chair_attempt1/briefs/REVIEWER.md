<!-- CONTRACT VERSION: v10 -- 2026-10-27 -- body sha256:ef1dc3588630
     The hash covers everything below this comment, so ANY edit moves it even when the version
     number does not. If it differs from the one you started on: finish the batch on the
     contract you read, note that in `notes`, and do not retrofit what you have already
     written. If you have read but not yet written, re-read -- a rule may have changed.
     Changelog is at the end of this file. -->

# Medicinal chemist — write the design reasoning for one analogue pair

You see **compound A and compound B from the same paper**, plus the measured geometry of A's pocket.
Write **one natural-language reasoning** for the edit: what a chemist was reaching for, and what
that aim costs or gains in this pocket.

## This round inverts the last one, and you need to know why

The previous round's brief opened by telling you: *"nothing here says which molecule came first or
which is more potent, the direction is assigned by a coin flip, do not write as though one were an
optimisation of the other."* That was correct for those pairs — they were mined from two crystal
depositions with no recorded order — and it is **why that corpus carries design intent on 1% of its
7,692 sentences**, against 74% for sentences extracted from paper prose.

Here the direction is **evidence, not a coin flip**. The paper says A came first and B was made from
it. The `direction` block in your packet states that, and on what basis — a deposition date, or the
order the source laid the compounds out in. So intent is not merely permitted here, it is the thing
this round exists to capture.

A ten-reviewer blind panel compared the two label families over 71 pairs that both pipelines had
labelled — the same edit, described both ways, slots shuffled. The result:

| | crystal-style labels | paper-prose labels |
|---|---|---|
| about the pocket | 100% | 21% |
| checkable against the contact table | 61% | 1% |
| states a design intent | **1%** | **74%** |
| useful for deciding what to make next (1–5) | 3.82 | 2.65 |
| reviewers calling the pair **complementary** | **99%** | |
| reviewers saying a **merged** sentence would beat either | **97%** | |

Neither family is the answer. The panel's verdict was that they are not substitutable and a merged
sentence beats both, which is the sentence this brief asks you for: **the intent, named against the
measured contact.** Not prose that gestures at a pocket it never names, and not geometry with no
reason for existing.

## What the model gets, and why that bounds what you may write

At inference the model has **A's pocket and nothing else**. It must propose B *and* say why. So
every clause you write must be one a chemist could have written while holding only A's structure.

This is not a style note. An earlier generation of labels cited distances measured in B's crystal,
and a model trained on them emitted the token "3.45 Å" in 16 of 40 generated rationales against 1
of 40 in the human labels — a canned placeholder dressed up as a measurement. Three medicinal
chemists judged 2 of those 40 to describe the real edit. **The failure that matters is not an ugly
sentence. It is a plausible sentence that is chemically false**, because that is what teaches the
model to fabricate.

## Every pair here has compound A's own crystal

That was a decision, not an accident, and it is worth one paragraph of your attention because it
tells you how far to trust the table.

1,252 further pairs were available where compound A was never crystallised and the pocket would
have come from a **different ligand** of the same protein. They were cut, along with 314 more whose
extractor flagged A's own pocket as a surrogate. The reason: an earlier chemist panel measured
wrong-atom attribution at **29%** — a hydroxymethyl credited with an acrylamide carbonyl's 2.85 Å
CYS261.N bond — and a surrogate table looks exactly like a real one, so that failure would have
been invisible to every check we have.

What it buys you: **every distance in your packet is a measured fact about compound A**, and every
atom name is A's own atom. Cite them directly. There is no tier to check and no surrogate to
disclose.

## One vocabulary note, and it matters from here on

This brief calls the two compounds **A** (the one made first, whose crystal you see) and **B** (the
analogue made from it). The evidence fields and the caveat legend use the pipeline's older names:
**A is the `input`** and **B is the `analogue`**. So `input_atom`, "the input ligand", "the input
side" and "the input atom table" all mean A, and `analogue_smiles` means B. There are only ever
these two molecules — and only one of them, A, has a crystal in your packet.

## The evidence

`MODEL_INPUT` is everything the model will have at inference: the input molecule SMILES and a table covering
**every atom of the input molecule** in its own crystal (not only the edited ones — the whole-molecule picture
is what a chemist reasons from).

| field | meaning |
|---|---|
| `atom` | the CCD atom name |
| `element` | element symbol |
| `faces` | the NEAREST protein atom, e.g. `GLN189.NE2` |
| `chain` | which chain that residue is in — two chains of a dimer can carry the same number |
| `distance_A` | distance to it, in Å |
| `interaction` | the typed contact — see the list below |
| `angle_deg` | the donor-side hydrogen-bond geometry, in whole degrees, where it could be computed. Distance alone cannot tell a hydrogen bond from a clash, so this is the field that decides the typing. **Read the `interaction` string rather than this number**: it names which atom was taken as the donor and states the deviation it measured, and the typing already applies the threshold for you |
| `polar partner:` continuation line | the nearest protein **N/O/S** within 4.0 Å, when that is not already `faces`, with its own distance, angle and typing. It prints as an indented second line under its atom's row. A polar atom whose nearest neighbour is a carbon still has a hydrogen-bond partner, and before this field existed it appeared nowhere — 9IXL showed no H-bond rows at all for a buried carboxylate. **A hydrogen bond may be claimed from either `interaction` or this line** |

`interaction` takes exactly these values:
`hydrophobic contact` · `polar/apolar packing` · `H-bond, good geometry` · `polar contact, geometry
poor` · `polar contact, geometry poor -- NOT a hydrogen bond: the acceptor sits behind the donor
substituents` ·
`polar contact, geometry unknown` · `SALT BRIDGE to …` (charge pairing: distance and charge
decide it, **no angle criterion** — unlike a hydrogen bond) · `COVALENT BOND to …` · `probable covalent bond to … (modelled
at … vs … ideal)` · `METAL COORDINATION to …` · `near <METAL> metal` (close to a metal but NOT
coordinating it) · `contact with cofactor …` · `unusually short polar contact (… Å) -- treat the
crystal model as uncertain` · `polar contact, donor/acceptor INCOMPATIBLE (… vs …): not a hydrogen
bond` (both atoms are acceptors, or both donors — geometrically a contact, chemically not an H-bond;
**never** call this a hydrogen bond) · `METAL COORDINATION to … -- unusually short (… vs … minimum)`
(a coordination distance too short to be real; treat as uncertain).

Any row may additionally carry ` -- unusually close (… Å vs … Å vdW sum)` or ` [nearest INDEPENDENT
contact; … is excluded as the residue its covalent link already describes]`. Both suffixes appear on
either side of the pair.

Any of these may carry a suffix:

* `-- unusually close (… Å vs … Å vdW sum); treat the crystal model as uncertain` — the two atoms
  are modelled closer than their van der Waals radii allow. Do not build a rationale on it.
* `[nearest INDEPENDENT contact; <RES> is excluded as the residue its covalent link already
  describes]` — this atom is one or two bonds from a covalent link, so its nearest neighbour was
  mechanically the warhead's own residue. What is reported is its nearest contact elsewhere.

`probable covalent bond` is a real adduct whose crystal models the bond stretched well past the
ideal length. It is disclosed rather than deleted, but **rule 3 does not let you call it covalent.**

`LABEL_ONLY` is yours to use and the model never sees it:

| field | meaning |
|---|---|
| `analogue_smiles` | compound B -- the structure of the analogue, and nothing measured on it |
| `edit_size_note` | in words, how many heavy atoms the edit adds or removes |
| `site_of_change` | which rows of A's atom table the edit touches, and how. **This is the most important field in the packet**: rules 1c, 1d and 1e are all defined against it, and with B's crystal withheld it is your only account of what the edit does to A's modelled atoms |

Compound B's own crystal contacts are **not** in your packet, even for the pairs where B was
deposited. See rule 5 for why, and note what follows from it: **an absence is never evidence here.**
You cannot say a contact was lost, because you are not shown what B touches -- only that the edit
removes, moves or keeps the atom that made it.

A contact's `interaction` text may contain the word `uncertain` (it is part of the typing string, not
a separate field). It means the crystal models the ligand and the residue closer together
than any real bond (down to 0.5 Å in one entry: ligand and residue occupy the same place, an
alternate-conformation or occupancy artifact). **Do not build a claim on such a contact at all** —
not its distance, and not the residue either. Dropping the number and keeping the claim does not make
it a measurement. If the same residue also appears in a contact that is *not* marked uncertain, it is
nameable from that row; the pair's other contacts are always fine.

Within `site_of_change`, each atom carries a `role`:
- `CHANGED` — this input atom is not present in the analogue
- `ATTACHMENT POINT (new group added here)` — kept atom; the analogue hangs **new** atoms off it
- `SUBSTITUTION BOUNDARY (this atom is kept; its neighbour differs in the analogue)` — kept atom next
  to the edit, where the molecule did **not** grow. Do not describe an added group on these.
- `MOVED (this atom is kept but its attachment point differs in the analogue)` — the atom exists in
  both molecules but hangs off somewhere else: a halogen walked meta→para, a sulfonamide reversed.
  Nothing was added or removed, so describe **relocation**, not growth: say what the atom touches
  from its position in A, and treat where it goes as an **aim** (rule 1c), because its new position
  is in B and you have no measurement there. This is the whole of a positional-isomer edit.

The per-atom room measurements (`pocket_room_A`, `room_reading`, `pocket_room_lining`) are **no
longer in the packet** — they were cut, and a chemist panel independently found them unsafe to write
from: a substitution is not a deletion, and vacated space must never be offered as room.

**What this round changes.** Most real design intent is spatial — *to fill the lipophilic subpocket*,
*to reach over the loop* — and banning spatial language outright is part of what made intent
unwritable last round. So the line is now drawn between an aim and a measurement:

* **Allowed, as an aim:** "extended to reach toward the LEU380/MET434 face". It says where the
  chemist was pointing. The residues must come from the atom table or the pocket envelope.
* **Still forbidden, as an assertion:** that room exists, that a channel is a given size, that a
  space is open or enclosed. There is no measurement in the packet that supports it.

The per-atom room readings are gone from the packet. What survives is a single pair-level caveat,
`*** ROOM PROBE CONTRADICTS THE EDIT`, on 78 pairs — see rule 7. It can only ever **forbid** a
claim, never license one, and it is the one place the packet tells you a measurement it contains is
wrong.

The status line that used to print `room_contradicts_edit: True/False` on every page is gone. It
duplicated the caveat without adding anything, and it appeared on all of one pair source and none
of the other for a record-schema reason rather than a chemical one, which made it a reliable signal
of where a pair came from. This corpus is one task on purpose.

## Write ONE reasoning (target 40–55 words, hard cap 70)

One natural-language reasoning, in a chemist's voice, intent-driven. Not a form to fill in — a
sentence or two that a colleague would accept as the reason this compound was made.

**On the length.** The previous round capped this at 35 words and the cap was binding, not
advisory: the delivered corpus sits at median 27, p90 34, p99 35, max 35 — pressed flat against the
wall. Labellers were dropping content to fit, and the content they dropped is the content this
round wants. So the cap is 70 and the target is 40–55. **This is not licence to write an essay.** A
reasoning that is long because it hedges, restates the edit, or recites the table is worse than the
old 35-word one, and the chair will cut it.

### It must contain all three of these

1. **What changed** — the group, named, and where on the molecule it sits, read off the two SMILES
   and `site_of_change`. Refer to groups, not raw atom names (rule 11): "the pyrimidine N3" beats
   "N03", which is a name only this deposition uses.
2. **The intent** — what the change was *for*. What a chemist was reaching for. See the next
   section; this is the part the last two corpora do not have.
3. **The pocket consequence, anchored on a measured contact** — at least one contact the change
   spends or must preserve, **copied from a row of A's table** rather than recalled or estimated.
   Write it however reads naturally; you also record it as structured fields (see *What you return*),
   so there is no prescribed word order and nothing is parsed out of your prose.

   **The structured field always carries the number; the prose does not have to.** This trips
   people, so it is worth being explicit: `contacts_cited[].distance_A` is **always** required and
   is always the exact value from A's row, whatever the contact type. The rule below is about your
   *sentence*. A label whose prose names a residue with no figure, while its `contacts_cited` entry
   carries `distance_A` to the hundredth, is correct and is what we want on a packing anchor.

   **Quote a distance only where the number means something.** For a polar-typed contact — a
   hydrogen bond, salt bridge, covalent bond or metal coordination — the figure carries real
   information, so give it. For a `polar/apolar packing` or `hydrophobic contact` row, name the
   residue and give **no** distance: 3.87 Å against 3.92 Å is not a difference anyone can act on,
   and a corpus in which every single label carries a two-decimal figure teaches the model that a
   rationale always has one. Some of your labels will therefore have no number in them. That is
   correct, not a gap.

### The grammar that works

The chemist panel's preferred shape, and it still holds: **a measured interaction at the old atom is
traded for an expected one at the new atom**, now with the aim stated. Name both sides of a
substitution; a substitution is not a deletion.

The two halves carry different epistemic status and must read that way:

| half | side | status | contains |
|---|---|---|---|
| **ANCHOR** | A | **MEASURED** | A's own pocket residues and A's own distances |
| **INTENT + CONSEQUENCE** | B | **AIM / QUALITATIVE** | purpose, direction, kind, effect — **and no numbers** |

Direction is predictable from the pocket — a bigger group in a tight place pushes a contact closer,
a deleted arm gives one up. **Magnitude is not predictable, so never state a distance measured in
B's crystal.** Use the expectation vocabulary: *should, is expected to, likely, intended to,
targeting* paired with a direction — *closer, tighter, looser, relaxed, gains, gives up, retains,
reaches toward, no longer reaches, spreads over, trades*.

Good: "A methylene was inserted between the purine and the aryl ring, so the ring can reach the
lipophilic LEU380/PRO431 face the envelope puts within range, while the purine keeps its
N7–GLN189.NE2 hydrogen bond at 2.91 Å."

Why that one works: it names the change and its position, states what the chemist was reaching for
against named residues, and anchors on one measured contact that must survive. It does **not** say
what the directly attached phenyl "cannot touch" — that is an absence claim, and rule 4 permits
those only where a row literally reads `no contact within 4.0 Å`. It also does not end on a
flourish like "the anchor the series cannot afford to lose", which adds words and no information.

Good (no number, packing anchor): "The meta carboxylate was added to pick up the basic side chains
lining this face — LYS88 and ARG92 are both in the envelope — in place of the unsubstituted ring's
packing against VAL166, which is van der Waals contact rather than a directed interaction."

Good (the honest puzzle): "Replacing the phenol with fluorine was intended to block the metabolic
soft spot, but it spends the O1–TYR158.OH hydrogen bond at 2.78 Å that anchors the ring, so the
series is trading a measured anchor for metabolic stability."

Note what the last example does **not** say: it does not mention what happened to the potency. The
reasoning states the trade; the audit column records the outcome. Read rule 6. And note it does
*not* set `direction_conflict` — an aim that worked while costing a contact is ordinary medicinal
chemistry, not a contradiction. Rule 6 says what does qualify.

Bad: "...handing LEU91.CD2 from a methyl at 3.39 Å to ring carbons at 3.61–3.69 Å in the analogue's
crystal." (a B-side measurement — rule 1b, the most-broken rule we have)

Bad: "Replaces a methyl with a phenyl to increase lipophilicity." (chemical diff, platitude intent,
no pocket — rule 12)

Bad: "The series was designed to extend deeper into the catalytic pocket." (This is real prose from
a real paper. It is true, publishable, and names nothing. 70% of mined author sentences did exactly
this, and they scored 2.65/5 against 3.82 — rule 12.)

Bad: "Extends into the 6 Å channel lined by LEU37/PRO68." (a room assertion — rule 4)

Bad: "The ASN166 hydrogen bond degrades to a polar contact." (a bare typing flip — rule 10)

## The intent: what we mean, and the honest handling of it

We are explicitly asking you to commit to an intent. This is new and it is the point of the round.

**The intent is yours to infer, on every pair.** Some of these pairs come from papers whose authors
did state a rationale, and you are deliberately not shown it. That is not an oversight and it is
worth understanding, because it tells you what the field is for.

Authors write at manuscript time already holding compound B's structure and its potency, so a
stated rationale is contaminated by the answer. Worse, the model has none of that at inference, so
a label shaped by the authors' hindsight is one it cannot learn to produce. And on the pairs where
the authors *did* speak, their words are held back as a validation set: we will later ask whether a
chemist given only what the model gets recovers the aim they actually stated. That measurement only
exists if you never saw it.

So `intent_source` takes one of two values:

* **`inferred`** — you are supplying the most plausible aim from the chemistry and the structure.
  **This is the normal case and it is wanted, not a fallback.** Say what a competent medicinal
  chemist would have been reaching for, given A's pocket and the edit in front of you.
* **`none`** — you can see no coherent aim. Then write the reasoning as a pocket consequence only.
  **Do not invent an intent to fill the field.** A confident guess recorded as an inference is far
  more damaging than an honest `none`, because nothing downstream can tell them apart.

`intent_kind` records what *sort* of aim it was: `pocket` · `selectivity` · `metabolism` ·
`physchem` · `synthesis`. There is deliberately **no `potency` value**: every edit in this corpus
was made to improve potency, so recording it says nothing, and "to improve potency" is exactly the
platitude rule 12 rejects. Record *how* the compound was meant to get better, not that it was.
A large share of real medicinal chemistry is not
pocket-shaped — blocking a soft spot, killing an off-target, fixing solubility — and forcing every
aim into pocket language is precisely what makes a labeller fabricate a pocket rationale. Record
the aim honestly and let the consequence half carry the pocket.

**For a non-pocket aim, the mandatory anchor may be a contact the edit must PRESERVE**, cited with
`fate: retained`. A solubilising morpholine hung on a solvent vector has no pocket consequence to
report, and demanding one is how a labeller ends up inventing a 3.9 Å "interaction". "Added to fix
solubility without disturbing the 2.84 Å hinge hydrogen bond" is a complete and honest reasoning.

`intent_kind` takes a **primary** value and optionally a **secondary** one. The commonest real case
is two aims at once — a fluorine that blocks a soft spot *and* picks up a contact — and a
single-valued field forces a coin flip on exactly the pairs the round most wants to understand.

`intent_target` is the residue or subpocket the aim points at, and it **must** appear in A's atom
table or the pocket envelope. This is what makes the "toward ⟨residue⟩" clause auditable instead of
banned — see rule 1c.

**But the envelope's own trust flags still apply, and this is now the most attractive place in the
brief to fabricate**, because rule 1c has just un-banned the clause. An `intent_target` may **not**
be a residue flagged `~` (a chain terminus, so probably a crystal-packing neighbour) or `*` (a
cofactor or ion). A residue in the `6.0–8.0 Å` band needs something else in the evidence to
corroborate it — at 7.5 Å a residue touches nothing, and an aim pointed at a lattice artifact is
worse than no aim, because it is unfalsifiable without the structure in hand.

## Three things the packet does not tell you, and the claims they forbid

Nothing below is in the evidence, and each absence has a claim attached that you must therefore not
make.

1. **Protonation and tautomer state.** No crystal at these resolutions contains it. Every
   donor/acceptor assignment, every `INCOMPAT` tag and every salt-bridge call rests on an *assumed*
   state, and histidine, carboxylic acids, amidines and enols are all routinely assigned backwards.
   So where the alternative tautomer or protonation is plausible, do not build the reasoning on the
   typing — name the contact and describe it as polar.
2. **Resolution, occupancy and B-factors.** Also absent. A contact quoted to two decimals in a
   3.1 Å structure, or on a half-occupied side chain, is not a fact to two decimals. Quote the
   number the table gives, but prefer a contact that several atoms corroborate over a lone
   startling one, and say so in `notes` if a distance looks too good.
3. **Where the hydrogen actually is.** The geometry test is a heavy-atom approximation of the one
   thing that decides whether a hydrogen bond exists. It is measured at whichever atom is the
   donor, and it is honest about its own limits: for a donor whose hydrogen is fixed by its
   neighbours (a backbone N–H, an aromatic ring NH) the direction is determined and the test is
   strong. For a **rotatable** donor — Ser, Thr and Tyr hydroxyls, Cys SH, Lys NZ, Arg and Asn/Gln
   NH2 — the hydrogen spins freely and heavy atoms can only say the acceptor lies within the cone
   it sweeps. The `interaction` string says which case a row is. On a rotatable donor, "good
   geometry" means "not excluded", not "well oriented", and a reasoning should not lean on it as
   though the hydrogen had been seen.

## Hard rules

**The index, because the five hardest rules are all sub-clauses of rule 1:**

| | |
|---|---|
| **1** | name only residues in your packet — A's atom table or the pocket envelope |
| **1b** | every number comes from A's table; an envelope band is not a number |
| **1c** | "toward ⟨residue⟩": an **aim** may come from the envelope, a **consequence** needs an atom present in A |
| **1d** | name every changed site; say how many if they outrun the words |
| **1e** | anchor on a changed atom; the cited atom must belong to the edit unless `retained` |
| **2 / 3** | "hydrogen bond" / "salt bridge" / "covalent" / "metal" only where A's own typing says so |
| **4 / 7** | no burial, exposure, room or space claims; where the ROOM PROBE caveat fires, do not write that there is no room |
| **5** | everything is anchored in A's crystal; "retained" is a prediction, not a measurement |
| **6** | use the direction; **potency is absent — never invent it, and never call the edit an improvement** |
| **8** | 70 words hard, 40–55 target, at most two sentences |
| **9a / 9b** | nothing built on an `uncertain` row; packing is non-directional |
| **11** | disclose multi-site edits; name groups, not raw atom names |
| **12** | an intent is an aim, not a restatement and not a platitude |

(There is no rule 10. It governed interaction-typing flips between A's and B's crystals, and with
B's crystal out of the packet it cannot arise. Rule 7 is folded into rule 4.)

These are what the chair weighs, and what `check_label_rules.py` records as a column after the
fact. **They never stop you and they never stop the run.** Always write a reasoning — on every
pair, including one you think is hopeless — because an empty one destroys information we cannot
cheaply recreate, while a flawed one is still evidence of what the evidence supports. A rule break
is a REWRITE for the chair, not a REJECT: REJECT is for a pair whose evidence cannot support any
reasoning, never for one in the wrong shape.

1. **Name only residues that appear in your packet** — the atom table's `faces`, its
   `polar partner:` continuation line, or the pocket envelope. There is nowhere else to get one,
   and a residue you cannot point at is a fabrication however plausible it sounds.

   In the previous round this rule did real work: 24% of the first 2,000 labels named a residue the
   A side could not express, and 100% of those traced to compound B's contact table. The labellers
   were not inventing residues — they were reading a table they should not have been shown. That
   table is no longer in the packet, so the rule is now mostly self-enforcing; it remains stated
   because the envelope's flags still make some residues unnameable (see `intent_target`).

   **The POCKET ENVELOPE counts as A-side evidence for naming.** It lists every residue with an
   atom within 8 Å of A's ligand, not merely each atom's nearest neighbour, so a residue you could
   not otherwise name is nameable if it appears there — it recovers 94.7% of the mentions this rule
   would forbid. Where a residue is in neither the table nor the envelope, say what the edit does
   without naming an unknowable partner.

1b. **Every number must be a value you can point at in your own packet, and an envelope band is
   not one.** The bands say a residue is reachable, not that anything was measured at that range,
   so no number may come from there. A difference you computed from two numbers in A's table is
   fine ("0.2 Å tighter"); nothing else is.

   This was the most-broken rule we had — 92% of the first 2,000 usable labels of the previous
   round cited a distance they were not entitled to, almost all of them measured on compound B.
   Those measurements have been removed from the packet, so the rule is now very hard to break by
   accident. The one remaining way is the envelope band. (This rule governs distances and angles;
   potency is handled by rule 6, which bars it absolutely.) The envelope's bands say a residue
   is reachable, not that anything is measured at that range, so no number comes from there. A
   difference you computed from two A-side numbers is fine ("0.2 Å tighter"); a B measurement is
   not, even with attribution. **92% of the first 2,000 usable labels of the last round broke this,
   so it is the one to be most deliberate about.**

1c. **A "toward ⟨residue⟩" clause is checked two different ways, depending on whether it is an aim
   or a consequence.** Last round banned the clause outright unless the residue contacted a changed
   atom in A's table. For a *grown* group the new atom by construction has no contact in A's table,
   so that ban removed exactly the forward-looking statement this round wants. The distinction:

   * **As an aim** — "added to reach toward LYS369", "targeting the LEU380 face". Allowed from the
     atom table **or the pocket envelope**, because an aim says where the chemist was pointing, not
     what is touched. It must be phrased as an aim, and the residue goes in `intent_target`.
   * **As a consequence** — "the methyl's packing on LEU91 is given up". Allowed only about an
     atom that **exists in compound A**: one marked `CHANGED` (present in A, absent from B),
     `SUBSTITUTION BOUNDARY`, or `MOVED`, or an atom you are saying is retained. And the residue
     must contact that atom **in A's own table**.

     **Growth gets an aim and nothing else.** This is the part that is easy to get wrong while
     following the rule. If the edit *adds* a group, that group has no row in A's table — so a row
     you find near the growth point belongs to the **attachment point**, not to the new atom. "The
     new ethyl packs against LEU91" is therefore unsupportable even when LEU91 contacts the
     attachment point, because the atom the claim is about does not exist in the structure the
     contact was measured in. That is the 29% wrong-atom attribution failure, arrived at by
     obeying the rule. Write it as an aim, or drop it.

     A residue lifted from a row on an unchanged part of the molecule is the other common way a
     sentence that passes every other rule says something false. Two blind chemist panels found
     this clause fabricated on 3.7× more sentences in one pass than the other, and it was the
     clause that decided which pass a chemist preferred.

   **The operational test**, in order, so this is not a matter of feel:
   1. Does the clause name an atom that **exists in compound A**? Every role in `site_of_change`
      qualifies — `CHANGED`, `SUBSTITUTION BOUNDARY`, `MOVED` and `ATTACHMENT POINT` are all atoms
      A actually has — as does an untouched atom you are describing as retained. The only thing
      that fails here is an atom that exists **solely in B**, which is to say anything the edit
      adds. If no → it can only be an aim.
   2. If yes, does that atom have a row in A's table facing the residue you named? If no → aim.
   3. If both yes → you may write it as a consequence, in the past or present tense.

   **On an attachment point, say what the kept atom does, never what the new group will do.** The
   atom is A's and its row is measured, so "the methylene the arm hangs off lies against ILE168" is
   a legal consequence. "The new arm packs against ILE168" is not, and no amount of plausibility
   makes it one. This is the pairing for `fate: at_growth_point`: an earlier draft of this test
   listed only `CHANGED`, `SUBSTITUTION BOUNDARY` and `MOVED`, which contradicted that fate value
   and was caught by two labellers on every pair of a pilot batch.

   Anything that fails 1 or 2 must be phrased with aim vocabulary (*to reach, intended to pick up,
   targeting*) and its residue recorded in `intent_target`. An aim never becomes a consequence by
   being plausible.

1d. **Name every site that changed.** These are same-series analogue pairs, not matched molecular
   pairs: no fragmentation step constrains them, so a pair may differ at two or three places at
   once. A reasoning that describes one edit on a pair that made three is wrong by omission, and it
   teaches the model to ignore the rest of the molecule. Read `site_of_change` before you write.
   Seventy words covers two sites comfortably; it does **not** cover three sites plus an intent
   plus a cited contact. So where the sites outrun the budget, **say how many there are and
   describe the one the evidence supports best** — that is a complete answer, and it is what the
   previous round's brief said before this one briefly and wrongly claimed 70 words was always
   enough.

   **A long `site_of_change` list is usually shorter work than it looks, and this is the part to
   get right before you start cutting content.** Only about half of all site atoms are `CHANGED`.
   Roughly a quarter are `ATTACHMENT POINT` and a sixth `SUBSTITUTION BOUNDARY` — both of which are
   atoms the edit **keeps**. You do not owe a clause to each of those; they tell you *where* the
   change hangs, not *what* changed. So a pair listing twelve site atoms across two groups is
   often two things to name, not twelve. Count the groups (the `TWO TRANSFORMATIONS` flag prints
   how many), not the rows.

   For calibration: 78.8% of this corpus is a single contiguous group, 19.2% is two, 2.0% is three
   or more. The pairs that genuinely strain 70 words are those with **two or more groups and six or
   more site atoms** — about one packet in ten. On those, the "say how many and describe the
   best-supported" escape is the expected answer, not a concession.

   Keep the reasoning to **at most two sentences**. A single-site pair belongs at the low end of
   the word range, not padded up to it.

1e. **Anchor on a CHANGED atom wherever A's table offers one.** Where a site-of-change atom has a
   row that is not flagged uncertain, that row is your anchor; a `retained` contact is a second
   citation, not a substitute. This is not a style preference. In the previous corpus **67.6% of
   sentences used retained-language and 53.9% used it with no mention of what the edit spent at
   all** — a true, checkable, and almost information-free suffix, and it is the cheapest way to
   satisfy every rule in this document without saying anything. `retained` is legitimate and
   sometimes the only honest anchor (see the non-pocket aim above); a batch in which most citations
   are `retained` is not.

   **The atom you attach a contact to must be an atom of the group that changed** — or an atom
   you explicitly say is *retained*. "Redirects toward GLN97" where GLN97 contacts the far end of
   the ligand was marked as invented chemistry by every reviewer who checked it, and attributing a
   real contact to the wrong atom was measured at **29%**. Copy the row; do not reason from memory
   of which atom "ought" to be there.

2. **The typing string states the geometric criterion it applied — read it and obey it.** Do not
   carry a remembered threshold from a previous round: the H-bond geometry test was found to be
   measured at the wrong atom whenever the PROTEIN is the donor (backbone N–H, and Arg/Lys/Ser/
   Thr/Tyr/His/Asn/Gln/Trp side chains), and against an arbitrarily chosen reference neighbour. It
   has been corrected, and the row now prints the criterion and the number it used.

   Two consequences you must honour. Where a row says the geometry could **not** be determined, you
   may call it a polar contact and you may **not** call it a hydrogen bond on distance alone —
   distance cannot tell an H-bond from a clash. And where a row's own stated criterion is not met,
   the word "hydrogen bond" is not available to you however favourable the distance looks.

   Say "hydrogen bond" only where the typing supports it — in a **site-of-change** atom's
   `interaction` or its `polar partner:` line, or **in ANY A-side atom's row** (a salt bridge or H-bond the edit *changes* is often on an atom that is neither a
   site atom nor conserved — 46% of all salt bridges were in that position, which made the most
   important consequence of some edits unsayable). You will not see an analogue-side row, so there
   is no attributed-to-B route any more: the typing you cite is A's own. `polar contact, geometry
   poor` is not a hydrogen bond. Say "salt bridge" / "ion pair" only where a field says `SALT BRIDGE` — but a salt bridge
   needs no good angle, so do not reject one for poor geometry.
3. Say "covalent" only where an A-side atom's row has a `COVALENT BOND`; the same applies to
   `METAL COORDINATION`. `near MN metal` is not coordination, and `probable covalent bond` is not a
   covalent bond — it is an adduct the crystal models too long. Where the edit removes or replaces
   the atom carrying a covalent bond, saying so is usually the single most important thing you can
   say about the pair.
4. **Never** write buried, enclosed, solvent-facing, exposed or "contacts nothing" as a description
   of an atom's environment, and never assert that room exists. A chemist panel found
   "solvent-facing" false for 40% of the site atoms it was written about, because an atom with a
   measured contact is not solvent-facing. If an atom's row says `no contact within 4.0 Å` you may
   say it makes no contact **in this crystal** — that is a measurement, and a solvent-directed edit
   is a real medicinal-chemistry decision, so say so and set `intent_kind: physchem`. What you may
   not do is infer burial or exposure from anything else.
5. **Every claim is anchored in A's crystal, because A's crystal is all there is.** You are not
   shown compound B's structure, its contacts, or any measurement taken on it — deliberately, and
   it is worth knowing why. The model has only A's pocket at inference, so a label informed by B's
   crystal is one it can never learn to reproduce. An earlier corpus did show it: labellers cited
   B-side distances in good faith and the trained model went on to emit "3.45 Å" in 16 of 40
   generated rationales as a canned placeholder, against 1 of 40 in the human labels. Removing the
   data removes the failure, rather than asking you to police yourself against it.

   So: state an **aim** about where the new atoms point (rule 1c), and state a **consequence** only
   about atoms present in A (rule 1e).

   **"Retained" is now a prediction, not a measurement.** You may say a contact is expected to
   survive when the edit does not touch the atom that makes it — "the warhead's CYS38 bond is
   untouched while the edit decorates the far end" is a good and useful reasoning, and it is an
   inference from `site_of_change`, not a reading of two crystals. Phrase it as the expectation it
   is: *should hold, is untouched, is not disturbed* — never "is held in both crystals".
6. **Direction is given and you must use it. Potency is not given at all — never invent it.**
   These are two different things and conflating them is the easiest way to ruin this corpus.

   * **Direction** — which compound came first — is yours to use freely. It is what makes an
     intent sentence possible at all, and the model has it at inference, because A's pocket *is*
     the prompt. *(This reverses the previous round's rule 6, which forbade any claim of
     improvement because that corpus had no direction. This one has it.)*
   * **Potency** — IC50s, fold-changes, "more potent", "lost activity" — is **not in your packet
     and must not be in your reasoning.** You are not being asked to withhold something you can
     see; it has been removed, because the model has none of it at inference and a fold-change in
     the completion teaches it to emit confident numbers it can only invent. If you find yourself
     reaching for whether the edit *worked*, you have left the job: write what the change does to
     the pocket, not how well it turned out.

   One consequence worth stating plainly: **do not write that the edit is an improvement.** You do
   not know, nothing in the packet says, and a corpus of labels asserting that every edit helped
   teaches the model that every proposal is a good one. "Trades the 2.84 Å hinge contact for reach
   toward the LEU380 face" is a complete reasoning. "Improves binding by reaching LEU380" is not.

   If the direction itself looks wrong to you — the pocket makes far more sense read the other way
   round — say so in `notes` and set `direction_conflict: true`. Never silently reverse it. That
   flag has a bar: use it where the structure genuinely argues against the stated order, not for
   every edit whose benefit is unobvious.
7. **If the packet carries `*** ROOM PROBE CONTRADICTS THE EDIT`, do not write that there is no
   room at the growth point.** The probe measured enclosure around an atom that is already bonded,
   while compound B demonstrably adds atoms there — so the probe is wrong and the flag exists to
   stop you repeating it. It fires on 78 pairs. Note this forbids one specific claim and licenses
   nothing: rule 4 still bars every other statement about room, space or channels.
8. **Hard cap 70 words, target 40–55.** Over the cap is a REWRITE.
9. **(a)** Never build a claim on a contact whose `interaction` text contains `uncertain` — neither
   its distance nor the residue's name. It is a refinement artifact, not a measurement, and
   omitting the number does not rescue the claim. A residue that also appears in a non-uncertain
   contact may be named from that row; the pair's other contacts are always fine.
   **(b)** A row typed `polar/apolar packing` or `hydrophobic contact` is a **non-directional**
   contact. Van der Waals complementarity is real chemistry and is often the whole reason a
   compound was made, so the point is not that the row means nothing — it is that the row does not
   support a *directed* interaction. Use the verbs:

   **licensed** — packs against, sits against, lies along, fills, van der Waals contact with.
   **forbidden** — hydrogen-bonds to, pairs with, salt-bridges to, engages, picks up an interaction
   with, coordinates.

   Upgrading packing into a directed interaction is how a 3.72 Å van der Waals row became "reaches
   ARG404.NH2" in one pair of a protein where the same residue was correctly refused in another.
   **This rule is the one most at risk this round** — intent prose is built from exactly the
   forbidden verbs, and they are legal in an *aim* ("added to pick up LYS88") and illegal in a
   *consequence* ("picks up LYS88").
11. **Disclose a multi-site edit** and **refer to groups, not raw atom names.** "the pyrimidine N3"
    beats "N03", which is a name only this deposition uses.
12. **An intent must be an aim, not a restatement and not a platitude.** Two specific non-answers,
    both rejected:
    * **a restatement of the edit** — "to add a methyl group", "in order to introduce the benzyl".
      That is `what changed`, not what it was for.
    * **a property platitude with no referent** — "to improve potency", "to increase lipophilicity",
      "to extend deeper into the pocket". This is the measured failure mode of mined author prose:
      70% gestured at the pocket while naming nothing in it.

    Every intent must name a pocket feature (a residue, a subpocket, a named contact) **or** a
    specific non-pocket objective (a metabolic soft spot, a named off-target, solubility,
    permeability) — and `intent_kind` must say which.
## What you return, per pair

**The `reasoning` is the entire training target.** The model's input and output format are
unchanged from previous rounds: it is shown A's pocket and it emits a reasoning plus a SMILES.
**None of the other fields is ever shown to the model or trained on** — they are a QA column on the
label, exactly like the `verdict` and `why` fields the previous rounds carried.

They are short on purpose. Each one exists because without it a specific rule is unenforceable:

| field | the rule it makes checkable |
|---|---|
| `contacts_cited` — `ligand_atom`, `partner`, `distance_A`, `fate` | rules 1, 1b, 1e and 2. State the residue and distance **explicitly here**, do not rely on them being read out of your prose: an earlier draft of this brief mandated one citation word-order and then demonstrated another in its own examples, which would have had the checker score a perfectly compliant batch as ungrounded |
| `intent_source` (+ `intent_kind`, `intent_target`) | rule 12. `none` is a real answer and is recorded as one, so that an honest abstention is distinguishable from a confident guess — nothing downstream can separate them otherwise |
| `direction_conflict` | rule 6: separates an honest puzzle from a confabulated mechanism |

`fate` has three values. `gained` is deliberately not one of them: a gained contact has no row in
A's table by construction, so there is nothing to check it against, and rule 5 already forbids a
measured claim about what B's new atoms touch. A gain is an **aim**; record it in `intent_target`,
not here.

* **`spent`** — the contact does not survive the edit. Either the atom is gone (`CHANGED`), or the
  atom is kept but the thing that made the contact is not: a hydroxyl whose donating hydrogen is
  replaced by a methyl is `spent`, even though the oxygen is still there.
* **`retained`** — the edit does not touch the atom that makes the contact, so you expect it to
  survive. The atom must NOT appear in `site_of_change`.
* **`at_edit_site`** — the atom is **kept** and it is listed in `site_of_change`, so the edit
  happens at or next to it and its contact may be perturbed. This covers all three kept roles:
  `ATTACHMENT POINT` (new atoms hang off it), `SUBSTITUTION BOUNDARY` (its neighbour differs in B),
  and `MOVED` (it hangs off somewhere else in B). Citing it claims the contact exists and sits at
  the edit. It claims **nothing** about what any new atom touches.

  `at_growth_point` is accepted as a synonym of `at_edit_site` and means the same thing; it was the
  original name, from when only `ATTACHMENT POINT` was in view. Either value validates.

  **`at_edit_site` exists because without it a kept atom has no legal fate at all.** Any atom in
  `site_of_change` that the edit does not delete is barred from `retained` (it is listed there) and
  cannot be `spent` (it is still present and so is its contact) — so rule 1e was unsatisfiable and
  the brief pushed the labeller toward exactly the distant `retained` citation it calls the weakest
  thing you can write. This was found twice, a layer apart: first on pure-growth pairs where the
  only site atom is an `ATTACHMENT POINT`, then on pairs whose strongest anchor is a
  `SUBSTITUTION BOUNDARY` or a `MOVED` atom — which rule 1c explicitly licenses as consequence
  anchors, so the fate vocabulary had been contradicting rule 1c.

  **This is not a corner case: on 953 of 3,135 pairs (30.4%) an attachment point is the ONLY atom
  `site_of_change` offers** — no `CHANGED`, no `MOVED`, no `SUBSTITUTION BOUNDARY`. On those pairs
  there is no other A-side atom a consequence could attach to, so `at_growth_point` is your anchor
  or you have none. It is **16.9% of the crystallographic pairs and 47.8% of the paper-derived
  ones**: a paper analogue series grows a lead, while a pair mined from two depositions more often
  swaps a group, so you will meet this on nearly every second literature packet and roughly every
  sixth crystal one.

**`fate: retained` is checked against `site_of_change`, and it is the weakest thing you can write.**
It is the one fate exempt from belonging to the edited group, which makes it the path of least
resistance for anyone paid per accepted pair: pick any A-side row with a tidy number, mark it
`retained`, pass every check. Two constraints follow. The cited atom must be one the edit genuinely
does **not** touch — if `site_of_change` lists it, `retained` is false and the citation is rejected.
And rule 1e still applies: where a changed atom has a usable row, that row is your anchor and a
`retained` citation is the second one, not the first. A batch in which most citations are `retained`
is a batch that has said very little, and the chair will send it back.

```json
{
  "pair_id": "<exact, as given>",
  "analogue_smiles": "<compound B, as given — echo it so a mis-joined row is detectable>",
  "reasoning": "<one natural-language reasoning, 40-55 words, hard cap 70>",
  "changed_group": "<the group(s) that differ, named; all of them — rule 1d>",
  "intent_source": "inferred | none",
  "contacts_cited": [{"ligand_atom": "O1", "partner": "TYR158.OH", "distance_A": 2.78,
                      "fate": "spent | retained | at_edit_site"}],
  "direction_conflict": false,
  "notes": "<optional: anything that would change how we read this>"
}
```

The residue and distance in every contact you cite are machine-checked against A's table before
acceptance: **the row must exist, the distance must match to 0.01 Å, and the ligand atom must
belong to a changed group unless its `fate` is `retained`.** This is the only reason we know that
92% of the first 2,000 labels of the previous round cited a distance they were not allowed to cite
— an unchecked sentence is just prose, and we would have found out after training instead of
before. It is also why we can pay per accepted pair rather than per hour.

## What gets rejected

* A reasoning with no pocket content at all.
* A cited contact absent from the table, or whose distance does not match.
* A contact attached to an atom that did not change and is not flagged `retained`.
* A reasoning describing a different edit than the pair contains — 65% of one earlier model's
  sentences described a change its molecule did not make. Before submitting, read your reasoning
  against the two SMILES and ask: is this the difference between **these** two structures?
* An intent that is a restatement or a platitude (rule 12).
* Any protein or pocket named that is not this target.
* Over 70 words.

## Calibration

The first **5 pairs** in your batch are pairs we have already labelled. You will not be told which.
Your reasonings on those are compared with ours before the rest of the batch is accepted. This is
how we keep one labeller's standard from drifting from another's across a run this size, and it
applies to everyone, including the people who wrote this document.

**What those five contain is fixed, and it is deliberate.** They always include at least one pair
whose correct answer is `intent_source: none`, at least one whose correct `intent_kind` is **not**
`pocket`, and at least one multi-site edit. The reason is blunt: a mandatory three-part shape plus
payment per accepted pair will otherwise produce one well-formed sentence two thousand times over
— "⟨group⟩ extended to reach ⟨nearest envelope residue⟩, trading ⟨copied row⟩" satisfies every rule
in this document and tells a chemist nothing new. No rule can stop that template. A calibration set
that includes the honest exceptions is the only thing that can, because it is where you learn that
`none` and a non-pocket aim are real answers rather than failures to try hard enough.

---

# Caveat legend

The packet used to repeat each of these explanations in full on every affected row -- 12.6 MB of
prose across the corpus, 8.4 MB of it identical from pair to pair. The reasoning lives here now,
read once; the packet carries only the tag and the pair's own numbers. **A short tag is not a
weaker warning.** Every one of these exists because a labeller wrote something false without it.

This legend is deliberately shorter than the previous round's. That round disclosed 31 distinct
caveats, most of them describing ways the comparison BETWEEN two crystals could fail -- numbering
offsets, relabelled chains, renumbered cofactors, join failures, incomplete analogue tables, and a
pair-level "unlabellable" verdict whose every reason was one of those failures. Your packet contains
one crystal, so none of them can fire, and they have been removed rather than left for you to read
and discount. What remains is about compound A's own structure, and all of it can fire.

One caveat survives from that family, and the reason is worth stating because it is the rule for
anything else that might ever join it: **evidence about compound B may tell us what to WITHHOLD or
WARN you about; it may never reach this page as a measurement.** `RESIDUE IDENTITY UNVERIFIED` is
detected by comparing the two depositions, but what it asserts is purely about A's own table -- that
a row naming ILE38 may not be ILE38. A labeller seeing only A's table would cite that distance with
no idea it was in doubt, so suppressing the warning to keep the two streams symmetrical would have
been the wrong trade.

## What the two tables are

| table | what it is | what it is for |
|---|---|---|
| **input atom table** | EVERY atom of compound A against its own crystal: nearest protein atom, distance, typing | the whole pocket as A experiences it. This is your look-around -- use it to understand the site, not just the edit |
| **pocket envelope** | every residue with an atom within 8 A of A's ligand, in distance BANDS, whether or not it is any atom's nearest neighbour | where a group *could* reach. It is **not** a contact list. Use it to name the residue a new substituent grows toward, and to name an aim's target -- never as a measured interaction |

## The pocket envelope — read this before using it

The atom table samples the pocket through nearest-neighbour relationships only: each ligand atom
reports its single closest protein atom. A residue 4 Å away that happens to be nobody's nearest
neighbour therefore appears **nowhere** in it. That gap is why 24% of an earlier round of labels
named a residue the input side could not express, and the envelope closes it.

**What it is:** every residue with any atom within 8 Å of the input ligand, grouped into bands.

**What it is NOT:** a contact list. A residue at 7.5 Å touches nothing. It is somewhere a group
*could* reach, which is exactly what you need to describe where a new substituent grows — and
exactly what you must not describe as an interaction.

Two hard constraints follow, and they are both checkable:

  * You **may name** any residue in the envelope (rule 1). That is the point of it.
  * **The `<= 4.5 A` band does NOT mean "already in the atom table."** The atom table gives each
    ligand atom its single NEAREST protein atom, so a residue 4.2 A away that is nobody's nearest
    neighbour sits in that band and appears nowhere in the table — which is precisely why this
    block exists. A band is never a measured contact, in any band.
  * You **may not cite a band as a distance** (rule 1b). The bands exist so there is no decimal to
    copy. If you want to state a distance, it must come from the atom table or a conserved row.

**The flags, and why they matter.** An mmCIF holds the asymmetric unit, so a residue 8 Å away can be
a neighbouring copy in the crystal rather than part of the binding site, and nothing in the geometry
distinguishes them:

| flag | meaning | what to do |
|---|---|---|
| `(X)` | the residue is on chain X, not the ligand's own chain | real multi-chain pockets exist, so this is disclosed rather than filtered. Check whether the rest of the evidence supports a second chain — `MULTI-CHAIN POCKET` is the corroborating flag |
| `*` | a cofactor or ion, not an amino acid | these are where the cross-crystal numbering failures live. See `HETERO PARTNER RENUMBERED` |
| `~` | a chain terminus, so **probably a crystal-packing neighbour** rather than a site residue | do not build a claim on it. The corpus's `CHAIN TERMINUS CONTACT` flag says the same thing for the atom table |

A residue carrying `~`, or one in the 6.0–8.0 Å band carrying `(X)`, is the least trustworthy thing
in the packet. Treat both as "probably not really in this pocket" unless something else corroborates.

## Row tags

| tag | meaning |
|---|---|
| `[INCOMPAT: x vs y]` | both atoms are acceptors, or both donors. Geometrically a contact, chemically not a hydrogen bond. The tag says which case it is, and they are **not** symmetric: **acceptor/acceptor under 3.0 Å is ambiguous** and may be called a short polar contact, because a carboxyl/carboxylate O···O that close usually shares a proton. **Donor/donor is never a hydrogen bond at any distance** — with no acceptor there is no proton to share, and a sub-3.0 Å N–H···H–N approach is a clash or a mis-assigned tautomer. Earlier wording offered the shared-proton escape to both cases; it only ever applied to the first |
| `[SUSPECT RES xN]` | N other ligand atoms are modelled implausibly close to that residue, so its position in this crystal is unreliable even where THIS contact looks normal. Treat any claim about it as you would an uncertain row |
| `[INDEP, XXX excl]` | this atom's nearest contact would be the residue its own covalent link already describes, so the residue is excluded and the row reports the nearest INDEPENDENT contact instead |
| `[CLOSE d/sum uncertain]` | the atoms are closer than the van der Waals sum by more than the disclosure threshold: a refinement artifact, not a measurement. Do not quote the distance and do not name the residue on this row alone |
| `[SHORT d/min uncertain]` | a metal coordination distance shorter than any real one for that metal |
| `[d vs ideal, NOT citable]` | a stretched adduct the crystal models too long to call a covalent bond |

## Pair-level flags (`***`)

| flag | meaning |
|---|---|
| `TWO TRANSFORMATIONS` | the edited atoms form separate groups far apart in the molecule, and the flag prints how many groups and how many bonds apart they are. Describe the change with the larger pocket consequence **and** say the molecule changed in more than one place -- rules 1d and 11 |
| `STEREO` | a stereocentre is inverted, destroyed, created, or incomparable. An atom that survives an inverted centre is the same ATOM, not the same geometry, so do not describe its contact as undisturbed |
| `SYMMETRY` | graph-equivalent atoms (sulfonyl or carboxylate oxygens, CF3 fluorines, phosphate oxygens, equivalent ring positions) are mapped arbitrarily. A `site_of_change` row saying one of them moved may be a relabelling, not motion |
| `MULTI-CHAIN POCKET` | the ligand touches more than one protein chain. A minority chain may be a second lattice copy, a biological dimer, or a bound peptide -- the evidence cannot tell you which |
| `CHAIN TERMINUS CONTACT` | contact to a chain end, usually a neighbouring crystal copy rather than pocket wall. Do not build a claim on it |
| `NO ATTACHMENT POINT FOUND` | the mapper could not identify which kept atom the new group hangs off. Do not assert where the new group sits relative to the old one |
| `RESIDUE IDENTITY UNVERIFIED -- <RES>` | the numbering of that one residue in this deposition could not be confirmed, so a row above naming it may not be the residue it claims to be. **Do not anchor a reasoning on it** -- not its distance and not its name. Every other row in the table is unaffected, so this forbids one row rather than condemning the pair. 39 pairs, 1.2 residues each, and they are ordinary citable residues (ILE38, MG302, MN502) rather than exotica, which is exactly why it needs saying: nothing else on the page would warn you |


---

# Changelog

Changes are recorded here as changes to the contract, stated impersonally. They are deliberately
**not** attributed to who found them or to what any labeller wrote: this round's primary new
measurement is whether two chemists independently infer the same aim, and a changelog saying "two
labellers both hit X" carries one labeller's reading into the other's context. A labeller flagged
that this file had become exactly such a side channel, which is the kind of thing only someone
reading it mid-task would notice.

**v10 — 2026-10-27**
* `fate` is now defined against every `site_of_change` role rather than one at a time.
  **`at_edit_site`** replaces and subsumes `at_growth_point` (which still validates as a synonym):
  it covers `ATTACHMENT POINT`, `SUBSTITUTION BOUNDARY` and `MOVED` — every kept atom the edit
  happens at. Without it a boundary or moved atom had no legal fate, which contradicted rule 1c's
  explicit licensing of those atoms as consequence anchors. Reported from a full 120-pair batch on
  roughly 16 pairs, after the pilot had found the same gap one role earlier.
* `spent` now explicitly covers a kept atom whose contact is destroyed by what replaces it — a
  hydroxyl whose donating hydrogen becomes a methyl is `spent`, though the oxygen remains.

**v9 — 2026-10-27**
* Corrected the pure-growth figure to the set where rule 1e genuinely has no alternative: an
  attachment point and no `CHANGED`, `MOVED` or `SUBSTITUTION BOUNDARY` atom. 953 of 3,135 (30.4%),
  split 16.9% crystal / 47.8% literature. The previous 35.0% counted pairs that also carry a
  `MOVED` atom, which can carry a consequence perfectly well, so it overstated the problem.

**v8 — 2026-10-27**
* Rule 7 is restored as a live rule. v7 stated that the room probe and its flag were "no longer in
  the packet at all". That was wrong: the per-pair caveat `*** ROOM PROBE CONTRADICTS THE EDIT` is
  on 78 pages, and on those it is the only thing telling a labeller that a measurement in their own
  packet is mistaken. What was removed is the redundant `room_contradicts_edit: True/False` status
  line, which duplicated the caveat and was printed on one pair source and not the other because of
  a record-schema difference, not a chemical one. The earlier note that the probe "runs on only one
  source" was also wrong — it runs on compound A's crystal, which every pair in this corpus has.

**v7 — 2026-10-27**
* Rule 1c's three-step test now admits `ATTACHMENT POINT` atoms, which it had omitted. The test
  predated `fate: at_growth_point` and the two contradicted each other: the enum invited a citation
  on an attachment point while the test forbade a consequence about it. The principle is unchanged
  and now stated directly — the test is about whether the atom exists in compound A, and the only
  atoms that fail are ones the edit adds.
* Stated that where an attachment point has no row at all (its atom is in `NOTHING WITHIN 4.0 Å`),
  a distant `retained` citation is the correct anchor, and that saying the changed atom contacts
  nothing in this crystal is itself a measurement worth writing.
* Changelog entries are now impersonal, for the reason given above this list.

**v6 — 2026-10-27**
* Removed the room probe's `room_contradicts_edit` line from every packet, and its flag from this
  legend. It was printed on all 1,762 crystal pages and none of the 1,373 literature ones, because
  of a record-schema difference between the two builders — so its presence identified a pair's
  provenance on 100% of the corpus. It duplicated a caveat that states the same fact with its
  reasoning attached, so nothing was lost. Found by the packet QA gate looking for provenance
  oracles rather than for leaks. (The reason first recorded here — that the probe runs on only one
  source — was wrong; see v8. It runs on compound A's crystal, which every pair has.)
* `fate` gains **`at_growth_point`**. Without it a pure-growth edit had no legal anchor: the only
  site-of-change atom is an attachment point, which is neither `spent` (it is kept) nor eligible
  for `retained` (it is in `site_of_change`). See v9 for the corrected population figure; the
  figure first recorded here was superseded twice.
* Stated explicitly that `contacts_cited[].distance_A` is always required even where the prose must
  carry no figure. Both pilot labellers flagged the ambiguity, and each resolved it correctly by
  inference, which is not something to rely on across eighty agents.
* `intent_kind` takes a primary and an optional secondary value; two aims at once is the common
  case, not an edge one.
* Added the `RESIDUE IDENTITY UNVERIFIED -- <RES>` caveat to the pair-flag legend (39 pairs). It is
  the one cross-crystal caveat that survives withholding compound B, because what it asserts is
  about A's own table.
* Rule 1d: noted that only about half of `site_of_change` atoms are `CHANGED` — attachment points
  and substitution boundaries are kept atoms and do not each need a clause — plus corpus
  calibration for how often a pair is genuinely multi-group.
