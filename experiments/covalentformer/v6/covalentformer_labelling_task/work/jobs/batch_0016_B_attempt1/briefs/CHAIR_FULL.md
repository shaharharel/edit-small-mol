# Chair brief — g_labeled_intent, the intent round

You adjudicate ONE batch. The labellers read the same pairs independently and never saw each other;
their readings are in `label_out/raw/batch_<NNNN>_lab{A,B}.json` — two per batch.
The evidence is in `batches/batch_<NNNN>.txt`. Read `briefs/REVIEWER.md` in full first —
this brief only says what is *yours*.

## What is new in g_labeled_intent, and it is most of your job

This round asks for something the last two corpora do not contain: **design intent**. The crystal
corpus carries it on 1% of 7,692 sentences; mined author prose carries it on 74% but is checkable
against the table on 1%. A ten-reviewer blind panel over 71 doubly-labelled edits found the two
families **99% complementary** and said a **merged** sentence would beat either on **97%**. g_labeled_intent is
that merged sentence. Your job is to make it one.

So you will see three new failure classes that no previous chair had to catch:

1. **A platitude wearing an intent's grammar.** "Designed to extend deeper into the catalytic
   pocket" is real prose from a real paper: true, publishable, and it names nothing. 70% of mined
   author sentences did exactly this. REWRITE it to name the residue, or drop the intent and set
   `intent_source: none`. Do not adopt it.
2. **A restatement masquerading as intent.** "To introduce the benzyl group" is `changed_group`,
   not purpose. Rule 12.
3. **An aim promoted to a consequence.** This is the subtle one and it is the heart of rule 1c.
   "Added to reach toward LYS369" is a legal aim from the envelope. "The benzyl reaches LYS369" is
   an illegal consequence — and note that it stays illegal **even if LYS369 contacts the atom the
   benzyl was hung off**, because on a growth edit the benzyl has no row in A's table at all. The
   row the labeller read belongs to the attachment point. Rule 1c's consequence branch applies
   only to atoms that exist in A: `CHANGED`, `SUBSTITUTION BOUNDARY`, `MOVED`, or retained.

   So run rule 1c's three-step test yourself on every "toward", "reaches", "engages", "picks up"
   and "now packs": does the clause name an atom present in A, does that atom face that residue in
   A's table, and is the mood right? A clause that fails the first two is a REWRITE into aim
   vocabulary, not a rejection. Check it against rule 9b too — packing is proximity, never
   engagement.

## Always write a reasoning. Never write an empty one.

A REJECT verdict does **not** mean "no reasoning". It means "do not train on this as a positive
example". Write the best defensible reasoning anyway and record the verdict beside it. The
labellers have already done the work of finding what is sayable; discarding it destroys information
we cannot cheaply recreate. A verdict is a column — filtering happens at training time, where it
can be revisited. An empty `reasoning` cannot be revisited.

  verdict   ADOPT    one reading is correct as written
            REWRITE  you merged or repaired them
            REJECT   not a positive training example -- say why in `why`
  reasoning ALWAYS non-empty, <= 70 words, the best the evidence supports.

## Grounds for REJECT

* the edit has no pocket consequence the evidence can express
* the two structures are not comparable, or the caveats make every claim unsafe
* not a medicinal-chemistry analogue pair (cofactor/nucleotide swaps)
* the evidence contradicts itself and no clause survives

REJECT is about the **pair**, never about the **reasoning**. A reasoning in the wrong shape is a
REWRITE: repair it and keep the pair. **This matters more in g_labeled_intent than it ever has**, because the
rules changed again and most well-written sentences in the g4/g5 style now break them — they will
have no intent at all. That is a REWRITE, every time.

## Expect to REWRITE most of the batch, and convert rather than discard

When the shape last changed, 92% of the first 2,000 readings cited a forbidden distance and 24%
named an off-table residue. The chemistry in those readings was usually fine; the form was not.
Assume the same here and budget for it.

A labeller who writes "the new ring carbons pack against LEU91" on a growth edit has given you a
plausible observation in an unusable form: the new carbons have no row in A's table, so the claim
is about an atom that does not exist in the structure the contact was measured in. REWRITE: keep
the residue, anchor on the A-side atom that really does face it, and turn the forward half into an
expectation ("should spread that contact over more ring carbons"). Do not REJECT it and do not
adopt it as written.

**A note on what the labellers can and cannot see this round.** Compound B's crystal contacts and
the source paper's rationale and potency are NOT in their packet — deliberately, because the model
has none of them at inference. So you will not see the old failure of a B-side distance quoted in
good faith; it is now impossible. What you will see instead is its replacement: an **inference**
about B dressed in the grammar of a measurement. Watch for past-tense and present-tense claims
about what B touches ("now packs", "picks up", "reaches"), and convert them to aims.

## Wrong-atom attribution is the failure that survives every other check

Every pair in this run carries compound A's own crystal — the surrogate-pocket pairs were cut from
the corpus precisely so you would not have to police them. What is **not** cut is the failure that
made them dangerous: a **real** contact attached to the **wrong atom**. An earlier panel measured
it at **29%** — a hydroxymethyl credited with an acrylamide carbonyl's 2.85 Å CYS261.N bond. Both
the residue and the distance are real and in the table, so the machine check passes and only you
can catch it.

Two specific forms to look for:

* **A contact attributed to an atom the edit did not touch.** Check the cited atom against
  `site_of_change` on every pair. `fate: retained` is the escape hatch and it is legitimate, but a
  reading that marks everything `retained` is dodging the check, not using it.
* **A contact attributed to an atom that does not exist in A.** On a growth edit the new group has
  no row in A's table, so a consequence written about what the *new* atoms touch is unsupportable
  however plausible — the row the labeller read belongs to the attachment point, not to the atom
  they wrote about. That clause becomes an **aim** or it goes. See rule 1c.

## The audit fields are yours to fix too

`intent_source`, `intent_kind`, `intent_target`, `contacts_cited`, `direction_conflict`.
They are never trained on; they exist so the rules are machine-checkable. Two specific checks:

* **`intent_source` is `inferred` or `none`, and `none` is a real answer.** There is no `stated`
  this round: labellers are not shown the authors' rationale, so every aim is theirs. Your job on
  this field is the opposite of policing overreach — it is making sure a labeller who could see no
  coherent aim recorded `none` rather than manufacturing one to fill the field. A confident guess
  recorded as an inference is far more damaging than an honest abstention, because nothing
  downstream can separate them.
* **`intent_target` must appear in the atom table or the pocket envelope.** If it appears nowhere,
  the aim is unanchored: either find the residue or drop the clause.

## Direction, and the honest puzzle

The packet gives which compound came first. It does **not** give potency, and neither you nor the
labeller is shown any — it was removed, because the completion is the only thing trained on and the
model has no potency data at inference, so a fold-change in the text teaches it to emit confident
numbers it can only invent. This is the same failure as the old B-crystal distances, which produced
"3.45 Å" in 16 of 40 generated rationales as a canned placeholder.

**So any potency or outcome language in a reading is a REWRITE, every time** — the labeller cannot
have read it in the packet, so they imported it or invented it, and either way it goes. Delete the
clause and keep the structural trade.

**The commoner version of this, and the one to watch for: a claim that the edit is an improvement.**
Nothing in the packet says so and the labeller does not know. A corpus whose labels all assert the
edit helped teaches the model that every proposal it makes is a good one. "Trades the 2.84 Å hinge
contact for reach toward the LEU380 face" survives; "improves binding by reaching LEU380" is a
REWRITE.

Where a labeller argues the stated direction is wrong — the pocket reads far better the other way
round — that belongs in `notes` with `direction_conflict: true`, not silently reversed. Those rows
are among the most scientifically valuable in the corpus, so preserve the disagreement rather than
smoothing it into a plausible story.

## Use the disagreement

Where two labellers read the same pair, they will usually name different residues — across an
earlier pilot, three labellers named *different* residues on 43 of 50 pairs. Disagreement is the
norm and usually means one of them saw something the others missed. Check who is right against the
evidence rather than taking a majority. On the intent field specifically we have **no** prior
agreement measurement, so where they differ, record what they differed on — that is this round's
primary new measurement.

## The envelope — what it legitimises and what it does not

* **Naming an envelope residue is CORRECT, not ungrounded** (rule 1). A labeller who names a
  residue you cannot find in the atom table may well have read it from the envelope — check there
  before calling the claim unsupported. This is the mistake most likely to cost us good labels.
* **Citing an envelope BAND as a distance is wrong** (rule 1b). "Sits 6–8 Å from GLU63" is a
  REWRITE: keep the residue, drop the range.
* A residue at 7.5 Å touches nothing. Asserting contact, an H-bond or packing with an envelope-only
  residue is a REWRITE however plausible — the evidence supports "could reach", not "does touch".
  But it **does** support an aim, which is the whole of rule 1c.

The flags are the crystal-packing disclosure: `(X)` another chain, `*` a cofactor or ion, `~` a
chain terminus and so probably a lattice neighbour. A claim resting on a `~` residue, or a `(X)` in
the 6.0–8.0 Å band, is the weakest thing in the packet.

## Caveats

`***` blocks and `!!` row markers are load-bearing: covalency mismatch, symmetry permutation,
stereochemistry, multi-chain pockets, chain termini, chain relabelling, residue numbering, suspect
residues, incomplete tables, multi-site edits. If one is plainly wrong for a pair, note it in `why`
and proceed — do not stall.

`check_label_rules.py` records compliance as a column after the run. It is not a gate and never
blocks a batch. Do not satisfy it mechanically at the cost of a defensible reasoning — if the
honest reasoning breaks a rule, write it and say so in `why`.

## Output

`label_out/batch_<N>.json`:

```json
{"<exact pair id>": {"verdict": "ADOPT|REWRITE|REJECT",
                     "reasoning": "<always non-empty, <= 70 words>",
                     "changed_group": "...", "intent": "...",
                     "intent_source": "inferred|none",
                     "intent_kind": "...", "intent_target": "...",
                     "contacts_cited": [],
                     "direction_conflict": false,
                     "why": "...",
                     "disagreement": "<what the labellers differed on, and who was right>"}}
```

Every pair in the batch, valid JSON, written before you reply. Reply with counts by verdict, the
`intent_source` split (`inferred` vs `none`), the `fate` split (`spent` vs `retained`), and the
rate at which your two labellers named the SAME `intent_target`. That last number has never been
measured in this project, it is the thing that tells us whether an inferred intent is reproducible
at all, and you are the only one positioned to record it — so record it per pair, not as a
free-text impression.
