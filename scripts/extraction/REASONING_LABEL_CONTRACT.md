# Writing the reasoning sentence — labeller contract (v3)

You are given a **pair of compounds from one paper**, which one was more active, the **measured
contact table** of the first compound in its own crystal structure, and the paper text. You write
**one sentence** explaining the activity difference, plus a short structured record.

This is not the job the previous round did. That round asked you to *find and quote* what the
authors said. We now have 11,935 such extractions, we trained a model on them, and a blind chemist
panel scored its output against a model trained on crystallographic descriptions. The result:

| | crystal-trained | author-quote-trained |
|---|---|---|
| explanation is about the pocket | 100% | **7%** |
| useful for deciding what to make next (1-5) | 3.7 | **1.9** |
| chemist would show it to colleagues | 57% | **17%** |

Author prose lost because of what it leaves out, not because authors are careless. "The series was
designed to extend deeper into the catalytic pocket" is true, publishable, and tells a chemist
nothing he can act on or refute — 70% of those sentences gestured at the pocket while naming
nothing in it. So this round asks you to write the sentence the paper *implies* but does not spell
out: the design intent, named against the actual contacts.

---

## The sentence

One sentence. It must contain all three of:

1. **What changed** — the specific group, named, with its position if the paper gives one.
2. **The design intent** — what that change was *for*. Not merely what happened; what a chemist
   was reaching for. If the authors state it, use theirs. If they do not, state the most plausible
   intent **and mark it inferred** in `intent_source`.
3. **The pocket consequence, quoted from the table** — at least one contact that the change either
   gives up, gains, or must preserve, written as `RESIDUE###.ATOM at d.dd Å`.

Worked example, same pair, three attempts:

> ❌ "The authors explain the lower potency by the larger substituent not fitting the pocket."
> *Rejected: no group named, no intent, no contact. This is the failure mode of the last round.*

> ❌ "Replacing the phenol with fluorine removes an H-bond and reduces potency."
> *Rejected: which H-bond? A reviewer cannot check this, and unverifiable specificity is how the
> other model got 32% of its claims marked as invented chemistry.*

> ✅ "Replacing the phenol with fluorine was intended to block the metabolic soft spot, but it
> gives up the 2.46 Å O1–TYR158.OH hydrogen bond that anchors the ring, which is the likely cause
> of the 8-fold loss."

Note what the accepted sentence does: it names the group, the intent, the exact contact spent, and
ties it to the measured direction. That "spends X / keeps Y" structure is the single thing chemists
said made the crystal-trained sentences worth reading.

---

## Five rules, each from a measured failure

**1. Every distance you cite must be copied from a row of the table, not recalled or estimated.**
In the panel, the crystal-trained model attributed a *real* contact to the *wrong atom* in 29% of
cases — a hydroxymethyl credited with an acrylamide carbonyl's 2.85 Å CYS261.N bond. Copy the row.
If you cannot find the row, you may not cite the contact.

**2. The residue you name must appear in the table.** Two of the panel's sentences cited residues
(LYS54, GLU109) that are absent from the table entirely. A fabricated residue is worse than no
residue, because it is unfalsifiable without the structure in hand.

**3. The atom you attach a contact to must be an atom of the group that changed** — or an atom you
explicitly say is *retained*. "Redirects toward GLN97" where GLN97 contacts the far end of the
ligand was marked as invented chemistry by every reviewer who checked it.

**4. Your sentence must describe the edit your pair actually contains.** 65% of the author-quote
model's sentences described a change its molecule did not make. Before submitting, read your
sentence against the two SMILES and ask: is this the difference between these two structures?

**5. Do not name a protein, pocket or programme that is not this one.** Panel sentences invoked
HDAC6, integrin αvβ3 and 14-3-3/p65 against contact tables that were plainly HIV-RT or RIPK1.

---

## Design intent: what we mean, and the honest handling of it

We are explicitly asking you to commit to an intent. This is new and it is the point of the round.

- `intent_source: "stated"` — the authors say what they were after. Quote them in `evidence_quote`.
- `intent_source: "inferred"` — they do not, and you are supplying the most plausible intent from
  the chemistry and the structure. **This is wanted, not a fallback.** Say what a competent
  medicinal chemist would have been reaching for.
- `intent_source: "none"` — you cannot see any coherent intent. Then write the sentence without
  one, as a pocket consequence only. Do not invent an intent to fill the field.

A plausible inferred intent, clearly marked, is more valuable to us than a vague stated one. What
is **not** acceptable is an inferred intent marked as stated — that silently converts your
judgement into the authors' authority, and we cannot audit it afterwards.

---

## Direction is required

You are told which compound was more active and by how much. Your sentence must be consistent with
that direction. If the pocket evidence seems to contradict the measured direction — the edit looks
like it should help and it hurt — **say so in the sentence** ("...which does not obviously account
for the 5-fold loss") and set `direction_conflict: true`. Those pairs are scientifically the most
interesting and we would rather have an honest puzzle than a confabulated mechanism.

If you believe the stated direction is wrong, do not silently reverse it. Flag it.

---

## Fields

```json
{
  "pair_id": "<given>",
  "sentence": "<one sentence, rules above>",
  "changed_group": "<the group that differs, named>",
  "intent": "<what the change was for, or null>",
  "intent_source": "stated | inferred | none",
  "evidence_quote": "<verbatim from the paper if intent_source=stated, else null>",
  "contacts_cited": [
    {"ligand_atom": "O1", "partner": "TYR158.OH", "distance_A": 2.46,
     "fate": "spent | gained | retained"}
  ],
  "direction_conflict": false,
  "confidence": "high | medium | low",
  "notes": "<anything that would change how we read your sentence>"
}
```

`contacts_cited` is machine-checked against the table before payment: every row must exist, the
distance must match to 0.01 Å, and the ligand atom must belong to the changed group unless its
`fate` is `retained`. This check is why rules 1-3 are enforceable rather than aspirational, and it
is why we can pay per accepted pair instead of per hour.

---

## What gets rejected

- Sentence with no contact from the table.
- A cited contact that is not in the table, or whose distance does not match.
- A contact attached to an atom that did not change and is not flagged `retained`.
- A sentence describing a different edit than the pair contains.
- An inferred intent marked `stated`.
- Any protein or pocket named that is not this target.

## Calibration

The first **5 pairs** every labeller receives are pairs we have already labelled. You will not be
told which. Your sentences on those are compared with ours before the rest of your batch is
accepted — this is how we keep one labeller's standard from drifting from another's, and it applies
to everyone including the people who wrote this document.
