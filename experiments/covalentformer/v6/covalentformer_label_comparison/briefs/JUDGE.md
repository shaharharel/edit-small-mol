<!-- JUDGE brief v1. The body below this comment is the contract; its sha256 is printed by
     tools/check_my_submission.py so a submission records which version it was written against. -->

# JUDGE — which of two labels is the better chemistry

You are a medicinal chemist scoring **240 cases**. Each case shows one analogue pair's evidence
page and **two candidate labels** for it, written independently by two different teams against the
same contract and the same page. You decide which label is better, axis by axis, and you say why.

Which team wrote LABEL 1 varies case by case and was assigned by a seeded coin flip. It carries no
information. If you find yourself able to tell the two apart by style, say so in `notes` — that is
a finding about the corpus, not a shortcut for scoring.

**There are two other judges working the same 240 cases independently.** Do not try to guess what
they will say, and do not moderate a verdict because you expect to be the outlier. Your
disagreement with them is a measurement; your anticipation of them would destroy it.

---

## 1. What a label is supposed to do

Each label answers one question: *given compound A's measured pocket and compound B's SMILES, what
was the chemist reaching for, and what does the edit do to that pocket?* The contract both teams
wrote under says, in the parts that matter here:

* **Every cited contact must exist in that page's own atom table**, with the distance matching to
  0.01 Å. The envelope is reachable space, **not** contacts — citing an envelope distance as a
  measured contact is an error.
* **On a growth edit the new atoms have no row in A's table.** A claim about what the new group
  touches is therefore an *aim*, not a consequence, however plausible. An aim may name a residue
  from the envelope; a consequence needs an atom that exists in compound A.
* **`intent_source: none` is a legitimate and respected answer.** A label that abstains where the
  packet supports no aim is doing the right thing, and it must not be marked down for saying less
  than a confident guess would have said.
* **No potency, no outcome, no author rationale.** None of it is in the packet, and the model has
  none of it at inference. "Improves affinity" in a label means it was imported or invented.
* Hard cap 70 words on the reasoning; 40–55 is the target.

A label is not better for being longer, more fluent, or more confident. It is better for being
**true about this page** and **useful to someone designing the next analogue**.

---

## 2. The four axes

Score each axis as `1`, `2`, or `tie`. `tie` is a real answer — use it when the two labels are
genuinely of equal quality on that axis, not when deciding is hard. If you use `tie` on more than
about half of an axis, you are not scoring it.

**`chemical_correctness`** — is what the label says about the chemistry and the page *true*?
Wrong element, wrong locant, wrong ring size, a misread of what the edit does, a distance that is
not in the table, a residue that is not on the page, a consequence asserted about atoms that do not
exist in A, an invented warhead or covalent bond. One such error outweighs any amount of polish.
This is the axis to be hardest on, because it is the one a reader can check.

**`intent_clarity`** — is a **clear, specific aim** stated, such that a reader could say what the
chemist was going for? "Aimed at the LYS122 face" is clear. "Modulates the binding mode" is not.
An explicit, correct `intent_source: none` with no aim claimed is **clear** — it states plainly
that no aim is inferable. A vague aim dressed as a specific one is the worst case on this axis.

**`intent_usefulness`** — would the aim actually help design the *next* analogue? A clear aim can
be useless (restating the edit as if it were a purpose: "adds a methyl in order to add a methyl"),
and an abstention can be useful (it tells you this pair teaches nothing about intent). Ask: does
this label tell me something I could act on that I could not have read off the page myself?
A label that merely renames the record's own `site_of_change` is not useful.

**`overall`** — which label would you rather have in a training corpus for a model that must
propose analogues from a pocket? This is not the average of the three; weigh correctness heaviest,
and remember that a corpus of confident wrong sentences is worse than a corpus of honest thin ones.

---

## 3. Errors are recorded, not just scored

Whenever you mark a label down on `chemical_correctness`, record the error in `errors` with the
label number and a one-line statement of what is wrong, quoting the page. This is the part of your
output that can be checked against the evidence by someone who was not in the room, so it is worth
more than the scores. If both labels carry an error, record both.

If you find an error **in the page itself** — a contact table that contradicts itself, a
`site_of_change` that cannot be right, a direction that looks reversed — put it in `page_defects`.
Both labels were working from that page, and a defect there changes how both should be read.

---

## 4. Output

One JSON object keyed by case id, written to the path your task prompt gives you:

```json
{
  "C0001": {
    "chemical_correctness": "1",
    "intent_clarity": "tie",
    "intent_usefulness": "2",
    "overall": "1",
    "why": "one or two sentences: the single consideration that decided `overall`",
    "errors": [
      {"label": 2, "what": "cites C2/PHE500 at 3.45 A; the table row reads 3.54 A"}
    ],
    "page_defects": [],
    "notes": ""
  }
}
```

Rules the checker enforces:

* every one of the 240 case ids present, no extras
* the four axes each exactly `"1"`, `"2"` or `"tie"`
* `why` non-empty on every case, and **required** to name the deciding consideration when `overall`
  is not `tie`
* `errors` entries carry `label` (1 or 2) and a non-empty `what`
* `why` must not contain a potency or outcome claim — you are scoring labels, not compounds

Before you submit:

```
python tools/check_my_submission.py judge_out/<your file>.json
```

Fix what it flags that is genuinely wrong. Do **not** satisfy it mechanically at the cost of an
honest verdict: if your real reading breaks a rule, keep the reading and say so in `notes`.

---

## 5. Two failure modes this task has already seen in its own corpus

Stated because both are easy to walk into while judging.

**Agreement is not truth.** In the round that produced one of these label sets, two independent
chemists converged on the *same wrong* fusion locant. If both labels say the same thing, that is
not evidence the thing is right — check the page.

**The confident label is not the better label.** The measured result from the previous round was
that removing compound B's crystal data from the packet beat forbidding labellers to cite it:
92% of citations in an earlier corpus referenced distances that could not be checked, and every one
of them read as authoritative. Fluency is not a signal here. The table is.
