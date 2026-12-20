# Walkthrough of the worked example

Open `answer_doc_30775.json` beside this page. It is a real, complete, accepted submission: the
checker in `tools/` reports **zero errors** on it.

It is worth studying closely, because its three episodes are the three situations people find
hardest — and in two of them the right answer is to record *less* than you might expect.

The paper is a Src-inhibitor series: 55 new compounds across several sub-series, assayed for
antiproliferative activity against two carcinoma cell lines.

---

## Episode 0 — an objective, and no pairs at all

```
objective    "Obtain further inhibitors of c-Src phosphorylation that are antiproliferative
              against the A431 epidermoid and 8701-BC breast carcinoma cell lines."
quote        "Results on both A431 and 8701-BC cells prompted us to design ..."
hypothesis   null
strategy     null
pair_changes []
```

The authors clearly state what they were trying to achieve, so the objective is recorded with the
sentence that states it.

**But no pair is recorded**, and the submission says why:

> *the authors state a series objective but establish no parent. PP2 is used only as a
> reference/comparator ("PP2 was used as a reference compound"), never as a compound whose
> properties motivated a specific analogue*

This is the key move. There is a real objective here, and there are 55 real compounds — but the
objective is attached to **the series as a whole**, not to any particular change from one compound
to another. The reference compound is a yardstick, not a starting point.

It is tempting to pick the reference compound as the parent and record 55 pairs against it. **That
would be inventing a design decision the authors never made.** The honest record is: objective yes,
pairs no, and a note saying exactly why.

Note also that `hypothesis` and `strategy` are `null`. The authors did not state either. Leaving
them empty is correct, and it is not a deficiency in the record.

---

## Episode 1 — seven pairs, and no reasoning whatsoever

This episode records **seven real pair changes** and not one reasoning field. Its note says:

> *the authors state the conversion only as a synthetic operation and give no objective, hypothesis
> or strategy for it.*

Here is the first pair:

```
before              "1f"
after               "3c"
change_quote        "A number of thiomethyl derivatives 1 and thioethyl derivatives 2 were
                     treated with an excess of DBU ... at 90 °C for 4 h to give the cor..."
change_quote_kind   "verbatim_prose"
pair_basis          "systematic"
pair_evidence       "prose_names_pair"
relationship_type   "synthetic_relationship"
intent_pair_link    "unsupported"
```

Look at `intent_pair_link: "unsupported"` and `relationship_type: "synthetic_relationship"`. Together
they say: *these two compounds are genuinely related, and the relationship is that one was made from
the other — not that one was designed to improve on the other.*

A synthetic step is not a design decision. The compounds are related because of how they were made,
and the paper offers no reason why this product should be better than its precursor. Recording that
honestly — the pair, with the intent marked unsupported — is far more useful to us than attaching
the paper's general objective to it.

The `note` on this pair is also worth reading. It explains that the describing sentence names the
product side only inside a range (`3a-e`) and the parent side only as a subclass
(*"thiomethyl derivatives 1"*), which is why the pair is `systematic` rather than `explicit`:

> the authors never say "1f gave 3c" in those words; the assignment follows from the series
> definitions.

That is the kind of note that lets a later reader judge the record without re-reading the paper.

---

## Episode 2 — a hypothesis attached to nothing

```
hypothesis     "Full occupancy of the two hydrophobic regions of the Src ATP site seemed to the
                authors to be crucial for activity, and they suggest that a hydrophilic side
                chain ..."
basis          "model"
intent_class   "author_interpretation"
pair_changes   []
```

A genuine, specific, structural hypothesis — and **no pairs**, because:

> *The modelling claim is attached to no compound pair the authors state. ... series 5, 6 and 7 are
> parallel branches made from three different starting materials*

The authors reason about *why* a hydrophilic side chain should matter, but they never compare a
compound that has one against an otherwise-identical compound that does not. The series are parallel
branches, not a matched comparison.

So the hypothesis is recorded, where it belongs, at the episode level — and it is not forced onto a
pair that would misrepresent it. `intent_class: author_interpretation` marks it as the authors'
reading rather than a prospective design claim.

---

## An outcome, field by field

```
endpoint                   "Antiproliferative IC50, A431 cells"
value_before               "38.4 ± 0.8"
value_after                "49.8 ± 0.7"
units                      "µM"
observed_direction         "increase"
observed_direction_basis   "measured_values"
desired_direction          "decrease"
objective_met              null
source                     "table"
table_id                   "Table 1"
column                     "A431 (under the IC50 (µM)c heade..."
```

Several things here are deliberate:

- **The values are as printed**, error bars and all. Not rounded, not averaged, not stripped to
  `38.4`. The `±` is part of what the paper reported.
- **`observed_direction` is `increase`** — the number went from 38.4 to 49.8. It went up.
- **`desired_direction` is `decrease`** — on an IC50, the chemists wanted a *smaller* number.

  So this pair got **worse**. Those two fields disagreeing is not an error; it is the record
  correctly describing a modification that did not work. Unsuccessful experiments are part of what
  we are collecting, and they are recorded exactly like successful ones.
- **`observed_direction_basis` is `measured_values`** — the direction comes from the numbers, not
  from a sentence. If the paper had only said "slightly less active", the basis would be
  `author_qualitative` and `direction_quote` would carry those words.
- **`objective_met` is `null`** — the authors did not pass judgement on this particular pair. Had
  they written "no improvement was seen", that sentence would go here, **not** into
  `observed_direction`.
- **`units` is `µM`, taken from the column header**, and `column` records which column, so the unit
  can be checked later.

---

## What to take from this example

Of the three episodes, **one has pairs and no reasoning, and two have reasoning and no pairs.** Only
seven pair changes came out of a paper describing 55 compounds.

That is not a thin extraction. It is an accurate one. The paper simply does not state a design
rationale for most of what it reports, and the record says so rather than filling the space.

If your own submissions look like this — some episodes empty where the paper is silent, notes
explaining why a tempting pair was not recorded, unsuccessful changes recorded as plainly as
successful ones — you are doing the task right.
