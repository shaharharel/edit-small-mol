# Qualification exercise

**Before you are assigned paid work, you must complete this exercise.** It takes about 90 minutes.

Every item below is taken from a **real record on a real paper**, and every "correct" answer has been
independently verified against the source PDF by a reader who did not produce the record. Nothing here
is invented, and nothing here is a trick question: these are the twelve mistakes that actually
happened, in the proportions they actually happened in.

## How it is scored

- **Items S1–S12 are scored.** For each, give the value you would record **and one sentence of
  reasoning**. The reasoning is scored too: the right answer for the wrong reason does not pass, because
  the reason is what transfers to the next paper.
- **Items C1–C3 are not scored.** They are calibration items on judgements where two careful,
  well-qualified readers genuinely divide. We ask for your reading and your reasoning so we can
  discuss it with you. There is no penalty for either answer; there is a penalty for not engaging
  with the tension.
- **To pass you need 10 of 12, and you must get S1, S3, S4, S8(d) and S9 right.** Those are the
  "silently wrong" classes — a record that fails one of them is plausible, passes every automated
  check we have, and is scientifically false. They are the reason this exercise exists. S8(d) and S9
  are there for the same reason as each other: both ask whether you would write something plausible
  into a field that nobody can check.

Read the Rules document and the Vocabulary reference before you start. You may consult both while you
work; this is an exercise in applying the rules, not in memorising them.

---

## S1 — Whose decision is it?

A paper on carbonic-anhydrase inhibitors (10.1021/jm0108202). The authors synthesise sulfonamide
conjugates and then make metal complexes of them, with their own preparations given in the
Experimental section. The sentence motivating the complexes reads:

> "Furthermore, metal complexes of such derivatives were also obtained **because it was recently shown
> that** [the metal complexes of a related sulfonamide were more effective than the parent]."

The record sets `source_remove: reported`, with the note: *"reported, because the expectation is taken
wholesale from earlier work."*

**(a)** What is the correct `source_remove` value?
**(b)** Which field, with which value, carries the fact that the expectation came from earlier
literature?
**(c)** The record's reasoning text contains no phrase such as "the authors of ref 26 reasoned". Under
the attribution rules, is that consistent with the value the record chose? What does the inconsistency
tell you?

---

## S2 — Whose decision is it (second shape)?

A paper reporting fourteen compounds the authors made and measured in their own assay
(10.1021/jm4010434). The reasoning cites an earlier group's work and published ion-channel crystal
structures as support for an observation about substituent size. The record sets
`source_remove: reported`.

**(a)** Is `reported` correct? Give the one-line test you applied.
**(b)** The paper's own words are: *"a great decrease in binding affinity **was observed** … These
data **seem to be in agreement with** the available crystal structures … Conversely, **and as
observed**, a decrease of its size leads to a decrease in affinity."* The record's hypothesis text
renders this as *"so cutting the substituent down **should** cost affinity."* What is wrong with that
rendering, and what should `hypothesis_role` and `intent_class` be?

---

## S3 — Direction, where the authors gloss the result

A SOS1 inhibitor paper (10.1021/acsmedchemlett.4c00156). For one pair, Table 1 prints a p-ERK IC50 of
**45 nM for the parent and 73 nM for the product**. The authors' text says the modification gave
**"no further benefit"**. The record carries `observed_direction: unchanged`, and no values.

**(a)** What is the correct `observed_direction`?
**(b)** State in one sentence why, naming the rule.
**(c)** The extractor could not see Table 1 — it was absent from the text they were given, though it
renders from the PDF without difficulty. Does that change what should have been recorded? What should
they have done instead?

---

## S4 — Direction, where the authors state a threshold

A proteasome-inhibitor paper (10.1021/acs.jmedchem.1c00047). Table 6 prints mouse intrinsic clearance
of **2.5 mL/min/g for compound 28 and 1.8 mL/min/g for compound 29**. The authors write: *"However,
the CLi was above our targeted level of <1 mL/min/g."* The record carries `observed_direction:
increase` and `objective_met: false`.

**(a)** Which of the two recorded fields is wrong, and what should it be?
**(b)** Which one is right, and why?
**(c)** What was the specific misreading that produced the error?

---

## S5 — Direction, where nothing moved

Same paper as S4. A third endpoint in the same record moves **6.6 → 6.4**, and the table's own footnote
states that *"standard deviations are ≤ 0.4"*. The record carries `observed_direction: unchanged`.

**(a)** Is `unchanged` correct here?
**(b)** Reconcile your answer with your answer to S3. If direction is the direction of the number,
how can 6.6 → 6.4 be `unchanged` while 45 → 73 is not?
**(c)** What must the note say for this record to be usable?

---

## S6 — Direction, with no number at all

A paper states only: *"the modification was made while **retaining good activity**."* The relevant
table is not in the text you were given. You render the page and the table is a photograph of a table
from which no values can be read at that resolution; at higher resolution the column you need is cut
off at the page edge.

**(a)** What do you record for `observed_direction`?
**(b)** What do you record for the values and units?
**(c)** What else must the record carry?
**(d)** Is the pair still worth recording at all?

---

## S7 — An ordered mapping that does not balance

A growth-hormone-secretagogue paper (10.1021/jm020985q). One sentence reads *"In both compounds 7 and
28, we replaced the Aib residue with A (34, 35), B (36, 37), C (38) …"* and continues to **eleven
compound numbers in parentheses**, in groups. The run of two-number groups makes it look like an
ordered mapping of the two parents onto pairs of products.

**(a)** What is the first thing you do, before recording any pair from this sentence? Give the value
you would record, and in which field.
**(b)** What exactly does the rule require of you once you have done (a) — name every field and flag,
and say which are required rather than advised.
**(c)** Table 1's sequence column prints **both compound 42 and compound 43 with the same sequence**
(two HPLC-separated isomers the paper never distinguishes structurally). What does that tell you about
their parents, and what does it tell you about the printed order?
**(d)** Reading by order gets 5 of these 11 assignments wrong. Name the habit that catches this and
the habit that does not — and say what each one alone would and would not have told you.
**(e)** On a different paper you conclude, from the drawn R-groups and the Experimental names, that
the paper has printed its list in the wrong order and you intend to map it the other way round. Is
that a legitimate record? What do you set, and what does setting it oblige you to supply?

---

## S8 — An ordered mapping that *does* balance

A different paper (10.1021/jm200279v) contains:

> "Amide, sulfonamide, alcohol, and ester derivatives in 67-70 …"

Four descriptors, four compounds: the counts balance. Two sentences later the same paper says:

> "The alcohol 67 and ester 68 … sulfonamide 70 and to some degree amide 69."

**(a)** What does the order reading give, and is it right?
**(b)** A second episode in the same paper has a balanced two-against-two list of the same shape, and
there the order reading is correct. What is the only difference between the two cases?
**(c)** The counts balance in both. State the three paths an ordered mapping can end in, and say which
one is the only path that ends with no ambiguity flag.
**(d)** Now a different paper. The counts balance, and you have searched the Experimental section, the
prose, the table stubs and the scheme captions: **there is nothing in the paper to check the order
against.** You could write "the compound numbering follows the order of the substituents as listed" in
`order_corroboration`, which is true as a description of what you did and would leave the pair
unflagged. What do you record, and why is the alternative worse than a flagged pair? Be specific about
what the alternative would cost us.

---

## S9 — Quotes

A record for a pair read from a table carries exactly this and nothing else:

```
"pair_source": "table",
"table_ref": "Table 1",
"change_quote": "Table 1, compd/R columns: 43, R = H; 64, R = 4-NHSO2Me"
```

and, in a different record from the same submission, an outcome quote reading

```
"IC50 values of 20 microM and 1.4 microM respectively"
```

where the page prints `IC50 values of 20 µM and 1.4 µM, respectively`.

**(a)** The change quote is not a sentence the paper printed. Under the current rules, is recording a
table reading as the change quote allowed at all? **Name the field that settles it and the value you
would put in it**, and say what the consequence is **for us** if the record does not carry it.
**(b)** **Name every field** a table-derived record must carry so that someone else can reconstruct
the comparison without you, and say what goes in each. There are seven, counting the two parts of the
table reference; the record above has one and a half of them.
**(c)** What is wrong with the outcome quote, and what is the correct form?
**(d)** The same packet elsewhere prints `IC50 = 0.3e1.95`, and a column header reading `mM` in a
paper that shows no micro sign anywhere. For each, say exactly what goes in which field, and which
flag you set. Then say what you would do differently if the printed value were `4.1e-4`.

---

## S10 — `pair_basis` on two sibling pairs

A P2X7 antagonist paper (10.1021/jm8015848). One episode states a design objective and names compound
13 as the parent. Table 1 lists 13 and its analogues. Two pairs are recorded from it, 13 → 16 and
13 → 23. Both rest on the same table, the same stated parent, and a prose sentence of the same shape —
one that **names only the analogue, never compound 13**. They are recorded `pair_basis: stated_series`
and `pair_basis: systematic` respectively.

**(a)** Can either pair be `explicit`? State the test.
**(b)** Can the two pairs legitimately carry different values? Why or why not?
**(c)** The records also set `pair_evidence: prose_names_pair`. Is that right, given that the sentence
names only one compound? What value is truer, and what flag goes with it?

---

## S11 — Faithfulness

A benzomorphan paper (10.1021/jm970131j). The only quote offered for the episode's objective is:

> "Further variations of the side chain of normetazocine **revealed that** the 2-methoxypropyl
> substituent **seems to be** an optimized structural element."

The record's objective text reads *"Find out whether any other side chain beats the 2-methoxypropyl
group"*, and `intent_class` is set to `author_stated_intent`.

**(a)** Is the quote verbatim? Is the chemistry real? Is the record acceptable?
**(b)** What should `intent_class` be, and what should the objective be?
**(c)** An independent reader reports that **every sentence in that paragraph is retrospective and the
authors attribute no intention anywhere in it.** What is the general shape of this error, in one
sentence, such that you would catch it on a different paper?
**(d)** Name three phrases that should make you stop and re-read the paragraph.

---

## S12 — Stereochemistry

**(a)** A covalent-inhibitor paper (10.1021/acsmedchemlett.8b00382) describes *"racemic compound 12"*,
and its table draws no stereobond at that centre. The record encodes compound 12 as the (*S*)
enantiomer; the enantiomer seen bound in the paper's structure is (*R*). Name **both** errors in that
record, and say what should have been encoded.

**(b)** In a spiroglumide paper (10.1021/jm950372w), Table 4 prints the configuration of compound 72
as *R*, while the recorded product structure encodes *S*. A reader checked the CIP priorities in both
possible amide frames and confirmed they are identical, so the two descriptors really do denote
opposite configurations. Is this `representation` or `contradicted`? And what is the **chemical**
consequence for the pair 54 → 72, which the authors describe as having "about one-half the affinity"?

**(c)** In another paper, four separately assayed compounds — two enantiomer pairs and a *cis*/*trans*
pair — end up encoded as two structures, because only one of two ring-fusion centres is defined. What
is the name of this failure mode, and what is the one check that detects it?

**(d)** You are about to record a compound whose configuration the paper never states. What do you
encode, and what do you record on the identity axis?

---

# Calibration items — not scored

Answer these as carefully as the scored ones. We are looking at how you reason when the rules
genuinely under-determine the answer, and your answers set up a conversation, not a mark.

## C1 — Does good reasoning give the game away?

A diketopiperazine paper (10.1021/jm050557v). The record's hypothesis names the atom and the position:
*"a fluorine next to the ring junction"*, *"ortho fluoro substitution"*. The independent reader who
scored it called it **the best record in their batch** — and also marked it **product-revealing**,
because from the parent, which already carries one fluorine, the product is determined.

The uncomfortable general claim, which the audit supports: *the records with the highest-quality
prospective reasoning are the ones most likely to leak, because a real design rationale names the
move.*

**(a)** Given the rules as written, what would you have recorded?
**(b)** Would weakening the hypothesis to "block that metabolic position" have been more faithful to
the paper, or less? Does your answer change if the paper's own sentence names the fluorine?
**(c)** Independent readers agreed on this axis on **34 of 40** doubly-read records — the second-lowest
agreement of any axis measured. Where do you think the disagreement sits?

## C2 — Does the reasoning actually apply to *this* edit?

**(a)** In a spiroglumide paper (10.1021/jm950372w), an episode's recorded hypothesis is specifically
that *"**aromatic** amino groups gave the best contribution to receptor affinity"*. One pair recorded under that episode has a product carrying a
**dipropylamino** group — aliphatic. Only a series-level statement about acylation covers it. How do
you score the applicability of the reasoning to that pair, and what should the extractor have done?

**(b)** In a piperazine paper (10.1021/jm5004599), a pair sits under an episode whose only populated
reasoning concerns (i) the **length** of a spacer across compounds 32–36 and (ii) a 4–10-fold gain from a 4-substituent. The pair changes
**neither**: it swaps CH2 for NH at constant length, with no 4-substituent on either side. Same
question.

**(c)** Independent readers agreed on this axis on **32 of 40** doubly-read records — the lowest of any
axis. Why do you think this one divides careful readers, and what would you want the rules to say that
they currently do not?

## C3 — A Perspective

A review article (10.1021/acs.jmedchem.1c01694 — a review of a target class, not primary work)
contains:

> "**Structure-activity studies found that** … FTO **appears to favor** the D-enantiomers."

The first clause reports other groups' work. The second is the Perspective authors' own hedged gloss
on it. The record's own hypothesis text says *"the perspective's reading of the reported
structure-activity work"*.

**(a)** Is this `reported` or `reviewer_interpretation`? Argue both sides, then commit.
**(b)** One independent reader called this **genuinely ambiguous and either value defensible**. If you
agree, what do you put in the record so that a downstream reader can tell?
**(c)** The record's parent label is `35; IOX3` — two tokens in one label, where the rules ask for a
single entry from the compound-label list. It does denote one compound. Is this a rule-6 violation of
the same kind as a `10+11` regioisomer mixture? Explain the difference.
