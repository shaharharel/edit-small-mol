# Common mistakes, and how to avoid them

Every item here is a mistake that has actually been made on this task, with the number of times it
happened where we have counted it. Read this before you start. It is the highest-value page in the
package.

---

## 1. Repairing a quote

**The mistake.** The paper prints `IC50 = 0.8 mM` with a damaged character, or an obvious typo, or
a line break in the middle of a word — and the quote gets tidied up on the way into the record.

**Why it is serious.** The checker searches the paper text for your quote. A tidied quote is not in
the paper, so it reads as fabricated. More importantly, we use these quotes to verify the record
against the publication later; a cleaned quote breaks that permanently.

**What to do instead.** Copy the characters exactly as they appear, including the damage. If the
text you need is unusable, pick a different sentence that says the same thing, or leave the field
empty. **Never edit inside a quote.** This is the most frequent single cause of rejection.

---

## 2. Writing a rationale the paper does not state

**The mistake.** A paper makes fifteen analogues and explains three of them. The reasoning from one
explained compound gets applied to its neighbours, or a sensible medicinal-chemistry reason gets
written in because it is obviously what they were doing.

**Why it is serious.** It is invisible afterwards. A plausible invented rationale cannot be told
apart from a real one, which means it quietly corrupts the dataset rather than showing up as an
error.

**What to do instead.** Leave it empty. About a quarter of pairs have no stated reasoning; empty is
the expected answer for them, and it is not held against you. If the authors state a reason for a
*series* and this compound is plainly in that series, you may use it — but say so with
`pair_basis: stated_series` and quote the sentence that covers the series.

---

## 3. Recording an interpretation as a measured direction

**The mistake.** The paper says *"no further benefit was observed"* or *"activity was retained"*, and
that gets recorded as `observed_direction: unchanged`.

**Why it is serious.** Those sentences are the authors' judgement about whether their **goal** was
met. They are not statements about which way a number moved. `observed_direction` is **the direction
of the number** and nothing else.

**What to do instead.** Put that sentence in `objective_met` with
`objective_met_basis: author_stated`, and set `observed_direction: not_determined` unless you have
the numbers. This was the largest single fault group we have measured — **15 records across 12
papers** in one review.

**The distinction, stated once:** a change from 45 nM to 73 nM is *an increase in the measured
endpoint*. "No further benefit" is *an interpretation of that outcome*. Both can be true of the same
pair. They go in different fields.

---

## 4. Getting the direction backwards on a potency endpoint

**The mistake.** The paper says compound 7 was *"10-fold less potent"*, and that gets recorded as
`observed_direction: decrease`.

**Why it is serious.** On an IC50, Ki or EC50 endpoint, **less potent means the number went UP**.
Recording `decrease` states the opposite of what happened.

**What to do instead.** Ask what the *number* did, not what the *quality* did. Less potent, weaker,
poorer activity → on IC50/Ki/EC50 the value **rises**. More potent → the value **falls**. On a pIC50
or pKi, which is a logarithm, it is the other way round. If you are unsure which kind of endpoint
you have, record the values and leave the direction to the numbers.

The checker will warn you when your direction and your quote appear to disagree. That warning is
not an error and does not reject your submission — it is asking you to look again. If you look and
your record is right, leave it.

---

## 5. Units, and the thousand-fold trap

**The mistake.** The PDF's text layer drops a micro sign, so `0.8 µM` arrives as `0.8 M`, or a value
in one row is in nM while the column header says µM and only one of the two gets normalised.

**Why it is serious.** Both readings parse as a valid unit, so nothing looks wrong. A consumer of
the data inherits an error of 1000× with no warning attached.

**What to do instead.** Take units from the **column header or the table caption**, check them
against the PDF when a value looks surprising, and record the units exactly as printed. If one value
carries an inline unit and the other does not, do not guess which one the column governs — record
both as printed and let the record say so. **Do not convert and do not compute** in the verbatim
value fields.

Where the two values are genuinely **not on the same scale** (one in nM, one in µM), the contract
asks for both: keep the printed values verbatim *and* give `value_before_normalised` /
`value_after_normalised` as numbers in a single stated unit, beside them. The verbatim values are
never overwritten; the normalised pair is added.

---

## 6. Answering a pair whose compound is not really in the paper

**The mistake.** A pair names a compound label that appears once in a registry table and is never
discussed. A rationale gets written for it from the surrounding context.

**What to do instead.** The packet flags these for you. A label that occurs twice or less is usually
a table entry nobody wrote about; check briefly and leave it empty. A label flagged as absent from
the text entirely comes from a database record rather than the paper's own numbering — **leave those
empty and do not substitute a neighbouring compound's reasoning.**

---

## 7. Deciding a value does not exist without looking at the printed page

**The mistake.** The packet text has no values for Table 3, so the outcomes get left empty.

**Why it is serious.** In this corpus, tables genuinely missing from the text layer are common —
and most confirmed wrong directions we traced sat downstream of exactly this. The values were
printed; only our text extraction lost them.

**What to do instead.** The packet tells you which tables are missing and `pages/` holds a page
image of each. **Read the value off the image.** Only after the printed page fails you is
"unverifiable" the right answer. A design figure can also carry values that the text lost — check
figures before concluding a number is unavailable.

---

## 8. Describing the change instead of naming it

**The mistake.** `change_description` says *"modified the left-hand side to improve potency"*.

**What to do instead.** Name the chemical change: which group became which group, on which position
or ring. *"The 4-methoxy on the phenyl was replaced by 4-chloro."* The description should let a
chemist reproduce the edit without the SMILES. Keep the authors' own words where they give them.

---

## 9. Dropping series members because only the series was explained

**The mistake.** Five compounds are covered by one stated series rationale, and four of them get
left out because the paper never discusses them individually.

**Why it is serious.** A series statement that names its members *is* a stated rationale for each of
them. Discarding four of five throws away real, supported records.

**What to do instead.** Record each qualifying pair and mark each `pair_basis: stated_series`, with
the quote that covers the series. The contract is explicit that this row means *extract all
qualifying analogues* of that series.

The limit: a series statement covers the members it names. It does not reach a compound from a
different sub-series, made from different starting material, that merely shares a substituent.
Parallel branches are not a matched comparison — that case is `systematic` at best, and often no
directed pair at all.

## 10. Answering a question the paper did not ask

**The mistake.** Filling `hypothesis` with a mechanism that is standard knowledge rather than
something this paper proposed.

**What to do instead.** A hypothesis is a claim *this paper* makes about why a change should work.
If the paper only applies known chemistry without claiming anything, use `hypothesis_role:
prior_knowledge_applied`, or leave the hypothesis empty. If the explanation is offered *after* the
result is known, that is `post_hoc_explanation` — it is a legitimate and common answer, not a
lesser one, and recording it honestly is more useful to us than promoting it to a prospective
hypothesis.

---

## A note on the checker's warnings

Warnings are not a score, and a submission with warnings is not a worse submission. Several of them
exist to ask a question an automated reader cannot settle — whether an English clause really says
what it appears to say. We measured these deliberately: about one submission in nine raises a
warning that the record did not deserve.

So: read every warning, fix the ones that are right, and leave the ones that are wrong. **Do not
change a correct record to silence a warning.** If you find yourself about to record something you
believe is false in order to get a clean run, stop — that is the one outcome this whole design is
built to avoid, and we would much rather receive the warning.
