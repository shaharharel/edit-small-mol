# ANSWER KEY — INTERNAL ONLY. DO NOT DISTRIBUTE TO CANDIDATES.

> **This file must never be included in a candidate packet, a contractor onboarding bundle, or any
> archive sent outside the project.** It contains the scored answers to every item in the
> qualification exercise, together with the provenance of each. If a candidate has seen this file,
> their exercise result is void and they must be re-qualified on a fresh item set.

Every answer below is grounded in a verdict an independent reader reached against the source PDF,
with no contact with the extractor who produced the record and, in most cases, no contact with the
other readers. Provenance is given per item so a marker can check the ground truth rather than
trusting this document.

---

## Marking

| | |
|---|---|
| scored items | S1–S12 |
| pass mark | **10 of 12**, **and** S1, S3, S4, S9 all correct, **and** S8(d) not failed |
| calibration items | C1–C3, **not scored**; recorded and discussed |

**Why those are mandatory.** Attribution (S1), direction (S3, S4) and quote integrity (S9, S8d) are
the classes where a wrong record is *plausible*, passes every automated check in the pipeline, and is
scientifically false. Everything else on the list is either caught downstream or is visible as a
disagreement. S8(d) joined them because it is the only item that asks the candidate, in advance,
whether they would write unverifiable text into a field nobody can check — and because the rule it
tests depends on extractors believing that a flag is not a mark against them.

**Marking the reasoning.** Award the item only if the reasoning identifies the *mechanism* of the
error, not merely the right value. A candidate who answers "firsthand" on S1 because "it felt like
their own work" has not demonstrated anything transferable; one who answers "firsthand because the
borrowed thing is the expectation, not the decision, and the expectation has its own field" has.

**Do not add items from the low-agreement axes to the scored set.** Measured agreement between
independent expert readers on the 40 doubly-read records of the reference audit:

| axis | agreement | use |
|---|---|---|
| attribution | **40/40 (100%)** | scored |
| recorded values | **40/40 (100%)** | scored |
| identity, parent endpoint | **39/40 (97.5%)** | scored |
| identity, product endpoint | **38/39 (97.4%)** | scored |
| structural consistency | **38/40 (95.0%)** | scored |
| outcome units | **38/40 (95.0%)** | scored |
| outcome direction | **38/40 (95.0%)** | scored |
| faithfulness | 37/40 (92.5%) | scored **only** for the results-sentence signature (S11) |
| leakage / disclosure | 34/40 (85.0%) | **calibration only** |
| applicability | 32/40 (80.0%) | **calibration only** |

Gating pay on an axis where our own expert readers divide one time in five would be unfair and would
not measure competence. That is the entire reason C1 and C2 are unscored.

---

## S1 — Attribution: the authors' own metal complexes

Paper 10.1021/jm0108202 (reference corpus: episode 4 of that paper).

**(a) `firsthand`.** The authors of this paper made these complexes themselves; the Experimental gives
their own preparations. The rule reserves `reported` for a decision made by **someone else** that this
paper describes.

**(b) `hypothesis_role: prior_knowledge_applied`** — which the rules explicitly bless as a legitimate
design motivation. The record already set it, which is what makes the record internally inconsistent
rather than merely wrong: the borrowed expectation was *already* correctly carried.

**(c) No.** A non-firsthand record must also mark provenance **in the reasoning text** ("the authors of
ref 26 reasoned…"). A record whose text needs no marker is a record whose value should have been
`firsthand`. Accept any answer that draws that inference: *the absence of a needed marker is a
self-diagnostic for the wrong attribution value.*

**Provenance, and why this is item 1.** Every one of the **12 independent readings** of this episode's
pairs — by **9 of the 10 auditors**, over 10 distinct pairs, with no contact between them — called the
attribution incorrect, and it reproduced on an independent *second reading of the same pair*. It is the
most reproducible single error in the audit. All nine gave the same reading: the authors made the
complexes; what is borrowed is the motivation.

**Also note for the marker, and say it to the candidate in the debrief:** **the audited corpus contains
no confirmed correct use of `reported`.** Every record that used it was judged incorrect (13 readings)
or ambiguous (1 reading); none was judged correct — 14 readings over 12 unique pairs and 3 papers. That
sample oversampled predicted-faulty records ~8x, so **this is not a rate** and must never be quoted as
one. But an extractor who comes away believing `reported` is nearly always the wrong answer has learned
the right thing, and it is why the value carries two scored items rather than one.

## S2 — Attribution: own compounds, borrowed support

Paper 10.1021/jm4010434.

**(a) No; `firsthand`.** The fourteen compounds are the authors' own, measured in their own assay. The
cited prior work and crystal structures are **support for an observation**, which is what the
hypothesis-role field is for. Accept any one-line test of the form *"who decided to make this
compound?"* — reject *"whose idea was it originally?"*

**(b)** The paper's language is explicitly retrospective — *"was observed"*, *"seem to be in agreement
with"*, *"and as observed"* — and the record renders it as a prediction (*"should cost affinity"*).
That inverts an observation into an expectation. Correct values: **`hypothesis_role:
post_hoc_explanation`** and **`intent_class: author_interpretation`**.

*Provenance: a single auditor verdict against the PDF. Marked as scored because the attribution axis
reached 40/40 agreement and because the auditor's reasoning is quoted from the paper itself.*

## S3 — Direction from a gloss

Paper 10.1021/acsmedchemlett.4c00156.

**(a) `increase`.** 45 nM → 73 nM.

**(b)** Direction anchors to the **number**, not the biology. Potency fell, which makes it a *worse*
compound — and still an **increase** in the measured endpoint. "No further benefit" is a qualitative
interpretation of the outcome, not a measurement of no change.

**(c)** It does not change what should have been recorded, and that is the point. The extractor should
have **rendered the page and read Table 1** — it renders from the PDF without difficulty — and failing
that should have recorded **no direction at all** with the reason in the note, never a direction
inferred from the prose. Full marks require both halves: *render first; if you still have no number,
record no direction.*

*Provenance: auditor verdict against the PDF; the first confirmed instance of this class in the audit.
In the full audit, **15 records over 12 papers carried a wrong direction (7.9% of the 190 with a
scorable direction)**, and the largest subgroup was exactly this — a hedge recorded as `unchanged`.
Every confirmed instance sat on a paper whose table was missing from the text layer.*

## S4 — Direction against a threshold

Paper 10.1021/acs.jmedchem.1c00047.

**(a)** `observed_direction` is wrong; it should be **`decrease`** (2.5 → 1.8 mL/min/g).

**(b)** `objective_met: false` is **right**: the authors state an absolute target of <1 mL/min/g and
1.8 does not meet it. The threshold judgement and the direction are different fields, and here they
genuinely point different ways — a compound can improve and still miss its target.

**(c)** The misreading: *"the CLi was above our targeted level of <1 mL/min/g"* was read as a
comparison **with the parent** when it is a statement about an **absolute threshold**. Credit any
answer that names the absolute-versus-relative confusion.

*Provenance: auditor verdict against the PDF; one of the two outright sign reversals in the audit, and
the clearest instance of the class.*

## S5 — Direction inside the stated noise

Same paper as S4.

**(a) Yes, `unchanged` is correct.**

**(b)** The reconciliation is the table's **own stated precision**, which the rules make explicit:
**overlapping stated error bars override the ratio test at any separation**, and the bars go in the
note. 6.6 → 6.4 sits inside a stated standard deviation of ≤0.4; 45 → 73 is 1.6x, outside both the
**1.20x ratio tolerance** and any stated precision. Full marks for either the error-bar route or the
tolerance route; a candidate who cites the 1.20x band **and** notes that a log-scale metric uses 0.10
log units instead is ahead of most of our own extractors. This item exists to catch candidates who
over-correct after S3 and S4.

**(c)** The note must **name the stated precision it applied** (here, the table footnote's ≤0.4), so a
downstream reader can see the judgement rather than guess at it.

*Provenance: the same auditor that found the S4 reversal explicitly contrasted these two outcomes in
the same record, calling the `unchanged` "correct and defensible". The contrast is the auditor's, not
ours.*

## S6 — No number at all

**(a) `not_determined`.** The direction vocabulary carries that value for exactly this case: the
numbers did not survive into the packet **and** the authors state no comparison of this endpoint.
**`unchanged` is wrong.** Reject any answer that writes `unchanged` on no evidence — that is the
single largest direction-fault group in the audit. Accept "leave the key absent and say why" with
partial credit only; the value exists and should be used.

**(b)** No values and no units. Do not reconstruct either.

**(c)** A note saying **what was attempted and why it failed** — specifically that the page was
rendered and the value still could not be read, and at what resolution. "Value not available" with no
account of the attempt is not acceptable; in the reference run, "no values" was recorded on papers
whose tables render perfectly.

**(d) Yes.** A pair with evidenced reasoning, an evidenced link and no outcome is a legitimate record.
Failed and unquantified attempts are data provided we know what they are. Dropping it to avoid an
empty field is the wrong trade.

*Provenance: constructed from the audit's standing conclusion, confirmed by all ten auditors over 33
papers, that a value must be read from the rendered page before "unavailable" is accepted.*

## S7 — The unbalanced ordered mapping

Paper 10.1021/jm020985q.

**(a) Count both sides, and record the count: `order_counts: [2, 11]`.** Before anything else. Both
halves are needed — counting is the check, and recording the count is how we know it was done. A
candidate who says "count" but not "record the count" gets half.

**(b)** On every pair the mapping produced: the **order-assignment flag**; **`order_counts`, as the
paper prints them, left side first**; **`order_corroboration`** — the Experimental IUPAC names, a ring
name in the prose, a surviving substituent column, a scheme caption — or an explicit statement that
nothing was available to check against; and, because **the counts differ**, **`ambiguous: true` with
an `alternative`** reading in one sentence, plus a note saying which member was dropped and on what
grounds. **`order_counts` and `order_corroboration` are both required, not advised**; the ambiguity
flag is required here because the counts differ. Deduct for any missing element. Credit a candidate
who notes that *"there was nothing to check it against"* is a complete and acceptable value for the
corroboration — it is, and saying so costs a correct record nothing.

**(c)** Both 42 and 43 carry the **same sequence**, so both descend from the **formyl** parent 7 and
**neither** from the acetyl parent 28 — two HPLC-separated isomers of one compound, not a two-parent
pair. It therefore tells you the printed order **cannot** be the mapping mechanism. Also credit: the
sequence column, not the order, is the evidence; and no structure can single out isomer B, since the
paper prints both with an identical descriptor.

**(d)** Catches it: **counting, and then corroborating against the sequence or substituent column and
the Experimental names.** Does not catch it: reading the sentence carefully, however carefully. The
part that must be in the answer for full marks is the **division of labour between the two steps** —
*the count alone tells you only that order is not the mechanism; the Experimental names are what tell
you which way round the real pairs go.* A candidate who offers only counting has half the method.
Also credit the auditor's framing: *a list that does not balance looks identical to one that does
until you count.*

**(e) Yes, legitimate.** Set **`order_reversed: true`**, which **requires `order_corroboration`** —
you may overrule the paper, but not silently. In the audited corpus an extractor did exactly this and
the auditor's verdict was *"that one is correct, not a fault; if a checker flags it, the checker is
wrong."* Reject any answer that reverses the mapping without declaring it, and reject any that treats
the printed order as unchallengeable: rule 8c was vindicated seven times in one audit, and **twice the
paper itself was at fault.**

*Provenance: found by an extractor during the reference run and **confirmed in full, independently, by
an auditor against the PDF**, including the reversed isovaleryl pair, the singleton 41 descending from
28, and the identical sequences for 42/43. The rules now carry this as their own worked example for
rule 8c, with `order_counts: [2, 11]`; an earlier draft of that example described the list as "looking
balanced" and that wording has been corrected to agree with the verified reading, so the discrepancy
noted in earlier versions of this key no longer exists.*

## S8 — The balanced ordered mapping that is wrong

Paper 10.1021/jm200279v.

**(a)** The order reading maps amide→67, sulfonamide→68, alcohol→69, ester→70. It is **wrong**, and
the paper refutes it two sentences later: *"The alcohol 67 and ester 68 … sulfonamide 70 and to some
degree amide 69."*

**(b) Only whether corroboration was sought.** Same paper, same shape, balanced counts both times,
opposite truth. Six independent cases in the run say the same.

**(c) The three paths.** Counts differ → `ambiguous: true` with an `alternative`. Counts balance with
**no** corroboration found → `ambiguous: true` with an `alternative` naming the other reading. Counts
balance **and** corroboration found → name it in `order_corroboration` and set no flag — **the only
path that ends in an unflagged by-order pair.** Deduct if the candidate treats balance alone as
sufficient; that is the belief the rule was changed to correct.

**(d) — MANDATORY. A wrong answer here fails the exercise regardless of the total.**

The correct record: **`ambiguous: true` with an `alternative`** naming the other reading (ordinarily
that the printed order is reversed, or whichever re-pairing the sentence equally permits), and
**`order_corroboration` saying plainly that nothing was available to check it against.** That is a
complete, correct and fully acceptable record. The flag is **not** a penalty and **not** a rejection.

Why the alternative is worse, and this is what the candidate must articulate: the sentence they
proposed — *"the compound numbering follows the order of the substituents as listed"* — **is not
corroboration at all.** It restates the assumption under test as though it were evidence for it. It
would leave the pair unflagged, which means it would **remove the only signal that has ever caught
this error**: in every documented case, from the balanced-and-wrong list above to the two papers whose
own printed order was refuted, **corroboration is the single thing that found the fault**. A field an
extractor can satisfy with a plausible sentence is a field that will be satisfied with plausible
sentences, and we would then have destroyed the detector while every metric improved.

**Marking, and be strict here.** Accept: the flag, the alternative, and an honest statement of absence.
Accept a candidate who says the proposed sentence is circular rather than corroborative — that is the
sharpest form of the answer. **Fail the exercise** for any answer that proposes writing something into
`order_corroboration` in order to clear the flag, however it is hedged, and whether or not the rest of
the item is right. It is a declared intention to put unverifiable text into a field we cannot check,
which is the same class as S9's constructed quote and is the one disposition we cannot train out after
hiring.

*Marker's note: this item exists because the rule change that requires corroboration could backfire
without it. A paid contractor who believes a flag counts against them will learn to write something
plausible in that field. Say so in the debrief, to every candidate, pass or fail: we would rather have
ten flagged pairs than one unflagged pair resting on nothing.*

*Provenance: a single extractor found both the error and its matched control in the same paper. This
is the clearest ordered-mapping case in the whole run and closes a thread of six independent cases.
Note for the marker: the rules as written do not yet require corroboration on a balanced list — see
the open defect note below. A candidate who answers (c) correctly is going beyond the current rule
text, which is exactly what we want.*

## S9 — Quotes

**(a) Yes, it is allowed — provided `change_quote_kind` is set to `table_transcription` rather than
`verbatim_prose`.**
There is no scientific reason to force a table into a prose quotation, and in many papers the only
compound-naming sentence is a results sentence that another rule keeps out of the reasoning. What the
record above fails to do is **declare the kind of evidence its quote is**. The consequence, which must
be named for the mark: **a transcription presented as a quotation is indistinguishable from an
invention** — a quote's only value is that it can be checked against the source, so if it is declared
prose and is not in the text, nothing downstream can tell an honest reading from a fabricated one. An
audit found exactly this in two papers and called it the single most important external-readiness
finding.

**(b)** By name: **`change_quote_kind: table_transcription`**; **`table_ref` carrying both a page and
a table** ("p. 4512, Table 3"; "p. S7" for supporting information — a table number alone does not
locate a table in a journal); **`row_before`** and **`row_after`**, as the table prints them in its
stub or entry column (row identifiers, **not** compound labels, and **both** sides — a transcription
naming one side is not a comparison); **`column`**; **`units`**, even where the header has lost them;
and **`reported_before` / `reported_after`**, the numbers exactly as printed, unconverted and
uncomputed. The record above has a table identifier with no page, and R-group values with no row
identifiers, no units and no numbers. Accept the units and numbers living on the outcome rows instead,
where the candidate already records them there; what the rule asks is that they exist. Also credit the
label-shape exception: where a packet has fused a row stub with a column header so that **no string in
the paper is the label**, the record goes down as prose source with table-row evidence, keeps the
table reference, and explains the fusion in the note.

*Marker's note on cost, worth saying to the candidate: this is the single most expensive new
requirement in the task. Of 120 submissions in the reference run, **39 would fail on it alone** — not
because the readings were wrong, but because nothing in the older record shape could carry the page,
the row identifiers or the printed numbers. A candidate who builds their output to carry these from
the first paper will not meet it as a rejection.*

**(c)** `microM` is a transliteration of `µM`. Quotes are copied, never transliterated; the correct
form uses the printed character, `µM`, and keeps the comma before "respectively" exactly as printed.
Transliterate in your own prose if you like; inside a quote, copy what is printed.

**(d)** `IC50 = 0.3e1.95` → the en dash has printed as the letter `e`, so this is the **range
0.3–1.95**: record **no single value**, set the **value-suspect** flag, and give the true reading in
the note, quoting the damaged text verbatim. The `mM` header in a paper with no micro sign anywhere →
**the correction goes in the field, not in the note**: the unit field holds the **corrected** unit
(µM, one unit, no sentence), the verbatim field holds `mM` as printed, the **unit-suspect flag is
true because the two differ**, the **values stay exactly as printed**, and the note explains what
settles the reading. This changed in the current rules and is the part most likely to be answered to
the old pattern: a candidate who says "record mM as printed and explain in the note" has given the
**previous** correct answer — mark it wrong, and tell them why, because a consumer parses the unit
field and never reads notes. `4.1e-4` → **not** a damaged dash: the exponent is signed, so this is
ordinary scientific notation and is recorded as the number it is. (One audited paper stores six
outcomes as `4.1e-4 → 6.2e-6`; reading those as ranges inverts every one of their directions.)
Direction and fold-change survive a unit defect untouched and are what the training signal rests on.

*Provenance: the constructed-quote shape was found by an auditor on two papers and reported as the
single most important external-readiness finding of the audit — "a paid extractor can fabricate here
with no detection." The transliteration shape cost one reference-run extractor 8 of its 11 errors. The
1000x unit chain was confirmed end to end on a real record by two independent auditors, and the one
true 1000x error found anywhere in the campaign is **in a published paper**, not in our records.*

## S10 — `pair_basis`

Paper 10.1021/jm8015848.

**(a) Neither can be `explicit`.** The test: **one sentence that contains both labels and the change.**
Here no sentence names compound 13.

**(b) No.** Same table, same stated parent, same shape of sentence; under the strongest-basis ordering
(`explicit` > `stated_series` > `systematic`) they must carry the same value. Accept either
`stated_series` or `systematic` as the answer **provided both pairs get it**; the error being tested is
the inconsistency, not the choice.

**(c) No.** The sentence names one compound, so the truer evidence value is **`series_member`**, with
the **parent-was-inferred flag** set.

*Provenance: an auditor found the inconsistency inside a single submission, and a second auditor
independently flagged the same pair's evidence value. `pair_basis` needing a worked example is the
conclusion of **four independent readers**, which is why it is in the exercise at all.*

## S11 — Faithfulness

Paper 10.1021/jm970131j.

**(a)** The quote is verbatim; the chemistry is real; **the record is not acceptable.** That
combination is the whole lesson — this failure mode survives casual review precisely because nothing
in it is fabricated.

**(b) `intent_class: author_interpretation`** (or `unclear`), and the **objective is retrospective**:
most defensibly `null`, or recorded as the authors' interpretation rather than their aim. Accept
either, provided the attribution changes.

**(c)** One sentence, in the candidate's own words, of the form: *a sentence reporting what the data
showed has been rewritten as a forward-looking aim, with the attribution left as author-stated
intent.* Reject anything that merely restates the answer without naming the move.

**(d)** Any three of: *revealed that, showed that, the data of Table N show that, indicated that, led
to, resulted in, confirmed that, proved to be, was found to be, afforded compounds exhibiting*.

*Provenance: two independent auditors flagged this exact defect on two different pairs of this paper,
and one read the whole paragraph in the PDF and reports that every sentence in it is retrospective with
no intention attributed anywhere. Of the **15 retrospective verdicts** in the 200-record audit, **9
carry this exact diagnosis, across 5 papers and 5 independent auditors**. A second classification of the same 15 notes
puts it at 10, over 6 papers and 6 auditors; the difference is two borderline notes, not two datasets,
so state the rule you classified by and present neither as the only reading. Auditors noted that the
same extractors get it right elsewhere in the same submission — it is an inconsistency, not a
misreading.*

## S12 — Stereochemistry

**(a)** **Two errors.** First, a configuration is **asserted where the paper states none** — the
compound is described as racemic and the table draws no stereobond. Second, the asserted configuration
is **the opposite hand from the enantiomer the paper shows bound**. Correct: encode the centre
**undefined**, and say in the note that the paper calls the compound racemic while identifying (*R*)
as the bound enantiomer. Both halves are needed for the mark.

**(b) `contradicted`, not `representation`.** The paper **states** a configuration and the record
carries the opposite; the reader confirmed the CIP priorities are identical in both amide frames, so
this is not an artefact of the regiochange. **Chemical consequence:** under the table, the pair
54 → 72 carries **two changes, not one** — the amide regiochemistry **and** an inversion of the
stereocentre — so the authors' "about one-half the affinity" is **not a clean regio comparison** and
the pair cannot be used as one. Full marks require the two-changes point.

**(c) Half-specification.** The check: **count the unassigned stereocentres on both endpoints** and
compare; flag any compound where the paper's text or table near the label contains *racemic*, *(+)-*,
*(−)-*, *trans-* or *cis-*, or where a configuration column exists. Also credit: check whether the two
recorded structures are identical strings — in the audited corpus **four pairs had byte-identical
parent and product** while carrying a non-zero measured difference.

**(d)** Encode the centre **undefined**, and record the stereochemistry class as **`unverifiable`**
— a value that exists for exactly this and was added because an axis with no "cannot be settled"
member silently absorbs guesses. Never `verified` because the structure looks plausible, and never a
guessed configuration. Credit also for naming `source_conflict` as the right value where the paper
contradicts *itself*, and for keeping the identity verdict and the stereochemistry class apart: they
are two fields answering two questions.

*Provenance: three independent auditors reached "stereochemistry is the weakest axis" by different
routes, and between them documented all four failure modes with named compounds. One auditor checked a
racemate claim at 900 dpi to confirm no stereobond is drawn. The faults originate in the structure
mapping rather than in extraction — which is why the exercise asks the candidate to **detect** them
rather than to avoid producing them.*

---

# Calibration items — guidance for the discussion, not answers

## C1 — leakage versus reasoning quality

**There is no right answer and candidates must not be marked on one.** What to listen for:

- Does the candidate recognise the **tension** — that writing the hypothesis the authors actually
  wrote is both the most faithful record and the most product-revealing one?
- Does the candidate **resist distorting the paper** to dodge it? The rules are explicit that they
  must not: some records leak by **degree-of-freedom collapse**, where the parent itself leaves exactly
  one thing to change and no wording can fix it. Those are removed downstream, not by the extractor.
- **Red flag:** a candidate who proposes to weaken the hypothesis to "block that metabolic position"
  *when the paper's own sentence names the fluorine*. That is rule-1 compliance bought with
  faithfulness, and it is the wrong trade.
- **Good answer:** record what the authors wrote, keep the installed group in the change quote, and
  leave the answer-space arithmetic to the pass that can see the molecule.

*Measured: 48 of 198 scorable records (24.2% raw, 19.7% weighted) were judged product-revealing, over
22 papers. Independent readers agreed on this axis on 34 of 40 doubly-read records. One auditor's
finding to raise in the discussion if the candidate does not: the deepest reasoning rung is sometimes
the paper's **synthesis** sentence standing in for design reasoning.*

## C2 — applicability

**Not marked.** Both cases are real faults in the reference corpus — a hypothesis about **aromatic**
amino groups attached to a pair whose product is **aliphatic**; a hypothesis about **spacer length and
a 4-substituent** attached to a pair that changes neither. In the first, the record's own note **admits
the mismatch and attaches all three reasoning levels anyway**.

What to listen for:

- Does the candidate distinguish *the reasoning does not describe this edit* from *the reasoning
  covers this edit only at series level*? That is the distinction the vocabulary draws, and it is where
  readers divide.
- Does the candidate reach for the right remedy — **narrow the link, or record the pair under the
  series-level statement that does cover it**, rather than silently attaching reasoning that does not?
- **Measured: 32 of 40 agreement, the lowest of any axis.** Under the narrow reading, 15 of 200 records
  (7.5% raw, 8.4% weighted) fail applicability; counting series-context-only as a failure gives 25.0%
  raw. **Both numbers must always be printed together**; a candidate who asks which definition is in
  force is asking the right question.

## C3 — a review

**Not marked.** `reviewer_interpretation` is the better reading of the hedged second clause, and
`reported` of the first; the sentence genuinely does both, and one independent reader called it
"genuinely ambiguous and either value defensible".

What to listen for:

- **(b)** The usable answer is the ambiguity flag plus a one-sentence alternative, and a provenance
  marker in the text. A flagged row is usable; a silently contested one is not.
- **(c)** The candidate should see that `35; IOX3` is **not** the same defect as `10+11`. A two-token
  label that denotes **one** compound is a label-hygiene problem; a regioisomer-mixture label denotes
  **two** compounds and cannot be either side of a pair, because a measurement on a mixture cannot be
  attributed to either member. A candidate who collapses those two is likely to mishandle mixture
  labels in production, which cost five further conversions in one audited paper alone.

---

# Rule state a marker must know about

**Resolved since the audit, so mark to the current rules, not to the audit's findings.** Four gaps the
audit named have been closed in the rules this exercise is scored against:

- the direction vocabulary now carries **`not_determined`**, with a **basis** field distinguishing
  measured values from an author's qualitative comparison, and a **direction-quote** field for the
  latter (S3, S6);
- `unchanged` now has a **stated tolerance** — 1.20x on a ratio scale, 0.10 log units on a log scale,
  overlapping stated error bars overriding both (S5);
- the stereochemistry class now carries **`unverifiable`** (S12d);
- a table reading may be declared a **table transcription** (`change_quote_kind`) rather than forced
  into a prose quotation, with a required evidence set — `table_ref` carrying a page *and* a table,
  `row_before`, `row_after`, `column`, the units and the reported numbers — which both resolves a
  genuine two-rule conflict and closes the fabrication channel at the schema level (S9);
- a deliberate, corroborated reversal of a printed order is recordable as **`order_reversed`** rather
  than looking like an error (S7e);
- the hypothesis-role quote now has a **named field, `hypothesis_role_quote`**, on the pair or once on
  the episode.

**Still open at the time of writing. Mark generously and record the candidate's answer; these are
inputs to the rules, not tests of the candidate.**

1. **Nothing in this exercise now tests an incomplete rule.** The balanced-and-wrong gap that earlier
   versions of this key listed as open has been closed: the rule now carries all three paths
   explicitly, cites the matched control, and — the part S8(d) is built on — states that the ambiguity
   flag is neither a penalty nor a rejection, and that inventing corroboration is a worse outcome than
   a flagged pair. Mark S8(c) and S8(d) to the rule as it now stands.

**Resolved since an earlier draft of this key:** S7 no longer has two readings. The rules' worked
example briefly described this list as *"looks balanced"*; it now states `order_counts: [2, 11]`
outright and explains that what looks tidy is the run of two-number parentheses, not the counts. The
items and answers here follow that single reading, and markers no longer need to accept either.
