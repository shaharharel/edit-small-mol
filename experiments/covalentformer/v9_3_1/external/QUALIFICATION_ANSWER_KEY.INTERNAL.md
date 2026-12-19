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
| pass mark | **10 of 12**, **and** S1, S3, S4, S9 all correct |
| calibration items | C1–C3, **not scored**; recorded and discussed |

**Why those four are mandatory.** Attribution (S1), direction (S3, S4) and quote integrity (S9) are
the three classes where a wrong record is *plausible*, passes every automated check in the pipeline,
and is scientifically false. Everything else on the list is either caught downstream or is visible as
a disagreement.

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

**Also note for the marker:** in the audited sample, **every record that used `reported` was judged
incorrect (13 readings) or ambiguous (1 reading); none was judged correct** — 14 readings over 12
unique pairs and 3 papers. That sample oversampled predicted-faulty records ~8x and is **not** a corpus
rate, but it is the reason `reported` carries two scored items.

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

**(a) Count both sides.** Before anything else. The counts are 2 and 11.

**(b)** On every pair the mapping produced: the **order-assignment flag**; **`order_counts`, as the
paper prints them, left side first**; **named corroboration** (the Experimental IUPAC names, a ring
name in the prose, a surviving substituent column, a scheme caption) or an explicit statement that
nothing was available to check against; and, because **the counts differ**, the **ambiguity flag with
an alternative reading in one sentence**, plus a note saying which member was dropped and on what
grounds. Deduct for any missing element; `order_counts` and the ambiguity flag are the two that must
be there.

**(c)** Both 42 and 43 carry the **same sequence**, so both descend from the **formyl** parent 7 and
**neither** from the acetyl parent 28 — they are two HPLC-separated isomers of one compound, not a
two-parent pair. It therefore tells you the printed order **cannot** be the mapping mechanism. Also
credit: the sequence column, not the order, is the evidence; and no SMILES can single out isomer B,
since the paper prints both with an identical descriptor.

**(d)** Catches it: **counting, then corroborating against the sequence/substituent column or the
Experimental names.** Does not catch it: reading the sentence carefully. The auditor's point, which is
the one to transfer — *a list that does not balance looks identical to one that does until you count.*

*Provenance: found by an extractor during the reference run and **confirmed in full, independently, by
an auditor against the PDF**, including the reversed isovaleryl pair, the singleton 41, and the
identical sequences for 42/43.*

## S8 — The balanced ordered mapping that is wrong

Paper 10.1021/jm200279v.

**(a)** The order reading maps amide→67, sulfonamide→68, alcohol→69, ester→70. It is **wrong**, and
the paper refutes it two sentences later: *"The alcohol 67 and ester 68 … sulfonamide 70 and to some
degree amide 69."*

**(b) Only whether corroboration was sought.** Same paper, same shape, balanced counts both times,
opposite truth.

**(c) Search for corroboration and record it on every ordered mapping, balanced or not** — and treat a
balanced list with **no** corroboration as ambiguous. Imbalance is the hazard the rule names;
**balanced-and-wrong is the more dangerous case, because nothing flags it.**

*Provenance: a single extractor found both the error and its matched control in the same paper. This
is the clearest ordered-mapping case in the whole run and closes a thread of six independent cases.
Note for the marker: the rules as written do not yet require corroboration on a balanced list — see
the open defect note below. A candidate who answers (c) correctly is going beyond the current rule
text, which is exactly what we want.*

## S9 — Quotes

**(a) Yes, it is allowed — provided it is declared as a table transcription rather than as prose.**
There is no scientific reason to force a table into a prose quotation, and in many papers the only
compound-naming sentence is a results sentence that another rule keeps out of the reasoning. What the
record above fails to do is **declare the kind of evidence its quote is**. The consequence, which must
be named for the mark: **a transcription presented as a quotation is indistinguishable from an
invention** — a quote's only value is that it can be checked against the source, so if it is declared
prose and is not in the text, nothing downstream can tell an honest reading from a fabricated one. An
audit found exactly this in two papers and called it the single most important external-readiness
finding.

**(b)** Five things: the publication **page** as well as the table identifier; **both row
identifiers**, as the table prints them in its stub or entry column (not the compound labels, and both
sides — a transcription naming one side is not a comparison); the **column** read; **its units**, even
where the header has lost them; and the **numbers exactly as printed**, unconverted. The record above
has a table identifier with no page, and the R-group values with no row identifiers, no units and no
numbers. Also credit the label-shape exception: where a packet has fused a row stub with a column
header so that **no string in the paper is the label**, the record goes down as prose source with
table-row evidence, keeps the table reference, and explains the fusion in the note.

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
carry this exact diagnosis, across 5 papers and 5 independent auditors**. Auditors noted that the same
extractors get it right elsewhere in the same submission — it is an inconsistency, not a misreading.*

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
- a table reading may be declared a **table transcription** rather than forced into a prose quotation,
  with a required evidence set, which both resolves a genuine two-rule conflict and closes the
  fabrication channel at the schema level (S9);
- the hypothesis-role quote now has a **named field**.

**Still open at the time of writing. Mark generously and record the candidate's answer; these are
inputs to the rules, not tests of the candidate.**

1. **S8(c)** — the ordered-mapping rule now *requires* corroboration to be named, which is a real
   strengthening, but **imbalance remains the trigger for the ambiguity flag**. The
   balanced-and-wrong case is still not covered by the rule text. A candidate who answers (c)
   correctly is ahead of it.
2. **S7(a)/(b)** — the rules' own worked example of this sentence describes the list as *"looks
   balanced"*, while the run finding that produced the example and the auditor who verified it both
   record a **2-vs-11 count mismatch** as the first signal that order cannot be the mechanism. The
   items here follow the verified reading. **Accept either**, and credit a candidate who notices the
   discrepancy and says which they are applying.
