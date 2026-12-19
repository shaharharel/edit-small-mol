# Recording design reasoning from medicinal-chemistry papers — working instructions

**Who this is for.** A practising medicinal chemist doing paid extraction work on this corpus. You
need no prior contact with the project. These instructions and the accompanying **Rules document**
are everything required to do the job; where the two differ, the Rules document wins and you should
report the discrepancy.

---

## 1. The job in one paragraph

For each paper you are given, record the **design decisions the authors made**: what they were trying
to achieve, how they reasoned about it, which compound pairs they made to do it, and what happened.
One submission per paper, as JSON, in the schema the Rules document specifies.

## 2. The one rule that decides whether your work is usable

**Never infer a design objective from the structural difference between two compounds, or from their
measured outcomes.** If the authors describe what they made, or what happened, without saying why
they pursued it, the design objective is `null`.

`null` is a finding, not a gap in your work. We are measuring how much reasoning the literature
actually contains. An invented objective is worse to us than a missing one, and in the audited
reference corpus **about a third of otherwise valid records carry no reasoning at all**. Do not
invent levels to fill the form.

The commonest way this rule is broken is specific and mechanical, so learn it by shape:

> You quote a **results** sentence — "further variations revealed that…", "the data of Table 1 show
> that…", "amidation led to several compounds exhibiting…" — rewrite it as a forward-looking aim,
> and still mark the attribution as author-stated intent.

That single move accounted for the largest share of the faithfulness faults found when the reference
corpus was audited against the source PDFs. The quote is verbatim, the chemistry happened, and the
record is still rejected, because an intention has been manufactured out of a conclusion. If the only
sentence you have reports a result, the attribution is *author interpretation*, not *author stated
intent* — and the objective is probably `null`.

## 3. What you receive, per paper

| item | what it is | how far to trust it |
|---|---|---|
| paper text | the article's running text, extracted from the PDF | **damaged in known ways** — see §6 |
| tables | the paper's tables rebuilt from the PDF, with page numbers and cells | evidence, not gospel; rows can be mis-split or carry fragments of a drawn structure |
| compound labels | the labels under which this paper's compounds are held in our database | **pairs must be named using these and nothing else** |
| ambiguous labels | labels this paper uses for more than one compound | any pair using one needs a figure or scheme scope, or it is dropped |
| the source PDF, and a page-rendering tool | the authority for every number | see §5 — this is not optional |

**You will not see any structures.** We hold them. The task is built so you do not need them, and
seeing them measurably changes what people write. Where you must reason about a structure, the
experimental section names each compound in full IUPAC form — use that.

**The numeric columns are deliberately not labelled for you.** Only you can tell which assay the
paper actually argues about. If you read a value off a table, name the table and the column.

## 4. Work in this order

1. **Find the decisions** the authors state.
2. **Then** find which compounds implement each one.
3. **Then** establish parent and direction.

Do not start from pairs of similar molecules and construct a reason for them. All of the following
are useful records and all of them are accepted: a decision with no identifiable parent; a decision
with no hypothesis; a series with no directed pairs; a molecular comparison with no stated design
intention; an experimental result with no associated decision.

Two solid episodes beat ten padded ones. A paper that yields nothing is information we want.

## 5. Numbers come from the page, never from a prose hedge

This is the single most important procedural instruction in this document, and it is the one that
most often decides whether a record is scientifically right or scientifically wrong.

**A large minority of papers in this corpus — on the order of a third to a half of pre-2010 journal
PDFs — carry their key activity table as an image or as vector drawing objects.** Such a table has no
text layer at all. It is simply absent from the paper text you are given, and no amount of
text-processing will recover it. In the audited reference corpus, **every confirmed wrong direction
sat downstream of a table the text layer could not reach**, through exactly this chain:

> table not in the text → no values available → direction taken from the authors' prose
> → a scientifically wrong record that no automated check catches

So, binding:

- **Before accepting that a value is unavailable, render the page and read it.** The tooling is
  supplied with your packet. Typical settings that work: 170–400 dpi, or 3x zoom.
- **Never take a direction from a qualitative phrase.** "Retaining good activity", "no further
  benefit", "no significant increase", "comparable potency" are interpretations of an outcome, not
  measurements of one. If you have no number, you may not assert a direction; record the outcome
  without one and say why in the note.
- **One exception, and it is principled.** Where the table states its own precision and the change
  sits inside it — a value moving 6.6 → 6.4 where the table says standard deviations are ≤ 0.4 —
  `unchanged` is correct, and you should say in the note which stated precision you applied. A blanket
  "any change is a direction" rule manufactures a different error.
- **Figures carry data too.** Lead-compound structures and their activity values sometimes exist only
  in a design-strategy figure. A rendered figure has turned an identity we were ready to call
  unverifiable into a verified one with two complete endpoints.

Rendering adds real time per paper. Budget for it; it is part of the job, not an optional check.

## 6. Quotes: the discipline that makes a record checkable

Every quote field must appear in the paper text as given to you. This is checked mechanically, and it
is the leading cause of first-attempt rejection.

- **Quote the characters the packet prints. Never repair a quote.** Do not transliterate µ to "micro",
  β to "beta", ° to "deg", Å to "angstrom", ± to "+/-". Transliterate in your own prose if you like;
  inside a quote, copy what is printed.
- **This holds when the text is visibly corrupted and you can see what it should say.** Quote it
  verbatim, corruption included, and state the true reading separately in the note, with the flag the
  defect has. A silently corrected quote is indistinguishable from an invented one.
- **Known damage in this corpus**, so you recognise it rather than "fixing" it: an en dash printed as
  the letter `e`, so `IC50 = 4.6e9.7` is the **range 4.6–9.7** and `121e123` is the compound range
  121–123; a dropped micro sign, so every µM reads as **mM** — a thousandfold error in the value,
  though the direction and any fold-change survive it untouched; Greek alpha printed as a capital
  `R`, which in a stereochemistry paper collides with a genuine CIP descriptor **in the same string**;
  `=` printed as `)`, `±` as `(`, `Cl` as `C1`; ligatures, primes and tildes at the wrong codepoint;
  a minus sign at U+2212 rather than a hyphen, which breaks compound ranges.
- **If the useful words are split, join the two spans with ` ... `** — both halves must be real. Use
  this whenever the extracted text has spliced a page header, a running head or a whole table into
  the middle of your sentence. Carrying 150 words of interleaved table inside one quote span is
  verbatim and unusable; the split exists for exactly this.
- **Do not paraphrase into a quote field.** The text fields are where your own words belong.

### Table-derived pairs: a hard prohibition

Where a pair comes from a table rather than a sentence, you must give the table and the rows. You may
**not** write a prose summary of the row and present it as the change quote. A quote reading
*"Table 1, compound/R columns: 43, R = H; 64, R = 4-NHSO2Me"* is a sentence you wrote, not a sentence
the paper printed, and **nothing in our pipeline can tell it from a fabrication.** Either quote the
raw cell text or leave the quote field empty and carry the evidence in the table reference. This is
the one place in the task where an honest extractor and a dishonest one are currently
indistinguishable, which is why it is stated as a prohibition rather than a preference.

## 7. The rules, by number

The Rules document is the specification. This table is a working index: the number, what the rule is
for, and what it rejects. Read the Rules document in full before your first paper, and use this to
find your way back.

| rule | what it governs | what it rejects |
|---|---|---|
| 1 | reasoning states **goals, not products** | naming the group, ring, substituent or scaffold installed; the site, a property class and the objective are all fine |
| 1b | the reasoning must not hand over the product once the parent structure is in hand | naming the installed group, or pinning the one position where the only available change is determinate. You cannot see the structure, so do not try to count the answer space — write at the authors' own level of description |
| 1c | a result is not a requirement; a purpose clause is not a quote | a measured result re-presented as a design requirement; a verbatim fact with an invented "so that…" bolted on |
| 2 | every pair needs its own evidence | reusing one episode's quote across pairs it never mentions. A sentence naming a **range** that provably contains your compound does name it — quote the sentence, declare the order assignment, and count both sides under rule 8c |
| 3 | the link between the reasoning and the pair must itself be evidenced | a confident "explicit" where the tie is your own. `inferred` and `unsupported` are legitimate answers and we would much rather have them |
| 3b | each statement must stand on its own | "carry over the substitution that worked in the earlier series" — names no chemistry, so it looks open, but a reader holding that series is transcribing an answer |
| 4 | list every pair the paper supports | a cap. There is none |
| 4b | pairs read from a table | using "table" to dodge quoting a sentence that exists; a table reference that does not name the rows |
| 4c | notes | a note used as a substitute for leaving a level `null` |
| 4d | when you can see the disagreement coming, record it | a silently contested reading. Record your best single reading, then flag it with the alternative |
| 4e | **how far to enumerate**, and `pair_basis` on every pair | a parent manufactured where the authors establish none; a table of varying R-groups with no identified parent treated as a parent-derivative mapping |
| 5 | quotes are quotes | paraphrase; silent repair; transliteration inside a quote |
| 6 | pairs use the labels you were given | a range (`5a-5f`); a plural (`15 and 16`); **a regioisomer mixture label** (`10+11`), even when it appears in the label list — a measurement on a mixture cannot be attributed to either member, and you must not split it, pick the likely major isomer, or fall back to the mixture's partner |
| 7 | ambiguous labels | a pair on an ambiguous label with no figure or scheme scope |
| 8 / 8c | say when you inferred something; **"respectively" lists must be counted on both sides** | an ordered mapping with no count of both sides and no named corroboration; an unbalanced list silently closed by dropping a member |
| 8b | a stated numeric **target** is not an outcome | stripping a pre-specified threshold out of the objective |
| 9 | outcomes: separate what was measured from what it means | outcome language in the change or mechanism quote — no "-fold", no "improved", no IC50 figures. At the moment of designing, the result was not known |
| 9b | the classification axes | a value outside the published vocabulary. These fields are optional; an invented value is an error |
| 9c / 9c-bis / 9c-ter | direction is the direction of the **number**; untrustworthy units; ranges printed as "e" | a direction read off the biology; a silent unit conversion; digits either side of an "e" recorded as a measurement |
| 9d | decisions whose compound was never made | mixing a proposed compound into the made ones |
| 9e / 9g | **whose decision it is**, in the structured field *and* in the text | recording the authors' own decision as someone else's; a non-firsthand record whose text carries no provenance marker |
| 9f | preserve the epistemic strength of what the paper says | firming a possibility into a fact, or widening its scope. **Not** a licence to delete substance: keep half-lives, dihedral angles, positions and SAR rankings |
| 10 | attribution, not chronology | trying to establish *when* the authors formed a hypothesis. The question is only whether they attribute an intention |
| 10b | find the decisions first, then the compounds | starting from similar molecules and constructing a reason |
| 11 | one decision per episode | two separate arguments filed as one |
| 12 | nothing is a real answer | padding. Zero pairs plus one line of explanation is a complete answer |

The five confusions that cost the most, with worked examples drawn from audited records, are in the
accompanying **Vocabulary reference**. Read it before your first paper.

## 8. Before you submit each paper

Run the supplied checker on your submission and its packet. **Errors must be fixed. Warnings are for
you to judge** — no program can recognise every chemical group name, so a clean run is not a pass on
the rules that matter.

Then record, honestly, in the accompanying metadata file:

- whether your **first attempt** passed the checker, and the errors if not;
- how many attempts you needed;
- **how long the paper took you**;
- any point where the rules were genuinely ambiguous;
- any packet damage that cost you a pair.

First-attempt failures are reported separately from final validity. They measure the clarity of the
rules, not your competence, and hiding one costs us more than making one.

## 9. What happens after you submit

1. **Mechanical check.** Enum values, required fields, quote presence, label validity. In the
   reference run, **23% of submissions failed this on the first attempt** and nearly all were clean
   after one correction round. Expect to be sent work back; it is normal and it is budgeted.
2. **Identity and structure verification.** We map your labels to structures and check the structural
   difference against your stated modification. This is where a plausible number attached to the
   wrong molecule gets caught — and, in the audited corpus, where most faults were.
3. **Sampled scientific audit against the source PDF.** An independent reader scores a sample of your
   records on attribution, faithfulness, structural consistency, identity and outcome numbers.

**What gets a record rejected, in order of how often it happened:** a direction that contradicts the
printed number; an undeclared extra change between the two compounds; an objective built on a results
sentence; the authors' own decision recorded as someone else's; a stereocentre asserted, erased or
half-specified against what the paper says.

## 10. When the rules do not fit the paper

Say so in the submission rather than bending them. An unexpected shape is information we want. Where
a rule and a paper genuinely conflict, write what you did and why.

**You will not have anyone to ask.** In the reference run, extractors who *could* ask raised a median
of about four genuine questions per paper. Treat that as the expected rate, and handle each one in
the record itself:

- the reading you chose goes in the fields, as normal;
- the fact that a second careful reader could choose otherwise goes in the ambiguity flag, with the
  alternative in one sentence;
- everything the schema has no field for goes in the note.

A flagged row is usable. A silently contested one is not. The habit that made the reference audit
tractable, and which we will reward: **state the reconstruction rule you applied, and tell the reader
what to re-check.**
