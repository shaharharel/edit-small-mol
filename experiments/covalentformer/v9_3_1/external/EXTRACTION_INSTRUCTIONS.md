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
- **A direction may not rest on a prose hedge.** Where the authors' sentence goes depends on what
  kind of sentence it is, and the three cases are kept apart:

  | the sentence you have | where it goes |
  |---|---|
  | "no further benefit", "no significant increase", "retaining good activity", "without loss of", "did not improve", "above our targeted level" | the objective-met field, with its basis set to author-stated, **and the note. Never the direction field** |
  | "in the same range as 7", "equipotent with 7", "comparable IC50 to 7", "2-fold less potent than 7" | the direction, with its basis recorded as **author-qualitative** and the sentence quoted in the direction-quote field |
  | two numbers | the direction, with its basis recorded as **measured values** |

- **When the evidence for a sign is not there, say so.** The direction vocabulary carries a
  *not-determined* value for exactly this: the numbers did not survive into your packet **and** the
  authors state no comparison of this endpoint. It is not a failure, not a reason to drop the pair,
  and not the easy way out — if the authors compared the endpoint in words, quote them and use the
  qualitative basis instead, and if decidable numbers are in the record, *not-determined* is an error.
- **`unchanged` has a stated tolerance, and it is narrow.** On a ratio scale (concentrations, times,
  rates, clearances, solubilities, percentages) `unchanged` is permitted when the larger value is at
  most **1.20x** the smaller. On a log scale (pIC50, pKi, logP, anything in log units) at most
  **0.10 log units** — a ratio test on a p-metric is not conservative, it is **wrong**. Outside that
  band with no overlapping error bars, `unchanged` is an error: record the sign.
- **Stated error bars override the ratio.** If both values carry an uncertainty — ±, a fiducial range,
  a footnote standard deviation — and the intervals overlap, `unchanged` is correct at any
  separation, and **the bars go in the note**. A value moving 6.6 → 6.4 where the footnote says
  standard deviations are ≤ 0.4 is the case to have in mind, and it is the reason a blanket "any
  change is a direction" rule would manufacture a different error.
- **Both values censored at the same bound is not `unchanged`.** `>20 → >20 µM` means neither
  compound reached the assay's range: increase, decrease and unchanged are **all three false**. Record
  *not-determined*, keep both printed bounds, and say in the note that neither compound was active. A
  bound on **one** side decides the direction only when it points **away** from the other value.
- **One endpoint per outcome row, and name the measured quantity, not the quality.** A row whose
  endpoint reads "hERG channel inhibition" or "cellular activity" cannot be read: potency and the
  number move opposite ways whenever the number is an IC50, and the ambiguity is invisible once
  stored. Write "hERG IC50", "Colo205 GI50", "PARP-1 Ki", "rat oral bioavailability %F". Two assays in
  one endpoint string is two rows, not one.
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
  though the direction and any fold-change survive it untouched (§6a says what to do about it); Greek alpha printed as a capital
  `R`, which in a stereochemistry paper collides with a genuine CIP descriptor **in the same string**;
  `=` printed as `)`, `±` as `(`, `Cl` as `C1`; ligatures, primes and tildes at the wrong codepoint;
  a minus sign at U+2212 rather than a hyphen, which breaks compound ranges.
- **If the useful words are split, join the two spans with ` ... `** — both halves must be real. Use
  this whenever the extracted text has spliced a page header, a running head or a whole table into
  the middle of your sentence. Carrying 150 words of interleaved table inside one quote span is
  verbatim and unusable; the split exists for exactly this.
- **Do not paraphrase into a quote field.** The text fields are where your own words belong.

### Table-derived pairs: declare the transcription, and make it reconstructable

Most SAR lives in tables, and **a table row is legitimate evidence. There is no scientific reason to
force a table into a prose quotation.** What is not legitimate is a transcription *presented as a
quotation*: a change quote reading *"Table 1, compound/R columns: 43, R = H; 64, R = 4-NHSO2Me"* is a
sentence you wrote, not a sentence the paper printed, and if it is declared as prose then **nothing in
the pipeline can tell it from a fabrication.** An audit found exactly this in two papers.

So every pair declares **which kind of evidence its change quote is**:

| kind | what it means | how it is checked |
|---|---|---|
| verbatim prose | the quote is a sentence copied out of the paper text | found in the paper text, span by span, byte for byte |
| table transcription | the quote is a structured reading of a table row | by the table evidence below |

Declaring a transcription costs you nothing and is the right answer wherever the only
compound-naming sentence is a results sentence — a genuine conflict between two rules, found in 7 of
24 audited records, and structural rather than careless. **A quote declared as prose that is not in
the paper text is an error whatever else the record says.**

**A table transcription must let someone else reconstruct the comparison without you**, so it carries
all of: the publication **page** as well as the table identifier (a table number alone does not
locate a table in a journal); **both row identifiers** as the table prints them in its stub or entry
column — these are row identifiers, not compound labels, and a transcription naming only one side is
not a comparison; the **column** you read and **its units**, even where the header has lost them; and
the **numbers exactly as printed**, unconverted and uncomputed. A transcription with no numbers cannot
be checked against the table it claims to come from.

**One label shape defeats this.** Some packets fuse a table's row stub with its column header or
section heading into a single compound label, so that **no string in the paper is the label** and no
better table reference fixes it. Record those as prose source with table-row evidence, keep the table
reference so the row stays traceable, and say in the note which part of the label came from where.

### 6a. A damaged unit is corrected in the field, not explained in the note

This is the one place where the "never repair" discipline of §6 does **not** extend to a structured
field, and the distinction is deliberate.

A **quote** is repaired never, because its only value is that it can be checked against the source. A
**unit** is a machine-readable field that a consumer parses, and a consumer does not read notes. Both
of those are true at once, so the fields are split:

| field | holds |
|---|---|
| units | the **corrected** unit — the reading you believe is true. **One unit. No sentence**, no "as printed", no "see the note", no two units joined by "for" |
| units verbatim | exactly what the packet printed, when that differs |
| unit-suspect flag | **true whenever the two differ** — a corrected unit without the flag stops the uncertainty propagating, which is worse than either alone |
| the values | **exactly as printed. Nothing is silently converted** |
| the normalised values | numbers, in the corrected unit, **when the two printed values are not on the same scale** |

The note still explains **why** — what the packet printed, and what settles the true reading: a
footnote, the absence of a micro sign anywhere in the document, a value that is not physically
credible. Extractors did that part well; it is the field that was wrong.

The same split applies when a unit is truncated or missing entirely — a bare `u`, a bare `µ`, an
`Mg/mL` that means µg/mL, a header that has lost its unit. Correct it in the field, print it
verbatim, flag it, explain it.

**Two values recorded against one empty unit is a thousandfold error waiting for its first consumer.**
A pair recorded as `0.892 ± 0.051 μM` and `864.1 nM` is correct as transcription and wrong as a
record. Keep both printed values, put **one** unit in the unit field, and give the normalised numbers.

## 7. The rules, by number

The Rules document is the specification. This table is a working index: the number, what the rule is
for, and what it rejects. Read the Rules document in full before your first paper, and use this to
find your way back.

| rule | what it governs | what it rejects |
|---|---|---|
| 1 | reasoning states **goals, not products** | naming the group, ring, substituent or scaffold installed; the site, a property class and the objective are all fine |
| 1b | the reasoning must not hand over the product once the parent structure is in hand | naming the installed group, or pinning the one position where the only available change is determinate. You cannot see the structure, so do not try to count the answer space — write at the authors' own level of description |
| 1c | a result is not a requirement; a purpose clause is not a quote | a measured result re-presented as a design requirement; a verbatim fact with an invented "so that…" bolted on |
| 2 | every pair needs its own evidence, **and you declare which kind of evidence the quote is** | reusing one episode's quote across pairs it never mentions; a table transcription declared as prose (§6). A sentence naming a **range** that provably contains your compound does name it — quote the sentence, declare the order assignment, and count both sides under rule 8c |
| 3 | the link between the reasoning and the pair must itself be evidenced | a confident "explicit" where the tie is your own. `inferred` and `unsupported` are legitimate answers and we would much rather have them |
| 3b | each statement must stand on its own | "carry over the substitution that worked in the earlier series" — names no chemistry, so it looks open, but a reader holding that series is transcribing an answer |
| 4 | list every pair the paper supports | a cap. There is none |
| 4b | pairs read from a table | using "table" to dodge quoting a sentence that exists; a transcription that does not carry page, **both** row identifiers, the column, its units and the printed numbers (§6) |
| 4c | notes | a note used as a substitute for leaving a level `null` |
| 4d | when you can see the disagreement coming, record it | a silently contested reading. Record your best single reading, then flag it with the alternative |
| 4e | **how far to enumerate**, and `pair_basis` on every pair | a parent manufactured where the authors establish none; a table of varying R-groups with no identified parent treated as a parent-derivative mapping |
| 5 | quotes are quotes | paraphrase; silent repair; transliteration inside a quote |
| 6 | pairs use the labels you were given | a range (`5a-5f`); a plural (`15 and 16`); **a regioisomer mixture label** (`10+11`), even when it appears in the label list — a measurement on a mixture cannot be attributed to either member, and you must not split it, pick the likely major isomer, or fall back to the mixture's partner |
| 7 | ambiguous labels | a pair on an ambiguous label with no figure or scheme scope |
| 8 / 8c | say when you inferred something; **"respectively" lists must be counted on both sides** | an ordered mapping with no count of both sides; **corroboration is required, not advised** — "there was nothing to check it against" is a complete answer; an unbalanced list silently closed by dropping a member. Rejecting the paper's own printed order is legitimate, has its own flag, and requires the corroboration |
| 8b | a stated numeric **target** is not an outcome | stripping a pre-specified threshold out of the objective |
| 9 | outcomes: separate what was measured from what it means | outcome language in the change or mechanism quote — no "-fold", no "improved", no IC50 figures. At the moment of designing, the result was not known |
| 9b | the classification axes | a value outside the published vocabulary. These fields are optional; an invented value is an error. The hypothesis-role field **needs its own quote**, in the field named for it, on the pair or once on the episode |
| 9c and its sub-rules | direction is the direction of the **number**; the endpoint names a measured **quantity**; tolerance, hedges and *not-determined*; censored bounds; one endpoint per row; untrustworthy units; ranges printed as "e" | a direction read off the biology or off a prose hedge; an endpoint naming a quality; `unchanged` outside the stated tolerance; `>20 → >20` called unchanged; two assays in one row; a damaged unit left uncorrected in the unit field; digits either side of an "e" recorded as a measurement — **but** `4.1e-4` is scientific notation, not a damaged dash, because the exponent is signed |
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
