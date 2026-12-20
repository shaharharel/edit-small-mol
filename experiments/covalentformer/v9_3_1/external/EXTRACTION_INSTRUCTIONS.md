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
| the source PDF, with the page number of every table known to be missing from the text above | **the authority for every number** | see §5 — reading the rendered page is not optional |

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

**Measured over the hundred-paper reference cohort: 107 of the 408 tables those papers announce
never reach the extraction packet at all, and 45 of the 100 papers lose at least one.** Seventy-one
are embedded images; thirty-six are drawn as vector objects with the glyphs as drawing instructions.
Neither kind has a text layer, so no amount of text processing recovers either — and in the vector
case there is not even a raster for OCR to read. The table is simply absent from the paper text you
are given, usually with its caption and footnote still present, which is what makes it easy to miss.

**Of the fifteen records the blinded audit found to carry a wrong direction, thirteen sit on
a paper whose source table was lost this way.** Two did not, so this is not the only way to get a
direction wrong — but it is the way that produced almost all of them, through exactly this chain:

> table not in the text → no values available → direction taken from the authors' prose
> → a scientifically wrong record that no automated check catches

So, binding:

- **Before accepting that a value is unavailable, render the page and read it.** Any PDF viewer or
  renderer does this; nothing special is required, and the packet tells you which page to look at.
  What matters is the resolution: **170–400 dpi, or 3x zoom**, is the band in which the audit's
  readers recovered every value they went for. Below it, subscripts and the difference between an
  `8` and a `6` stop being reliable. The whole operation was measured at **about 0.3 s of machine
  time per paper** on the reference cohort — it is the reading that costs you time, not the
  rendering, and a wrong direction costs the record.
- **Render before you call anything unverifiable, not only a number.** The same loss that takes a
  table takes a stereocentre drawn in a scheme, a unit that survives only in a column header, and the
  figure that would settle two conflicting assignments of the same label. Where §6a asks you to
  correct a damaged unit and §6b offers `unverifiable` for a stereochemical reading you cannot check,
  **both mean after you have looked at the rendered page** — `unverifiable` is an honest answer about
  a page you have read, not about a text file.
- **A direction may not rest on a prose hedge.** Where the authors' sentence goes depends on what
  kind of sentence it is, and the cases are kept apart:

  | the evidence you have | where it goes |
  |---|---|
  | "no further benefit", "no significant increase", "retaining good activity", "without loss of", "did not improve", "above our targeted level" | `objective_met`, with `objective_met_basis: author_stated`, **and the note. Never `observed_direction`** |
  | "in the same range as 7", "equipotent with 7", "comparable IC50 to 7", "2-fold less potent than 7" | `observed_direction`, with `observed_direction_basis: author_qualitative` and the sentence verbatim in `direction_quote` |
  | two numbers | `observed_direction`, with `observed_direction_basis: measured_values` |
  | a table with only a fold or relative-potency column | `observed_direction`, with `observed_direction_basis: fold_change` and the figure in `fold_change` (plus its comparator in `fold_change_reference`) |

  `fold_change`, like `author_qualitative`, is **refused when the absolute values are present and
  decide the direction** — a relative column does not override a measurement. And `measured_values`
  still means *the absolute values in this record decide the sign*, so it errors on a row that has
  only a fold.

- **When the evidence for a sign is not there, say so.** `observed_direction` carries
  **`not_determined`** for exactly this: the numbers did not survive into your packet **and** the
  authors state no comparison of this endpoint. It is not a failure, not a reason to drop the pair,
  and not the easy way out — if the authors compared the endpoint in words, quote them and use
  `author_qualitative` instead, and if decidable numbers are in the record, `not_determined` is an
  error. Omit `observed_direction_basis` when the direction is `not_determined`; it is required
  whenever the direction names a sign.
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
  `not_determined`, keep both printed bounds in `value_before` / `value_after`, and say in the note
  that neither compound was active. A bound on **one** side decides the direction only when it points
  **away** from the other value — `44 ± 8 → >5000` is an increase; `1 → <1` and `100 → >100` are the
  same measurement re-reported at the limit.
- **One endpoint per outcome row, and name the measured quantity, not the quality.** A row whose
  endpoint reads "hERG channel inhibition" or "cellular activity" cannot be read: potency and the
  number move opposite ways whenever the number is an IC50, and the ambiguity is invisible once
  stored. Write "hERG IC50", "Colo205 GI50", "PARP-1 Ki", "rat oral bioavailability %F". Two assays in
  one endpoint string is two rows, not one.
- **A fold-change with no absolute values is still an outcome.** Where the paper reports only
  "300-fold more potent", record it verbatim in `fold_change` with its reference compound and
  direction, leave `value_before` / `value_after` null, and **do not reconstruct absolute values**.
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
  121–123 — record no single value and set `value_suspect: true`, **but note that `4.1e-4` is ordinary
  scientific notation**, because the exponent is signed, and reading it as a range inverts the
  direction; a dropped micro sign, so every µM reads as **mM** — a thousandfold error in the value,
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

| `change_quote_kind` | what it means | how it is checked |
|---|---|---|
| `verbatim_prose` | the quote is a sentence copied out of the paper text | found in the paper text, span by span, byte for byte |
| `table_transcription` | the quote is a structured reading of a table row | by the table evidence below |

Declaring a transcription costs you nothing and is the right answer wherever the only
compound-naming sentence is a results sentence — a genuine conflict between two rules, found in 7 of
24 audited records, and structural rather than careless. **A quote declared as prose that is not in
the paper text is an error whatever else the record says.**

**A table transcription must let someone else reconstruct the comparison without you.** Declaring the
kind is not enough on its own; a transcription carries this whole set:

```json
"change_quote_kind": "table_transcription",
"table_ref":   "p. 4512, Table 3",        // the publication PAGE and the table ("p. S7" for SI)
"row_before":  "entry 4 (R = H)",          // the PARENT's row, as the table prints it
"row_after":   "entry 9 (R = 4-CF3)",      // the PRODUCT's row, as the table prints it
"column":      "CDK2 IC50",                // the column you read
"units":       "nM",                       // its units, as the header gives them
"reported_before": "120",                  // the numbers AS PRINTED. Not converted, not computed
"reported_after":  "8"
```

Four things about that set are worth stating, because each has been got wrong:

- **The page as well as the table.** A table number alone does not locate a table in a journal.
- **Row identifiers are not compound labels.** A row identifier is what the table prints in its stub
  or entry column — an entry number, a row stub, an R-group code. **Give both.** A transcription
  naming one side is not a comparison.
- **The units go in even where the header has lost them**, or the note says the header carries none.
- **A transcription with no numbers cannot be checked** against the table it claims to come from. (The
  units and the numbers may instead live on each outcome row where you already record them there;
  what matters is that they exist.)

This is the **highest-cost new requirement in the task**, which is why it is here rather than in a
footnote: of 120 submissions in a reference run, **39 would fail on this requirement alone** — not
because the readings were wrong, but because nothing in the older record shape could carry the page,
the row identifiers or the printed numbers. Build your output to carry them from the first paper, not
from the first rejection.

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
| `units` | the **corrected** unit — the reading you believe is true. **One unit. No sentence**, no "as printed", no "see the note", no two units joined by "for" |
| `units_verbatim` | exactly what the packet printed, when that differs |
| `unit_suspect` | **true whenever the two differ** — a corrected unit without the flag stops the uncertainty propagating, which is worse than either alone |
| `value_before` / `value_after` | **exactly as printed. Nothing is silently converted** |
| `value_before_normalised` / `value_after_normalised` | numbers, in `units`, **when the two printed values are not on the same scale** |

The note still explains **why** — what the packet printed, and what settles the true reading: a
footnote, the absence of a micro sign anywhere in the document, a value that is not physically
credible. Extractors did that part well; it is the field that was wrong.

The same split applies when a unit is truncated or missing entirely — a bare `u`, a bare `µ`, an
`Mg/mL` that means µg/mL, a header that has lost its unit. Correct it in the field, print it
verbatim, flag it, explain it.

**Two values recorded against one empty unit is a thousandfold error waiting for its first consumer.**
A pair recorded as `0.892 ± 0.051 μM` and `864.1 nM` is correct as transcription and wrong as a
record. Keep both printed values, put **one** unit in the unit field, and give the normalised numbers.

### 6b. A stereochemical reading you cannot check

Where you record a stereochemical reading, `stereo_class` takes `match` | `representation` |
`racemate_vs_enantiomer` | `contradicted` | `not_applicable` | **`unverifiable`**.

`unverifiable` means **the paper as you have it cannot settle the question** — the centre is drawn in
a figure that did not survive the conversion, the text assigns nothing, the Experimental names are
gone. Use it. **But render the page first (§5).** A figure that did not survive the text conversion
usually survives the rendering perfectly, and the commonest reason a centre looks unassignable is
that nobody looked at the drawing. `unverifiable` is an honest verdict on a page you have read; it is
not a verdict on a text file. An auditor recorded it before the value existed, rather than guess, and warned that
without it the axis *"will silently absorb guesses at scale"*. **A stereochemical claim you cannot
check is worth less to us than an admission that you could not check it.**

Keep this class apart from the identity verdict on the endpoint: one says whether the structure is
right, the other says *how* it is right or wrong. They are two fields answering two questions.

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
| 8 / 8c | say when you inferred something; **"respectively" lists must be counted on both sides** (§7a) | an ordered mapping with no `order_counts` and no `order_corroboration` — **both are required**; an unbalanced list silently closed by dropping a member; **a balanced list with no corroboration and no ambiguity flag**. Rejecting the paper's own printed order is legitimate and has its own field, `order_reversed`, which itself requires `order_corroboration` |
| 8b | a stated numeric **target** is not an outcome | stripping a pre-specified threshold out of the objective |
| 9 | outcomes: separate what was measured from what it means | outcome language in the change or mechanism quote — no "-fold", no "improved", no IC50 figures. At the moment of designing, the result was not known |
| 9b | the classification axes | a value outside the published vocabulary. These fields are optional; an invented value is an error. The hypothesis-role field **needs its own quote, in `hypothesis_role_quote`** — on the pair, or once on the episode where one passage puts the hypothesis in that role for all of them |
| 9c and its sub-rules | direction is the direction of the **number**; the endpoint names a measured **quantity**; tolerance, hedges and *not-determined*; censored bounds; one endpoint per row; untrustworthy units; ranges printed as "e" | a direction read off the biology or off a prose hedge; an endpoint naming a quality; `unchanged` outside the stated tolerance; `>20 → >20` called unchanged; two assays in one row; a damaged unit left uncorrected in the unit field; digits either side of an "e" recorded as a measurement — **but** `4.1e-4` is scientific notation, not a damaged dash, because the exponent is signed |
| 9d | decisions whose compound was never made | mixing a proposed compound into the made ones |
| 6b | a stereochemical reading you cannot check | guessing a configuration the source cannot settle, instead of recording `stereo_class: unverifiable` (§6b) |
| 9e / 9g | **whose decision it is**, in the structured field *and* in the text | recording the authors' own decision as someone else's; a non-firsthand record whose text carries no provenance marker. Reasoning **from** the literature is not reasoning **belonging to** it |
| 9f | preserve the epistemic strength of what the paper says | firming a possibility into a fact, or widening its scope. **Not** a licence to delete substance: keep half-lives, dihedral angles, positions and SAR rankings |
| 10 | attribution, not chronology | trying to establish *when* the authors formed a hypothesis. The question is only whether they attribute an intention |
| 10b | find the decisions first, then the compounds | starting from similar molecules and constructing a reason |
| 11 | one decision per episode | two separate arguments filed as one |
| 12 | nothing is a real answer | padding. Zero pairs plus one line of explanation is a complete answer |

The five confusions that cost the most, with worked examples drawn from audited records, are in the
accompanying **Vocabulary reference**. Read it before your first paper.

### 7a. Ordered mappings: three paths, and the one thing that would destroy the rule

Whenever an assignment rests on the order of a list, there are exactly three outcomes, and you should
know which one you are in before you write the pair:

| what you found | what you record |
|---|---|
| **the counts differ** | `ambiguous: true` with an `alternative` |
| **the counts balance but you found no corroboration** | `ambiguous: true` with an `alternative` naming the other reading — ordinarily that the printed order is reversed, or whichever re-pairing the sentence equally permits |
| **the counts balance and you found corroboration** | name it in `order_corroboration`, set no flag. **This is the only path that ends in an unflagged by-order pair** |

Balanced counts are **necessary and nowhere near sufficient**. The clearest failure of this kind in
the reference corpus is a *balanced* four-against-four list whose order reading is wrong, with a
matched balanced-and-correct control in the same paper — and the only difference between the two is
that on one of them somebody looked for corroboration.

**Now the part that matters most, and please read it twice.**

**`ambiguous: true` is not a penalty and it is not a rejection.** A flagged row is fully usable. We
would rather have ten flagged pairs than one unflagged pair resting on nothing.

**So do not go looking for something to write in `order_corroboration` in order to avoid the flag.**
Inventing corroboration is a quote-integrity violation under §6, and it is a **far worse outcome than
a flagged pair**, because it removes the one signal that has ever caught this error. Corroboration is
not a box to clear; it is the detector.

> **"Nothing was available to check it against", plus `ambiguous: true`, is a complete, correct and
> fully acceptable record.** It is not a confession and it will not be held against you. It is the
> right answer whenever it is the true one.

If you ever find yourself reaching for a plausible-sounding sentence to put in that field, the honest
record is the flag.

## 8. Before you submit each paper

### The fields that must be there

The rules document is the authority on the schema; this is the pre-flight list, because most
first-attempt rejections are a missing required field rather than a misreading.

**Every pair:** `before`, `after`, `change_quote`, `pair_evidence`, `intent_pair_link`, `pair_basis`.

**Conditionally required on a pair — check each condition against your record:**

| field | required when |
|---|---|
| `intent_pair_link_quote` | the link is `explicit` or `paragraph_context` |
| `table_ref` **or** `naming_convention` | `pair_basis` is `systematic` |
| `table_ref` | `pair_source` is `table` |
| `figure_scope` | the label appears in the ambiguous-labels list |
| `order_counts` **and** `order_corroboration` | the assignment rests on order |
| `order_corroboration` | `order_reversed` is true |
| `alternative` | `ambiguous` is true |
| `change_quote_kind` | the record is table-derived |
| `row_before`, `row_after`, `column`, the units and the reported numbers, and a `table_ref` carrying **both a page and a table** | `change_quote_kind` is `table_transcription` (§6) |
| `hypothesis_role_quote` | `hypothesis_role` is populated — on the pair, or once on the episode |

**Every outcome:** `endpoint` (**naming a measured quantity**, not a quality — §5), `observed_direction`,
and `objective_met` (where `null` is a valid answer). Then: `observed_direction_basis` whenever the
direction names a sign, `direction_quote` whenever that basis is the author's qualitative comparison,
`objective_met_basis` whenever `objective_met` is set, and the unit fields of §6a whenever the printed
unit is not the true one.

**Everything else is optional, and a null is a finding.**

### The checker

Run it on every paper before you send it. Python 3.9 or later; standard library only, nothing to
install. Keep `check_my_submission.py` and `outcome_semantics.py` in the same directory — the checker
imports the second one at run time.

```
python3 tools/check_my_submission.py <your-submission>.json <the-packet>.json
```

The packet argument is optional and you should always give it: without it the checker can still
verify the schema, the enumerated values and the required fields, but it cannot check your quotes
against the paper text, cannot check your compound labels, and cannot warn you about a damaged
packet — which is most of what it is for.

**What a pass looks like.** The last lines of a clean run are:

```
0 error(s), N warning(s).
Warnings are for a human to read, not a gate: ...
```

and the exit status is **0**. Any non-zero count on the left of that line is a failure: the run
prints one `ERROR` line per problem, each naming the episode or pair it is about and the rule number
behind it, and the submission is not ready. Exit status **1** means errors; exit status **2** means
you gave it the wrong arguments.

**Errors must be fixed. Warnings are yours to judge and do not gate anything** — the checker says so
itself, in those words, on every run. No program can recognise every chemical group name, so a clean
run is not a pass on the rules that matter, and an unexplained warning on a correct record is the
expected case, not a problem. Do not rewrite a correct record to silence a warning. If a warning is
wrong, say so in the metadata file and leave the record right.

**If you believe the checker itself is wrong, say so and keep your reading.** It has been wrong
before: in the reference run a defect in its own compound-range matching raised 9 of the 65
first-attempt errors, and the remedy its message suggested was blocked by the same bug that raised
it. An extractor who reports "the checker rejects this and I believe the record is correct, here is
why" is doing the job correctly. Quote the checker's sha256 from the bundle manifest when you do,
so we can tell which version produced the message.

Then record what the run told you in the metadata file — §9 lists every field, and the first-attempt
result is one of them whether it passed or not.

## 9. What to deliver

**Per paper, two files, named after the packet you were given:**

| file | contents |
|---|---|
| `<paper>.json` | the submission: one JSON object with `paper` and `episodes`, in the schema the rules document specifies. UTF-8, no byte-order mark |
| `<paper>.meta.json` | the metadata below. One object, same name stem |

**The metadata file, every field, every paper — including the papers that yielded nothing:**

| field | what goes in it |
|---|---|
| `minutes` | how long the paper took you, start to send, rendering included |
| `first_attempt_passed_checker` | `true` / `false` |
| `attempts` | how many runs of the checker it took |
| `first_attempt_errors` | the `ERROR` lines of your first run, verbatim, if it failed |
| `checker_sha256` | the checker's hash from the bundle manifest |
| `bundle_rollup_sha256` | the roll-up hash `verify_bundle.py` prints |
| `ambiguities` | each point where the rules genuinely did not decide, in one sentence each |
| `packet_defects` | each place the packet cost you a pair — a lost table, a missing label, a damaged unit |
| `pages_rendered` | the pages you had to render, and what each one settled |
| `yield` | pairs, episodes and outcomes you recorded. Zero is an answer |

**First-attempt failures are reported separately from final validity.** They measure the clarity of
the rules, not your competence, and a hidden one costs us more than a made one: a rule that half the
extractors read the same wrong way is a rule we must fix before the next three thousand papers, and
we can only see it in these fields.

Send one batch per agreed tranche, as a single archive of the two files per paper and nothing else.
No spreadsheets, no prose summaries, no edited copies of the bundle.

## 10. How a submission is accepted, and how it comes back

Three stages, in this order. The first is automatic and immediate; the other two are people, and they
run on a sample rather than on everything.

1. **Mechanical check.** Enum values, required fields, quote presence, label validity. In the
   reference run, **about one submission in four failed this on the first attempt** — and nearly all
   were clean after a single correction round, with roughly a fifth of those failures caused by bugs
   in the checker rather than by the submission. Expect to be sent work back; it is normal, it is
   budgeted, and a first-attempt failure is not held against you.
2. **Identity and structure verification.** We map your labels to structures and check the structural
   difference against your stated modification. This is where a plausible number attached to the
   wrong molecule gets caught — and, in the audited corpus, where most faults were.
3. **Sampled scientific audit against the source PDF.** An independent reader scores a sample of your
   records on attribution, faithfulness, structural consistency, identity and outcome numbers.

**What gets a record rejected, in order of how often it happened:** a direction that contradicts the
printed number; an undeclared extra change between the two compounds; an objective built on a results
sentence; the authors' own decision recorded as someone else's; a stereocentre asserted, erased or
half-specified against what the paper says.

### Accepted, returned, or set aside

A paper comes back with every finding on it at once, as a list keyed to your episode and pair ids,
each naming the rule behind it. There is **one correction round per paper by default**: you return the
corrected submission and an updated metadata file, and that is normally the end of it. A second round
happens only where the first correction raised a new question, and a paper never goes round three
times without one of us saying in writing what is unresolved.

| outcome | what it means |
|---|---|
| **accepted** | the mechanical check is clean and nothing in verification or audit contradicts the record. Paid in full |
| **returned for correction** | fixable findings. Correct and return; paid in full on acceptance. **Expect this** — in the reference run 42.5% of submissions needed at least one further round, and 23.3% failed the mechanical check on the first attempt. Neither figure counted against anybody |
| **record withdrawn** | one record cannot be made right — the paper does not support it, or it cannot be reconciled with the structures we hold. The record is dropped; the rest of the paper stands. Not a fault unless it is a pattern |
| **set aside** | the paper is unworkable from the packet as given — the table is lost beyond rendering, the labels do not resolve. **Paid for the work done.** Say so early rather than filling the form |

A paper is **not** marked down for low yield, for `null` objectives, for `not_determined` directions,
for `unverifiable` stereochemistry, or for flagged ambiguity. It is marked down for a record that
reads as certain and is not. That asymmetry is the whole design.

**On the qualification exercise:** 10 of 12, with S1, S3, S4, S8(d) and S9 required, and the reasoning
scored alongside the answer. It is marked once, against a key held internally. A candidate who has
seen that key has to be re-qualified on a fresh item set, so if you are ever sent one, tell us — it
is our mistake, and it costs you nothing to report and your qualification to conceal.

## 11. When the rules do not fit the paper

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
