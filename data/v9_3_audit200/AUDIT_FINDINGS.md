# 200-pair audit — findings log

**Reading discipline, binding.** Predicted-faulty was oversampled ~8x (80 of 200 vs a 4.9% base
rate). **No per-auditor rate in this log is a corpus rate.** All pooled figures must be reweighted to
the population at scoring time, with raw counts shown beside every weighted estimate.

## A-1 — THE TABLE PROBLEM IS RECOVERABLE: the tables are raster images in the SOURCE PDFs (a00)
a00 verified **24/24 records against the PDFs, 0 unverifiable**, and did it by **rendering pages at
250 dpi** because 8 of its 16 papers have tables that are images with no text layer: doc_16342
(Tables 1-4), doc_13917 (Table 2), doc_129713 (Table 1).

**7 of 24 records (29%) carry no values for this reason, and a00 read every one of them off the
rendered page.** This reframes the single largest yield defect of the campaign. Packet repair was
never going to recover these tables, because there is no text to repair -- `pdftotext` cannot see a
raster table and neither can any downstream guard. doc_57816's 18 absent tables and doc_105774's
three lost SAR tables plausibly belong to the same class.

**It is not a repair bug; it is a missing OCR step, and the evidence is that the data is fully
recoverable.** a00: *"A table-OCR step would recover every one of them."* This is now the strongest
single production-yield finding in the campaign and it changes the standing conclusion that table
loss should be accepted as a documented limitation.

## A-2 — confirmed record faults (a00)
**doc_17246/e0/p14 -- wrong-parent outcome values.** `values_before` are compound **1**'s Table 6
values (breast 3.5, melanoma 7) while the recorded parent is **14**, whose own Table 1 values are 0.7
and 6. **Breast is wrong by 5x.** The record's own `pair_note` says *"The parent here is 14, not 1"*
while its `outcome_note` explains the values as compound 1's -- the note was **carried over from the
13 sibling pairs whose parent IS 1**. Direction survives by coincidence. This is the silently-wrong
class: a plausible number attached to the wrong molecule, invisible to every automated check we have.

**doc_16893/e3/p37 -- mapped product is a different compound.** Chart 3 defines R as
6-(2-hydroxyethoxy)benzothiazole-2-sulfonamide; the mapped product esterifies the ring oxygen
directly and drops both -OCH2CH2- spacers. a00 proved it by formula: mapped = C28H31N7O14S4,
DTPA+2R-2H2O = C32H39N7O16S4, and the mapped formula is exactly DTPA+2**Q**-2H2O for Chart 3's
6-hydroxy analogue. **The record's "5R2" is 5Q2.** Values are from the right rows; the fault is
purely in the structure mapping.

## A-3 — THE 1000x FAULT IS IN THE PAPER, not in our records (a00)
doc_128818: **Fig. 3 gives AV-2 hBACE-1 IC50 = 254 uM; section 2.3.4 of the same paper says
"(IC50: 0.254 uM)".** A text-only extractor takes the prose and is 1000x off. **This record escaped
only because it recorded no outcome.**

So `unit_suspect` is catching a real defect in the published literature, not an artefact of our
pipeline -- which raises the value of fix 2 (propagation) and means the flag must survive to the
consumer rather than being treated as noise. The same paper also contradicts itself on substituent
positions; the mapping followed the figure and is right.

## A-4 — the structure mapping ASSERTS stereochemistry the papers explicitly disclaim (a00)
**11 of 48 endpoints came out `stereo_class = representation`.** Mapped SMILES over-specify
double-bond geometry the papers never assign **and often explicitly deny**: doc_16342's oximes 62/64
(NMR doubled ~70:30, an E/Z mixture), doc_76467's 5-arylidenes (*"observe E- and Z- isomers
separately"*), doc_17246's hydrazone. The mapping also silently **drops** stereocentres the papers do
fix -- doc_13344's spiroglumide *Rectus* centre, doc_8136's second ring-fusion centre, which makes
VII-15 indistinguishable from the cis diastereomer VII-18 that Table I lists separately.

a00's framing is the important part: *"These assertions come from the structure mapping, not the
extractors, and they will train a model to predict a geometry the literature does not support."*
Silently-wrong class, originating in the identity layer rather than in extraction.

**And it produces a null edit:** doc_83963/e3/p5, a chiral-resolution pair, has
`parent_smiles == product_smiles` byte-for-byte with a non-zero delta -- *"the model sees identical
input and output."* This independently confirms the 13 identical-endpoint-SMILES pairs found in the
corpus characterisation. Resolution pairs need stereo-aware mapping or exclusion.

## A-5 — rule 8c vindicated, and a contract gap confirmed at record level (a00)
doc_129713's "respectively" list is printed in an order **the structures refute**; the extractor
rejected the printed order and mapped by fluorine count, and Table 1's drawn R groups plus the
Experimental names **prove the extractor right and the paper wrong.** doc_13344's clause has inverted
adjectives and was also caught. a00: *"Keep the rule; it is catching exactly what it was written
for."* Sixth and seventh confirmation.

Against that, `pair_basis` is applied inconsistently **within a single submission**: doc_47097 gives
`stated_series` on 13->16 and `systematic` on 13->23, *"same table, same stated parent, same shape of
prose sentence."* Since `pair_basis` is what downstream weighting keys on, this is the fourth
independent confirmation that it needs a worked example.

## A-6 — no reversed directions in a00's 24
**22 of 22 recorded directions check out against the PDF**; the other 2 recorded none. One of the two
faults hunted for specifically was not found here.

## A-7 — process items for a 3,000-paper run (a00)
- **Search the Experimental for the IUPAC name before declaring a column reading an inference.**
  doc_83263's record calls an R1 = 6-position reading *"an inference, not something the table
  states"*, when the Experimental names settle it outright (15 = 6-methoxy, 16 = 5-methoxy).
- **Elemental formulas in Experimental sections are not a safe validator**: doc_129458 prints
  "C29H27N5O6 (555.17)" for 10k, copy-pasted from 10j where that formula is 541. **The reported
  MASSES were right in every case checked** -- formula-vs-mass agreement validates better than
  formula-vs-SMILES. (This bears directly on the correction layer's formula channel.)
- **Salt/counterion state is unreliable in both directions**: doc_83263's compound 15 is a free base
  in the body and a hydrochloride in the Experimental title of the same paper, and the mapping
  carries `.Cl` on the product but not the parent of the same pair.
- **Quotes swallow whole tables** (doc_16893's objective_quote dumps the IOP and ocular-distribution
  tables mid-sentence; doc_13344/e2/p9 swallows Scheme 1's caption, the masthead and the copyright
  line). Verbatim-present, unusable as quotes. A length cap or table-boundary guard fixes it.
- **Leading-rule slip at the objective rung**: 2 records build the objective on a results sentence
  (*"revealed that"*, *"the data of Table 1 show that"*) and still set
  `intent_class = author_stated_intent`. A checker warning on objective quotes containing
  "showed/revealed/indicated that" would catch both.
- **8 of 24 product_revealing at the deepest rung, and 5 are pure degree-of-freedom collapse**
  (homologation, mono->bis, resolve-the-racemate, chalcogen swap, scaffold hybridisation) *"that no
  wording can fix"* -- as rule 1b itself predicts. **The downstream leakage filter is load-bearing**
  and cannot be replaced by better phrasing.
- Attribution errors **reproduced across an independent second reading** (doc_16893/e4/p19 and p8,
  both `source_remove = reported` where the authors describe their own decision motivated by prior
  literature -- that is `prior_knowledge_applied` on a FIRSTHAND decision, rule 9b). Reproducing
  across readers makes it a **contract-comprehension problem, not a slip**, and rule 9g's own
  provenance-marker requirement is unmet in both.
- Keep as an extractor training example: **doc_8136/e6/p3**, which reconstructed a non-obvious
  column order (alpha / dopamine / ED50, not the order the header suggests) from three independent
  cross-checks. a00 rendered the printed header and confirmed it exactly right.

## A-8 — SECOND auditor confirms table rendering, and corrects my brief (a04)
a04 independently: **8 of its 15 papers have tables that render perfectly from the PDF at 3x zoom**
with PyMuPDF, recovering values for doc_16342 (4 tables), doc_13917, doc_72897, doc_14086, doc_13344,
doc_76255, doc_121876, doc_129493. **doc_13917's own paper_note says 21 of 29 pairs lost
`value_after`; a04 reports all 21 are recoverable.** And in doc_129493's case the rendered table
**resolved a paper-internal contradiction the extractor had correctly flagged as unresolvable**.

Two auditors, 16 papers between them, same conclusion by independent routes. **A render-and-read pass
must run before any "value not available" is accepted.**

**a04 also corrects the brief I wrote.** I told auditors *"the PDF is the authority."* a04's finding
is that **the OCR damage is in the PDF's own text layer**, not only in the packet: in 1990s-2000s ACS
PDFs `=` prints as `)`, `+-` as `(`, alpha as capital `R`, beta as `a-circumflex`. So `"IC50 ) 20 nM"`,
`"6.9 ( 0.3"` and `"the R-epimers"` are **source** artefacts, and an extractor told to trust the PDF
text is still misled. The correct instruction is **"render the page,"** not "trust the PDF." a04 flags
the nastiest case: in doc_14086 a genuine CIP `R` and alpha-printed-as-`R` occur **in the same
string**. This also explains the campaign-long alpha->`R` finding at its true source -- it was never
our repair.

## A-9 — FIRST confirmed wrong direction, and table loss caused it (a04)
**doc_129493/e3/p5 records `observed_direction: unchanged` where Table 1 prints p-ERK IC50
45 nM -> 73 nM, an increase.** Rule 9c anchors direction to the number; the extractor anchored on the
authors' qualitative *"no further benefit"* **because Table 1 was missing from the packet** -- and it
renders fine from the PDF.

This is the first *confirmed* instance of the category the direction-enum fix addresses, and it
matters that the cause is not extractor carelessness: **the missing table forced it.** Fix 1 (the
additive enum) and the OCR step are therefore the same defect seen from two ends, and the OCR step
would have prevented this record outright.

## A-10 — FIRST confirmed stereochemical contradiction (a04)
**doc_13344/e3/p5: Table 4 prints conf(*) = R for compound 72; the product SMILES encodes S**
(copied from 54). a04 checked CIP priorities in **both** the alpha- and gamma-amide frames and
confirmed they are identical, so **S and R here are genuinely opposite configurations, not a CIP
artefact of the regiochange.** Consequence: *"under the table this pair carries TWO changes, not one,
and the authors' 'about one-half the affinity' is then not a clean regio comparison."*

Undeclared, and notably the same submission flags this paper's 33/34 conflict carefully -- so the
check simply was not run on this pair. a04's recommendation is the right automated remedy and is
cheap: **compare the SMILES' CIP labels against any configuration column printed in the source table.**
Note also that doc_13344 defines the spiroglumide centre in the parent SMILES and leaves it undefined
in the product, **affecting all 77 pairs from that paper.**

## A-11 — the objective rung is where extractors slip, and it is mechanically detectable
**Seven instances across two auditors** (a04: 5 of 24; a00: 2 of 24) of the same shape: `objective_quote`
is a **results** sentence -- *"revealed that"*, *"led to"*, *"the data of Table 1 show that"*,
*"resulted in"* -- and `objective_text` reads it backwards as an aim, while `intent_class` still says
`author_stated_intent`.

a04: *"the single most common defect in my sample, and the same extractors get it right elsewhere, so
it is an inconsistency, not a misreading."* Both auditors independently propose the same fix: a checker
warning when an objective quote contains those phrases unless `intent_class = author_interpretation`.
**This is the leading rule's main failure mode in practice and it costs one regex.**

## A-12 — still no reversed direction and no dropped-unit 1000x in 48 audited records
a04 checked every outcome against its printed column header, **including three traps that look like
the fault and are not**: doc_13344's superscript `10^-8`, doc_129493's surviving micro signs, and
doc_76255/e3/p7, which **deliberately reverses the paper's printed "52 vs 53" order to follow the
named change and declares the reversal in `episode_note`.** a04's verdict on that last one is worth
keeping: *"That one is correct, not a fault; if a checker flags it, the checker is wrong."*

So across 48 records and two auditors: **zero reversed directions, zero dropped-unit 1000x in the
records**, and the one true 1000x found anywhere is **in a published paper** (A-3).

## A-13 — further a04 items for production
- **Figures, not only tables**: doc_128818's AV-2 structure **and its three IC50 values exist only in
  Fig. 3**, which the packet dropped. The extractor's inference of AV-2 from prose was exactly right
  but recorded `n_outcomes=0` where two outcomes were printed.
- **Formula agreement was perfect everywhere a04 checked** (RDKit vs printed/HRMS) while
  **configuration was not checked at all by extractors** -- which, with a00's A-7 finding that printed
  formulas are themselves sometimes copy-paste errors while masses are reliable, says the validator
  should be formula-vs-mass plus a CIP-vs-table check.
- **~1/3 of valid records carry no reasoning at all** (`n_levels_populated = 0`). The contract permits
  it; **the packets and brief should set that expectation so extractors do not invent levels to fill
  the form.**
- Four more applicability/attribution faults: doc_76467/e2/p37 (`different_modification` -- the
  recorded reasoning is about an ester->amide isostere, the pair is a lactam **ring expansion**, and
  the record admits it in `pair_note` yet still attaches all three levels); doc_128818/e0/p12
  (`extra_change` -- an undeclared 2-phenyl deletion and 6,7-dimethoxy addition); doc_76255/e3/p7
  (`reported` where the work is the authors' own); doc_13344/e2/p3 (the episode's hypothesis is about
  **aromatic** amino groups, the product carries dipropylamino).
- **The habit that made this audit tractable should be rewarded in the external brief**: a04's best
  records (doc_13917, doc_14086's hand-rebuilt truncated table, doc_129493's contradiction analysis,
  doc_121876's label trap) all **stated the reconstruction rule explicitly and told the reader what to
  re-check.**

## A-14 — THE DECISIVE FINDING: image tables cause WRONG records, not merely missing ones (a02)
a02 found **3 wrong directions in 24 records**, and established that **all three arise where the
table was unreadable and `observed_direction` was taken from author prose**:

- **doc_124288/e3/p1 — direction REVERSED.** Mouse CLi recorded `increase`; Table 6 prints
  28 = 2.5 -> 29 = 1.8 mL/min/g, a **decrease**. Cause: *"the Cli was above our targeted level of
  <1 mL/min/g"* read as a comparison with 28 when it is an **absolute threshold**.
- **doc_97455/e3/p0 — `unchanged`** from *"provided no significant increase in binding"*; Table 3 (an
  image) gives 6.1 -> 8.6 uM, an increase.
- **doc_129493/e3/p4 — `unchanged`**; Table 1 gives p-ERK 45 -> 92 nM and SOS1 3.8 -> 10 nM.

With a04's doc_129493/e3/p5 that is **four confirmed wrong directions, every one of them downstream
of an unreadable table.** The chain is:

> image-only table -> no values reach the packet -> direction inferred from prose -> **a scientifically
> wrong record that no automated check catches**

**This inverts the position I held this morning.** I had table loss in the accept-and-document column
on the grounds that it produces *missing* records. It produces **wrong** ones too, through the
direction channel, and the direction is the single field most likely to be consumed as a training
label. Table rendering is therefore the **top production fix on CORRECTNESS grounds**, not only the
largest yield item.

**Prevalence: 7 of a02's 20 papers (35%) have raster tables**, recovered in full by rasterising at
190-200 dpi (doc_16342 T1-4, doc_97455 T3, doc_110994 T2, doc_129493 T1-2, doc_125133 T3-10,
doc_113700 T1, doc_124288 T2+T6). Third independent auditor, same conclusion. a02: *"without it ~25%
of records ship with no outcome values at all."*

**a02's rule refinement is better than the one I proposed** and should go into fix 1 verbatim: when
the table is unavailable, `observed_direction` must be recorded **unverifiable, never inferred from
prose** -- *plus* an explicit **assay-noise clause**, because doc_124288's INMAC 6.6 -> 6.4 with a
stated SD <= 0.4 is a case where `unchanged` is **correct**. A bare "any change is a direction" rule
would manufacture a different error. doc_53924/e0/p0 is the model case to cite in the contract:
direction from the number, `objective_met = False` from the authors.

## A-15 — stereochemistry is the weakest axis: four distinct failure modes in 24 records (a02)
- **Total erasure**: doc_16418/e1/p2, (N)-methanocarba-ATP recorded with **zero** stereocentres
  defined (RDKit: 7 unassigned) while the parent ATP is fully specified -- the pair is
  stereochemically asymmetric.
- **Half-specified**: doc_8136/e6/p4, only one of two ring-fusion centres defined, so the SMILES
  **cannot distinguish VI-13 from VI-14, VII-15 from VII-16 ((+)/(-)-PHNO), or trans from cis
  VI-17** -- *"four separately assayed compounds collapse onto two strings."*
- **Single enantiomer asserted for a racemate, and the wrong hand**: doc_110994/e2/p0 records parent
  12 as (S); the paper says *"racemic compound 12"*, Table 2 draws no stereobond (a02 checked at
  **900 dpi**) and the **bound enantiomer is (R)**.
- **Gratuitous over-specification**: doc_15285/e3/p0 fixes an amidine C=N the paper leaves undefined.

With a00's 11-of-48 `representation` rate and a04's confirmed R-vs-S contradiction, **three auditors
independently make stereochemistry the weakest axis in the corpus**, and the faults originate in the
**structure mapping**, not in extraction. a02's proposed check is mechanical and cheap: unassigned-centre
count on both endpoints, plus a flag when the paper contains "racemic" / "(+)-" / "(-)-" / "trans-" /
"cis-" near the compound label.

## A-16 — a genuine rule 9 vs rule 2 conflict, structural not careless (a02)
Outcome language appears in `change_quote` in **7 of 24 records** (doc_47097 x2, doc_16342/e3/p14,
doc_129493 -- which carries *"5-fold"* and IC50 figures, an explicit prohibition -- doc_9709,
doc_83263, doc_129458).

a02's diagnosis: *"It is structural: rule 2 demands the quote name a compound, and in these papers
the only compound-naming sentence is a results sentence."* So the two rules cannot both be satisfied.
**Remedy: relax rule 9 for `change_quote`, or let rule 2 accept a table-row reference instead.**
This is the same shape as F-R71's glued labels -- two rules whose intersection is empty on a real
packet -- and it is the second such conflict confirmed at record level.

## A-17 — defects in the AUDIT RECORDS themselves, i.e. in my export (a02)
Not extractor errors. Mine.
- **`order_counts` is absent from the flattened schema entirely, so rule 8c compliance cannot be
  audited at all** -- and 3 of a02's records set `assignment_by_order = true`. Given that rule 8c has
  now been vindicated seven times, exporting a corpus in which its own compliance field is missing is
  a serious omission. Same class as F-R6 (`pair_basis` silently dropped).
- Multi-element fields are joined with `" || "` and **can repeat one quote twice**
  (doc_124288/e0/p5's `constraints_quote`), which breaks naive quote checking.
- **Values can carry footnote letters as strings** (`"0i"` in doc_14594/e2/p9) and will break numeric
  parsers downstream.
- Packet text **splices tables mid-sentence** (doc_16893's `objective_quote` carries a page header and
  two whole tables inside one span); the `' ... '` split exists for this and was not used, so quote
  verification tooling reports **false fabrications**.

## A-18 — papers contradict themselves often enough to need a policy (a02)
doc_17443 (51's regiochemistry: Tables/Results say piperidine-2-carbonyl, Experimental synthesis and
NMR say isonipecotyl = 4-carbonyl, **MS cannot discriminate**), doc_16342 (28 is thieno[2,3-d] in
Results, [2,3-b] in Scheme and Experimental), doc_47097 ("3,5-" printed twice where Table 1 says
3,4-), doc_129458 (one wrong elemental formula copy-pasted across 10j/10k/10l).

**In every case the extractor handled it well** -- verbatim quote plus an ambiguity flag. a02's
recommendation: keep that behaviour and **make `source_conflict` a first-class identity value**.

## A-19 — U+2212 confirmed at codepoint level in a modern paper (a02)
doc_113700 prints compound ranges with **U+2212 MINUS** (`"(5m-5p)"`), verified at codepoint level in
the PDF. This independently corroborates F-R20 from the source side. a02 is careful to note the limit
of its own evidence: it did not read the checker, so *"the checker's behaviour itself is untested by
me"* -- the character claim is confirmed, the defect claim is inherited.

## Audit tally so far (3 auditors, 72 records) — NOT corpus rates
Confirmed: **4 wrong directions** (all downstream of unreadable tables), **6+ stereochemistry defects**
across 4 modes, **2 wrong/mis-mapped structures**, **1 wrong-parent value set (5x error)**, **4
attribution errors** (one reproducing across an independent second reading), **5 undeclared extra
changes**, **1 applicability failure**. Still **zero reversed pair directions** and **zero
dropped-unit 1000x in the records**; the one true 1000x is in a published paper.

## A-20 — THE 1000x FAULT IS REAL, AND THE EXPORT IS THE LAST LINK IN ITS CHAIN
**doc_98319, found independently by a01 (`/e0/p5`, `/e3/p16`) and a06 (`/e0/p5`, `/e4/p18`).**
Both rendered the table header (a01 at 400 dpi) and both report the same mechanism:

> the PDF prints **"IC50 (uM)"** -> **the PDF's own text layer renders the micro sign as "m"** ->
> the packet says **mM** -> the structured `units` field stores **"mM as printed"** -> **the flattened
> record has no `unit_suspect` column** -> a consumer reading structured fields inherits a **1000x
> error with no flag**

**The extractor caught it.** It diagnosed the substitution correctly in prose under rule 9c-bis and
said so. The failure is entirely downstream: the structured field kept the wrong unit, and the export
has nowhere to carry the warning. a06: *"a consumer reading only structured fields inherits a 1000x
error with no flag."*

This is precisely the chain fix 2 addresses, now confirmed end to end on a real record rather than
inferred. A second latent instance: **doc_52902/e2/p0 stores before = 0.083 (uM) and after = 12 (nM)
with the `units` field EMPTY** -- only free text prevents a 145x error, and a01 recovered the true
matched pair (0.083 -> 0.012 uM) from the image-only Table 2.

## A-21 — CORRECTION: reversed directions DO exist. My earlier "zero reversals" is superseded.
I reported after 72 records that no reversed direction had been found. **Two have:**
- **doc_60171/e4/p6 (a05) — REVERSED.** Enzyme-to-cell shift recorded `increase`; the recovered Table 2
  gives 7a Ki 2.1 / U-87 377 and 16i Ki 1.0 / 136 -- **the shift FELL 180 -> 136** and cellular potency
  improved 2.8x. The authors' sentence compares 16i to the *other* piperazines 16h/16e, not to 7a.
  *"A result statement re-attached to the wrong pair."*
- **doc_124288/e3/p1 (a02) — REVERSED.** CLi recorded `increase`; Table 6 gives 2.5 -> 1.8, a decrease.
  An absolute threshold (*"above our targeted level of <1"*) misread as a pairwise comparison.

Both were found **only because the auditor recovered an image-only table**. The running total is now
**six wrong directions, two of them outright reversals, and every one downstream of a table the
packet could not read.** The causal claim in A-14 is strengthened, not weakened.

## A-22 — faults REPLICATE across independent auditors, which is the strongest evidence in the audit
Different auditors, different packets, no contact, same defects:
- **doc_17246/e0/p14 wrong-parent values (breast wrong by 5x)** -- found by **a00 and a05**
  independently, both tracing it to an `outcome_note` copy-pasted from the sibling pairs whose parent
  really is compound 1.
- **doc_16893's "5R2" is structurally 5Q2** -- found by **a00 and a05**, both by **exact formula
  arithmetic**, both identifying the missing -OCH2CH2- spacers. a05 adds the mechanism: *"R and Q
  differ only by an ethyleneoxy, so a core-match resolver makes exactly this error."*
- **doc_16893/e4 `source_remove: reported` should be `firsthand`** -- found by **FIVE auditors**
  (a00, a01, a02, a05, a06) across pairs p8, p9, p11, p17, p19, p23. All five give the same reading:
  the authors made the Zn complexes themselves, and what is borrowed is the *motivation*, which
  `hypothesis_role = prior_knowledge_applied` already carries. a00 notes it reproduces across an
  independent second reading. **This is episode-wide, not a slip** -- a contract-comprehension failure
  on rule 9e, and the strongest case in the audit for a worked example.
- **doc_13344 stereochemistry** -- a04 (e3/p5, R vs S), a05 (e2/p8, S vs R), a06 and a01 (e1/p23,
  one of two centres undefined). Four auditors, four pairs, one paper.
- **doc_8136 stereo half-specification** -- a02 (e6/p4), a06 (e2/p4), a01 (e5/p0, identical SMILES).

Replication across blinded auditors is the cleanest signal this audit can produce, and it lands on
**identity, attribution and outcome-provenance** rather than on judgement calls.

## A-23 — SIX of six auditors independently reached the rendering conclusion, and found a SECOND loss mechanism
Image-only tables: a00 8 of 16 papers, a01 4, a02 7 of 20, a04 8 of 15, a05 **~10 of 16**, a06 4.
Every auditor recovered every value it needed by rendering at 170-400 dpi. a05: *"the extractors'
packet-defect claims were correct every time I checked -- this is a pipeline gap, not extractor
error, and closing it would have prevented at least one of the seven faults."*

**a06 found that rasterisation is not the whole story:** apcin's Table 1 is *"a pure VECTOR table with
zero embedded images, yet the packet dropped it -- for a reason that is not rasterisation."* So there
are **at least two distinct table-loss mechanisms**, and an OCR pass alone will not close both. The
vector case should be cheaper to fix, not harder.

## A-24 — my export is missing the two fields the audit most needed (four auditors)
**`order_counts` and `order_corroboration` are absent from the flattened schema**, reported
independently by **a01, a02, a05 and a06**. Between them they hold **at least 10 records with
`assignment_by_order = true` and nothing to check them against.** a06: *"Ship those three fields or the
checker is checking nothing."* Given that rule 8c has now been vindicated seven times and caught two
printed-order errors the papers themselves got wrong, exporting a corpus whose 8c-compliance evidence
is missing is the most consequential omission of the three.

**`unit_suspect` is the third**, and A-20 shows it is exactly where the 1000x error needed to live.

## A-25 — a01's structural insight about leakage, which no amount of rewording can fix
a01 scored leakage on the reasoning **text** fields (what a model is conditioned on) and reports
**8 of 24 product_revealing**. Its sharpest case is **doc_30257/e5/p0, which it calls the best record
in its batch**: the hypothesis names the atom and the position (*"a fluorine next to the ring
junction"*, *"ortho fluoro substitution"*), so from the 4-F parent **the product is determined.**

> *"The records with the HIGHEST-quality prospective reasoning are the ones most likely to leak,
> because a real design rationale names the move."*

This is a property of the data, not a defect in it, and it means the leakage filter is **load-bearing
and in tension with reasoning quality** -- the better the rationale, the more likely it must be
filtered. a06 adds the companion point: rule 1 keeps the installed group out of the text fields while
the contract deliberately permits it in the quotes, so **anyone training on text+quote gets the answer
anyway** and the consumer documentation must say so explicitly.

## A-26 — a fabrication channel with no detection (a06), for the external round
Table-derived pairs are sometimes given a **CONSTRUCTED** `change_quote` rather than a verbatim one --
e.g. *"Table 1, compd/R columns: 43, R = H; 64, R = 4-NHSO2Me"* in doc_76467 and doc_17443. **Rule 5
cannot be checked on these at all**, and a06 states the consequence plainly: *"a paid extractor can
fabricate here with no detection."* Either forbid constructed quotes or require the raw cell text.
This is the single most important external-readiness finding in the audit.

## A-27 — do not use Anal./HRMS formula lines as the identity check (a05, with a00)
**Three papers print formulas that contradict their own compound names**: doc_129458 (6j carries 10j's
formula), doc_52754 (5d's Anal. formula is not the named compound, though the found percentages are),
doc_17246 (the trivial name says diacetyl, everything else says diacetoxy). a05: *"IUPAC names in the
Experimental are reliable; the formula lines are not."* a00 independently found doc_129458's
copy-pasted formula and reported that **masses were right in every case checked**.

Bearing directly on the correction layer's formula channel: it should validate **formula against mass**
and **CIP against any printed configuration column**, not formula against SMILES.

## A-28 — two faults a05 says are mechanically detectable, and it is right
1. **Assert that `values_before` comes from `parent_label`'s own table row.** Catches the doc_17246
   5x error exactly -- and that record's own `outcome_column` field *says* "compound 1 from Table 6"
   while `parent_label` says 14. The contradiction is already in the data.
2. **Where a paper states a naming convention for conjugates, recompute the product formula from it.**
   Catches the 5R2/5Q2 substitution exactly.
Both are cheap, both catch replicated faults, and neither needs new extraction to validate.

## A-29 — VECTOR tables confirmed with hard numbers: a class no text extractor can ever reach (a09, with a06)
**doc_13917 p.6: 0 embedded images, 1,073 vector drawing objects, 1,102 text characters** -- and a text
search for `"4Cl-Ph"` or `"1.4"` **returns nothing**. a09: *"No text-based extraction can ever recover
these."* With a06's apcin Table 1 (*"a pure vector table with zero embedded images, yet the packet
dropped it"*), **the vector-table class is now confirmed twice with instrumentation.**

This splits the table problem in two and the halves need different fixes:
- **raster tables** -> OCR / render-and-read (six auditors confirmed recovery at 170-400 dpi)
- **vector tables** -> the glyphs ARE in the file as drawing objects; neither OCR nor `pdftotext`
  reaches them. Rendering works because it flattens the vectors to pixels.

a09's estimate: *"roughly 40% of pre-2010 ACS papers in my sample need it, and it is exactly where the
direction faults hid (fault 2 was only findable by rendering)."* 6 of its 14 papers lose the key
activity table from the text layer entirely.

**Design-strategy FIGURES carry lead-compound data too**: doc_128818's Fig. 3 holds AV-2's structure
**and** its hAChE/hBChE/hBACE-1 values. The record states *"the structure of AV-2 appears nowhere"* --
true of the text, false of the paper. One rendered figure *"turned an identity I was ready to call
unverifiable into verified, and supplied a complete two-endpoint outcome the packet had lost."*

## A-30 — `hypothesis_role_quote`: the contract DEMANDS a quote and never names a field
Verified: **`hypothesis_role_quote` appears 0 times in CONTRACT.md**, while contract line 373 states
*"`hypothesis_role` needs its own quote."* The exporter has a `hypothesis_role_quote` column; a09
reports it **empty in 24 of 24 records while `hypothesis_role` is non-`unclear` in 16 of 24**.

And two extractors independently reported **inventing the field name** to satisfy the rule (x16: *"rule
9b asks for a `hypothesis_role` quote and names no field -- I invented `hypothesis_role_quote` on all
six"*; y01 logged the same). So a universally-unmet contract requirement is explained: **there is
nothing to put the quote in.** Clean contract defect, one line to fix, and it is the only requirement
in the contract with a 0% satisfaction rate.

## A-31 — [RETRACTED, see A-34] my "correction" to a09 was itself wrong
a09 reports *"`pair_basis` -> `enumeration_class` mapping, which rule 4e calls 'fixed and total',
violated in 4/24 (17%)"*. The inconsistency is real -- the corpus cross-tab shows `explicit` ->
`systematically_enumerated` **638 times** and `systematic` -> `explicitly_discussed` 83 times -- but
**the cause is not extractor error and rule 4e does not define this mapping.**

Verified: **`enumeration_class` appears 0 times in CONTRACT.md and 0 times in the checker.** It is
**derived by the exporter** (`export_review_package.py:143`) from `intent_pair_link`,
`assignment_by_order`, `before_inferred` and `pair_source` -- **not from `pair_basis` at all**:

```python
if pair.get('assignment_by_order') or pair.get('before_inferred'):
    return 'systematically_enumerated'
if link in ('explicit_reference', 'explicit', 'stated_series_parent'):
    return 'explicitly_discussed'
```

So two fields built from different inputs disagree, and **nothing ever said they should agree.**
Extractors did not violate a rule; an analysis heuristic is being read as though it were the
contract's own taxonomy.

**Why this matters beyond bookkeeping:** the applicability inversion reported earlier in the campaign
-- the 98%-applicable / 79%-firm `systematically_enumerated` band -- **is a band defined by this
derived heuristic**, not by the contract field extractors actually fill in. Combined with x00's F-R84
(there is no `pair_basis` value for "change stated at series level in prose, row mapping from a
table", so such pairs get filed as `systematic`), the band is **partly composed of author-instructed
comparisons misfiled by a heuristic**. That result needs restating against `pair_basis` before it can
be used, and it is a reporting defect of mine, not an extraction defect.

## A-32 — the one-line check that would have caught the null edits (a09)
**doc_8136/e5/p3: `parent_smiles == product_smiles`, byte-identical**
(`CCCN1CCOC2c3cc(OC)ccc3CC[C@H]21`), carrying a **4.3x dopamine-binding loss across a null edit** --
Table I distinguishes VI-11 as the racemate from VI-14 as the (-)-enantiomer. With a01's
doc_8136/e5/p0 and doc_47097/e1/p1, and the corpus characterisation's 13 identical-endpoint pairs,
this is now **four instances across three auditors plus a corpus count.**

a09: *"Add an automatic parent==product check -- it is one line and would have caught fault 1."*
Correct, and it belongs in fix 3's cardinality assertions rather than anywhere clever.

**Also, two auditors found an ID integrity fault**: `episode_id doc_8136__ep4` against
`pair_uid doc_8136/e5/*` (a09 1/24, a01 1/24, same paper). A join on episode number silently
mismatches there.

## A-33 — two more directions flattened, both invisible downstream (a09)
- **doc_13917/e5/p1** -- `unchanged`; the rendered Table 2 gives EC25 **4.3 -> 1.4 uM, a 3x decrease,
  well outside the paper's own +-20% band.** The record took the authors' gloss *"retain the full
  antiischemic potency"* in place of the number. **No values recorded, so it is invisible downstream.**
- **doc_121876/e2/p0** -- `unchanged` on both endpoints, declared as *"cell viability IC50 ... uM"*,
  where the rendered Table 1 shows **52%@300 / 40%@300 for one compound and NA for the other**. Neither
  compound has an IC50 at all, *"so the endpoint and unit do not exist for this pair, and the table
  shows a loss, not no change."*

Running total: **eight wrong directions**, two of them outright reversals. a09's characterisation of
its own two is the one to carry: *"real changes flattened to 'unchanged', not a sign reversal"* --
which is exactly the `unchanged`-with-no-value pattern fix 1 addresses, and exactly what A-14's causal
chain predicts.


## A-34 — RETRACTION of A-31: the contract DOES mandate the mapping, and MY EXPORTER VIOLATES IT
A-31 said `enumeration_class` is not a contract field and that *"extractors did not violate a rule; an
analysis heuristic is being read as though it were the contract's own taxonomy."* **That conclusion was
wrong.** a07 and a09 were right and I was wrong. I searched for the field NAME, found zero hits, and
stopped -- without searching for the MAPPING.

**CONTRACT.md line 554 states it outright:**

> *"`pair_basis` is also where the explicit-versus-enumerated distinction is recorded, and the only
> place it is recorded. ... The mapping is fixed and total:"*

| `pair_basis` | downstream class |
|---|---|
| `explicit` | `explicitly_discussed` |
| `stated_series` | `systematically_enumerated` |
| `systematic` | `systematically_enumerated` |

> *"**Nothing downstream re-derives this from the text.**"*

**The exporter re-derives it from the text anyway** -- from `intent_pair_link`, `assignment_by_order`,
`before_inferred` and `pair_source` -- which is precisely what that sentence forbids. Measured against
the contract's own table:

**914 of 3,021 pairs (30.3%), across 86 papers, carry an `enumeration_class` that contradicts the
contract.**

| recorded `pair_basis` | exported as | n |
|---|---|---:|
| `explicit` | `systematically_enumerated` | **638** |
| `stated_series` | `explicitly_discussed` | 193 |
| `systematic` | `explicitly_discussed` | 83 |

So the defect is **mine, in the export**, and it is worse than either earlier framing:
- a09/a07 read it as extractors violating 4e -> **no**, extractors recorded `pair_basis` correctly
- I read it as a harmless derived heuristic -> **no**, the contract names it and forbids re-derivation

**Consequence for a published result.** The contract itself explains *why* the rule exists: v9.2 left
the distinction to be inferred downstream, *"which is how a stopping rule's artifacts got counted as
properties of the literature (24% / 76% at the time of measurement)."* v9.3 added `pair_basis` to stop
exactly that, **and the exporter reintroduced the same class of error at 30.3%.** Any applicability
result reported over `explicitly_discussed` / `systematically_enumerated` bands -- including the
98%-applicable / 79%-firm figures -- is computed on a field that disagrees with the contract on nearly
a third of pairs, in both directions. **Those bands must be recomputed from `pair_basis` before use.**

**Fix (one line, v9.3.1):** delete `enumeration_class()` and map it straight from `pair_basis`, as the
contract specifies. a07 reached the same remedy independently: *"derive `enumeration_class` from
`pair_basis` and stop accepting it as a free field."* This is the third field-integrity defect in the
same exporter (`pair_basis` dropped, `unit_suspect`/`order_counts` dropped, `enumeration_class`
re-derived), which together argue for fixA's source-vs-export field-loss check being extended to a
**value**-agreement check, not only a presence check.

## A-35 — a07 closes the set: 24/24, and a blinding disclosure recorded as given
a07 delivered the last 24 records, all verified against the PDFs, and is the **only auditor with zero
faithfulness faults (24/24 supported)**. Faults: two more wrong directions
(doc_72701/e2/p9 `unchanged` where the rendered Table 1 gives 38.90 -> 16.64 nM, a 2.3x improvement;
doc_57816/e15/p0 anchored to "potency" rather than the number), a **fourth byte-identical
parent/product pair** (doc_8136/e7/p0), the **sixth** auditor to flag doc_16893/e4 attribution, and
doc_17246/e2/p2 -- **acetoxy encoded as acetyl, two oxygens short**, which is the same systematic fault
a01 (e2/p4) and a05 (e1/p2) found on **three different pairs of that one paper**.

**Disclosure, recorded verbatim because it is a blinding question and mine to judge:** a07 reports it
ran `ls data/v9_3_run/` once and the listing printed filenames including
`ANSWER_KEY_FRESH_DO_NOT_SHIP.json`, `QUARANTINE_PREDICTIONS.run.frozen.json` and
`correction_layer_run.json`, and that it **opened none of them**. My judgement: **blinding holds.** The
binding rule forbids an auditor seeing pair_uid-keyed quarantine status, scope, reasons, tier or
flagged labels; a directory listing carries none of those, and nothing in a07's verdicts keys to
quarantine status. It is disclosed here rather than omitted because an auditor volunteering an
exposure it could have hidden is exactly the behaviour the audit depends on.

**Two more vocabulary/schema gaps a07 found:**
- **`stereo_class` has no "the PDF cannot settle this" value.** a07 recorded `unverifiable` anyway
  rather than guess. Without it *"the axis will silently absorb guesses at scale"* -- the same
  absent-value defect as `observed_direction`, in a second enum.
- **doc_129458 prints the SAME formula (C29H27N5O6) for five different compounds (10j-10n) with five
  different masses**, and the printed **masses match the recorded structures to +-0.01** while the
  formulas are simply wrong. Third confirmation that formula lines are unreliable and masses are not.

## A-36 — CORRECTION: retrospective is 15/200 = 7.5%, and the split within it
**Corrected by the lead, 2026-12-20.** I reported retrospective as 6.5%, which used 12/184 --
a denominator from the pre-fix parser that dropped 56 readings. **The figure is 15 of 200 = 7.5%.**
Third denominator error of the same family in this campaign: always state the denominator and
check it is the one the sample actually has.

The category is NOT a single thing, and the split decides whether excluding it is defensible:

| case | n | meaning |
|---|---:|---|
| **misrepresented as prospective intent** | **10** | a faithfulness FAILURE |
| **correctly identified as retrospective** | **3** | faithful; ineligible as prospective reasoning |
| retrospective incidental | 2 | the auditor's primary fault is on another axis |

**The 10 are one repeating move**, across 6 papers and 6 independent auditors: quote a RESULTS
sentence -- *"the data of Table 1 show that..."*, *"further variations ... revealed that..."*,
*"the results confirmed that..."* -- rewrite it as the prospective objective, and set
`intent_class: author_stated_intent`.

**The 3 do the opposite and do it well**, which is why blanket exclusion was never acceptable:
`doc_16893/e3/p36` sets objective null, `intent_class: author_interpretation`,
`hypothesis_role: post_hoc_explanation`, and an episode note saying in so many words that nothing
in the paper claims the bis-conjugate was made to test whether two heads beat one. Also
`doc_76255/e3/p7` and `doc_52754/e2/p3`. Excluding all retrospective verdicts would have
discarded 3 of 15 records that are correct.

**Detection is a WARNING, not a rejection** (lead's instruction, 2026-12-20). The signal is
results-language in `objective_quote` or `hypothesis_quote` **while**
`intent_class == author_stated_intent` -- the conjunction, not the language alone. The three
correctly-handled records are the negative test cases: a rule that flags honest retrospective
declaration punishes the behaviour the contract is trying to produce. Sent to workstream D with
both the positive and negative case lists.

Reporting rule that stands: retrospective is its own category, folded neither into supported nor
into failed. Faithfulness is **86.5% supported**; the strict usable tier (40.88%) fails
retrospective deliberately, and that is a stated choice, not a measurement.

## A-37 — enumeration research is CLOSED
Lead, 2026-12-20: *"The corrected enumeration results also remove any justification for further
enumeration research."* Workstream E's restratification collapsed the applicability gap between
`explicitly_discussed` and `systematically_enumerated` from **10.9 points to 0.6** on the
contract's own classes -- the band difference was largely an artifact of the mis-derived field.
With the exporter fixed and the mapping test-locked, there is no finding left to chase.

No further enumeration analysis. Any prose asserting that explicitly-discussed pairs are more
applicable than systematically-enumerated ones rests on the mis-derived field and must not be
carried forward. The 98%-applicable / 79%-firm band stays UNAVAILABLE, not corrected: `pair_basis`
exists on 0 of 2,534 v9.2 pairs.

**Workstreams A (audit reconciliation) and E (export integrity) are ACCEPTED and CLOSED.**

## A-38 — CORRECTION to A-14 and to a03's warning: whole-span quote checking produces ZERO false fabrication calls
a03 warned that *"automated quote checking will produce false fabrication calls"* because packet
linearisation splices page furniture and whole table dumps into the middle of real sentences, and
recommended checking sentence by sentence, never whole-span. I relayed that into workstream C's brief
as a requirement.

**Workstream C measured it and the warning is wrong.** Whole-span containment produces **0 false
fabrication calls across all 756 audited spans.** The contamination a03 correctly observed does not
break containment, because the spliced furniture sits *inside* a span that still contains its source
text.

**The real defect is the opposite shape**, and C built the right check for it: `quote_contamination()`
catches the **20 spans (2.6%) that PASS containment while being unusable** -- doc_13344's ~2,500-character
`change_quote` of table dump, ISSN line, copyright and running head wrapped around two genuine sentences
is the exemplar. A span can be fully verbatim and still be garbage.

So both sentence-level and whole-span are now reported side by side, and the operational fix is a
contamination measure rather than a containment measure. a03's observation was right; its inference
about what would go wrong was not, and mine was wrong for repeating it without measuring.

## A-39 — table loss accounts for EVERY direction fault it could: 13 of 15, with 2 true negatives
Workstream C, measuring each record's source table from that auditor's own `numeric_check.paper_prints`:

**13 of the 15 adjudicated wrong directions sit on a paper whose source table the detector flags** --
seven vector, six raster: doc_121876/e2/p0, doc_122084/e3/p3, doc_124288/e3/p1, doc_129493/e3/p4 and
/e3/p5, doc_13917/e3/p3 and /e5/p1, doc_16342/e3/p15, doc_45103/e1/p0, doc_57816/e15/p0,
doc_60171/e4/p6, doc_72701/e2/p9, doc_97455/e3/p0.

**The 2 unflagged are TRUE NEGATIVES, not misses.** doc_13344's Table 1 is in the text layer (889
in-region words, 85 numeric, 40 shipped rows), and a08's and a03's own notes place both faults in
`strategy_text` -- an amino-versus-carboxyl error -- not in a lost table. **So A-14's causal claim is
confirmed and sharpened: table loss accounts for every direction fault it could account for.** The
earlier "9 of 15" I put in C's brief is superseded upward.

Corpus-wide: **107 tables lost -- 71 raster, 36 vector -- across 45 of 100 papers.** A further 49 sit in
an `inconclusive` bucket that raises no directive and is explicitly NOT a loss claim.

**Detection is a CONJUNCTION, and that is the finding.** Neither signal works alone: image fraction
alone false-positives (doc_97455 T4 at 0.299, doc_113700 T4 at 0.395), drawing count alone
false-positives (doc_126343 T3 with 251 objects over 51 usable rows, doc_13344 T5 with 308,
doc_122084 T1 with 373). A table is claimed lost only when its body is **absent from the packet** AND
the geometry explains why -- which is why 45% matches the auditors' own per-paper prevalence without
having been fitted to it.

**Body-absence is a DATA-ROW test, not the parser's own `classification`.** doc_121876 ships a 15-row
object marked "usable" whose cells are the ACS watermark (`article-pdf/13/2/188/...`, `by`,
`BAR-ILAN`, `14`). Trusting the classification would have inflated the recovery figure.

Render cost, measured on CPU over 100 papers: **304 ms/paper cold** (228 ms diagnose + 76 ms render),
0 ms render warm. **Extrapolated to 3,000 papers: ~15 min CPU, ~1.4 GB at 200 dpi.** This fills the
`f_render` input workstream H left open in the production cost model.
