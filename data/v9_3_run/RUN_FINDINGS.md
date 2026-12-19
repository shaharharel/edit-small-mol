# v9.3 validation run — findings log (NOT acted on mid-run)

Artifacts are frozen (manifest `ab71275f24073914`). **No change is made to the contract, checker,
correction layer, scorer, packets or brief while the run is in flight.** Everything here is recorded
for the consolidated report and, where it warrants a fix, for a post-validation v9.4.

## F-R1 — checker: U+2212 breaks compound-range parsing (reported by x05, doc_66602)
Packets print compound ranges with **U+2212 MINUS SIGN** (`7−11`, `16−23`), and the checker's
`_quote_spans_label_range` accepts only `-`, `–` or a letter `e` as the separator. Interior range
members are therefore invisible to it, and **four rule-2 errors fired on pairs that were read
correctly**.

- Severity: **non-blocking but costly.** It produced a first-attempt FAILURE that the extractor then
  resolved exactly as the contract prescribes (a second quote span from the Experimental IUPAC
  headings, corroborated compound by compound). So the contract's own remedy worked.
- Why it matters for production: U+2212 is common in this corpus, and a paid human extractor hitting
  four spurious rule-2 errors has no way to know the checker is wrong rather than their reading.
  **This is a strong candidate for the highest-value v9.4 one-line fix.**
- It is NOT fixed now: a mid-run checker change would mean the 120 papers were not all checked by the
  same instrument, which is the thing the freeze exists to guarantee.
- Note this is the same FAMILY as D42.1/D42.2 (`_norm` separator handling), fixed pre-launch for other
  separators. The whitelist approach was the defect; an exhaustive dash/minus class is the fix.

## F-R2 — doc_10342 carries TWO ARTICLES in one `paper_text` (x05)
Chars 0-2571 and 3660-6273 are the **preceding article in the issue** (its compounds 9/12/13/14,
tiazofurin, its own cell lines and Acknowledgment). This paper's title begins at 2572 and its
abstract at 6274.

**The contamination has already reached derived metadata:** `compound_labels_mined` contains `13`,
which exists only in the foreign article. So the mined-label channel can import a neighbouring
paper's compounds. This is the multi-article defect (D41, corrected twice during the pilot) appearing
in the fresh cohort, and it is the first evidence that it contaminates mined labels specifically.

## F-R3 — table loss on fresh papers, three cases (x05)
- **doc_126343**: three of four SAR tables have **no data rows** (Tables 1-3, footnotes only, in BOTH
  `tables` and `tables_original`, so the original is no better), and the object labelled "table 3"
  duplicates Table 4's rows. Cost: **9 conversions lost outright** (20a-i tie to parents only via
  "the corresponding targeting compounds") and ~34 pairs recorded with no substituent and no value.
- **doc_104622**: Tables 1 and 2 arrive as footnotes only; the paper's entire SAR came from prose.
This is consistent with E50 -- destroyed tables cost VALUES, not fabricated values -- and the
extractor again recorded pairs without values rather than inventing them.

## F-R4 — rule 4e needs a worked example for pre-2000 substituent-matrix papers (x05)
Two deliberate low yields, both explained in-record: **doc_10342 (0 pairs)** and **doc_21689 (1
pair)**. Both papers state full design arguments but establish **no parent** -- doc_21689 is a
merged-pharmacophore Letter with 11 targets and no lead; doc_10342 is a complete 6x4 substituent
matrix whose unsubstituted block is never designated a reference. Rule 4e row 4 forbids manufacturing
a parent, so zero is the correct submission.

**x05 flags doc_10342 as where a looser reader would differ most**: ~20 `systematic` pairs are
available off that matrix if one accepts a retrospective Conclusions sentence as a direction. **This
is a live inter-reader variance risk for paid extractors and the single most useful worked example to
add before external extraction.** It also predicts a duplicate-reader disagreement if doc_10342 is in
the duplicate arm.

## F-R5 — recurring contract gaps (x05, in every meta)
- `basis` cannot express "X-ray AND docking", nor "known enzymology".
- `desired_direction` has no value for an endpoint measured with no stated goal.
- An episode with populated reasoning but no recordable pair still requires `no_change_reason`, which
  reads oddly.
- A Markush/class label (doc_10342's `1`, mined-only) is **accepted by the checker as a pair
  endpoint** and should be ruled out explicitly. Note this interacts with the F1 preflight fix, which
  widened accepted labels to include mined ones -- correct for design parents, but it also admits
  class labels. A narrower rule is needed, not a reversal.

## F-R6 — paper-side errors, flagged not corrected (x05)
doc_126343 mislabels the 7-CH3 compound "25c" (Table 4 says 25b) and gives 25g as 248.2 nM against
the table's 348.2; doc_10342's abstract and conclusions contradict each other on its headline C-8
result. Correctly flagged rather than silently reconciled.

## F-R7 — MY DISPATCH DEFECT: 2 of 20 duplicates were not independent (found by x08)
`ASSIGNMENT.json` gave x08 **both** copies of doi `10.1021/jm2000689` (doc_57829) -- entry 4 as
`duplicate`, entry 6 as `fresh`, the same source file, the two packets byte-identical (sha256
`5296b59f…`). The duplicate arm's whole purpose is a reading by a DIFFERENT extractor, so that second
reading measures nothing.

**Cause: mine.** I shuffled all 120 tasks and round-robin assigned them across 20 workspaces, with no
constraint keeping a duplicate away from its original. With 6 tasks per workspace the per-duplicate
collision probability is ~6/119, so ~1 collision was expected and **2 occurred**:
`10.1021/acsmedchemlett.5b00455` (x03) and `10.1021/jm2000689` (x08).

**x08 handled it exactly right and deserves the credit:** it refused to manufacture variation to make
its second pass look like an independent opinion, said so, and emitted a machine-readable
`duplicate_independence: {independent: false}` block. Fabricated variation would have silently
corrupted the one number the duplicate arm exists to produce.

**Correction applied:** both non-independent outputs are retired to `*.NOT_INDEPENDENT` so they cannot
enter the agreement statistic, and naive readers **y00** and **y01** were dispatched for those two
papers. Agreement will be reported over **18 duplicates read independently from the start, plus these
2 re-reads, stated separately.** This corrects an operational error in my own dispatch; it changes no
frozen artifact.

## F-R8 — `table_selection` logs TOTAL DATA LOSS as 100% coverage (x08) — absent-becomes-pass, again
doc_57829's Tables 1 and 2 hold **every structure and every IC50 in the paper** and arrived as
caption+footnote only, in `tables` AND `tables_original`. `table_selection` reports `usable_shipped:
0` yet marks all four objects `superseded_by_repair` with `coverage_by_repair: 1.0` and the string
*"restates 100% of this table's 0 labelled row(s)"*.

**A zero-denominator ratio printed as success.** This is the SAME defect class pf2 removed from the
scoring code in preflight 2 ("0.0% PRODUCT LEAKAGE" over zero judgements), now found in the packet
layer, which preflight 1 built and preflight 2 did not cover. An extractor trusting the log instead of
opening the tables would never learn the data was gone. doc_45103 shows the same caption-only loss
with **no flag at all**.

Not fixed mid-run. **For v9.4 this is the second-highest-value fix after the U+2212 separator**, and
the lesson is that the absence audit should have covered every component that prints a ratio, not only
the scorer.

## F-R9 — doc_57829's labels cannot satisfy rule 2 as shipped (x08)
`compound_labels` glue the paper's number to a vendor code (`'15, SYN 20028567'`, inconsistently
`'18 ,AOP 13801200'`) while the prose uses the bare number. So `before:'15'` fails rule 6, and
`before:'15, SYN 20028567'` cannot satisfy `prose_names_pair` even where the prose genuinely names
both sides. x08 bridged it with Table 3's identity row as an extra verbatim span, documented per pair;
**it notes another extractor would more likely downgrade all 14 pairs to `series_member`**, losing the
explicit/stated_series distinction. Needs a packet-build fix or a rule sentence -- a live inter-reader
variance source, and y01 was briefed to record its own choice rather than copy x08's.

## F-R10 — cross-article contamination in 2 more fresh packets (x08)
doc_9314 and doc_9709 both open inside a DIFFERENT article (a 5-halouracil Experimental and an X-ray
refinement section) and carry that article's Acknowledgment and Registry numbers. In doc_9314 the
foreign compounds are numbered 1/4a/4b against this paper's 1-9, **so a bare-number search can land in
the wrong paper.** With F-R2 (doc_10342) that is **3 of ~12 reported fresh packets** carrying a
neighbouring article -- materially more common in the fresh cohort than the pilot's corrected D41
estimate, and a real risk for paid extractors.

## F-R11 — alpha printing as capital `R` is a CORRECTNESS hazard, not cosmetic (x18) — HIGHEST SEVERITY SO FAR
The alpha->`R` substitution is already in the damage taxonomy as a display defect. x18 shows it is
worse than that: in doc_17220 **"C-9R" reads as a perfectly valid CIP stereo descriptor**, which is a
DIFFERENT CHEMICAL CLAIM from the C-9 alpha face. The corruption does not look like corruption; it
looks like chemistry.

Every other damage class in the taxonomy (`Cl`->`C1`, `=`->`)`, `+`->thorn, micro sign lost) produces
text that is visibly broken and therefore self-announcing. This one produces a plausible,
checker-clean, WRONG assertion that a faithfulness auditor comparing quote to packet would also pass,
because the packet really does say `R`. Confirmed systematic across doc_17220 and doc_16488, so it is
corpus-wide, not packet-specific.

**Consequence for the audit:** a quote containing a stereo descriptor cannot be verified against the
packet alone; it needs the PDF. The 200-pair audit's numerical-verification-against-source-PDF step
must be extended to cover stereo descriptors in quotes, not only numbers. **This is the strongest
argument yet for the v9.4 repair working from PyMuPDF glyph identity rather than extracted text.**

Also newly reported and NOT in the taxonomy: `1 uM` printing as `1 u ` with the **unit letter
dropped** -- a truncated unit the checker's existing warning does not catch.

## F-R12 — "products named, parents not" is a systematic rule-6 gap (x18, twice; x05 adjacent)
doc_17220 ep3: *"several 1-deoxo derivatives (75-79) were prepared"* -- all five `after` labels exist,
direction explicit, but the parents are only "the active compounds studied" and Scheme 5 is a figure.
Rule 6 requires a `before`, so **5 determinable pairs were lost**. Same in doc_14271.

This is the **mirror of rule 4e's fourth row** (which forbids manufacturing a parent): 4e stops
invention, but nothing lets a reader record a pair whose parent the paper genuinely leaves implicit
while naming every product. With x05's doc_10342 and doc_21689 (0 and 1 pair, no designated parent)
this is now **the most frequently reported single cause of lost determinable pairs in the run.**
Candidate for the v9.4 contract: an explicit `parent_implicit` basis, or a sanctioned
scheme/figure-derived parent with its own flag.

## F-R13 — further contract gaps with no current answer (x18)
- **Internally inconsistent "respectively" list** (doc_17220): `artemisinin, 22, 27, 34 -> 51, 53, 59,
  61` balances 4-and-4 (rule 8c satisfied) but `22 (p-Cl) -> 53 (m-Cl)` fails structural corroboration
  -- the table's p-Cl 10-deoxo compound is **52**. Rule 8c says count both sides; rule 5 says never
  repair; **neither covers counts-balance-but-corroboration-fails.** Recorded as written + `ambiguous`
  + alternative, which is the right conservative call.
- **`observed_direction` is required but one side is missing** (doc_10058, compound 39's 5-HT1A cell
  destroyed): every available value is a fabrication and `unchanged` would read downstream as a
  measurement. **The enum has no `direction_unknown`.** Outcome dropped.
- **Rule 8 is unsatisfiable in doc_16488**: the sentence naming a substitution is always the sentence
  reporting its fold-change; no change-only sentence exists to quote. The contract should state that a
  `change_quote` may carry the outcome it caused. **17 unsatisfiable rule-8 flags on one paper.**
- **No field for a selectivity ratio**: doc_16488's headline ">4700-fold MC4R vs MC3R" is a ratio on
  ONE molecule, and its denominator is a detection limit that the bare number hides.
- **Endpoint-dependent opposite desired directions**: doc_16488 wants MC4R EC50 down and MC3R EC50
  **up**, so `desired_direction` had to be null throughout.

## F-R14 — doc_16488: the paper's entire pharmacology absent from `tables` (x18)
Table 1 (72 EC50s) is missing from `tables`; only the analytical Table 2 was captured, truncated to one
column. x18 recovered the values from `paper_text` **only because the Results restate all 68
fold-changes in prose, and every one matched** -- a lucky property of this paper, not a general
recovery path. Further table losses: doc_10058's Table II/III R1 column is ditto marks (`cc`, `oc`,
`<x`, `cEC`) with numeric columns de-interleaved and the running head spliced in (cost 2 pairs), and
doc_14271's compound 15 -- the paper's key constrained analogue -- has no substituents in Table 1 at
all.

## F-R15 — the repair drops UNIT rows, and the guard cannot see it (x09; I verified run-wide)
x09 found that doc_21689's repaired `tables[0]` has lost the units row that `tables_original[0]` still
carries (`(uM) (uM) (uM) FIIa/trypsin (uM)`), leaving **no units for any column of the only data table
in the paper**. It took units and headers from `tables_original`.

**I checked this run-wide and it generalises: 7 packets lose unit-bearing rows, 17 rows in total.**

| packet | original | repaired | lost |
|---|---|---|---|
| doc_13102 | 9 | 3 | 6 |
| doc_60171 | 9 | 5 | 4 |
| doc_126343 | 14 | 11 | 3 |
| doc_121844 | 1 | 0 | 1 |
| doc_12309 | 4 | 3 | 1 |
| doc_15485 | 10 | 9 | 1 |
| doc_21689 | 4 | 3 | 1 |

**Why pf1's guard missed it:** the guard counts **labelled rows** (a compound label plus >=50% of its
tokens), which is the right unit for "is this table usable" and the wrong unit for "did we lose the
units". A units row carries no compound label, so dropping one is invisible to a guard built on label
rows -- the metric was chosen by measurement (E58) and is still blind in this one direction. **A table
can pass the no-regression guard and still have been stripped of the information needed to read its
numbers.**

**Severity: recoverable, not lost.** `tables_original` is preserved in every packet, which is exactly
why preserving it was made a hard requirement in preflight 1, and the brief instructs extractors to
consult it whenever a repaired table looks wrong or thin. x09 did precisely that unprompted. So the
F-R15 mitigation is already in the shipped design -- but a paid extractor who trusts `tables` alone
would record values with no units. For v9.4: add a unit-row channel to the guard.

**Related, and worse in kind:** doc_7829 has `n_tables_original = 0`, so its rebuilt table is the only
copy and **there is nothing to cross-check against at all.**

## F-R16 — the checker cannot catch a quote that swallows page furniture (x09) — CHECKER BLIND SPOT
In doc_77137 three of x09's quotes ran through a page break and absorbed **a DOI footer, a table
caption and the entire 1,365-character Table 4 data block**. The checker passed all three with **zero
warnings**, because the junk genuinely is in `paper_text` at that position, so the quote is
byte-verbatim and every substring test succeeds. x09 only found them by printing quote lengths per
episode; four more in doc_72701 and one in doc_7829 (running into footnotes 15-18) were caught the
same way.

**This is the quietest failure mode found in the run.** Such a quote is verbatim, checker-clean, and
would also PASS a faithfulness audit that compares quote to packet -- the quote really does appear in
the source. Nothing downstream distinguishes it from a well-chosen span. **Paid extractors will not
print quote lengths by default.**

Fix candidates for v9.4 (not applied): warn above a length threshold, or require the two-span form at
any page break. The length check is one line and would have caught all eight instances.

## F-R17 — doc_7829 carries a CONTENT inconsistency that silently REVERSES two pairs (x09)
Not an OCR artifact: the introduction lists *"a-(fluoromethyl)- and a-(difluoromethyl)ornithine (10
and 17)"*, which is **the reverse of the abstract, Table I and the whole Discussion**. Pairs built from
that sentence by listing order come out backwards **and the Ki values still look plausible**, so
nothing downstream flags them. x09 took the assignment from Table I and the abstract, which agree with
each other and with the kinetics.

Together with F-R11 (alpha->`R` reading as a valid CIP descriptor) this is the second confirmed
mechanism in the run by which a pair can be recorded **backwards, plausibly, and undetectably from the
packet alone.** Both argue the same thing: direction correctness cannot be audited against the packet;
it needs the PDF.

## F-R18 — pair quality and reasoning quality are INDEPENDENT (x09) — bears on the production gate
doc_7829 is a clean reason-free paper and x09 argues convincingly this is a real finding rather than
under-extraction: the central design change (an E double bond into four known inhibitors) is **never
given a reason** -- the intro announces synthesis and result in one sentence, the chemistry section says
only how, and the single mechanistic hypothesis appears in the Discussion prefixed "In theory" and is
then **ruled out by the authors themselves**. So episode 0 carries 4 well-evidenced pairs with every
reasoning level null, while its PAIRING is the cleanest of x09's six (Table I is built as five
saturated/unsaturated couples).

This matches the campaign's standing position (rule 10b: a reason-free comparison is permitted, not
required) and it matters for the gate: **the 37% strict-plus-reasoning figure is not a quality ceiling
on the pairs themselves.** A paper can yield excellent molecular pairs and no reasoning, and the two
axes should be reported separately rather than multiplied into one eligibility number.

## F-R19 — further contract gaps (x09)
- **Rule 8c is too narrow.** doc_72701's "respectively" list maps three ENDPOINTS to three values
  ("DDR2, Bcr-Abl, and c-Kit were 101.4, 355, and over 10000 nM"), not compounds to substituents. The
  warning was RIGHT and an extractor reading 8c literally dismisses it as a false positive. x09's
  recommendation -- widen to "any two ordered sets your record maps onto each other" -- is correct and
  should go into v9.4.
- **`basis` has no value for clinical or sequence evidence**: doc_21689 rests on trials of two
  co-administered drugs, doc_72701 on 61% ATP-site sequence identity. Both fell to `unclear`, which
  badly undersells them.
- **Authors' words contradicting their own numbers**: rule 9c settles `observed_direction` and nothing
  settles the rest (doc_72701's 7rh "activities remained unchanged" vs 8.93->6.81 nM; doc_7829's
  "little influence" vs Ki 30->60). x09 recorded the number's direction with the disagreement noted --
  the right call, but **the pull is to match the prose**, so the contract should say so outright.
- **`pair_source='table'` is unusable when `compound_labels` spells a parent differently from the
  table** (doc_7829's `Putrescine alpha-CH2F` vs the OCR'd `a-CHjF`). x09 filed genuinely
  table-derived pairs as prose to pass the checker. **Label matching should run through the same
  normalisation as quote matching** -- a concrete v9.4 fix.
- Where to put a mechanistic CONTROL compound (doc_7829's 20 refutes the authors' own hypothesis);
  `intent_pair_link` has no value for "the pair IS the evidence for this claim" -- all five values point
  intent->pair, never the reverse; `alternative` required at both episode and pair level for the same
  ambiguity on a single-pair episode; and whether a stated decision with no compounds SHOULD be
  recorded (rule 9d makes it recordable but not required).
- **OCR-era packets need their own contract warning**: subscripts become punctuation (`a-CH,F`), `(E)`
  prints as `(£)` and `(F)` in adjacent rows of ONE table, and in doc_7829 the symbol Ki **vanished
  from the one sentence establishing x09's only prose-named pair**. Rule 5 forbids repair, so the quote
  is recorded broken with the meaning in the note -- correct, but extractors must be told it is.

## F-R20 — U+2212 CONFIRMED by a second independent extractor, with a quantified cost (x03)
x03 hit F-R1 independently, diagnosed it to the same line (`_quote_spans_label_range`, separator class
`[-–e]`), and adds the detail that makes it worse than first reported:

**Range ENDPOINTS pass as bare tokens while MIDDLE members are rejected** -- so the checker's own
suggested remedy ("quote the range and declare `assignment_by_order`") **cannot work**, because the
same bug blocks the fix it recommends. An extractor following the error message's advice fails again
and has no way to tell the tool is wrong.

**Cost so far, two extractors, five papers:** 3 pairs in doc_83263 (`compounds 14-16 vs 19-21`), 2 in
doc_113700 (`(5m-5p)`), 4 spurious rule-2 errors in x05's doc_66602. Both extractors worked around it
by joining a second verbatim span and documented it per pair, so **no pair was lost to it in the
end** -- but only because both readers were thorough enough to disbelieve the tool.

**Two independent extractors reaching the same wrong-tool conclusion is exactly the evidence we needed
about paid human extractors, who will not have that instinct.** This is now unambiguously the
number-one v9.4 fix, and the fix is a character class, not a design change.

## F-R21 — quote matching is ligature-, Greek-, prime- and tilde-sensitive (x03) — NEW
`_norm` folds dashes and deletes hyphens and whitespace, but **NFKC does not map `~`->U+223C,
`'`->U+2032, or `alpha`->the Greek letter**. x03's entire 27-error first attempt on doc_99275 was this
single cause -- every error a false positive on a correctly-read quote.

x03 built a tool that reproduces `_norm` character by character and resolves an ASCII approximation
back to the packet's verbatim characters, converting a per-paper failure mode into a build-time
assertion. **That tool is a better deliverable than the fix**: it is the thing a paid extractor would
need and could not write.

Note this compounds F-R11: a quote containing `alpha` cannot be matched, while a packet that has
already corrupted alpha into capital `R` matches a quote that asserts the wrong stereochemistry. The
same character defeats the tool in one direction and passes silently in the other.

## F-R22 — the duplicate-collision response replicated independently (x03)
x03 hit the other half of **my** dispatch defect (F-R7) and handled it exactly as x08 did, without
either seeing the other: it detected that `ASSIGNMENT.json` listed doc_99275 twice with byte-identical
packets, **refused to fabricate a different reading**, emitted a byte-identical copy with a loud
`paper_note` and a meta flag demanding exclusion from agreement statistics, and noted that something
outside its session had renamed the file to `.NOT_INDEPENDENT` (my retirement) and left it as found.

Two extractors independently reaching the same correct judgement on a non-independent duplicate is
reassuring about the cohort's discipline. It does not excuse the dispatch bug.

## F-R23 — "may an outcome carry a direction with no number?" decides 28 pairs on one paper (x03)
Rule 9c anchors `observed_direction` to the number and `DIRS` has **no `unknown`** (same gap x18
reported as F-R13). Two of x03's papers lost the tables holding every value while the prose states
directions explicitly.

x03 applied a consistent rule of its own: record a null-valued outcome **only** where the authors state
the direction for that specific pair in explicit comparative terms ("all binding affinity is lost",
"remain similar to 7x-7z"), and record **no** outcome for a bare adjective with no comparator ("poor
inhibition", "detrimental"). That is a defensible line and the right instinct -- but it is x03's
invention, not the contract's.

**Consequence: doc_113700 has 28 null-valued outcomes and doc_83963 has 5 pairs with none, and the
difference is purely the authors' wording.** A reviewer diffing those two files will read it as
inconsistency. **This is the single largest unwritten rule discovered in the run**, and it needs a
contract sentence before paid extraction, or extractors will split on it at scale.

## F-R24 — doc_113700: all three SAR tables gone, 62 of 75 labels unattached (x03)
Tables 1-3 carry every structure and Kd for 5a-5p, 6a-6t and 7a-7z. The objects at those indices
contain **no data at all** -- running prose from the facing column plus the publisher's download
watermark as data cells. The whole paper yields **three** numbers attachable to a compound. This is
the worst single table loss reported in the run and the clearest case of the watermark-as-data-cell
defect surviving into a shipped packet.

## F-R25 — CONTRACT AND CHECKER DISAGREE, and my own brief tells extractors to obey the stricter one (x04) — HIGHEST PRODUCTION RELEVANCE
**Verified in both files.** The checker (line ~556) downgraded outcome language in `change_quote` from
an error to a CONDITIONAL warning, and its source comment explains why, correctly:

> *"Rule 8 exists to keep outcomes out of the MODEL INPUT -- objective, hypothesis, strategy.
> change_quote is provenance that the pair exists, and reviews routinely write the only pair-naming
> sentence as '77 was 300-fold more potent than 76'. Forcing a split around the banned word mangled
> real quotes. ... warning every time is pure noise (39 of 39 warnings in one batch)."*

That reasoning is right. **But the carve-out lives only in a source comment, and the contract still
states the strict rule.** And `DISPATCH_BRIEF.md` -- which I wrote -- says: *"Where this brief and the
contract differ, the contract wins."* So I instructed every extractor to follow the stricter document.
**The external extractors get the contract; they do not read the checker's source comments.**

**x04 measured the consequence on itself.** On doc_128818 every compound mention in the SAR prose
carries its IC50 inline, so all 28 `change_quote`s contain one. x04 complied with the contract on
doc_13917 by mangling quotes, and did not on doc_128818 -- **so doc_13917's `pair_basis` is
systematically more conservative than doc_128818's, on the same extractor, from the same instruction.**
That is a within-extractor inconsistency manufactured entirely by the contract/tool gap.

**This is the clearest evidence in the run of a defect that specifically harms paid human extractors**,
because it rewards reading the tool's source over reading the specification. **Rule 9 must carry the
checker's carve-out verbatim before any external extraction.** Fixing the checker would be the wrong
move: its behaviour is correct and its reasoning is sound.

## F-R26 — missing PARENT labels are the largest single cause of lost pairs (x07)
`dup__doc_72175` has **neither 1a (allopregnanolone) nor 1b (pregnanolone)** in `compound_labels` --
the two parents the entire series is built from and the comparator in nearly every SAR sentence. **At
least ten explicitly stated, fully determined pairs are lost with them -- more than the 16 recorded.**
And `compound_labels_mined` supplied **17 synthetic intermediates instead, and neither parent.**

That last clause is the important one: the mining channel fired, and it recovered the wrong
compounds. The F1 preflight fix widened the checker to accept mined labels, which was necessary and
correct, but **mining recovers intermediates more readily than the named parents it was built for.**
E55 counted 94 below-floor design parents across 15 packets; this is the first evidence of the
complementary failure -- mining the wrong 17.

Same class, smaller: doc_104130 lost 4 pairs to compound 9's absence; doc_82444 lost the 3-vs-6 pair
that is **its only evidence for the bidirectional binding mode -- the premise of its final design
step**; doc_128818 lost a pair because `2a`/`3a` are absent while `4a`/`5a` are present (x04).

## F-R27 — a third mechanism for silently INVERTING a pair (x07)
In doc_121876, **`6`, `6a` and `6b` are three DIFFERENT compounds, and `6` is NOT the parent of
6a/6b** -- reading it that way inverts the design history. `ambiguous_labels` and `repair.flags` are
both **empty** for that paper, so nothing marks the trap.

With F-R11 (alpha->`R` as a valid CIP descriptor) and F-R17 (doc_7829's reversed introduction list),
that is **three independent mechanisms by which a pair can be recorded backwards, plausibly, and
undetectably from the packet alone.** All three were found by extractors reading carefully, none by a
tool. The 200-pair audit must verify pair DIRECTION against the PDF, not only numbers and stereo
descriptors.

## F-R28 — `ambiguous_molarity_mM` is near-useless as shipped, and the fix is one test (x07)
On doc_72701 (11/11) and doc_72175 (7/7) **every** flag is a buffer component, while those packets
contain 23 and 19 intact micro signs respectively. doc_82444 is the instructive case: ~10 of its 27
flags sit on **real millimolar fragment affinities -- the paper's central result** -- and 14 on
buffers, flagged identically.

x07's fix is right and cheap: **a packet-level "does this paper contain any micro sign at all" test
would suppress the entire false-positive class**, leaving the flag meaningful exactly where the micro
sign was genuinely destroyed.

## F-R29 — image tables dominate value loss, now 5 of 6 papers on one extractor (x07, x04)
doc_98458 (all four data tables -> footnotes), doc_72701 (the whole 39-compound four-kinase matrix),
doc_104130 (both tables rebuilt with R-group columns but **no value column at all**), doc_121876 (the
only activity table), doc_82444 (losing a fragment paper's entire ligand-efficiency column),
doc_13917 (Table 2 absent from `tables`, `tables_original` AND `paper_text` alike).

Concretely: **19 of 22 pairs on doc_121876 and 25 of 35 on doc_72701 carry a direction read off a
prose adjective with no number on either side**, and 21 of 29 on doc_13917. Consistent with E50 --
destroyed tables cost values, never fabricated ones -- and with the 15 image-only tables in 12 packets
that wsC left un-OCR'd. **OCR of image tables is the single highest-value v9.4 capability**, worth more
than any further text-repair rule.

## F-R30 — THREE extractors independently report that the contract MANUFACTURES OBSERVATIONS (x02, x03, x18)
`observed_direction` is a required enum of increase/decrease/unchanged with **no `not_stated` and no
permission to omit the field**. When a paper states a direction but reports no value -- or says nothing
at all about an endpoint for a compound -- the only compliant move is to write something false.

- **x18** (doc_10058): compound 39's 5-HT1A cell destroyed; "every value is a fabrication and
  `unchanged` would read downstream as a measurement". Dropped the outcome.
- **x03** (doc_113700, doc_83963): invented its own rule -- null-valued outcome only for explicit
  comparative wording, none for a bare adjective -- which **swings 28 pairs on one paper**.
- **x02** (doc_124288, doc_72198, 3 of 6 papers): *"I had to write 'unchanged' where the truth is
  'unreported' and put the truth in the note. **That manufactures observations.**"*

**This is the most serious data-quality defect in the run.** Every other finding costs pairs, values or
extractor time; this one writes a false measurement into the corpus, in a required field, where
downstream training cannot distinguish it from a real one. The three extractors resolved it three
DIFFERENT ways -- drop the outcome, invent a wording test, write a false `unchanged` with a note -- so
the corpus already contains three incompatible conventions for the same situation.

**Fix (v9.4, mandatory before external extraction): add `not_stated` to the enum, or permit omitting
the field.** This is a one-line enum change that three independent readers asked for unprompted.

## F-R31 — x02's aggregation warning: VERIFIED, and already handled
x02 flagged that it wrote `out/doc_124288.json` for a packet shipped as `in/dup__doc_124288.json`, and
warned that an aggregator globbing by packet filename would miss it. **Checked: 104 of 105 outputs use
the bare `doc_id`; exactly one uses the `dup__` prefix.** So filename-based duplicate detection would
indeed have failed almost completely.

**It does not affect this run**, because duplicates resolve from `ASSIGNMENT.json`, not filenames. I
verified all 20 duplicate papers map to two distinct workspaces, plus the two collisions (F-R7) now
being re-read by y00/y01. The pairing is recoverable in full. **x02 was right to raise it and right
that it would have been silent** -- a run that had trusted filenames would have reported agreement over
one duplicate instead of twenty.

## F-R32 — doc_72198 is a VIRTUAL-SCREENING paper, not a design paper (x02)
All 41 compounds were *purchased* from Asinex and Enamine after a pharmacophore screen of a 5M-compound
database. No synthesis section, no parent->product relationship anywhere. Six decisions are genuinely
reasoned; **only four pairs survive the contract**, all `sar_comparison` between two catalogue
compounds. Three episodes carry a `no_change_reason` instead of pairs -- including the paper's opening
move (quinoline -> 8-hydroxyquinoline), blocked by rule 6 because neither molecule has a label.

**`synthesis_status` has no value for "bought"**; x02 used `synthesized`, which is *literally false*,
and said so. x02's judgement: *"If the corpus is meant to teach design reasoning, this paper type is
high-quality-looking noise."* A paper-level `programme_type` flag would separate it cheaply. **x02 did
not pad a near-zero paper**, which is the behaviour we want and the second such case in the run (with
x05's doc_10342).

## F-R33 — prose-vs-table structural CONTRADICTIONS have no machine-readable resolution (x02)
When prose and table disagree about a compound's structure, the contract offers only
`ambiguous` + `alternative`, and **nothing records which source the extractor followed.** doc_48493's
13a: Table 2 says the position-7 ring is unsubstituted, the prose calls it the m-chloro compound, and
two pairs turn on the choice. doc_124288: 11 pairs carry a flag solely because of one such conflict.
Asked for on 3 of 6 papers. **A `source_of_structure` field, or a stated convention that the table
wins, would stop two extractors diverging silently** -- and silent divergence is exactly what the
duplicate arm exists to detect but cannot attribute.

## F-R34 — rule 4e `systematic` cannot bound a generic claim's reach, and that is yield-exploitable (x02)
*"generally more active than the corresponding parent compounds"* covers 17 column-matched pairs on
doc_48493, **one of which goes the other way.** x02 recorded all 17 and flagged the exception.
**A yield-seeking extractor could record only the 16 that fit, and the contract would not catch the
difference.** That is the first identified incentive-compatible gap in the contract -- it rewards
selective recording with a cleaner-looking submission. Paid extractors paid per pair would face
exactly this.

Also from x02: rule 4e rows 3 and 4 collide when a variable-group column itself names the
unsubstituted member (~12 pairs on doc_128818); a programme-level objective stated once and governing
six later episodes can be repeated or nulled, and the two choices look completely different downstream
(x02 nulled 5 of 7 and explained each); `basis` has no value for a synthetically motivated decision
(twice); and rule 9d does not cover **28 in-silico-profiled SCAFFOLDS with explicit rejection reasons
-- the richest design reasoning in doc_124288** -- because scaffolds carry no compound labels.

## F-R35 — the repair drops NUMERIC CELLS, not just unit rows: 16 packets, 187 cells (x06; I verified run-wide)
x06 reports the regression at a scale F-R15 understated: **in doc_17246 the repaired objects for
Tables 1 and 2 dropped EVERY IC50 column**, and in doc_46801 the same happened to Tables 1-2 with
Table 3 missing outright (1 usable table of 5). **23 of doc_17246's pairs and all 110 numbered
outcomes in doc_46801 survive only in `tables_original` or the `paper_text` table blocks.**

**Verified run-wide: 16 packets carry fewer numeric cells after repair than before, 187 cells total.**

| packet | original -> repaired | lost |
|---|---|---|
| doc_12309 | 205 -> 160 | 45 (22%) |
| doc_17524 | 105 -> 71 | 34 (32%) |
| doc_125133 | 327 -> 307 | 20 (6%) |
| doc_44206 | 101 -> 84 | 17 (17%) |
| doc_45218 | 65 -> 49 | 16 (25%) |
| doc_21689 | 25 -> 15 | 10 (40%) |
| doc_82444 | 22 -> 12 | 10 (45%) |
| doc_17448 | 4 -> 0 | **4 (100%)** |
| + 8 more | | 2-5 each |

So the earlier unit-row finding was the visible edge of a wider defect: the repair re-cuts columns and
can drop a value column entirely while the guard -- which counts **labelled rows** -- still passes the
table as usable. **A table can keep every compound label and lose every number.**

**Nothing was lost in this run, and the reason is specific and worth stating:** `tables_original` is
shipped in every packet (preflight 1's hard requirement) **and `DISPATCH_BRIEF.md` instructs extractors
to consult it whenever a repaired table looks wrong or thin.** x06 says plainly that an extractor who
read only `tables` -- *"as the contract's 'What you are given' describes it"* -- would have submitted
**~70 pairs with no outcomes at all**. The contract alone does not carry that instruction; my brief
does. **For external extraction that sentence must move from the brief into the contract**, since the
brief is per-run and the contract is the specification.

For v9.4: the guard needs a numeric-cell channel and a unit-row channel alongside the labelled-row
channel. All three are cheap; the labelled-row metric was chosen by measurement (E58) and is simply
blind in these two directions.

## F-R36 — a verbatim quote can be 2,400 characters of spliced table and still pass (x06, confirming x09)
In doc_17443 `paper_text` splices **all 48 rows of Table 1 into the middle of a reasoning sentence**;
doc_46801 does the same with Tables 1-2 inside the sentence stating its hERG selection argument. Rule
5 and the checker are both satisfied, because the junk genuinely sits at that offset.

This independently confirms x09's F-R16 on different papers, so it is a corpus-wide property rather
than a quirk of doc_77137. x06 split and rejoined every affected quote with `' ... '` -- **but
"nothing in the contract tells an extractor to look."** Two of eight extractors reporting so far found
it only by inspecting quote lengths by hand.

## F-R37 — doc_17443 is a ready-made order-assignment trap, and order gets 5 of 11 wrong (x06)
One sentence maps *"both compounds 7 and 28"* onto **eleven numbers in parentheses**. Reading by order
gets **5 of 11 parents wrong**: the isovaleryl pair is printed in reverse, one single compound belongs
to the second parent, and *"(compounds 42, 43)"* is two isomers of ONE compound rather than a
two-parent pair. Table 1's sequence column settles every case, and **the count mismatch (2 vs 11) is
the first signal that order cannot be the mechanism** -- which is exactly what rule 8c's `order_counts`
is for, and it worked.

Same paper, separately: **the Conclusion names the orally active compounds as 7 and 28 while the
Results name 7 and 19 and call 28 inactive**; Table 2 supports the Results. A fourth content-level
self-contradiction in the corpus (with doc_7829, doc_126343, doc_10342).

## F-R38 — `hypothesis_role` has no value for "there is no hypothesis" (x06)
Three doc_17443 episodes and five doc_46801 episodes are **declared sweeps with a null hypothesis**.
x06 omitted the key, reasoning that `unclear` would assert something false -- the same judgement x18
and x02 made about `observed_direction`. **Rule 9b should say explicitly that the key is omitted.**
This is the second required-enum-with-no-absent-value defect (F-R30 is the first and more serious);
together they suggest auditing **every** enum in Appendix A for a missing "not stated" member before
external extraction.

x06's own first-attempt failure was self-attributed and not a contract defect: it invented two enum
values (`scaffold_hop`, `activity_direction`) that exist in no axis and used `not_applicable` for
`hypothesis_role`, then fixed them by omitting the optional axis rather than forcing `unclear`.

## F-R39 — EPISODE GRANULARITY IS UNDEFINED, and this explains the pilot's 27%-vs-13% split (x17)
doc_12309 declares **one plan with four axes**. x17 made four episodes; it states plainly that another
extractor would make one, and that **every per-episode count then differs.**

**This retro-explains E42/E43's central anomaly.** The pilot measured ~27% disagreement on episode
counts against ~13% on pairs, and doc_13145 gave 15 vs 11 episodes with **exactly 63 pairs both
times**. We recorded that episode counts are unreliable and must never serve as a yield or agreement
metric (now enforced by a test from preflight 2). **x17 supplies the cause: the contract never defines
episode granularity, so the disagreement is not reader noise but an unspecified degree of freedom.**

Rule 11 covers episode SPLITTING but not the axis count that triggers it. For v9.4 this needs a
granularity rule, and until then **every episode-denominated statistic in the campaign should be read
as contract-ambiguity, not reader variance.**

## F-R40 — recorded directions may be INSIDE the measurement noise (x17) — affects the corpus, not the tooling
doc_15286's own footnote gives standard deviations of **+-60% of the mean**, which x17 notes makes
**most of its recorded directions noise.** doc_110994 separately changes POC assay conditions mid-paper
(3 h / 5 uM -> 15 min / 3 uM), so compound 8 carries **two non-comparable values**. Both facts survive
only in x17's notes, because **assay conditions are not a field.**

This is a different class from every other finding in the run: not a lost pair, not a false enum, but
**a recorded observation that is formally correct and scientifically empty.** A model trained on
"substituent X increased potency" learns a relationship the source paper's own error bars do not
support. We have measured faithfulness (does the record match the paper) and identity (is the molecule
right) and never **whether the paper's own numbers support a direction at all.**

Not actionable mid-run and not a v9.4 contract fix either -- it is a question about what the corpus
means. **It belongs in the production decision**, and the cheap first step is a field for assay
conditions plus the paper's own reported error, where stated.

## F-R41 — doc_9709's cross-article contamination confirmed by a SECOND extractor (x17, with x08)
x17 reports the first ~165 lines of doc_9709's `paper_text` are a different article (tiazofurin X-ray
experimental, "Registry No. Tiazofurin", refs 25-29) -- **independently matching x08's report on the
same packet.** Two readers converging on the same foreign-article boundary raises confidence that this
is detectable programmatically, which the pilot's twice-corrected multi-article detector (D41) failed
at. Running total: **4 fresh packets carry a neighbouring article** (doc_10342, doc_9314, doc_9709,
doc_12263-adjacent).

## F-R42 — a PHANTOM LABEL in `compound_labels` (x17) — new defect class
doc_12309's `compound_labels` contains the string **`"23 analogue"`, which occurs exactly once in the
entire packet: inside `compound_labels` itself.** Not in the text, not in any table.

This is a new class: not damage, not omission, but a **fabricated label manufactured by the packet
build**. Every other label defect in the campaign has been a MISSING label (the below-floor parents of
E55, doc_72175's two parents, doc_128818's 2a/3a). A label that exists only in the label list is the
inverse, and because the checker validates pair endpoints AGAINST `compound_labels`, a phantom label is
**checker-blessed**: an extractor could build a pair on it and pass. Worth a build-time assertion that
every shipped label occurs somewhere in the packet body.

## F-R43 — the repair preserved exactly the wrong tables (x17)
In doc_110994 **both SAR tables were lost** (image tables; the rebuilt objects contain only surrounding
prose and a footnote) while **Tables 3-5, which carry one compound's ADME/PK, survived.** x17: *"the
reverse of what extraction needs."* 4 of 10 compounds have no number anywhere.

This is not random: ADME/PK tables are typically simple two-column text tables, while SAR tables are
the image-heavy R-group grids. So the repair's survival rate is **anti-correlated with a table's value
to this corpus**, systematically. It sharpens F-R29's conclusion -- OCR of image tables is the
highest-value v9.4 capability -- by showing the loss is concentrated precisely in the tables we need.

Also from x17: doc_15286's Table 1 is damaged in BOTH copies (rebuilt has no data; the original
silently drops five cells -- MMP-7 for 15/25/30/31, MMP-1 for 32), so every number came from
`paper_text`; and `±` mojibakes to `*`, `•` or `(` across 15 cells of doc_12309's only data table
(`20*2`, `14700 • 1660`, `3<y±5`), with its inactivity footnote itself mojibaked (`KH M` for 10^-5 M),
leaving "NAe" undecodable without it.

## F-R44 — further contract gaps (x17)
- **No `decision_type` for structure-based design.** doc_110994 is three rounds of "read the crystal
  structure, predict an interaction with a named residue, make the compound" -- **the most valuable
  decision type in x17's six papers** -- and the enum flattens it to `property_optimization`.
  `basis = experimental_structure` cannot distinguish *"the structure motivated it"* from *"a structure
  exists."* This is a direct loss of the signal the corpus is being built to teach.
- **`table_ref` holds ONE table while a matched pair spans two.** Every pair in doc_15286's reduction
  episode has its before in Table 1 and after in Table 2 -- *that is the experiment* -- and the checker
  then warns the compound "is not in the referenced table ... probably truncated", which is **false**.
  A second checker message that misleads (with F-R20's range remedy).
- **`source_remove` is single-valued while papers mix** firsthand data with borrowed explanations (3 of
  6 papers). Unresolved sub-case: a paper describing **its own group's earlier** decision -- neither
  `firsthand` nor `reported`.
- **No form for a missing value**: when a table is an image, rule 4b says record what the prose
  supports, but `value_before/after` then hold phrases rather than numbers **with no flag
  distinguishing them from measurements** -- the same manufacturing problem as F-R30, in the value
  field rather than the direction field.

## F-R45 — `_stems_of` both FALSE-FAILS and FALSE-PASSES descriptive labels; VERIFIED exactly as x11 described
x11 diagnosed it precisely and I reproduced it by calling the checker's own function:

```
Putrescine alpha-CH2F  -> ['Putrescine alpha-CH2F']                       (no usable stem -> REJECTED)
Ornithine alpha-CH3    -> ['3', 'H3', 'Ornithine alpha-CH3']              (passes via stem '3')
Putrescine alpha-CHF2  -> ['2', 'F2', 'Putrescine alpha-CHF2']            (passes via stem '2')
Phe-Leu-Phe-NHOH       -> ['Phe-Leu-Phe-NHOH']                            (no usable stem -> REJECTED)
```

**Same packet, same label shape, opposite verdicts, and the only difference is whether the label ends
in a digit.** `Ornithine alpha-CH3` passes through the degenerate stem `'3'`, which matches almost any
text in the paper -- so it is not merely a false pass, it is a pass that would accept a pair the paper
never states. The function simultaneously rejects correct pairs and admits unsupported ones, on
neighbouring rows of one table.

Two of x11's six packets carry labels that fuse a table's row stub with its column header or section
heading (doc_7829's `Putrescine alpha-CH2F` fuses the "Putrescine Analogues" heading with the
`a-CH2F` row stub; doc_64899's `Phe-Leu-Phe-NHOH` has its sequence in Table 2's body and its
C-terminus only in the column header), so **no sentence in those papers can ever contain a full label
and `prose_names_pair` is structurally unreachable for every pair.** 7 of 8 pairs errored on doc_64899.

x11 resolved both with `pair_source='prose'` + `pair_evidence='table_row'`, keeping `table_ref`, with
the reason on every pair -- the same workaround x09 reached independently on the same packet (F-R19).
**Two extractors, same paper, same defect, same workaround, neither seeing the other.**

For v9.4: exempt descriptive labels or test their PARTS, and drop single-character stems entirely.
This is the third verified checker defect (with F-R20's U+2212 and F-R21's NFKC gaps) and the only one
that can admit an unsupported pair.

## F-R46 — FIRST DUPLICATE AGREEMENT NUMBERS, and they are high
Three duplicate papers are now comparable, resolved from `ASSIGNMENT.json` (not filenames, per F-R31):

| paper | readers | pairs | directed Jaccard | unordered |
|---|---|---|---|---|
| doc_7829 | x09 vs x11 | 5 vs 5 | **1.00** | 1.00 |
| doc_21689 | x09 vs x05 | 1 vs 1 | **1.00** | 1.00 |
| doc_72701 | x09 vs x07 | 34 vs 35 | **0.97** | 0.97 |

Two exact agreements and one at 0.97 on a 35-pair paper. The pilot's comparable figures were a median
unordered Jaccard of 0.821 and pooled 0.713 (E42/E43, as corrected), so this is **early and partial but
pointing upward**. Three papers is far too few to claim an improvement and the cohort includes the
pilot's own low-tail papers; the full 20 will settle it.

**The doc_7829 agreement is the more interesting of the two exact ones.** x09 and x11 independently
produced identical pairs AND independently concluded the paper is genuinely reason-free -- all three
reasoning levels null, with the authors' sole hypothesis stated after the data and then refuted by
their own fluorine-free control compound. **Two readers agreeing on an absence is stronger evidence for
rule 10b than two readers agreeing on a reason.**

## F-R47 — a refuted prediction has no clean encoding, and doc_7829 contains one (x11, x09)
doc_7829's one mechanistic hypothesis is stated **after** the data and then **refuted by the authors'
own control compound 20** (double bond, no fluorine). x11 notes the contract has no clean encoding for
a refuted prediction; x09 independently asked where a mechanistic CONTROL compound belongs (rule 11
does not say whether it goes with the structural series or with the hypothesis it kills).

This matters beyond bookkeeping: **a refuted prediction is exactly the kind of reasoning a design model
should learn** -- it is the authors doing science correctly -- and the corpus currently has no way to
record that the hypothesis failed. The applicability audit already counts failed hypothesis tests as
valid (14.4%, E47), so the encoding gap is now the binding constraint rather than the policy.

## F-R48 — doc_64899: a label naming a DIFFERENT compound, with no way to settle it (x11)
`compound_labels` says `Harmaline`, but the paper's screening hit is **`metoxy 6-harmalan`, a different
compound** -- and because Table 1 (the Prestwick hits) arrived with no data rows, **there is no way to
determine which was actually tested.** This is the identity-error class of E39's 13 ChEMBL
registration errors, but arising at the packet-build stage and unresolvable from the packet. The
correction layer's sweeps cannot catch it either, since both names resolve to real, distinct
structures.

## F-R49 — FOURTH verified checker defect: `_quote_names_label` lacks `re.IGNORECASE` for NAMED labels (x13)
x13 gave a line number and it is exactly right. At line 199:

```python
for y in _stems_of(lab):
    if re.search(r'(?<!\w)[A-Z]{0,6}[- ]?%s(?![0-9])(?![a-z]{2})' % re.escape(y), cq):   # no re.I
```

while **every numeric path below it (lines ~206, ~212) passes `re.I`.** So for a *named*
(non-numeric) label the rule-2 test demands the paper's own capitalisation. doc_122555 prints
`targefrin-dimer` 37 times against `Targefrin-dimer` 8, and `targefrin-PTX` 8 against `Targefrin-PTX`
2 -- **so the sentence that actually describes each conjugation FAILS, and only a heading or
sentence-initial occurrence passes.** All four of x13's first-attempt errors had this one cause.

x13's prediction of the external-extractor behaviour is the important part: *"A paid extractor will
either demote a genuinely prose-named pair to `series_member` or pad the quote with spans that aren't
about the change."* Both corrupt the record in ways nothing downstream flags. **Fix: add `re.I`.**

**The same code block confirms F-R20 at source:** the range separator class is `[-–e]` -- hyphen,
en dash, letter `e` -- with **no `−`**, exactly as x03 and x05 diagnosed from the outside.

### The four verified checker defects, all one-line fixes
| # | defect | effect | found by |
|---|---|---|---|
| F-R20 | `[-–e]` omits U+2212 | rejects correct range members; **blocks its own suggested remedy** | x05, x03 |
| F-R21 | NFKC does not fold `~`, `'`, `alpha` | 27 false errors on one paper | x03 |
| F-R45 | `_stems_of` digit-dependence | rejects correct pairs **and can admit unsupported ones** | x11 |
| F-R49 | no `re.I` on the named-label path | rejects the only describing sentence for trade/code-name papers | x13 |

Three of four were found by a single extractor each, independently, on different papers. **None would
have been found by the regression suite**, because every one of them fails on real-world character
data the fixtures do not contain. For v9.4 the suite needs fixtures built from actual packet text.

## F-R50 — a 14,282-character runaway quote, caught by a WARNING and not by rule 5 (x01)
In doc_122807 x01 sliced a quote between two anchors using `13h.` as the end anchor; the sentence
actually ends `...to 13a-h.`, so **the slice ran 14,282 characters downstream through two paragraphs
into a figure caption, on 7 pairs.** It was still byte-verbatim, so **rule 5 passed it.**

What flagged it was **rule 8c** -- "change_quote is a respectively list but assignment_by_order is not
true" -- because the runaway span had swallowed a `respectively` from a PK sentence. This is now the
third independent instance of the quote-swallowing class (F-R16 x09, F-R36 x06) and **the first one
caught by the toolchain rather than by an extractor manually printing quote lengths.**

Two conclusions, both useful: the rule-8c warning **earns its keep** and should not be narrowed when
F-R19's widening is applied; and a **quote-length check remains the right v9.4 fix**, since 8c only
caught this one by the accident of a swallowed keyword.

## F-R51 — three more papers missing the table that holds the primary endpoint (x01)
- **doc_104622**: BOTH data tables have zero data rows -- footnotes plus body prose only. Compound 5,
  (R)-17a and (R)-17b have no value anywhere, and **no selectivity value survives for any compound,
  though selectivity is the paper's entire point.**
- **doc_122807**: Table 1 absent entirely (shipped tables are numbered 2-9, no object 1 in either
  copy). 14 of 16 pairs have no `value_after`; x01 recovered all 16 R-group identities from IUPAC
  names in the Experimental Section.
- **doc_118816**: compound 22 -- **the scaffold-hop compound of the title, the crystallised compound,
  the parent of 26 pairs** -- has no potency value anywhere; Table 1 runs 9->21 and stops.

Note doc_104622 is a duplicate paper (x05 also read it and reported Tables 1 and 2 as footnotes only),
so **two independent readers confirm the same table loss** -- the loss is in the packet, not in a
reader's handling of it.

## F-R52 — x01's single largest self-declared risk, stated unprompted
doc_118816's compound **8** is the paper's own Table-1 parent and is **absent from `compound_labels`**.
x01 directed **14 pairs** from compound 7 on the reading that 7 and 8 are one molecule renumbered, and
flagged it as *"my single largest risk -- if that's wrong, 14 before-values are the wrong compound's."*

This is the F-R26 missing-parent class again (doc_72175's two parents, doc_127471's inhibitor 3 and
both warheads, doc_128818's 2a/3a), and it is now **the most consequential single judgement any
extractor has had to make in this run.** It is exactly the kind of call that must be flagged rather
than silently resolved, and x01 flagged it. For the 200-pair audit: doc_118816's 14 pairs should be
sampled deliberately and checked against the PDF.

## F-R53 — three more structural gaps in the contract's object model (x13)
- **No vocabulary for METABOLITE pairs.** doc_118858's 1a->2a and 1b->2b are edits **the animal
  performed**, and they are the paper's central evidence. Neither a design edit nor a synthesis step.
- **Bifunctional molecules break the parent concept.** For ATTEC/PROTAC/conjugates the "parent" is a
  COMPONENT, a conjugate has **two** parents, and dimerisation is whole-molecule duplication. **Three
  of x13's six papers hit this**, and doc_127471 lost 8 conversions including a complete probe-design
  decision (1 -> 5) because inhibitor 3 and warheads 1 and 2 are absent from `compound_labels`.
- **`pair_source` describes the QUOTE, not the pair**: several pairs are established by a table or a
  synthesis scheme while the only verifiable quote is prose, and `systematic` has no slot for
  scheme-based evidence (x13 used `naming_convention`).

Also: doc_16418's `6b`/`7b` appear **nowhere** in the text (the paper calls them ATP and AMP; the a/b
suffix is defined only by Table 1's column headers), and **unrepaired ligatures** throughout doc_118858
(`affinity`, `trifluoromethyl` printed as single glyphs) -- x13 rightly notes the obvious failure mode
is an extractor concluding a sentence is not in the paper.

## F-R54 — PRELIMINARY DUPLICATE AGREEMENT: the median improved a lot, the POOLED figure did not move at all
19 of 20 duplicates are now readable; 18 give a defined ratio.

| metric | v9.2 pilot | v9.3 (18 papers) |
|---|---|---|
| median unordered Jaccard | 0.821 | **0.953** |
| median directed Jaccard | -- | 0.932 |
| **pooled directed Jaccard** | **0.713** | **0.717** (367 shared / 512 union) |

**The median rose by 0.13 and the pooled figure moved by 0.004 -- i.e. not at all.** Both numbers are
correct and they measure different things, and the divergence IS the finding: pooled Jaccard weights by
pair count, so it is dominated by the big papers, and **the big papers are exactly the ones that still
disagree** -- doc_48493 (51 vs 78 pairs, J=0.55), doc_60171 (42 vs 55, J=0.54), doc_72175 (16 vs 34,
J=0.47), doc_14594 (33 vs 50, J=0.57). Meanwhile 7 of 18 papers agree EXACTLY.

So the honest statement is: **v9.3 made small and medium papers reproducible and did nothing measurable
for large ones.** Six of 18 papers remain below 0.70.

**This must not be reported as "agreement improved from 0.82 to 0.95".** Per Amendment 5, a figure that
moves because of its weighting rather than its numerator has to be stated as such -- the same error
class as the correction layer's +6.27pp, which was pure denominator. The headline here is the pair of
numbers, not the better one.

Caveats, all material: these are my ad-hoc computations, not `score_all.py`, so they are **not yet the
audited-vs-audited comparison Amendment 5 (A5.3) requires**; the duplicate cohort deliberately includes
the pilot's known low-tail papers; and 18 papers carry a wide interval that I have not yet bootstrapped
by paper.

**One case needed the pf2 rule and I got it wrong first:** doc_36854's two readers BOTH recorded zero
pairs. That is agreement on an ABSENCE and the ratio is undefined -- my first throwaway script printed
`0.00` for it, which would have dragged the median down, and the version above excludes it and says so.
That is the second time today I reproduced in a scratch script exactly the absent-becomes-a-number
defect pf2 removed from the production scorer. The lesson is that the fix belongs in a shared helper,
not in each caller.

## F-R55 — the cleanest natural experiment in the run: table loss costs ~20x the yield (x15)
x15 contrasts two papers of the same kind from its own six:

| paper | tables | registered compounds | pairs |
|---|---|---|---|
| doc_116311 (RO7185876 GSM) | **all four SAR tables gone** (Tables 1/3/4 footnotes only, Table 2 absent, `usable_shipped: 0`) | 32 | **3** |
| doc_14086 (benzomorphans) | intact | -- | **64** |

x15: *"The paper's reasoning is the most explicit of the six ... 26 compounds have no recordable
relationship ... The difference is purely table reconstruction."* **doc_116311 is named as the single
packet to rebuild before paying anyone.**

This is the first within-extractor, same-reader estimate of what table loss costs in YIELD rather than
in values: roughly **20x on comparable papers**. It strengthens F-R29/F-R43 (OCR of image tables is the
highest-value v9.4 capability) with a number rather than a count of affected papers.

## F-R56 — alpha->`R` lands in a STEREOCHEMISTRY paper, worst case realised (x15, confirming x18)
doc_14086's labels **carry real R/S descriptors**, and alpha prints as capital `R`, so **`9R` means
9-alpha**. No repair flag covers it. This is F-R11's hazard in the one context where it is
indistinguishable from legitimate content by any rule -- x18 predicted exactly this and x15 hit it on a
different paper. **Two independent confirmations that a stereo descriptor in a quote cannot be verified
against the packet.**

## F-R57 — mechanical application of rule 9c-ter would FABRICATE values (x15)
In doc_14594 the repair log flags 10 `bare_g_or_e_inequality` and 6 `endash_as_e`, but in that paper
**`g` and `e` mean four different things**: footnote-g ("not active"), footnote-e ("bell-shaped
curve"), a genuinely damaged `<=`, and grams. x15's conclusion: *"Applying rule 9c-ter mechanically
would fabricate values, not lose them."*

This is a direct warning against the obvious v9.4 repair rule, and it matches wsC's own pre-launch
finding that `g`->`>=` was wrong 4/4 ("lead tetraacetate (4.85 g, 95%)" -> "4.85 >= 95%"). **wsC was
right to remove that rule and it must stay removed.** A damage flag is a prompt to look, never a
licence to substitute.

## F-R58 — rule 7's `figure_scope` is gated on the PACKET's `ambiguous_labels` (x15)
doc_116311 reuses labels 33/34/35 for both Table 4 compounds and Scheme 1 intermediates while
`ambiguous_labels` is **empty** -- so rule 7 never fires on the clearest ambiguity x15 saw, and an
ambiguity the extractor finds but the packet missed **has no home in the schema**. x15 declined those
pairs, which is correct and silent: nothing in the record distinguishes "declined for ambiguity" from
"not found".

With F-R27 (doc_121876's `6`/`6a`/`6b` trap, flags also empty) and F-R42 (doc_12309's phantom label)
this is the third defect where `ambiguous_labels` / `repair.flags` are empty **precisely where they
were needed.** The packet's own ambiguity signals are not merely incomplete; they are absent on the
hardest cases, which is the opposite of useful.

## F-R59 — RULE 4e SCOPE ON ENUMERATION PAPERS IS THE DOMINANT VARIANCE SOURCE, and it explains F-R54 (x12)
x12 names it directly and it is the most important contract finding of the run:

> *"Read literally, rule 4e's no-cap cumulative inclusion gives **125 pairs on doc_98319 and 131 on
> doc_13344, where the authors discuss maybe 20 compounds individually.** Two extractors following the
> same contract will differ by an order of magnitude on these papers, and **nothing in the checker
> output distinguishes the readings.**"*

**This is the mechanism behind F-R54.** The median unordered Jaccard rose to 0.953 while the pooled
figure stayed at 0.717, because pooled weights by pair count and **the disagreement is concentrated in
exactly the papers where 4e's scope is elastic.** Small papers have no enumeration to expand, so
readers agree exactly (7 of 18 at J=1.00); large papers are where the elasticity lives.

**Controlled evidence, from the duplicate arm (same paper, two independent readers):**
doc_72175 16 vs 34 pairs (2.1x), doc_48493 51 vs 78 (1.5x), doc_14594 33 vs 50 (1.5x), doc_60171 42 vs
55 (1.3x). Those four are also four of the six papers below J=0.70.

**Uncontrolled but consistent, across extractors:** pairs per paper ranges from **12.2 (x18) to 74.3
(x10), a 6.1x spread** among extractors with >=5 papers. Papers were randomly assigned, but with only
5-6 papers each the paper mix is a genuine confound (a single 200-pair enumeration paper would do it),
so **the 6.1x is suggestive and the 1.3-2.1x duplicate ratios are the real measurement.**

x12's related sub-findings sharpen where the elasticity sits:
- **Rule 4e's parent test on a two-factor grid**: on doc_129458 x12 recorded 9 pairs on the axis where
  the authors state a reference and **deliberately 0** on the axis where they compare only
  group-to-group -- **22 available pairs declined.** The same logic barred Table 2 of doc_98319 (no
  R = H member) while the identical Table 1 beside it yielded 15.
- **Rule 8c assumes an imbalance means a dropped member**, but x12 reports the commonest shape is the
  opposite: *one* described change against a *range* of labels, where nothing is dropped and the counts
  simply cannot balance.

**For the production decision this is the single most consequential gap**: it is not a tooling bug, it
cannot be caught by any checker, and it moves yield by 1.3-2.1x on the same paper between two careful
readers following the same frozen contract. Rule 4e needs an explicit scope rule for enumeration
papers before any paid extraction, and x05's doc_10342 worked example (F-R4) is the same gap seen from
the zero-yield end.

## F-R60 — doc_98319's units are wrong by 1000x, and 125 pairs inherited it (x12)
**Every IC50 in doc_98319 reads "mM" and is really µM** -- the same font failure that turned every en
dash into `e`. The paper's own text proves it. x12 recorded all 125 pairs as printed and flagged
`unit_suspect` on every one, which is the correct conservative call under rule 5 (never silently
repair) and under rule 9c.

But note what this means for the corpus: **a systematic 1000x unit error, correctly flagged, still
enters the dataset as 125 rows whose values are wrong by three orders of magnitude** unless a consumer
honours the flag. With F-R30 (manufactured `unchanged` directions) that is now the second way the
corpus can carry formally-correct, substantively-wrong numbers. **Any training use must treat
`unit_suspect` and `value_suspect` as hard filters, not advisories** -- and that requirement currently
lives nowhere.

Also from x12: doc_98319's table objects are **systematically mis-numbered** (object "Table 1" is
Tables 1+4 interleaved), and doc_129458's reconstructed Table 1 **kept only the left half of a
two-column table and silently dropped all 14 target-compound rows while `table_selection` reported
coverage 1.0** -- because the metric compared the rebuild against an **equally truncated original**.
That is a third mode for the coverage metric to read as success (with F-R8's zero-denominator and
F-R35's dropped numeric cells): **when both copies are damaged the same way, agreement between them
proves nothing.**

## F-R61 — alpha->`R` confirmed by a THIRD extractor, on a third paper (x12)
doc_13344: **Greek alpha prints as `R`, so the paper appears to discuss R,R-/R,S-configurations where
it means alpha.** With x18's doc_17220/doc_16488 and x15's doc_14086, that is **three extractors, five
papers, independently.** The defect is corpus-wide, it is silent, and in stereochemistry papers it is
indistinguishable from legitimate content by any rule.

Promoting this to the top of the v9.4 list alongside the four one-line checker fixes: **the repair must
work from PyMuPDF glyph identity rather than extracted text**, because no text-level rule can
distinguish a corrupted alpha from an authentic `R`.

## F-R62 — doc_16893's 283 pairs: the recording STANDS, the scope question is v9.4's (x10 asked for a ruling)
x10 asked whether to trim. **Answer: it stands, unchanged, and no contract change is made mid-run.**

x10's verification is the reason. Table 1 prints every derivative's KI **beside its parent sulfonamide's
KI in parentheses**, and x10 checked that reading rather than assuming it: **each of the 20 parents has
exactly one parenthesised triple, identical across all ten of its derivatives, 600 cells, no
exception.** The label decomposition into one acid + one sulfonamide is stated outright in the paper.
So these are genuine matched pairs, every one marked `pair_basis: systematic` +
`intent_pair_link: series_context`, which is exactly the machinery that marks them series-level -- the
authors give ONE reason for the whole matrix and never argue an individual pair.

**Trimming by hand would reimpose the cap rule 4e deliberately removed**, and would do it with an
undocumented rule invented mid-run. The right handling is what x10 did: record in full, mark
`systematic`, flag the issue.

**This is the pilot's 225-pair paper (the one E47 reported separately as 8.9% of all pairs), now at
283.** The same paper, the same elasticity, a different reader, and a 26% higher count. It is F-R59's
mechanism in its purest form and it confirms that **every per-paper pair statistic in this campaign must
be reported with and without enumeration matrices** -- which E47 did by instinct and must now do by
rule.

## F-R63 — x10's highest-risk item: ENDPOINT POLARITY IS NOT MACHINE-READABLE
doc_76255's goal is to **remove** hERG affinity, so all 47 pairs legitimately carry
`desired_direction: increase` on an IC50. doc_16893 mixes KI (wants down) with ΔIOP (wants up)
**inside single pairs.** The per-outcome fields are correct in both.

**But any consumer that aggregates `objective_met` without reading `desired_direction` scores both
papers exactly backwards**, and nothing at pair or episode level flags the inversion. x10 calls this
the highest-risk item in its six submissions and I agree: it is the third corpus-consumption hazard
after F-R30 (manufactured directions) and F-R60 (1000x units), and like those two **the safeguard exists
in the record and is not enforced anywhere.**

An episode-level `endpoint_polarity` would fix it. Until then the three hazards share one requirement:
**a consumer contract stating which flags are hard filters.** That document does not exist and is now
the clearest gap between "the corpus is correct" and "the corpus is safe to train on."

## F-R64 — doc_72175's missing parents, now diagnosed by a second reader (x10, with x07)
x07 reported it (F-R26); x10 read the same paper independently and **adds the diagnosis**:
allopregnanolone (1a) and pregnanolone (1b) are in neither `compound_labels` nor
`compound_labels_mined`, **nine fully-directed explicitly-stated design pairs are lost, and they are
the only pairs in the paper carrying its stated objective.** Eleven more conversions lost to absent
intermediates.

x10's diagnostic point is the valuable one: *"Not a frequency threshold -- the miner recovered 17 other
numbers including some mentioned twice -- so it looks like the suffixed `1a`/`1b` form itself."* That
is a testable, specific hypothesis about the miner, and **x10 names it the highest-value single fix it
saw.** x07 independently called the same paper its largest loss. Two readers, one paper, same
conclusion, different routes.

Note the mirror case in x10's own set: **doc_76255's `compound_labels_mined` is entirely empty** and
twelve synthetic schemes reduce to three recordable pairs. So the miner both over-delivers
(doc_72175's 17 intermediates) and under-delivers (doc_76255's zero) on neighbouring papers.

## F-R65 — the FOURTH mode of coverage-reads-as-success, and a vindication of per-table selection (y00)
y00 reports `table_selection` giving `cell_coverage_by_repair: 1.0` for doc_99275's Table 2, *"true only
because the builder counted the footnotes as the table's 2 data cells -- the rule can't see a body it
never captured."* With F-R8 (zero denominator), F-R35 (dropped numeric cells) and F-R60 (both copies
truncated identically), **that is four distinct ways the coverage metric reports success over absent
data.** The metric needs a floor on what counts as a body before any ratio is computed.

**And a direct vindication of preflight 1's per-table design:** on the same paper y00 found the rebuilt
Table 1 **silently dropped two cells the original kept** (6's hEP2 = 8900, 8's hIP = 2500) while for
Table 3 **the rebuild was strictly better** than the original, which had the numeric body printed under
the wrong heading. *"Here the original is strictly better than the repair while for Table 3 the reverse
holds."* That is exactly the case pf1's per-table, per-position selection was built for, and exactly
why shipping both copies was made a hard requirement.

## F-R66 — the duplicate reassignment worked: y00 lands at J=0.95 against x03
y00 -- dispatched to repair my dispatch collision (F-R7) -- produced **5 episodes / 21 pairs** on
doc_99275 against x03's 22, **directed Jaccard 0.95**, and passed the checker clean on the first
attempt. y01 likewise matched x08 exactly on doc_57829 (14 vs 14, **J=1.00**).

So both repaired duplicates are now genuine independent comparisons, and both land in the high band.
The dispatch defect cost two re-reads and no data.

## F-R67 — FIFTH checker defect, and it penalises exactly the rule-10b case the campaign defends (x14, hit by x11)
**Verified at line 341:**

```python
if n_levels == 0 and not (e.get('no_change_reason') or '').strip():
    E.append('%s: no reasoning level is populated; if the paper states none, say so in '
             'no_change_reason (rule 12).' % at)
```

The test does **not** look at whether the episode carries pairs. So a reason-free episode WITH
well-evidenced pairs must write an explanation into `no_change_reason` -- a field whose own name and
every other use mean *"this episode produced no pairs"* (line 379-380 uses it for exactly that).
x14 raised it on **all six** of its packets; **x11 hit it as a hard error on doc_7829.**

**doc_7829 is the campaign's showcase reason-free paper.** Two independent readers (x09, x11) produced
identical pairs on it and independently concluded the authors genuinely never give a reason -- F-R46
called that the strongest available evidence for rule 10b. **And the checker errors on it.** The
contract says a reason-free comparison is permitted, not required; the checker makes it a hard failure
unless the extractor repurposes a field that means something else.

This is the second contract/tool divergence (with F-R25) and the more serious of the two, because here
**the tool contradicts a rule the corpus is being built to express.** Fix for v9.4: gate the test on
`not pcs`, or add a distinct `no_reasoning_reason` field. One line either way.

### Five verified checker defects, all one-line fixes
| # | defect | effect |
|---|---|---|
| F-R20 | `[-–e]` omits U+2212 | rejects correct range members; blocks its own remedy |
| F-R21 | NFKC won't fold `~`, `'`, `alpha` | 27 false errors on one paper |
| F-R45 | `_stems_of` digit-dependence | rejects correct pairs AND can admit unsupported ones |
| F-R49 | no `re.I` on the named-label path | kills trade/code-name papers |
| F-R67 | rule-12 test ignores `pair_changes` | **errors on every rule-10b reason-free episode** |

## F-R68 — the single biggest lever on external-extractor bounces: page furniture in quote spans (x14)
**All five of x14's first-attempt errors were one defect class** -- rule 5 spans broken by page
furniture: a running header (`"Inhibitors of HCV NS3 Protease 339"`), a float-placeholder block, or an
inline citation superscript dropped mid-sentence, in one case **mid-word**
(`"the 2-pyridylsulfona-"` / Scheme 3, Tables 3-5, a footnote / `"mide derived inhibitor 48"`). Every
fix was to split the quote into spans; **no content changed in any of them.**

x14's own framing is the right one: *"If you want one lever to cut external-extractor bounces, it is
this one."* Across the run this is now the leading identified cause of first-attempt failures, and it
is the same underlying property as the quote-swallowing class (F-R16/F-R36/F-R50) seen from the other
side: **page furniture sits inside `paper_text` at the offsets a human reads as continuous prose.**

Both directions are fixed by the same v9.4 change -- mark furniture spans in the packet, or require the
two-span form at a page break -- and the quote-length warning catches the runaway half for free.

## F-R69 — flag offsets in a multi-article packet are ACTIVELY MISLEADING (x14)
doc_9720's `paper_text` contains **three different articles** with no marker: it opens mid-Experimental
in an unrelated uptake-inhibitor paper, and a third article (Das, 7-oxabicycloheptanes) begins at
~offset 52,700. **Both `fused_ranges` entries and three of the `repair.flags` point into the other two
papers.**

This escalates F-R2/F-R10/F-R41 from "contamination" to "the packet's own diagnostics are wrong": a
flag with an offset is normally the most trustworthy thing in a packet, and in a multi-article packet
it points at a different paper. Running total: **5 fresh/existing packets carry a neighbouring article**
(doc_10342, doc_9314, doc_9709, doc_9720 with THREE, doc_12263-adjacent). x14's conclusion stands --
**offsets must not be trusted until multi-article detection works**, and D41's twice-corrected detector
is now the blocking dependency for several other fixes.

## F-R70 — doc_9720: destroyed exponents, and no way to record a half-readable number (x14)
IC50 values print as `"1.0 X 10-6"` with a superscript, and across nine tables the same column yields
`10"6`, `10'6`, `10"s`, `IQ-5`, `"10^"`, `"10-*"`, and in Table IX **the exponent is simply gone**
(`"2.0 X"` with nothing after). `repair_log` caught **exactly one**, in the abstract.

13 of 42 pairs carry no outcome, **including the compound the paper's own "5-OCH3 was best" conclusion
rests on.** And x14 identifies the compounding rule gap: *"There is no way to record a half-readable
number -- `observed_direction` is required and has no null -- so the mantissa is thrown away too."*

That is F-R30 again, with teeth: the missing enum value does not merely force a false `unchanged`, it
**forces the extractor to discard a partially recoverable measurement entirely.** Of all the evidence
for adding `not_stated`/`not_determined`, this is the most concrete.

## F-R71 — y01's precise diagnosis of the glued-label defect (confirming x08's F-R9)
y01 confirmed BOTH failure directions against the checker and diagnosed the mechanism: for
`"15, SYN 20028567"`, **`_stems_of` splits on the comma and keeps the LAST field**, deriving
`"SYN 20028567"` / `"20028567"` but **never `"15"`** -- so the full entry fails rule 2 while the bare
`"15"` fails rule 6. **There is no reading that satisfies both rules.**

y01 resolved it the same way x08 did and explicitly **refused the `series_member` downgrade the
contract names as the wrong escape**, joining the compound's own Table 3 listing line (`"15 SYN
20028567"`) as an extra verbatim span -- the paper's own evidence that the two spellings are one
compound. **Two independent readers, same packet shape, same correct resolution, neither seeing the
other.** This is the sixth checker/label defect and the second (with F-R45) located inside `_stems_of`.

Also from y01: alpha prints as capital `R` **with beta surviving beside it** (`"from the beta to the R
position"`, `"lanosterol 14R-demethylase"`) -- a fourth extractor and a sixth paper for F-R11/F-R56/
F-R61 -- and this packet's ranges **lost their dash entirely** (`"0.210.52"` for 0.21-0.52) rather than
becoming `e`, **so the checker's 9c-ter packet warning never fires on it.**

## F-R72 — rule 6's mixture boundary is a coin flip between extractors (x14)
doc_45083's compound **24 is a single-numbered label that IS an inseparable (E,Z)-mixture.** Rule 6
spells out only the "N+M" label shape (two compounds under one number) and **the checker only tests for
that shape**, so a single label naming a mixture passes both.

x14 applied rule 6's *reasoning* rather than its letter and **refused the pair** (cost: the 24->25
hydrogenation). It states plainly that *"an extractor reading the rule literally would have recorded
it."* Both readings are defensible from the frozen text, which makes this a coin flip at scale.

This is the same shape as F-R59 (4e enumeration scope) and F-R4 (no designated parent): **a rule whose
principle is clear and whose boundary is not, where two careful readers diverge and nothing in the
output distinguishes them.** x14's own framing -- "that needs a contract sentence" -- is right, and
mixtures join the v9.4 list with an explicit worked example. Note x15 hit the adjacent case
(doc_99476's compound 13, an inseparable regioisomer mixture **and** absent from `compound_labels`) and
also declined it, so two extractors have now independently read the principle the same way -- which is
encouraging but is not the same as the contract saying so.

## F-R73 — `endash_as_e` false positives are EXPENSIVE, and x16 names the exact fix (x16)
x16 reports the flag firing wrongly on 2 of its 6 papers, both costly:
- **doc_52754**: it hit the compound labels **`5e` / `8e` / `10e`** -- *"an extractor following rule
  9c-ter literally loses three compounds."*
- **doc_30257**: it hit `"291e 33e"`, which are Table 4 values carrying **footnote marker `e`** --
  *"believing the flag throws away the lead's dog-formulation data."*

x16's proposed fix is precise and testable: **gate the flag on the trailing token not being a
`compound_labels` entry and not matching a table footnote label.** It calls this the highest-value
upstream fix in its batch.

**My verification was INCONCLUSIVE and I am recording it as such.** I counted **877 `endash_as_e`
flags corpus-wide** -- a large population, so the blast radius of a wrong rule here is wide -- but my
regex could not test the label-collision claim against the flag records' actual structure, and returned
zero matches, which I do not believe. **That is a failed check, not a refutation.** x16's finding stands
as reported by a reader who saw the specific cells; it needs a proper test against the flag schema in
v9.4, not my throwaway.

This compounds x15's F-R57 (in doc_14594 `g` and `e` mean four different things) from the opposite
direction: **the `e` flag is dangerous whether you believe it or ignore it**, and 877 instances is too
many to adjudicate by hand. Both findings point the same way -- **a damage flag must never license a
substitution**, and 9c-ter should be reworded to say so.

## F-R74 — the flag set says NOTHING about table loss, so a gutted packet can look pristine (x16)
x16's general point for the external round, and it reframes the whole packet-QA question:

> *"The flag set reports character damage and says nothing about table loss, so a packet can look
> pristine by its flags while missing its entire dataset -- doc_105774 is exactly that (one flag, also
> a false positive; three tables gone)."*

**doc_105774 lost Tables 1, 2 AND 3 -- every SAR table it has -- and shipped Table 5 twice.** Of its 41
pairs only 5 carry both absolute values, 10 a fold-change, 26 a bare direction, and 3 could not be
recorded at all (compounds 25/26/27, **the only balanced/inverted-selectivity compounds in the paper**,
because Table 1 was the only thing that could name their parent). Its flag count: **one, false.**

This is the cleanest statement of why the coverage metric's four failure modes (F-R8, F-R35, F-R60,
F-R65) matter: **the packet's self-report is silent on the one defect that dominates yield.** A
`tables_lost` count belongs in every packet header, and it is cheap -- the benchmark already computes
it.

## F-R75 — THIRD independent report of 4e scope, now on the commonest table shape in the literature (x16)
doc_30257's Table 1 is the standard scaffold + R column + pKi layout. **Rule 4e row 4's own warning
says that shape is NOT a mapping -- but the prose names 15 as the template and R=H is a row, so the
unsubstituted row IS the parent.** x16 recorded **11 systematic pairs; a strict row-4 reader records 3.**

**A 4.7x swing on the commonest table shape in the medicinal-chemistry literature** -- and x16's own
verdict is the sharpest line in the run: *"exactly the variance v9.3 rewrote 4e to remove."*

With x12's enumeration finding (F-R59, 125 and 131 pairs where ~20 compounds are discussed) and x02's
generic-claim reach (F-R34), that is **three independent extractors locating the dominant variance in
rule 4e**, on three different table shapes. It is the single thing most worth fixing before paid
extraction, and x16 names the cheap remedy: **one worked example of an R-group table with, and without,
a prose-named parent.**

## F-R76 — the labels most often missing are exactly where the reasoning turns (x16)
doc_30257's compound **47 is absent**, so the fully quantified precedent pair **46->47 (F 16%->54%, AUC
1360->7901)** -- which the paper's ONE prospective design decision rests on -- is unrecordable.
Atosiban, compound 1 and compound 38 likewise.

x16's generalisation is the important part and it matches F-R26/F-R64 exactly: *"The labels most often
missing are from a previous paper or a comparator class -- which is where design reasoning points."*
Three extractors (x07, x10, x16) have now independently reached the same conclusion from different
papers: **the label floor does not remove random compounds, it removes the comparators, and the
comparator is what the reasoning is about.** That is why E55's 94 below-floor design parents matter more
than their count suggests.

Also from x16: **three undeclared middot substitutions, none flagged** -- the digit `3` (doc_52754's
*"hydroxylamine 3 HCl"* reads as three equivalents), U+201A (doc_30257's `"h,ng/mL"`), plus `±` printed
as `(` in two papers. **The flag set has rules for the en dash and the equals sign and none for the
middot.** And its one first-attempt failure is a useful pre-flight note: all 9 errors were
`basis must be one of [...]` because it wrote `'structure'` for `experimental_structure` -- *"the one
enum whose value is not the obvious English word."*

## F-R77 — REVIEWS are a different document type and the contract does not cover them (x19) — bears on the 3,000-paper pool
x19 drew two reviews and they behaved completely differently from each other:

| paper | type | size | pairs |
|---|---|---|---|
| doc_127491 | review (coumarin anticancer) | **143,738 chars** | **2** |
| doc_125133 | review/perspective (AlkB inhibitors) | -- | 24 |

doc_127491's unit is *a series and its best member*; **no sentence in it compares two labelled compounds
structurally, and all its chemistry is in 150 figures.** doc_125133 yields 24 because it names its
comparisons (*"compare 42 with 44"*, *"an analogue of meclofenamic acid wherein..."*). **Both required
`reviewer_interpretation` with in-text attribution** -- the rule-9g value added in v9.2 -- so that
addition earned its place here.

doc_125133 also produced **the first `synthesis_status: proposed` episodes seen in the campaign**: a
fully specified seven-step in-silico protocol the review authors propose and **nobody has run.** Rule 9d
covers it correctly.

**Why this matters for production:** a 143,738-character paper that yields 2 pairs costs an external
extractor a full session for almost nothing, and nothing in the selection pipeline marks a review as a
review. If reviews sit in the 3,000-paper pool at any material rate they will wreck the per-paper yield
estimate and the per-pair cost estimate independently. **A document-type filter (or at least a flag)
belongs in paper selection before external extraction** -- this is a selection problem, not a contract
problem, and it is cheap to fix upstream.

## F-R78 — a THIRD defect inside `_stems_of`, with x19's own proposed fix
`'1g.HCl; CYB210010'` **cannot be matched by any verbatim quote**: the paper prints `"1g"` or
`"CYB210010"` and never the combined form, and **`_stems_of` stops at the salt suffix, yielding only
`1g.HCl`.** 14 pairs survived only because the product side happened to be named. x19's suggested fix:
**the stem extractor should also split on `.`**.

That makes three distinct `_stems_of` defects -- digit-dependence (F-R45), comma-split-keeps-last-field
(F-R71), and now the salt suffix -- all on the same function, all found by different extractors on
different papers. **`_stems_of` is the single most defect-dense function in the toolchain** and should
be rewritten against real label shapes rather than patched a fourth time. The glued-label family
(`"15, SYN 20028567"`, `"Putrescine alpha-CH2F"`, `"1g.HCl; CYB210010"`, `"23 analogue"`) is a packet-
build problem feeding a stem-extraction problem, and fixing either alone leaves the other.

## F-R79 — two of three ordered mappings were printed WRONG, and order was refuted both times (x19)
- **doc_129713**: *"13f, 14e, and 15e were prepared by substituting sulfur in 2C-T-28 and compounds 10e
  and 11e with oxygen"* -- 3 against 3, **counts balance**, and the by-order reading is **refuted** by
  the Experimental IUPAC names (true mapping 10e->13f, 11e->14e, 2C-T-28->15e).
- **doc_125133**: *"Compounds 67 and 68 ... to yield 68-DZ (73) and 67-DZ-alkyne (74)"* -- products
  listed in **reverse** order of parents, and **the products' own names are the only thing that says
  so.**
- doc_125133's entacapone->90/91 mapping is corroborated by a following sentence that **misprints "91"
  as "96"**.

With x06's doc_17443 (order gets 5 of 11 parents wrong, F-R37) that is **four ordered mappings in the
run where by-order reading is wrong and only external corroboration catches it.** Balanced counts are
necessary and nowhere near sufficient. **Rule 8c's `order_corroboration` requirement is doing real work
and must not be relaxed** -- but F-R19 (widen 8c to any two ordered sets) and x13's
corroboration-impossible case (F-R29) both still stand: widen what 8c COVERS, never what it DEMANDS.

## F-R80 — ~19 more pairs lost to the label floor, again at the reasoning's hinge (x19)
`compound_labels` gaps cost x19 about 19 recordable pairs across four papers, and once more they are the
comparators: **2C-T and 2C-TFM (doc_129713 -- including the benchmark->lead conversion the whole paper
is about**, plus 4 deuteration pairs); **104 (doc_125133, parent of 105-109, where the label set jumps
103->105)**; 3-6 (doc_125133); 1b/1c and series 6a-e/7a-e (doc_127491 -- **the only pair-naming sentence
in that section**); and (S)-HPMPT/HPMPU/cidofovir (doc_119429).

That is now a fourth extractor (with x07, x10, x16) reporting the same pattern. The label-set jump
`103 -> 105` is a particularly clean instance: nothing is damaged, the row simply is not there, and the
missing row is the parent of five compounds.

Table losses continue in the same shape: **doc_129713's Table 1 -- its SAR table -- is absent**
(footnote lines only, classified `fragment`, no numeric dump in `paper_text`), leaving 20 of 26 pairs
with a prose direction and no values, rescued only by the Experimental IUPAC names; and **doc_125133's
eight inhibitor tables (3-10) are ALL unreadable**, with only 2 of 26 original table objects usable,
both crystal-structure inventories -- **and a review has no Experimental section to fall back on**, so
14 of 24 changes are class-level only.

## F-R81 — BALANCED ORDER COUNTS ARE NOT SAFE, with a matched control in the same paper (x00) — the clearest 8c finding
doc_57816 episode 12: *"Amide, sulfonamide, alcohol, and ester derivatives in 67-70"* -- **four
descriptors, four compounds, counts balance, so rule 8c as written would not even require
`ambiguous: true`** -- and the order reading is **WRONG**. The paper refutes it two sentences later:
*"The alcohol 67 and ester 68 ... sulfonamide 70 and to some degree amide 69."*

**Episode 14 of the same paper is the control**: also 2-vs-2, also balanced, but corroborated twice and
**correct**. Same paper, same shape, opposite truth, and the only difference is whether corroboration
was sought.

x00's recommendation is precise and I endorse it for v9.4: **require `order_corroboration` to be
searched for and recorded even when counts balance, and make a balanced list with NO corroboration
carry `ambiguous: true`.** As x00 puts it, *"Rule 8c currently treats imbalance as the hazard;
balanced-and-wrong is the more dangerous case because nothing flags it."* Also extend 8c to bare
`"X vs Y"` parentheticals -- commoner and easier to read past.

**This closes the ordered-mapping thread at six independent cases** (x06's 5-of-11, x19's two-of-three,
x00's balanced-and-wrong plus its control). The consistent lesson across all of them: **balanced counts
are necessary and nowhere near sufficient**, and corroboration is the only thing that ever caught the
error. Widen what 8c covers; never weaken what it demands.

## F-R82 — the strongest single argument for table repair: 18 tables gone, 90 compounds, ONE quantified pair (x00)
doc_57816 report **usable 0/0/0 with ALL EIGHTEEN TABLES ABSENT**, so a **90-compound paper yielded one
fully quantified pair.** Three of x00's six packets report usable 0/0/0.

**And x00 supplies the control from its own batch**: `dup__doc_36181` is a **four-page letter** with
tables intact (usable 2/2/2) and it **out-yields the 90-compound paper on table-evidenced pairs.**
x00's verdict: *"Table repair is worth more than any contract change on this evidence."*

With x15's 3-vs-64 natural experiment (F-R55) that is two independent within-extractor controls pointing
the same way. **Table/OCR repair is the top v9.4 investment**, ahead of every contract amendment in this
log, including rule 4e.

## F-R83 — one character decides whether a pair is recordable (x00) — trivial fix, real cost
In `compound_labels` composites, **the COMMA form yields no bare-number stem and blocks pairs**
(`"122, GSK-163929"`, `"5, Enantiomeric mixtures"`, and `"87, 109"` which **fuses two different
compounds**), while **the SEMICOLON form works fine** (`"2; BI-3406"`, `"10f; HH0043"` on doc_129493).

x00's fix: **normalise composites to semicolons.** That is a one-line packet-build change which
dissolves the fourth `_stems_of` defect (F-R71's comma-split-keeps-last-field) at source rather than in
the matcher. It also cost x00 a genuinely prose-named pair outright on doc_122084 (`"5, Enantiomeric
mixtures"`), which it dropped and documented rather than forcing.

Two more character-level losses with equally narrow fixes: **stereoisomer labels on doc_83976 carry ONE
FEWER PRIME than the paper** ((R,R)-(-)-9c" arrives as `(R,R)-(-)-9c'`), so no spelling of them occurs in
`paper_text` -- **two pairs lost**, fixed by normalising the prime characters in `_norm` as it already
does for dashes and ligatures. And **compound ranges whose en dash became an unresolved control byte**
(`"ligands 17[ctrl]19"`, `"Compounds 108[ctrl]114"`) mean any compound named only inside such a range
**exists nowhere as a token**, so rule 2 can never be met while rule 5 forbids repairing the quote --
**four labelled compounds lost (61, 110, 111, 113)**, recoverable by a narrow rule reading a control
byte between two bare integers in a compound-range context as an en dash.

## F-R84 — RULE 4e's REWRITE DEMONSTRABLY WORKED, and its residual gap is named (x00)
The first direct evidence that the 4e rewrite achieved its intent: on `dup__doc_36181` episode 1 the
authors name two pairs with an *"e.g."* and the table supplies three more, so **x00 recorded five (2
explicit + 3 systematic) where v9.2's stopping rule would have given two.**

That is the change working exactly as designed -- and it sits alongside F-R59/F-R75, where the same
rewrite's scope is the dominant variance source. **Both are true: 4e now admits evidence v9.2 dropped,
and its boundary is unspecified.** The fix is a boundary, not a reversal.

x00 names the residual gap, hit on **four of six papers**: there is **no `pair_basis` for "the change is
stated in prose at SERIES level and only the row mapping comes from a table."** x00 used `systematic`
with a `table_ref` and said so each time, *"but that reads downstream as 'the extractor enumerated
this' when the authors actually instructed the comparison."* **This directly corrupts the
explicit/enumerated split that E47's applicability inversion depends on** -- the 98%-applicable /
79%-firm `systematically_enumerated` band is partly made of author-instructed comparisons misfiled as
enumeration. A fourth `pair_basis` value is needed.

## F-R85 — `endash_as_e` false positives: a THIRD extractor, seven flags, zero true positives (x00)
x00 reports the flag hitting compound-label suffixes in **three of six packets** (`13e`, `9e`/`10e`,
`15e`/`16e`) -- **seven flags, zero true positives** -- and notes *"an extractor who trusts the flag
damages a correct value."*

With x16 (F-R73, two of six papers, both expensive) and x15 (F-R57, `g`/`e` meaning four different
things), that is **three extractors, zero confirmed true positives between them, against 877 instances
corpus-wide.** My own attempt to verify the label-collision mechanism failed and I recorded that as a
failed check; **three independent readers finding zero true positives is now much stronger evidence than
my inconclusive script**, and x16's gate (trailing token must not be a `compound_labels` entry or a
footnote label) is the fix to implement and then measure.

## F-R86 — F3's defect survived in a SECOND argument: `--key` still defaulted to the old corpus
F3 fixed `--tasks`, which defaulted to the frozen v9.2 packets. **`--key` has the same defect and F3 did
not touch it**: it defaults to `data/v9_repr100/ANSWER_KEY_DO_NOT_SHIP.json`, which covers only the 50
existing papers. The sweep loop iterates over the KEY, so the 50 fresh papers were skipped by a bare
`continue` with **no warning**, and the report printed `papers swept: 50` as though that were the corpus.

Corrected run, same inputs but the run's own merged key: **100 papers swept**, tables 238 -> 461, table
rows 7,030 -> 12,306, labels confirmed by their own table formula 25 -> 120, `quarantine_pair` 66 -> 134.
**The automated layer had silently delivered nothing on exactly the cohort whose absolute quality this
validation exists to measure.**

This is the **silently-wrong class, not the missing class**: a default path that still resolves makes a
half-corpus run look like a whole-corpus run. Two such defects are now confirmed in the same file, so
the fix is not a third patch but a rule -- **every corpus-path argument must be asserted against the
cohort it is being run on, and a paper in the cohort that the sweep cannot reach must be an error, not
a `continue`.**

Note the adjacent one in the frozen exporter: `answer_key()` returns `{}` for a missing file and the
export then reported `both endpoints with a SMILES: 0/3021 (0.0%)` as a result. Its own docstring says
this blanked every structure once before. **Three absent-becomes-silent defects now sit on the answer
key alone.**

## F-R87 — I nearly froze an EMPTY predictions file as the predictions
Building the freeze I guessed the quarantine's record key (`records`/`predictions`) instead of reading
it (`decisions`), got `0 records`, and **wrote the frozen artifact anyway** -- `n_records: 0`,
`n_removing: 0`, a valid sha256, and nothing in it. Only the printed count caught it.

Recording my own instance of the defect class this log is mostly about: **an absent collection became a
number, and the number looked like a measurement.** The corrected freeze is 231 records across 31
papers, 147 removing, sha `db0d25242aa7f0a1`. The freeze script now asserts the list is non-empty
before writing.

## F-R88 — `enumeration_class` in the export does NOT follow `pair_basis` (contract 4e says it is a fixed, total map)
Found while assembling the supplementary-results numbers from `data/v9_3_run_export/v9_2_all_pairs.csv`.
CONTRACT 4e fixes the mapping `explicit -> explicitly_discussed` and `stated_series|systematic ->
systematically_enumerated`, and says "nothing downstream re-derives this from the text". The released
export violates it on **1,604 of 3,021 rows (53.1%)**:

| `pair_basis` | `enumeration_class` | n |
|---|---|---|
| systematic | systematically_enumerated | 858 |
| stated_series | systematically_enumerated | 690 |
| **explicit** | **systematically_enumerated** | **638** |
| explicit | explicitly_discussed | 559 |
| **stated_series** | **explicitly_discussed** | **193** |
| **systematic** | **explicitly_discussed** | **83** |

So 638 `explicit` rows are classed as enumerated and 276 non-`explicit` rows as explicitly discussed.
Marginals: `pair_basis` explicit 1,197 / stated_series 883 / systematic 941; `enumeration_class`
explicitly_discussed 835 / systematically_enumerated 2,186.

**Why this matters beyond bookkeeping.** E-applicability's headline finding is that the two bases rank
in *opposite* directions on nominal vs high-confidence applicability (explicitly_discussed 30/34 and
29/34; enumerated 89/91 and 72/91). That finding is stratified on `enumeration_class`. If the derived
field disagrees with `pair_basis` on half the corpus in the release, any downstream re-stratification
on it is not the same stratification the instrument used.

**Not yet diagnosed**: whether extractors wrote `enumeration_class` free-hand (the checker does not
appear to enforce 4e's map), or whether the flattener derived it from something else. Both are
one-line fixes once known, but the *direction* of the fix differs: enforce-from-`pair_basis` vs
re-extract. Two further columns, `fold_change` and `value_suspect`, are **entirely empty** (0/3,021
non-empty) in the same export, which points at the flattener.

**Decision taken for the manuscript**: report `pair_basis` only; `enumeration_class` is not quoted
anywhere in the supplementary. Reference-sample instrument results that were stratified on it are
reported as measurements of the reference sample, not of the release.

## F-R89 — AUDIT_200_SPEC's frozen-prediction numbers are stale relative to the artifact it describes
`experiments/covalentformer/v9_3/AUDIT_200_SPEC.md` s2 cites "244 records, 194 removing, SHA256
`c641d256c117a88c`". The run's actual frozen artifact and `data/v9_3_audit200/SAMPLE_MANIFEST.json`
both carry **231 records / 147 removing / 31 papers / sha `db0d25242aa7f0a1`** (F-R87's corrected
freeze). The manifest and the file agree; the spec does not. The spec text was not updated after the
re-freeze. Harmless to the audit itself (the sampler read the file, not the spec), but the spec is the
document an external reviewer would read first.

## F-R90 — full recomputation of duplicate-extraction agreement over all 20 papers supersedes F-R54's partial figures
F-R54 reported median unordered Jaccard 0.953, pooled directed 0.717, 7 papers at 1.00 and 6 below 0.70
over **18** papers, and flagged itself as ad-hoc and mid-run. Recomputing from
`data/v9_3_run/workspaces/*/out/*.json` joined through `ASSIGNMENT.json`, detecting duplicates as docs
appearing in >=2 workspaces (the `dup__` filename prefix is used by only one submission, which is why
the first pass found 2), gives all 20 papers:

- 19 defined ratios (1 paper: both readers recorded 0 modifications -> undefined, agreement on absence)
- median unordered Jaccard **0.933**, median directed **0.913**
- pooled unordered **376/525 = 0.716**, pooled directed **375/526 = 0.713**
- 5 papers at J=1.00, 7 below 0.70
- direction agreement on shared modifications **375/376 = 99.7%**
- aggregate counts 419 vs 482 (13% apart) -- counts agree far better than identities
- size split: >=20 records median J **0.690** (n=11, pooled 0.698) vs <20 median **0.967** (n=8,
  pooled 0.821); Spearman rho = **-0.672, p = 0.0016** between paper yield and agreement
- excluding the 2 replacement-reader papers: 17 defined, median 0.727, pooled 0.699 -- the median is
  unstable at this n, the pooled ratio is not, so both must be reported

F-R54's numbers are not deleted; they are superseded by this full recomputation. The substantive
reading is unchanged and now has a mechanism: **disagreement is not distributed noise, it is
concentrated in large enumeration tables, i.e. in contract 4e's third row.** Rationale table written to
`manuscript/tables/reproducibility.json`.

## F-R88c — CORRECTION to F-R88: the enumeration_class violation is 914 (30.3%), not 1,604 (53.1%)
My F-R88 headline was wrong and is corrected here; the original number stays above, uncorrected, as
the record of the error. I computed 1,604 as 638 + 690 + 276, which counts
`stated_series -> systematically_enumerated` (690 rows) as a violation. CONTRACT 4e declares that
pairing CORRECT (`stated_series|systematic -> systematically_enumerated`). The violating cells are
only those three where the mapping is broken:

| pair_basis | enumeration_class | n | verdict |
|---|---|---:|---|
| systematic | systematically_enumerated | 858 | compliant |
| stated_series | systematically_enumerated | 690 | compliant (I wrongly counted these) |
| explicit | systematically_enumerated | 638 | VIOLATION |
| explicit | explicitly_discussed | 559 | compliant |
| stated_series | explicitly_discussed | 193 | VIOLATION |
| systematic | explicitly_discussed | 83 | VIOLATION |

**Corrected figure: 914 of 3,021 rows (30.3%), across 86 papers.** The *decision* F-R88 recorded is
unchanged and still right: report `pair_basis` only, never `enumeration_class`, and treat the
instrument results stratified on it as measurements of the reference sample. Nothing in the
manuscript quoted either figure.

Cause, also corrected: not a flattener artifact. CONTRACT.md line 554 says the mapping is "fixed and
total" and that "nothing downstream re-derives this from the text"; `export_review_package.py:143`
re-derives it anyway from `intent_pair_link` / `assignment_by_order` / `before_inferred` /
`pair_source`. **The exporter violates the contract.**

Second correction, same entry: `value_suspect` being 0/3,021 is the dead PAIR-level spelling;
`outcome_value_suspect` carried all 51 true tokens. The genuinely destroyed field is **`unit_suspect`**
(556 rows / 379 pairs / 10 papers), which had no column at all, together with `fold_change`
(1,346 rows), `order_counts` and `order_corroboration`. `unit_suspect` is the one that matters,
because the blinded audit independently found the unit fault it exists to flag (below).

## F-R91 — blinded audit of the released records: my recomputation from the 10 verdict files
240 readings -> **200 unique records, 115 episodes, 57 papers, 40 double-scored**; all 240 parsed,
0 unparsed. Normalised the five JSON shapes (a02/a03 wrap under `verdicts`) and the three boolean
spellings (`true`, `True`, `'true || true'`), with unparsed counted as unparsed, never as a pass.
Defects deduplicated to one per `pair_uid`. Script: `manuscript/scripts/audit_numbers.py`,
output `manuscript/tables/audit_numbers.json`.

Stratum weighting from the frozen predictions (147 removing / 3,021 = 4.87% base rate) and the
cohort split: population 1,548 / 1,326 / 79 / 68 against a sample of 60 / 60 / 40 / 40.

| axis | raw | weighted | papers |
|---|---|---:|---:|
| applicability, narrow (different edit / no evidence) | 15/200 = 7.5% | 8.4% | 8 |
| applicability, series-context-only | 35/200 = 17.5% | 15.9% | -- |
| faithfulness supported | 173/200 = 86.5% | 80.0% | -- |
| faithfulness retrospective (own category, NOT folded) | 15/200 = 7.5% | 11.0% | 10 |
| faithfulness overstated/unsupported | 12/200 = 6.0% | 9.0% | 10 |
| attribution defect | 12/200 = 6.0% | 3.7% | **3** |
| structural inconsistency | 28/200 = 14.0% | 12.4% | 17 |
| identity parent wrong | 2/200 = 1.0% | 1.6% | 2 |
| identity product wrong | 16/200 = 8.0% | 3.3% | 8 |
| disclosure product-revealing | 48/198 = 24.2% | 19.7% | 22 |
| outcome direction wrong | 15/190 = 7.9% | 11.0% | **12** |
| outcome unit wrong | 8/149 = 5.4% | 7.8% | 4 |
| outcome value wrong | 1/148 = 0.7% | 1.1% | 1 |

Endpoints (400): verified 380, contradicted 13, source_conflict 5, unverifiable 2 -> **accuracy
380/398 = 95.5%** (93.0-97.1), **coverage 398/400 = 99.5%**. Both endpoints verified 180/200 (90.0%,
weighted 93.6%); neither contradicted 182/200.

Unions on the same 200 records, axes named: core five (applicability-narrow, faithfulness,
attribution, identity, structure) **134 clean (67.0% raw, 67.4% weighted)**; + retrospective 123
(61.5 / 59.6); + numeric 116 (58.0 / 54.1); + both **107 (53.5 / 47.8)**.

Quarantine screen, frozen before adjudication: 80 predicted faulty (72 identity-flagged, 13
null-edit), 18 adjudicated identity-wrong, 13 of them flagged. **Precision 13/80 = 16.2%
(9.7-25.8), recall 13/18 = 72.2% (49.1-87.5).** 61 of the 72 identity-flagged had BOTH endpoints
verified; 8 of 13 null-edit removals were judged structurally consistent. The screen removes ~5
sound records per unsound one caught and misses ~1/4 of the unsound.

Agreement on the 40 double-scored: attribution 40/40, identity 78/80 endpoints, structure 38/40,
faithfulness 37/40, disclosure 34/40, applicability 32/40. The ordering is the same as the reference
instruments: checkable referents are near-deterministic, specificity and disclosure judgements are
where two careful readers divide.

### Where I disagree with the aggregate as it was handed to me
- **applicability 8.4%** matches exactly, but only under the NARROW definition; the broad reading
  (counting series-context-only) is 25.0% raw / 24.2% weighted. Both must be printed.
- **attribution**: I get 6.0% raw / **3.7% weighted**, not 4.9%. Insensitive to the union rule
  (first-reading-only gives the same 12 records).
- **faithfulness supported**: 173/200 = **86.5%**, not 87.0%.
- **disclosure**: **48/198** under the union rule, 46/198 first-reading-only. The handed figure of
  46/200 has the wrong denominator: 2 records carry no reasoning component and cannot leak.
- **quarantine**: **precision 13/80 = 16.2%, recall 13/18 = 72.2%**, counting `source_conflict` as
  wrong and using all 80 predicted-faulty. The handed 16.7% / 64.7% corresponds to 12/72 and 11/17;
  I reproduce neither cell from the verdict files. Restricting to the 72 identity-flagged gives
  11/72 = 15.3% and 11/18 = 61.1%. The denominator choice must be stated with the number.
- **flagged-but-verified**: I count **61 of 72** identity-flagged with both endpoints verified
  (67 of all 80 predicted-faulty), not 55.
- **unions**: 66 / 77 / 84 / 93 defective (union over readings) or 66 / 74 / 83 / 89
  (first-reading-only), against the handed 63 / 74 / 80 / 89. Two of four cells reproduce exactly;
  the rest differ by 3-4 records, which is the union-over-double-readings rule.
- **direction faults**: **15** records over 12 papers, not 6-8. They are three faults, not one:
  outright reversals (a minority), mis-anchored result statements, and -- the largest group --
  a direction inferred from a prose hedge ("retaining good activity", "no significant increase")
  and recorded as `unchanged` where the paper's numbers show a change. **The indicated fix is to
  forbid a direction that rests on a hedge with no accompanying value.**
- **image/vector tables**: 9 of the 15 direction-wrong records sit on a paper whose auditor note
  records recovering the table by rendering the page. All 10 auditors mention page rendering, over
  33 papers. The causal claim is supported by the auditors' own notes, not independently verified
  by me.

## F-R92 — queued for the manuscript resume: `sup_numbers.json` holds the pre-fix enumeration distribution
**Date:** 2026-12-20. **Owner:** team-lead (manuscript work is paused by instruction; this is
recorded so the pause does not lose it).

`manuscript/tables/sup_numbers.json :: dist_enumeration_class` carries the OLD derived
distribution `{systematically_enumerated: 2186, explicitly_discussed: 835}`. The contract
mapping gives `{1824, 1197}`, so the stored figure is **wrong by 362 pairs in each band**.
Found by workstream E while fixing the re-derivation (F-R88c / A-34); out of its scope and
out of mine while the manuscript is paused.

Two things make this safe to defer rather than urgent:
- The supplementary PDF **never quotes `enumeration_class`** — the manuscript agent
  independently decided to report `pair_basis` only, before the magnitude was settled. So the
  wrong number is in a numbers table, not in the document.
- The underlying defect is fixed and test-locked in `v9_3_1`.

**On resume, do all three or none:** regenerate `dist_enumeration_class` from the fixed export
(`data/v9_3_1/export_v93_run_fix45/`), re-check that no prose depends on the old split, and
confirm the supplementary still never quotes the derived class.

**Do NOT** restate the 98%-applicable / 79%-firm band as a corrected figure. Workstream E
measured `pair_basis` on **0 of 2,534** v9.2 pairs, so that estimand is UNAVAILABLE, not merely
wrong, and all 125 audited items in it are v9.2 pairs. A corrected-looking number there would be
a proxy, which the lead has ruled out. Recovering it means re-running that audit on the v9.3 run.

Related, already recorded: the restratification collapses the applicability band gap from 10.9
points to 0.6, so any prose asserting that explicitly-discussed pairs are more applicable than
systematically-enumerated ones rests on the mis-derived field and must not be carried forward.
