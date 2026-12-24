# Vocabulary reference — the six distinctions that cost the most

Every example below is a **real record from a real paper**, checked against the source PDF by an
independent reader who did not produce it. Papers are cited by DOI so you can look them up. Where a
figure is given for how often something happened, the denominator is stated.

Read this once before your first paper, and come back to it whenever you hesitate on one of these
six fields. They are not the hardest chemistry in the task; they are where careful chemists
reproducibly disagree with the rules.

---

## 1. `source_remove`: `firsthand` vs `reported`

**The rule.** `reported` is reserved for a decision made by **someone else** that this paper
describes — a review, a perspective, a patent survey. `firsthand` is the authors of this paper
describing a decision **they** made.

**The error.** A borrowed *expectation* is not a borrowed *decision*. If the authors made the
compounds themselves because earlier literature led them to expect something, that is a **firsthand**
decision whose motivation came from prior work — and the borrowed expectation is carried by the
hypothesis-role field, value `prior_knowledge_applied`, which the rules explicitly bless as a
legitimate design motivation.

**Worked example — the most reproducible error in the entire audit.**
*J. Med. Chem.* 2002 (10.1021/jm0108202), carbonic-anhydrase inhibitors.

The paper's authors prepare sulfonamide–metal complexes themselves: *"Furthermore, metal complexes of
such derivatives were also obtained **because it was recently shown that** …"*, with their own
preparation in the Experimental. One episode's records set `source_remove: reported`, justified in the
note as *"the expectation is taken wholesale from earlier work."*

That justification confuses the provenance of the **hypothesis** with the provenance of the
**decision**.

| field | recorded | correct |
|---|---|---|
| `source_remove` | `reported` | **`firsthand`** |
| `hypothesis_role` | `prior_knowledge_applied` | `prior_knowledge_applied` (already right) |

**How reproducible:** every one of the **12 independent readings** of that episode's pairs — by
**9 of the 10 auditors**, on 10 different pairs, with no contact between them — called the attribution
incorrect, and it reproduced on an independent second reading of the same pair. This is not a slip.
It is what happens when `reported` is read as "the idea came from elsewhere".

**Second defect in the same records, and it travels with the first.** A non-firsthand record must
*also* say whose reasoning it is **in the reasoning text** — "the authors of ref 26 reasoned…", "the
review authors suggest…". None of these records carried a provenance marker. So the record was
internally inconsistent as well as wrong: if you find yourself writing `reported` and your text needs
no marker, that is the signal you meant `firsthand`.

**The test, in one line:** *Who physically decided to make this compound?* Not: *whose idea was it
originally?*

Put the other way round, which is how the rules now put it: **reasoning *from* the literature is not
reasoning *belonging to* the literature.** If the people who made the compound are the people writing
the sentence, the decision is firsthand, however much of the motivation they borrowed.

---

## 2. `pair_basis`: `explicit` / `stated_series` / `systematic`

**The rule.** This field records, and is the **only** place that records, whether the authors
discussed this pair or whether you enumerated it from a mapping they established. Downstream training
weights and filters on it, so an inconsistent value is not a bookkeeping nit.

| value | what must be true |
|---|---|
| `explicit` | **a sentence names both compounds and the change between them** |
| `stated_series` | the authors identify a common parent and a design objective for a series; you extract the qualifying analogues |
| `systematic` | the authors establish an unambiguous parent-to-derivative mapping through a table or a naming convention, with no sentence per pair — and you give the table reference or the convention |

These rows are **cumulative, not alternatives.** If a paper names four pairs in prose *and* prints a
table with an unambiguous parent column, the four are `explicit` and the table rows are `systematic`.
A pair admitted by more than one row takes the strongest basis available, in the order
`explicit` > `stated_series` > `systematic`.

**The error — and it is an internal-consistency error, not a judgement call.**
*J. Med. Chem.* 2009 (10.1021/jm8015848), cyanoguanidine P2X7 antagonists.

Two sibling pairs from one episode, 13 → 16 and 13 → 23, rest on **the same Table 1, the same stated
parent 13, and the same shape of prose sentence** — one that names only the analogue, never the
parent. They were recorded `stated_series` and `systematic` respectively. Under the strongest-basis
ordering they must agree. Neither can be `explicit`: no sentence names both compounds.

The auditor's phrasing is the one to keep: *"same table, same stated parent, same shape of prose
sentence."* If two pairs in your submission differ only in which one you typed first, their
`pair_basis` must match. **Four independent readers reached this same conclusion on this same field**,
which is why it has a worked example here.

**A second, related slip in the same records.** The pair-evidence field was set to
`prose_names_pair` while the quoted sentence names only one of the two compounds. If the sentence
names one, the honest value is `series_member`, and the parent-was-inferred flag goes on.

**The test, in one line:** *Can I point at one sentence that contains both labels and the change?* If
no, it is not `explicit`, whatever else it is.

### The fourth case, which is the one most often got wrong

A table whose rows **share a scaffold but identify no parent** does **not** establish a mapping.
Varying R-groups down a column is not a parent-to-derivative relationship. Record the episode and its
objective, record **no directed pairs**, and say in the episode note how many compounds were present
and why no pair was directed. Do not manufacture a parent.

---

## 3. `observed_direction` is the direction of the NUMBER

**The rule.** `observed_direction` anchors to the numerical value of the endpoint you name.
`desired_direction` is the biology, and you take it from the authors' stated goal — never from the
endpoint itself. Raising an IC50 against an off-target is a success, and only the stated goal says so.

| endpoint | before | after | `observed_direction` | `desired_direction` |
|---|---|---|---|---|
| IC50 | 100 nM | 20 nM | `decrease` | `decrease` |
| IC50 | 45 nM | 73 nM | **`increase`** | `decrease` |
| pIC50 | 6 | 7 | `increase` | `increase` |
| solubility | 10 µM | 50 µM | `increase` | `increase` |
| clearance | 30 | 60 | `increase` | `decrease` |
| microsomal half-life | 10 min | 40 min | `increase` | `increase` |

Row two is the whole point: **an IC50 rising from 45 to 73 nM is an increase in the measured
endpoint even though potency fell.** Potency is an interpretation of the number; the direction field
records the number.

**Worked example A — a qualitative gloss substituted for the number.**
*ACS Med. Chem. Lett.* 2024 (10.1021/acsmedchemlett.4c00156), SOS1 naphthyridines.

A pair records `observed_direction: unchanged` on p-ERK IC50. Table 1 prints **45 nM → 73 nM**. The
extractor anchored on the authors' *"no further benefit"* — a qualitative interpretation of the
outcome — because the table was absent from the text layer. It renders fine from the PDF. "No further
benefit" is not a measurement of no change.

**Worked example B — an absolute threshold misread as a pairwise comparison.**
*J. Med. Chem.* 2021 (10.1021/acs.jmedchem.1c00047), proteasome inhibitors.

Mouse intrinsic clearance recorded `increase`. Table 6 prints 2.5 → 1.8 mL/min/g: a **decrease**. The
error comes from reading *"However, the CLi was above our targeted level of <1 mL/min/g"* as a
comparison with the parent when it is a statement about an **absolute threshold**. Note what is right
in that same record: `objective_met: false` against the authors' stated threshold is correct. The
threshold judgement and the direction are different fields and here they point different ways.

**Worked example C — the principled contrast, from the same paper.** A third endpoint in that record
moves 6.6 → 6.4 where the table states its standard deviations are ≤ 0.4. `unchanged` is **correct**
there, and the note should say which stated precision was applied. A blanket "any change is a
direction" rule would manufacture a different error.

**What this cost, measured.** Across 200 audited records, **15 records over 12 papers (7.9% of the 190
with a scorable direction)** carried a wrong direction. They are three distinct faults, not one:
outright sign reversals (a minority); a result statement re-attached to the wrong pair; and — the
largest group — **a direction inferred from a prose hedge and recorded as `unchanged` where the
paper's numbers show a change.** Every confirmed instance sat on a paper whose table was missing from
the text layer.

**The rule that follows, and it is binding:** *no direction may rest on a prose hedge.* The current
rules give you four things to record it with instead, and you should know all four before your first
outcome row:

| what you have | what you record |
|---|---|
| two numbers | the direction, basis **measured values** |
| an explicit comparative sentence — "equipotent with 7", "comparable IC50 to 7", "2-fold less potent than 7" | the direction, basis **author-qualitative**, with that sentence in the direction-quote field |
| a goal interpretation — "no further benefit", "retaining good activity", "above our targeted level" | the **objective-met** field with basis author-stated, and the note. **Never** the direction |
| neither the numbers nor an author comparison | **`not_determined`** — which is honest, is not a reason to drop the pair, and is an **error** if decidable numbers are in fact in the record |

And `unchanged` now has a stated tolerance, because an unstated one is arbitrary *and* invisible —
one audited record called a 1.12x change "unchanged" and a 1.23x change "decrease" in the same row:

- **ratio scale** (concentrations, times, rates, clearances, solubilities, percentages): the larger
  value at most **1.20x** the smaller;
- **log scale** (pIC50, pKi, logP, anything in log units): at most **0.10 log units**. A ratio test on
  a p-metric is not conservative, it is **wrong** — a pKi moving 5.39 → 4.68 is a 1.15x *ratio* and a
  5.1-fold loss;
- **overlapping stated error bars override both**, at any separation, and the bars go in the note;
- outside the band with no overlapping bars, `unchanged` is an **error**.

Two more shapes that are not a direction at all. **Both values censored at the same bound** —
`>20 → >20 µM` — means increase, decrease and unchanged are all three false: record `not_determined`
and keep both printed bounds. A bound on **one** side decides only when it points **away** from the
other value. And **two assays in one outcome row** is two rows: one audited record collapsed a rising
enzyme Ki and a falling cellular value into a single sign.

---

## 4. Faithfulness: `supported` vs `overstated` vs `retrospective`

**The rule.** Record reasoning at the **same certainty, scope and causal force** the authors used. A
possibility stays a possibility. An observed association must not become a causal explanation. And —
the leading rule of the whole task — a retrospective explanation must not become an intention.

| verdict | what it means |
|---|---|
| `supported` | the paper supports the recorded reasoning, at the strength recorded |
| `overstated` | the reasoning is in the paper but firmer, broader or more causal than the authors made it |
| `retrospective` | the reasoning is a conclusion drawn *from* the data, recorded as an aim held *before* it |

### The dominant real failure, as a shape

> Quote a **results** sentence → rewrite it as the prospective objective → leave the attribution set
> to *author-stated intent*.

**Worked example.** *J. Med. Chem.* 1997 (10.1021/jm970131j), 6,7-benzomorphans.

| | |
|---|---|
| quote offered for the objective | *"Further variations of the side chain of normetazocine **revealed that** the 2-methoxypropyl substituent **seems to be** an optimized structural element"* |
| objective text recorded | "Find out whether any other side chain beats the 2-methoxypropyl group" |
| attribution recorded | author-stated intent |
| correct | **author interpretation** (or unclear); the objective is retrospective |

The variations clearly happened, so the record is not fabricated — and that is exactly why this is
the failure mode that survives casual review. An independent reader who read the whole paragraph in
the PDF reports that **every sentence in it is retrospective and the authors attribute no
intention.** Two independent auditors flagged this same defect on two different pairs of this paper.

**Worked example — both shapes of the constraint defect at once.**
*J. Med. Chem.* 1996 (10.1021/jm950372w), spiroglumide amides.

The objective quote is *"The amidation of spiroglumide with α-amidoglutamic and -aspartic acid
derivatives **led to** several compounds exhibiting potent … antagonism"* — a result. The recorded
objective converts it into an aim **and** bolts on a purpose clause that appears nowhere in the quote
(*"…whose second acid function lets a further group be carried on an amide"*). That is a result
re-presented as a requirement, with an invented purpose clause on top.

### Giveaway phrases

If your objective, hypothesis or strategy quote contains one of these, stop and re-read the
paragraph before you claim author-stated intent:

> *revealed that · showed that · the data of Table N show that · indicated that · led to ·
> resulted in · confirmed that · proved to be · was found to be · afforded compounds exhibiting*

**How common, measured.** Of the **15 retrospective verdicts** in the 200-record audit, **9 carry this
exact diagnosis, across 5 papers and 5 independent auditors** — 10 over 6 and 6 by a second reading of
the same notes; the two classifications differ on two borderline cases, not on the data. Auditors
noted repeatedly that *the same extractors get it right elsewhere in the same submission* — so it is
an inconsistency to be caught by habit, not a misreading to be trained out.

### The two things this rule does NOT ask for

1. **Do not remove scientific substance.** Keep positions, groups, numeric targets, mechanisms,
   half-lives, dihedral angles and SAR rankings. An earlier version of this task carried a hedging
   instruction and it deleted exactly those things from the records; it was withdrawn. The correction
   is to **certainty**, not to content. If you find yourself dropping a number or a position to
   satisfy this rule, you are applying it wrongly.
2. **Do not weaken an objective because its hypothesis is speculative.** Authors routinely hold a
   definite goal and an uncertain mechanism. Record each at its own strength.

Scope matters as much as certainty: *"there was some indication that substitution near the attachment
point lowered activity in this series"* is not *"substitution near the attachment point lowers
activity"*.

---

## 5. Stereochemistry and the identity vocabulary

Stereochemistry was the **weakest axis in the audited corpus**, by the agreement of three independent
auditors reaching it by different routes.

**Two vocabularies are in play and they are not the same field.** The identity verdict says whether
the structure is right; the stereochemistry class says *how* it is right or wrong — `match`,
`representation`, `racemate_vs_enantiomer`, `contradicted`, `not_applicable`, or **`unverifiable`**
where the source cannot settle the centre at all. Use the last one rather than guessing: an axis with
no "cannot be settled" value silently absorbs guesses, and this one was added for that reason.

**The identity vocabulary**, judged **separately for each endpoint** of a pair — a pair is fully
verified only when both sides are:

| value | when |
|---|---|
| `verified` | the paper settles the structure and it matches |
| `contradicted` | the paper settles the structure and it does not match |
| `unverifiable` | the paper does not settle it — **say so; never guess, and never mark something verified because it looks plausible** |
| `source_conflict` | **the paper contradicts itself** and no section settles it |

`source_conflict` is a real and frequent answer, not a cop-out. Audited papers contradict themselves
about regiochemistry (Results say piperidine-2-carbonyl, the synthesis and NMR say the 4-carbonyl, and
the mass spectrum cannot discriminate), about ring fusion (thieno[2,3-*d*] in the Results, [2,3-*b*] in
the Scheme and Experimental), and about substitution positions printed one way in the text and another
in the table. In every audited case the right handling was the same: **quote verbatim, flag the
ambiguity, name the alternative.**

### The four failure modes, each with a real case

| mode | example | why it is wrong |
|---|---|---|
| **total erasure** | 10.1021/jm010538v — a methanocarba nucleotide recorded with **zero** stereocentres defined (seven unassigned) while the parent nucleotide is fully specified | the pair is stereochemically asymmetric: one side is specified and the other is not, so the recorded "change" includes a change in specification |
| **half-specification** | 10.1021/jm00378a014 — only one of two ring-fusion centres defined, so **four separately assayed compounds collapse onto two strings** (including a *trans* and its *cis* diastereomer, listed as separate table rows) | the structure can no longer distinguish compounds the paper assays separately |
| **a racemate asserted as a single enantiomer — and the wrong hand** | 10.1021/acsmedchemlett.8b00382 — a parent recorded as (*S*) where the paper says *"racemic compound 12"*, the table draws no stereobond, and **the bound enantiomer is (*R*)** | two errors stacked: a configuration asserted where none exists, and the one asserted is the opposite of the active one |
| **gratuitous over-specification** | 10.1021/jm990456v — an amidine C=N geometry fixed where the paper leaves it undefined | asserting geometry the literature does not support trains a model to predict it |

### Representation versus genuine contradiction

Keep these apart; they are different verdicts.

- **Representation.** The paper never assigns the configuration or geometry — often it **explicitly
  denies** one, as with oximes reported as an E/Z mixture by doubled NMR, or arylidenes where the
  authors say they *"observe E- and Z- isomers separately"*. The recorded structure over-specifies
  what the paper leaves open. That is a representation problem.
- **Contradicted.** The paper **states** a configuration and the record carries the opposite. Worked
  example: in 10.1021/jm950372w, Table 4 prints conf = *R* for compound 72 while the recorded product
  encodes *S*. The auditor checked CIP priorities in **both** amide frames and confirmed they are
  identical, so *S* and *R* here are **genuinely opposite configurations, not a CIP artefact of the
  regiochange.** The consequence is chemical, not clerical: under the table that pair carries **two**
  changes rather than one, so the authors' "about one-half the affinity" is not a clean regio
  comparison at all.

The discipline that separates them: before recording either, **check whether the paper assigns the
centre at all**, and look for *racemic*, *(+)-*, *(−)-*, *trans-*, *cis-* and a configuration column
near the compound label.

### Do not use the elemental-analysis line as your identity check

Three audited papers print formulas that contradict their own compound names — one paper prints the
**same formula for five different compounds with five different masses**. In every case checked, the
printed **masses were right** and the formulas were wrong.

- **Reliable:** the IUPAC names in the Experimental section, and the reported masses (HRMS, [M+H]⁺).
- **Not reliable:** the Anal./formula lines, and the salt or counterion state, which in one audited
  paper is a free base in the body and a hydrochloride in the Experimental title of the same paper.

And before you call a column reading an inference: **search the Experimental for the IUPAC name
first.** One audited record called a substitution-position reading *"an inference, not something the
table states"* when the Experimental section settles it outright.

---

## 6. Ordered mappings — "respectively" lists (Rule 8c)

Named by extractors as **the single most dangerous construct in this corpus, and the commonest** —
seven lists in one batch of five papers.

You are being asked to map two ordered sets onto each other with nothing but order. **A list that does
not balance looks identical to one that does until you count.**

**What the rule demands, on every pair an ordered mapping produced:**

1. the flag that the assignment rests on order;
2. **`order_counts` — the two counts as the paper prints them, left side first.** Counting is the
   check; recording the count is how we know you did it;
3. **named corroboration** — the Experimental IUPAC names, a ring name carried in the prose, a
   surviving substituent column, a scheme caption. If nothing was available to check against, say
   that: it is a finding, not a failure;
4. if the counts **differ**, the mapping is not determined by order: flag it ambiguous, give the
   alternative reading in one sentence, and say which member you dropped and on what grounds — or do
   not record the pair. *An unbalanced list silently closed by dropping a member is the worst outcome
   available here.*

### Worked example — the naive ordered reading gets 5 of 11 wrong

*J. Med. Chem.* 2003 (10.1021/jm020985q), growth-hormone secretagogues. Confirmed in full by
an independent auditor against the PDF.

> *"In both compounds 7 and 28, we replaced the Aib residue with A (34, 35), B (36, 37), C (38) …"*
> — eleven compound numbers in parentheses, in groups.

It reads like an ordered mapping of two parents onto pairs of products, one product per parent per
modification. It is not.

**Count first. This list does not balance: `order_counts` is [2, 11].** Two parents on the left,
eleven compound numbers on the right. What *looks* tidy is the parentheses — a run of two-number
groups invites you to read one compound from each parent, straight down the list. Counting is what
tells you the parenthetical groups cannot line up with the two parents:

- **(38) and (41) are singles**, not pairs;
- **(42, 43) is one compound twice** — Table 1's sequence column prints both with the same sequence,
  two HPLC-separated isomers the paper never distinguishes structurally, **both descending from the
  formyl parent 7** and neither from the acetyl parent 28;
- **41 descends from 28**, not from 7;
- and the isovaleryl pair is **printed reversed** — 39 is the acetyl compound, 40 the formyl one.

**Both steps are needed, and this is the part to carry away: the count alone tells you only that order
is not the mechanism.** Checking the Experimental names and the sequence column is what tells you
which way round the real pairs go. The extractor did both, used the sequence column rather than the
printed order, flagged the pair ambiguous and gave the order reading as the alternative — exactly what
the rule asks for. The naive ordered reading gets **5 of 11 assignments wrong**, and **no reader
notices without counting.**

### Balanced counts are necessary and nowhere near sufficient

The clearest single case, with a matched control **inside the same paper** (10.1021/jm200279v):

| | list | counts | order reading |
|---|---|---|---|
| episode 12 | *"Amide, sulfonamide, alcohol, and ester derivatives in 67-70"* | 4 vs 4 — **balanced** | **WRONG.** The paper refutes it two sentences later: *"The alcohol 67 and ester 68 … sulfonamide 70 and to some degree amide 69."* |
| episode 14 | a 2-vs-2 list of the same shape | balanced | **correct**, and corroborated twice |

Same paper, same shape, opposite truth. **The only difference is whether corroboration was sought.**
Six independent cases in the reference run say the same thing.

So the rule has **three paths**, and balance alone is not one of them:

| what you found | what you record |
|---|---|
| the counts differ | `ambiguous: true` with an `alternative` |
| the counts balance, **no corroboration found** | `ambiguous: true` with an `alternative` naming the other reading |
| the counts balance, **corroboration found** | name it in `order_corroboration`, no flag — **the only unflagged by-order path** |

### And the flag is not a mark against you

This is the most important sentence in this section, because the rule backfires without it.

**`ambiguous: true` is not a penalty and it is not a rejection.** A flagged row is fully usable.
**Do not go hunting for something to write in `order_corroboration` in order to clear the flag** —
inventing corroboration is a quote-integrity violation, and it is **far worse than a flagged pair**,
because it destroys the one signal that has ever caught this error. An uncorroborated by-order mapping
is precisely "a reading a reasonable second reader could make differently", which is what the ambiguity
flag is *for*.

> **"Nothing was available to check it against", plus the flag, is a complete and correct record.**

Corroboration is the detector, not a box to clear. A field you can satisfy with a plausible sentence
is a field that will be satisfied with plausible sentences.

### When the rule says reject the paper's own order, do it — and there is a field for it

**A declared reversal is a legitimate record, not an error**, and it has its own field:

```json
"assignment_by_order": true,
"order_reversed": true,
"order_corroboration": "Table 1's drawn R groups and the Experimental names for 39 and 40 give the
                        opposite order to the sentence; mapped by fluorine count."
```

`order_reversed: true` **requires** `order_corroboration` — you may overrule the paper, but not
silently. One audited extractor declared a reversal and the auditor's verdict was: *"That one is
correct, not a fault; if a checker flags it, the checker is wrong."* (10.1021/jm4010434, the same
paper as the attribution case in §1.)

Order was overruled correctly more than once. In 10.1021/acs.jmedchem.3c01961 the "respectively" list
is printed in an order **the structures refute**; the extractor rejected the printed order and mapped
by fluorine count, and **Table 1's drawn R groups plus the Experimental names prove the extractor
right and the paper wrong.** In another audited paper, two of three ordered mappings were printed
wrong and order was refuted both times.

Across the reference run and audit, this rule was **vindicated seven times, including two cases where
the paper's own printed order was wrong and the extractor was right.** It is the rule most worth the
time it costs you.

### Also covered

A sentence naming a **range** — *"the ester intermediates 13-19 afforded the target acids 4-10"* —
is the paper naming its members, and a fully determined pair must not be dropped for it. Quote the
sentence, declare that the assignment rests on order, and count both sides. But **never retype a range
as a label**: a compound label is a single entry from the list you were given.

Bare parenthetical comparisons — *"X vs Y"* — are the same construct in shorter clothing, and are
easier to read past. Count them too.
