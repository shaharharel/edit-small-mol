# Extracting design reasoning from medicinal-chemistry papers

## The task

**Read this first.** Never infer a design objective from the structural difference between two
compounds, or from their measured outcomes. If the authors describe what they made, or what
happened, without stating why they pursued it, leave the design objective `null`. Do not convert a
retrospective explanation into an intention. This is the single rule that decides whether your
submission is usable.

You are given one paper at a time. For each, record the **design decisions** the authors made: what
they were trying to achieve, how they reasoned about it, which compound pairs they made, and what
happened.

We are building a model that proposes the next compound to make. Given a molecule and a design goal
it should propose an analogue that serves that goal — and we want to know whether supplying the
authors' mechanistic reasoning, not just their objective, makes it better at that. So we ask you to
record reasoning at up to three levels of abstraction, wherever the paper supports them.

One submission per paper, as JSON.

## The reasoning hierarchy

This is the heart of the task. A design decision is often stated at several levels:

| level | question it answers | example |
|---|---|---|
| `objective` | what property or outcome should improve? | "Improve metabolic stability in human microsomes" |
| `hypothesis` | what molecular or physicochemical characteristic should change? | "Prevent oxidation at the electron-rich ring" |
| `strategy` | what general structural approach accomplishes that? | "Block the identified soft spot" |
| `constraints` | what had to be preserved meanwhile? (**optional in v9.3**) | "retain potency", "keep selectivity over wild-type" |

**Record only the levels the authors actually state.** Any level you cannot find is `null`, and
`null` is a finding, not a gap in your work — we are measuring how much of this the literature
really contains, so an invented hypothesis is worse than a missing one.

Two cautions:

- **Do not infer a hypothesis from the fact that a change was made.** That a fluorine went on does
  not mean the authors stated an oxidation hypothesis.
- **If the strategy only restates the hypothesis in other words, leave `strategy` null.** Repeating
  a level in different words is not a second level, and marking it as one corrupts the measurement.

`constraints` is **optional in v9.3, and it is no longer part of the default model input.** Three
independent v9.2 measurements agree: constraints narrowed the answer space by nothing (mean
confidence gain +0.00, 0 upgrades in 24 items, the third such confirmation), they carried 8 of the
12 faithfulness defects (28% defective against <=5% for every other level), and they cost effort to
populate. They are **preserved when the authors explicitly state them**, because a stated
multi-objective problem is real evidence about design -- "improve solubility while maintaining
potency" is two pieces of information and compressing it to "improve solubility" loses the problem
the authors faced. But do not go hunting for one, and never manufacture one to fill the field. If
the authors state no constraint, omit it; an empty list is the normal case, and rule 1c says what
to do with the two shapes that defects came in.

## What you are given

- `paper_text`, and `tables` — the paper's tables rebuilt from the PDF, with page and rows of cells.
- `compound_labels` — the labels under which this paper's compounds are held in our database.
  **Pairs must be named using these and nothing else.**
- `ambiguous_labels` — labels this paper uses for more than one compound.

**You will not see any structures.** We hold them, and the task is built so you do not need them;
seeing them measurably changes what people write. Where you must reason about a structure, the
experimental section names each compound in full IUPAC form.

**About the tables.** Much of the SAR, and often the design argument itself, lives there. The
reconstruction is imperfect — a row may be mis-split or carry fragments of a drawn structure, so
read it as evidence, not as gospel. And the numeric columns are **not** labelled for you,
deliberately: only you can tell which assay the paper argues about. If you read a value off a table,
name the table and column.

## What to produce

```json
{"paper": "doc_12345",
 "episodes": [
   {"episode_id": "doc_12345__ep0",

    "objective":  {"text": "Improve metabolic stability in human liver microsomes.",
                   "quote": "...verbatim from the paper..."},
    "hypothesis": {"text": "Prevent oxidative metabolism at the electron-rich ring.",
                   "quote": "...", "distinct_from_above": true},
    "strategy":   {"text": null, "quote": null},
    "constraints": [{"text": "retain cellular potency", "quote": "..."}],

    "intent_class": "author_stated_intent|author_interpretation|unclear",
    "basis": "experimental_structure|model|sar_only|unclear",

    "pair_changes": [
      {"before": "12", "after": "15",
       "change_quote": "replacement of the 4-methoxy of 12 ... with trifluoromethyl",
       "mechanism_quote": "consistent with the lipophilic shelf near Phe435",
       "pair_evidence": "prose_names_pair",
       "pair_source": "prose",
       "pair_basis": "explicit",
       "intent_pair_link": "explicit",
       "intent_pair_link_quote": "to address this liability we prepared 15",
       "before_inferred": false,
       "outcomes": [
         {"endpoint": "HLM t1/2", "value_before": "8", "value_after": "64", "units": "min",
          "observed_direction": "increase", "observed_direction_basis": "measured_values",
          "desired_direction": "increase",
          "objective_met": true, "objective_met_basis": "author_stated",
          "source": "table", "table_id": "Table 3", "column": "t1/2 (min)"}]}
    ]}
 ]}
```

Note what the example does: `objective` says *improve stability*; the trifluoromethyl that was
actually installed appears only in `change_quote`. `strategy` is null because the paper states none.

## The rules

### 1. State goals, never products

In `objective`, `hypothesis` and `strategy`, write what the authors were trying to achieve or
change. Do **not** name the group, ring, substituent or scaffold they installed — that belongs in
`change_quote`, and only there.

| not this | this |
|---|---|
| "Replace the methyl carbamate with a methyl glycinate" | "Extend the ester away from the ring nitrogen" |
| "Swap the phenyl for cyclohexyl to remove aromaticity" | "Remove side-chain aromaticity at that position" |
| "Expand the imidazole to a pyridine, giving a 2-methylquinoxaline" | "Enlarge the central ring to reach the back pocket" |

Fine: the **site** ("at the para position of the aniline"); a **property class** ("a less lipophilic
group"); the **objective** ("improve metabolic stability").

Not fine: a **specific group to install** — common or unusual, "morpholine" or "methyl glycinate".

A note on deletions. "Remove the terminal methyl" names no new group, but it can still fully
determine the product. Record it if that is what the paper says — do not distort the paper to dodge
this rule — but prefer the level of description the authors themselves used, and expect a later
validation pass to grade how tightly each level constrains the product. That pass sees the parent
structure; you do not, which is why it is not your judgement to make here.

### 1b. The reasoning must not hand over the product (parent-conditioned leakage)

Rule 1 is about the words; this is about what those words determine. We will give the model the
parent structure and your reasoning, and ask it to propose the product. If the reasoning *plus the
parent* already names the answer, the record teaches transcription rather than design.

Measured on v9.2: **14.6% of records were product-revealing** once the parent structure was in the
reader's hands (defensible band 2.4%-23.2%; the parent changed or sharpened 89% of judgements, in
both directions, so the label-only number was not merely conservative).

**What this rule asks of you, concretely:** do not write reasoning that **names the group installed
or pins the single position at which the only available change is determinate**. "Cap the aniline
nitrogen with a small acyl group" names the group. "Lengthen the chain" is open from a label but
determinate the moment the parent shows one chain.

**What this rule does NOT ask of you.** You cannot see the structure, so you cannot count how many
products your sentence admits, and you must not try. Four of the twelve revealing items in v9.2 leak
by **degree-of-freedom collapse** -- a homologous series in which only chain length varies, a
stereo-inversion set with one stereocentre -- where the parent itself leaves exactly one thing to
change and **no wording can fix it**. Those are removed by downstream filtering, not by you, and
distorting the paper to dodge them would cost us the record and the reason both.

So: write at the level of description the authors themselves used, keep the installed group in
`change_quote`, and leave the answer-space arithmetic to the pass that can see the molecule.

### 1c. A result is not a requirement, and a purpose clause is not a quote

Eight of twelve faithfulness defects in v9.2 sat in `constraints`, in exactly two shapes. Both are
easy to produce honestly and both are rejected:

**Shape (a) -- a measured RESULT re-presented as a design requirement.** The paper reports that
compound 21b *was* as active as its parent; the record says "PKC potency had to be held". The paper
concludes "indicating the need for an R1 substituent" from compound 5's data; the record says "keep
a substituent at R1". In both, a conclusion drawn *from* the data is written as a condition set
*before* it. That is the leading rule of this contract, applied to constraints: do not convert a
retrospective finding into an intention. If the requirement was never stated as one, there is no
constraint -- the observation belongs in `outcomes`.

**Shape (b) -- a verbatim fact with an invented purpose clause bolted on.** "The second ring was
held fixed" is in the paper; "**so that** the second ring's effect could be read on its own" is
your explanation of why. Record the part the authors stated and stop. If they gave the purpose,
quote it; if they did not, the purpose is not a finding of theirs.

Both shapes were recorded CLEANLY by other extractors on the same material, so this is a discipline
problem rather than a gap in the schema. The checker warns when a constraint's `text` carries a
purpose connective its `quote` does not, and when a requirement in `text` rests on a quote that
reports a result. Those warnings are the two shapes above, and they are usually right.

### 2. Every pair needs its own evidence

A pair's `change_quote` must name at least one of that pair's two compounds, or be a table row you
identify. Do not reuse one episode's quote across pairs it never mentions.

**Say which KIND of evidence your quote is.** Every pair carries `change_quote_kind`:

| `change_quote_kind` | what it means | how it is checked |
|---|---|---|
| `verbatim_prose` | `change_quote` is a sentence copied out of `paper_text` | found in `paper_text`, span by span, byte for byte (rule 5) |
| `table_transcription` | `change_quote` is a structured reading of a table row | the table evidence of rule 4b: page + table, both row identifiers, the column and its units, the reported numbers |

**There is no scientific reason to force a table into a prose quotation. A properly referenced table
transcription is legitimate evidence.** This field exists because rule 2 asks the quote to name a
compound while, in a great many papers, the only compound-naming sentence is a *results* sentence
that rule 9 keeps out of the reasoning -- a genuine rule-9-versus-rule-2 conflict found in 7 of 24
audited records, structural rather than careless. Declaring a transcription is the right answer
there, and it costs you nothing.

It is required for table-derived records (`pair_source: table`, `pair_evidence: table_row`, or
`change_quote_kind: table_transcription`) and optional elsewhere, where the quote is taken to be
prose and rule 5 applies as before. **The distinction is enforced, not merely declared**: a quote
declared `verbatim_prose` that is not in `paper_text` is an error whatever `pair_source` says. An
audit found constructed, non-verbatim `change_quote` in two papers and the reviewer's verdict was
that *"a paid extractor can fabricate here with no detection"*. A transcription is welcome; a
transcription presented as a quotation is indistinguishable from an invention.

| `pair_evidence` | when |
|---|---|
| `prose_names_pair` | the text names these compounds and the change between them |
| `table_row` | the pair and its change are clear from a table or scheme |
| `series_member` | the paper groups it under this decision without discussing it individually |

**Worked example -- the only describing sentence names a RANGE.** In

> "the ester intermediates 13-19 afforded the target acids 4-10"

no member is a standalone token, and four fully determined pairs were rejected in v9.2 for exactly
this. A range that provably contains your compound **is** the paper naming it. Quote the sentence,
keep `pair_evidence: prose_names_pair`, and declare the rest: which member maps to which rests on
order, so set `assignment_by_order: true` and count both sides under rule 8c. Where you can, add
the compound's own IUPAC name from the Experimental section as a second span joined by ` ... ` --
that is the corroboration rule 8c asks for, and it is the fix that was not obvious in v9.2. **Never
retype a range as a label**: `before: "13-19"` is rejected under rule 6.

**A sentence that carries a damaged value still describes a change.** `IC50 = 0.3e1.95` is the
**range 0.3-1.95** (rule 9c-ter: the en dash printed as the letter `e`), not a measurement -- but
the sentence around it is still ordinary prose and still legitimate pair evidence. Quote it, record
no single value, set `value_suspect: true`, and say so in the note. Do not discard a real pair
because its sentence contains a number you cannot use.

### 3. The link between the reasoning and the pair must itself be evidenced

**This is the field we most need you to get right.** Accurate quotes do not prove a relationship
*between* quotes: a goal in the introduction and a substitution in Table 3 may have nothing to do
with each other. For each pair, record how the paper ties it to *this* reasoning:

| `intent_pair_link` | when |
|---|---|
| `explicit` | the paper directly ties this pair to this reasoning |
| `paragraph_context` | same paragraph, the tie is implied but not stated |
| `series_context` | the pair is grouped in a series presented under this reasoning |
| `inferred` | you made the connection yourself |
| `unsupported` | the paper gives no basis for attaching this pair to this reasoning |

Give `intent_pair_link_quote` wherever words establish the tie. `inferred` and `unsupported` are
legitimate answers and we would much rather have them than a confident `explicit`.

### 4. List every pair the paper supports

There is no cap. If the authors genuinely explored twelve solutions to one design problem, that is
valuable evidence about how many different compounds can serve one goal — record all twelve, each
with its own evidence and its own link. What we do not want is one reason attached to compounds the
paper never ties to it; rule 3 is how you tell us which is which.

### 5. Quotes are quotes

Every `quote` field must appear in `paper_text`. If the useful words are split, join the two spans
with ` ... ` — both halves must be real. Do not paraphrase into a quote field; the `text` fields are
where your own words belong.

**Quote the packet's own characters. Never repair a quote.** Eight of one v9.2 extractor's eleven
errors were ASCII transliterations inside `quote` fields -- `micro` for µ, `beta` for β, `deg` for
°, `angstrom` for Å, `+/-` for ± -- each costing a round-trip. Transliterate in your own prose if
you like; inside a quote, copy what is printed.

**This holds when the packet's text is corrupted and you can see what it should say.** If the
sentence reads `IC50 = 0.3e1.95`, or `20 mM` where the micro sign was plainly dropped, or
`compounds 4aee`, then:

1. **Quote it verbatim, corruption included.** The quote must match the packet, because that is the
   only thing a checker -- or a later reader -- can verify it against.
2. **State the true reading separately**, in the pair's or episode's `note`, and set the flag the
   defect has (`unit_suspect`, `value_suspect`).

A silently corrected quote is indistinguishable from an invented one. We would rather hold a
verbatim corrupted quote plus your reading of it than a clean sentence no one can check.

### 6. Pairs use the labels you were given

`before` and `after` must each be a single entry from `compound_labels`. Never a range (`5a-5f`),
never a plural (`15 and 16`). If the compound is not in the list we do not hold it and the pair
cannot be used — note it in `no_change_reason`.

**A mixture is not a molecule, and regioisomer mixtures are the case that keeps arising.** Papers
assay inseparable regioisomers together and label them that way: `10+11`, `13+14`, `16+17`,
`21+22`, `31+32`, `34+35` in one organofluorine paper alone, which cost five further named
conversions there. Such a label cannot be either side of a pair, **even when it appears in
`compound_labels`** -- our holding one record for two compounds does not make them one compound, and
a measurement on a mixture cannot be attributed to either member. Do not split it, do not pick the
likely major isomer, and do not fall back to the mixture's partner. Record the episode and its
reasoning, and say in `no_change_reason` how many conversions were lost this way. This is a real
property of the chemistry, not a defect in the packet, and we want the loss visible and attributed.

### 7. Flag ambiguous labels

If a label appears in `ambiguous_labels`, add `"figure_scope": "Fig 11"` to that pair. Without a
scope the pair is dropped.

### 8. Say when you inferred something

Parent implied rather than named → `"before_inferred": true`. Compounds mapped to substituents by
listing order → `"assignment_by_order": true`. Both are legitimate; a silent guess is not.

`assignment_by_order` now carries obligations of its own: **rule 8c** requires the count of both
sides and the corroboration you used.

### 8c. "Respectively" lists: count both sides

Named by extractors as the single most dangerous construct in this corpus, and the commonest --
seven lists in one batch of five papers.

> "the ester intermediates 13-19 afforded the target acids 4-10"
> "at the 3, 4, or 5 positions ... quinazoline 7g, quinoxaline 7f, and 1,5-naphthyridine 7c"

You are being asked to map two ordered sets onto each other with nothing but order. **A list that
does not balance looks identical to one that does until you count.** Measured cases: nine compounds
named against ten substituents, four amino acids against three residues, a 46-48 list whose order
does not follow the compound numbers. In the nine-against-ten case the list only closed by R-group
if one compound was dropped -- which no reader notices without counting.

So, whenever the mapping rests on order, on every pair it produced:

```json
"assignment_by_order": true,
"order_counts": [9, 10],                      // left side : right side, as printed
"order_corroboration": "Experimental section IUPAC names for 7f and 7g confirm the ring order",
"ambiguous": true,                            // REQUIRED when the counts differ
"alternative": "If 7e rather than 7c is the naphthyridine, this pair is 12->7e."
```

- **`order_counts` is required** when `assignment_by_order` is true: the two counts **as the paper
  prints them**, left side first. Counting is the check; recording the count is how we know you did
  it.
- **If the counts differ, the mapping is not determined by order.** Set `ambiguous: true` with an
  `alternative`, and say in the note which member you dropped and on what grounds -- or do not
  record the pair. An unbalanced list silently closed by dropping a member is the worst outcome
  available here.
- **Name your corroboration** in `order_corroboration`: the Experimental section's IUPAC names, a
  ring name carried in the prose, a surviving substituent column, a scheme caption. Where extractors
  checked, they found both outcomes -- one checked five lists and all five held; another found a
  three-way conflict between the chemistry paragraph, the Experimental section and Table 1. If
  nothing was available to check against, say that; it is a finding, not a failure.

`assignment_by_order: true` on its own records the risk and demands no check, which is why v9.3
asks for the count and the corroboration as well. **In v9.3.1 `order_corroboration` is required, not
advised.** Four independent auditors found rule 8c unauditable because the count and the
corroboration had nowhere to be stored; a check nobody can audit is not a check. "There was nothing
to check it against" is a complete and acceptable answer, so this costs a correct record nothing.

#### Balanced counts are not safe either (v9.3.1)

Until now **imbalance was the only trigger** for `ambiguous: true`. The clearest ordered-mapping
failure in the whole run is a **balanced** list, with a matched balanced-and-correct control in the
same paper. doc_57816 episode 12: *"Amide, sulfonamide, alcohol, and ester derivatives in 67-70"* —
four descriptors, four compounds, `order_counts` [4, 4], perfectly balanced, and the order reading is
**wrong**; the paper refutes it two sentences later (*"The alcohol 67 and ester 68 ... sulfonamide 70
and to some degree amide 69"*). Episode 14 of the same paper is also balanced, also two-against-two,
and **correct** — and the only difference between them is that someone looked for corroboration. Six
independent cases in the run say the same thing: **balanced counts are necessary and nowhere near
sufficient, and corroboration is the only thing that ever caught the error.**

So, whenever `assignment_by_order` is true:

- **If the counts differ**, `ambiguous: true` with an `alternative`. (Unchanged.)
- **If the counts balance but no corroboration was found**, `ambiguous: true` with an `alternative`
  naming the other reading — ordinarily that the printed order is reversed, or whichever
  re-pairing the sentence equally permits. An uncorroborated by-order mapping is exactly a reading
  "a reasonable second reader could make differently", which is rule 4d's own definition of the flag.
- **If the counts balance and corroboration was found**, name it in `order_corroboration` and set no
  flag. This is the only path that ends in an unflagged by-order pair, and it is the one we want.

**`ambiguous: true` is not a penalty and it is not a rejection.** A flagged row is usable; rule 4d
says so and nothing here changes it. Do **not** go looking for something to write in
`order_corroboration` in order to avoid the flag — inventing corroboration is a rule 5 violation and
a far worse outcome than a flagged pair, because it removes the one signal that has ever caught this
error. "Nothing was available to check it against" plus `ambiguous: true` is a complete, correct and
fully acceptable record.

**What counts as corroboration found, exactly — and partial corroboration counts.** The trigger is
*not* "the corroboration text mentions something it could not check". An extractor who writes
*"Table 1 gives 17c and 15c the same P20 group, so the third member maps to the third member; the P20
groups of 2 and 3 are not given anywhere in the text or tables, so the first two elements could not
be checked"* has **corroborated this pair** and has also told us precisely what remains open. That is
the best record in this class, not a failure of it.

- **Corroboration is established** when `order_corroboration` names a source that was checked — a
  table and column, the Experimental IUPAC names, a scheme caption, a ring name carried in the prose,
  a formula or m/z — *for the member this pair concerns*. It stays established when the same field
  also records what could **not** be checked.
- **Corroboration is not established** when the field is absent or empty, or when it says that
  nothing was available for this pair.

**Recording what you could not check must never count against you.** A rule that treats candour as
absence teaches extractors to delete the caveat, which is the same self-poisoning shape as inventing
corroboration and costs us the more useful half of the record. Measured on the 120-submission v9.3
run: of **472** pairs with `assignment_by_order: true`, **437 balance**, **0** have an absent or empty
`order_corroboration` — the v9.3 "required, not advised" change already landed in full — only **4**
state that nothing was available, and **24** name a source *and* record a gap. Those 24 are the
candid records, and they are not the target.

**Severity follows the general principle: a structural violation errors, a judgement over prose
warns.** `assignment_by_order: true` with `order_corroboration` absent or empty is structural and is
an **error** (population: zero, so it costs a correct record nothing). Whether a corroboration
sentence amounts to "nothing was available *for this pair*" is a reading of free text that no
checker can settle — doc_53924's example above is exactly the case a pattern match gets wrong — so a
missing `ambiguous: true` on a balanced, apparently-uncorroborated list is a **warning**. It is owed,
it is reported, and it does not bounce the submission.

#### Worked example — the ordered reading gets 5 of 11 assignments WRONG (doc_17443/e3/p4)

> "In both compounds **7** and **28**, we replaced the Aib residue with **A** (34, 35), **B** (36,
> 37), **C** (38) ..."

Read in order, this maps the first-named group to the first-named compound and so on down the list.
An auditor checked all eleven assignments against the Experimental section and the drawn structures
and **five are wrong**: 39 is the acetyl and 40 the formyl, so the isovaleryl pair is **reversed**;
41 descends from **28**, not from 7; and *"(compounds 42, 43)"* is two HPLC-separated isomers of
**one** compound, both descending from 7, not a two-parent pair at all.

**Count first: this list does not balance — `order_counts` is [2, 11].** Two parents on the left,
eleven compound numbers on the right. What *looks* tidy is the parentheses: a run of two-number
groups invites you to read two compounds per modification, one from each parent, straight down the
list. Counting the two sides is what tells you the parenthetical pairs cannot line up with the two
parents — (38) and (41) are singles and (42, 43) is one compound twice — and checking the
Experimental names is what tells you which way round the real pairs go. Both steps are needed; the
count alone says only that order is not the mechanism. **This is the example to work through before
you record your first `respectively` list.**

#### The paper's printed order is sometimes wrong, and you may say so

Rule 8c was vindicated seven times in one audit, and twice the paper itself was at fault: in
doc_129713 the printed order was refuted by the structures, and the extractor who rejected it and
mapped by fluorine count was proved right by Table 1's drawn R groups and the Experimental names;
doc_13344's clause has inverted adjectives and was caught the same way. In doc_76255/e3/p7 an
extractor declared a reversal and an auditor's verdict was *"if a checker flags it, the checker is
wrong."*

So a reversal is a legitimate record, and it has its own field:

```json
"assignment_by_order": true,
"order_reversed": true,
"order_corroboration": "Table 1's drawn R groups and the Experimental names for 39 and 40 give the
                        opposite order to the sentence; mapped by fluorine count."
```

`order_reversed: true` requires `order_corroboration`. Rejecting a printed order is legitimate and
has been right before; rejecting it with no stated grounds is not.

### 9. Outcomes: separate what was measured from what it means

Per pair, in `outcomes`. An **increase is an observation; an improvement is an interpretation** —
keep them apart:

- `observed_direction`: `increase` | `decrease` | `unchanged` | `not_determined` — what the
  **numbers** did. `not_determined` is new in v9.3.1 and it is not a failure: it says the evidence
  for a sign is not in the record. See 9c-quater.
- `observed_direction_basis`: `measured_values` | `author_qualitative` | `fold_change` — **required whenever the
  sign does not already follow from two recorded values.** When `value_before` and `value_after` are
  both present and decide the sign between them, the basis is `measured_values` by construction and
  you may omit it; the checker reads it off the values. Omit it for `not_determined` too. It is
  required, and checked, exactly where it carries information: when the values are absent, censored
  so that they decide nothing, or not on the same scale. Setting it to `author_qualitative` on a row
  whose values *do* decide the sign is an error — an author's wording does not override a
  measurement.
  `fold_change` is for a row whose evidence is a **relative** measurement the paper printed — a
  table with only a fold or relative-potency column — and it requires the `fold_change` field. Use
  it instead of `author_qualitative` there: a fold change is a *measurement*, and filing it as the
  author's wording misdescribes the evidence to every consumer downstream. (New in v9.3.1; see
  9c-decies.)
- `direction_quote`: the author's comparative sentence, verbatim. **Required when
  `observed_direction_basis` is `author_qualitative`.**
- `desired_direction`: what the objective wanted.
- `objective_met`: `true` | `false` | `null`. **`null` is common and correct** — a property can
  improve without reaching the intended threshold, and a compound can succeed on one endpoint while
  failing another.
- `objective_met_basis`: `author_stated` | `annotator_judgement`.

Record the values as the paper gives them (`value_before`, `value_after`) and name the
`table_id` and `column`. Do not compute ratios or fold-changes; we do that downstream.

Units have their own three fields, and the split matters (9c-bis):

- `units`: the **corrected, machine-readable** unit the two values are on. One unit, no sentence.
- `units_verbatim`: exactly what the packet printed, when that differs from `units`.
- `unit_suspect`: `true` whenever `units` and `units_verbatim` differ.
- `value_before_normalised` / `value_after_normalised`: numbers, in `units`, when the two values
  as printed are not on the same scale.

**Why the numerical fields were rebuilt in v9.3.1.** The blinded 200-pair audit put the numerical
axis at the bottom: direction 15 wrong of 190 checkable (92.1% raw / 89.0% population-weighted),
units 8 of 149 (94.6% / 92.2%), values 1 of 148 (99.3% / 98.9%). Values are near-perfect **when
present**. Every fault below is a place where the contract did not say what a field MEANT, so ten
careful readers filled the hole ten ways. None of it is about reading numbers better.

**Failed attempts are valuable data, provided we know they failed.** A pair whose outcome went the
wrong way is worth recording, not dropping.

Keep outcome language out of `change_quote` and `mechanism_quote` — no "-fold", no "improved", no
IC50 figures. At the moment of designing, the result was not known.

### 9b. Classify the decision and the relationship

Four independent axes. A pair can be an isolation product *and* support a real mechanistic probe, so
these do not collapse into one another.

```json
"decision_type":   "property_optimization | mechanistic_probe | exploratory_sar |
                    synthetic_feasibility | other | unclear",
"relationship_type":"design_analogue | sar_comparison | synthetic_relationship |
                    isolation_or_resolution | representation_variant | unclear",
"hypothesis_role": "design_motivation | prior_knowledge_applied | post_hoc_explanation |
                    background_only | unclear",
"parent_basis":    "explicit_reference | stated_series_parent | sar_comparator |
                    structural_inference | unknown",
"direction_basis": "explicit_design_progression | contextual_progression |
                    undirected_comparison | unknown"
```

**These five values are now validated.** They were documented but never checked in v9.2, and one
extractor wrote `parent_basis: "explicit_comparator"` -- a blend of `explicit_reference` and
`sar_comparator` that is in neither vocabulary -- on 14 pairs, silently. The fields stay optional; a
value outside the list is an error. Appendix A holds every enumerated field in one place.

**`hypothesis_role` needs its own quote, and the field is `hypothesis_role_quote`** — on the pair,
or once on the episode when one passage puts the hypothesis in that role for all of them. Until
v9.3.1 this rule named no field at all: `hypothesis_role_quote` appeared nowhere in the contract
while the exporter had held the column all along, an auditor found it empty in 24 of 24 records
while `hypothesis_role` was non-`unclear` in 16 of 24, and two extractors independently reported
*inventing* the field name to satisfy the rule. It was the only requirement in this contract with a
0% satisfaction rate, for the simple reason that there was nothing to put the quote in.

`prior_knowledge_applied` is a legitimate design motivation — a hypothesis taken from earlier
literature still motivated this decision; its novelty and its role are separate questions.

**`parent_basis` and `direction_basis` have a hard prohibition.** Compound numbering, table order and
structural similarity are **never** evidence of design direction. If that is all you have, the answer
is `unknown`. Distinguish the **design parent** — the molecule whose properties motivated the work —
from the **synthetic precursor**, which is merely what it was made from.

### 9c. `observed_direction` is the direction of the NUMBER

Anchor `observed_direction` to the numerical value of the endpoint you name. Keep the biological
reading in `desired_direction`, which you take from the authors' stated goal — **never** from the
endpoint itself. Raising an IC50 against an off-target is a success, and only the stated goal says so.

| endpoint | before | after | `observed_direction` | `desired_direction` | `objective_met` |
|---|---|---|---|---|---|
| IC50 | 100 nM | 20 nM | `decrease` | `decrease` | yes |
| pIC50 | 6 | 7 | `increase` | `increase` | yes |
| solubility | 10 uM | 50 uM | `increase` | `increase` | yes |
| clearance | 30 | 60 | `increase` | `decrease` | no |
| microsomal half-life | 10 min | 40 min | `increase` | `increase` | yes |

`objective_met` assumes the goal is directional improvement with no extra threshold; leave it `null`
when the authors set a threshold you cannot check.

When the paper reports only a fold-change ("300-fold more potent"), record it verbatim in
`fold_change` with its reference compound and direction, leave `value_before`/`value_after` `null`,
and do not reconstruct absolute values.

**Name the measured quantity in `endpoint`, not the quality.** This is the half of 9c that v9.3 left
unsaid, and it is where the rule was most often lost. `hERG channel inhibition`, `Colo205 cellular
activity`, `PARP-1 enzyme potency` and `rat oral bioavailability` all name a QUALITY. A direction
recorded against a quality is ambiguous — the potency and the number move opposite ways whenever
the number is an IC50 — and the ambiguity is invisible in the stored row. doc_57816/e15/p0 stores
`endpoint: "hERG channel inhibition"`, `value_after: 63`, `units: uM`, `observed_direction:
decrease`: an IC50 rising from ~2 to 63 uM is an **increase**, and the record contradicts itself as
stored. doc_122084/e3/p3 does it with "Colo205 cellular activity"; doc_45103/e1/p0's own note says
"Direction is the direction of POTENCY". Write `hERG IC50`, `Colo205 GI50`, `PARP-1 Ki`,
`rat oral bioavailability %F` — then no direction can be written wrongly. 217 of the v9.3 run's
5,081 outcomes name no measured quantity at all; **a checker error.** An endpoint that is genuinely
categorical says so in its own name (`semi-quantitative rating`, `% inhibition`, `Emax`, a score),
and those are exempt.

### 9c-quater. When the numbers cannot decide: tolerance, hedges and `not_determined`

Three holes in v9.3's `observed_direction`, all found independently by several auditors.

**1. `unchanged` now has a stated tolerance.** doc_13344/e0/p4 calls 140.0 → 125.2 "unchanged"
(1.12x) and 122.3 → 99.4 "decrease" (1.23x) **in the same record**, both with overlapping fiducial
limits; a08 found the same instability at −15% vs −19%. Any cut is arbitrary, but an unstated one is
arbitrary *and* invisible.

- On a **ratio** scale (concentrations, times, rates, clearances, solubilities, percentages):
  `unchanged` is permitted when the larger value is at most **1.20x** the smaller.
- On a **log** scale (pIC50, pEC50, pKi, pKa, logP, logD, LE, LLE, anything in "log units"):
  at most **0.10 log units**, which is the same physical band. A ratio test on a p-metric is not
  conservative, it is wrong: AChE pKinc 5.39 → 4.68 is a 1.15x *ratio* and a 5.1-fold loss.
- **Stated error bars override the ratio.** If both values carry an uncertainty (`±`, a fiducial
  range, a footnote standard deviation) and the intervals overlap, `unchanged` is correct at any
  separation — and **the bars go in the note**. doc_124288/e3/p1's INMAC row (6.6 → 6.4, footnote
  "standard deviations are ≤ 0.4") is the case the auditors called correct, and it is the contrast
  that makes the two unchanged-should-be-increase faults faults.
- Outside the tolerance with no overlapping bars, `unchanged` is an **error**. Record the sign.
- Inside the tolerance either answer is acceptable: a 1.05x rise *is* a rise under 9c, and this rule
  bounds only the opposite claim.

**2. A direction may not rest on a prose hedge.** This is the audit's largest single direction-fault
group — 15 records over 12 papers (a06), all of the same shape: the authors wrote "retaining good
activity" or "no significant increase" or "no further benefit", the extractor wrote `unchanged`, and
the paper's own numbers show a change. doc_129493/e3/p4 and /p5 sit on 45 → 92 nM; doc_97455/e3/p0
on 6.1 → 8.6 uM; doc_72701/e2/p9 on 38.90 → 16.64 nM.

The binding distinction: **a numerical increase from 45 to 73 nM is an increase in the measured
endpoint; "no further benefit" is a qualitative interpretation of that outcome.** Both are
recordable. Only the first belongs in `observed_direction`.

| the sentence you have | where it goes |
|---|---|
| "no further benefit", "no significant increase", "retaining good activity", "without loss of", "did not improve", "was detrimental to", "above our targeted level" | `objective_met` (+ `objective_met_basis: author_stated`) and the note. **Never** `observed_direction`. |
| "in the same range as 7", "equipotent with 7", "comparable IC50 to 7", "2-fold less potent than 7", "lower than 7" | `observed_direction` with `observed_direction_basis: author_qualitative` and the sentence in `direction_quote` |
| two numbers | `observed_direction` with `observed_direction_basis: measured_values` |
| only a fold / relative-potency column | `observed_direction` with `observed_direction_basis: fold_change` and the figure in `fold_change` (9c-decies) |

**The quote must point the same way as the sign (v9.3.1).** `author_qualitative` used to check only
that the quote *was* a comparison, never *which way* it pointed, so on `endpoint='hERG IC50'` with
`direction_quote='compound 7 was 10-fold less potent than 6'`, all three of `increase`, `decrease`
and `unchanged` passed clean — the audit's largest adjudicated fault group (a06, 15 records over 12
papers: a sign inferred from prose) walking straight through the path built to preserve it.

> **Read this twice, because getting it backwards inverts every potency record in the corpus.**
> `observed_direction` is the direction of the **NUMBER**. On an IC50, EC50, Ki, Kd, MIC or
> clearance — where a *smaller* number is the better result — **"10-fold less potent" means the
> number went UP**, so `observed_direction: increase`. On a pIC50, pKi, solubility, half-life, AUC
> or %F, the quality and the number move together. The checker holds that polarity table
> explicitly; it is a scientific artifact, not a word list, and it is the only place in this
> contract where the quality and the number are related at all. `desired_direction` is still a
> separate field and no rule joins the two.

Only a **contradiction** is reported — the quote plainly states one direction and the record asserts
the other — and it is reported as a **warning**, not an error. Your submission is **not rejected**
for it. The warning asks you to look again at that one outcome: either the sign is wrong, or the
quote does not say what the check read, in which case leave the record as it is and move on. This is
deliberately not a hard error, because it rests on reading an English clause, and no submission
should bounce on a machine's reading of prose. A quote whose direction cannot be read is never
flagged at all, and that is most of them:
equivalence statements ("in the same range as 7", "equipotent with 7", "retains the potency of 6")
are comparatives with **no** polarity, a negated comparative is dropped rather than inverted ("did
not have better potency than" does not mean "worse"), a sentence carrying two opposite polarity words
is unreadable, and an endpoint or property outside the table resolves to nothing. `unchanged` against
a stated fold-change is **not** flagged either. On the 24 author quotes in the v9.3 run that classify
comparative, the polarity agrees with the extractor's recorded direction on all 12 where it resolves
and declines on the other 12; it contradicts none.

**3. `not_determined` exists so missing evidence is distinguishable from qualitative evidence.**
Use it when the numbers did not survive the packet AND the authors state no comparison of this
endpoint. It is the honest value for doc_121876/e2/p0, whose Table 1 arrived as an image.

`not_determined` is **not** a quality judgement, it is **not** a reason to drop the pair, and it is
**not** the easy way out: if the authors compared the endpoint in words, quote them and use
`author_qualitative`, which is fully usable downstream. Equally, `not_determined` may not hide
numbers that *are* in the record — a decidable pair of values makes it an error.

Of the v9.3 run's 391 `unchanged` outcomes, 193 carry both value strings (102 of them commensurable,
uncensored and decidable), 39 more carry an explicit comparative statement, and 250 carry neither.
The third group is what changes value, and it changes to `not_determined` — **nothing is deleted.**

### 9c-quinquies. Both values censored at the same bound

doc_76467/e1/p32 records `>20 → >20 uM` as `unchanged`. Neither compound reached the assay's range,
so `increase`, `decrease` and `unchanged` are **all three false** — nothing about the change was
measured. Record `not_determined`, keep both printed bounds in `value_before`/`value_after`, and say
in the note that neither compound was active. 49 outcomes in the v9.3 run are in this shape and all
49 say `unchanged`.

A bound on **one** side is different. It decides the direction when it points away from the other
value (`44 ± 8 → >5000` is an increase) and decides nothing when it points at it (`1 → <1`,
`100 → >100`, `6.2 → "6 or above"` are the same measurement re-reported at the limit). Write the
bound as printed, including when the paper writes it in words.

### 9c-sexies. One endpoint per outcome row

doc_45103/e1/p0 records `decrease` for a pair whose enzyme Ki **rose** (0.013 → 0.042 uM) while the
cellular column **fell** (0.12 → 0.018). Two real, opposite-signed observations, one sign.

`outcomes` is a list for exactly this reason, and the shape already works: 353 of the v9.3 run's
3,021 pairs (11.7%) carry outcomes that disagree in sign. So give each assay its own row. An
endpoint string that names two assays — `MDCK permeability / rat oral bioavailability`,
`CCR5 binding and HIV-1 antiviral activity` — is a collapsed pair of rows and the checker says so.
A selectivity **ratio** (`MMP-1 IC50 / MMP-3 IC50`) is one quantity, not two, and is exempt.

### 3b. Each statement must stand on its own

Every reasoning statement must be independently interpretable given the starting molecule and the
context supplied with it. Avoid references to previous modifications, compound numbers or
substitution patterns unless you also state the scientific rationale behind them.

"Carry over the substitution that worked in the earlier series" and "combine the two patterns that
each helped" name no chemistry, so they look open — but a reader holding that earlier series is
transcribing an answer, not designing. Either say *why* that substitution helped, in chemical terms
that stand alone, or leave the level `null`.

### 4b. Pairs you read from a table

Most SAR lives in tables, and a table row is legitimate evidence. Say so explicitly:

```json
"pair_source": "prose | table",
"table_ref":   "Table 3, rows for 12d and 18b"      // required when pair_source is table
```

When `pair_source` is `table`, `change_quote` is not checked word-for-word against the running
text — a table row is not a sentence. In exchange, `table_ref` must name the table and the rows,
and both compound labels must appear somewhere in the paper. Do not use `table` to avoid quoting
prose that exists: if a sentence names the pair, quote the sentence and mark `prose`.

**A table-derived record must let someone else reconstruct the comparison without you.** When
`change_quote_kind` is `table_transcription`, give all of this:

```json
"change_quote_kind": "table_transcription",
"table_ref":   "p. 4512, Table 3",            // publication PAGE and table identifier
"row_before":  "entry 4 (R = H)",             // the PARENT's row, as the table prints it
"row_after":   "entry 9 (R = 4-CF3)",         // the PRODUCT's row, as the table prints it
"column":      "CDK2 IC50",                   // the column you read
"units":       "nM",                          // its units, as the header gives them
"reported_before": "120",                     // the numbers AS PRINTED, not converted
"reported_after":  "8"
```

- **The page as well as the table.** A table number alone does not locate a table in a journal; use
  `p. S7` for supporting information.
- **Row identifiers are not compound labels.** A row identifier is what the table prints in its stub
  or entry column — an entry number, a row stub, an R-group code. Give both; a transcription that
  names only one side is not a comparison.
- **The column and its units.** Give the units even where the header has lost them, or say in the
  note that the header carries none (rule 9c-bis).
- **The numbers as the table prints them.** `reported_before` / `reported_after` on the pair, or
  `value_before` / `value_after` / `fold_change` on an outcome. Do not convert, do not compute. A
  transcription with no numbers cannot be checked against the table it claims to come from.
- **`units` and the reported numbers may instead live on every outcome** where you already record
  them there; the checker accepts either place and asks only that they exist.

**A label that no sentence can contain.** Some packets fuse a table's row stub with its column
header or section heading into one `compound_labels` entry -- `Putrescine alpha-CH2F` (a
"Putrescine Analogues" heading plus an `a-CH2F` row stub), `Phe-Leu-Phe-NHOH` (a sequence from the
table body plus a C-terminus from the column header). **No string in those papers is the label**, so
`prose_names_pair` is unreachable for every pair on them and no better `table_ref` fixes it. Record
those as `pair_source: "prose"` with `pair_evidence: "table_row"`, keep `table_ref` so the row stays
traceable, and say in the pair note which part of the label came from where. Two extractors reached
exactly this answer independently on the same packet; it is the right one.

**If the table you need is missing from the packet** (some arrive as images, or survive only as a
caption), say so in the episode's note and record what the prose supports. Do not reconstruct a
table row from a figure.

### 4c. Notes

Every episode and every pair may carry a free-text `note`, and the submission may carry a top-level
`paper_note`. Use them for anything the schema has no field for: a table that arrived as an image, a
label the paper prints differently from `compound_labels`, a unit you could not trust, a compound
the paper numbers twice, an inference you made and want visible. The checker ignores them; a human
reads them. **A note is not a substitute for leaving a level `null`** — if the evidence is not
there, the level is `null` and the note says why.

### 8b. A stated target is not an outcome

Rule 8 keeps *results* out of the objective, hypothesis and strategy. It does **not** forbid a
numeric **target** the authors set before they started: "single-digit nanomolar potency and
>500-fold selectivity over Nav1.5" is the goal, and stripping the numbers under-specifies it. Keep
a pre-specified threshold; never write in what the compounds turned out to do.

If the authors state a target, you may also set `objective_met` against it, with
`objective_met_basis: author_stated`.

### 9c-bis. When the units cannot be trusted

Some papers reach you from a PDF that dropped the micro sign, so every **uM** reads as **mM** — a
thousand-fold error in the value, though the *direction* and any fold-change survive it untouched.

**v9.3.1 CHANGES THE SHAPE OF THIS RULE, because the old shape did not work.** v9.3 asked for the
damaged unit verbatim plus an explanation in prose. Extractors did exactly that, and did it well: in
both confirmed 1,000x cases (doc_98319, doc_73823) the note diagnoses the defect correctly and names
the true reading. The machine-readable `units` field still said `mM` where the PDF meant uM. Of 556
`unit_suspect` outcomes in the v9.3 run, **387 put a sentence in `units`** ("10-8 mol as printed; see
the note"), 94 put the damaged unit itself ("mM", "Mg/mL", a bare "µ"), and **zero** carry a
corrected machine-readable unit. A consumer parses `units`; it does not read notes.

So the correction goes in the field, and the flag goes beside it:

- **`units`** holds the **corrected** unit — the reading you believe is true. One unit. No sentence,
  no "as printed", no "see the note", no two units joined by "for".
- **`units_verbatim`** holds exactly what the packet printed.
- **`unit_suspect: true`** whenever the two differ. A corrected unit **must** carry the flag, or the
  uncertainty stops propagating to the export and the scorer, which both read it per outcome.
- The note still explains **why** — what the packet printed, what evidence settles the true reading
  (a footnote, an absent micro sign anywhere in the document, a value that is not physically
  credible). That part of v9.3 was working and is unchanged.
- `value_before` / `value_after` stay **exactly as printed**. Nothing is silently converted.

The same applies when the unit is **truncated or missing entirely** — a bare `u`, a bare `µ`, a
`Mg/mL` that means `µg/mL`, or a column header that has lost its unit. Correct it in `units`, print
it in `units_verbatim`, flag it, explain it.

**When the two values are not on the same scale, normalise beside the verbatim values.**
doc_126343/e1/p8 keeps `0.892 ± 0.051 μM` and `864.1 nM`, each with its own printed unit, and leaves
`units` empty. As transcription that is *correct*; as a machine record it is a 1,000x error waiting
for the first consumer who reads two values against one empty unit. doc_52902/e2/p0 is the same
defect with the units only in prose (0.083 μM → 12 nM, `units` empty), and doc_76255 and doc_98458
write both units into the `units` field itself ("nM for an IC50, % for a displacement"). In all of
these: keep `value_before`/`value_after` verbatim, put **one** unit in `units`, and give
`value_before_normalised` and `value_after_normalised` as numbers in that unit.

**One annotated cell is the same defect as two, and it used to be the dangerous one (v9.3.1).**
The rule above asked for both value cells to carry their own printed unit before it would fire. With
only **one** annotated it fired on nothing, and the direction check then compared two numbers that
were a thousand-fold apart:

| what the record says | the science | what the checker used to say |
|---|---|---|
| `value_before='0.892 μM'`, `value_after='864.1'`, `units='nM'`, `decrease` | 892 nM → 864 nM, a **correct** decrease | `direction_contradicts_values` — a hard error on a correct record |
| `value_before='0.892'`, `value_after='864.1 nM'`, `units='μM'`, `increase` | the same numbers called an increase — **a 1000x inversion** | nothing. It passed clean |

So the most dangerous defect class in the dataset failed in both directions at once, in the one rule
written to catch it, and the dangerous direction was the silent one.

**From v9.3.1: when exactly one cell carries an inline unit and `units` names a different one, the
two cells are on different scales as recorded and the direction is not judged at all.** Which cell
`units` governs is not recoverable from the record — it may be the unannotated cell, or it may be
your correction of the annotated one — so the checker refuses the comparison rather than picking a
scale, and `mixed_units_not_normalised` asks for the reconciliation. **It does not convert for you.**
Guessing the scale here would be the same 1000x fault, committed by the checker instead of the
extractor. The real instance in the v9.3 run is doc_64899/e1/p0, `'>1 mM' → '34.2'` under
`units='μM'`: a genuine ~30-fold decrease the layer declined to read.

The response is the same as for every other shape in this rule, and it deletes nothing: keep both
cells **verbatim**, put **one** unit in `units`, and add `value_before_normalised` /
`value_after_normalised` as numbers in it. With those present the record is clean — and if the sign
disagrees with them, `normalised_values_contradict_direction` catches it, so the inversion above has
no state in which it passes. A `units` field that merely *qualifies* the same unit is not a conflict:
`'51%'` under `units='% degradation'` agrees, because `% degradation` names `%`.

A value recorded with **no** `units` at all is always owed an explanation; 280 outcomes in the v9.3
run are in that state.

`observed_direction` and `fold_change` stay usable through all of this, and they are what the
training signal rests on — but note that a unit defect surfaces *through* the sign more often than
through the unit: doc_52902's 1,000x error is visible only because the record says `decrease` while
the bare numbers rise 0.083 → 12.

### 9c-decies. How a number is printed (v9.3.1, 2026-12-20)

**Write the value exactly as the packet prints it.** Rule 5 says so for quotes and it holds here:
`value_before` and `value_after` are never rewritten, converted or tidied. The checker folds a
small, closed set of typographic glyphs **in its own copy** before reading the number, and this
section says which, because four of them used to make a cell parse as something else entirely —
always in the direction that **rejects the correct record and accepts its reversal.**

| printed | read as | why it matters |
|---|---|---|
| `1.2 × 10−6`, `1.2 × 10⁻⁶` | `1.2e-6` | these used to read as the **mantissa** `1.2`, so a Caco-2 Papp falling 1.2e-6 → 3.4e-7 looked like a *rise*: the correct `decrease` hard-errored and `increase` passed clean. The 9c-ter fix covered the `e-` spelling only |
| `−0.5` (U+2212) | `-0.5` | a real minus sign made the cell unreadable, so **logP, logD, ΔTm, ΔG, ΔΔG** — every legitimately negative endpoint — raised `measured_basis_without_numbers` on a measurement that is present |
| `5/5 (100%)`, `5/5 mice`, `5 of 5` | the proportion `1.0`, a count of 5 out of 5 | the 9c-septies count rule was anchored to a cell that is *entirely* `n/m`, so one printed annotation sent it back to the scalar reading — 5 against 4, a 1.25× change — and a correct `unchanged` hard-errored |
| `3.5(2.7) (N=28)` | `3.5`, tolerance suspended | the same over-tight anchor on 9c-septies' *other* rule, on the very record it was written for |

The glyph fold is **field-typed and deliberately narrow**: U+2212, the superscript minus and the
superscript digits, in the two value fields only. It is never applied to `units`, because a real
compound unit depends on those superscripts — `× 10−6 cm s−¹` is unit-shaped and must stay that way.

**What is still NOT read, so you can avoid it:** a **thousands separator** (`1,250` reads as `1`) —
write `1250`, because a comma is a decimal point in half of Europe and the checker will not guess;
and a `±` cell with a **trailing exponent** (`5.82 ± 0.26 × 10−6` reads as `5.82`) — if the exponent
belongs to both cells it is a header unit, so put it in `units` and leave the mantissas in the
value fields.

### 9c-undecies. A fold change is a measurement (v9.3.1, 2026-12-20)

Some tables print **only** a relative column — "300-fold more potent than 76", a relative-potency
ratio, a fold shift — and no absolute values at all. That is a measured comparison and it has its
own basis: `observed_direction_basis: fold_change`, with the figure in `fold_change` (and its
comparator in `fold_change_reference`).

Before this existed, such a row got `measured_basis_without_numbers` on `measured_values`, and the
one response that cleared it was `author_qualitative` + a `direction_quote` — which files a number
the paper **printed** in the same class as a sentence somebody **wrote about it**. That corrupts the
provenance of the evidence, not merely the severity, and a consumer downstream can no longer tell a
measurement from an interpretation.

`measured_values` still means *the absolute values in this record decide the sign*, and it still
errors on a fold-change-only row — that distinction is what the export and the scorer read. And
`fold_change`, like `author_qualitative`, is refused when the absolute values **are** present and
decide the direction: a relative column does not override a measurement.

### 9c-ter. Ranges printed as "e"

In some packets the en dash did not survive the PDF conversion and prints as the letter **e**. So
`IC50 = 4.6e9.7` is the **range 4.6-9.7**, not a number, and `121e123` is the compound range
121-123. The same conversion also drops the micro sign, so a packet showing one defect usually
shows the other.

If a value in your packet looks like `<number>e<number>`, treat it as a range: record no single
value, set `value_suspect: true`, and say so in the note. Never record the digits on either side of
the `e` as a measurement, and never read `121e123` as the label `121e`.

**One exception, and the sign of the exponent is what separates them (v9.3.1).** `4.1e-4` and
`6.2e+6` carry an explicit `+` or `-` and are ordinary scientific notation; `4.6e9.7` and `121e123`
do not, and are damaged ranges. Record a signed-exponent value as the number it is — doc_9720 stores
six outcomes as `4.1e-4 → 6.2e-6` with units M, and reading those as `4.1` and `6.2` inverts every
one of their directions.

### 9c-octies. Ligatures and the words we match on (v9.3.1)

This one is ours, not yours — but it is recorded here because it changes what the checker does with
your prose, and because it is the reason to quote the author's sentence rather than paraphrase it.

PDF extraction leaves typographic ligatures in the text: `aﬃnity`, `signiﬁcant`, `ﬂuorescence` are
single characters, not the letter pairs they look like. **52 notes in the validation run carry
one.** Every rule in the checker is written in plain letters, so an unfolded ligature makes a
sentence invisible to it — in both directions. Three real outcomes were affected:

- *"led to a substantial decrease in aﬃnity"* and *"a slight decrease in aﬃnity"* read as no
  evidence at all, which would have raised a hard error on two correct records.
- *"provided no signiﬁcant increase in binding to STAT6"* read as a plain statement rather than a
  goal interpretation — so a hedge recorded as a direction, the exact fault rule 9c-quater exists
  to catch, was **passing** because of a spelling accident.

The checker now folds prose before matching, so you do not need to repair ligatures by hand. **Quote
the sentence as it appears in your packet.** Do not retype it, and do not "clean it up": a verbatim
quote with a ligature in it is now handled correctly, and a paraphrase loses the author's own words,
which rule 5 and 9c-quater both depend on.

The same fold repairs subscripted endpoint names, so `IC₅₀` and `Kᵢ` are read as `IC50` and `Ki`.
It is deliberately **not** applied to `units` or to the value fields, because it would rewrite the
superscripts a real compound unit depends on (`× 10⁻⁶ cm s⁻¹`).

### 9c-nonies. Every text field holds text (v9.3.1)

`endpoint`, `units`, `units_verbatim`, `direction_quote`, `quote` and `note` are **strings or
null** — never an object, a list or a number. This is not pedantry: the v9.3 run already carries
**46 outcomes whose `fold_change` is a JSON object**, and the checker used to raise a Python
traceback rather than a finding when a structured value reached a field it reads as text. A
traceback is worse than a missed rule, because the submission stops being checked at all and you get
no line to fix. A non-string in any of those fields is now reported as
`outcome_field_not_a_string`, by name, and the rest of the outcome is still checked. If you have
structure to record, flatten it to a sentence or put it in a field that holds one.

### 9c-septies. Two notations that are not scalars (v9.3.1)

Both were found by sweeping the corpus for a shape after a single record was caught, and both were
taking a HARD ERROR on a record that was right.

**A count out of a total — `5/5`, `0/5`, `3/5`.** Record it as printed. It is a **proportion**, not
a quotient: `5/5` and `4/4` are the same result (every animal cured), and `1/5 → 3/5` is a real
rise. doc_14594 records long-term cures as `5/5 → 4/4` tumour-free mice and calls the outcome
`unchanged`, which is correct; read as the scalars 5 and 4 it looks like a 1.25x fall. **Thirty such
cells exist across the run.** Because a bounded count of animals has no meaningful ratio band and
these cells carry no error bars, the "unchanged" tolerance in 9c-quater does **not** apply to them —
but a count that contradicts a recorded sign is still an error, so `5/5 → 1/5` recorded as an
`increase` is still wrong.

If the numerator exceeds the total, it is **not** a count: `9/4` under units "nM, total/free" is
ambiguous between a fold-ratio and two measurements printed together. Do not resolve it. Record it
verbatim, set `value_suspect: true`, and note which reading you think it is.

**A number with an adjacent parenthetical number — `6(1)`, `4.9(4)`, `3.5(2.7)`.** Record the value
and the parenthetical exactly as printed. Do **not** silently drop the bracket: a value recorded as
`6` when the page prints `6(1)` has lost the only statement of its precision. We cannot tell from
the packet alone whether the bracket is a standard uncertainty, an SD, an SEM or a range half-width,
so the checker keeps the point value, uses it for the **direction**, and suspends the **tolerance**
on that outcome. If the paper says anywhere what the parenthetical means, put that in the note.

Note the difference from a printed interval: `140.0 (98.9-198)` has a space and a dash and **is** a
confidence interval — record it as one. `260 (2/6)` is a real percentage with a survivor count
annotated beside it, so the value is `260`.

### 4d. When you can see the disagreement coming, record it

If a reasonable second reader could make a different call, say so. Set `ambiguous: true` on the
episode or pair and give `alternative`: one sentence naming the other reading.

Use it for exactly the cases you already notice yourself hesitating over:
- the paper states an objective at series or section level and you must decide whether to attach it
  to each member (`series_context`) or record it once and leave the members unattached;
- a review states a reason and you must decide between `author_stated_intent` (they are reporting
  the original workers' aim) and `author_interpretation` (they are reading it off the result);
- zero episodes versus one, for a modelling or re-analysis paper;
- a statement that could sit at `strategy` or be left null under rule 3b.

This is not a confidence score and it is not an excuse. Record your best single reading in the
fields as normal, then flag it. A flagged row is usable; a silently contested one is not.

### 9e. Whose decision is it

Every episode carries `source_remove`:

| value | meaning |
|---|---|
| `firsthand` | the authors of THIS paper describe a decision they made |
| `reported` | this paper describes a decision made by someone else (a review, a perspective, a patent survey) |
| `reviewer_interpretation` | the review's own authors glossing earlier work -- their reading, not the original workers' stated aim (rule 9g) |

A review that states another group's aim is `reported`, even when it quotes them. This is not a
judgement about quality -- reported reasoning is kept -- but a reader writing years later with the
outcome in hand is a different kind of source from the people who made the compound, and a
consumer of this dataset must be able to tell them apart.

`reported` does not relax any other rule. The leading rule still forbids converting a reviewer's
retrospective gloss into an intention: if the review explains what a change achieved rather than
why it was attempted, the objective is still null.

#### Worked example — a borrowed MOTIVATION is still a FIRSTHAND decision (doc_16893/e4)

This episode was recorded `source_remove: reported` and **six independent auditors said it should be
`firsthand`**, across pairs p5, p6, p7, p8, p9, p11, p13, p17, p19 and p23, and it reproduced on a
second independent reading. The whole episode, not a slip.

The authors of doc_16893 **made the zinc complexes themselves**. What they took from the earlier
literature is the *expectation* that the complexes would behave a certain way. That is not someone
else's decision:

- `source_remove` answers **whose decision this was**. The authors made this one, so it is
  `firsthand`.
- `hypothesis_role: prior_knowledge_applied` already carries the borrowed expectation, and that is
  exactly what it is for.

**`reported` is reserved for a decision someone ELSE made** — a review describing another group's
programme, a perspective summarising a patent. Reasoning *from* the literature is not reasoning
*belonging to* the literature. If the people who made the compound are the people writing the
sentence, `source_remove` is `firsthand`, however much of the motivation they borrowed.

### 6b. Stereochemistry you cannot settle

Where you record a stereochemical reading, `stereo_class` takes
`match | representation | not_applicable | racemate_vs_enantiomer | contradicted | unverifiable`.
**`unverifiable` means the paper as you have it cannot settle the question** — the centre is drawn
in a figure that did not survive the conversion, the text assigns nothing, the Experimental names
are gone. An auditor recorded `unverifiable` before the value existed rather than guess, and warned
that without it *"the axis will silently absorb guesses at scale"*. Use it. A stereochemical claim
you cannot check is worth less than an admission that you could not check it.

### 9d. `synthesis_status`

```json
"synthesis_status": "synthesized | proposed | unclear"
```

A model-derived recommendation that was never made is a real decision with a real objective and no
product. Record it with `synthesis_status: proposed` and empty `pair_changes`. These are kept
separately from the training pairs, never mixed into them.

### 4e. How far to enumerate (evidence-based inclusion)

**This rule was rewritten in v9.3. The v9.2 rule said "stop at the first level that yields any
pair"; that made the output depend on whether one sentence happened to name a pair, and two careful
readers produced 30 pairs vs 0 on the same paper, and 51 vs 15 on another. There is no stopping
level any more. Apply every row of the table below that the paper's evidence supports, and tag each
pair with the provenance that admitted it.**

One stated decision often covers many compounds. For each candidate comparison, ask what the
AUTHORS established -- not what the structures permit:

| What the paper provides | What you record | `pair_basis` |
|---|---|---|
| The authors explicitly discuss a pair -- a sentence names both compounds and the change | **Always extract** | `explicit` |
| The authors explicitly identify a common parent AND a design objective for a series | **Extract all qualifying analogues** of that series | `stated_series` |
| The authors establish an unambiguous parent-derivative mapping through a table or a naming convention, without a sentence per pair | **Extract all qualifying pairs** | `systematic` |
| The authors state a series objective but establish NO parent | **Preserve the episode; record no directed pairs.** Do not manufacture a parent | *(no pairs)* |
| Structural similarity alone suggests the comparison; the authors never relate the two compounds | **Exclude.** Not primary reasoning supervision | *(excluded)* |

**These rows are cumulative, not alternatives.** If a paper names four pairs in prose AND prints a
table with an unambiguous parent column, record the four as `explicit` and the table rows as
`systematic`. A pair admitted by more than one row takes the strongest basis available, in the order
`explicit` > `stated_series` > `systematic`.

**The fourth row is the one that was being applied inconsistently.** A table whose rows share a
scaffold but which identifies no parent for any row does NOT establish a mapping -- varying R-groups
in a column is not a parent-derivative relationship. Record the episode and its objective, and say
in the episode `note` how many compounds were present and why no pair was directed.

**`pair_basis` is REQUIRED on every pair record.** It is the field downstream training uses to weight
and to filter, and it is how a reader's judgement is made inspectable rather than silent.

**`pair_basis` is also where the explicit-versus-enumerated distinction is recorded, and the only
place it is recorded.** v9.2 left it to be inferred downstream from the shape of the record, which
is how a stopping rule's artifacts got counted as properties of the literature (24% / 76% at the
time of measurement). The mapping is fixed and total:

| `pair_basis` | downstream class |
|---|---|
| `explicit` | `explicitly_discussed` |
| `stated_series` | `systematically_enumerated` |
| `systematic` | `systematically_enumerated` |

Nothing downstream re-derives this from the text. If you record `explicit`, a sentence names both
compounds and the change; if you record `stated_series` or `systematic`, it does not, and the
evidence is the stated parent or the `table_ref` / `naming_convention` you give.

There is **no cap** on how many pairs one decision may carry, and no arbitrary numerical limit. If a
table genuinely establishes two hundred directed parent-derivative comparisons, record all two
hundred as `systematic`. This rule fixes *which* pairs are in scope and *on what evidence*, not how
many; episode-balanced weighting and any thinning happen downstream, not here.

### 9f. Preserve the epistemic strength of what the paper says

Record reasoning at the **same certainty, scope and causal force** the authors used. A possibility
stays a possibility; a hypothesis stays a hypothesis; an observed association must not become a
causal explanation.

| Do not write | Write |
|---|---|
| Reducing lipophilicity improves exposure. | Reducing lipophilicity may improve exposure. |
| This substitution disrupts binding. | The authors expected this substitution might disrupt binding. |
| Activity is maintained while modifying the linker. | The authors set out to determine whether linker modifications could preserve activity. |

The last form is correct **only if the authors actually stated that intention**.

Two things this rule does NOT ask for:

1. **Do not remove scientific substance.** Keep positions, groups, numeric targets, mechanisms and
   structural observations. An earlier version of this project added a hedging instruction and it
   deleted half-lives, dihedral angles and SAR rankings from the records. The correction is to
   CERTAINTY, not to content. If you find yourself dropping a number or a position to satisfy this
   rule, you are applying it wrongly.
2. **Do not weaken an objective because its hypothesis is speculative.** Authors routinely hold a
   definite goal and an uncertain mechanism. Record each at its own strength.

Scope matters as much as certainty: "there was some indication that substitution near the
attachment point lowered activity in this series" is not "substitution near the attachment point
lowers activity".

### 9g. Attribute reasoning that belongs to someone else, in the text

`source_remove` records provenance in a structured field. That is not enough: the reasoning TEXT
must also say whose reasoning it is, or a reader of the record alone will take it for the paper's
own. Three cases, all of which you may record:

| case | meaning | what the text must say |
|---|---|---|
| `firsthand` | the paper's authors describing their own decision | nothing extra |
| `reported` | the paper describing another group's decision | name the source: "the authors of ref 26 reasoned ..." |
| `reviewer_interpretation` | review authors' own gloss on earlier work | mark it: "the review authors suggest ..." |

Set `source_remove` to `firsthand`, `reported` or `reviewer_interpretation` accordingly. For
`reported` and `reviewer_interpretation`, a record whose text carries no provenance marker is
incomplete, even when the quote is verbatim.

### 10. `intent_class` is about attribution, not chronology

- `author_stated_intent` — the authors explicitly attribute a design objective to the modification.
- `author_interpretation` — they explain an observed result without claiming it was the original
  intention.
- `unclear` — attribution cannot be established.

Do not try to establish *when* the authors actually formed a hypothesis; a retrospective paper
cannot tell you, and we are not asking. The question is only whether they attribute an intention.

#### The retrospective rewrite — the commonest faithfulness fault in this corpus

The blinded 200-pair audit measured it: **10 of 15 retrospective verdicts, across 6 papers and 6
independent auditors**, quote a RESULTS sentence and rewrite it as the prospective objective while
leaving `intent_class: author_stated_intent`. The sentences that do it look like reasoning:

> "the data of Table 1 show that ..."
> "further variations of the side chain revealed that ..."
> "the results confirmed that ..."
> "the amidation ... led to several compounds exhibiting potent antagonism"
> "could not further enhance the biological activity"

Each states what the authors **found**. None states what they **set out to do**. Rewriting the first
as the second manufactures an intention the paper never claims, and because the quote is verbatim
nothing downstream can tell.

**Quoting a results sentence is not itself a fault — declaring it honestly is the whole answer.**
Three of the fifteen do exactly that and they are the model:

```json
"objective": null,
"intent_class": "author_interpretation",
"hypothesis_role": "post_hoc_explanation",
"note": "The authors explain what the bis-conjugate achieved. Nothing in the paper says it was
         made to test whether two heads beat one."
```

The checker **warns** here; it does not reject. The detection is a heuristic over natural language,
and if the authors really did state the intention then the warning is wrong and you should leave
your record exactly as it is. Say so in the note and send it.

### 10b. Find the decisions first, then the compounds

Work in this order, not the reverse: find the decisions the authors state, then find which compounds
implement each one, then establish parent and direction. Do **not** start from pairs of similar
molecules and construct a reason for them.

You may return any of these, and they are all useful records:

- a decision with no identifiable parent
- a decision with no hypothesis
- a series with no directed pairs
- a molecular comparison with no stated design intention
- an experimental result with no associated decision

### 11. One decision per episode

Two separate arguments in one paragraph are two episodes. Give each a distinct `episode_id` of the
form `<paper>__ep<n>`.

### 12. Nothing is a real answer

If an episode yields no pair you can pin down, give `pair_changes: []` and one line in
`no_change_reason`. If the paper yields no episodes, say so. Two solid episodes beat ten padded
ones, and a paper that yields none is useful information.

**`no_change_reason` is about PAIRS, not about reasoning.** An episode with no reasoning at all but
with real, well-evidenced pairs is one of the records rule 10b asks for — *"a molecular comparison
with no stated design intention"* — and it needs no `no_change_reason`, because it is not an episode
that yielded nothing. Until v9.3.1 the checker made it a hard error, which forced extractors to
write an explanation into a field whose name and every other use mean *"this episode produced no
pairs"*; one extractor hit it on all six of its packets and another on the campaign's showcase
reason-free paper, where two independent readers had produced identical pairs and independently
concluded the authors genuinely never give a reason. Leave all three levels `null`, keep the pairs,
and say in the episode **note** that the paper states no objective, hypothesis or strategy for this
change, so a reader can tell a genuine absence from an omission.

## Before you send

```
python check_my_submission.py <your submission> <the task file>
```

**Errors** must be fixed. **Warnings** are for you to judge — no program can recognise every
chemical group name, so on rule 1 a clean run is not a pass.

**The line between the two is deliberate.** A **structural violation** is an error: a required
field missing, a value outside its enumerated list, a quote that is not in `paper_text`, a
direction that contradicts the two numbers recorded beside it. Those are decidable, and the checker
can be sure. Anything inferred from the **shape of natural language** — results-language in an
objective quote, install phrasing, a missing page reference inside a free-text `table_ref`, an
absent basis where there may be nothing to cite — is a **warning**, because a false positive would
force you to damage a correct record to get it past the tool. **Never edit a good record to silence
a warning.** Write what you did, and why, in the note.

If a paper does not fit these rules, say so in the submission rather than bending them — an
unexpected shape is information we want. Where a rule and a paper genuinely conflict, write what you
did and why in `no_change_reason`.

---

## Appendix A — every enumerated field, in one place

This block is the contract's half of a machine-readable agreement with the checker.
`tests/test_v9_3_contract.py` reads it and the checker's `ENUMS` registry and **fails if they
disagree in either direction**. That test exists because it has already happened: rule 9g added
`reviewer_interpretation` to the contract while the checker still rejected it, which would have
bounced every review record ever submitted.

Edit this block and the checker's `ENUMS` in the same change, or the suite goes red.

<!-- ENUMS:BEGIN -->
```
intent_class:        author_stated_intent | author_interpretation | unclear
basis:               experimental_structure | model | sar_only | unclear
pair_evidence:       prose_names_pair | table_row | series_member
intent_pair_link:    explicit | paragraph_context | series_context | inferred | unsupported
pair_basis:          explicit | stated_series | systematic
pair_source:         prose | table
source_remove:       firsthand | reported | reviewer_interpretation
synthesis_status:    synthesized | proposed | unclear
observed_direction:  increase | decrease | unchanged | not_determined
observed_direction_basis: measured_values | author_qualitative | fold_change
desired_direction:   increase | decrease | unchanged
objective_met_basis: author_stated | annotator_judgement
decision_type:       property_optimization | mechanistic_probe | exploratory_sar | synthetic_feasibility | other | unclear
relationship_type:   design_analogue | sar_comparison | synthetic_relationship | isolation_or_resolution | representation_variant | unclear
hypothesis_role:     design_motivation | prior_knowledge_applied | post_hoc_explanation | background_only | unclear
parent_basis:        explicit_reference | stated_series_parent | sar_comparator | structural_inference | unknown
direction_basis:     explicit_design_progression | contextual_progression | undirected_comparison | unknown
change_quote_kind:   verbatim_prose | table_transcription
stereo_class:        match | representation | not_applicable | racemate_vs_enantiomer | contradicted | unverifiable
```
<!-- ENUMS:END -->

Required, every pair: `before`, `after`, `change_quote`, `pair_evidence`, `intent_pair_link`,
`pair_basis`. Conditionally required: `intent_pair_link_quote` (when the link is `explicit` or
`paragraph_context`), `table_ref` or `naming_convention` (when `pair_basis` is `systematic`),
`table_ref` (when `pair_source` is `table`), `figure_scope` (when a label is ambiguous),
`order_counts` and `order_corroboration` (when `assignment_by_order` is true),
`ambiguous` + `alternative` (when `assignment_by_order` is true and either the counts differ or no
corroboration was found),
`order_corroboration` (when `order_reversed` is true), `alternative` (when `ambiguous` is true),
`change_quote_kind` (when the record is table-derived) and, when `change_quote_kind` is
`table_transcription`, the rule-4b table evidence: a `table_ref` carrying both a page and a table,
`row_before`, `row_after`, the `column`, and the measurements as reported.
Everything else is optional, and a null is a finding.

Required, every outcome: `endpoint` (naming a measured quantity, rule 9c), `observed_direction`,
`objective_met` (`null` is a valid answer). Conditionally required:
`observed_direction_basis` (whenever `observed_direction` names a sign that does not already
follow from two recorded values),
`direction_quote` (when the basis is `author_qualitative`),
`objective_met_basis` (when `objective_met` is set),
`units_verbatim` **and** `unit_suspect: true` (when the printed unit is not the one in `units`),
`value_before_normalised` and `value_after_normalised` (when the two printed values are not on the
same scale), `column` (when `source` is `table`).

## Appendix B2 — what changed in v9.3.1 (production patch)

Measured on the 120-submission validation run: 28 of 120 submissions failed the checker on first
attempt (76.7% first-attempt pass), 65 recorded errors between them.

| rule | change | why |
|---|---|---|
| 2 | `change_quote_kind`: `verbatim_prose` vs `table_transcription`, enforced | rule 2 demanded a compound-naming quote where the only such sentence is often a results sentence -- a rule-9-vs-rule-2 conflict in 7 of 24 audited records; and constructed `change_quote` was found in two papers with nothing to detect it |
| 4b | table-derived records carry page + table, both row identifiers, the column and its units, and the reported numbers | so a reader can reconstruct the comparison without the extractor |
| 4b | fused row-stub + column-header labels: record as `prose` + `table_row`, keep `table_ref` | no string in those papers is the label; 7 of 8 pairs on one packet errored with no usable remedy |
| 8c | `order_corroboration` required; `order_reversed` added; doc_17443/e3/p4 worked example | four auditors found 8c unauditable; the rule was vindicated seven times, twice against the paper's own printed order |
| 9b | the quote field is **named**: `hypothesis_role_quote` | the requirement named no field, was 0 of 24 satisfied, and two extractors invented the name |
| 9e | worked example: a borrowed MOTIVATION is still a FIRSTHAND decision (doc_16893/e4) | six independent auditors, episode-wide, reproduced on a second reading |
| 9e | `stereo_class` gains `unverifiable` | the axis had no value for "the PDF cannot settle this" and would silently absorb guesses |
| 12 | `no_change_reason` is about PAIRS; a reason-free episode WITH pairs needs none | the checker made rule 10b's own record a hard failure |
| 10 | the retrospective rewrite is named, with the honest-declaration pattern, and **warned** | 10 of 15 retrospective verdicts across 6 papers and 6 auditors rewrote a result as the objective |
| Before you send | the error/warning line stated: structure errors, language shape warns | a false positive on a heuristic would force an extractor to damage a correct record |

The numerical axis (direction, units, values) was rebuilt in the same change, against the blinded
200-pair audit: direction 15 wrong of 190 checkable (89.0% population-weighted, the weakest axis),
units 8 of 149, values 1 of 148. Counts are from the v9.3 run export (100 papers / 3,021 pairs /
5,081 outcomes), recomputed by `tests/test_v9_3_1_outcomes.py`. The semantics -- the vocabulary, the
tolerances, the predicates and the per-code severities -- live in one place, `outcome_semantics.py`;
`check_my_submission.py` imports it and holds no copy and no override of its own, so the checker,
this contract and the tests cannot drift apart. That is the failure mode Appendix A's enum test was
built for, and rule 9b's unnamed quote field was the last instance of it.

| rule | change | why, with the number |
|---|---|---|
| 9 | `observed_direction` gains `not_determined`; `observed_direction_basis` and `direction_quote` added | missing evidence and an author's explicit qualitative statement were indistinguishable: of 391 `unchanged` outcomes, 193 carry both value strings, 39 more an explicit comparison, 250 neither |
| 9c | `endpoint` must name a measured quantity, not a quality | the direction-of-the-POTENCY substitution, invisible in the stored row, behind doc_57816/e15/p0, doc_122084/e3/p3 and doc_45103/e1/p0; 217 of 5,081 outcomes name no quantity at all |
| 9c-quater | NEW: a stated tolerance for `unchanged` -- 1.20x on a ratio scale, 0.10 log units on a log scale, overlapping stated error bars overriding both | doc_13344/e0/p4 calls 1.12x "unchanged" and 1.23x "decrease" in ONE record; a08 found the same at -15% vs -19%. Retrospective catch: **zero** -- no v9.3 record calls a commensurable, uncensored, >1.20x change unchanged. Kept for what it makes decidable, not for what it caught |
| 9c-quater | NEW: a direction may not rest on a prose hedge; goal interpretations go to `objective_met` | the audit's largest single group, 15 records over 12 papers (a06) |
| 9c-quinquies | NEW: both values censored at the same bound -> `not_determined`; a one-sided bound decides only when it points away | 49 outcomes record `>20 -> >20` as `unchanged`, where all three signs are false |
| 9c-sexies | NEW: one endpoint per outcome row | doc_45103/e1/p0 collapsed a rising Ki and a falling cellular column into one sign; the list form already works for 353 of 3,021 pairs (11.7%) |
| 9c-bis | REWRITTEN: `units` holds the CORRECTED unit, `units_verbatim` the printed one, `unit_suspect` the flag; normalised numeric fields when the two values differ in scale | of 556 `unit_suspect` outcomes, 387 put a sentence in `units`, 94 the damaged unit, **0** a corrected machine-readable unit. In both confirmed 1,000x cases the prose diagnosis was right and the field was wrong |
| 9c-ter | clarified: `e` is a damaged en dash only when the exponent is unsigned; `4.1e-4` is scientific notation | doc_9720 stores six outcomes as `4.1e-4 -> 6.2e-6` in M; dropping the exponent inverts every one of their directions |
| 9c-quater | the comparative class swept for blind spots, not patched: motion verbs on an endpoint, a comparator several words after `comparable`/`similar`, plural property words, `better`/`worse` fold changes, `effective`, and an endpoint naming its verb up to six words later | an independent over-inclusive detector was run across every free-text field in the run and its disagreements triaged by hand. Six further gaps, all common forms -- "Affinity fell slightly", "comparable inhibitory effects to 13a-h", "similar potencies to 14", "around 2-fold better", "markedly more effective", "the potency of analogue 19 was reduced". An UNANCHORED motion verb was tried and removed: it matched "the repair detected and dropped the stray ') '", a note about character damage. Anchoring to a named endpoint is what separates a result from a remark |
| 9c-septies | NEW: `n/m` is a proportion, not a quotient, and the unchanged tolerance does not apply to a bounded count | doc_14594's long-term cures `5/5 -> 4/4` are both 100% and were recorded correctly, yet read as the scalars 5 and 4 they took a HARD ERROR for a 1.25x change -- a rule firing on a correct record teaches the extractor that the workaround is to misreport the value. 30 count cells across the run; `9/4` under "nM, total/free" is refused rather than guessed |
| 9c-septies | NEW: a number with an adjacent parenthetical number keeps its direction and loses its tolerance | 123 cells, ALL in doc_17246, whose own note prints `3.5(2.7) (N=28)` -- a decimal in the brackets rules out the standard-uncertainty convention and a separate N rules out a replicate count, so the statistic cannot be identified from the packet. Refusing the cells outright cost 44 of them their direction to avoid one uncertain error, and an integer-only first pattern read `4.9(4)` and `3.5(2.7)` by two different rules inside one table |
| 9c-octies | NEW: prose is compatibility-folded before the hedge rules run | PDF ligatures made sentences invisible to ASCII patterns. 52 notes in the run carry one; 6 outcomes change verdict. BOTH directions: two honest records were hard-erroring, and doc_97455/e3/p0 -- the brief's own example, "provided no signi(fi)cant increase in binding to STAT6" -- was ESCAPING `goal_interpretation_as_direction` entirely because of U+FB01. It is now one of the 15 adjudicated faults that hard-block, taking the ruling's cost from 6 of 15 to 5 of 15 |
| 9c-quater | the comparative class widened to the comparatives the literature actually writes | of the 27 outcome quotes in the run that sit on rows where the numbers do not decide the sign, **21 (78%) matched nothing** and each raised `direction_without_evidence`, a HARD ERROR, on an honest record -- "Compound 3 is slightly more potent than 2", "led to a reduction in cardioprotective potency", "is devoid of antiischemic activity". Goal interpretations are still tested first and still win; the two are separated by the comparator, not the verb |
| 9c-bis | NEW (2026-12-20): exactly ONE cell annotated with an inline unit, against a `units` field naming another, refuses the direction and raises `mixed_units_not_normalised` | the guard required BOTH cells annotated, so it failed in both directions at once: `'0.892 μM' → '864.1'` under `nM` (892 → 864 nM, a CORRECT decrease) took a hard `direction_contradicts_values`, while its mirror image `'0.892' → '864.1 nM'` under `μM` recorded `increase` — a genuine 1000x inversion — and passed CLEAN. 4 outcomes on doc_64899 in the run, all already erroring on `unit_suspect_without_correction`; the false-pass half has no instance precisely because nothing would have detected one |
| 9c-quater | NEW (2026-12-20): the comparative classification exposes its POLARITY and the recorded sign is checked against it, through an explicit endpoint-polarity table | `classify_hedge` returned only 'comparative', so on `hERG IC50` with "10-fold less potent than 6" all three of `increase`, `decrease` and `unchanged` passed clean — the audit's largest adjudicated fault group (a06, 15 records / 12 papers) through the path built to preserve it. Footprint on v9.3: **zero** (no `author_qualitative` rows exist yet); prospectively every qualitative row of the 3,000-paper run. Validated against the 24 real author quotes in the run: agrees on all 12 where it resolves, declines on 12, contradicts none |
| 9 | NEW (2026-12-20): a non-string in `endpoint`, `units`, `units_verbatim`, `direction_quote`, `quote` or `note` is reported as `outcome_field_not_a_string` instead of raising | the run already carries 46 dict-valued `fold_change` fields, so non-scalar outcome values are not hypothetical. A traceback stops the submission being checked at all and gives a paid external extractor no line to fix |
| — | CORRECTED (2026-12-20): the v9.3 cohort "exemption" is re-labelled as a scope note, its slice labels fixed, and the checker's behaviour stated | nothing read it: 1,059 of the run's 1,394 outcome-level hard errors (76.0%) were exempt by declaration and bounced anyway, 524 of them on one submission, and the declaration carried the 100-paper export's counts under an `applies_to` naming the 120-submission run |
| 9c-decies | NEW (2026-12-20): a closed, field-typed glyph fold before a value is parsed — U+2212, the superscript minus and the superscript digits | `1.2 × 10−6` — **the spelling this module's own docstring quotes as a real corpus unit** — parsed as the mantissa `1.2`, so a correct Caco-2 Papp `decrease` hard-errored and its REVERSAL passed clean; and `−0.5` parsed as nothing at all, making logP/logD/ΔTm/ΔG unrecordable. The 9c-ter fix had covered the `e-` spelling only. One root cause, one fold, both halves closed |
| 9c-septies | WIDENED (2026-12-20): a count survives one printed annotation — `5/5 (100%)` (the percentage must AGREE), `5/5 mice` (a closed noun list, because `1/2 mL` is a volume), `5 of 5` | the 2026-12-19 count fix was anchored to the bare form and so re-broke on a parenthesis: `5/5 (100%)` → `4/4 (100%)` read as 5 against 4 and a correct `unchanged` took `unchanged_outside_tolerance`, with misreporting the value as the only workaround. The anchors still keep `260 (2/6)` = 260 and `140.0 (98.9-198)` = 140.0, and `9/4` and `5/5 (80%)` are refused rather than guessed |
| 9c-septies | FIXED (2026-12-20): a suspended tolerance now also suspends the CONTRADICTION, for `unchanged` only | `tolerance_na` kept `6(1)`'s point value and suspended the tolerance, then `numeric_direction` returned reason `sign_only`, which is not `outside_tolerance`, so a recorded `unchanged` fell past that branch into `direction_contradicts_values` — only the error's NAME had changed, on doc_17246's MIC `4.9(4) → 6(1)`, the record the suspension was written to spare. A REVERSED sign still hard-errors: cures falling `5/5 → 1/5` recorded as an `increase` remains a fault. **The lesson is the test: verify a fix end to end, not just the rule you changed** |
| 9c-undecies | NEW (2026-12-20): `observed_direction_basis` gains `fold_change` | a table printing only a relative column got `measured_basis_without_numbers` on `measured_values`, and the one escape was `author_qualitative` + a quote — filing a number the paper PRINTED as the author's wording. That corrupts the evidence's provenance, not just the severity. 197 of the run's outcomes carry a fold change and 163 of them sit on rows warned by `direction_basis_missing` with no other legal basis. `measured_values` deliberately still errors there: it means the ABSOLUTE values decide it, and the export and scorer read that distinction |
| 8c | the doc_17443 worked example **corrected**: the list does NOT balance, `order_counts` is [2, 11] | the contract said "the list looks balanced" and contradicted itself two clauses later; a03 and F-R37 both record 2-vs-11, and the count mismatch IS the lesson. What looks tidy is the parentheses, not the list |
| 8c | NEW trigger: a balanced list with NO corroboration found carries `ambiguous: true` + `alternative` | imbalance was the only trigger, and the run's clearest ordered-mapping failure is BALANCED -- doc_57816 e12 (4-vs-4, wrong) against e14 (balanced, corroborated, correct) in the same paper. Six independent cases: balanced counts are necessary and nowhere near sufficient |
| 8c | the trigger's predicate stated exactly: naming a checked source corroborates THIS pair even when the same field records what could NOT be checked | a first implementation read "mentions a gap" as "no corroboration" and raised 31 errors on the real cohort, including doc_53924/e1/p0, where Table 1's P20 column confirms the very member the pair concerns. 472 by-order pairs, 437 balanced, **0** with an absent or empty `order_corroboration`, only 4 stating nothing was available, 24 naming a source *and* a gap -- the 24 are the candid records, not the target |

**Severity, and the one declared exemption.** Of the numerical rules, `direction_basis_missing`
**warns** and every other one **errors**. The discriminator is not the share of rows a rule touches
but whether a row fails it *only because the field is new*: a rule whose only available responses are
inventing content or deleting content will be satisfied by deleting content, which is what cost us
the v7.2 hedge clause. `direction_basis_missing` is that case -- 849 of its 918 rows have nothing to
quote and the fix needs the PDF -- so it warns. The three unit rules are **not** that case and are
hard errors: the information is already in the record, and in both confirmed 1,000x cases the
extractor diagnosed the defect correctly in the note while only the machine-readable field was
wrong, so moving a unit into `units_verbatim` invents nothing and deletes nothing. A 1,000x error
reaches the consumer silently with its correction sitting in free text no consumer reads, and that
is the last rule to weaken before 3,000 externally extracted papers.

> **v9.3 cohort scope note — DOCUMENTATION ONLY, and corrected (v9.3.1).**
> `unit_suspect_without_correction`, `units_field_carries_prose` and `units_field_is_damaged` are
> errors for every submission from v9.3.1 onward. On the 120-submission v9.3 validation run,
> **567 outcomes across 386 pairs and 11 papers** carry `unit_suspect: true` and **none can satisfy
> them**, because `units_verbatim` did not exist when those records were written.
>
> This was written as a "declared exemption". **It is not one, and it never was: no tool reads it.**
> `check_my_submission.py` mentions `outcome_semantics.V93_COHORT_EXEMPTION` in a comment, never
> imports it, and routes purely by each finding's severity, so **1,059 of the 1,394 outcome-level
> hard errors on that run (76.0%) are "exempt" by declaration and bounce in practice** — 524 of them
> on one submission. A declaration the tool does not honour is worse than no declaration: it reads
> as a decision that was made.
>
> **It is deliberately not wired in**, for three reasons. The checker cannot tell a v9.3 record from
> a v9.3.1 one, so any routing would have to key on a cohort flag the *submission* asserts — which
> on 3,000 externally extracted papers is a switch for turning the 1000x rules off. On a v9.3 record
> the one response that clears `unit_suspect_without_correction` is to **delete `unit_suspect`**,
> the sole record that a 1000x defect exists. And the 1,059 findings are *true* of those records;
> suppressing them would mask the real faults among them.
>
> **So the standing position is stated instead: the 120-submission v9.3 validation run
> does not pass the v9.3.1 checker, and is not expected to.** The defect stays recorded and the
> per-outcome `unit_suspect` flag already reaches the export and the scorer, so no consumer reads
> those rows as clean. Whether the cohort is re-run against the new rules or re-labelled is a
> separate, costed cohort decision, which this note does not prejudge; it expires with the v9.3
> cohort. Its own figures were also mislabelled — `applies_to` named the 120-submission run while
> the counts were the 100-paper export's (556 / 379 / 10). Both slices are now carried and labelled
> in `outcome_semantics.V93_COHORT_EXEMPTION`, and
> `tests/test_v9_3_1_outcomes.py::test_fix4_the_v93_exemption_is_documentation_only_and_says_so`
> recomputes each from its own slice so the declaration cannot drift from the data again.

Checker defects fixed in the same change, all verified at source during the run, none of them a
change to any rule: an exhaustive dash class so U+2212 ranges resolve (9 of the 65 errors); the
tilde operator and the prime folded in quote matching; `_stems_of` no longer derives a compound
number from the digits of a formula, and does recover one from a `5, Enantiomeric mixtures` label;
`re.IGNORECASE` on the named-label path (4 of the 65); and the rule-12 test gated on `pair_changes`.

## Appendix B — what changed in v9.3

| rule | change | why |
|---|---|---|
| 4e | stopping rule replaced by cumulative, evidence-based inclusion; `pair_basis` required | the old rule gave 6x more pairs where the authors said LESS, and two readers 30 vs 0 on one paper |
| 4e | `pair_basis` -> `explicitly_discussed` / `systematically_enumerated` mapping fixed and stated | downstream was inferring it, so a stopping-rule artifact read as a property of the literature |
| 1b | new: parent-conditioned leakage, with the limits of what an extractor can judge | 14.6% product-revealing, 4 of 12 by degree-of-freedom collapse that no wording fixes |
| 1c | new: result-as-requirement and purpose-clause-on-a-verbatim-fact | 8 of 12 faithfulness defects, both shapes, all in `constraints` |
| constraints | now OPTIONAL and out of the default model input; preserved when explicitly stated | zero narrowing across three measurements, two-thirds of the defects, real extraction cost |
| 2 | worked example: a range sentence names its members; a damaged value does not void the sentence | four determined pairs rejected for naming a range; the fix was not in the contract |
| 5 | never transliterate inside a quote; quote corruption verbatim and note the true reading | 8 of one extractor's 11 errors, 3 of 5 papers sent back |
| 6 | regioisomer mixtures are not molecules, even when `compound_labels` holds them | 6 mixtures in one paper, 5 further conversions lost; recurring and structural |
| 8c | new: "respectively" lists must be counted on both sides, with corroboration named | the most dangerous construct in the corpus; unbalanced lists look balanced until counted |
| 9b | the five axes are validated against their documented values | `explicit_comparator` reached 14 pairs through an unchecked field |
| Appendix A | machine-readable enum block, tested against the checker | 9g once added a value the checker rejected |

Unchanged on purpose: **9f** (epistemic strength) and **9g** (attribution). Both were validated in
v9.2 -- faithfulness came in at 92.5% pre-repair with no repair pass -- and 9f's history is the
reason it is left alone: an earlier hedging instruction stripped half-lives, dihedral angles and SAR
rankings out of the records and had to be rolled back. The correction 9f asks for is to CERTAINTY,
never to content.
