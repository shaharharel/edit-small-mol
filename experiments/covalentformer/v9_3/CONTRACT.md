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
| `constraints` | what had to be preserved meanwhile? | "retain potency", "keep selectivity over wild-type" |

**Record only the levels the authors actually state.** Any level you cannot find is `null`, and
`null` is a finding, not a gap in your work — we are measuring how much of this the literature
really contains, so an invented hypothesis is worse than a missing one.

Two cautions:

- **Do not infer a hypothesis from the fact that a change was made.** That a fluorine went on does
  not mean the authors stated an oxidation hypothesis.
- **If the strategy only restates the hypothesis in other words, leave `strategy` null.** Repeating
  a level in different words is not a second level, and marking it as one corrupts the measurement.

`constraints` deserves particular attention: real design is multi-objective. "Improve solubility
while maintaining potency" is two pieces of information, and compressing it to "improve solubility"
loses the actual problem the authors faced.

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
       "intent_pair_link": "explicit",
       "intent_pair_link_quote": "to address this liability we prepared 15",
       "before_inferred": false,
       "outcomes": [
         {"endpoint": "HLM t1/2", "value_before": "8", "value_after": "64", "units": "min",
          "observed_direction": "increase", "desired_direction": "increase",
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

### 2. Every pair needs its own evidence

A pair's `change_quote` must name at least one of that pair's two compounds, or be a table row you
identify. Do not reuse one episode's quote across pairs it never mentions.

| `pair_evidence` | when |
|---|---|
| `prose_names_pair` | the text names these compounds and the change between them |
| `table_row` | the pair and its change are clear from a table or scheme |
| `series_member` | the paper groups it under this decision without discussing it individually |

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

### 6. Pairs use the labels you were given

`before` and `after` must each be a single entry from `compound_labels`. Never a range (`5a-5f`),
never a plural (`15 and 16`). If the compound is not in the list we do not hold it and the pair
cannot be used — note it in `no_change_reason`.

### 7. Flag ambiguous labels

If a label appears in `ambiguous_labels`, add `"figure_scope": "Fig 11"` to that pair. Without a
scope the pair is dropped.

### 8. Say when you inferred something

Parent implied rather than named → `"before_inferred": true`. Compounds mapped to substituents by
listing order → `"assignment_by_order": true`. Both are legitimate; a silent guess is not.

### 9. Outcomes: separate what was measured from what it means

Per pair, in `outcomes`. An **increase is an observation; an improvement is an interpretation** —
keep them apart:

- `observed_direction`: `increase` | `decrease` | `unchanged` — what the numbers did.
- `desired_direction`: what the objective wanted.
- `objective_met`: `true` | `false` | `null`. **`null` is common and correct** — a property can
  improve without reaching the intended threshold, and a compound can succeed on one endpoint while
  failing another.
- `objective_met_basis`: `author_stated` | `annotator_judgement`.

Record the values as the paper gives them (`value_before`, `value_after`, `units`) and name the
`table_id` and `column`. Do not compute ratios or fold-changes; we do that downstream.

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

`hypothesis_role` needs its own quote. `prior_knowledge_applied` is a legitimate design motivation —
a hypothesis taken from earlier literature still motivated this decision; its novelty and its role
are separate questions.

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

If the paper shows no micro sign anywhere yet quotes concentrations in mM, record the values exactly
as printed, add `"unit_suspect": true` to that outcome, and say so in its note. The same applies
when the unit is **truncated or missing entirely** — a bare `u`, a bare `µ`, or a column header that
has lost its unit. Record what is printed and flag it. Do not silently
convert. `observed_direction` and `fold_change` stay usable either way, and they are what the
training signal rests on.

### 9c-ter. Ranges printed as "e"

In some packets the en dash did not survive the PDF conversion and prints as the letter **e**. So
`IC50 = 4.6e9.7` is the **range 4.6-9.7**, not a number, and `121e123` is the compound range
121-123. The same conversion also drops the micro sign, so a packet showing one defect usually
shows the other.

If a value in your packet looks like `<number>e<number>`, treat it as a range: record no single
value, set `value_suspect: true`, and say so in the note. Never record the digits on either side of
the `e` as a measurement, and never read `121e123` as the label `121e`.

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

A review that states another group's aim is `reported`, even when it quotes them. This is not a
judgement about quality -- reported reasoning is kept -- but a reader writing years later with the
outcome in hand is a different kind of source from the people who made the compound, and a
consumer of this dataset must be able to tell them apart.

`reported` does not relax any other rule. The leading rule still forbids converting a reviewer's
retrospective gloss into an intention: if the review explains what a change achieved rather than
why it was attempted, the objective is still null.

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

## Before you send

```
python check_my_submission.py <your submission> <the task file>
```

**Errors** must be fixed. **Warnings** are for you to judge — no program can recognise every
chemical group name, so on rule 1 a clean run is not a pass.

If a paper does not fit these rules, say so in the submission rather than bending them — an
unexpected shape is information we want. Where a rule and a paper genuinely conflict, write what you
did and why in `no_change_reason`.
