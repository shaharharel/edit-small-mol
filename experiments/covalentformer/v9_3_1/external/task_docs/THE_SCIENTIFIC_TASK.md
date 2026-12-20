# What you are actually recovering

Read this once before your first paper. It explains the *scientific* task. The mechanics — field
names, allowed values, the checker — are in `EXTRACTION_INSTRUCTIONS.md` and `SCHEMA.md`.

You do not need a chemistry background. You need to read like a careful historian: what did these
people decide, what did they say their reason was, and what happened.

---

## 1. What counts as a molecular design decision

A medicinal-chemistry paper describes a programme: a starting compound, a series of modified
versions of it, and tables of what each one did. Buried in the prose is the part we want — **the
reasoning**. Someone looked at a result and decided what to make next.

A fully-reasoned design decision has three parts:

1. **A starting compound** the chemists were working from.
2. **A specific modification** to it.
3. **A stated reason** for making that modification.

All three together give the richest record — but the third is not a condition of recording the
pair. A real modification with no stated reason is still recorded, with `intent_pair_link:
unsupported`. What you must never do is supply the missing reason yourself.

> *"Since 4 showed poor metabolic stability, we replaced the labile ester with an amide to block
> hydrolysis."*

Starting compound (`4`), modification (ester → amide), reason (the ester was being hydrolysed). That
is one design decision, and it is what this task exists to capture.

### What does not count

**Synthesis.** *"Treatment of 1 with DBU afforded 3."* Two compounds, genuinely related — but the
relationship is "one was made from the other", not "one was designed to improve on the other". A
chemical transformation in a reaction scheme is not a design decision.

**Enumeration.** *"Analogues 5a–5v were prepared to explore the SAR."* Twenty-two compounds, one
sentence, no reason specific to any of them. Real work, no recoverable reasoning per compound.

**Comparison to a reference.** A known drug used as a yardstick is not the parent of every compound
in the paper. It tells you how good they are, not what they were designed from.

**Description of results.** *"Compound 12 was the most potent of the series."* That is an outcome,
not a decision.

The crucial consequence: **most compounds in most papers do not carry a recoverable design
decision.** A paper with 55 compounds may yield seven pairs and three episodes. That is the normal,
correct result — not a failure to look hard enough.

---

## 2. Objectives, hypotheses, strategies, constraints

These four are genuinely different things, and the most common conceptual error is collapsing them.
A test for each:

| Level | The question it answers | Example |
|---|---|---|
| **Objective** | What were they trying to achieve? | *"to improve oral bioavailability"* |
| **Hypothesis** | Why did they think this change would work? | *"the 4-position points into a hydrophobic pocket, so a larger group there should improve binding"* |
| **Strategy** | How did they go about it? | *"we systematically varied the C-4 substituent from methyl to tert-butyl"* |
| **Constraint** | What limited their options? | *"molecular weight was kept below 500"*, *"the pyridine nitrogen was required for solubility"* |

An **objective** is a goal. It is usually easy to find and often stated once for a whole paper.

A **hypothesis** is a *claim about why* — a mechanism, a structural argument, a prediction. This is
the scarcest and most valuable thing in the paper. A hypothesis is falsifiable: it says something
that could turn out to be wrong.

> Objective: *"to improve potency"* — a goal, not a hypothesis.
> Hypothesis: *"we reasoned the selectivity arises from Thr315, which is a methionine in the
> off-target"* — an explanation that could be wrong.

A **strategy** is the plan of attack: vary this position, scan these substituents, make the rigid
analogue.

A **constraint** is a boundary they were working inside: a property that had to be maintained, a
group that could not be touched, a limit they had to respect. Constraints are frequently stated and
frequently missed, because they appear as asides — *"while maintaining selectivity over CYP3A4"*.

**If the paper does not state one of these, leave it empty.** An objective with no hypothesis is
extremely common and entirely normal.

---

## 3. Prospective reasoning versus retrospective interpretation

This distinction matters more than any other in the task, and it is the one we most want you to get
right.

**Prospective** reasoning comes *before* the result. The chemists expected something, and then
tested it.

> *"We anticipated that fluorine at C-6 would block the site of oxidative metabolism."*

**Retrospective** interpretation comes *after*. The result is already known, and the authors are
explaining it.

> *"The improved stability of 14 is presumably due to blockade of the metabolic soft spot."*

Both sentences describe the same chemistry. Only the first is a prediction; the second is a story
told about a number that was already measured.

**How to tell them apart.** Look at the tense and the hedging, and at where the sentence sits:

- Prospective: *we anticipated, we reasoned, in order to, was designed to, we hypothesised that*,
  and it appears **before** the data, usually in a design paragraph.
- Retrospective: *presumably, may be attributed to, can be rationalised by, is consistent with,
  this suggests*, and it appears **after** the data, in the discussion of results.

Record which it is honestly, using `hypothesis_role`:

- `design_motivation` — the reasoning drove the design.
- `prior_knowledge_applied` — standard chemistry applied without a new claim.
- `post_hoc_explanation` — offered after the result was known.
- `background_only` — context, attached to no decision here.
- `unclear` — you genuinely cannot tell.

**`post_hoc_explanation` is not a lesser answer.** Much of the reasoning in the literature is
retrospective, and recording that accurately is exactly what we need. Promoting a retrospective
explanation into a prospective hypothesis — because it reads better, or because it looks like a
more complete record — silently corrupts the thing we are trying to measure. If you are unsure,
`unclear` is honest and acceptable.

---

## 4. Attaching reasoning to a specific modification

A reason stated in the paper may sit at any distance from the compounds it explains, and your job is
to say *how close it actually is*.

- The reason names **this pair**: *"replacing the methyl of 7 with cyclopropyl gave 8"* → the
  strongest link.
- The reason covers a **series** that this pair belongs to.
- The reason is a **general aim** for the paper, and this pair happens to fall under it.
- The reason is **nearby in the text** but concerns different compounds.

Only the first two license attaching the reasoning to the pair. The fourth is the trap: a rationale
in the paragraph above is not thereby a rationale for the compound in the paragraph below.

Record the strength of the link rather than deciding for us. `pair_basis` says how the pair itself
is established (`explicit`, `stated_series`, `systematic`) and `intent_pair_link` says how firmly
the stated intent attaches — including `unsupported`, when the pair is real but the paper gives no
reason for it. **A pair recorded with `intent_pair_link: unsupported` is a good record.** It says:
this comparison exists, and the authors never explained it.

---

## 5. When one rationale covers several compounds

Authors routinely explain a series once and then make a dozen members of it:

> *"To probe the hydrophobic pocket, analogues bearing progressively larger 4-substituents (5b–5h)
> were prepared."*

That sentence is a genuine, stated rationale for **each** of those seven compounds. It is not
necessary — or correct — to pretend each was separately justified, nor to discard six of them
because only the series was addressed.

Record each of those pairs, mark each `pair_basis: stated_series`, and give the quote that covers
the series. The contract's own instruction for this case is to **extract all qualifying analogues**
of the series — not to keep only the ones discussed individually.

**Where this stops.** A series statement covers the members it names. It does not reach a compound
from a different sub-series, made from a different starting material, that merely shares a
substituent. Parallel branches are not a matched comparison.

---

## 6. Unsuccessful experiments

**Record them exactly like successful ones.** This is important and it is counter-intuitive.

A modification made for a clear, stated reason that then made the compound worse is one of the most
informative records in the dataset: it is a falsified prediction, and a dataset containing only the
successes would be a catalogue of hindsight.

So when the paper says a change was made to improve potency and the IC50 went up tenfold, record the
objective, the hypothesis, the pair, and the outcome with the number going the wrong way. Nothing is
flagged as a failure; `desired_direction` and `observed_direction` simply disagree, which is the
record telling the truth.

Two further cases worth recording:

- **Abandoned directions.** *"This series was not pursued further owing to poor solubility."*
- **Explicit contradictions.** The authors predicted one thing and observed another, and say so.

Do not quietly drop a pair because the result was disappointing, and do not soften an outcome
because it contradicts the stated hypothesis.

---

## 7. Checking what you record against the publication

The packet's text is extracted automatically from the PDF, and that extraction is imperfect in ways
that matter. Tables go missing. A micro sign (µ) drops out and a value silently becomes a thousand
times larger. A minus sign vanishes. Superscripts collapse.

So for anything numerical, **the printed page is the authority, not the packet text**:

- Before concluding a value **does not exist**, look at the PDF. Where we already know a table was
  lost, the packet says so and `pages/` holds an image of that table as printed — read the value
  from the image.
- Check **units** against the column header or table caption, not against a number in running text.
- When **stereochemistry** is ambiguous, check the PDF. A racemate and a single enantiomer are
  different compounds.
- Confirm the comparison concerns **the compounds you think it does**. A sentence that says
  *"compared with 7"* needs `7` to be the compound your record names as the parent.
- Check **figures** too. A design figure can carry a structure and values the text layer lost
  entirely.

If the printed page still does not settle it, record it as unverifiable. That is a real answer.
**Do not infer a number from the surrounding prose.**

---

## 8. When to leave it missing

This is the principle the whole task rests on, so it comes last and it is the one to remember.

**An empty field is a real answer. An invented one is permanent damage.**

A missing rationale is visible to us: we can count it, work around it, go back to the paper. An
invented rationale is invisible: once a plausible reason is written down, nobody downstream can tell
it from a real one. One is a gap; the other is contamination.

So:

- No stated reason → **leave the reasoning empty.** Do not supply the obvious medicinal-chemistry
  explanation, however confident you are.
- No supporting words → **leave the field empty.** Every claim needs a quote, and a quote must be
  text actually in the paper, copied exactly.
- Values not established from the printed page → **unverifiable**, not a guess.
- The paper contradicts itself → **record what it says and flag it.** Use `ambiguous` and explain in
  `note`. Do not pick the reading you find more plausible and present it as the paper's.
- You cannot tell which of two compounds is the parent → say so (`before_inferred`,
  `ambiguous`) rather than choosing silently.
- The rules do not seem to fit the paper → record what the paper supports, explain the difficulty
  in `note`, and move on. `EXTRACTION_INSTRUCTIONS.md` §11 covers this.

We would genuinely rather receive a short, sparse, true record than a full and partly imagined one.
Nothing in how your work is assessed rewards filling space, and a sparse paper is far more often the
paper's fault than yours.
