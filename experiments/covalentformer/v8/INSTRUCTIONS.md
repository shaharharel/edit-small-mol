# Recovering design reasoning — v8

You are reading a medicinal-chemistry paper. You are given compound pairs taken from it: a
starting compound, an analogue the authors made, and the measured potency change. The structures
and the numbers are already verified.

For each pair, answer **why the change was made** — in two separate fields, because they are for
two different purposes and mixing them ruins both.

---

## `rationale_prospective` — the one that gets trained on

Write the reason **as a designer who is about to make this molecule and has not yet made it.**

A chemist reading only the starting compound and its binding site should be able to act on it.
That reader does not have the paper. So this field must contain **nothing that only a reader of
this paper could know**:

| not allowed | why | instead |
|---|---|---|
| `compound 12`, `analogue 5a`, `R1`, `the racemate` | the reader has no numbering | name the group: "the 4-methoxyphenyl" |
| `IC50 improved 30-fold`, `t½ 4.2 h`, `180 nM` | the molecule does not exist yet, so it has no measurement | say what the change is *for*: "to raise metabolic stability" |

**Properties of the STARTING compound are allowed.** `MW 722`, `cLogP 5.4`, a count of rotatable
bonds — these are computable from the hit, so a model has them at inference. "Cut the tyrosine
core back to glycine, removing a metabolically labile sulfonate and a large slice of weight and
lipophilicity" is a good rationale. What is forbidden is a measurement of a molecule that does
not exist yet: assay readouts, fold-changes, half-lives.
| `the authors found`, `they showed`, `in this series`, `as reported` | you are the designer, not a commentator | say it in your own voice: "block the site of oxidation" |
| `resulted in`, `led to`, `improved`, `abolished` | that is an outcome, and outcomes are not yet known | state the intent: "intended to improve" |
| `Table 3`, `Figure 2` | the reader has no tables | drop it |

**Present tense, intent only, at most 3 sentences and 60 words.** Say what is changed and what
property or interaction the change is meant to affect.

**CHANGE 1 — DO NOT INVENT THE HYPOTHESIS.** An earlier version of this brief required "the
hypothesis joining them", and that one clause produced the single biggest defect in the round:
when a paper states no mechanism, labellers supplied one, and ~58% of rationales ended up
committing to no mechanism for the specific edit while *sounding* as though they did. The giveaway
phrasing is "walk / scan / step / vary X ... to find which position the pocket prefers", and the
invented part is usually the list of dimensions, which is back-derived from the results.

So: **if the paper does not state why this edit should work, do not supply a reason.** Write what
the designer is varying and set `probe_only: true`. An honest exploratory rationale is worth more
to us than a fluent invented mechanism, and we do not penalise it.

  Honest (probe_only: true): *"Step the chain length up one carbon at a time along this exit
  vector."*
  Invented (do not write this): *"Step the chain length up one carbon at a time to find how long
  a lipophilic tail that exit vector wants, since reach into the channel governs potency."*
  — the second clause is not in the paper; it is the result, restated as a plan.

**CHANGE 2 — NOTHING ABOUT THE MOLECULE YOU ARE PROPOSING.** The model sees a contact table for
the STARTING molecule only. It never sees the analogue's pose. So a claim about where the new
group sits, what it touches, or how it binds is unusable even when the paper proves it by X-ray:
that structure was solved after the molecule was made.

  Forbidden: *"...where the fluorine sits against a backbone carbonyl of the adjacent loop."*
  Allowed:   *"...to place a small electron-withdrawing group next to the anilide N-H."*
  Also forbidden: a premise that only making the analogue could establish, e.g. *"a para
  substituent is disfavoured"* written as the reason for removing a para substituent.

Good: *"Replace the metabolically labile methyl ester with a primary amide to remove the esterase
liability while keeping the hydrogen-bond donor that reaches the hinge."*

Bad: *"The authors replaced the ester of 14 with an amide, which improved microsomal stability
(t½ 12 → 48 min) as shown in Table 2."* — every clause is unusable: attribution, compound label,
measured outcome, table pointer.

**If the paper gives a reason you can only state using a measurement, state the reason without
the measurement.** "Reduce clearance" is worth more to us than "reduce clearance (CL 42 → 11)".
If removing the forbidden material leaves nothing, the paper did not give a design reason —
use `no_reason_in_paper`.

---

## `evidence` — kept for provenance, never trained on

Here you **may and should** keep everything the first field forbids.

```json
"evidence": {
  "quote": "<verbatim span from the paper, character for character>",
  "authors_specifics": "<the numbers, labels, outcomes and attributions, in the authors' terms>"
}
```

The quote must be copyable from `paper_text` exactly. This field is how we check the first one
is not invented, so a `rationale_prospective` whose chemistry is absent from the quote is a defect
even though the quote itself is not trained on.

---

## The three fields v7 could not express

v7 told you the direction was verified and to take it as given. That was wrong about roughly one
pair in six. Say so instead:

* **`direction_wrong: true`** — the authors went from the *analogue* to the *starting compound*,
  not the way round we show it. Still fill in the rationale, for the correct direction.
* **`not_a_design_pair: true`** — these two are parallel members of one series (`7a` and `7b`
  side by side in a table), with no before and after between them. Any "reason for the change"
  would be an invention. Leave the rationale empty.
* **`no_reason_in_paper: true`** — the paper reports the analogue without saying what it was for.
  Common and correct: about one pair in four. Leave the rationale empty.

---

## `hypothesis_contradicted` — added after the first extraction batch

A real failure of the two-field design, found by an extractor on `112213-10`:

> *"…would be expected to enhance the H-bond donating capacity of the amide N−H, **although in
> this example the N−H does not appear to be specifically involved in drug−target
> interactions**."*

The prospective field can only carry the hypothesis. The clause saying the hypothesis *does not
hold here* is an outcome, so stripping it leaves us training on reasoning the paper itself marks
as inoperative. The constraint does not merely lose information there — **it inverts the lesson.**
Same on `10293-00`, where the forward hypothesis ("the free acid should be better, since the
natural substrates are metabolised as carboxylates") survives into the trainable field while the
paper's actual finding is the opposite.

So set **`hypothesis_contradicted: true`** whenever the paper's own data refutes the reasoning you
just wrote. Keep the rationale prospective — a designer genuinely does not know the outcome yet —
but flag it, so training can down-weight or exclude reasoning that did not survive contact with
data. Put the refuting clause in `evidence.authors_specifics`.

This is not an opt-out. The pair still has a rationale and still counts.

## `series_rule` — added after the first two extraction batches

Both extractors hit the same wall from different directions: a large share of the real design
knowledge in these papers is **comparative**, and v8's prospective voice had nowhere to put it.

> `47494-05` — *"a methyl group adjacent to the pyrazole nitrogen was found to produce a profound
> effect on potency (69 vs 71)"*. Strip the attribution, the labels and the magnitude and nothing
> is left. Yet "a methyl ortho to the pyrazole nitrogen matters a lot here" is exactly what a
> designer wants.
>
> `58879`, six racemate-to-enantiomer pairs — *"significant increases in intrinsic activity at
> SERT were observed for compounds with (R)-configuration… approximately an order of magnitude"*.
> The usable knowledge is "resolve the linker alcohol: the transporter is stereoselective, the
> receptors are not". That is prospectively actionable, but it exists only as a measured ratio.
>
> `11606`, 12 of 12 opted out — the rule is a ratio of two assays (cytotoxicity over MIC):
> *"An ideal target compound might contain the cytotoxicity profile of the N-1 ethyl series, but
> the antibacterial activity of the N-1 cyclopropyl group."*

These are **SAR rules**, not pair rationales, and a rule can be stated prospectively without its
numbers. So add:

```json
"series_rule": "<the transferable rule, in a designer's voice, NO measurements>"
```

Rules for it, same as the prospective field: no labels, no values, no attribution, no outcomes.
The checker enforces that. Say the DIRECTION and the SITE and leave the magnitude out —
"a methyl ortho to the pyrazole nitrogen strongly affects potency in this chemotype" is allowed;
"worth 1.3 log units" is not.

Use it when the knowledge is a comparison across compounds rather than a reason for one change.
It may be filled even when `rationale_prospective` is empty and the pair is an opt-out — that is
the point: `11606` had no per-pair design reason but a clear series-level rule, and we were
discarding it.

## `applies_to` and `covers`

`this pair` when the reasoning is specific to this transformation; `series` when the authors give
it for a group that includes this pair. When several pairs share one series reasoning, repeat the
`rationale_prospective` **verbatim** and give the identical `covers` list — one statement written
once, not re-worded per pair.

---

## One answer per pair

```json
{"pair_id": "...", "rationale_prospective": "...", "evidence": {"quote": "...", "authors_specifics": "..."},
 "applies_to": "series", "covers": ["7a","7b"],
 "direction_wrong": false, "not_a_design_pair": false, "no_reason_in_paper": false}
```

Run `check_submission.py` before sending. It rejects any `rationale_prospective` containing
forbidden material, so a row that fails is a row to rewrite, not an opinion to argue with.

---

## CHANGE 3 — one sentence, one transformation

A `rationale_prospective` describes **one chemical change**. If you find yourself writing the same
sentence for pairs that make *different* changes, that sentence is a statement about the series,
not about any pair — put it in `series_rule` and leave `rationale_prospective` empty with
`probe_only: true`.

The distinction is not "how many pairs share the sentence", it is "do those pairs share the edit":

| shape | example from the last round | verdict |
|---|---|---|
| same edit, many scaffolds | `15117`: acylate the zinc-binding sulfonamide, across 12 different scaffolds | **KEEP as a pair rationale.** This is the most valuable pattern we have: it teaches that the reason is scaffold-independent. |
| different edits, one sentence | `126834`: "walk a substituent around the ortho, meta and para positions" over 11 different substituent/position combinations | **series_rule.** One sentence cannot be the reason for 11 distinct edits. |

In the last round **73% of shared-rationale rows were series statements filed as pair rationales**
(24 groups / 86 rows, against 7 groups / 32 rows of genuine scaffold generalisation). The checker
now tests this automatically by comparing the actual fragment change of every pair that shares a
rationale, so a misfiled sentence will come back to you.

## CHANGE 4 — `series_rule` is not optional, and it is not a restatement

It is the most useful field in the round. `11606` opted out of all 12 pairs and still contributed
two transferable principles — *"at N-1 of a fluoroquinolone a cyclopropyl raises mammalian-cell
cytotoxicity while adding little antibacterial potency over an ethyl, so ethyl gives the wider
margin"* — knowledge that would have been lost entirely.

Write a `series_rule` **whenever the paper states a principle**, including on pairs you opt out of.
57 of 206 series_rules in the last round sat on otherwise-opted-out pairs; that is the field
working as intended, not a labelling error.

What it must NOT be: the pair's own change with "in this series" bolted on. If your `series_rule`
would still be true with the specific substituents swapped for any others, it is a principle. If
it names this pair's exact groups and nothing more, it is a restatement — drop it.

## New field

`probe_only` (boolean, default false) — true when the rationale says what is being varied but the
paper gives no mechanism for why. Set it rather than inventing a reason. We train on these
differently; we do not discard them.

## CHANGE 5 — opt out when no design step happened, not when the paper is a review

Extractors in the trial round split on this, and both readings followed the brief as written, so
the brief was underspecified. Some opted out of every pair in a review (12/12 on one paper, 7/7 and
5/5 on two others); another opted out of none, because the review narrated each pair directionally
and three pairs carried a design reason from the primary work. Both were defensible. The rule:

**The question is whether a design step occurred, not who is reporting it.**

| the paper shows | verdict |
|---|---|
| a review NARRATES a specific directional decision from primary work — "the acetyl was replaced by an alcohol to remove the plasma-enzyme liability" | **a rationale.** The design step happened; the review is reporting it secondhand. Note the secondhand provenance, but write the row. |
| a review TABULATES other groups' compounds so they can be compared — positional isomers from one substituent table, two natural products co-isolated from the same plant, first- and second-eluted diastereomers from one column | **`not_a_design_pair`.** Nobody derived one from the other. The knowledge goes to `series_rule`. |

A review that gives no reason for a step that did happen is still `probe_only`, not an opt-out —
say what was varied and set the flag. Opting out of a real design step because the source is a
review throws the step away; writing a rationale for a parallel table row invents a decision
nobody made. Both are errors, in opposite directions.

### The test that decides it

Two extractors in the trial round converged on the same question from different papers, and it is
sharper than the review/primary distinction:

> **Is the second compound an elaboration of the first, or another cell of an enumerated matrix?**

An elaboration is a design pair. A matrix cell is not — even when the text narrates it with a verb
("the addition of meta-chloro…"), because that verb is the writer's arithmetic on two table rows,
not a decision anyone took. A patent's R-group table is a matrix even when a review walks through
it.

The same shape resolves differently depending on whether the step is stated:

| shape | verdict |
|---|---|
| a substituent scan hung off its own named parent, where the authors say so — "the 7-substituted phenylquinoline of **25** was maintained, while substituents on the C ring were further modified" | **design pair**, `probe_only` if no mechanism is given |
| the same scan where nobody states the step and the members are only compared with each other | **`not_a_design_pair`**; the knowledge goes to `series_rule` |
| two cells of one parallel matrix made in a single step from a shared intermediate | **`not_a_design_pair`** — neither is the parent of the other |
| an ester and its parent acid | **design pair**: the ester is necessarily made from the acid, so derivation is chemically forced |
| first- and second-eluted diastereomers from one column; two natural products co-isolated from one plant; E and Z isomers separated from one pot | **`not_a_design_pair`** |

Put briefly: **hub-and-spoke from a scan's own parent is a design pair; sibling-to-sibling inside
one parallel table is not.** Where derivation is chemically necessary, or explicitly attached to a
named parent, write the row. Narrative sequencing alone is not enough.

### CHANGE 3, amended: a probe rationale is never empty

The earlier wording said to leave the rationale empty when one sentence covers many different
edits. That contradicts the submission rule `rationale iff not (empty / not_a_design_pair /
no_reason_in_paper)`: an empty rationale with no opt-out flag is a failure, so a labeller
following that wording cannot pass the checker. An extractor hit this, read the checker, and did
the right thing. The checker is correct; the wording was not.

**What to do instead.** One sentence covering eleven different substituents is a series statement,
so it does not become eleven pair rationales. Write each pair its own one-edit sentence naming its
own substituent, set `probe_only: true` on each, and put the screen's logic in `series_rule` —
shared across the rows, since that is the level it is actually true at.

```
  paper says: "an extensive substituent screen at the 7-position of 4"
  WRONG  rationale_prospective: ""                       <- fails the gate
  WRONG  the same screen sentence copied onto all 11     <- one sentence, eleven edits
  RIGHT  rationale_prospective: "Replace the 7-H with a methyl to test whether the
                                 pocket tolerates small alkyl bulk at that position."
         probe_only: true
         series_rule: "The 7-position tolerates a substituent scan; size rather than
                       electronics discriminates in this chemotype."
```

Leave the rationale empty ONLY when you are also setting `not_a_design_pair` or
`no_reason_in_paper`. Those two flags are the only licence for an empty rationale.

### `paper_text` may be abridged — say so, do not paper over it

23 of 100 trial papers carry `[... text omitted ...]` markers, 446 in total, up to 37 in one file,
sometimes cutting a sentence mid-word and in at least one case removing the clause that explained
the SAR. It does not track paper length — the longest paper in the set is intact — so the cause is
not yet known and you cannot predict which files are affected.

This matters because it biases you toward `probe_only` and `no_reason_in_paper`: a reason you
cannot see reads exactly like a reason that was never given. If the text near a pair is cut, say
so in `authors_specifics` rather than concluding the paper states no reason. A verdict of "no
reason" on an abridged passage is a measurement of our pipeline, not of the paper.
