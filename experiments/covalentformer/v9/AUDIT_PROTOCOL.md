# Audit protocol: how much design reasoning is recoverable from the paper?

You are a medicinal chemist. You will work through a set of design decisions taken from published
papers, in two stages, **in order**. Stage A must be finished and written down before you open the
Stage B file. This matters: Stage B contains someone else's earlier interpretation, and if you read
it first we cannot tell your own reading of the paper from an elaboration of theirs.

## Stage A — reconstruct the reasoning from the paper alone

For each episode in your assigned slice of `data/v9_audit/stage_A_packets.json`:

You are given the paper (`paper.body_text`, `paper.caption_text`, `paper.table_rows`,
`paper.experimental_names`) and **the compounds the decision produced** — nothing else. From the
paper alone, recover as much of this hierarchy as the authors actually state:

| level | question it answers |
|---|---|
| `objective` | what property or biological outcome were they trying to improve? |
| `hypothesis` | what molecular or physicochemical characteristic should change to achieve it? |
| `strategy` | what general structural approach should accomplish that? |
| `constraints` | what did they need to preserve while doing it? (list; often multi-objective) |

**Each level you fill needs a verbatim quote from the paper.** Each level you cannot find must be
`null` — and `null` is a finding, not a failure. Do not infer a hypothesis from the fact that a
change was made; that is the error this audit exists to measure.

Two further judgements per level you populate:

- `distinct_from_above`: does this level carry information the level above does not? A "hypothesis"
  that merely restates the objective in other words is **not** distinct. Be strict here — the whole
  question is whether the hierarchy is real or an artefact of our asking for it.
- `specificity`: `property_goal` | `site_specific` | `structural_constraint` |
  `near_deterministic` | `explicit_product` — how tightly does this level, together with the parent
  compound, constrain the product? You do not have structures, so judge from the paper's own
  description; mark `specificity_uncertain: true` where that limits you.

Then, for each pair listed in `pairs_to_assess_for_linkage` (these were drawn at random, not
chosen for quality):

- `intent_pair_link`: `explicit` (the paper ties this pair to this reasoning directly) |
  `paragraph_context` (same paragraph, tie implied) | `series_context` (grouped in a series under
  this reasoning) | `inferred` (you joined it yourself) | `unsupported` (the paper gives no basis
  for attaching this pair to this reasoning).
- `intent_pair_link_quote`: the words that establish the tie, if any.

Also record `intent_class`: `author_stated_intent` (the authors explicitly attribute a design
objective to the modification) | `author_interpretation` (they explain an observed result without
claiming it was the original intention) | `unclear`.

Write Stage A to `data/v9_audit/out/stageA_<your-label>.json` as a list of objects:

```json
{"episode_id": "...", "objective": {"text": "...", "quote": "...", "specificity": "property_goal"},
 "hypothesis": {"text": null, "quote": null},
 "strategy": {"text": "...", "quote": "...", "specificity": "structural_constraint",
              "distinct_from_above": true},
 "constraints": [{"text": "retain selectivity over wild-type", "quote": "..."}],
 "intent_class": "author_stated_intent",
 "links": [{"i": 3, "intent_pair_link": "series_context", "intent_pair_link_quote": "..."}],
 "notes": "anything that did not fit the schema"}
```

## Stage B — now read the earlier extraction and assess it

Only now open `data/v9_audit/stage_B_reveal.json` and find your episodes. For each, compare the
earlier `design_rationale` against what you recovered in Stage A:

- `rationale_supported`: is the earlier rationale actually supported by the paper? `yes` |
  `partly` | `no`.
- `product_leakage`: does the earlier rationale name the group/ring/substituent that was installed?
  `explicit_product` | `near_deterministic` | `none`.
- `levels_lost`: which levels you recovered in Stage A are absent from the earlier rationale.
- `information_added`: anything the earlier extraction captured that you missed — read it fairly,
  it is not a straw man.
- `linkage_verdict`: for the same randomly-drawn pairs, does the earlier extraction's own evidence
  establish the tie? `yes` | `no` | `partly`.

Append Stage B to `data/v9_audit/out/stageB_<your-label>.json`, keyed by `episode_id`.

## Rules

1. Quote, do not paraphrase, in any `quote` field. The quote must appear in the paper text.
2. `null` and `unsupported` are correct answers whenever they are the true ones. An audit that
   finds the previous work fine is a useful result; so is one that finds it thin.
3. Do not look at any other agent's output.
4. If the paper is not a medicinal-chemistry SAR paper at all, say so and move on.
