# Twelve records read by hand

2026-12-25. Companion to `INSPECTION_SAMPLE.json`, which holds the records themselves.
The slots were fixed in advance (`manifest.INSPECTION_SLOTS`) to span both engines, full
and missing fields, repeated objectives, shared chemistry, unsuccessful attempts and
ambiguous attribution; the record filling each slot is picked by a seeded stable rank, so
this is a reproducible sample and not a curated one. Everything below is what I read in
the rows, not a summary of the aggregate statistics.

## Two things that came out of this reading and changed the code

### 1. PROXY_FILTERED admits pairs that are not matched pairs at all

Slot `gpt_missing_strategy` returned **doc_109660**, which is **inside PROXY_FILTERED**:

| field | value |
|---|---|
| X | `COc1cc(N2CCCC2)c(OC)cc1/C=C1/NC(=O)NC1=O` |
| Y | `CC(=O)c1cc2c(cc1NC(=O)CCC(=O)O)OCO2` |
| G | "Find similar compounds to help understand structure–activity relationships for lead optimization." |
| H | "Molecules with similar physicochemical properties are assumed to have similar biological activity." |
| S | *(absent)* |

The two molecules share no common core. One is a methoxy-pyrrolidinyl benzylidene
hydantoin; the other is an acetyl benzodioxole with a succinamic acid chain. There is no
edit that takes the first to the second. The objective is a similarity-search objective
and the hypothesis is the *generic similar-property principle* — not a claim about this
molecule, this target or this edit.

What makes this a finding rather than a curiosity is that **nothing in the extraction's
own evidence columns marks it.** `relationship_type` is `sar_comparison`, `parent_basis`
is `stated_series_parent`, `direction_basis` is `explicit_design_progression`,
`intent_class` is `author_stated_intent`, `ambiguous` is False. Every proxy predicate I
have passes it. A model trained on this row is being asked to produce an unrelated
molecule from an objective that contains no information about it.

I did not remove it or anything like it. A low parent–product similarity is **not** by
itself an error — a scaffold hop is a real design move and this corpus records them, and
the project's established gate for literature SAR pairs is Tanimoto *together with* a
potency delta, not Tanimoto alone. Instead I added `panels.shared_core_report`, which
measures the rate over PROXY_FILTERED and writes it to `SHARED_CORE.json`, so a consumer
who wants a matched-pair gate adds one knowingly. The report is marked
`provenance: found by hand inspection, not by any predicate in this package`.

### 2. "never_ran" was conflating an absent detector with a detector that did not run

Slot `unit_contradiction_never_ran` returned **doc_89982**, a GPT record. It is labelled
`never_ran` — but the GPT arm has **no `unit_self_contradiction` column at all**. That
label was being applied to all 83,598 GPT rows plus the 361 Claude rows where the
detector exists and did not fire, under one name.

That is the same mistake as reviewer item 1 at a smaller scale: an **absent column is a
coverage gap, not a population of nulls**, and reporting one number for both makes the
gap invisible. The state is now four-valued — `absent_detector` (GPT, no column),
`never_ran` (Claude, NaN), `did_not_fire`, `fired`. The three-state contract the user
accepted is preserved inside the arm that actually has the detector.

## What the other ten records showed

**`claude_full` — doc_21063.** The best record in the sample, and worth keeping as the
shape to aim for. Parent basis `explicit_reference`, direction
`explicit_design_progression`, hypothesis role `design_motivation`, not ambiguous. The
hypothesis is structurally specific — it names Ser-280 and the equivalent gatekeeper
Thr-106 of p38 — and the strategy states the edit *class* ("replacing the ring directed
into it with other aromatic rings") without naming the product. The pair carries two
outcomes, one with `objective_met` False. Edit: 2-pyridyl → 2-thiazolyl. Nothing here
needs the product to be guessable from the objective.

**`gpt_full` — doc_130249.** Filtered out of BROAD as `ambiguous`, correctly. The
hypothesis is a *binding-mode observation* — "the binding-mode analysis found unoccupied
space adjacent to the benzimidazole ring in HDAC1" — not a prediction about the edit; the
strategy is generic ("Explore substitutions on the core and optimize the zinc-binding
portion"). The actual edit is N-benzylation with a 3-bromobenzyl group, which the
strategy does not describe. This is the common GPT shape: a true statement about the
protein attached to an edit it does not explain.

**`repeated_objective` — doc_110837.** The objective is two words: **"Improve potency."**
Repeated across several episodes of the paper. The hypothesis is specific (displace W317,
accept a hydrogen bond from H479) but the edit is a wholesale ring change —
isopropyl-ester anilide to a benzyl imidazole — while the strategy says only "Limit
conformational flexibility." Excluded from BROAD as ambiguous. A two-word objective
repeated across a paper is exactly the prompt-group collapse the fanout report is for:
these rows are not independent examples however many times they appear.

**`shared_chemistry` — doc_12355 (Claude).** A parent shared by more than one
publication. Notable for something in the supervision target itself: the hypothesis text
**carries its own hedge** — *"The authors state this as a possibility, not an established
mechanism."* The GPT arm does not write hedges into the field; it states the claim. So a
model trained on both arms sees two different registers in the same field, and the
epistemic marker is a *token pattern correlated with the extraction engine*. Flagged
because the project already has a finding that a hedge instruction failed its gate by
deleting substance; here the hedge survived into the shipped text and becomes an
engine-identifying feature. It is not answer leakage and I have not removed it.

**`unsuccessful_attempt` — doc_128857 (Claude).** `objective_met` False on its only
outcome, and it is **in PROXY_FILTERED** — the negative result is retained, not
translated. Objective "Enhance potency against FXIIa", hypothesis about S1/S1-β subpocket
occupancy, strategy "Put a larger, fused two-ring system in place of the single ring that
reaches loop-A", and the edit does exactly that (benzamide → benzodioxine-fused). The
plan is sound, well stated, and the compound did not deliver. This is the record type the
G-versus-O separation exists to protect, and it survived.

**`no_outcome` — doc_12565.** Zero outcome records, and `product_smiles` is **empty** —
there is no product. Excluded by `no_product_structure`. The objective reads as a plan to
*test* ("Directly test the activity of the activated 8-aza analogue against HIV-1
recombinant reverse transcriptase"), not to design. Correct exclusion, and the reason
recorded is the right one.

**`ambiguous_attribution` — doc_16024.** No hypothesis and no strategy, `ambiguous` True,
three outcomes. The edit is large and goes in two directions at once: the carboxylic acid
becomes an amide to a tetrahydroisoquinoline and an azidomethyl appears. Excluded. The
objective — "Broaden C-terminal structural modifications and investigate opioid receptor
interactions across a range of size, orientation, charge, and hydrogen-bonding character"
— is a *series* objective, which is consistent with the project's finding that this
literature reasons about series rather than pairs.

**`series_intent` — doc_17634.** A series-level rationale applied to one member, tagged
`series_intent` and kept in PROXY_FILTERED with the tag rather than dropped. The strategy
names the position ("substitution at the phenyl meta position") and the edit is a
meta-phenoxy; the hypothesis is hedged with "might". The disclosure proxy marks
`edit: True` here, which is right — the strategy does name the site — and that is
precisely why the edit flag routes results to a separate stratum instead of excluding the
row.

**`quarantined` — doc_48538.** A record quarantined for a confirmed identity defect, and
independently a textbook retrospective: the objective is **empty**, `intent_class` is
`author_interpretation`, `relationship_type` is null, and the hypothesis is
*"The loss of activity may reflect loss of the parent NH hydrogen bond to Asp2195 or a
steric clash with the protein."* That is an explanation written after seeing the result.
Two independent mechanisms filtered it out, which is the behaviour I want to see.

## What I would not conclude from this sample

Twelve records cannot support a rate for anything. Every slot that found a defect found
it in a record the pipeline had **already** excluded, except doc_109660 — and that single
exception is the one worth acting on, which is why it became a measurement rather than a
note. The sample was also chosen to over-represent edge cases by construction, so the
impression it gives of how often fields are missing is not the corpus's.

The `AUDITED` view has **12 rows, all GPT and none Claude.** That is not a statement about
Claude's quality: the W4 adjudication sampled GPT-arm readings, so the Claude arm has no
adjudicated rows to contribute. It is an asymmetry in the *audit*, not in the *corpus*,
and any comparison drawn across engines on AUDITED would be measuring which arm got read
by humans.
