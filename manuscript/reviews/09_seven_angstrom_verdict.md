# Should we train PocketPair-21k-7A? Scientific-design verdict

Scientific analyst, 2026-11-13. Prompted by the finding that the contact table is capped at 4.0 A
AND that the agent labels share the cap: across 24,381 rows the label sentences make 24,384 residue
citations and **100.00% lie inside the 4 A table**; the labelling brief said "Name only residues that
appear in the contact table you were given."

## Verdict

**Do not train the old-label 7 A model. Re-label first, then train 7 A and 4 A on the new labels,
and run old-label 7 A last as the attribution ablation if it is still cheap.**

The decisive argument, which overrode the team lead's "run it as a cheap ablation": the pocket-vs-
blind ablation already shows the table does not touch the molecule (TC->reference 0.679 vs 0.680),
so changing the table's RADIUS cannot change the molecule either, almost by construction. The run
carries one bit — "does it read the distance column or the row list?" — purchasable far more cheaply
by inference probes. And LoRA SFT over a perfectly consistent label set is exactly the regime where a
pretrained prior loses: 21,279 rows of 100%-consistent counter-evidence will overwrite ChemDFM's
"grow toward X" prior. Predicted old-label result: groundedness ~1.0 trivially, far-citation 0-3%,
TC->reference back at ~0.68.

## The three inference-only probes to run instead

Same 404 val inputs, paired.

**(a) 7 A tables at inference.** Measure far-citation rate and *paired generation identity* against
the 4 A prompt. If the molecules come out identical, the channel is dead and no retrain revives it.

**(b) 4-7 A rows ONLY, near contacts withheld — the sharpest probe.** Pre-registered: McNemar on
"sentence cites >=1 residue", against our measured baseline no-residue rate of 35/404 = 8.7%.
Classify every generation into exactly one bin and record whether cited residues are (i) in the
shown 4-7 A rows, (ii) in the WITHHELD <4 A set, or (iii) neither.

| outcome | what it licenses |
|---|---|
| cites the far rows (i) | the 4 A ceiling is a LABEL artefact, not a capability limit. Re-labelling alone is the intervention. Best outcome. |
| no-residue rate jumps well above 8.7% | a hard distance gate keyed on the distance column. Re-labelling will work; 7 A rows would be ignored rather than misused, confirming the old-label run would have been inert. |
| confabulates (ii) or (iii) | **the dangerous one.** Residues from the withheld <4 A set mean the model infers contacts from ligand+target identity rather than the table — which would mean our groundedness 1.000 measures COPYING, not grounding. Residues in neither mean a target-name prior (ChemDFM knows the famous hinge Met / catalytic Lys of common kinases). |

**Disambiguator, same run: scrambled target name with the true table.** If citations survive the
scramble they come from the table; if they survive table truncation they come from the name.

**(c) Counterfactual injection as a DISTANCE LADDER**, not a single point: the same fabricated
residue injected at 3.0 / 3.9 / 4.5 / 5.5 / 7.0 A across matched inputs, turning an uninterpretable
null into a citation-vs-distance curve whose in-distribution end is its own positive control. Two
format precautions, because "the row looked malformed" is a real confound: render injected rows with
the same renderer, and populate angle and interaction-type fields to mirror the field-occupancy
distribution of genuine rows *at that distance* (an undefined angle is itself a distance cue). Add an
**identity-swap control** — rename a real row's residue, leaving distance and geometry intact — to
confirm the model reads row content rather than row position.

## Metrics: the trap, and the replacements

At 7 A, groundedness inflates twice over: the numerator gets easier AND **the chance floor rises with
table size** — our 0.045-vs-0.044 random-table control is calibrated to a ~4 A row count and will
drift to perhaps 0.10-0.15 at 7 A. Every groundedness figure must be floor-corrected,
`(obs - floor) / (1 - floor)`, with the floor recomputed per radius. Then supplement:

- **shell-stratified citation enrichment** — bin cited residues by true distance (<4, 4-5, 5-7),
  divide by how many residues were AVAILABLE in each shell. Radius-invariant, and it is the quantity
  the whole question is about.
- **fixed-4 A evaluation table** — score every model's citations against the same 4 A ground truth
  regardless of prompt width, plus **far-citation precision**: of citations beyond 4 A, what share
  are real-but-far versus wholly hallucinated. This distinguishes "grew its horizon" from "started
  making things up".
- **directional growth** — the only molecular rather than textual measure, in two tiers:
  - **Tier 1, input geometry only, "reachability consistency"** (available today): from the
    attachment atom in the MCS changed set, does the cited residue lie within the free-space cone at
    that exit vector and within the added fragment's maximum extent. This is an OPPORTUNITY metric,
    not a growth metric, and must be named that way. If citations are uncorrelated or
    anti-correlated with reachability, the model is convicted with no cofolding at all.
  - **Tier 2, "contact formation"** (the publishable claim, needs the analogue pose): do the added
    fragment's atoms come within 4 A of the cited residue in the ANALOGUE complex. Methodological
    condition: **re-cofold the input with the same pipeline** — never compare a crystal input to a
    predicted analogue, or pose error confounds growth. Scope to rows where heavy atoms changed
    (~57% of 404, ~230 rows) with >=1 residue cited, and compute the same measure for a random cited
    residue and for the nearest residue, fragment-size-matched, as the null.
