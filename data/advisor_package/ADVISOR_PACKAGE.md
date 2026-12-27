# Consolidated advisor package

Assembled by rendering committed artifacts. No number here is recomputed; a number with no artifact is a GAP, not a figure.

## Read these first

- **The frozen untrained backbone is doing more analytic work than any trained arm: three apparent trained-arm advantages dissolved against it in a single day. That is a RESULT, not a caveat.**
- **Our own corpus exposure is the LEAST bounded of any arm. ChemDFM v2.0 publishes no cutoff across 12M documents and 30M molecules, where mol2mol's corpus is pinned to ChEMBL 28. A package that reports a baseline's contamination without this sentence is partisan.**

## Populations -- NEVER pooled

- `e2dev_381` n=381 — E2Dev full panel, all queries
- `e2dev_353` n=353 — E2Dev small-molecule subset (28 peptide-scale queries excluded by the approved backbone-bond rule)
- `e2dev_360` n=360 — E2Dev reference-level unexposed subset (23 mixed queries sit in BOTH strata; the query-level rule would give 337)
- `e2dev_337` n=337 — E2Dev strict unexposed subset (query-level rule: any exposed reference marks the whole query exposed)
- `e1dev_46` n=46 — E1Dev panel, all queries
- `frozen_100` n=100 — E2Dev reasoning panel, 100 queries in scope (reasoning-owner's structural-strategy population; parents resolved 381 of 381)
- `probe_8` n=8 — load-separation probe slice, prompt-length octiles -- a TIMING measurement, never a scientific result

## TRAINING-side population (section E) — a SEPARATE namespace, never added to the evaluation five

- status: **PROVISIONAL -- THE PARTITION IS DISPUTED AND IS NOT FINAL**
- proxy-filtered AND complete: train 9659 | validation 1174 | test 1656 | total 12489
- built panel: 9271 rows / 882 publications (9,659 - 177 peptide - 211 monitor-overlap = 9,271)
- **DISPUTE:** Our manifest column and SPLIT_ASSIGNMENT.json agree on all 12,489 rows; the reviewer's parse gives 9,398 / 1,124 / 1,967. EVERY other numeric difference between the two accounts traces to this single cause, so it is one disagreement and not many. Recorded as provisional with the disagreement NAMED, never as settled.
- **TEST SIDE:** COUNTS ONLY, derived from hashes, NEVER SCORED. Test-Full and Test-Clean remain sealed and nothing in this package is derived from them.
- owner: `train-owner (section E)`

## Unobtainable (never a zero)

- **series_recovery**: No series field exists in the authoritative panel. Series-level recovery is UNOBTAINABLE and must never render as 0.
- **same_target_recovery**: target_chembl_id, target, assay_id and uniprot are each present on 0 of 381 queries: there is no attribution to group by.

## ESTABLISHED

### frozen_backbone_parity  (baseline_comparison)

THE HEADLINE RESULT, not a caveat: the frozen UNTRAINED backbone is level with or above both trained arms on independent measurements at K=10 on the full panel. It ties the best scaffold-ALL column, BEATS both trained arms on the parent-copy-proof NOVEL stratum, and is second on same-paper recovery. Training's demonstrated benefit on this panel is a parseable output contract, not better design.

- population: `e2dev_381` n=381
- source: `data/baselines/E2DEV_FULL_TABLE_WITH_M0Y.json`
- denominator 381 | parse policy not_applicable | fingerprint Morgan r=2, 2048 bits, chirality ON | budget {'mol2mol': 50, 'M3': 10, 'M1': 10, 'M0-Y_perm': 50, 'M0-Y_contract': 50, 'rules_frequent': 50}
- **M0-Y frozen: scaffold ALL: 173**  _(extracted from the artifact, not transcribed)_
- **M1 trained: scaffold ALL: 173**  _(extracted from the artifact, not transcribed)_
- **M3 trained: scaffold ALL: 157**  _(extracted from the artifact, not transcribed)_
- **M0-Y frozen: NOVEL: 19**  _(extracted from the artifact, not transcribed)_
- **M1 trained: NOVEL: 18**  _(extracted from the artifact, not transcribed)_
- **M3 trained: NOVEL: 13**  _(extracted from the artifact, not transcribed)_
- **mol2mol: NOVEL: 29**  _(extracted from the artifact, not transcribed)_
- **NOVEL denominator: 256**  _(extracted from the artifact, not transcribed)_
- **series recovery: UNOBTAINABLE**  _(extracted from the artifact, not transcribed)_
- The frozen arm's figures are under the PERMISSIVE policy; its CONTRACT-policy row is near-silence and no zero in it may be characterised.
- mol2mol still leads reference recovery by a wide margin; this finding is about TRAINED-versus-FROZEN, not about who wins the panel.
- Scaffold ALL must never be read alone -- the aggregate rewards conservatism; NOVEL is the parent-copy-proof column and is the one that separates.

### backbone_load  (training_optimization)

Model load is 22-23 s, 2.5% of wall, so backbone residency across shards is not worth restructuring the write loop: 60 loads total 0.38 GPU-hours.

- population: `probe_8` n=8
- source: `data/LOAD_SEPARATION_probe_M3R.json`
- denominator 8 | parse policy not_applicable | fingerprint not_applicable | budget not_applicable
- WARM page cache. buff/cache was 33 G against a 28 G backbone and a sibling shard had just read the same file. Warm IS the campaign's operating condition for 58 of 60 loads; a COLD first load is NOT measured and may be far larger (331 s on the V100).

### contract_installed  (baseline_comparison)

Training installs the output contract: the trained arm emits a closed, parseable product tag where the matched frozen control essentially does not, so its score is parser-invariant while the frozen arm's is not.

- population: `e2dev_381` n=381
- source: `data/baselines/E2DEV_M0Y_VS_M1_FULL381.json`
- denominator 381 | parse policy not_recorded | fingerprint not_applicable | budget not_applicable
- **queries compared: 381**  _(extracted from the artifact, not transcribed)_
- **prompts byte-identical: 381**  _(extracted from the artifact, not transcribed)_
- **M1 molecules, contract policy: 3292**  _(extracted from the artifact, not transcribed)_
- **M0-Y molecules, contract policy: 19**  _(extracted from the artifact, not transcribed)_
- **M0-Y molecules, permissive policy: 3352**  _(extracted from the artifact, not transcribed)_
- **Hit@10 M1 contract: 15**  _(extracted from the artifact, not transcribed)_
- **Hit@10 M0-Y contract: 0**  _(extracted from the artifact, not transcribed)_
- **Hit@10 M0-Y permissive: 17**  _(extracted from the artifact, not transcribed)_
- Closure and molecular validity are DIFFERENT quantities and must be reported as a 2x2, not as two marginal rates that happen to round alike.
- This is an ENGINEERING result about parseability, not a chemistry result.
- ON THE FULL PANEL THE FROZEN ARM OUTSCORES THE TRAINED ONE UNDER RECOVERY: M0-Y permissive beats M1 at K=10 on the figures extracted below. The contract result is about PARSEABILITY and must never be read as a chemistry win.
- M0-Y's contract-policy molecule count is small but NOT zero on 381 queries, so a contract-policy comparison is near-silence rather than silence, and a paired test over it carries almost no population.

### exploration_not_binding  (reasoning_quality)

Exploration is NOT the trained arms' binding constraint: they yield the most unique non-parent molecules and carry the highest internal diversity while sitting below both the frozen arm and mol2mol on recovery. So the remedy is operation specificity, not more search -- which is where reasoning-owner's rationale classes point as well.

- population: `e2dev_381` n=381
- source: `data/baselines/E2DEV_FULL_TABLE_WITH_M0Y.json`
- denominator 381 | parse policy not_applicable | fingerprint Morgan r=2, 2048 bits, chirality ON | budget {'mol2mol': 50, 'M3': 10, 'M1': 10, 'M0-Y_perm': 50, 'M0-Y_contract': 50, 'rules_frequent': 50}
- **M1 unique non-parent (median): 9**  _(extracted from the artifact, not transcribed)_
- **M3 unique non-parent (median): 9**  _(extracted from the artifact, not transcribed)_
- **mol2mol unique non-parent (median): 8**  _(extracted from the artifact, not transcribed)_
- **M1 internal diversity: 0.5917**  _(extracted from the artifact, not transcribed)_
- **mol2mol internal diversity: 0.3736**  _(extracted from the artifact, not transcribed)_
- **M1 references recovered: 15**  _(extracted from the artifact, not transcribed)_
- **mol2mol references recovered: 64**  _(extracted from the artifact, not transcribed)_
- Internal diversity must be read beside parent-copy rate: handing back the input is not exploration.
- The rationale-class share that states a goal and no operation is reasoning-owner's measurement and is cited, never recomputed here.

### seed_determinism  (training_optimization)

The decode path is seed-deterministic: two independent runs over the same 8 queries produced byte-identical generations, differing only in wall clock.

- population: `probe_8` n=8
- source: `data/LOAD_SEPARATION_probe_M3R.json`
- denominator 8 | parse policy not_applicable | fingerprint not_applicable | budget not_applicable
- Measured on task M3-R at a 256-token budget.
- This is the property per-attempt reseeding buys and exactly what batching destroys; it is why batched equivalence was declined rather than tuned.

### structure_cannot_adjudicate  (reasoning_quality)

Structure alone CANNOT adjudicate whether a stated strategy was implemented. A structural rule settles only a small minority of attempts unambiguously and every one of those is a REFUTATION, because a global atom count can refute a claim and never confirm one. NO IMPLEMENTATION RATE EXISTS, and that absence is a finding rather than a gap: a rate computed from refutations alone would be an artefact of what the rule can see.

- population: `frozen_100` n=100
- source: `data/e2dev_reasoning_panel/E2DEV_STRUCTURAL_STRATEGY_100.json`
- denominator 100 | parse policy not_applicable | fingerprint not_applicable | budget not_applicable
- **queries in scope: 100**  _(extracted from the artifact, not transcribed)_
- **claim read from: strategy**  _(extracted from the artifact, not transcribed)_
- **parents resolved: 381 of 381**  _(extracted from the artifact, not transcribed)_
- **arms covered: {'M3': {'also_under_claim_source_both': {'unambiguously_settled': 28, 'verdicts': {'CONSISTENT_NOT_ESTABLISHED': 84, 'CONTRADICTED_UNAMBIGUOUS': 28, 'NOT_DECIDABLE': 769, 'NOT_SETTLED': 58}, 'why_secondary': 'reading hypothesis+strategy scores a DESCRIPTION of the parent as an unfulfilled proposal; reported so the inflation is measured'}, 'arm': 'M3', 'claim_source': 'strategy', 'claim_types_seen': {'nitrogen_introduced': 47, 'ring_count_decrease': 2, 'ring_count_increase': 21, 'saturate_aromatic': 16, 'size_decrease': 4, 'size_increase': 40}, 'examples': {'CONSISTENT_NOT_ESTABLISHED': [{'claims': ['nitrogen_introduced'], 'parent': 'Cc1cc(C)c2c(n1)CN(C(=O)CC1CN(c3ccnc(C(F)(F)F)c3)C1)C2', 'per_claim': {'nitrogen_introduced': True}, 'product': 'Cc1cc(C)c2c(n1)CN(C(=O)CC1CN(c3ccc4nc(C(F)(F)F)ncc4c3)C1)C2', 'query_id': 'e2_2beca5e14cfc9c1d', 'reasoning': 'Lower the side-chain basicity and mask the ring nitrogen with a substituent.'}, {'claims': ['size_increase'], 'parent': 'CC(C)(C)c1cccc(CN[C@H]2CS(=O)(=O)C[C@@H](Cc3ccc4[nH]ccc4c3)[C@@H]2O)c1', 'per_claim': {'size_increase': True}, 'product': 'CC(C)(C)c1cccc(CN[C@H]2CS(=O)(=O)C[C@@H](CNCc3ccc4[nH]ccc4c3)[C@@H]2O)c1', 'query_id': 'e2_a7131b94bca30e68', 'reasoning': 'Extend the P1 position through a flexible linker to reach S3.'}, {'claims': ['size_increase'], 'parent': 'CC(C)(C)c1cccc(CN[C@H]2CS(=O)(=O)C[C@@H](Cc3ccc4[nH]ccc4c3)[C@@H]2O)c1', 'per_claim': {'size_increase': True}, 'product': 'CC(C)(C)c1cccc(CN[C@H]2CS(=O)(=O)C[C@@H](Cn3ccc4cc(C5=CCCC5)ccc43)[C@@H]2O)c1', 'query_id': 'e2_a7131b94bca30e68', 'reasoning': 'Extend one methylene from the bicyclic N-alkyl groups on the P1 residue.'}], 'CONTRADICTED_UNAMBIGUOUS': [{'claims': ['size_increase'], 'parent': 'CC(C)(C)c1cccc(CN[C@H]2CS(=O)(=O)C[C@@H](Cc3ccc4[nH]ccc4c3)[C@@H]2O)c1', 'per_claim': {'size_increase': False}, 'product': 'CC(C)(C)c1cccc(CN[C@H]2CS(=O)(=O)C[C@@H](CCn3cccn3)[C@@H]2O)c1', 'query_id': 'e2_a7131b94bca30e68', 'reasoning': 'Extend the P1 position through a flexible linker to reach S3.'}, {'claims': ['size_increase'], 'parent': 'COC(=O)Nc1ccc(S(=O)(=O)C(C)C)c([C@H]2CCCN2C(=O)[C@H](Nc2ccc3c(c2)C(=O)NCC3)c2ccc(OC)c(OC)c2)c1', 'per_claim': {'size_increase': False}, 'product': 'COC(=O)Nc1ccc(S(=O)(=O)C(C)C)c([C@H]2CCCN2C(=O)[C@@H](NC(=O)c2cc(N)ncc2F)c2ccc(OC)c(OC)c2)c1', 'query_id': 'e2_ae52c85119e728d6', 'reasoning': 'Extend a group from the amide nitrogen toward the conserved water site, using a small bioisostere of the existing linker to keep the size manageable.'}, {'claims': ['saturate_aromatic'], 'parent': 'COc1cc2cc(C#N)ccc2c(OC)c1Oc1cc(N)nc(Nc2ccc(C#N)cc2)n1', 'per_claim': {'saturate_aromatic': False}, 'product': 'COc1cc2cc(C#N)ccc2c(OC)c1Oc1cc(N)nc(Nc2ccc(C#N)cc2)n1', 'query_id': 'e2_0b1ac12bbb90e6d5', 'reasoning': 'Across the entire series, replace the central ring with a saturated bioisostere of it, holding the two flanking rings and the substituents on them fixed.'}]}, 'implementation_rate': None, 'n_attempts_with_reasoning_and_product': 939, 'n_rows_with_unresolved_parent': 0, 'rate_note': 'NO IMPLEMENTATION RATE IS REPORTED, and that is the result rather than a gap. A rate needs a denominator of attempts the instrument can decide in BOTH directions, and a global atom count decides only refutation. CONSISTENT_NOT_ESTABLISHED is not a success and NOT_SETTLED is not a failure; pooling either into a rate would manufacture one.', 'structural_claim_present': 127, 'unambiguously_settled': 19, 'unambiguously_settled_fraction': 0.02023429179978701, 'undecidable_markers': {'activity_property': 23, 'ambiguous_scaffold_referent': 6, 'bioisosterism': 116, 'electronic_property': 13, 'physchem_property': 41, 'vague_position': 462}, 'verdicts': {'CONSISTENT_NOT_ESTABLISHED': 68, 'CONTRADICTED_UNAMBIGUOUS': 19, 'NOT_DECIDABLE': 812, 'NOT_SETTLED': 40}}}**  _(extracted from the artifact, not transcribed)_
- This is reasoning-owner's artifact, CITED not recomputed. The full reasoning tables are their deliverable and appear here as pending columns.
- A chemist reading the sentence against the transformation is what a confirmation would require; a deterministic split would invent a measurement.

### zero_of_36_intervals  (baseline_comparison)

No paired interval separates any trained arm from the untrained backbone on contamination-free references, across every K and every population tested.

- population: `e2dev_360` n=360
- source: `data/baselines/E2DEV_DEP_FOUR_POPULATIONS.json`
- denominator 381 | parse policy not_applicable | fingerprint not_applicable | budget not_recorded
- **paired intervals in the artifact: 36**  _(extracted from the artifact, not transcribed)_
- **intervals EXCLUDING zero: 0**  _(extracted from the artifact, not transcribed)_
- **counting note: counted from the artifact's own lo/hi entries; no interval was recomputed here**  _(extracted from the artifact, not transcribed)_
- spans populations (reported separately, NEVER pooled): e2dev_381=381, e2dev_353=353, e2dev_360=360, e2dev_337=337
- THE 36 ARE NOT INDEPENDENT: four populations are nested subsets and the K values are nested prefixes of one ordered stream, so the family-wise expectation (~1.80 at alpha 0.05) is an UPPER bound on what chance would give and the tests cannot be treated as 36 trials.
- claim_level in the artifact is published_corpus_overlap; checkpoint membership is recorded as UNKNOWN because the prior ships no pair list.


## EXPLORATORY

### exposure_unexposed_split  (baseline_comparison)

On contamination-free references the arms are mutually indistinguishable: every paired publication-clustered interval spans zero.

- population: `e2dev_360` n=360
- source: `data/baselines/E2DEV_EXPOSURE_STRATIFIED_RECOVERY.json`
- denominator {'unexposed': 360, 'exposed': 44, 'all': 381} | parse policy not_recorded | fingerprint recorded upstream in E2DEV_EXPOSURE_SPLIT.json | budget not_applicable
- EXPLORATORY because our own training population overlaps the same published corpus at 11.4% (415 of 3,647 pairs); only the chain to the EVALUATION distinguishes the arms, and ours does not reach either panel (0 of 1,379).
- The claim level is PUBLISHED-CORPUS OVERLAP, never verified checkpoint membership: that prior ships no pair list.
- The unexposed subset is a LOWER BOUND on contamination removal, not a clean room -- an arm may be exposed through a source we cannot see.

### representative_examples  (chemical_examples)

Representative chemical examples are selected by a FROZEN, seeded rule committed before the cases were drawn, so the illustrative case is the MEDIAN of its category rather than a tail. This exists because selecting an example by sorting descending on similarity twice picked a fingerprint-indistinguishable pair and presented it as typical.

- population: `e2dev_381` n=381
- source: `data/baselines/E2DEV_REPRESENTATIVE_EXAMPLES.json`
- denominator not_recorded | parse policy not_applicable | fingerprint not_applicable | budget 10
- **cases: ILLUSTRATIONS_NOT_EVIDENCE**  _(extracted from the artifact, not transcribed)_
- **selection rule: EXAMPLE_SELECTION_RULE.v1.frozen.md**  _(extracted from the artifact, not transcribed)_
- **rule commit: e0ff376**  _(extracted from the artifact, not transcribed)_
- **seed: 20261227**  _(extracted from the artifact, not transcribed)_
- **parent null in the same cell: 0.717**  _(extracted from the artifact, not transcribed)_
- EXPLORATORY: examples illustrate, they do not measure. No rate, ranking or claim may rest on a case.
- The parent null travels in the same cell as any similarity figure, because an arm earns roughly the null simply by returning its input.

### scaffold_strata  (benchmark_construction)

Scaffold Hit@K must never be reported as a single number: the aggregate column ranks a trained arm and DrugAssist first while they recover 15 and 2 of 381, because 85% of trivial-pass queries are hit by every arm.

- population: `e2dev_381` n=381
- source: `data/baselines/E2DEV_SCAFFOLD_STRATA.json`
- denominator 381 | parse policy not_applicable | fingerprint Morgan r=2, 2048 bits, chirality ON (similarity only, never scaffolds) | budget {'1': {'all': [57, 381], 'trivial_pass': [55, 185], 'changing': [2, 196], 'novel': [2, 256]}, '5': {'all': [148, 381], 'trivial_pass': [142, 185], 'changing': [6, 196], 'novel': [8, 256]}, '10': {'all': [173, 381], 'trivial_pass': [159, 185], 'changing': [14, 196], 'novel': [18, 256]}, '25': {'cell_status': 'UNAVAILABLE', 'reason': 'budget is K=10; K=25 was never generated'}, '50': {'cell_status': 'UNAVAILABLE', 'reason': 'budget is K=10; K=50 was never generated'}}
- The NOVEL stratum is parent-copy-proof BY CONSTRUCTION and is the only column that tracks recovery.
- Per-stratum counts are small; no ranking is claimed from them.


## HYPOTHESES AWAITING EXPERIMENTS

### capped_exposure_control  (dataset_scale)

Whether the 512-episode cap limited the trained arms is not established.

- population: `e2dev_381` n=381
- source: `NONE -- no experiment has produced this`
- denominator not_recorded | parse policy not_recorded | fingerprint not_recorded | budget not_recorded
- The matched evidence inside a single arm points the other way: M1's exposure doubled between its selected and next checkpoint (432 -> 849 records, 419 -> 805 products) and held-out loss got WORSE, 0.2370 -> 0.2410.
- A fresh-data learning curve is the experiment; the 12,489-record archive is an untested extrapolation, not a demonstrated cause.

### reasoning_improves_design  (reasoning_quality)

Whether reasoning improves molecular design is NOT established. On contamination-free references five arms sit within 2.2 points and one of them is an untrained frozen backbone.

- population: `e2dev_360` n=360
- source: `NONE -- no experiment has produced this`
- denominator not_recorded | parse policy not_recorded | fingerprint not_recorded | budget not_recorded
- The objective-derangement experiment is the test and is eligible for M1, M2, M3-R and M3-M only; mol2mol, both rule arms and P-XY are structurally ineligible because they never receive an objective.
- A real-vs-real same-objective different-seed replicate is REQUIRED as the floor: without it a real-vs-deranged difference has no bar at all.
- The shuffled-QUERY control passes for every arm and hardest for a GOAL-BLIND one, so it measures parent-anchoring and NOT objective-conditioning.


## Columns PENDING from their owners -- named, not missing, and not computed here

- **C: rationale-class table (goal-vs-operation shares)** (reasoning_quality) — owner `reasoning-owner`: PENDING -- owner's deliverable, not computed here
- **D: strategy-implementation adjudication** (reasoning_quality) — owner `reasoning-owner`: PENDING -- owner's deliverable; the structural-rule finding above is CITED from their committed artifact
- **E: expanded-training curves** (training_optimization) — owner `train-owner`: LIVE, not pending -- M3-R training with resolved budgets, first optimizer updates recorded and a step-0 frozen monitor reproducing the production value to four decimals. Curves hand over when the run reaches its evaluation points.
- **twelve-metric recovery table** (baseline_comparison) — owner `base-owner`: PENDING -- owner's deliverable, not computed here

## GAPS -- visible now rather than at handover

- contract_installed: provenance field 'parse_policy' not recorded in E2DEV_M0Y_VS_M1_FULL381.json
- zero_of_36_intervals: provenance field 'budget' not recorded in E2DEV_DEP_FOUR_POPULATIONS.json
- representative_examples: provenance field 'denominator' not recorded in E2DEV_REPRESENTATIVE_EXAMPLES.json
- exposure_unexposed_split: provenance field 'parse_policy' not recorded in E2DEV_EXPOSURE_STRATIFIED_RECOVERY.json
