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
- `probe_8` n=8 — load-separation probe slice, prompt-length octiles -- a TIMING measurement, never a scientific result

## Unobtainable (never a zero)

- **series_recovery**: No series field exists in the authoritative panel. Series-level recovery is UNOBTAINABLE and must never render as 0.
- **same_target_recovery**: target_chembl_id, target, assay_id and uniprot are each present on 0 of 381 queries: there is no attribution to group by.

## ESTABLISHED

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

### seed_determinism  (training_optimization)

The decode path is seed-deterministic: two independent runs over the same 8 queries produced byte-identical generations, differing only in wall clock.

- population: `probe_8` n=8
- source: `data/LOAD_SEPARATION_probe_M3R.json`
- denominator 8 | parse policy not_applicable | fingerprint not_applicable | budget not_applicable
- Measured on task M3-R at a 256-token budget.
- This is the property per-attempt reseeding buys and exactly what batching destroys; it is why batched equivalence was declined rather than tuned.

### backbone_load  (training_optimization)

Model load is 22-23 s, 2.5% of wall, so backbone residency across shards is not worth restructuring the write loop: 60 loads total 0.38 GPU-hours.

- population: `probe_8` n=8
- source: `data/LOAD_SEPARATION_probe_M3R.json`
- denominator 8 | parse policy not_applicable | fingerprint not_applicable | budget not_applicable
- WARM page cache. buff/cache was 33 G against a 28 G backbone and a sibling shard had just read the same file. Warm IS the campaign's operating condition for 58 of 60 loads; a COLD first load is NOT measured and may be far larger (331 s on the V100).


## EXPLORATORY

### exposure_unexposed_split  (baseline_comparison)

On contamination-free references the arms are mutually indistinguishable: every paired publication-clustered interval spans zero.

- population: `e2dev_360` n=360
- source: `data/baselines/E2DEV_EXPOSURE_STRATIFIED_RECOVERY.json`
- denominator {'unexposed': 360, 'exposed': 44, 'all': 381} | parse policy not_recorded | fingerprint recorded upstream in E2DEV_EXPOSURE_SPLIT.json | budget not_applicable
- EXPLORATORY because our own training population overlaps the same published corpus at 11.4% (415 of 3,647 pairs); only the chain to the EVALUATION distinguishes the arms, and ours does not reach either panel (0 of 1,379).
- The claim level is PUBLISHED-CORPUS OVERLAP, never verified checkpoint membership: that prior ships no pair list.
- The unexposed subset is a LOWER BOUND on contamination removal, not a clean room -- an arm may be exposed through a source we cannot see.

### scaffold_strata  (benchmark_construction)

Scaffold Hit@K must never be reported as a single number: the aggregate column ranks a trained arm and DrugAssist first while they recover 15 and 2 of 381, because 85% of trivial-pass queries are hit by every arm.

- population: `e2dev_381` n=381
- source: `data/baselines/E2DEV_SCAFFOLD_STRATA.json`
- denominator 381 | parse policy not_applicable | fingerprint Morgan r=2, 2048 bits, chirality ON (similarity only, never scaffolds) | budget {'1': {'all': [57, 381], 'trivial_pass': [55, 185], 'changing': [2, 196], 'novel': [2, 256]}, '5': {'all': [148, 381], 'trivial_pass': [142, 185], 'changing': [6, 196], 'novel': [8, 256]}, '10': {'all': [173, 381], 'trivial_pass': [159, 185], 'changing': [14, 196], 'novel': [18, 256]}, '25': {'cell_status': 'UNAVAILABLE', 'reason': 'budget is K=10; K=25 was never generated'}, '50': {'cell_status': 'UNAVAILABLE', 'reason': 'budget is K=10; K=50 was never generated'}}
- The NOVEL stratum is parent-copy-proof BY CONSTRUCTION and is the only column that tracks recovery.
- Per-stratum counts are small; no ranking is claimed from them.


## HYPOTHESES AWAITING EXPERIMENTS

### reasoning_improves_design  (reasoning_quality)

Whether reasoning improves molecular design is NOT established. On contamination-free references five arms sit within 2.2 points and one of them is an untrained frozen backbone.

- population: `e2dev_360` n=360
- source: `NONE -- no experiment has produced this`
- denominator not_recorded | parse policy not_recorded | fingerprint not_recorded | budget not_recorded
- The objective-derangement experiment is the test and is eligible for M1, M2, M3-R and M3-M only; mol2mol, both rule arms and P-XY are structurally ineligible because they never receive an objective.
- A real-vs-real same-objective different-seed replicate is REQUIRED as the floor: without it a real-vs-deranged difference has no bar at all.
- The shuffled-QUERY control passes for every arm and hardest for a GOAL-BLIND one, so it measures parent-anchoring and NOT objective-conditioning.

### capped_exposure_control  (dataset_scale)

Whether the 512-episode cap limited the trained arms is not established.

- population: `e2dev_381` n=381
- source: `NONE -- no experiment has produced this`
- denominator not_recorded | parse policy not_recorded | fingerprint not_recorded | budget not_recorded
- The matched evidence inside a single arm points the other way: M1's exposure doubled between its selected and next checkpoint (432 -> 849 records, 419 -> 805 products) and held-out loss got WORSE, 0.2370 -> 0.2410.
- A fresh-data learning curve is the experiment; the 12,489-record archive is an untested extrapolation, not a demonstrated cause.


## GAPS -- visible now rather than at handover

- contract_installed: provenance field 'parse_policy' not recorded in E2DEV_M0Y_VS_M1_FULL381.json
- exposure_unexposed_split: provenance field 'parse_policy' not recorded in E2DEV_EXPOSURE_STRATIFIED_RECOVERY.json
