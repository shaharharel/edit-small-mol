# SARsmith evaluation metric inventory

Use [the evaluation guide](SARSMITH_EVALUATION.md) for commands. This dictionary covers the unified evaluator and the sealed validation pilot. It does not authorize generation, test evaluation or new judge calls.

## Reading the tables

A row describes one query at the first K scheduled product slots. Invalid, duplicate, parent, truncated and missing attempts consume slots. There is no backfill. K above a stream's declared budget yields no row. An absent query and a missing slot within a scheduled query are different. Summary values average available query values equally. Counts in a method summary are mean counts per query. Binary numerators, available query counts and missingness are in denominators.csv. Count metrics do not acquire an extra division by K. Empty denominators yield missing values except where specified. Portable reference inputs exclude the parent from every reference universe.

* X is the parent. V is the multiset of valid products, including copies of X. U is the set of distinct V excluding X. T is Morgan fingerprint Tanimoto, radius 2, 2,048 bits, chirality enabled. Molecular identity uses RDKit canonical isomeric SMILES with charge, isotopes and stereochemistry preserved. Generation rejects disconnected molecules. Reference salts can remain.
* D, E, S and P are distinct direct, episode, verified series and same-publication reference products. A level without references is unavailable. The scorer never infers series membership from a paper or its prose.
* F maps a molecule to the Murcko scaffold serialized by e2dev_full_table.scaffold, retaining residual stereo and treating an acyclic scaffold as the empty string. This differs from the stereo-stripped split stratifier. G = F(V), including parent copies. A = F(D) minus F(X). C contains the direct products with scaffold in A. L = D minus C.
* B is the set of plan indices touched by a prefix, H is its set of hypothesis indices. A plan can produce multiple products, and a hypothesis can feed multiple plans. Metrics use draws, even when texts repeat. J denotes Jaccard intersection size divided by union size.
* Language-model extraction strips thought and reasoning fields, requires a single unambiguous product tag when tags occur and permits the existing tier-3 sole-candidate fallback. Native methods provide product strings directly. A chemically recovered product does not establish strict format compliance.
* The physical sheet grouping is historical. Some legacy reasoning and recovery fields appear in Generation. The dictionary below groups them by meaning. Query-only, attempt-only and plan-only diagnostics retain their original files. The companion inventory maps every summary field to its actual sheet.

Implementation keys refer to these files and callable names.

- M uses src/sarsmith_eval/scoring/metrics.py score_query and parent_distance_summary, molkey.py and maxtan.py.
- O uses experiments/sarsmith_takeover/evaluation/official.py score and terminal_product_diagnostic.
- V uses experiments/sarsmith_round2/v20_score.py measure, compare and embeddings.
- C uses src/sarsmith_eval/scoring/computational.py attempts, evaluate, plans, reasoning and repetition.
- E uses experiments/covalentformer/v9_3_1/hit_conditioned_edits.py descr.
- S uses structural_strategy_check.py check_one, verify_local_edit.py verify and reasoning_consistency.py classify in that same directory.
- X uses src/sarsmith_eval/report/secondary.py cross_paper and the archived reasoning_specificity, memorization_instruments and source_supervision_quality modules.
- J uses src/sarsmith_eval/report/judge.py, anchors.json and judge_report.py.

Test keys name files under tests/sarsmith_eval. T means test_metrics.py, A means test_maxtan.py, U means test_unified_evaluation.py, J means test_blinded_judge.py. A test key indicates related fixture coverage. R denotes report reconciliation only. A reconciled value verifies output arithmetic, not the biological validity or independent ground truth of the metric. Reproduction instructions follow the tables.

## I. Literature recovery

| Metric | Formula or definition | Within-query denominator or scope | Source | Tests |
|---|---|---|---|---|
| hit_D hit_E hit_S hit_P | Indicator that U intersects the named reference set | Query with that set present | M C | T U |
| recall_D recall_E recall_S recall_P | Number of distinct references recovered in U divided by reference count | Named reference set | M C | T U |
| episode_only | Episode hit and direct miss | Both D and E present | M | T |
| series_only | Series hit and direct miss | Both D and S present | M | T |
| paper_only | Paper hit and miss at S when available, otherwise E | P plus at least one intermediate level | M | T |
| scaffold | Indicator that G intersects F(D). A parent copy can count | Query with D | O | R |
| novel_scaffold | Indicator that G intersects A | A nonempty | O | R |
| alternative_scaffold_recall | Number of distinct recovered alternative scaffolds divided by size of A | A nonempty | O | R |
| distinct_alt_recovered | Size of G intersect A. Zero when no eligible scaffold | Query with D | O | R |
| exact_change change_hit | Identical indicators that U intersects C | C nonempty | O V | R |
| exact_change_recall change_recall | Number of distinct C recovered in U divided by size of C | C nonempty | O V | R |
| retain_hit | Indicator that U intersects L | L nonempty | V | R |
| retain_recall | Number of distinct L recovered in U divided by size of L | L nonempty | V | R |
| reference_counts recovered_D recovered_E recovered_S recovered_P | Reference size map and sorted exact intersection arrays. Cached legacy rows may omit S arrays | Per available level, queries.jsonl | O C | T |
| direct_strata | Per direct reference, parent similarity bin, retained or changed Murcko scaffold and recovery indicator | Each distinct D, queries.jsonl | O | R |

## II. Molecular generation

| Metric | Formula or definition | Within-query denominator or scope | Source | Tests |
|---|---|---|---|---|
| valid connected_fraction | Count of accepted connected, nonempty RDKit molecules divided by K. Both columns use the same check | K slots | M V | T U |
| parseable_rate | Count with a parseable nonempty molecular key divided by K, disconnected included | K slots | C | R |
| raw_parseable | Count of nonempty extracted product strings that RDKit parses | K slots | O | R |
| extracted_count | Count of nonempty extracted strings before molecular acceptance | K slots | V | R |
| chemistry_failures | K minus size of V, including missing slots | K slots | O | T U |
| disconnected_count | Count rejected for multiple fragments | K slots | V | T |
| missing_slots | Count with status missing | K slots | C | U |
| unique | Distinct molecular keys in V, including X | K slots | O | T |
| duplicates | Size of V minus number of distinct keys in V | K slots | O | T |
| parent | Number of valid attempts equal to X | K slots | M O | T |
| unique_nonparent | Size of U | K slots | O | T |
| yield_nonparent | Size of U divided by K | K slots | M | T |
| uniqueness | Size of U divided by size of V. Copies count only in denominator | Nonempty V | C | R |
| diversity | Mean 1 − T over unordered pairs of distinct U | At least two U | M | T |
| scaffold_diversity | Number of distinct scaffolds in G, including retained | K slots | O | R |
| scaffold_retention | Fraction of U with F(y) equal to F(X) | U | C E | R |
| training_novelty | Fraction of U absent from supplied training keys | U when training keys provided | C M | T |
| max_tan | Maximum T over U × D. Zero if U empty | Query with D | M | A |
| max_tan_failed | Indicator that U is empty | Query | C | A |
| parent_baseline | Maximum T(X,d) over D | Query with D | M | A |
| delta_tan | max_tan minus parent_baseline, including zero-scored failures | Both observed | O M | A |
| parent_tanimoto | Mean T(X,y) | V including repeats and copies | C E | R |
| parent_similarity_p10 parent_similarity_p50 parent_similarity_p90 | Corresponding linear percentile of T(X,y) | V including repeats and copies | V | R |
| nearest_reference_p10 nearest_reference_p50 nearest_reference_p90 | Corresponding linear percentile of each product's maximum T(y,d) over D | V including repeats and copies | V | R |
| median_dist | Median 1 − T(X,y) | U | M | T |
| iqr_dist | Linear 75th minus 25th percentile of 1 − T(X,y) | U | M | T |
| median_abs_dheavy | Median absolute heavy atom count difference from X | U | M | T |
| mean_delta_mw | Mean RDKit MolWt(y) minus MolWt(X) | U | C E | R |
| mmp_like | Fraction with T(X,y) ≥ 0.6 and absolute heavy atom difference ≤ 8. No shared-core requirement | U | C E | R |
| median_qed | Median calculable RDKit QED | U with QED | M O | R |
| median_mw | Median RDKit molecular weight | U | M O | R |
| median_clogp | Median RDKit Crippen MolLogP | U | M O | R |
| strict_schema | Count with original status ok. Missing if any status unknown | K slots | O C | U |
| compliant_fraction | strict_schema divided by K | All statuses known | V C | R |
| native_ok | Count with status ok. Unknown status contributes no positive count | K slots | O | R |
| failed_paths | Count with status plan_malformed | K slots | O | R |
| isolated_tag_valid_v1 | Count with one terminal product tag yielding a valid molecule under isolated strict parse | K slots with absent raw text yielding zero | O | R |
| valid_tag_lost_by_parser_v1 | Of those isolated-valid slots, count with no extracted benchmark product. Diagnostic only | K slots | O | R |
| truncated | Count of truthy attempt hit_token_limit flags. Without call records requires all K flags | K slots | O C | U |
| truncation_observed | Number of supplied nonnull attempt token-limit flags | K slots | C | U |
| calls | Distinct call entries consumed by the prefix | Logged call set | O | R |
| product_calls | Count Y or HSY calls. Fallback counts attempts with prompt | Prefix calls or slots | O | R |
| reasoning_calls | Count non-Y calls including HSY. Fallback counts plan prompt and hypothesis-call presence | Prefix calls or legacy plans | O | R |
| truncated_calls | Sum of hit_token_limit over consumed calls | Prefix calls | O | R |
| tokens_products | Sum attempt n_new_tokens or tokens, missing treated as zero. Joint completions may include reasoning | K slots | O | R |
| reasoning_tokens | Sum non-Y generated tokens, undefined for joint HSY. Fallback sums plan and hypothesis-call token metadata | Prefix calls or legacy plans | O | R |
| total_generated_tokens | Sum n_new_tokens including joint, product and intermediate calls once | Prefix calls | O | R |
| runtime | Sum logged call runtime in seconds. Concurrent call times need not equal elapsed time | Prefix calls | O | R |
| seconds_full_query peak_bytes | Saved whole-query elapsed seconds and peak bytes repeated across prefixes | Query with telemetry | O | R |
| status_counts | Frequency map over supplied nonempty statuses | K slots, queries.jsonl | O | R |
| tanimoto d_heavy d_mw scaffold_retained | T(X,y), signed heavy atom change, signed molecular weight change and scaffold equality | Each valid attempt, attempts.jsonl | C E | R |

## III-A. Computational reasoning

The encoder uses the pinned local model, truncates at 256 tokens, sums the last hidden states over unmasked tokens and L2-normalizes. Cosines are dot products. For a generated complete hypothesis and strategy choose the single published pair maximizing the sum of the two corresponding cosines, retaining the first maximum among distinct complete published pairs. Agreement is a semantic proxy. It does not test factual accuracy. Generic vocabulary can co-occur with a concrete operation.

Legacy counters complete_plans, unique_plans, strategy_operations and generic use at most the first ten plan rows for round-two calls, including continuous streams with twenty plans. For portable streams without calls they use the selected plan indices. Prefer R1 for full-prefix diagnostics. A plan marked ok by its generator and a plan with two nonempty fields are different criteria.

| Metric | Formula or definition | Within-query denominator or scope | Source | Tests |
|---|---|---|---|---|
| R1_hypothesis_draws hypothesis_draws | Number of hypothesis draw identities | H | C O | U |
| R1_strategy_draws R1_plan_n strategy_draws plan_draws | Number of distinct plan indices reached | B | C O | U |
| R1_hypothesis_presence R1_strategy_presence | Fraction of draws containing non-whitespace text for the field | H for hypotheses, B for strategies | C | U |
| hypothesis_present strategy_present | Count nonempty field draws, stripped | H or B | O | R |
| hypothesis_distinct strategy_distinct | Count distinct stripped nonempty field strings | H or B | O | R |
| R1_complete | Fraction with both text fields truthy | B | C | U |
| R1_distinct_complete_plans | Number of distinct exact text pairs with both fields truthy | B | C | R |
| R1_operations | Fraction whose strategy matches EDIT_VERB | B | C S | R |
| R1_claims | Fraction with one or more recognized structural claims, regardless of blockers | B | C S | R |
| R1_generic_word | Fraction whose strategy matches GENERIC | B | C S | R |
| R1_generic_only | Fraction matching GENERIC without EDIT_VERB | B | C S | R |
| complete_plans | Count of generator-accepted plan rows | Legacy plan subset | O | R |
| unique_plans | Count distinct accepted text pairs | Legacy plan subset | O | R |
| strategy_operations generic | Counts matching EDIT_VERB or GENERIC respectively | Legacy plan subset | O | R |
| reference_plans | Number of distinct published complete H–S pairs supplied | Query, constant across prefixes | V | R |
| R2_annotated_matches paired_plans | Number of selected plans aligned to one annotation. Zero may mean no encoder or labels | B | C V | U |
| R2_h_ref_in_pair h_ref_in_pair | Mean generated versus selected published hypothesis cosine | Aligned plans | C V | U |
| R2_s_ref_in_pair s_ref_in_pair | Mean generated versus the same selected published strategy cosine | Aligned plans | C V | U |
| R2_pair_similarity pair_similarity | Mean of hypothesis and strategy cosine within pair, then mean over matched plans | Aligned plans | C V | U |
| R2_hs_similarity hs_similarity | Mean generated hypothesis versus generated strategy cosine | Aligned plans | C V | R |
| R2_s_goal s_goal | Mean generated strategy versus objective cosine. R2 omits empty objectives | Aligned plans | C V | R |
| R2_hypothesis_goal | Mean hypothesis versus objective cosine, per selected plan even if hypothesis repeats | B with hypothesis, objective and encoder | C | R |
| explicit_operation generic_strategy | Fraction of aligned strategies matching EDIT_VERB or GENERIC respectively | Aligned plans only | V | R |
| R3_hypothesis_nonempty R3_strategy_nonempty | Number of nonblank texts | H or B | C | R |
| R3_hypothesis_distinct R3_strategy_distinct | Number of distinct nonblank texts before trimming | H or B | C | R |
| R3_hypothesis_pairs R3_strategy_pairs | Count unordered draw pairs having two nonempty lexical token sets | Per-field draws | C | R |
| R3_hypothesis_jaccard R3_strategy_jaccard | Mean J of lowercase unique tokens matching [a-z]{3,} | Lexical pairs | C | R |
| R3_hypothesis_near_50 R3_hypothesis_near_60 R3_hypothesis_near_70 R3_hypothesis_near_80 R3_hypothesis_near_90 R3_hypothesis_near_100 R3_strategy_near_50 R3_strategy_near_60 R3_strategy_near_70 R3_strategy_near_80 R3_strategy_near_90 R3_strategy_near_100 | Fraction with J at least numeric suffix divided by 100 | Lexical pairs | C | R |
| R3_hypothesis_semantic_cosine R3_strategy_semantic_cosine | Mean encoder cosine across unordered nonblank text draws | At least two field draws with encoder | C | R |
| R4_attempt_n | Count of product slots including failures | K | C | R |
| R4_settled | Global verdict consistent-not-established or unambiguously contradicted | Count over K | C S | R |
| R4_coverage | R4_settled divided by K | K | C | R |
| R4_missing missing_text_or_product | Count without global checker output, typically absent strategy or unparseable product | K | C O | R |
| R4_abstain | K minus settled and missing. Includes NOT_SETTLED and NOT_DECIDABLE | K | C S | R |
| undecidable | Count of NOT_DECIDABLE alone | K | O S | R |
| R4_contradicted contradictions | Count with CONTRADICTED_UNAMBIGUOUS including conflicts | K | C O S | R |
| R4_local_assessed | Count of VERIFIED_POSITIVE, NOT_LOCALISED or VERIFIED_FEATURE_POSITION_UNVERIFIED | K | C S | R |
| R4_supported verified_local | Count of VERIFIED_POSITIVE including conflicts | K | C O S | R |
| R4_checker_timeout | Count of MCS_TIMEOUT. Local test time limit 5 seconds | K | C S | R |
| R4_conflict | Count both locally supported and globally contradicted | K | C S | R |
| R4_local_supported_only | Supported minus conflicts | Count over K | C | R |
| R4_contradiction_only | Contradicted minus conflicts | Count over K | C | R |
| R4_local_verdicts R4_classification | Histograms of local verdicts and legacy reasoning categories including NO_INPUT | K, queries.jsonl | C S | R |
| within_plan between_plan | Mean T over unordered product slots sharing or differing in plan identity respectively. Includes duplicate products and parent copies | Pairs with two parseable gen.canon keys, including parseable disconnected outputs | O | R |
| R5_molecular_delta | within_plan minus between_plan | Both nonempty and more than one plan | C | U |
| R5_edit_n_within R5_edit_n_between | Counts of same-plan or different-plan pairs with two nonempty change sets | More than one plan and fewer plans than slots | C | U |
| R5_edit_within R5_edit_between | Mean J of signed fingerprint changes, by same or different plan. Additions use bit indices 0–2047, removals offset by 2048 | Valid connected pairs with two nonempty changes | C | U |
| R5_edit_delta | R5_edit_within minus R5_edit_between | Both pair sets present | C | U |
| reuse | Count normalized verbatim reasoning texts spanning multiple queries within or across papers | Full field draws in cross_publication.json | X | U |
| near_duplicate | Same-paper and cross-paper token J distributions and counts at thresholds 0.5 to 1.0 by 0.1 | Unordered token-bearing draw pairs in cross_publication.json | X | U |
| length_matching | J ≥ 0.5 counts and rate per 10,000 pairs in each paper stratum | Draws with 14–34 distinct tokens each | X | U |
| publication_vocabulary | Fraction with any positive maximum-J neighbour from same paper. Null = sum of nᵢ(nᵢ−1) over papers divided by n(n−1). Lift = fraction / null | Distinct texts in cross_publication.json | X | U |
| chemical_association | High minus low median lexical overlap after median split on parent T | Same-publication text pairs only | X | U |

Structural claim rules compare global counts. Any opposing predicate produces contradiction. All predicted count changes matching yields consistency without proof. No recognized claim or no parsed pair is undecidable. Other outcomes remain unsettled. The local check considers only localisable claims without blocking markers. It checks features in atoms added outside an MCS mapping. An unverified positional qualifier prevents full credit. A single mapping can be ambiguous. Use the verdicts and blocker lists in attempts.jsonl and plans.jsonl to examine disagreement. Abstention and missing input are separate from failures. Neither instrument proves binding or experimental activity.

## III-B. Blinded agent scores

| Metric | Formula or definition | Within-query denominator or scope | Source | Tests |
|---|---|---|---|---|
| J1 | Relevance to the stated optimization objective | Selected plans | J | J |
| J2 | Chemical and scientific plausibility of hypothesis | One selected plan per hypothesis draw | J | J |
| J3 | Coherence of the strategy with its hypothesis | Selected plans | J | J |
| J4 | Molecular execution fidelity with explicit structural evidence | Scorable products within plan, then plans | J | J |
| J5 | End-to-end merit as a proposed experiment | Scorable products within plan, then plans | J | J |
| H S | Hypothesis and strategy agreement with one jointly selected published plan | Reference pass only, selected plans | J | J |
| alternative | Merit of genuinely different reasoning, NA for equivalent reasoning | Reference pass only, applicable plans | J | J |

Scores use dimension-specific anchors 0–4. IE means insufficient evidence, NA means inapplicable. Neither contributes a numerical value. Missing judgments are counted separately. Controls and repeats never enter method averages. Score J1–J3 once per plan and average products within plan for J4–J5, then average plans per query and queries per method. Independent scores were sealed before comparison with published reasoning. Model names, papers and recovery labels were withheld. Product counts may hint at generation type.

The January 2027 pilot used 20 distinct publications, 20 queries, three plans from each of A5, A6, B1 and B4, 240 generated plans and 420 generated products. Controls and repeats raised totals to 286 plans and 475 products. The 74 isolated subscription sessions all returned valid records. Across both passes there were 978,975 input tokens including 520,960 cached, 58,472 output including 5,475 reasoning, 1,291.8 summed worker seconds and about 501 elapsed seconds. Mean two-pass cost was 4.52 worker seconds per item. Account usage moved from 9% to 10% of a weekly window, concurrent activity prevents attribution. No monetary estimate follows from that movement.

| Agent-hour scenario | 100 queries | 308 queries | 520 queries |
|---|---:|---:|---:|
| One hierarchical method | 1.25 | 3.86 | 6.52 |
| One continuous method | 2.51 | 7.73 | 13.05 |
| Three hierarchical and two continuous | 8.78 | 27.05 | 45.67 |
| Twelve hierarchical and five continuous | 27.60 | 85.02 | 143.53 |

These extrapolations multiply the observed two-pass mean per item by ten hierarchical or twenty continuous plans per query. They assume the pilot batch occupancy and product mix. They are workload estimates only. No full-cohort judge runs are authorized. On matched candidate repeats, exact J4 agreement was 19/21 and J3 agreement 5/12. Only three published controls had numerical J4 ratings in the primary pass. Require independent human calibration with BlindedReview.zip before scaling.

## Comparisons and verification

Paired.csv reports first minus second on the intersection of query IDs with both values observed. Greater, equal and less count the direction of the raw difference. Population hashes identify matched query sets. For each contrast, resample the observed number of publications with replacement 10,000 times and recompute the query-weighted mean difference. Sorted zero-based indices 250 and 9,750 give the pointwise interval. A single publication cannot support an interval. All contrasts are exploratory and unadjusted for multiplicity. Comparisons involving Mol2Mol use its clean validation intersection. Preserve A2's truncation warning and distinguish suffix-v7 sensitivity results.

The report reconciliation command reads existing results only. Run it with the evaluation Python environment and the wave1 evaluation-v1 directory as the argument. It checks each reported query mean and denominator, summary fields, prefixes, workbook values, paired comparison coverage and existing pilot usage. No agent invocation occurs.

```sh
python experiments/sarsmith_round2/evaluation_inventory.py ~/Documents/SARsmith/round2/wave1/evaluation-v1
```

Outputs are MetricInventory.xlsx, MetricInventory.csv and MetricInventory.json. Status reports what is actually populated in the snapshot. A computed field absent from a particular cohort is not evidence of a zero effect. The historical scaffold sensitivity analyses and causal reasoning interventions remain separate experiments.
