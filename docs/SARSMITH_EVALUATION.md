# SARsmith evaluation

See the [metric dictionary and verification procedure](EVALUATION_METRICS.md) for formulas, denominators, test coverage and judge estimates.

Use `bin/sarsmith evaluate` from the repository root. This command scores saved predictions on CPU. It never generates missing products. The active campaign uses validation only. The official test population remains locked.

## Standalone smoke test

From a fresh checkout with the Python dependencies below, run this synthetic example. No private prediction archive, weights, cloud account, agent or network access is required.

```sh
D=examples/evaluation
bin/sarsmith evaluate --predictions "$D/direct.jsonl" "$D/reasoning.jsonl" \
  --references "$D/references.jsonl" --training "$D/train.smi" \
  --k 1,2,4 --cross-paper --output /tmp/sarsmith-example
```

The example has three made-up queries from two simulated publications and four attempts per method. It covers flat direct generation, grouped continuous reasoning and hierarchical branching. The 36 attempts include an invalid string, a disconnected molecule, duplicates and parent copies. Direct exact recovery is 1/3, 2/3 and 3/3 at K=1, 2 and 4 respectively. The 18 reasoning plans include repeated products and a shared hypothesis. The figures and workbook are workflow checks, with no scientific interpretation. If a molecule pair has no alignable substructure, the gallery labels this explicitly. The offline example omits semantic scores unless the local encoder is present.

Run `python -m pytest -q tests/sarsmith_eval/test_evaluation_fixture.py` to validate these outputs from a temporary home directory with model downloads disabled.

## Quick start

Set `SARSMITH_EVAL_PYTHON` to a Python executable with the project scoring and round-two dependencies. The launcher supplies import paths. The tested environment uses Python 3.11, RDKit 2025.9.3, NumPy 2.4.6, pandas 2.3.3, PyTorch 2.8.0, transformers 4.46.3, safetensors, SciPy, matplotlib, pyarrow and xlsxwriter. On the research Mac use the quris environment.

```sh
export SARSMITH_EVAL_PYTHON=/opt/miniconda3/envs/quris/bin/python
bin/sarsmith evaluate --predictions predictions.jsonl other.jsonl \
  --references validation.jsonl --k 1,2,5,10,20 --output results/
```

One prediction file also works. Keep all inputs outside the results directory. Supply `--encoder /path/to/encoder` for the local frozen MiniLM tokenizer and model.safetensors. The default lookup is `~/Documents/SARsmith/ScientificQA/encoder`. Without a local model the report flags semantic scores unavailable. No weights are downloaded. Use `--training train.smi` with one authorized training SMILES per line for training novelty. Use `--cross-paper` to include the more expensive legacy publication diagnostics. Each field sweep is quadratic in draws and runs after the primary tables.

## Input contract

Each reference JSONL record identifies one query and its publication. Include the full reference universes as SMILES arrays. For example,

```json
{"query_id":"q","paper_id":"p","parent":"CCO","objective":"Reduce clearance","direct":["CCN","CCC"],"episode":["CCN","CCC"],"paper":["CCN","CCC","CCCl"],"plans":[{"episode_uid":"ep","H":"A basic centre may improve solubility","S":"Replace hydroxyl with amine","Y":"CCN"}]}
```

Aliases D, E, S and P mean direct, episode, verified series and paper. Supply `verified_series` only for genuine series assignments. Missing universes have unavailable hit and recall. Parent copies are excluded from reference sets. Direct references must contain an eligible molecule. Keep hypothesis and strategy together in each plan. Provide Y when known for a direct-set identity check. The example above illustrates the schema only.

Predictions are query records containing an ordered list of attempts, or flat JSONL records with zero-based attempt_index. All methods require model and query_id. For a flat input use, for example,

```json
{"query_id":"q","model":"direct","attempt_index":0,"product_smiles_raw":"CCN"}
{"query_id":"q","model":"direct","attempt_index":1,"product_smiles_raw":"CCC"}
```

A grouped prediction can carry a separate plan table.

```json
{"query_id":"q","model":"chain","checkpoint":"sha","plans":[{"plan_index":0,"hypothesis_index":0,"hypothesis":"Increase polarity","strategy":"Introduce amine"}],"attempts":[{"plan_index":0,"raw_text":"<product>CCN</product>","status":"ok","hit_token_limit":false},{"plan_index":0,"raw_text":"<product>CCCN</product>","status":"ok","hit_token_limit":false}]}
```

* For direct generation omit reasoning fields. For continuous generation include hypothesis and strategy on each draw or supply the original tagged raw_text. Hierarchical streams identify plan_index for each product and hypothesis_index for each plan. Equal text alone never merges draws. Indicate reasoning=true for a grouped stream where every reasoning path failed.
* For language models raw_text takes precedence, even if empty. The shared benchmark parser extracts the molecule symmetrically. Native rules and Mol2Mol supply molecular strings via product_smiles_raw, smiles or product. Preserve status (ok for contract compliance), hit_token_limit, attempt_id and checkpoint whenever known. Keep original raw outputs immutable alongside the scored files.
* Malformed attempts, duplicates, failed reasoning paths and parent copies consume slots. Unresolved backend errors block scoring. Gaps require an explicit scheduled budget and become visible missing slots. Do not insert a budget for unrun trailing slots unless deliberately evaluating missingness. Prefixes beyond the observed or explicit budget are absent. A missing query is never imputed. Check query counts, eligibility, denominators and cohort hashes before comparing methods.
* Reuse one output directory for repeated scoring. Query cache keys cover scoring code, runtime versions, encoder files, inputs, optional training reference and K. On interruption rerun the same command. A single writer locks the directory. A failed pass may leave temporary files. Wait for a successful completion before consuming the report. Pass `--watch 300` to refresh from saved inputs at five-minute intervals, or `--compute-only` to defer rendering. After modifying scoring or reporting code restart a watcher and run once without watch to force rendering.

## Outputs and interpretation

`Evaluation.xlsx`, CSV/JSON tables, `recovery.pdf` and `examples.html` accompany queries, plans, attempts, references and inventory JSONL and a provenance manifest. Missing evidence stays separate from negative observations. Rates are fractions and counts in query summaries are means per query. The example gallery takes early examples by category, with no claim to represent the population.

| Section | Fields and units |
|---|---|
| Literature | D/E/S/P Hit and Recall, scaffold and novel_scaffold (eligible alternative scaffold hit), alternative_scaffold_recall, exact_change and exact_change_recall. The frozen direct scaffold definitions and eligible universes come from official.score. |
| Generation | Existing accepted-molecule validity, connectedness, unique valid molecules, valid non-parent yield, parent copies, duplicates, scaffold diversity and retention, similarity, properties, training novelty, edit and locality diagnostics. Parseability is separate. Missing truncation or formatting telemetry is unknown. |
| R1 | Hypothesis draws, plan draws, completeness, operations, generic flags and recognized claims. Use the R1 columns for actual draw counts. Legacy summaries for some continuous campaigns retain their historical ten-plan cap. |
| R2 | Existing mean-pooled embedding agreement. Choose one published pair by the sum of H and S cosine similarities. Report both components from that same pair. Match index is zero-based over distinct complete reference H/S pairs in order. Semantic proximity does not validate a claim. |
| R3 | Within-query distinct text, token Jaccard, near-duplicate thresholds and embedding cosine. Count a reused hypothesis only once per draw. |
| R4 | Global contradictions and local support have separate checkers. Conflict means both fired. Coverage reports resolved structural checks per attempt. Examine missing input, abstention, timeout and conflict separately. Consistency alone never establishes an executed operation. |
| R5 | Within-plan versus between-plan product similarity for one query. The new computational-1 edit proxy uses Jaccard on signed added and removed fingerprint bits. Exclude unchanged or missing changes. Report deltas only when both pair groups exist. |

The source inventory is `experiments/sarsmith_takeover/evaluation/qa_inventory.tsv`. The optional `cross_publication.json` adds verbatim reuse, near-duplicate and length-matched sweeps, and applies the existing source vocabulary and chemistry instruments to generated draws. Unit names inside legacy fields refer to the enclosing field. Shared pair observations do not count as independent trials. Legacy independent lexical maxima, model-forward causal interventions and reference-class analyses remain separate because they use different definitions or require additional inputs. Attempts and plans preserve checker classifications, claims and recovery indicators for conditional analyses.

Paired comparisons use matched observed query IDs with the same publication assignments. Intervals use 10,000 publication-clustered replicates. They are exploratory pointwise intervals without multiplicity correction. Partial populations can differ across comparisons. Never compare rates from different eligible populations as a paired result.

## Research validation refresh

```sh
W="$HOME/Documents/SARsmith/round2/wave1"
bin/sarsmith evaluate --campaign "$W" --references "$W/evaluation-v1/validation.jsonl" \
  --output "$W/evaluation-v1/full" --watch 300
```

Do not start a second watcher. Check the existing tmux session sarsmith-eval-v1 and evaluation-v1/refresh.log first. The validation adapter requires the exact reference export, verified prediction registry, completed score receipts and clean exposure manifest. It preserves A2's truncation warning, labels suffix-v7 sensitivity arms, excludes unqualified predictions and restricts all Mol2Mol variants to the validation-specific clean mask. The active reference export has 308 queries, 112 publications and 1,124 records. If recovering the export, run experiments/sarsmith_round2/export_validation.py with the round-two dataset directory and a new output filename from the research checkout with original ignored parquet inputs. It refuses to replace an existing file.

## Blinded pilot

Only the existing sealed 20-query validation pilot is authorized. It requires the complete matched subset of A5, A6, B1 and B4, three plans per method with their associated products and calibration controls. Inspect the existing `evaluation-v1/pilot/` first. Preserve the entire folder, assignment, ratings and seals under the output root before using `--reasoning-judge codex`. Never start another agent session if the cache is unavailable. This mode can dispatch native subscription agents on a cache miss. No API credentials, paid inference, full cohort or watch mode are authorized. The blind pass precedes reference-based scoring. Use BlindedReview.zip for the two-chemist calibration process. Judge evidence is distinct from R1–R5.

## Reproduction

Run the following from this checkout after selecting the Python executable.

```sh
export PYTHONPATH="$PWD:$PWD/src:$PWD/experiments/sarsmith_round2:$PWD/experiments/covalentformer/v9_3_1:$PWD/experiments/sarsmith_takeover/evaluation"
"$SARSMITH_EVAL_PYTHON" -m pytest -q tests/sarsmith_eval/{test_metrics,test_unified_evaluation}.py
"$SARSMITH_EVAL_PYTHON" experiments/sarsmith_round2/evaluation_replay.py \
  --legacy "$HOME/Documents/SARsmith/campaign0959/metrics" --campaign "$W" --per-method 5
```

The release-lock test uses the original configs/sarsmith12k_v1.json if present and an isolated roster fixture on a clean checkout. The fixture exercises guard logic only. The historical replay checks archived E2Dev M1/M2/M3 prediction hashes and agreement on valid, copy, duplicate, diversity and unique counts and D/E/P recovered sets, maximum Tanimoto, parent baseline, measurement status, scaffold Hit and eligible alternative-scaffold Hit at all archived prefixes. Current replay bypasses score caches and checks every previously emitted field across all five prefixes for the first N available streams per registered method with score receipts. Independent verification found exact agreement for 10,180 historical attempts and 60 current query streams across 12 methods. The latter is a regression sample only.

To audit the complete native baselines after scoring, run

```sh
"$SARSMITH_EVAL_PYTHON" experiments/sarsmith_round2/evaluation_replay.py \
  --campaign "$W" --cpu-output "$W/evaluation-v1/full"
```

This check compares every previously stored field for random and frequent rules (308 queries each) and clean Mol2Mol (256) over five prefixes. It allows at most 5.01 × 10⁻¹¹ absolute serialization difference on floats from the original ten-decimal pandas export. Native methods do not provide token-limit flags. Their original zero truncation count reflected the absence of observations. The portable report shows an unknown value with zero observations, retaining the original receipts separately. No scientific eligibility rule changes.
