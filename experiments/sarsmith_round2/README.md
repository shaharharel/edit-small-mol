# SARsmith Extended v1 development review

**No production release.** The manifest hashes and training-only fixtures live outside Git. Use the original SARsmith environment and set O to the private workspace. Run from repository root.

```sh
export PYTHONPATH=.:src:experiments/covalentformer/v9_3_1:experiments/sarsmith_takeover/evaluation:experiments/sarsmith_round2
R=experiments/sarsmith_round2
python -m pytest -q tests/sarsmith_model/test_round2.py
# Fresh reconstruction directory only. Supply manifest.csv and the pinned graph checkpoint.
python "$R/freeze.py" "$O"
python "$R/review.py" "$O"
python "$R/features.py" "$O" descriptor
PYTHONPATH="$O/graphlib:$PYTHONPATH" python "$R/features.py" "$O" graph
python "$R/pairs.py" "$O"
python "$R/critic.py" "$O" descriptor
python "$R/fixture.py" "$O"
```

Inspect dataset/audit.json and SHA256SUMS, waterfall.csv and review/*crosswalk.csv before sampling.csv. Historical manifest and assignment govern. The Mac export changes 49,828 assignment cells and 12 audit flags across 138,904 IDs. Raw train/validation/test have 85,233/10,762/20,391 rows including 9,398/1,124/1,967 core rows. Eligibility follows broad identity, direction, relationship, comparison and held-out-program gates, then quarantine, reserved names, product revelation, connectedness, molecular identity and peptide checks. The training waterfall removes 10 revealing, 4,955 disconnected and 1,616 peptide rows in that order. Eligible Extended has 78,652/9,690/18,603 rows. Eligible core has 8,885/938/1,722. Earlier training used proxy-filtered populations with peptide scope and different connectivity treatment. Historical M5-H used partial supervision.

Original 12K references and denominators remain fixed. Only 260/308 validation and 442/520 test queries have an eligible Extended association. Never substitute these subsets for the original panels. Test has 1,966 distinct query–product associations. Extended objective counts after filters are 18,773/2,147/4,120. Report absent objectives separately. Historical test results informed the architecture questions. No new test generation.

Inspect gallery.html and round2.py. Each active field uses a token mean across the entire effective batch. Average those means including one combined markers/EOS mean at unit weight. Report EOS separately. Repeated content can still condition later tokens. H/S sampling normalizes case and whitespace only in label keys. Product groups preserve molecular case and stereochemistry. Schedule is the existing build_optimizer with zero weight decay. Revision 59e9080 is exploratory only, using a different first LR, AdamW default decay and summed means. Do not pool it.

Descriptor target uses 38 dimensions. Graph uses CheMeleon Zenodo 15460715 MIT, Chemprop 2.2.1 defaults and atom mean pooling. Standardize Y minus X per dimension using finite train rows alone, no clipping, SD below 1e-6 becomes one. Optional P2 remains disabled. Its interface would insert a projected predicted change after the planning state and before Y, advancing position, attention and KV cache in training and inference. No reference features at inference.

Review negative examples against both molecules. The rule checks motif absence, not site identity or plausibility. C1 has a shortfall. C2 donors can repeat. Critic fit uses a frozen hashed context and real deltas with a paper-held-out diagnostic. Calibration is inadequate and D1 is blocked for production. Conditional development uses B1 and the counterfactual smoke fixtures use A4. Production dependencies require full validation selection.

Read matrix.json and dev.py for the development-only path. The controlled fixture deliberately repeats one batch and does not estimate generalization. Review checkpoint and route checks alongside actual predictions. Never infer production readiness from the smoke tests.

## Evidence and replay order

The archived fixed fixture and early experiments used the original small pair ledger. Use the archived inputs for exact replay. The current negative constructor is a revised version. Reconstruct in a fresh directory, keeping the source manifest and original evidence immutable. Stage the same dataset and encoder caches below v3 for the independent ledger and reciprocal critic. The following commands assume the steps above have already populated the base workspace.

```sh
mkdir -p "$O/v3/descriptor" "$O/v3/graph"
ln -s ../dataset "$O/v3/dataset"
for enc in descriptor graph
do
  for file in cache.npy scale.npz key.json ready.json
  do
    ln -s "../../$enc/$file" "$O/v3/$enc/$file"
  done
done
python "$R/pairs.py" "$O/v3"
for enc in descriptor graph
do
  python "$R/critic.py" "$O/v3" "$enc"
  python "$R/balanced.py" "$O" "$enc"
done
python "$R/panel.py" "$O"
python "$R/panel.py" "$O" 30
python "$R/heldout.py" prepare "$O"
python "$R/plan.py" "$O"
```

Each remote executable runs in its own versioned directory. Use the captured revision for each stage. Keep the original dev.py fixture, ten-update replay, reciprocal critic, thirty-update replay, fresh reload and validation prompt diagnostic separate. The thirty-update check uses the first 480 presentations of epoch zero. Only count margin training where the ledger records active negatives. The CPU rehearsal concentrates selected anchors in the first batch to test branch execution. Production keeps the original deterministic sampler.

For replay of local evidence, set SARSMITH_CHEMDFM_TOKENIZER to the local pinned snapshot. Scripts use the existing evaluation suite.

```sh
python "$R/score_fixture.py" "$O"
python "$R/validation_score.py" "$O"
python "$R/verify_dev.py" "$O"
python "$R/report.py" "$O"
```

The initial QA.csv gates always describe the original ten-step comparison. Use cycle_cost.csv and cycle_outcomes.csv to inspect later stages. Validity there requires strict completion and chemical parsing. Core validation in the workbook retains the historical symmetric parser. Never add rates across stages. A generation call can fail before a product call exists. Use call_audit.csv for truncation denominators.

Cost projections use the steady mean excluding the first update, five full sampler epochs and one K=10 query timing per run. Monitoring uses 1,124 common and 64 diagnostic rows each ten updates plus epoch boundaries. Extended validation uses 9,690 rows at each epoch end. Four-row timing is noisy. Compare with 32-row fresh reload timing. Throughput on other hardware, queue time, persistence and failed attempts are excluded. The product NLL column in cycle_cost.csv is token weighted on four examples. Selection uses mean per-query NLL on all 308 validation queries. No development fixture authorizes selection.

The runtime pins derive from matching hashes on both A100 hosts. Verify each approved SKU and all 14 backbone files before production. Reserve 10 GiB free on persistent storage before training. A full validation run remains a release gate. The separate concise prompt changes length instructions as well as removing ellipses, so the contrast cannot isolate their individual effects.
