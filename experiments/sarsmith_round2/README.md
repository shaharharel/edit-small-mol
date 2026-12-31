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
