# Extraction implementation inventory and proposed cleanup

Source preservation reference is Git a2d60c1 on research/sarsmith-extended-v1.
No historical component is approved for removal. The CLI uses an explicit allowlist
rather than a search for the newest script.

| Location under experiments/covalentformer | Classification | Disposition |
|---|---|---|
| v9_3_final | Canonical instructions and checker | Keep unchanged |
| v9/build_v9_tasks.py and reconstruct_tables.py | Required raw packet dependencies | Keep |
| v9_3_1/{packet_repair,table_merge,page_render} | Required preparation | Keep |
| v9_3_1/{ingest,export_review_package,integrity,unit_consistency,hypothesis_role_backfill,outcome_semantics,build_tables} | Required ingestion and QA | Keep |
| v93_d5k, v93_w5, v9_3_launch | Historical reconstruction, provenance and launch tools | Retain for audit |
| v9_3, v9_3_1/check_my_submission.py, v9/check_my_submission.py, external_v93control | Earlier contracts or separate experimental checkers | Exclude from dispatch, preserve for replay |
| v4, v4b, v6, v8 and other v9 prototypes | Historical experiments, some shared resources | Audit dependencies before archival |
| remaining v9_3_1 tools | Analysis, experiments and downstream dependencies | No blanket cleanup |
| scripts/ops/build_missing_claude_packets.sh | Superseded emergency orchestration with scratchpad dependency | Candidate for future archival only |
| data/sarsmith_expansion/B03/tools | External live workflow | Read only. Reconcile after completion |

Proposed deletion set is empty. No unused tool was proven safe to delete. Before a
future removal, check dynamic imports, archived release hashes, launchers and
downstream analyses, reproduce both cohorts and obtain explicit approval.
