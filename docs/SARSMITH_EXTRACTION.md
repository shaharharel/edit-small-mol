# SARsmith publication extraction

Use `bin/sarsmith extract` from this checkout. The [short operator instruction](SARSMITH_EXTRACTION_AGENT.md) is the entry point for a new agent. The pipeline converts publication PDFs into linked papers, readings, episodes, hypotheses, pairs, hypothesis associations and measured outcomes. It does not change a benchmark or launch model training.

## Scientific boundary

The immutable scientific version is **SARsmith-Extraction-v9.3**. See [protocol.json](../src/sarsmith/extraction/protocol.json) for pinned scientific inputs and [operations.json](../src/sarsmith/extraction/operations.json) for runtime implementation hashes. Changing the contract, prompt, evidence selection, checker or scientific processing requires an explicitly approved new version, documented differences and comparative validation. Do not rehash a changed scientific component and continue under this identifier.

Both historical reading workflows used the v9.3 final contract and checker with v9.3.1 preparation dependencies. The alternative checker in v9_3_1 is excluded. Task creation uses v9/build_v9_tasks.py. The preparation wrapper performs packet repair and 200 dpi page rendering. Preserve the original START_HERE, dispatch brief, rules, clarification order and validation instructions. Native Codex reproduces the GPT five-paper turn sequence. Native Claude uses the recovered mature brief including supplementary audits and failing controls. The mature text was not given to every historical Claude reader. Do not label these reader populations interchangeable. GPT packet preparation is the reproducible default. A recovered Claude wrapper also exposed some collapsed tables. See [audit](SARSMITH_EXTRACTION_AUDIT.md), [dispatch evidence](NATIVE_EXTRACTION_EVIDENCE.md) and [20-paper comparison](EXTRACTION_NATIVE20.md).

## First run

Use Python 3.11, PyMuPDF 1.27.2.2, RDKit 2025.09.5, pandas, pyarrow, numpy, xlsxwriter and pytest. The lab launch script detects the quris interpreter. Override with SARSMITH_PYTHON. Native CLI sessions require subscription sign-in. The doctor never authenticates or spends tokens. Historical assets are external. Keep the shared registry at ~/Documents/SARsmith/extraction or pass the same absolute --root everywhere. A separate root cannot see live campaigns in the original registry.

```sh
export SARSMITH_CHEMBL="$HOME/.data/chembl/36/chembl_36.db"
bin/sarsmith extract doctor --backend gpt
bin/sarsmith extract prepare --batch B04 --sample 3000 --workers 4 --backend gpt --dry-run
```

The source PDF inventory defaults to ~/Documents/github/paper_extract. Set --pdf-root to a mirror with the original wave folders. The frozen inventory includes DOIs, strata, ChEMBL documents and hashes. Use --papers instead of --sample for a CSV with doi and optional pdf columns or a source PDF directory. The historical DOI filename convention uses an underscore for the first slash and a double underscore before the title. Reuse publication IDs and original assignments. B01 and B02 are historical. B03 was aborted and removed, never restart it. The 5,211 historical exclusions and seven known unreadable sources remain blocked. An aborted draw does not constitute completed readings.

For an authorized new campaign only, omit --dry-run to freeze the manifest and prepare workspaces. The standard 3,000 draw uses 150 duplicate readings and 630 contexts. Stratification and independent duplicates are deterministic. The on-disk assignments are authoritative. Restart interrupted preparation with `bin/sarsmith extract prepare --batch B04` without a new source. A completed shard is verified before reuse. A preparation failure leaves the batch unready. Do not force a bad PDF through the checker or replace a frozen source without a documented replacement.

### Codex

```sh
codex login status
bin/sarsmith extract run --batch B04 --backend gpt --execute-readers
```

This runs native Codex CLI threads, using ChatGPT authentication and no API key. The same native worker used in the acceptance panel requests gpt-6.1-terra at high effort. Each task is one turn with up to three validation attempts, in sorted paper order. The workspace and thread change between assignments. Never pass historical outputs into a fresh worker. Logs, reports and receipts remain under the registry. User configuration is disabled. Workspace-write constrains writes but does not provide a read-proof host security boundary. Use a per-workspace OS boundary if that is required by the study.

### Claude Code

Prepare with --backend claude. Run `bin/sarsmith extract launch --batch B04 --backend claude` and use its returned command. It prepares a project outside the repository and separate client configuration, disables customizations, removes API credentials from the launch environment and restricts MCP. It does not automatically create a team. The coordinator follows COORDINATE.md. Require a blank teammate probe before production. Actual Claude team execution from this new launcher has not been independently qualified. Do not substitute a Python API reader.

### Operations and recovery

Run long campaigns in a persistent terminal. Use the same registry and pinned checkout after a disconnect.

```sh
bin/sarsmith extract status --batch B04
bin/sarsmith extract resume --batch B04
bin/sarsmith extract validate --batch B04
bin/sarsmith extract merge --batch B04
bin/sarsmith extract report --batch B04
bin/sarsmith extract release --batch B04
```

Resume reaps expired leases, archives partial answers, and preserves accepted readings. Restart the same pool command to refill. The ledger records the worker, random token, heartbeat expiry and attempt history. Live assignments are never stolen. The default lease lasts one hour. The Codex pool renews automatically. For manual agents use claim --owner NAME, heartbeat, validate and complete with --owner NAME --assignment TOKEN. Only provide the unique workspace and frozen instruction to each reader. Never reveal duplicate status. A stale writer cannot submit using a replacement token. Missing submissions, invalid JSON, drift and checker failures are distinct. Do not guess a missing model ID.

By default incomplete batches cannot merge. For a documented partial release after all retries are exhausted use --accepted-only with validate, merge and release. Retain exclusions.json, the complete manifest and unresolved readings. Check every warning and review scientific fidelity independently. Never infer that a checker pass establishes correct chemistry. Adding --include B04 to a later release creates a cumulative membership index without modifying the old tables.

Plan storage from doctor, including PDF copies, page renders, worker logs and preserved submissions. On the native acceptance sample, 20 papers used four contexts and about 28 summed worker-minutes. The small sample is unsuitable for promising campaign runtime or cost. No A100 or Slurm resources are needed.

## Offline checks

```sh
bin/sarsmith extract replay --historical-tables "$HOME/Documents/github/edit-small-mol/data/v93_production_reference/tables"
PYTHONPATH=src /opt/miniconda3/envs/quris/bin/python -m pytest -q src/sarsmith/extraction/tests
```

The archive defaults to ~/Downloads/covalentformer_labelling_task/v93_prod3000. Override --gpt-archive if needed. Full offline acceptance uses SARSMITH_PANEL or ~/Documents/SARsmith/replay20-v93. No live readers run in tests. A missing panel skips that integration test. Never redistribute PDFs, full chat histories, keys or credentials in Git.
