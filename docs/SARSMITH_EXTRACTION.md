# SARsmith publication extraction

Use `bin/sarsmith extract` from this checkout. The [short operator instruction](SARSMITH_EXTRACTION_AGENT.md) is the entry point for a new agent. The pipeline converts publication PDFs into linked papers, readings, episodes, hypotheses, pairs, hypothesis associations and measured outcomes. It does not change a benchmark or launch model training.

## Scientific boundary

The immutable scientific version is **SARsmith-Extraction-v9.3**. See [protocol.json](../src/sarsmith/extraction/protocol.json) for pinned scientific inputs and [operations.json](../src/sarsmith/extraction/operations.json) for runtime implementation hashes. Changing the contract, prompt, evidence selection, checker or scientific processing requires an explicitly approved new version, documented differences and comparative validation. Do not rehash a changed scientific component and continue under this identifier.

Both historical reading workflows used the v9.3 final contract and checker with v9.3.1 preparation dependencies. The alternative checker in v9_3_1 is excluded. Task creation uses v9/build_v9_tasks.py. The preparation wrapper performs packet repair and 200 dpi page rendering. Preserve the original START_HERE, dispatch brief, rules, clarification order and validation instructions. Native Codex reproduces the GPT five-paper turn sequence. Native Claude uses the recovered mature brief including supplementary audits and failing controls. The mature text was not given to every historical Claude reader. Do not label these reader populations interchangeable. GPT packet preparation is the reproducible default. A recovered Claude wrapper also exposed some collapsed tables. See [audit](SARSMITH_EXTRACTION_AUDIT.md), [dispatch evidence](NATIVE_EXTRACTION_EVIDENCE.md) and [20-paper comparison](EXTRACTION_NATIVE20.md).

## First run

The entry point uses the dedicated Python 3.11.11 environment at `~/.local/share/sarsmith/v93-python`. [Execution settings](../src/sarsmith/extraction/execution.json) and [dependencies](../src/sarsmith/extraction/requirements.lock) are pinned separately from the scientific protocol. The shared registry remains outside this checkout. On the configured Mac skip installation and run doctor. On a new Apple Silicon Mac install these versions once with CPython 3.11.11 and Node v26.0.0 available.

```sh
v="$HOME/.local/share/sarsmith/v93-python"
python3.11 -m venv --copies "$v"
"$v/bin/python" -m pip install --only-binary=:all: -r src/sarsmith/extraction/requirements.lock
npm install --prefix "$HOME/.local/share/sarsmith/codex-0.162.1" --ignore-scripts --save-exact --no-audit --no-fund @openai/codex@0.162.1
```

Install only the reader you will use. Codex runs the archived coordinator with the private 0.162.1 launcher first on its process PATH. The ordinary development CLI stays unchanged. Claude uses the verified Claude Code 2.1.358 binary, native Opus 5 teammates and the mature brief. The historical Claude CLI was 2.1.347. Run doctor after any update. If a binary or library check fails, restore the pinned environment before launching. Never overwrite the scientific pins to accept drift. The batch execution receipt records requested settings, platform, assignment hash and runtime fingerprint. Verify observed effort and model separately from native transcripts. Do not infer actual subscription charges from list prices or sum cumulative CLI token footers.

Native CLI sessions require subscription sign-in. The doctor never authenticates or spends tokens. Historical assets are external. Keep the shared registry at ~/Documents/SARsmith/extraction or pass the same absolute --root everywhere. A separate root cannot see live campaigns in the original registry.

```sh
export SARSMITH_CHEMBL="$HOME/.data/chembl/36/chembl_36.db"
bin/sarsmith extract doctor --backend gpt
bin/sarsmith extract prepare --batch B04 --sample 3000 --workers 20 --backend gpt --dry-run
```

The source PDF inventory defaults to ~/Documents/github/paper_extract. Set --pdf-root to a mirror with the original wave folders. The frozen inventory includes DOIs, strata, ChEMBL documents and hashes. Use --papers instead of --sample for a CSV with doi and optional pdf columns or a source PDF directory. The historical DOI filename convention uses an underscore for the first slash and a double underscore before the title. Reuse publication IDs and original assignments. B01 and B02 are historical. B03 was aborted and removed, never restart it. The 5,211 historical exclusions and seven known unreadable sources remain blocked. An aborted draw does not constitute completed readings.

For an authorized new campaign only, omit --dry-run to freeze the manifest and prepare workspaces. The standard 3,000 draw uses 150 duplicate readings and 630 contexts. Stratification and independent duplicates are deterministic. The on-disk assignments are authoritative. Restart interrupted preparation with `bin/sarsmith extract prepare --batch B04` without a new source. A completed shard is verified before reuse. A preparation failure leaves the batch unready. Do not force a bad PDF through the checker or replace a frozen source without a documented replacement.

### GPT-3K path

Run on macOS with sandbox-exec, the pinned extraction CLI and ChatGPT subscription login. Prepare with --backend gpt --workers 20 for historical concurrency. Each assignment must contain five papers, including duplicate QA groups. The standard 3,000-paper campaign satisfies this. Never fill out a short group with invented papers.

```sh
codex login status
bin/sarsmith extract run --batch B04 --backend gpt --execute-readers
```

This uses the recovered [production coordinator](../src/sarsmith/extraction/frozen/gpt3k/production.py) and [sandbox](../src/sarsmith/extraction/frozen/gpt3k/isolation.py). The batch wrapper supplies private paths, session membership and concurrency. It omits the original one-off exporter that asserts exactly 630 sessions and embeds past incidents. Its source remains archived. Original prompt construction, sorting, model, high effort, automatic session continuation, retry, stop and checker handling stay in the original coordinator. No replacement reader pool is used.

Repeat the same run command after a clean interruption. Check gpt3k/work/progress.json, queue.jsonl and the session checkpoints first. Keep the original private directory identified by gpt3k/isolation.json, including hidden session state. Never copy the auth link into a release. If the private directory is lost, the coordinator paused, a child process survived or a turn log exists without its corresponding checkpoint, stop and reconcile before retrying. Never silently start a fresh thread to replace a live one.

### Claude-2K path

Prepare with --backend claude. Use `bin/sarsmith extract launch --batch B04 --backend claude` and execute its returned command from a persistent terminal. The original coordinator was the Claude Code session. It uses the native Agent tool, Opus general-purpose teammates and the full recovered matured brief. The launcher keeps subscription login and starts outside the repository with customizations, skills and external MCP disabled. Verify the blank teammate probe before dispatch. Each fresh agent receives only its five-paper workspace and the verbatim brief with the workspace path substituted. Never use an API driver, forward answers, reveal duplicate identities or rely solely on checker acceptance. Follow the three post-checker audits in the brief. Preserve the runtime model and session evidence. The earliest Claude assignments received a different brief. Keep this distinction in any cohort comparisons.

### Operations and recovery

Use the same root, frozen assignments and checkout. For Claude only, run `bin/sarsmith extract resume --batch B04` and relaunch the coordinator. Preserve live leases. Only unresolved readings should be reclaimed. For GPT use the original coordinator restart procedure above.

```sh
bin/sarsmith extract status --batch B04
bin/sarsmith extract validate --batch B04
bin/sarsmith extract merge --batch B04
bin/sarsmith extract report --batch B04
bin/sarsmith extract release --batch B04
```

Validate every submission using its own frozen packet. Review warnings, contradictory directions, missing measurements, incomplete reasoning, duplicate disagreements and exclusions before release. Preserve raw answers and reports. The original v9.3.1 ingestion and table builders resolve compounds using ChEMBL 36 and the private key, construct linked papers, readings, episodes, pairs, hypotheses, pair-hypothesis links and outcomes in the batch directory. A batch release does not change a training or test split.

### Historical verification

Both supplied December control archives contain 160 final reports with zero errors in total. The earlier v931 feedback documents 10 unresolved readings in a different 60-paper diagnostic. On the supplied duplicate panel the recovered GPT coordinator passed 20/20. The replacement runner passed 19/20 and is retired from production. On the matched 19, mean pair Jaccard against both historical GPT readings was 62.08% with the original coordinator and 53.31% with the replacement. Historical inter-reader agreement was 68.46% on those 19. Checker success alone does not establish completeness. Current Codex was 0.180.0 versus 0.162.1 historically. The recovered production sources outrank the closest Git snapshot 55969a9 for provenance. The exact launch checkout remains unconfirmed.

## Offline checks

```sh
bin/sarsmith extract replay --historical-tables "$HOME/Documents/github/edit-small-mol/data/v93_production_reference/tables"
PYTHONPATH=src /opt/miniconda3/envs/quris/bin/python -m pytest -q src/sarsmith/extraction/tests
```

The archive defaults to ~/Downloads/covalentformer_labelling_task/v93_prod3000. Override --gpt-archive if needed. Full offline acceptance uses SARSMITH_PANEL or ~/Documents/SARsmith/replay20-v93. No live readers run in tests. A missing panel skips that integration test. Never redistribute PDFs, full chat histories, keys or credentials in Git.

### Optional five-paper GPT reproducibility check

This uses the first archived GPT-3K workspace and its actual five papers. Use a fresh directory outside the production registry. The first command verifies and stages the archived ZIP. Only the second command launches a subscription reader. Run it once. Use the same root for status and recovery, preserving the original private session. Follow the recovery checks above before resuming an interrupted reader.

```sh
export PYTHONPATH="$PWD/src"
R="$HOME/Documents/SARsmith/scientific-replay/codex-history-only"
"$HOME/.local/share/sarsmith/v93-python/bin/python" -m sarsmith.extraction.gpt5_review "$R/B98" --stage
bin/sarsmith extract run --root "$R" --batch B98 --backend gpt --execute-readers
"$HOME/.local/share/sarsmith/v93-python/bin/python" -m sarsmith.extraction.gpt5_review "$R/B98"
```

Use the documented Python environment. The default source is ~/Downloads/covalentformer_labelling_task/v93_prod3000 with dist, FROZEN_MANIFEST.json and work/results. Inspect GPT5.xlsx in B98. Pair identity uses ordered published labels within a paper. Outcome overlap requires identical endpoint, values and units on the same pair. H/S presence agreement does not measure semantic correctness. Last-turn token counters can include earlier context and must not be summed as subscription usage. Never merge this fixture into a release.

## Verification and production choice · 1 January 2027

Use the [pinned execution settings](../src/sarsmith/extraction/execution.json) and five papers per workspace. Keep Claude at high effort. Single-paper sessions were an efficiency experiment only. The clean checkout passed 27 tests and both 3,000-paper preparation dry runs. Neither dry run commissioned a reading.

The original GPT coordinator completed 20/20 papers in intact historical workspaces 004, 006, 008 and 009. All four transcripts report CLI 0.162.1, gpt-6.1-terra and high effort. The replay recovered 436/514 historical directed pairs with mean paper Jaccard 72.2%. Historical and current pair rows were 526 and 551, outcomes 1,304 and 1,276, hypothesis-bearing episodes 28 and 25, strategy-bearing episodes 14 and 6. Review strategy omissions, especially doc_129705. The treatment of racemates in doc_127486 alone added 44 pair rows and 130 outcome rows. Keep both readings and retain provenance. Passing validation does not establish equivalent scientific completeness.

Claude used Opus 5 and the recovered mature instructions. The current Claude Code release differs from historical 2.1.347. All 15 isolated and 15 grouped readings passed the checker, some with warnings. Each setting used the same five papers. The table shows the grouped sessions. Counts H and S refer to episodes with structured text. Pair recovery uses distinct directed labels within a paper. Jaccard is averaged over papers.

| Effort | Minutes | Pairs recovered | Jaccard | H | S | Outcomes |
|---|---:|---:|---:|---:|---:|---:|
| Historical | unavailable | 96 reference | — | 14 | 7 | 140 |
| High | 75.5 | 85 | 78.2% | 9 | 7 | 159 |
| Medium | 65.3 | 86 | 74.9% | 5 | 7 | 177 |
| Low | 55.6 | 82 | 67.2% | 6 | 6 | 198 |

Medium retained the Leu-Dox rationale in a note on doc_16225 while leaving the structured hypothesis empty. In doc_9949 the design hypothesis is prospective but the prose and structure disagree about the product label. Do not infer improved coverage from greater row counts. These are small samples with one grouped replay per setting. They do not demonstrate interchangeability.

Measured throughput was about 10.7 GPT or 4.0 Claude high readings per active worker-hour. For 3,150 readings this implies about 293 or 792 worker-hours before preparation, retries beyond those observed, ingestion and review. Concurrent workers share subscription limits. These estimates are not quota guarantees.
