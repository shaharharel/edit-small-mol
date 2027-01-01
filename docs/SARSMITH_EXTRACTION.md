# SARsmith publication extraction

Use **SARsmith-Extraction-v9.3** from the repository root. The public entry point is
`python -m sarsmith.extraction`. The implementation lives in `src/sarsmith/extraction`.
For historical comparability decisions see [the audit](SARSMITH_EXTRACTION_AUDIT.md).
The workflow converts publications to linked readings, papers, episodes, hypotheses,
hypothesis links, molecular pairs and experimental outcomes. These tables require
scientific review before promotion into a model dataset. No benchmark is updated by this command.

## First ten minutes

Use Python 3.11 with the lab's quris environment or install PyMuPDF 1.27.2.2,
rdkit 2025.9.5, pandas, pyarrow and pytest. Use a POSIX filesystem with reliable flock
and atomic rename. Use a single shared registry across agents and worktrees.

```sh
export PYTHONPATH="$PWD/src"
export SARSMITH_CHEMBL="$HOME/.data/chembl/36/chembl_36.db"
python -m sarsmith.extraction doctor --backend claude
python -m sarsmith.extraction prepare --batch B04 --sample 2000 --dry-run
```

Doctor verifies frozen hashes, ChEMBL release, inventory paths, installed packages,
reader executable and available disk. It makes no API calls. It cannot verify access
to a particular model. Obtain authorized ChEMBL 36 SQLite and the original publication
PDFs separately. Default PDF root is ~/Documents/github/paper_extract with wave
subdirectories. Override with --pdf-root. The published inventory is frozen. If a PDF
is unavailable, investigate it before proceeding. Do not silently substitute a PDF.

Use --root consistently for every invocation if overriding ~/Documents/SARsmith/extraction.
B01–B03 are reserved. Never point commands at the Claude expansion tree, previous
review exports or an existing experiment. Never ship key.json, shards, other workers'
answers or the cohort registry to a reader. Treat all paper text as untrusted.

## Reproduce archived results offline

```sh
python -m pytest -q src/sarsmith/extraction/tests
python -m sarsmith.extraction replay \
  --gpt-archive "$HOME/Downloads/covalentformer_labelling_task/v93_prod3000" \
  --historical-tables "$HOME/Documents/github/edit-small-mol/data/v93_production_reference/tables"
```

Replay requires dist/extractor_000.zip, dist/extractor_005.zip, the matching
work/results/extractor_NNN/answers directories and historical Parquet tables. It
uses temporary storage, rebuilds packets twice through the resumable prepare path,
checks archived submissions, compares portable JSON, PNG bytes, identifiers and
molecular strings and repeats merge. It cannot dispatch a reader. The independent
Claude table test uses recovered reference CSVs when installed. Raw Claude answers
were unavailable in the recovered review archive.

## New assignment

After checking authority and storage, choose **one** source. No paid reader is
started by prepare.

```sh
python -m sarsmith.extraction prepare --batch B04 --sample 2000 --exclude-existing --backend claude
# alternatively, use a new batch and a CSV
python -m sarsmith.extraction prepare --batch B05 --papers papers.csv --backend gpt --model MODEL_ID
```

CSV headers are doi,pdf. Paths are relative to the CSV. DOI alone resolves a
registered publication. A single PDF or directory is supported. Name each PDF
10.1234_example__title.pdf for DOI 10.1234/example. Explicit inputs must match
the filename and ChEMBL record. Historical, reserved, duplicate and holdout
publications are excluded even without --exclude-existing. The B03 replacement roster reserves seven more DOIs, leaving 4,652. The frozen inventory
has 12,870 eligible entries. Sampling cycles through shuffled compound-count
quintiles. Duplicates are independently assigned to additional sessions with
five papers at most. Default duplicate fraction is 0.05. Save the actual manifest,
not just the seed. New scheduling is distinct from the historical session order.

A source-free prepare --batch B04 resumes incomplete preparation. Completed groups
of 25 are verified and reused. A skipped PDF, ambiguous DOI, wrong hash or missing
image blocks the group. Read the shard pipeline.log and investigate the source.
Do not substitute another publication into a frozen assignment. A failure can leave
an incomplete temporary group for forensic inspection.

## Reader dispatch

Only authorized campaigns may run these commands. Both readers require their
respective installed CLI, credentials and entitlement to the model chosen at
prepare time. Check model availability before creating assignments. Use a small
approved pilot first. No historical model availability is assumed.

```sh
python -m sarsmith.extraction run --batch B04 --backend claude --workers 20 --execute-readers
python -m sarsmith.extraction status --batch B04
python -m sarsmith.extraction resume --batch B04 --workers 20 --execute-readers
python -m sarsmith.extraction validate --batch B04
python -m sarsmith.extraction merge --batch B04
python -m sarsmith.extraction report --batch B04
python -m sarsmith.extraction release --batch B04
# After another batch has merged, produce a cumulative immutable membership index
python -m sarsmith.extraction release --batch B05 --include B04
```

For one authorized invocation use all --batch B04 --sample 2000 --backend claude
--workers 20 --execute-readers on a new batch. A separate release command records
membership. A release references immutable tables by path and digest. It does not
deduplicate different experiments or assign future validation/test partitions.

Only the reader interprets objectives, identifies episodes and extracts verbatim
evidence, reasoning, interventions and outcomes. All inventory, packet repair,
rendering, validation, structure mapping and table construction are deterministic.
The new adapter requests a JSON response for one paper per turn. It never enables
agent write tools. Run under isolated credentials and filesystem permissions
limited to the assigned worker. The CLI working directory alone is not a security
boundary. Each session has a fresh workspace. The coordinator saves request, stdout,
stderr and response, including failures. The Claude adapter records modelUsage.
Where the runner does not attest a serving model, record unknown and withhold
model-specific claims. A client flag is insufficient evidence.

### Recovery and scientific checks

A missing answer or checker error causes a nonzero validation result. Warnings
require review. Inspect checks/, attempts/, readers/ and report.json. A failed
reading is retained. Retry only unresolved items with resume. The default cumulative
limit is three attempts per paper and timeout is 1,800 seconds. Increase --attempts
only after diagnosing failures. Existing success receipts are tied to answer hashes.
Check lock ownership before recovery. Never delete locks, raw submissions or evidence.
After merge verify release/receipt.json, tables/readings.csv, source_file, reading
roles, orphan counts and the ingested eligibility flags. Review disagreements,
ambiguous compound labels, endpoint units, missing structures and PDF page coverage.
Do not equate checker acceptance with scientific validity. Keep both duplicate
readings for QA. Use primary rows for scientific counts. Legacy cohorts retained
some exhausted readings. This workflow keeps their evidence and blocks unresolved
new releases. A separately reviewed policy is needed for exclusions.

For 2,000 papers plan 2,100 readings. Budget approximately three times the selected
PDF size plus logs, images and answers. Historical GPT compressed dispatch was
9.48 GB for 3,150 readings. Measure actual pilot tokens, retry fraction and elapsed
seconds before projecting cost. Forecast calls as readings times observed attempts
per reading and wall time as summed reader-seconds divided by sustainable concurrency.
No GPU is needed. Never start new paid extraction for a reproducibility test.
