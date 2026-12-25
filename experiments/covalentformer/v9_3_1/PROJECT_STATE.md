# CovalentFormer project state

Authoritative datasets, frozen decisions and completed analyses. **Read this before starting any
work on the v9.3 dataset, the evaluation suite or the cofold campaign.** It exists so that a
context reset does not cause completed work to be repeated or an authoritative artifact to be
rebuilt from scratch.

Last updated: 2026-12-23.

---

## 1. Authoritative datasets

### 1.1 The 3,000-paper production dataset — DONE, ingested, assessed

**This dataset is complete. Do not re-ingest it. Do not treat its absence from the repo as a
blocker.**

| | |
|---|---|
| Source archive | `~/Downloads/covalentformer_labelling_task/v93_prod3000/v93_production_review.zip` |
| SHA256 | `dd62a4a2f552c1055c0fd0cd72cee39c22984675b3ff2f2adf7395d11930bcd1` (verified 2026-12-23) |
| Extracted to | `data/v93_production_reference/` |
| Linked tables | `data/v93_production_reference/tables/*.parquet` |

Eight linked Parquet tables, row counts verified against the stated reference:

| table | rows | cols |
|---|---:|---:|
| pairs | 91,073 | 54 |
| outcomes | 219,814 | 42 |
| episodes | 17,314 | 25 |
| hypotheses | 5,451 | 9 |
| pair_hypotheses | 26,916 | 7 |
| readings | 3,140 | 20 |
| papers | 2,991 | 7 |
| duplicates | 149 | 17 |

Campaign outcome: **3,041 passed, 99 exhausted, 10 excluded.** The "19 outstanding" figure that
appears in `CHECKPOINT_MANIFEST.json` is **stale** — do not quote it.

Extraction engine: `gpt-6.1-terra` (appears 6,417 times in `work/*.json`). The 3k was **not**
extracted by Claude; this is what makes the Claude cohort an engine comparison.

### 1.2 Reproducibility check (not a replacement)

`experiments/covalentformer/v9_3_1/ingest_prod3000.py` re-ingests the frozen 3k submissions from
`work/results/` (symlinked, never copied or modified) with packets recovered from the 630
`dist/extractor_NNN.zip` archives. Output: `data/v9_3_prod3000_ingest/`.

**Status: a reproducibility check only.** It must be compared against §1.1 on record identities,
structures, eligibility flags, primary-reading selection and numerical values. It must never
overwrite or silently replace §1.1. Batches 1, 2, 3, 6, 7 ingested clean; batches 4 and 5 stop on
an integrity guard reporting one answer-key-uncovered paper each (426/427 and 428/429) — cause not
yet diagnosed. A first diagnostic of mine was wrong (it treated the answer key's top-level dict
keys as paper IDs and so reported ~400 papers missing); discard that output.

### 1.3 The Claude extraction cohort — IN PROGRESS

| | |
|---|---|
| Home | `data/v93_claude_cohort/` |
| Workspaces | `data/v93_claude_cohort/workspaces/claude_NNN/` |
| Incident log | `data/v93_claude_cohort/incidents/INCIDENTS.jsonl` |
| Draw | `DRAW_CLAUDE_COHORT.json`, assignment in `ASSIGNMENT_CLAUDE.json` |

Design: **2,000 fresh + 300 shared + 75 internal duplicates = 2,375 readings / 475 sessions**,
over a 5,000-paper unique corpus. Shared = 75 drawn from the 148 eligible GPT double-read papers
plus 225 from the remaining 2,750 production papers, stratified by quintile; inclusion
probabilities are recorded in the draw file. Fresh papers are excluded against all prior cohorts
by **both** paper_id and DOI (one DOI-alias collision was caught and removed).

Model: Opus 5 (`claude-opus-5`), default effort, five papers per isolated session.

**Known limitation:** teammates share this filesystem, so their isolation is instructed rather
than sandbox-enforced — weaker than the external extractors' isolation.

### 1.4 Cofold predictions

| | |
|---|---|
| Machines | A `ai-gpu-a100` us-central1-a · B `ai-gpu-a100-b` us-central1-b (both SPOT) |
| Project | `braided-course-312015` |
| Remote output | `~/v93_cofold_out/` |
| Local mirror | `data/v93_cofold_out/{A,B}/` |
| Driver | `~/v93_driver5.sh` (fresh `_att_$try` workspace per attempt; harvests into `predictions/<KEY>/`; no npz deletion) |
| Backup | `scripts/ops/sync_v93_loop.sh`, 20-minute loop, non-destructive, **no `--delete` anywhere** |

Complex identity key = `<LIGAND_CHEMBL>__<TARGET_CHEMBL>` = the `predictions/<KEY>/` directory name.
Historical inventory: **39,973 unique prediction keys** already on local disk (an earlier report of
~8k was wrong — it used `-maxdepth 6` and missed `data/complexes/`).

**macOS cron cannot read `~/Documents` without Full Disk Access**, so the original crontab entry
never fired. Use the loop script, not cron.

**When `gcloud` auth expires** it cannot be refreshed non-interactively and every
`gcloud compute ssh` fails. This does NOT blind the campaign: reach both machines directly with
the key the backup already uses, which does not depend on gcloud credentials —

    ssh -i ~/.ssh/google_compute_engine shaharh_quris_ai@34.122.110.203   # A
    ssh -i ~/.ssh/google_compute_engine shaharh_quris_ai@34.58.101.170    # B

Only `gcloud compute instances list/start` (preemption detection and restart) genuinely needs
`gcloud auth login`.

---

## 2. Frozen decisions — do not relitigate

- **Extraction methodology is frozen at v9.3.** No new scientific extraction rules, no v9.3.1
  rules, for the Claude cohort. Verified byte-identical between the shipped archives and the repo:
  `DISPATCH_BRIEF.md d7a2af97759bbcbc`, `RULES.md 1343231deb05762a`,
  `CLARIFICATIONS.md cf1bc17a3e5dabe7`, `check_my_submission.py 29291a923b06b397`.
- **The checker must be run with the packet**: `check_my_submission.py answers/<id>.json
  tasks/<id>.json`. Without the packet it silently skips all quote verification and emits false
  "range or plural" errors on legitimate labels.
- **Safeguard-blocked papers stay excluded and documented. No coordinator fallback reading.**
- **Every workspace must be verified to hold five complete assignments before dispatch.**
- Metrics policy: primary MAE, secondary Spearman; never report pooled multi-target R².
- Evaluation: **no composite leaderboard.** The three questions (does an explicit plan help; does
  intervening redirect chemistry; can historical SAR be recovered) stay separate.
- Splits must **not** be frozen until the Claude campaign completes; shared papers and duplicate
  readings must not cross splits. Seed 20261222.

---

## 3. Completed analyses — do not redo

- **Cofold scientific verification, 7 items** — delivered as `v93_cofold_verification.zip`
  (1,699,491 B, sha256 `83eabb765a76195f…`). Covers target relevance, parent/product roles,
  sequence/construct, covalent handling, inference protocol, prediction quality, deduplication.
- **Consolidated scientific assessment** — `v93_scientific_assessment.zip` (1,033,517 B). All 8
  sections present including dose-comparability (459/200,013 = 0.23%) and packet-side
  unassessables. **Complete, not outstanding.**
- **Queue correction** — applied; parent-first, product-only filler removed. Parent–target
  complexes 3,437 → 7,230; quantitative comparisons 16,193 → 33,604; distinct papers 927 → 1,606.
- **ZAP70 anchor claim 0.469 is NOT reproducible.** The honest rebuild is 0.723; one-leg pair
  leakage was worth 0.163 MAE. Never quote 0.469.
- **ZAP70 target identity is CHEMBL2803, residue Cys346.** Anything labelled CHEMBL4899 or Cys560
  is stale.

---

## 4. Open defects (recorded, deliberately not fixed mid-campaign)

All in `data/v93_claude_cohort/incidents/INCIDENTS.jsonl` with verification detail.

1. **Unrendered lost tables.** `page_render` classes an announced table body-present / lost /
   inconclusive; only *lost* gets a render. Over 1,983 packets: 8,297 announced, 5,016 bodies
   present, 2,253 lost-and-rendered, **1,028 inconclusive with no render**, affecting 681 papers
   (34.3%). **Caveat required: inconclusive detection is not confirmed table loss**, and the 3k
   GPT extractors had PDF access, so do not assert they failed to inspect those tables.
2. **Stub table objects.** A raster-lost table's caption and footnotes still reach the text layer,
   leaving a 1–2 row stub in `tables[]` at that table's position; a `table_ref` then scopes to the
   stub and the checker reports "probably truncated" when the table is absent. **395 objects are
   strictly stub-shaped (≤2 rows)** — the defensible floor. A looser test gives 1,524 packets /
   4,547 surplus objects but is an **upper bound only**; do not quote 76.9% as a defect rate.
3. **OCR stem map is one-directional** (digit→letter only). `_stems_of('6l')` → `['6l']`, so a
   1984-era scan printing `61` for `6l` makes a real pair unreachable (doc_8166, `6a → 6l`).
   Fix candidate: make the map bidirectional.
4. **House-code labels fail rule 2.** `_stems_of('4, HS665')` never yields `4`, so prose printing
   bare `4` cannot satisfy a `prose_names_pair` record. **Survives the packet** — distinct from the
   comma/hyphen false positive.
5. **Mojibake in packet text.** U+2032 PRIME → ASCII apostrophe; `>=` → `g`; `<=` → `e`; U+2212
   MINUS in ranges the checker's matcher rejects; micro sign dropped. Matters because quotes must
   be verbatim and are matched literally.
6. **Undocumented enums.** The checker enforces allowed values for `basis` and `intent_class` that
   do not appear in RULES.md.

### My own dispatch defects (both corrected in the template, neither re-run)
- Step 5 originally omitted the packet argument. Damage was one session: 57 pair sides in
  doc_74184 / doc_89227, since fully restored to verbatim spelling.
- The prompt named only `answers/<id>.json` and forbade files outside `answers/`, suppressing
  DISPATCH_BRIEF line 50's `<doc_id>.meta.json`. Result: three meta conventions coexist
  (sidecar files, an embedded `extraction_meta` key, and none). **The ingest must tolerate all
  three.**

---

## 5. Evaluation suite

Spec: `experiments/covalentformer/v9_3_1/CovalentFormer_evaluation_v2.md` (sections 7–9 supersede
conflicting defaults in 1–6). Package root: `src/covalentformer_eval/`.

Develop against §1.1, the authoritative reference. The scoring core, MaxTan, generation metrics,
test fixtures and model interfaces have **no dependency** on the reproducibility re-ingest.

Supplied: `data/v9_3_1_external/Pocket_screen.csv` (2,558 rows) — a discovery list, not a
validated case set.

**Open question requiring a decision: C1–C4.** There is no single canonical implementation in the
repo; the criteria appear across at least eight scripts. The exact implementation behind the
reported ZAP70 results must be located and competing definitions documented **before** choosing.

**Pending downstream analysis:** compare extraction coverage, quantitative outcomes and reasoning
recovery between engines on the **300 shared papers**, stratified by table availability, using
identical packet evidence. No new extraction or audit campaign.

---

## 6. WITHDRAWN FIGURES — check here before re-deriving any count

Every figure below was measured, reported, and then found wrong. They are kept because
re-deriving one is the likeliest way to lose a day, and because a corrected number that is not
recorded next to its error tends to come back.

| Figure I reported | Status | Correct value |
|---|---|---|
| 22,772 historical complexes | **WITHDRAWN** — hardcoded 8-store list | **34,012** (full `data/` sweep) |
| 9,224 unresolved complexes (45.7%) | **WITHDRAWN** — absence tested against a potency subset | **0 unresolved; 100% resolve** |
| 323 queue mismatches / 53 concerning | **WITHDRAWN** — same subset error | **151 mismatches; 97.0% consistent** |
| 1,049 complexes still required | **WITHDRAWN** — ignored inventory and in-flight jobs | **494** |
| 8,052 multi-target unresolved (45.6%) | **WITHDRAWN** — candidates drawn from all of ChEMBL | **7,483 (42.4%)** |
| 895,000 pair rows | **WITHDRAWN** | see §1 (91,073 pairs) |

**The recurring cause, stated once so it is not relearned:** testing *absence* against an
incomplete source, or scoping a candidate set more widely than the question. Two specific traps:

1. `data/overlapping_assays/extracted/activities_minimal.csv` is a **potency-focused subset**, not
   all of ChEMBL. The full local database is `~/.data/chembl/36/chembl_36.db` (29.7 GB, 24.3M
   activities, 2.88M molecules, 17,803 targets). **A failed lookup is not proof of incorrect
   attribution.**
2. A hand-maintained list of store directories silently omitted six stores holding 11,240
   complexes. `target_attribution.py` now walks `data/` generically. An undercount here is
   expensive in exactly one direction: it makes computed work look missing and schedules GPU time
   already spent.

---

## 7. Completed 2026-12-23 — target attribution mandate, ALL ITEMS CLOSED

- **`role_v2` recovered**, not reimplemented. Reverse-engineered from `item1_manifest_v2.csv`
  (its generating code was not in the archive) and reproduces it **5,000/5,000**.
  Module `experiments/covalentformer/v9_3_1/role_v2.py`, 10 tests in
  `tests/covalentformer_v931/test_role_v2.py`.
  Precedence: `reasoning+endpoint > reasoning > endpoint > counter_screen > synonym >
  sole_measured > UNRESOLVED`.
  **Counter-screen is LOW precedence.** Testing it first mislabels 11 of 5,000 rows, 9 of them as
  the highest-confidence tier. Evidence of intent outranks evidence of measurement. Named
  regression test.
- **Live queue 100% attributed** (the original manifest covered 36%): 5,022 jobs, 4,898 confident,
  124 needing reconciliation (106 UNRESOLVED_multitarget, 18 counter_screen).
- **Live complex manifest**: `data/v93_claude_cohort/live_complex_manifest.csv`, 5,022 rows,
  21 columns including SHA-256 sequence hashes, backup status and pair linkage.
  **622 targets, 622 unique exact sequences — a clean 1:1.** On this queue the hash found nothing
  the length check missed; the general concern about length is still correct, it just did not bite
  here.
- **Multi-target resolution**: `data/v93_claude_cohort/multitarget_resolution.csv`, 17,651 rows
  keyed by `pair_uid` + `episode_uid`. 4,043 confident_single / 5,261 measurement_single /
  864 multiple_legitimate / 7,483 unresolved. Extraction records unmodified; no pair forced to a
  single target; no evidence-quote text in the output.
  **Honest limit: 34% stay unresolved even when scoped to the paper.** Literal target-name
  matching cannot recover design intent from reasoning that says "the receptor", and 1,994 parents
  have no ChEMBL single-protein activity at all. **Not closable by more ChEMBL work** — it needs
  the paper read.
- **29 cofold jobs fail deterministically** on `atom with a name longer than 4 characters` (large
  peptidic ligands, chlorine past index 99). Retrying is futile.
  **Final denominators: 4,993 achievable, 4,965 after deferrals — NOT 5,022.** Reporting against
  5,022 shows 29 phantom gaps and sends someone hunting a fault that does not exist.
- **39 jobs deferred** for attribution ambiguity (23 on A, 16 on B), moved to
  `~/v93_deferred_attribution/`. Moved, never deleted. No completed prediction touched.

### Follow-on cofold queue — prepared, NOT started

`data/v93_claude_cohort/required_complexes_quant_obj_hyp.csv`, **494 complexes** ranked by pairs
unlocked, deduplicated against historical ∪ completed ∪ in-flight ∪ pending ∪ deferred.

| Budget | Pairs | Pairs/complex | GPU-h |
|---:|---:|---:|---:|
| 100 | 1,066 | 10.7 | 0.8 |
| 250 | 1,353 | 5.4 | 1.9 |
| 494 | 1,597 | 3.2 | 3.8 |

The tail is poor value: the last 244 complexes return 1.0 pairs each. **Recommendation: 250.**
Awaiting the user's cut point. Within the approved 1,049 budget either way.

## WITHDRAWN 2026-12-23 (second batch) — cofold denominator and failure diagnosis

| Reported | Correct | Why it was wrong |
|---|---|---|
| 5,022 jobs scheduled | **5,063** distinct identities | Counted queued yamls at a moment when 39 had already been moved to the deferral directory and 2 had completed before deferral. Subtraction from a moving set, not a count of identities. |
| 4,993 achievable denominator | **see table below** | Derived as 5,022 − 29 assumed failures. Both terms were wrong. |
| 29 deterministic failures | **22 unfinished**, cause UNKNOWN | Zero `.failed` files and zero `PERMANENT FAILURE` log lines exist on either machine. The driver never recorded a permanent failure. |
| Failures caused by atom names >4 chars (`CL120`) | **Not supported; withdrawn** | Re-tested all 20 lost ligands on A: none produces an atom name over 4 characters under per-element or global-index naming. The largest has 126 heavy atoms and a single chlorine at index 25 (`CL25`). The error string appears in no current log. The diagnosis was carried forward from an earlier driver's output and never re-verified. |

### Authoritative denominator, from job identities (not subtraction)

Computed by collecting every yaml basename, every `_model_0.cif` and every `.failed` entry from
both machines and intersecting the sets.

| Quantity | Count |
|---|---|
| Distinct complex identities ever scheduled | 5,063 |
| Successful unique complexes (a structure exists) | 3,316 |
| Permanently failed, recorded as such | 0 |
| Deferred for attribution, not completed | 37 |
| Still outstanding | 1,710 |
| *of which silently lost (see below)* | *22* |
| **Modeling-eligible successful complexes** | **3,211** |

Success and modeling eligibility are separate axes and are reported separately: of 124 complexes
flagged not-confident in the live manifest, 105 had already completed. Their files are preserved;
they are excluded from modeling, not from the success count.

### Live defect: 22 jobs marked done without a structure

22 jobs sit in `.done`-marked chunks with no structure anywhere, no `.index` entry and no failure
record: 20 on A (`chunk_010`, all target CHEMBL1855) and 2 on B (`chunk_057`, CHEMBL304). The
`.done` marker made them invisible to every subsequent pass. Markers moved aside (not deleted) on
2026-12-23; the chunks will be re-run at the queue boundary, and the driver's own reconciliation
skips the jobs that already have structures, so only the 22 are recomputed.

Because the atom-naming diagnosis is withdrawn, these were never shown to fail deterministically.
Re-running is the cheapest way to learn whether they fail at all.
