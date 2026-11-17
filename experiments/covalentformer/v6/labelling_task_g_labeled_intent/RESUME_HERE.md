# RESUME HERE — g_labeled_intent, written 2026-10-27 10:45

State at the moment of writing, so a halt loses nothing. Read `DEFECTS_FOUND_IN_FLIGHT.md` next.

## Standing instruction from the user

> "let no[t] spawn any new labelers, finish the 20 batches then we will discuss results and
> examine how to continue"

**Do not spawn any agent — labeller or chair — until the user says so.** Let what is running finish.

## The two pools

```
labelling_task_g_labeled_intent/   3,135 pairs · 27 batches · GI00001-GI03135
                                   FROZEN fingerprint 714865179a8d
                                   crystal 1,762 / literature 1,373
labelling_task_g_leaked_supp/        547 pairs ·  5 batches · GL00001-GL00547
                                   FROZEN fingerprint 8eb2391b6438
                                   the 547 cut from the main pool for benchmark leakage; the user
                                   decided to label them and filter at TRAINING time instead.
                                   benchmark_leak.json (keyed on source_key) is what a filter reads.
```

Contract for both: `briefs/REVIEWER.md` **v10, body sha256 `ef1dc3588630`**. The hash covers
everything below the header comment, so any edit moves it. Do not edit it while labellers are live.

## Done

| what | where |
|---|---|
| frozen batch_0001, 2 labellers + **chair** | `label_out/batch_0001.json`, `label_out/raw/batch_0001_lab{A,B}.json` |
| frozen batch_0017, 2 labellers | `label_out/raw/batch_0017_lab{A,B}.json` |
| partial: 0004B, 0010B, 0014A | same directory |

## Running at 10:45 (do not restart, do not duplicate)

Frozen batches **0002–0027**, both labellers each — 34 pane teammates + 17 in-process subagents.
GL **batch_0001**, both labellers. ETA ~11:00 for most, ~11:15 for all.

## Not started, awaiting the user's decision

* chairs for frozen 0002–0027 (26) and GL 0001–0005 (5)
* labellers for GL 0002–0005 (8 agents, 427 pairs)

## Results so far

**batch_0001, n=120, two labellers + chair**

| | |
|---|---|
| share ≥1 cited anchor residue | **120/120 = 100%** |
| `intent_source` agreement | **118/120 = 98.3%** |
| verdicts | ADOPT 80 · REWRITE 32 · REJECT 8 |
| `intent_target`, both named a residue | identical 30/60 = 50%, any overlap 38/60 = 63% |
| `intent_target`, prose-inclusive | **80/80 = 100% share a residue** |
| `fate: retained` share | 45.4% labA / 49.3% labB |

**The `intent_target` field understates agreement.** It is one slot over an aim that points at
several residues, so it manufactures disagreement: on all 22 disjoint-field pairs the two labellers'
*prose* still shares a residue. Widen the field to a list, or report the prose number beside it.

**batch_0010 labB** — 120/120, PASS, retained 48%, 279 citations, 0 failures.
**batch_0017 labA** — 120/120, PASS, retained **36.3%**, 295 citations, 0 failures, words mean 51.3.

**ADOPT ran 80/120 against a brief that expected mostly rewrites.** Cause is identifiable and is the
round's transferable result: **removing compound B's crystal data from the packet beat forbidding
labellers to cite it.** The previous shape change produced 92% forbidden-distance citations and 24%
off-table residues; this one produced near zero. A rule that cannot be broken beats a rule you are
told not to break.

## Two tools that earned their keep

`tools/split_batch_packets.py` — splits a 790 KB batch page-per-pair, with a losslessness gate.
`tools/check_contacts_against_evidence.py` — re-checks every citation against A's own table.
Proved against batch_0001 labA **and** labB as positive controls, 0 failures each.

The splitter's own gate caught two bugs **in itself**: a one-token header regex that silently
**merged two pages** on the 6 corpus pages reading `target not resolved`
(`GI00864, GI01303, GI02161, GI02233, GI02756, GI03130`), and a legend skip that ran off the end on
a page with no `<= 4.5 Å` envelope band, taking the flags, `site_of_change` and both SMILES.

## Open decisions for the user

1. **Nothing is tracked by git — 0 files in either task folder**, and `.gitignore:100` ignores
   `tools/` repo-wide. The whole round is one `rm` from gone. Proposal: force-add the small
   high-value files (briefs, FROZEN, joins, chair output, defect log, the two tools) and leave
   `packets.jsonl` / `envelope.json` ignored.
2. **`fate` has now failed three times** because it is defined over `site_of_change` membership
   while the chemistry it describes is defined over what the edit does. Needs rebuilding, not a
   fourth patch. See `DEFECTS_FOUND_IN_FLIGHT.md` item 9.
3. **288 pages carry the wrong target accession** (14-3-3σ filed as `P03372`, the client peptide).
   Correction map is built and standalone: `../ACCESSION_FIX_14_3_3.json`, sha256 `3eae0eb07136`.
   Confirmed two independent ways — the pocket signature, and the deposition titles
   (`8AT9`: "Small molecule stabilizer for ERalpha and 14-3-3"). **No label is affected and no pair
   leaks** (neither accession is in the 73 `val_targets`; both checks carry positive controls).
4. Chairs are the whole un-adjudicated tail. 31 of them at ~30 min each.

## Never again, carried forward

* A gate that reports zero must prove it can report non-zero **in the same run**.
* Never key anything downstream on a pool-scoped id. `GI`/`GL` serials move; `source_key` does not.
* Test every shared function against a record from the provenance that **populates** the field.
* `name` on an Agent call makes it a pane-holding teammate (ceiling ~36 here); omit `name` for an
  in-process subagent (ceiling `CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS`, default 20). Panes do **not**
  free when an agent goes idle.
