# Native Codex replication • 1 January 2027

The evaluation selected the first four historical GPT production archives in filename order before reading new outputs. These are 20 unique papers, all historically accepted. This panel does not estimate cohort-wide acceptance. Historical answers stayed outside the native workspaces.

The 20 first-turn prompts were found verbatim in the corresponding original Codex logs. The new run used four fresh native Codex sessions under ChatGPT sign-in, resumed one session across its five papers, and retained all 30 turn receipts. Local turn-context records identified gpt-6.1-terra and high effort on all 30 turns. The new sandbox was workspace-write. The original launcher used unrestricted filesystem access. Model labels are client evidence and cannot guarantee identical served weights.

## Historical replay

Rebuilding from original PDFs matched all 20 portable packet objects after normalizing renderer location and cache flags. All 15 page PNGs were byte-identical. Re-ingestion with the original per-workspace batch names matched all 20 reading IDs, 89 episode IDs, 550 pair IDs, 1,226 outcome IDs, 26 hypothesis IDs and 159 hypothesis-association IDs in historical tables. Both SMILES, both compound labels, pair evidence and change quotes matched on all 550 pairs. Historical objective, hypothesis and strategy text matched for 89 episodes. Direction matched on 1,226 outcomes. These are deterministic replay findings only.

## Independent readings

| Measurement | Historical | Fresh |
|---|---:|---:|
| First-attempt passes | 15/20 | 12/20 |
| Passes after at most three attempts | 20/20 | 18/20 |
| Attempts | 25 | 30 |
| Summed active turn time in minutes | 59.04 | 27.94 |
| Episodes on 18 mutually accepted papers | 82 | 72 |
| Pair rows on those papers | 509 | 386 |
| Outcome rows on those papers | 951 | 594 |
| Episodes with a populated hypothesis | 25 | 11 |
| Episodes with a populated strategy | 6 | 3 |

Fresh wall time was 494.9 seconds. Active turn time fell by 52.7% with lower output coverage. The original log token banners and new cumulative usage fields have different reporting formats. Do not sum cumulative counters across turns or claim a cost reduction from them.

Within each paper, 362 of 502 distinct historical resolved molecular pairs were also among the 381 fresh resolved pairs. Exact directed-pair Jaccard was 362/521. Historical coverage was 72.1% and 95.0% of fresh pairs appeared in the archive. Neither side is ground truth. Distinct product labels overlapped in 354 cases out of 413 old and 362 new. Matched observed directions agreed in 182/182 unambiguous cases. Only 22 matched cases had unambiguous shared desired-direction and objective-verdict evidence. Agreement there was 22/22 each. Matching required identical compound labels, endpoint, units and raw values. The exact match policy discards naming and formatting differences. It cannot establish scientific agreement over unmatched measurements.

Both failed readings, doc_17477 and doc_47123, exhausted three attempts with rule 9 direction errors. The readers reported missing comparisons or overlapping bounds. Preserve the drafts. Never invent a direction to obtain acceptance. On doc_49694 the new reading retained the 31 series pairs but did not reproduce 17 explicit or systematic pairs. On doc_108991 the new reading recovered 25 of 49 pairs. The difference includes 4 versus 22 pairs from parent 10a. Review parent linkage, episode boundaries and outcome completeness before scaling. Do not change the frozen scientific instructions to force agreement.

The live comparison used archived inputs with the native Codex worker. The separate queue integration test replays all 20 saved outputs without new calls, exercises claim, heartbeat, restart, validation and completion, then checks repeatable accepted-only merging. A one-command 3,000-paper launch and a real Claude team via the new launcher were not exercised.

## Reproduction

Set PANEL to the saved panel root, GPT to the historical v93_prod3000 directory and TABLES to the historical parquet tables directory. In the lab quris environment run these offline commands on the existing panel. No regeneration is required.

```sh
export PYTHONPATH=src
python -m sarsmith.extraction.panel_report build "$PANEL" "$GPT"
python -m sarsmith.extraction.panel_report confirm "$PANEL" "$GPT" "$TABLES"
python -m sarsmith.extraction.panel_report compare "$PANEL" "$GPT"
```

Existing evidence is under ~/Documents/SARsmith/replay20-v93. Raw responses, intermediate reports, metadata, per-turn timing and native session IDs remain local. Native20.xlsx and the associated CSVs contain the matched comparison. The frozen inputs and protocol versions are preserved independently of the aborted expansion.
