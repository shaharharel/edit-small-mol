# Compatibility audit · 1 January 2027, Israel time

**The contract is consistent. Packet selection is not fully consistent.** The restored
GPT preparation match uses `--keep-original usable`. The historical Claude missing-packet
wrapper and the observed B03 wrapper use `usable+lost`. The latter also surfaces
some collapsed low-coverage originals in the main tables array. Original evidence
remains in tables_original under the former option. Extraction outcomes may change.
No inference about the direction of bias follows. Do not pool these variants as
identical without sensitivity analysis. The canonical default uses the GPT-reproduced
behavior. B03 remains exclusively under the external coordinator.

| Population | Verified assignment and lineage | Differences and unknowns |
|---|---|---|
| CF-v93-GPT-3K / B01 | 630 verified ZIPs, 3,000 papers, 3,150 readings. All four bundle files match in every ZIP. Coordinator identifies gpt-6.1-terra and high effort on sampled records. | 3,041 passed, 99 outstanding, 10 excluded. 2,991 papers in reference table. Coordinator model is not independent server attestation. |
| CF-v93-Claude-2K / B02 | 2,300 papers, 2,375 assigned readings, 2,297 reference papers. Archived checker sweep records MD5 62a41d5810900daebff56f1fb8cefc63 matching production. | 2,359 passed, 13 outstanding, one excluded, two unreported. Model literal in checker_sweep_claude.py lines 141 and 150 is not runtime evidence. Historical full workspace bundle and all raw answers unavailable. Missing-packet wrapper does not prove every paper used its policy. |
| CF-v93-Shared300 | 300 common document IDs verified from actual assignments and DOI consistency. | Intentional cross-reader comparisons, not new publications. |
| SARsmith-5K | Union of 5,000 assigned documents. GPT and Claude table exports retain duplicate readings. | Assignment is not a success count. Some readers exhausted checks. Never silently collapse the cross-engine overlap. |
| SARsmith-12K v1 | Core rows in the frozen split files. 9,398 / 1,124 / 1,967 records and 921 / 112 / 190 papers. | Derived benchmark, not a separate extraction run. No split regeneration. |
| SARsmith-Extended v1 | Raw train / validation / test 85,233 / 10,762 / 20,391, eligible 78,652 / 9,690 / 18,603. Publication partition checked disjoint. | Eligibility is from the sealed campaign files. This audit does not rederive all downstream filters from raw submissions. |
| B03 | 3,000 unique documents, 150 duplicate readings, 630 sessions. All selected ChEMBL IDs and label counts verified in release 36. Zero overlap with historical assignments, exclusion list, or benchmark splits. Five pilot workspaces match all four files and starter. | Extraction completion and actual served models unknown. At 13:50, 508 of 2,501 final packets carried collapsed original tables versus 0 of 3,150 GPT readings. Stage 1 of s3 logged failure, three short inputs elsewhere skipped. Snapshot only. |

The pool has 13,047 source PDFs, 12,870 unique eligible DOIs, 5,211 historical
exclusions, 7,659 pre-B03 candidates and 4,659 remaining. The immutable compressed
pool contains eligible records only. ChEMBL matching uses document DOI and 8–600
distinct non-null compound keys. Answer keys join compound_records by molregno to
compound_structures and retain ambiguous labels. The keys stay coordinator-side.
All outputs are subject to transliteration, PDF extraction and label-resolution errors.

## Evidence

- `src/sarsmith/extraction/protocol.json` contains the full SHA-256 values. Production
  prefixes are 1343231deb05762a, d7a2af97759bbcbc, cf1bc17a3e5dabe7 and
  29291a923b06b397 for rules, brief, clarifications and checker respectively.
  The other checker starts b84383643141d234.
- `history.py` reads actual GPT dist archives and timing records, the nested
  CovalentFormer_D5K_review_v1.zip in SARsmith_recovery_20261225.zip, archived
  Claude sessions and the current manifests. `history.json.gz` retains assignments,
  coordinator evidence, GPT PDF/packet hashes, exclusion reasons and split membership.
  `batches.json` maps historical names. An absent record is not an observed failure.
- Two GPT fixture papers doc_13401 and doc_47123 differed in table contents under
  usable+lost. Only changing to usable restored both, normalizing the location and
  cache-hit flag of page directives. All five PNGs match byte for byte. The replay
  matched all 47 pair identities and both parent and product SMILES, 9 episodes,
  144 outcomes, 2 hypotheses and 5 associations. A known rejected submission failed.
  A recovered Claude CSV check verifies reading, episode and pair ID derivation only.
- The B03 driver was reviewed for independent sessions, reader telemetry, turn
  persistence and retries. The new package preserves these concepts and uses its
  own isolated adapter. It does not import code from the active batch. Provider CLI
  behavior and live model identity require separate authorized qualification.

## Update at 14:02 Israel time

The s3 rebuild now contains 492 final packets. [The read-only snapshot](extraction-b03-observed.json)
covers 2,993 unique prepared publications and lists seven missing DOIs. Six have
explicit short-text messages. The remaining DOI, 10.1021/jm4001538, needs separate
reconciliation. 608/2,993 packets surface at least one collapsed original table.
The B03 pilot log requested claude-opus-5 with concurrency five. No served model
is established by the launch line alone. The five prepared workspaces match all
four scientific files and the GPT starter. Re-run the read-only audit with
`python -m sarsmith.extraction.audit /absolute/path/to/B03` and capture stdout
outside B03. This worktree never launches B03 readers.

The detached clean checkout at 0ce16ab passed doctor, 10 tests and replay
against external inputs. Both historical fixtures matched the archived normalized
packet, identifiers and SMILES. The recovered Claude tables passed UID replay.
No live provider calls were made.

## Replacement reconciliation at 14:04

The external owner has since prepared seven replacement packets. All 3,000 final
packet identities match the selected list minus seven quarantined originals plus
the seven replacements, with no historic overlap. 610/3,000 carry a collapsed
original. The original 630-session manifest still named the pre-replacement cohort
when checked. Preserve that assignment separately from the replacement ledger.
Both sets are reserved, leaving 4,652 eligible unreserved PDFs. See
`src/sarsmith/extraction/reservations.json` for the explicit diff and packet hashes.
