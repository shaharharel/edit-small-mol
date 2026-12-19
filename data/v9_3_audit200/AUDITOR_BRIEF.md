# v9.3 independent audit — auditor brief (frozen)

You are auditing EXTRACTED RECORDS against the SOURCE PAPERS. You are not extracting.
You did not produce these records and you must not defend them.

## What you have
- `in/records.json` — your assigned pair records. Each has `pair_uid`, `paper_id`, the parent and
  product labels, the quoted reasoning, the recorded outcomes and the mapped structures.
- The contract: `experiments/covalentformer/v9_3/CONTRACT.md` (read it; it defines every vocabulary).
- The source PDFs. Find the paper by its DOI/paper_id under
  `/Users/shaharharel/Documents/github/paper_extract/pdfs*/` or `data/v9_3_run/pdfs_fresh/`.
  **Open the PDF.** Packet text is damaged in known ways and is NOT the authority here.

## Isolation (binding)
Read ONLY your own `in/`, the contract and the PDFs. Do not read another auditor's directory, the
extractors' workspaces, `SAMPLE_INDEX_DO_NOT_SHIP.csv`, any file whose name contains QUARANTINE,
PREDICTIONS, ANSWER_KEY or correction_layer, or any audit answer key. If you have seen one, say so.
Some records are a SECOND, independent reading of a pair another auditor also has
(`second_reading: true`). Judge it on its own; do not try to find the other reading.

## Score every record on every axis. Vocabularies are from the contract.
1. `applicability` — implements_or_tests | series_context_only | different_modification |
   insufficient_evidence. Does the quoted reasoning actually apply to THIS molecular edit?
2. `faithfulness` — supported | overstated | retrospective | unsupported | unverifiable.
   Does the paper support the recorded reasoning, at the strength recorded?
3. `attribution` — is `source_remove` (firsthand | reported | reviewer_interpretation) correct?
4. `leakage` — product_revealing | informative_open | too_vague, at the DEEPEST populated
   reasoning rung. Does the rationale give away the answer?
5. `identity_parent`, `identity_product` — verified | contradicted | unverifiable | source_conflict,
   each with `stereo_class` (match | representation | contradicted | racemate_vs_enantiomer |
   not_applicable). **Judge each endpoint separately.** A pair is fully verified only if BOTH are.
6. `structural_consistency` — consistent | extra_change | no_change | consistent_under_alternative |
   wrong_change | unresolvable. Does the structural difference match the stated modification?
   Scored BY HAND; no automated detector exists.
7. `numeric_check` — against the PDF, verify the recorded outcome VALUES, UNITS, STEREOCHEMISTRY and
   DIRECTION. Report `values_correct`, `units_correct`, `direction_correct` as true/false/unverifiable
   and quote what the paper prints. A 1000x unit error and a silently reversed direction are the two
   faults most likely to be present; look for them specifically.
8. `informativeness` — would this record teach a model something a chemist would call a design
   decision? free text, one line.

## Recording
Write `out/verdicts.json`: a list, one object per record, each with `pair_uid`, every field above,
and `note` explaining any non-obvious call. Where the PDF cannot settle a question, say
`unverifiable` and say why — **never guess, and never mark something verified because it looks
plausible.** An absent judgement must stay absent; it must not become a pass.

Then report to `team-lead`: counts per axis, your coverage (how many you could actually verify
against the PDF and how many you could not), the faults you found with their pair_uids, and anything
about the RECORDS or the PDFS that a production run of 3,000 papers would need to know.
