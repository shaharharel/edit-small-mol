# External-extractor readiness materials

Prepared for the paid external extraction stage. **No external extraction is authorised**: the
internal pilot must be completed, reviewed and explicitly approved first. These are materials, not a
dispatch.

## What is here

| file | audience | ship to candidates? |
|---|---|---|
| `EXTRACTION_INSTRUCTIONS.md` | a medicinal chemist who has never seen this project | **yes**, with the rules document |
| `VOCABULARY_REFERENCE.md` | the same | **yes** |
| `QUALIFICATION_EXERCISE.md` | a candidate, before they are paid to extract | **yes** |
| `QUALIFICATION_ANSWER_KEY.INTERNAL.md` | whoever marks the exercise | **NO — never, under any circumstances** |
| `PRODUCTION_ESTIMATE.md` | internal: cost, throughput, blockers | no |
| `CONTRACT.candidate.md` | the candidate edition of the rules — **generated, never edited** | **yes**, in place of the source document |
| `make_candidate_edition.py` | regenerates the above from the source at a named hash | no (ours) |
| `VERSION_MANIFEST.md` + `make_version_manifest.py` | both; the external team rebuilds it to verify what they hold | **yes** |

If a candidate has seen the answer key, their result is void and they must be re-qualified on a fresh
item set.

## How these relate to the rules document

The rules document is the specification. These materials **reference rules by number and by meaning**
and quote no long passages, so that the rules can be revised without silently invalidating the
instructions. Where any of these documents and the rules differ, **the rules win**, and the
discrepancy should be reported.

Two things follow from that:

- **Re-sync before any dispatch.** Regenerate the candidate edition, rebuild the version manifest,
  and re-read any rule these materials name. The rules changed materially and repeatedly while these
  were being written, and every substantive change was folded back in; the next change will not fold
  itself in. The manifest's **enum-block hash** is the one to watch: it is the part of the rules these
  materials and the checker both depend on, which is why it is hashed separately from the document.
- **The candidate edition of the rules document is GENERATED, never written.** `CONTRACT.candidate.md`
  is derived from the source document by `make_candidate_edition.py`: the revision chronology, internal
  paper identifiers, reader ids, repository paths and version numbers are stripped, the rule and its
  reasoning are kept, and worked examples are cited by DOI. **Do not edit it and do not hand-patch it**
  — regenerate it. A hand-copied edition would be a second place for the enumerated vocabulary to
  drift, which is the failure this project has already had once.

  The generator refuses to write unless it verifies three things: no banned pattern survives; the
  enumerated-vocabulary block is carried through **byte-identical**, hashed on both sides; and every
  rule heading in the source survives into the output. The version manifest reports **which source
  hash the edition was generated from**, so a stale edition shows as stale rather than merely present.
