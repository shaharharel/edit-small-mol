# Reproducible version manifest — what it is and how to use it

An external team cannot reproduce a run from our paths. They do not have our directory layout, and
they should not need it. What they need is **every artefact identified by content hash**, so that a
later disagreement is settled by asking *"which bytes did you have?"* rather than *"which version did
you mean?"*.

## Build it

```
python3 experiments/covalentformer/v9_3_1/external/make_version_manifest.py
```

Writes `data/v9_3_1_external/VERSION_MANIFEST.json`. Standard library only, by design: the manifest
must be rebuildable by anyone, the external team included, with no environment to install.

## What it records

| key | contents |
|---|---|
| `artifacts` | one entry per **role**, each with sha256, byte size and the local path at build time. Roles are stable across rounds; **paths are not, and the hash is the identity** |
| `artifacts.rules_enum_block` | the rules document's machine-readable vocabulary block, **hashed on its own**, plus every field and its allowed values parsed out |
| `withheld_from_candidates` | artefacts that must never reach a candidate — currently the qualification answer key. Recorded **by hash** so a dispatch check can assert its absence from everything it ships, not merely its absence by filename |
| `candidate_edition_provenance` | for the generated candidate edition of the rules, **which source hash it was built from**, the live source hash, and whether it is `stale`. "Present" is not the question for a derived file; "derived from what" is — an edition generated from an older revision is worse than an absent one, because it looks shippable |
| `packet_sets` | every task packet, hashed individually, plus an order-independent roll-up hash per set and the file count |
| `python`, `dependencies` | the interpreter the manifest was built with, and the statement that nothing outside the standard library is required |
| `git` | commit, branch and dirty flag — **for our traceability only.** A commit id is meaningless to a team without this repository |
| `missing_roles` | any role whose file was absent at build time. A non-empty list means the manifest is incomplete and says so rather than silently omitting a row |

## Why the vocabulary block is hashed separately

It is the half of the rules that the checker must agree with, and it is the part most likely to change
without the surrounding prose changing. Hashing it on its own lets an external team confirm that the
vocabularies they worked to are the ones we graded against, even when the prose has moved around them.
This has already bitten us once: a rule added a value to the document while the checker still rejected
it, which would have bounced every record of that kind ever submitted.

## What a round must pin, and in what order

1. **Before dispatch:** regenerate the candidate edition, run `test_candidate_edition_determinism.py`
   (the edition's hash is only an identity if regenerating reproduces it), build the manifest, confirm
   `candidate_edition_provenance.stale` is `false`, and quote the `rules_document_candidate_edition`,
   `rules_enum_block` and `checker` hashes in the dispatch itself. An extractor who later disputes a rejection must be able to
   show which of the three they held.
2. **With each packet set:** the per-file hash and the roll-up. A packet repaired mid-round is a new
   hash and therefore a new round for the papers it touches, not a silent substitution.
3. **With each submission:** the hash of the checker the extractor ran, as the checker reports it. A
   submission graded by one checker and re-graded by another is not a correction, it is a different
   measurement.
4. **At audit time:** the hashes of the consolidated audit tables, so a recomputed figure can be traced
   to the rows it was computed over.

## What this manifest deliberately does not claim

It pins **bytes**, not behaviour. It does not pin the PDF-rendering toolchain — that step has its own
manifest and its own owner — nor the Python minor version beyond recording it, nor the structure
database the compound labels resolve against. Each of those is a separate pinning problem and naming
them here is the honest alternative to implying this file covers them.
