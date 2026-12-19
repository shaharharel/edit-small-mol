# Reproducible version manifest — what it is and how to use it

**INTERNAL. This note names the withheld set and our repository layout, so it is not shipped.**
An earlier revision of the README marked this file and its builder *ship to candidates*; both
enumerate every internal path, the answer key's among them. `make_candidate_bundle.py` now
refuses any bundle that contains either, and what the external team gets instead is the bundle's
own `BUNDLE_MANIFEST.json` and `verify_bundle.py` — the same hash-identity guarantee, with none
of our paths in it.

An external team cannot reproduce a run from our paths. They do not have our directory layout, and
they should not need it. What they need is **every artefact identified by content hash**, so that a
later disagreement is settled by asking *"which bytes did you have?"* rather than *"which version did
you mean?"*.

## Build it

```
python3 experiments/covalentformer/v9_3_1/external/internal/make_version_manifest.py
```

Writes `data/v9_3_1_external/VERSION_MANIFEST.json`. Standard library only, by design: the manifest
must be rebuildable by anyone, the external team included, with no environment to install.

## What it records

| key | contents |
|---|---|
| `artifacts` | one entry per **role**, each with sha256, byte size and the local path at build time. Roles are stable across rounds; **paths are not, and the hash is the identity** |
| `artifacts.rules_enum_block` | the rules document's machine-readable vocabulary block, **hashed on its own**, plus every field and its allowed values parsed out |
| `withheld_from_candidates` | artefacts that must never reach a candidate: the qualification answer key, the production estimate and this note. Recorded **by hash** so the bundle build asserts their absence from everything it ships, not merely their absence by filename. A withheld role whose file has moved is reported in `missing_roles`, because absence cannot be asserted against bytes we cannot read |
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
   `candidate_edition_provenance.stale` is `false`, then **build the candidate bundle and run
   `test_candidate_bundle_guard.py`**. Quote the `rules_document_candidate_edition`, `rules_enum_block`
   and `checker` hashes in the dispatch itself, and the bundle's roll-up hash with them. An extractor
   who later disputes a rejection must be able to show which of them they held — which is why the
   bundle carries its own manifest and the submission metadata asks for the roll-up back.

   The bundle build is the gate, not a step: it refuses to write if the edition is stale, if any
   withheld artefact is present by hash or by content, if any document carries an internal reference,
   or if any file carries a verdict row. A dispatch assembled any other way has had none of those
   checks.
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
