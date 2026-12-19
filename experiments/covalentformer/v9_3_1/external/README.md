# External-extractor readiness materials

Prepared for the paid external extraction stage. **No external extraction is authorised**: the
internal pilot must be completed, reviewed and explicitly approved first. These are materials, not a
dispatch.

## The shippable set is BUILT, not copied

```
python3 experiments/covalentformer/v9_3_1/external/make_candidate_bundle.py
```

That writes `data/v9_3_1_external/candidate_bundle/` — **the only thing that is ever sent to a
candidate** — and refuses to write at all if anything internal reached it, naming the offender.
**Never assemble a dispatch by hand, by `cp -r`, or by zipping this directory.**

Until that script existed, the shippable and the internal materials sat in one directory and the only
thing keeping the answer key out of a contractor's hands was the sentence in the table below. By our
own rule, a candidate who has seen the key must be re-qualified on a fresh item set — so one `cp -r`
voided the round. A convention one shell command away from that is not a control. Three things the
convention got wrong, all of which the build now refuses:

- the **round-pinning note** and the **manifest builder** were both marked *ship*, and both name the
  answer key and enumerate our entire repository layout;
- the **page-rendering module** looked like a tool a candidate needs. It embeds **fifteen auditor
  verdicts on named internal records**, and the build's verdict-row clause refuses it even if someone
  adds it to the shippable list;
- the instructions promised *"the tooling is supplied with your packet"*, which is what made shipping
  that module look obligatory. Rendering is now described tool-agnostically — any viewer at
  170–400 dpi.

## What is here

| file | audience | in the candidate bundle? |
|---|---|---|
| `EXTRACTION_INSTRUCTIONS.md` | a medicinal chemist who has never seen this project | **yes** |
| `VOCABULARY_REFERENCE.md` | the same | **yes** |
| `QUALIFICATION_EXERCISE.md` | a candidate, before they are paid to extract | **yes** |
| `CONTRACT.candidate.md` | the candidate edition of the rules — **generated, never edited** | **yes**, as `RULES.md`, in place of the source document |
| `make_candidate_bundle.py` | builds the bundle and refuses to ship contraband | no (ours) |
| `test_candidate_bundle_guard.py` | plants contraband in the staging area and proves the build refuses | no (ours) |
| `make_candidate_edition.py` | regenerates the candidate edition from the source at a named hash | no (ours) |
| `test_candidate_edition_determinism.py` | asserts the edition is byte-stable across two invocations | no (ours) |
| `internal/QUALIFICATION_ANSWER_KEY.INTERNAL.md` | whoever marks the exercise | **NO — never, under any circumstances** |
| `internal/PRODUCTION_ESTIMATE.md` | internal: cost, throughput, blockers | no |
| `internal/VERSION_MANIFEST.md` + `internal/make_version_manifest.py` | our round-pinning process; names the withheld set | no |

Everything in `internal/` is also asserted **absent by hash and by content** from every bundle the
builder writes. The subdirectory makes the separation legible; the build is what enforces it.

The bundle additionally contains two files that exist nowhere else, because they describe the bundle
and are generated with it: a `README.md` index and `BUNDLE_MANIFEST.json` + `verify_bundle.py`, which
let the external team confirm they hold what we think they hold without being handed our paths.

If a candidate has seen the answer key, their result is void and they must be re-qualified on a fresh
item set.

## The checker ships verbatim, and that exemption is quantified

`tools/check_my_submission.py` and `tools/outcome_semantics.py` go into the bundle **byte for byte**.
We grade with those bytes; an extractor disputing a rejection must be able to show which bytes they
ran; a derived checker would be a different measurement whose equivalence we would then have to
prove. Their comments and docstrings carry internal references — paper ids, finding ids, record
coordinates, the test-suite path — which are noise to a contractor, not grading secrets.

That is the **one** clause they are exempt from, granted by name in `VERBATIM_TOOLS` with its reason,
and the build **counts every reference they carry** and records it in
`data/v9_3_1_external/CANDIDATE_BUNDLE.provenance.json`, so the exemption is measured rather than
assumed. Everything else still applies to them: a verdict row, an answer-key fingerprint, an absolute
local path or an agent name in either file refuses the build. Removing those references cleanly is
possible — stripping comments is provably behaviour-preserving, the AST is unchanged — but it needs a
second generator, a handful of docstring and message substitutions, and it changes the identity story
from *same bytes* to *same parse tree*. It is a decision, not an oversight; it is not taken here.

## How these relate to the rules document

The rules document is the specification. These materials **reference rules by number and by meaning**
and quote no long passages, so that the rules can be revised without silently invalidating the
instructions. Where any of these documents and the rules differ, **the rules win**, and the
discrepancy should be reported.

Two things follow from that:

- **Re-sync before any dispatch.** Regenerate the candidate edition, run
  `test_candidate_edition_determinism.py`, rebuild the version manifest, rebuild the bundle, run
  `test_candidate_bundle_guard.py`, and re-read any rule these materials name. The rules changed
  materially and repeatedly while these were being written, and every substantive change was folded
  back in; the next change will not fold itself in. The manifest's **enum-block hash** is the one to
  watch: it is the part of the rules these materials and the checker both depend on, which is why it
  is hashed separately from the document. The bundle build refuses outright if the edition is stale,
  so a superseded edition cannot be shipped by inattention.
- **The candidate edition of the rules document is GENERATED, never written.** `CONTRACT.candidate.md`
  is derived from the source document by `make_candidate_edition.py`: the revision chronology, internal
  paper identifiers, reader ids, repository paths and version numbers are stripped, the rule and its
  reasoning are kept, and worked examples are cited by DOI. **Do not edit it and do not hand-patch it**
  — regenerate it. A hand-copied edition would be a second place for the enumerated vocabulary to
  drift, which is the failure this project has already had once.

  The generator refuses to write unless it verifies five things: no banned pattern survives; the
  enumerated-vocabulary block is carried through **byte-identical**, hashed on both sides; every rule
  heading in the source survives into the output; no substitution scars were introduced into the prose;
  and **nothing that varies between runs reached the hashed bytes.** The version manifest reports
  **which source hash the edition was generated from**, so a stale edition shows as stale rather than
  merely present.

- **The edition's bytes are a pure function of its source — this is a guarantee, not a nicety.** No
  timestamp, no paths, nothing per-run; generation time lives in the provenance sidecar. The edition's
  hash has two jobs that a per-second-varying hash cannot do: confirming a contractor holds the
  document we think they hold (two parties with byte-identical editions would compute different hashes,
  so the check would always fail and be ignored within a week), and detecting a hand-patched edition
  (any mismatch would be indistinguishable from "regenerated a second later"). This was a real defect,
  found by regenerating five times and getting four agreeing hashes and one that differed by one digit
  of a timestamp on line 3, where `diff` showed nothing. `test_candidate_edition_determinism.py`
  asserts it by running the generator as **two separate processes across a second boundary** — the
  exact condition that exposed it — and is the fifth guarantee, sitting beside the four content ones.

  **The bundle inherits the same property.** Its files are a pure function of their sources, its
  manifest carries no timestamp, and the build asserts that nothing per-run reached it. Generation
  time lives in the bundle's provenance sidecar, outside the bundle, for exactly the same reason.
