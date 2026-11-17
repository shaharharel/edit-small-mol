# g_labeled_intent — state, and what it cost to get here

Written 2026-10-27, with `batch_0001` in flight. Read this before touching anything in here.

## What this round is

The first labelling round in this project that asks for **design intent** — what a chemist was
reaching for — rather than only what an edit does to a pocket. The two previous label families
were measured against each other by a ten-reviewer blind panel over 71 doubly-labelled edits:
99% complementary, 97% "a merged sentence would beat either", crystal labels carrying intent on
1% and paper-prose labels checkable against the table on 1%. This corpus is the attempt at that
merged sentence.

## The corpus

```
3,135 pairs · 27 batches · GI00001-GI03135 · FROZEN
  1,762 crystallographic  (direction from PDB deposition order)
  1,373 literature-mined  (direction from the paper)
2 labellers + 1 chair per batch = 81 agents
```

Every pair has: compound A's SMILES, A's own per-atom contact table, the pocket envelope,
`site_of_change`, compound B's SMILES, a `direction` block, and A-side caveats. **Nothing else.**

### What is deliberately withheld, and why

| withheld | why |
|---|---|
| the authors' stated rationale | authors write holding B's structure and potency, so their aim is contaminated by the answer. At inference the model has only A's pocket, so a label shaped by hindsight is one it cannot reproduce. |
| all potency / outcome | same reason. A fold-change in a completion is the `3.45 Å` failure in another currency. |
| compound B's measured crystal data | the model has no B structure. Also: 1,689 literature pairs have no B structure at all, so rendering it where it exists made the corpus two tasks behind one layout. |

All of it is preserved in the manifests and reachable per pair through `heldout_join.json`. **That
is the round's primary measurement**: on the 1,373 literature pairs we can ask whether a chemist
given only the model's information recovers the aim the authors actually stated. It exists only
because no labeller saw it.

## Files

```
briefs/REVIEWER.md      the contract. v9, body sha256 57af8900dc7a. The hash covers everything
                        below the header comment, so ANY edit moves it. Changelog at the end.
briefs/CHAIR_FULL.md    adjudication
batches/batch_0001..0027.txt   the pages labellers read
batch_manifest.json     the single source of every count. Nothing hardcodes a total.
pair_join.json          GI -> source_key / mined_key / builder_pair_id / batch / provenance
heldout_join.json       GI -> prose file+key and evidence file+key, per pair
packets.jsonl           the assembled pool. _evidence / paper / audit_only stripped.
FROZEN                  pool size, batches, seed, drop-list path, GI->source_key fingerprint
tools/                  make_batches, verify_output, check_label_rules, check_my_submission
```

`heldout_join_PRE_RECUT_3682_DO_NOT_USE.json` is kept deliberately. See below.

## Rules that exist because something measurably went wrong

Read `briefs/REVIEWER.md` for all of them. The ones that cost the most to learn:

* **Direction is evidence, not a coin flip.** The previous brief opened by saying nothing indicated
  which compound came first. That single sentence is why that corpus carries design intent on
  **0.04%** of 7,954 sentences — labellers were told the direction was arbitrary and correctly
  refused to write intent.
* **Rule 1c splits aim from consequence.** An *aim* may name a residue from the envelope; a
  *consequence* needs an atom that exists in compound A. On a growth edit the new group has no row
  in A's table, so a consequence about what it touches is unsupportable however plausible.
* **`fate: at_growth_point`.** Added after the pilot: on 953 of 3,135 pairs (30.4%; 16.9% crystal,
  **47.8%** literature) an attachment point is the only atom `site_of_change` offers, so rule 1e
  was *unsatisfiable*. Two pilot labellers hit it independently on every pair of a 5-pair batch.
* **The H-bond geometry was wrong in `evidence_v4` and is fixed.** The angle was measured at the
  ligand atom unconditionally — so whenever the *protein* is the donor (~2/3 of rows) it was
  measured at the acceptor — against an arbitrarily chosen neighbour, with the docstring's "near
  180° is well-oriented" backwards for X–D···A. The corrected typing *adds* H-bond calls ~16:3.
  The existing 7,954-label corpus was checked and cleared: 0 of 103 sampled sentences lose support.

## The three failure modes that produced every defect this session

**1. A defect is invisible from one side of an asymmetry.** Seven instances. Each worked correctly
on the stream someone could see:

| defect | fine on | silently wrong on |
|---|---|---|
| ligand resolution by molecular formula | pairs where formula implied structure | 519 constitutional isomers |
| deuterium in the atom map | the 3,127 pairs with no isotope | 8 pairs, 3 with a *fabricated* site of change |
| `paper_block` printing author prose | 2,063 crystal packets (`paper` null) | all 1,619 literature packets |
| `source_key` as a join key | 1,051 forward pairs | 1,012 re-oriented pairs |
| section 6/7 wording, B-note wording | within either stream alone | only visible comparing the two |
| `room_contradicts_edit` status line | — | printed on 100% of one stream, 0% of the other |
| `heldout_join.json` | — | all 3,135, both files well-formed |

> **Test every shared function against a record from the provenance that POPULATES the field.**
> The worst leak of the session was found by calling the other agent's functions against a real
> populated record before importing them.

**2. A check that cannot fire is indistinguishable from a clean result.** The dedicated QA gate's
own self-test reported **7 of its 9 leak checks silent** on faults built to trip them — after it
had reported those families clean. An earlier grounding metric scored arms at 12–18% against a
true 97–100% because it read a field that was absent and fell through to a 3-element fallback.

> **A gate that reports zero must prove it can report non-zero in the same run.** And check the
> probe before rewriting the check: a probe that cannot trip a working check looks identical to a
> blind check. Both happened here.

**3. An assertion adjacent to a measurement reads as a measurement.** Once the asymmetry bugs were
closed this became dominant, and it is harder to see because nothing fails. A pair-level count
asserted from memory sat in the same sentence as a computed atom-level share and propagated into
two agents' statistics and a brief. A stale-file fix was verified by file *count*, which cannot
distinguish "cleared the orphans" from "there were none to clear". A room-probe premise was
measured on the status line rather than the caveat.

> **If a number will cross a boundary or reach a brief, run it.** A number crossing a stream
> boundary gets recomputed on the receiving side, exactly as a packet crossing one gets re-gated.

## Two things never to do again, both learned the hard way

**Never key anything downstream on a pool-scoped id.** A `GI` serial is a property of the *pool*;
`source_key` is a property of the *pair*. The pool was re-cut 3,682 → 3,135 and `assign_serials`
reshuffled every serial — which silently destroyed `heldout_join.json`, the file whose entire
purpose was surviving a re-pool. It mis-joined all 3,135 pairs and flipped provenance on 1,567, so
every pair would have received another pair's answer key. The held-out measurement would simply
have scored low and been read as *"chemists cannot recover author intent"* — a wrong scientific
conclusion from a bookkeeping error, with no symptom. The mis-keyed file is kept under an explicit
`DO_NOT_USE` name rather than deleted, because a correct file beside a plausibly-named wrong one is
how the wrong one gets read.

**A decision about what appears on a labeller's page must live in the code that writes pages.**
Three constant blocks were normalised by hand across 27 batch files. The content was right, the
location was wrong, and the next render would have reverted all of it silently. Hand edits are
acceptable *only* when a re-cut would move serials under live labellers — and must be followed into
the renderer immediately. They now are, with the removed literals in the gate's banned list so a
regression fails the build.

Corollary, seen three times: **a run that shrinks its output leaves the difference on disk looking
like work to be done.** Orphan batch files from a larger run held benchmark-contaminated pairs under
dead ids, invisible to every manifest-driven check. A batch directory must describe exactly one run.

## Benchmark hygiene

547 pairs were cut for overlapping the frozen 262-pair `sft_out_g2` val set on **any** of target,
PDB entry or input SMILES — the project's own three guards. 36 were verbatim val pairs. Both
builders now apply the guard in-build and refuse to run without the list. Verified on the shipped
pool: target 0, PDB 0, input molecule 0, verbatim 0.

Drop list: `scratchpad/benchmark_leak_drop.json`, keyed on `source_key`, with per-pair reasons.
Note 139 drops are target-only, where the pair's own entry is clean — a contaminated target takes
all of its pairs, which is why the drops cluster (Q06187 −92 is one poisoned target, not 92).

## Known limitations, stated rather than buried

* **49% of the crystal half has a deposition gap ≤7 days**, where order is near a coin flip. Kept,
  disclosed in words on the page, banded in the manifest as `direction.days_between`. But those
  pages carry an extra four-line warning the others do not, so **any quality comparison across that
  boundary is confounded by the page itself.**
* **`SYMMETRY` remains a weak provenance signal**: 762 crystal / 235 literature after the literature
  builder reproduced the A-side half, so P(crystal | SYMMETRY) ≈ 76%. The residual is `_exchanged`,
  which genuinely needs B's contact table. Kept because it tells a labeller a `MOVED` row may be a
  relabelling rather than motion — real content that blinding would destroy.
* **`intent_kind` is the weakest field.** Pilot agreement was 2/5, against 5/5 on the cited anchor.
  Expect it to be noisy; it takes a primary and optional secondary value for that reason.
* **The pool's literature pages came from that builder's own renderer**, pre-dating the shared
  module. Content verified clean; section-5 slicing differs between streams. Both builders deferred
  converging it to the next full render rather than re-render under live labellers.
* `MOVED` at 5.4% (crystal) vs 6.6% (literature) across two independently built streams is a named
  regression baseline for `conserved_map` in the shared module — positional-isomer detection has no
  other test, since there is no ground truth for "this halogen walked meta→para".

## Pilot result, 5 pairs, two independent labellers

| | |
|---|---|
| shared ≥1 cited anchor contact | **5 / 5** |
| `intent_source` (`inferred` vs `none`) | 4 / 5 |
| `intent_target` exact | 3 / 5 |
| `intent_kind` | 2 / 5 |

The anchoring rules are reproducible. The one `intent_source` disagreement is the interesting
case rather than noise: on a 13-atom addition duplicating the whole pharmacophore, one labeller
wrote `none` — reasoning that the pair shows a direction but no aim the packet supports, and that
naming the attachment carbon's nearest neighbour would be the brief's own warned-against template.
That refusal is the behaviour the brief asks for.
