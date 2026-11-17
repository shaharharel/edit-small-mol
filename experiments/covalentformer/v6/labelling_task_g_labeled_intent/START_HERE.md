# Kick-off prompt

Paste everything below the line to the agent that will run this task.

---

You are running a crystallographic labelling task. Everything you need is in this folder; there is
no database, no external corpus and no network dependency.

## Project context

We are building a training corpus for a **pocket-aware molecular generator with reasoning**. Each
example is an analogue pair: compound **A**, whose X-ray crystal structure in the target we have,
and compound **B**, the analogue made from it. For each pair we need a short natural-language
reasoning explaining **what a chemist was reaching for** and **what that aim costs or gains in A's
pocket**.

This round asks for something the previous two corpora do not contain: **design intent**. They carry
it on 1% of their sentences, because they had no evidence of which compound came first. Here the
direction is evidence, not a coin flip, so the intent is not merely permitted — it is the thing this
round exists to capture, named against a measured contact.

These reasonings are the training target. A model learns from them to propose an analogue *and*
explain why. So the failure that matters is not an ugly sentence; it is a **plausible sentence that
is chemically false**, because that is what teaches the model to fabricate. We have measured this:
an earlier generation of labels cited distances from compound B's crystal, and a model trained on
them emitted the token "3.45 Å" in 16 of 40 generated rationales against 1 of 40 in the human
labels, as a canned placeholder dressed up as a measurement. Three medicinal chemists reviewing
those outputs judged 2 of 40 to describe the real edit.

## What to do

**Read `PIPELINE.md` in full first. It is the authority; this prompt is only the orientation.**

Then establish the scope — do not assume it and do not quote a number from memory:

```
python tools/verify_output.py --scope
```

That prints the pair count, the batch count and how many agents it implies, all derived from
`batch_manifest.json`. For each batch it lists:

1. Run the **labellers independently** on `batches/batch_NNNN.txt` — the number of them comes from
   `--scope`, which reads it from the chair brief. Each reads `briefs/REVIEWER.md` in full and
   writes `label_out/raw/batch_NNNN_lab{A,B}.json`. **They must not read each other's output or
   anything in `label_out/`.**
2. When both files exist, run **one chair** on that batch. It reads `briefs/CHAIR_FULL.md`, then
   `briefs/REVIEWER.md`, then the evidence, then both readings, and writes
   `label_out/batch_NNNN.json`.

Expect roughly 30–40 minutes per agent on a 100-pair batch. Run batches in parallel as far as your
concurrency allows; the only ordering constraint is that a batch's labellers finish before its chair
starts.

If `batches/` or `batch_manifest.json` does not exist yet, the pool has not been built. `PIPELINE.md`
§7 has the `tools/make_batches.py` command. Never ship the builders' own batches: each batches only
within its own arm, so every batch would be source-pure — a defect — and each numbers its own pairs
sequentially in build order, which for the crystal arm recovers the FORWARD/BACKWARD split from
ordinal position alone.

## What a labeller may see — read this before anything else

A labeller sees **compound A's SMILES, A's per-atom contact table, the pocket envelope,
`site_of_change`, compound B's SMILES, the direction block, and A-side caveats.** That is the whole
list.

**A labeller must NEVER see the authors' stated rationale, any potency or outcome, or any
measurement taken on compound B's crystal.** Not "see them and resist them" — they are not in the
packet. Two reasons, and both are measurements rather than preferences:

- **At inference the model has A's pocket and nothing else.** It must propose B and say why, holding
  only A's structure. So a label informed by anything else is one the model cannot learn to
  reproduce — it can only learn to fabricate a plausible substitute, and the "3.45 Å" result above
  is what that looks like in a trained model. A fold-change in a completion is the same failure
  wearing a different number.
- **The authors' rationale is contaminated by the answer** — they wrote it already holding B's
  structure and its potency. And on the pairs where the authors did speak, their words are **held
  back as a validation set**: we will later ask whether a chemist given only what the model gets
  recovers the aim they actually stated. That measurement exists only if no labeller ever saw it.
  Showing it to one labeller destroys the measurement for the whole pair, permanently.

This is why `intent_source` has only two values, `inferred` and `none`. There is no `stated`.

`tools/make_batches.py` enforces it: it scans every rendered packet for B-side tables, a paper block
or an outcome block and **fails the build** if it finds one. If that gate fires, stop and report it
— do not pass `--allow-leakage` and do not hand-edit a packet.

The same independence applies between labellers. Their disagreement is the chair's signal, and on
the intent field we have **no** prior agreement measurement — whether two chemists given the same
pocket infer the same aim is this round's primary new number, and it only exists if neither saw the
other's answer.

## The five things that actually go wrong

1. **The key is the id from the `PAIR` header, and nothing else.** `PAIR GI00001   target ...`
   means the key is `GI00001`. It is neutral on purpose: every other id this pair has would tell
   you which of the two streams the packet came from, and batches deliberately mix them, so an id
   built from source material is how a labeller starts treating the two halves as two jobs. Never
   key a label on a natural pair id like `7BAA T5Z->T6N` (that is the `source_key`) or on a
   `P#####`/`L#####` builder id — none of them is on your page, and `verify_output.py` reports each
   as its own named error.
2. **Every pair gets a non-empty reasoning, including a REJECT.** REJECT means "do not train on this
   as a positive example"; the verdict is a separate column. On a REJECT write the most defensible
   thing the evidence still supports, however thin. A verdict can be revisited at training time; an
   empty reasoning cannot.
3. **Nothing is dropped.** Every pair in the manifest appears in the output. No skipping, no omitted
   keys, however unpromising a pair looks. Flag it in the verdict instead.
4. **A wrong-shape reasoning is a REWRITE, not a REJECT.** REJECT is about the *pair* — evidence that
   cannot support any reasoning. Never about the form of a sentence. Expect to REWRITE most of a
   batch.
5. **A grown group gets an aim, never a consequence.** If the edit *adds* atoms, those atoms have no
   row in A's table, so a row you find near the growth point belongs to the **attachment point**,
   not to the new group. "The new ethyl packs against LEU91" is unsupportable even when LEU91
   contacts the attachment point. Write it as an aim, or drop it. This is rule 1c, it is the subtle
   one, and it is reachable *by obeying the rule carelessly* — see
   `example_output/batch_0000_labB.json`, where exactly this mistake passes every machine check.

## Checkpointing and interruption

**The files on disk are the checkpoint.** A labeller writes its file as its last action. If a run is
interrupted, do not restart from the beginning: recompute which batches have all their labeller
files and no chair file, and run only those chairs. **Never re-run a labeller whose file already
exists** — labellers are the expensive part and chairs are cheap. `PIPELINE.md` §8 has the recovery
loop.

## When you are done

```
python tools/verify_output.py        # the completeness gate -- exit 0 IS the definition of done
python tools/check_label_rules.py    # rule compliance, reported as columns, never a gate
```

`verify_output.py` checks that every manifest pair appears exactly once in every file that should
hold it, that no key is malformed, that every reasoning is non-empty and within the brief's word
cap, that every batch has all its labeller files plus a chair file, and that every required field
carries a legal value. It derives all of this from `batch_manifest.json` and from `briefs/`, so it
cannot disagree with them.

`check_label_rules.py` **is not a gate.** It annotates, always exits 0, and never blocks a batch.
Do not satisfy it mechanically at the cost of a defensible reasoning: the brief is explicit that a
rule-passing sentence can tell a chemist nothing, and that no rule can stop that template. If the
honest reasoning breaks a rule, write the honest reasoning and say so in `why`.

A labeller should run `python tools/check_my_submission.py <batch> <letter>` on its own file before
returning. It checks coverage and value ranges only, holds no answer key, and cannot tell whether a
judgement is right.

Two further tools exist for a labeller working a large batch. Neither is a gate.

```
python tools/split_batch_packets.py <batch>              # one file per pair, boilerplate dropped
python tools/check_contacts_against_evidence.py <batch> <letter>
```

`split_batch_packets.py` turns a 790 KB batch file into 120 per-pair packets of ~3.8 KB, dropping
only the four blocks that are identical on every page (the no-B-crystal notice, THE PAPER, AUDIT
ONLY, the envelope legend -- the bands are kept) and abbreviating the H-bond geometry parenthetical
to a `FIXED-H`/`ROTATABLE-H` tag. It verifies its own losslessness on every run -- every atom row,
polar-partner line, `site_of_change` role, envelope residue, pair flag, no-contact atom and both
SMILES -- and refuses rather than writing packets it cannot account for. Clean on all 27 batches.
Note it also drops the two sections FROZEN records as a provenance tell, so a labeller working from
split packets cannot partition the corpus by source.

`check_contacts_against_evidence.py` is the one check that reads the evidence. It re-derives
compound A's atom table from `batches/` and enforces what the brief says is machine-checked before
acceptance: the row exists, the distance matches to 0.01 A, and the ligand atom is in
`site_of_change` unless `fate` is `retained` -- plus uncertain-row citations, the fate/role
contract, the word and sentence caps, and the retained share. It is proved against
`label_out/raw/batch_0001_lab{A,B}.json` as known-good positive controls (0 failures, 120 pairs
each); a check that cannot pass an accepted batch is a broken check, not a finding.

## What not to do

- Do not modify `briefs/`, `batches/` or `batch_manifest.json`. They are the fixed inputs.
- Do not drop, filter or deduplicate pairs, however unpromising one looks. Flag it in the verdict.
- Do not have labellers read one another's work, or anything in `label_out/`.
- Do not show a labeller the authors' rationale, the outcome, or B's crystal. See above.
- Do not quote a pair or batch count from any document, including this one. Run `--scope`.
- Do not invent an intent to fill the field. `none` is a real answer, and a confident guess recorded
  as an inference is more damaging than an honest abstention, because nothing downstream can tell
  the two apart.

## Report back

- counts by verdict, per batch and pooled
- the `intent_source` split (`inferred` vs `none`) — this is the round's primary new measurement
- the rate at which the two labellers named the **same** `intent_target`, recorded per pair by the
  chair rather than as a free-text impression. This has never been measured in this project
- the `fate` split (`spent` vs `retained`), and the share of labels carrying no number at all. The
  brief wants roughly one in eight to carry none; a batch whose citations are mostly `retained` has
  satisfied every rule while saying very little
- `verify_output.py`'s output, and the `check_label_rules.py` table **per reviewer and pooled, with
  the spread** — never a pooled number alone
- any systematic problem in the evidence itself. The packets have known gaps and we want them
