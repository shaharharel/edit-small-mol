# g_labeled_intent — the labelling task

Self-contained. Everything needed to label this corpus is in this folder: no database, no external
corpus, no network. **Read this file end to end before starting.** It is the authority;
`START_HERE.md` is only the orientation you hand to an agent.

---

## 1. What you are producing

For each analogue pair, **one natural-language reasoning** — target 40–55 words, hard cap 70, at
most two sentences — saying what a chemist was reaching for and what that aim costs or gains in
compound A's pocket. Plus a short set of audit fields that make the rules machine-checkable.

This is a change from the previous two rounds, and the whole point of this one. Those corpora carry
design intent on **1%** of their sentences. Paper prose carries it on 74% but is checkable against a
contact table on 1%. A ten-reviewer blind panel over 71 doubly-labelled edits found the two families
99% complementary and said a merged sentence would beat either on 97%. **The merged sentence is what
this round collects: the intent, named against the measured contact.**

The reasoning is the entire training target. None of the other fields is ever shown to the model.

`briefs/REVIEWER.md` is authoritative on the rules and on the output schema. This file does not
restate the schema — the tools read it out of the brief at runtime, and so should you.

## 2. Scope — the one place any count comes from

**Every count in this task is derived from `batch_manifest.json` at runtime. No document here
states one.**

```
python tools/verify_output.py --scope
```

prints the pair count, the batch count, the batch sizes, and how many agents that implies. Run it
before you plan anything, and quote it rather than any number you remember.

This is not pedantry. The previous round shipped a `README_G5.md` claiming "3,186 pairs in 32
batches, 128 agents" beside a `START_HERE.md` claiming "13 batches, 52 agents, 1,249 pairs" beside a
`verify_output.py` that checked 1,249 keys. At most one of the three was right, each had been typed
by hand into a different file, and nothing in the task could detect the disagreement. The number of
labellers per batch is read from `briefs/CHAIR_FULL.md` the same way, so changing the process means
editing the brief, not the tools.

## 3. The pipeline, per batch

```
batch_NNNN.txt
      |
      +--> labeller A  ---+
      |                   +--> CHAIR --> label_out/batch_NNNN.json   (the deliverable)
      +--> labeller B  ---+
           (independent)       (adjudicates)
```

**Two independent labellers, then one chair.** (Two, not three, as the previous round used — confirm
the current number with `--scope`, which reads it from the chair brief.)

### The labellers

Each reads `briefs/REVIEWER.md` in full, then `batches/batch_NNNN.txt`, and writes one record per
pair into `label_out/raw/batch_NNNN_labA.json` (or `_labB`).

**They must be independent.** A labeller must not read the other's file and must not read anything
in `label_out/`. Disagreement between them is the signal the chair uses; if they converge by
peeking, that signal is destroyed and the chair has nothing to adjudicate. In an earlier pilot three
labellers named *different* residues on 43 of 50 pairs, and that disagreement is where the chair
found the errors. On the intent field there is **no** prior agreement measurement at all — whether
two chemists given the same pocket infer the same aim is this round's primary new number, and it
only exists if they never saw each other's answer.

### The chair

Reads `briefs/CHAIR_FULL.md` in full, then `briefs/REVIEWER.md` (it is held to the same rules), then
the batch evidence, then both labeller files. It adjudicates **every** pair and writes
`label_out/batch_NNNN.json`.

The chair is not a vote-counter — with two labellers there is no majority to count. Disagreement
usually means one labeller saw something the other missed, so it checks who is right **against the
evidence**.

## 4. What a labeller sees, and what must never reach the text

A labeller sees exactly this, and the packets are built to contain only this:

- compound A's SMILES
- A's per-atom contact table, covering every atom of A in A's own crystal
- the pocket envelope
- `site_of_change`
- compound B's SMILES
- the direction block — which compound came first
- A-side caveats: the `***` pair flags and the row tags

**They never see the authors' stated rationale, any potency or outcome, or any measurement taken on
compound B's crystal.** Those are not withheld as a discipline exercise and they are not sitting in
the packet waiting to be resisted. They have been **removed**, and here is why each one is gone:

- **At inference the model has A's pocket and nothing else.** A label informed by anything else is
  one it can never learn to reproduce — it can only learn to fabricate a plausible substitute. This
  is measured, not feared: an earlier generation of labels cited distances from B's crystal, and a
  model trained on them emitted the token "3.45 Å" in 16 of 40 generated rationales against 1 of 40
  in the human labels, as a canned placeholder dressed up as a measurement. Three medicinal chemists
  judged 2 of those 40 to describe the real edit. A fold-change in a completion is the same failure
  wearing a different number.
- **The authors' rationale is contaminated by the answer.** They wrote it already holding B's
  structure and its potency. And on the pairs where the authors did speak, their words are **held
  back as a validation set**: we will later ask whether a chemist given only what the model gets
  recovers the aim they actually stated. That measurement exists only if no labeller ever saw it.

So `intent_source` has two values, `inferred` and `none`. There is no `stated`, because nothing in
the packet could support it.

`tools/make_batches.py` enforces this at build time: it scans every rendered packet for
`analogue_contacts`, `conserved_interactions`, a paper block or an outcome block, and **fails the
build** if it finds one. The builders' own output contains all of them, so this gate is the thing
standing between a redaction bug and a destroyed measurement. Do not pass `--allow-leakage` on a
pool you intend to ship; it refuses to write anyway.

## 5. The key is the id from the `PAIR` header

```
PAIR GI00001   target P56817   tanimoto 0.671
     ^^^^^^^
key = "GI00001"
```

That is the whole id, and it is the only id on the page. Three other ids exist for every pair and
**none of them is rendered**:

| id | where it lives | what it is |
|---|---|---|
| `GI00001` | the page, `batch_manifest.json` | the only id a labeller ever sees or writes |
| `builder_pair_id` | `pair_join.json` | the builder's own numbering — `P00001` from build-crystal, `L00001` from build-sarlit |
| `source_key` | `pair_join.json` | the natural pair id, e.g. `7ENS 5BX->JE3` or `10KZ 3->4 [41847638]` |
| `mined_key` | `pair_join.json` | crystal only: the id in the originally mined direction |

The neutrality is the point. A natural pair id is visibly two CCD codes on the crystal stream and
visibly two compound labels and a PMID on the literature stream, so an id built from source material
tells a labeller which stream a packet came from — and since batches deliberately mix the streams, a
labeller who can read that off the id can treat the two halves as two jobs.

**The builders' own numberings leak more than provenance.** build-crystal assigned `P00001`–`P02063`
in build order, and build order is the FORWARD pairs first and the re-oriented BACKWARD ones second,
so ordinal position in that numbering recovers the direction split. build-sarlit's `L00001`–`L01619`
is sequential within its own stream too. `GI` ids are therefore assigned **after** the combined
shuffle, and `tools/make_batches.py` asserts two things about the result: that no native id,
`source_key` or `mined_key` appears on any page, and that each provenance's share of the first and
second half of the id range matches its share of the whole corpus (so the ids carry no ordering
information). Both assertions fail the build rather than warn.

Two consequences for anyone writing or joining labels:

- **Never key a label on anything but the `GI` id.** `verify_output.py` names a bare PDB code, a
  natural pair id and a builder's native id as three separate errors, because each one means a
  different thing went wrong.
- **The join key for a finished label is `source_key` or `builder_pair_id`, not the `GI` id.** A
  `GI` id is assigned over the complete pool, so it moves if either stream's count ever changes; the
  other two are properties of the pair and do not move. They are also the keys back into the
  builders' withheld-evidence files — `manifest_evidence.jsonl` for crystal,
  `manifest_heldout.jsonl` for literature. `pair_join.json` is the only record of what a `GI` id
  meant in this pool, which is why it ships beside the labels instead of being regenerated.

## 6. Four rules that are not negotiable

**(a) Every pair gets a non-empty reasoning — including a REJECT.** A REJECT means "do not train on
this pair as a positive example", and the verdict is a separate column. An empty reasoning destroys
information that cannot be cheaply recreated, and it cannot be revisited at training time the way a
verdict can. On a REJECT, write the most defensible thing the evidence still supports, however thin.

**(b) Nothing is dropped.** Do not delete, skip or omit a pair, however unpromising. Every pair in
the manifest appears in the output. REJECTs are kept with their verdict.

**(c) The reasoning is anchored on A and aimed at B.** The two halves carry different epistemic
status and must read that way:

| half | side | status | contains |
|---|---|---|---|
| **ANCHOR** (required) | A | **MEASURED** | A's own pocket residues and A's own distances, copied from a row |
| **INTENT + CONSEQUENCE** (required) | B | **AIM / QUALITATIVE** | purpose, direction, kind, effect — **and no numbers** |

Direction is predictable from the pocket; magnitude is not. `briefs/REVIEWER.md` rules 1b, 1c and 5
state this precisely, and rule 1c's three-step test is the one to run on every "toward", "reaches",
"engages", "picks up" and "now packs".

**(d) A wrong-shape reasoning is a REWRITE, not a REJECT.** REJECT is about the *pair* — evidence
that cannot support any reasoning. It is never about the form of a sentence. Repair it. Expect to
REWRITE most of a batch: when the shape last changed, 92% of the first 2,000 readings cited a
forbidden distance and 24% named an off-table residue, and the chemistry in them was usually fine.

## 7. Building the batches

The two builders each write their own arm — `build_intent_crystal_packets.py` (compound B was
deposited; direction from the two deposition dates) and `build_intent_sarlit_packets.py` (B is a
SMILES from a paper; direction from the paper). Both emit the shared record shape defined by
`scripts/extraction/intent_packet_schema.py`, which is the authority on the schema, the pool order
and the B-side strip.

**Do not ship their batches.** Each builder batches only within its own arm, so every batch would
carry a single provenance, and then any difference between the arms arrives confounded with
whichever agent happened to label it. Each also numbers its own pairs from `P00001`, so the two
arms' serials collide until they are renumbered over the combined pool.

```
python tools/make_batches.py \
    --source <crystal build dir>    --name crystal \
    --source <literature build dir> --name literature \
    --per 120 --seed 7 --dry-run        # then re-run without --dry-run to write
```

It finds each source's records file by trying `pool_records.jsonl` (build-crystal), then
`records.jsonl` (build-sarlit), then `packets_main.jsonl`, then `intent_packets.jsonl`; and its
manifest by trying `manifest.json` then `batch_manifest.json`. `--records PATH` (once per
`--source`, in order) overrides the search. **The records file is the authority on which pairs a
source ships** — the builder's manifest is read only to cross-check, because its batching is
provisional and this script replaces it.

What it then does:

- sorts the pool on `builder_pair_id` **before** the seeded shuffle, then assigns `GI` ids and
  rewrites each page's `PAIR` header to match. The sort is build-sarlit's fix and it is
  load-bearing: two scripts feed this pool, the order they are concatenated in is whatever order
  `--source` was typed, and `Random(seed).shuffle` is deterministic only in the order it is given.
  Without it, "same seed" stops meaning "same batches" across reruns — which matters the moment a
  batch has been adjudicated, because its labels are keyed to its membership.
- de-duplicates on **`source_key`**, not on any serial, since that is the only key that identifies
  the same pair across two independently numbered pools.
- strips compound B's tables out of the records it republishes. build-crystal's `caveats` is the raw
  `LABEL_ONLY` dict, so it carries `analogue_contacts` and `conserved_interactions` with both
  distances; build-sarlit's `caveats` is a small flag dict and carries none of it. The pages are
  clean on both streams, but `packets.jsonl` lands in this folder, so it is stripped there too.
- writes `batches/`, `batch_manifest.json`, `pair_join.json`, `packets.jsonl`, `envelope.json` and
  `pool_composition.json`.

By default it **re-deals the builders' own rendered blocks rather than re-rendering them**, and that
is a safety property, not an optimisation: the B-side strip works by deleting keys from a copy of
the record *before* the renderer sees it, so a second rendering path that forgot the strip would
put compound B's crystal silently back on the page. Copying cannot. `--render` instead renders
through `intent_packet_schema.render_record` and runs its `assert_no_b_side` gate — their path, not
a second one — and needs `manifest_evidence.jsonl` beside the records, because the gate's primary
test compares the page against the B-side values stored there and returns a vacuous pass without
them.

`--exclude PATH` (repeatable) drops pairs by `source_key` — a JSON object keyed on source_key with
a reason per pair, a JSON list, or one key per line. `source_key` is the only key a drop list can
use: a `GI` id is assigned by this script and a builder id is per-stream, so a list keyed on either
would have to be rebuilt every time the pool changed. **An exclusion key that does not resolve is
fatal by default**, because a key that silently fails to match is a pair that stays in the corpus;
`--allow-unmatched-exclusions` downgrades it. What was dropped, and why, is recorded in
`excluded.json` and in `pool_composition.json`.

It refuses to write if any batch ends up source-pure, if two arms ship the same `source_key`, if a
record has no rendered page or no pocket envelope, if the leakage gate fires, if a native id or
join key reached a page, if the `GI` ids carry provenance ordering, or if **sections 6 and 7 are
worded differently on the two streams** — that last one is not a data leak but it lets a labeller
partition the corpus by provenance, which neutral ids and mixed batches exist to prevent
(`--allow-provenance-tell` overrides). It also deletes batch files left over from a previous,
larger run: an orphan batch file looks exactly like work to be done, and after an exclusion run the
pairs in it are the ones just removed.

`pool_composition.json` is the audit of the shuffle — check that every batch mixes the provenances
in roughly corpus proportion.

### The pool is FROZEN

**Do not re-run `make_batches.py` on the live pool without being asked to.** Every run reassigns
every `GI` id, and anything already written against the old numbering — a pilot, a part-finished
batch, an adjudicated label — silently points at a different pair afterwards. That has already cost
two artifacts in this project.

`FROZEN` in this folder records the live pool's size, batch count, seed, drop list and a
fingerprint of the `GI`-id → `source_key` mapping. **If you are holding serials, check them against
that fingerprint before using them.** A label written against an earlier numbering is recovered by
`source_key`, never by serial.

## 8. How to run it

Sequentially or in parallel, your choice, but **both labellers must finish a batch before its chair
starts**. Practical notes from running this at scale:

- **The files on disk are the checkpoint.** A labeller writes its file as its last action. If a run
  is interrupted, do not restart from the beginning: recompute which batches have both labeller
  files and no chair file, and run only those chairs.
- **Never re-run a labeller whose file already exists.** Labellers are the expensive part and chairs
  are cheap. If you must economise, never redo labeller work.
- Expect roughly 30–40 minutes per agent on a 100-pair batch.

A chairs-only pass, for recovering from an interruption:

```
for each batch NNNN in batch_manifest.json:
    if   label_out/raw/batch_NNNN_lab{A,B}.json   all exist
    and  label_out/batch_NNNN.json                does not exist
    then run the chair for NNNN
```

## 9. Checking your output

Three tools, and the difference between them is load-bearing.

```
python tools/check_my_submission.py 0007 A    # a labeller, on ITSELF, before returning
python tools/verify_output.py                 # the completeness GATE -- exit 0 is the definition of done
python tools/check_label_rules.py             # rule compliance, as COLUMNS, never a gate
```

**`check_my_submission.py`** is what a labeller runs on its own file before returning: coverage and
value ranges only. It holds no answer key. It cannot tell whether a judgement is right, cannot see
whether a cited contact belongs to the atom it was attached to, and says so in its own output. A
PASS means the file is complete and well-formed, nothing more.

**`verify_output.py`** is the gate. Every manifest pair present exactly once in every file that
should hold it, no malformed key, every reasoning non-empty and within the brief's word cap, every
batch carrying both labeller files and a chair file, every required field present with a legal
value. **Exit 0 is the definition of done.** It checks nothing about whether a label is right.

**`check_label_rules.py`** records rule compliance and **always exits 0**. It never blocks a batch.
Compliance is a fact about a label, exactly as a REJECT verdict is, and the training filter decides
later what to select on — which is the only place that decision belongs. A gate here would shrink
the corpus at the moment of collection, when the information is most expensive to recover, and it
would do something worse: it would make mechanical compliance the cheapest way to get paid. The
brief is explicit that a rule-passing sentence can tell a chemist nothing, and that no rule can stop
that template. **If the honest reasoning breaks a rule, write the honest reasoning and say so in
`why`.** Each tool's docstring says what it checks and what it refuses to check; read them.

### What no tool can check

The failure that survives every check here is **a real contact attached to the wrong atom** —
measured at 29% on an earlier panel, a hydroxymethyl credited with an acrylamide carbonyl's 2.85 Å
CYS261.N bond. The residue is real, the distance is real, the atom is in `site_of_change`, and every
machine check passes. `example_output/batch_0000_labB.json` contains one on purpose. Only the chair,
reading the pair against the evidence, catches it.

## 10. Report per-reviewer numbers, always, with the spread

Every number this task reports is reported **per reviewer and pooled, with the spread**. Both tools
do this by default and so should any summary you write.

One arm of this project scored **25.6% and 12.5% on the same field across two panels** — drift
larger than the effect being measured. A pooled number with no per-reviewer spread beside it is
exactly how that went unnoticed. `check_label_rules.py` also splits every column by provenance, for
the same reason: the two arms are not guaranteed to behave alike, and a pooled compliance rate would
hide it if they did not.

## 11. Folder contents

```
START_HERE.md            the kick-off prompt. Paste it to the agent that runs this
PIPELINE.md              this file -- the authority
briefs/REVIEWER.md       the labeller brief: rules, legend, worked examples. READ IN FULL
briefs/CHAIR_FULL.md     the chair brief. READ IN FULL
batches/batch_NNNN.txt   the combined, shuffled pool -- written by tools/make_batches.py
batch_manifest.json      batch file -> [GI ids]. THE source of every count in this task
pair_join.json           GI id -> builder_pair_id, source_key, mined_key, batch, provenance
packets.jsonl            the merged A-side records, each carrying its `provenance`
envelope.json            the merged 8 A pocket envelope sidecar, keyed on GI id
pool_composition.json    per-batch provenance mix: the audit of the shuffle
example_output/          three real pairs in the three file formats. Read its README
tools/                   make_batches, verify_output, check_label_rules, check_my_submission
label_out/               WRITE YOUR OUTPUT HERE (raw/ for labellers, top level for chairs)
```

## 12. Deliverable

```
label_out/batch_NNNN.json                  one chair file per batch, every manifest pair
label_out/raw/batch_NNNN_lab{A,B}.json     one file per labeller per batch
```

`python tools/verify_output.py` exiting 0 is the definition of done. Then run
`python tools/check_label_rules.py` and report its table — per reviewer, pooled, with the spread.
