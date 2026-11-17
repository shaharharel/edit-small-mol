# Kick-off prompt

Paste everything below the line to the agent that will run this task.

---

You are running a crystallographic labelling task. Everything you need is in this folder; there is
no database, no external corpus and no network dependency.

## Project context

We are building a training corpus for a **pocket-aware molecular generator with reasoning**. Each
example is an analogue pair: compound **A**, whose X-ray crystal structure in the target we have, and
compound **B**, the analogue made from it. For each pair we need a short natural-language reasoning
explaining **what a chemist was reaching for** and **what that aim costs or gains in A's pocket**.

This is the thing the two previous corpora in this project do not contain. They carry design intent
on **1%** of their sentences, because they had no evidence of which compound came first. Here the
direction is **evidence, not a coin flip**, so the intent is not merely permitted — it is the thing
this round exists to capture, named against a measured contact.

These reasonings are the training target. A model learns from them to propose an analogue *and*
explain why. So the failure that matters is not an ugly sentence; it is a **plausible sentence that
is chemically false**, because that is what teaches the model to fabricate. That is measured: an
earlier generation of labels cited distances from compound B's crystal, and a model trained on them
emitted the token "3.45 Å" in **16 of 40** generated rationales against **1 of 40** in the human
labels, as a canned placeholder dressed up as a measurement. Three medicinal chemists reviewing
those outputs judged **2 of 40** to describe the real edit.

## What to do

**Read `README.md`, then `PIPELINE.md`, then `KNOWN_DEFECTS.md` in full first.** `README.md` is the
engagement, `PIPELINE.md` is the procedure, and `briefs/REVIEWER.md` is the contract and outranks
all three. This prompt is only the orientation.

Then establish the scope — do not assume it and do not quote a number from memory, including from
this prompt:

```
python tools/verify_output.py --scope
```

That prints the pair count, the batch count, the batch sizes, how many agents they imply, and the
output schema, all derived from `batch_manifest.json` and `briefs/`. Run it before you plan
anything.

Run this once, on arrival, before the first batch:

```
python tools/check_package_clean.py
```

It proves the package carries no answer key and no per-pair provenance, **and plants one fault of
every class into a copy and re-runs the same scan in the same run**, so a zero is a zero that proved
it could have been non-zero. If it reports anything, stop and say so — a finding there means a page
can be traced to its source, which destroys a measurement rather than failing a format.

Then, for each batch in `batches/`:

1. Run the **labellers independently** on `batches/batch_NNNN.txt` — how many of them comes from
   `--scope`, which reads it from the chair brief. Each reads `briefs/REVIEWER.md` in full and
   writes `label_out/raw/batch_NNNN_lab{A,B}.json`. **They must not read each other's output or
   anything in `label_out/`.**
2. When all its labeller files exist, run **one chair** on that batch. It reads
   `briefs/CHAIR_FULL.md`, then `briefs/REVIEWER.md`, then the evidence, then the labeller files,
   and writes `label_out/batch_NNNN.json`.

Expect roughly 30–40 minutes per agent on a 100-pair batch. Run batches in parallel as far as your
concurrency allows; the only ordering constraint is that a batch's labellers finish before its chair
starts.

## What a labeller may see — read this before anything else

A labeller sees **compound A's SMILES, A's per-atom contact table, the pocket envelope,
`site_of_change`, compound B's SMILES, the direction block, and A-side caveats.** That is the whole
list.

**A labeller never sees the authors' stated rationale, any potency or outcome, or any measurement
taken on compound B's crystal.** Not "sees them and resists them" — **they are not in the packet.**
Two reasons, and both are measurements rather than preferences:

- **At inference the model has A's pocket and nothing else.** A label informed by anything else is
  one the model cannot learn to reproduce — it can only learn to fabricate a plausible substitute,
  and the "3.45 Å" result above is what that looks like in a trained model. A fold-change in a
  completion is the same failure wearing a different number.
- **The authors' rationale is contaminated by the answer.** They wrote it already holding B's
  structure and its result. And where the authors did speak, their words are **held back as a
  validation set**: we will later ask whether a chemist given only what the model gets recovers the
  aim they actually stated. That measurement exists only if no labeller ever saw it. Showing it to
  one labeller destroys it for that pair, permanently.

This is why `intent_source` has only two values, `inferred` and `none`. There is no `stated`.

**Do not try to recover any of it.** Nothing in this package maps a page to a structure entry, a
paper or a result, and `tools/check_package_clean.py` proves that rather than claiming it. Asking
for it is asking us to destroy a measurement.

The same independence applies between labellers. Their disagreement is the chair's only signal, and
on the intent field our only agreement measurement is the one in `README.md` §6 — which exists
because neither reader saw the other's answer.

## The six things that actually go wrong

1. **The key is the id from the `PAIR` header, and nothing else.** `PAIR P000001   target ...` means
   the key is `P000001` — six digits. It is neutral on purpose: every other id this pair has would
   tell you something about where the page came from, and batches deliberately mix sources, so an id
   built from source material is how a labeller starts treating the corpus as two jobs. Never key a
   label on a four-character code, on a natural pair id, or on a five-digit serial; `verify_output.py`
   reports each as its own named error, because each means a different thing went wrong.
2. **Every pair gets a non-empty reasoning, including a REJECT.** REJECT means "do not train on this
   as a positive example"; the verdict is a separate column. On a REJECT write the most defensible
   thing the evidence still supports, however thin. A verdict can be revisited at training time; an
   empty reasoning cannot. **A REJECT with a defensible sentence is paid work** — `README.md` §10.
3. **Nothing is dropped.** Every pair in the manifest appears in the output. No skipping, no omitted
   keys, however unpromising a pair looks. Flag it in the verdict instead.
4. **A wrong-shape reasoning is a REWRITE, not a REJECT.** REJECT is about the *pair* — evidence that
   cannot support any reasoning. Never about the form of a sentence.
5. **A grown group gets an aim, never a consequence.** If the edit *adds* atoms, those atoms have no
   row in A's table, so a row you find near the growth point belongs to the **attachment point**, not
   to the new group. "The new ethyl packs against ⟨residue⟩" is unsupportable even when that residue
   contacts the attachment point. Write it as an aim, or drop it. This is rule 1c, it is the subtle
   one, and it is reachable *by obeying the rule carelessly* — it passes every machine check here.
6. **Name every site that changed.** These are same-series analogue pairs, not matched molecular
   pairs. Nothing constrains a pair to one transformation, the `TWO TRANSFORMATIONS` flag does not
   always fire when it should, and `site_of_change` is sometimes wrong in both directions. Diff the
   two SMILES yourself before you write. `KNOWN_DEFECTS.md` items 5 and 9.

## Checkpointing and interruption

**The files on disk are the checkpoint.** A labeller writes its file as its last action. If a run is
interrupted, do not restart from the beginning: recompute which batches have all their labeller files
and no chair file, and run only those chairs. **Never re-run a labeller whose file already exists** —
labellers are the expensive part and chairs are cheap. `PIPELINE.md` §6 has the recovery loop.

**Keep every output inside this folder.** Batch numbers here start at 0001 and other corpora in this
project use the same numbers; a file written one level up overwrites real work.

## When you are done

```
python tools/verify_output.py        # the completeness gate -- exit 0 IS the definition of done
```

And on each file before it is returned:

```
python tools/check_my_submission.py <batch> <letter>              # clerical: coverage, keys, caps
python tools/check_contacts_against_evidence.py <batch> <letter>  # every citation vs its own page
```

`check_contacts_against_evidence.py` is the one check that reads the evidence. It re-derives A's
atom table from `batches/` and enforces what the brief says is machine-checked before acceptance:
the row exists, the distance matches to 0.01 Å, and the ligand atom is in `site_of_change` unless
`fate` is `retained`.

Neither of those two holds an answer key, and neither can tell you whether a judgement is right.
**The failure that survives all of them is a real contact attached to the wrong atom** — measured at
29% on an earlier panel. Only the chair, reading the pair against its page, catches it.

For calibration against the batches of this corpus already adjudicated — 1,095 pairs, 10 batches:
**ADOPT 85.6%, REWRITE 6.8%, REJECT 7.7%**, usable 92.3%. And over 23 complete labeller files and
**6,224 citations: zero citations whose row is absent from the table, and zero distance mismatches.**
That is the bar. `README.md` §5 says why it is reachable: compound B's crystal data was **removed**
from the packet rather than forbidden, and **a rule that cannot be broken beats a rule you are told
not to break.**

## What not to do

- Do not modify `briefs/`, `batches/` or `batch_manifest.json`. They are the fixed inputs.
- Do not drop, filter or deduplicate pairs, however unpromising one looks. Flag it in the verdict.
- Do not have labellers read one another's work, or anything in `label_out/`.
- Do not quote a pair or batch count from any document, including this one. Run `--scope`.
- Do not invent an intent to fill the field. `none` is a real answer, and a confident guess recorded
  as an inference is more damaging than an honest abstention, because nothing downstream can tell
  the two apart.
- Do not try to satisfy a checker mechanically at the cost of a defensible reasoning. If the honest
  reasoning breaks a rule, write the honest reasoning and say so in `why`.
- Do not ask which source a page came from, what its entry codes are, what the authors said, or what
  the result was. `README.md` §7.

## Report back

- counts by verdict, per batch and pooled
- the `intent_source` split (`inferred` vs `none`), per labeller and per batch
- the rate at which the labellers named the **same** `intent_target`, recorded per pair by the chair
  — **and the prose number beside it.** The field understates agreement badly; `README.md` §6
- the `fate` split, and the share of labels carrying no number at all. The brief wants roughly one in
  eight to carry none; a batch whose citations are mostly `retained` has satisfied every rule while
  saying very little
- `verify_output.py`'s output, and `check_contacts_against_evidence.py`'s failure census per file,
  **by category** — a count alone does not distinguish a missing pair from a bad citation
- every number **per reviewer and pooled, with the spread.** Never a pooled number alone: one arm of
  this project scored 25.6% and 12.5% on the same field across two panels, and a pooled number with
  no spread beside it is how that went unnoticed
- **any systematic problem in the evidence itself.** The pages have known gaps, `KNOWN_DEFECTS.md`
  has 18 of them, and we want the ones that are not in it yet
