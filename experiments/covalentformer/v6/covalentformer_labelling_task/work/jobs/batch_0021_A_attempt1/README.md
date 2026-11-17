# CovalentFormer intent labelling — the engagement

Self-contained. Everything needed to label this corpus is in this folder: no database, no external
corpus, no network, no account on anything. **Read this file end to end, then `PIPELINE.md`, before
you write a line.** `PIPELINE.md` is the operating procedure; `briefs/REVIEWER.md` is the contract
and outranks both.

---

## 1. Scope — the one place any count comes from

**No document here states a count.** Run this first and quote it rather than anything you remember:

```
python tools/verify_output.py --scope
```

It prints the pair count, the batch count, the batch sizes and how many agents that implies, all
derived from `batch_manifest.json`, and the output schema, read out of `briefs/REVIEWER.md` at
runtime.

This is not pedantry. An earlier round of this project shipped three documents in one folder
claiming 3,186 pairs in 32 batches, 1,249 pairs in 13 batches, and a checker that verified 1,249
keys. At most one of the three was right, each had been typed by hand into a different file, and
nothing in the task could detect the disagreement. So the manifest is the only source of a count
here, the brief is the only source of the schema, and the tools read both.

## 2. What you are producing

For each analogue pair, **one natural-language reasoning** — the brief sets the length; `--scope`
prints it — saying **what a chemist was reaching for** and **what that aim costs or gains in
compound A's pocket**. Plus a short set of audit fields that make the rules machine-checkable.

The reasoning is the entire training target. None of the other fields is ever shown to the model.

This corpus trains a pocket-aware molecular generator to propose an analogue *and* explain why. So
the failure that matters is not an ugly sentence. It is a **plausible sentence that is chemically
false**, because that is what teaches the model to fabricate. That is measured, not feared: an
earlier generation of labels cited distances taken from compound B's crystal, and a model trained on
them emitted the token "3.45 Å" in **16 of 40** generated rationales against **1 of 40** in the
human labels — a canned placeholder dressed up as a measurement. Three medicinal chemists reviewing
those 40 outputs judged **2** of them to describe the real edit.

## 3. What is on a page

Exactly this, and the pages are built to contain only this:

- compound **A**'s SMILES
- A's **per-atom contact table**, covering every atom of A in A's own crystal — nearest protein
  atom, distance, hydrogen-bond geometry where it could be computed, the typed interaction, and an
  explicit list of the atoms with nothing within 4.0 Å, so the table is complete rather than
  truncated
- the **pocket envelope**: every residue with an atom within 8.0 Å of A, in distance **bands**.
  Reachable space, not a contact list. It exists because the atom table lists only each ligand
  atom's *nearest* protein atom, so a residue 4 Å away that is nobody's nearest neighbour appears
  nowhere in it — and 24% of an earlier round's sentences named a residue the table could not
  express. The bands carry no decimal on purpose: there is nothing there to copy as a distance
- `site_of_change` — which rows of A's own table the edit touches, and in what role
- compound **B**'s SMILES, and the **direction** block: which compound came first, and on what
  evidence
- A-side caveats: the `***` pair flags and the row tags

## 4. What is deliberately withheld, and why

| withheld | why |
|---|---|
| **the authors' stated rationale** | they wrote it already holding B's structure and its result, so their stated aim is contaminated by the answer. And where the authors did speak, their words are held back as a validation set: we will later ask whether a chemist given only what the model gets recovers the aim they actually stated. That measurement exists only if no labeller ever saw it. Showing it to one labeller destroys the measurement for that pair, permanently. |
| **all potency and outcome** | at inference the model has A's pocket and nothing else: no assay, no number, no fold-change. A label informed by the result is one the model can never learn to reproduce — it can only learn to fabricate a plausible substitute, and the "3.45 Å" result above is what that looks like in a trained model. A fold-change in a completion is the same failure wearing a different number. |
| **compound B's measured crystal data** | the model has no B structure at inference. Many of these pairs have no B structure at all, so rendering it where it exists would have made the corpus two tasks behind one layout. |
| **where a page came from** | which of two upstream streams built a page, and every id that pair has outside this package. A labeller who can read that off a page starts treating the corpus as two jobs. It is not available on request either; see §7. |

These are **not** sitting in the packet waiting to be resisted. They have been **removed**. That
distinction is the one transferable result of the round this corpus comes from, and §5 is the
measurement.

## 5. The result that shaped this package: removal beats prohibition

The round before this one *forbade* labellers to cite compound B's geometry. 92% of the first 2,000
readings cited a forbidden distance anyway and 24% named a residue absent from the table — and the
chemistry in them was usually fine. So for this corpus B's crystal data was **deleted from the
page** rather than prohibited.

What that bought, from the chair files we have:

| | |
|---|---|
| adjudicated so far | **1,095 pairs** across 10 batches, 2 independent labellers + 1 chair each |
| ADOPT | **937 (85.6%)** — against a brief that told the chair to expect to rewrite most of a batch |
| REWRITE | 74 (6.8%) |
| REJECT | 84 (7.7%) |
| usable (ADOPT + REWRITE) | **1,011 (92.3%)** |
| per-batch ADOPT | 80, 96, 105, 106, 108, 108, 109, 111 of 120, and 5 of 15 — the 80 is the first batch, labelled while the contract was still moving |

And the citations themselves, re-checked row by row against each page's own atom table:

| | |
|---|---|
| complete labeller files checked | **23** (2,654 pairs, **6,224 citations**) |
| citations whose row is absent from A's table | **0** |
| citations whose distance does not match the row to 0.01 Å | **0** |
| all other machine-check failures | **13** — 5 `fate: spent` on an atom outside `site_of_change` (a known gap, `KNOWN_DEFECTS.md` item 2), 6 `intent_source: inferred` with no `intent_kind`, 2 pairs citing nothing |

**A rule that cannot be broken beats a rule you are told not to break.** That is why §4 is a table of
deletions and not a list of prohibitions, and it is why nothing in §4 can be supplied on request.

## 6. The bar you are being held to

Measured over the **19 batches read independently by two labellers** (1,885 pairs). Reported with
the spread, never pooled alone: one arm of this project once scored 25.6% and 12.5% on the same
field across two panels — drift larger than the effect being measured — and a pooled number with no
spread beside it is how that went unnoticed.

| what | per-batch range | mean | read it as |
|---|---|---|---|
| the two labellers share ≥1 cited **anchor residue** | **98.3 – 100%** | **99.7%** | the anchoring rules are reproducible. This is the number to hit; falling below it means the two readings are not describing the same pocket |
| `intent_source` (`inferred` vs `none`) agreement | **89.2 – 100%** | **95.9%** | whether an aim is inferable at all is a judgement two chemists make the same way |
| `intent_kind` primary value agreement | **73.5 – 92.9%** | **79.5%** | the weakest field, and known to be. Expect noise; it takes a primary and an optional secondary value for that reason |
| `intent_target` **field**, identical residue set | **10.3 – 75.0%** | **48.9%** | **do not read this as disagreement.** It is one slot over an aim that usually points at several residues, so it manufactures disagreement |
| …any residue in common | 44.4 – 86.5% | 62.7% | |
| the **prose** shares ≥1 residue | **95.5 – 100%** | **98.9%** | this is what the field above is actually measuring, badly. `intent_target` is judged on the prose, not on the slot |

So: **anchor overlap is the bar, `intent_target` is not.** If your `intent_target` differs from the
other reader's and your prose names a residue theirs also names, that is agreement, and the chair
records it as such.

## 7. Independence, and the one thing we will not tell you

Two labellers read every batch, then one chair adjudicates. **The two labellers must not read each
other's file, or anything in `label_out/`.** Their disagreement is the chair's only signal; if they
converge by peeking, the signal is destroyed and the chair has nothing to adjudicate. In an earlier
pilot three labellers named *different* residues on 43 of 50 pairs, and that disagreement is where
the chair found the errors. On the intent field there is no prior agreement measurement outside §6,
and it exists only because neither reader saw the other's answer.

For the same reason we will not answer, for any individual pair: which upstream stream it came from,
what its structure-entry codes are, what the authors said, or what the result was. Not because of
process — because the answer destroys a measurement that cannot be rebuilt, and because a label
shaped by hindsight is one the model cannot reproduce. **Ask about a page's chemistry, never about a
page's provenance.** If a page cannot support a reasoning, that is a REJECT with a sentence and a
note, which is a result we want.

## 8. Ids, and the one way to get a key wrong

The key for every record is the id in the page's `PAIR` header, and it is the only id on the page:

```
PAIR P000001   target P56817   tanimoto 0.671
     ^^^^^^^
key = "P000001"
```

Six digits, one flat space from `P000001` upward across the whole corpus. It is neutral on purpose.
Every other id these pairs have would tell you something about where the page came from, and
`verify_output.py` names a four-character code, a natural pair id and an upstream serial as three
separate errors, because each one means a different thing went wrong.

**Nothing downstream of you is keyed on this serial, and nothing of yours should be either.** A
serial is a property of the pool: re-cutting the pool moves every one of them. In the round this
corpus comes from that happened twice and silently mis-joined an entire 3,135-pair file, which
would have handed every pair another pair's answer key — and the resulting measurement would simply
have scored low and been read as *"chemists cannot recover author intent"*, a wrong scientific
conclusion from a bookkeeping error with no symptom. Your labels are rejoined on our side through a
stable per-pair key held outside this package. Which is why: **key your file on the page id, and
never on a batch number plus a row position.**

## 9. Output, and where it goes

```
label_out/raw/batch_NNNN_labA.json      one file per labeller per batch
label_out/raw/batch_NNNN_labB.json
label_out/batch_NNNN.json               the chair's file -- the deliverable
```

The record shape and every enumerated value are stated in `briefs/REVIEWER.md` and printed by
`--scope`. **This file does not restate the schema** — the tools read it out of the brief at
runtime, and so should you. An earlier draft of a brief in this project mandated one citation word
order and demonstrated another in its own examples; a validator carrying its own copy does not fail
when that happens, it silently scores a compliant batch as broken.

Four rules are not negotiable, and each exists because of something measured:

**(a) Every pair gets a non-empty reasoning, including a REJECT.** REJECT means "do not train on
this pair as a positive example", and the verdict is a separate column. A verdict can be revisited
at training time; an empty reasoning cannot be recreated at any price. On a REJECT, write the most
defensible thing the evidence still supports, however thin.

**(b) Nothing is dropped.** Every pair in the manifest appears in the output. No skipping, no
omitted keys, however unpromising a pair looks. Flag it in the verdict.

**(c) The reasoning is anchored on A and aimed at B.** The two halves carry different epistemic
status and must read that way: the **anchor** is A's own residues and A's own distances, copied from
a row; the **intent and consequence** are purpose, direction and effect, with **no numbers**.
Direction is predictable from a pocket; magnitude is not. Rules 1b, 1c and 5 of the brief state this
precisely, and rule 1c's three-step test is the one to run on every "toward", "reaches", "engages",
"picks up" and "now packs".

**(d) A wrong-shape reasoning is a REWRITE, not a REJECT.** REJECT is about the *pair* — evidence
that cannot support any reasoning. It is never about the form of a sentence. Repair it.

## 10. Acceptance, and how pay per accepted pair works

Three tools, and the difference between them is load-bearing:

```
python tools/check_my_submission.py <batch> <letter>        # you, on your own file, before returning
python tools/check_contacts_against_evidence.py <b> <l>     # every citation, against that page's own table
python tools/verify_output.py                               # the completeness GATE -- exit 0 is done
```

**`check_my_submission.py`** is clerical: coverage, key shape, value ranges, the caps. It holds no
answer key and says so in its own output. A PASS means the file is complete and well-formed, nothing
more.

**`check_contacts_against_evidence.py`** is the one that reads the evidence. It re-derives compound
A's atom table from `batches/` and enforces what the brief says is machine-checked before
acceptance: the row exists, the distance matches to 0.01 Å, and the ligand atom belongs to a changed
group unless its `fate` is `retained`. Run it on your own file before returning it.

**`verify_output.py`** is the gate: every manifest pair present exactly once in every file that
should hold it, no malformed key, every reasoning non-empty and within the brief's caps, every batch
carrying both labeller files and a chair file, every required field carrying a legal value.

### What is payable

A pair is **payable** when its record is complete and well-formed, its citations join to that page's
own table, and the chair's verdict is **ADOPT or REWRITE** — *or* **REJECT with a defensible
sentence and a note saying what the evidence could not support.** A REJECT is paid. It has to be: a
corpus that pays only for positives buys a labeller who writes a confident sentence on a hopeless
pair, and that is the exact failure this whole package is built to prevent. The 84 REJECTs in §5 are
work we paid for and wanted.

A pair is **not payable** when it is missing, duplicated, empty, keyed on something that is not the
page id, or carries a citation that cannot be true at all — a row that does not exist, or a distance
that does not match.

### What the machine check cannot decide, and why that is deliberate

`check_my_submission.py` and `check_contacts_against_evidence.py` are a **floor, not the standard.**
The failure that survives every check here is **a real contact attached to the wrong atom** —
measured at 29% on an earlier panel, a hydroxymethyl credited with an acrylamide carbonyl's 2.85 Å
backbone hydrogen bond. The residue is real, the distance is real, the atom is in `site_of_change`,
and every machine check passes. Only the chair, reading the pair against the page, catches it.

So compliance is **recorded, not gated.** There is deliberately no tool here that blocks a batch on
rule compliance, for two reasons: it would shrink the corpus at the moment of collection, when the
information is most expensive to recover, and it would make **mechanical compliance the cheapest way
to get paid.** The brief is explicit that a well-formed, rule-passing sentence can tell a chemist
nothing — "⟨group⟩ extended to reach ⟨nearest envelope residue⟩, trading ⟨copied row⟩" satisfies
every rule in the document — and that no rule can stop that template.

Which means two things for you, and they are the terms:

1. **If the honest reasoning breaks a rule, write the honest reasoning and say so in `why`.** It is
   payable. A reasoning edited to make a checker happier, at the cost of being true, is not.
2. The `fate` value `retained` is the only one exempt from belonging to the edited group, which
   makes it the path of least resistance for anyone paid per pair. **The retained share is reported
   on every file**, and a batch whose citations are mostly `retained` has satisfied every rule while
   saying very little. Our own completed files run 29–49%. A file materially above that gets read
   before it gets paid.

## 11. What is NOT in this package, and why

| not here | why |
|---|---|
| the per-pair joins into the withheld evidence | they **are** the answer key: author prose and result, per pair |
| any map from a page id to a structure-entry code | one entry code names one deposition, and from a deposition anyone can look up the analogue's crystal, the paper and the result. That is §4 undone in one lookup |
| the merged record and envelope sidecars | they carry each pair's upstream provenance and join keys — the provenance tells the one flat id space exists to remove. `tools/check_label_rules.py` needs them, so **that tool cannot run on your side**; it runs on ours, after your labels come back. Its own error message says so |
| the frozen-pool records, the benchmark and quality-flag sidecars, the composition and exclusion audits | every one of them is per-pair provenance |
| our own labels on these pages | a labeller who reads our reading of a page is no longer an independent reader of it. §7 |

**This is proved, not asserted:**

```
python tools/check_package_clean.py
```

It scans every text file in the package for all of the above, **and plants one fault of every class
into a copy of the package and re-runs the same scan in the same run**, so a zero is a zero that
demonstrated it could have been non-zero. A gate that reports zero without that demonstration is not
a result: in this round a dedicated QA gate's own self-test found 7 of its 9 leak checks silent on
faults built to trip them — after it had already reported those families clean.

## 12. Folder contents

```
README.md                 this file -- the engagement
START_HERE.md             the kick-off prompt. Paste it to the agent that runs the task
PIPELINE.md               the operating procedure: how to run it, recover it, and check it
KNOWN_DEFECTS.md          18 known defects in the pages, each measured over this corpus. READ IT
briefs/REVIEWER.md        the labeller contract: rules, legend, worked examples. READ IN FULL
briefs/CHAIR_FULL.md      the chair brief. READ IN FULL
batches/batch_NNNN.txt    the pages
batch_manifest.json       batch file -> [page ids]. THE source of every count in this task
tools/                    see PIPELINE.md section 5
label_out/                WRITE YOUR OUTPUT HERE (raw/ for labellers, top level for chairs)
```

**`tools/` may not survive a clone.** The repository this package was cut from carries a
`.gitignore` rule that ignores `tools/` **at every level**, so a `git clone` or a `git archive` of
this folder can arrive with the directory missing entirely. If `tools/` is not there, ask for it as
a separate archive before starting — do not reconstruct it, and do not proceed without
`verify_output.py`, because exit 0 from it is the definition of done.

## 13. Deliverable

```
label_out/batch_NNNN.json                  one chair file per batch, every manifest pair
label_out/raw/batch_NNNN_lab{A,B}.json     one file per labeller per batch
```

`python tools/verify_output.py` exiting 0 is the definition of done. Report what `PIPELINE.md` §8
asks for — per reviewer and pooled, with the spread, always.
