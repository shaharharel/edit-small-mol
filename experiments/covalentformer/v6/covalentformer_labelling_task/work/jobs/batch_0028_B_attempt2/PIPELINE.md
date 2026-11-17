# PIPELINE — how to run this, recover it, and check it

Read `README.md` first: it is the engagement, and it says what is on a page and what is withheld.
This file is the operating procedure. `briefs/REVIEWER.md` is the contract and outranks both.

---

## 1. Establish the scope before you plan anything

```
python tools/verify_output.py --scope
```

Pair count, batch count, batch sizes, agents implied, and the output schema. All of it derived —
the counts from `batch_manifest.json`, the schema and the caps from `briefs/REVIEWER.md`, the
number of labellers per batch from `briefs/CHAIR_FULL.md`. **Quote that, not a number from any
document, including this one.** README §1 says what it cost to learn that.

A consequence worth knowing: changing the process means **editing the brief, not the tools.** Three
labellers instead of two is a change to `CHAIR_FULL.md`; the tools pick it up on the next run.

## 2. The contract, and what to do if it moves under you

`briefs/REVIEWER.md` carries its own version and hash in a comment at the top of the file:

```
<!-- CONTRACT VERSION: v10 -- body sha256:ef1dc3588630
```

The hash covers everything below that comment, so **any** edit moves it even when the version number
does not. Note the hash you started on.

If it differs from the one you started on: **finish the batch on the contract you read**, note that
in `notes`, and do not retrofit what you have already written. If you have read but not yet written,
re-read — a rule may have changed.

That rule is not hypothetical. In the round this corpus comes from the brief went v6 → v10 while one
batch was live; one labeller worked the whole batch on a superseded contract and the chair recovered
**both** affected rows, because the header carried the hash. Two rows is a cheap outcome for a
mid-flight contract change, and it was cheap *because* of the header. It is not an argument that the
next change will be as cheap, so: **no contract edits while labellers are live** unless a rule is
unsatisfiable, which is what forced that one.

## 3. The pipeline, per batch

```
batch_NNNN.txt
      |
      +--> labeller A  ---+
      |                   +--> CHAIR --> label_out/batch_NNNN.json   (the deliverable)
      +--> labeller B  ---+
           (independent)       (adjudicates)
```

Confirm the number of labellers with `--scope`; it reads it from the chair brief.

### The labellers

Each reads `briefs/REVIEWER.md` **in full**, then `batches/batch_NNNN.txt`, and writes one record
per pair into `label_out/raw/batch_NNNN_labA.json` (or `_labB`). **A labeller must not read the
other's file and must not read anything in `label_out/`.** README §7 is why.

Expect roughly 30–40 minutes per agent on a 100-pair batch.

### The chair

Reads `briefs/CHAIR_FULL.md` in full, then `briefs/REVIEWER.md` (it is held to the same rules), then
the batch evidence, then both labeller files. It adjudicates **every** pair and writes
`label_out/batch_NNNN.json`.

**The chair is not a vote-counter** — with two labellers there is no majority to count. Disagreement
usually means one reader saw something the other missed, so the chair checks who is right **against
the page**, not against the majority. The one failure that reaches the chair and nothing else is a
real contact attached to the wrong atom: measured at 29% on an earlier panel, and it passes every
machine check in this folder because the residue, the distance and the `site_of_change` membership
are all genuine. Reading the pair against its page is the only thing that catches it.

## 4. Working a large batch: two optional tools

Neither is a gate. Both are optional and both earned their place.

```
python tools/split_batch_packets.py <batch>          # one file per pair, boilerplate dropped
```

A batch file is around 790 KB and more than half of it is prose that is byte-identical from page to
page, so a labeller reading the whole file to label one pair carries all of it. This splits a batch
into one packet per pair — about 3.8 KB each — dropping only the four blocks that are identical on
every page and abbreviating the hydrogen-bond geometry parenthetical to a `FIXED-H` / `ROTATABLE-H`
tag, which is the distinction the brief's rule 2 turns on. **It verifies its own losslessness on
every run** — every atom row, polar-partner line, `site_of_change` role, envelope residue, pair
flag, no-contact atom and both SMILES — and refuses rather than writing packets it cannot account
for. Clean on all 32 batches here.

It also drops the two sections `KNOWN_DEFECTS.md` item 17 records as a provenance tell, so a
labeller working from split packets cannot partition the corpus that way.

That self-check is not decoration: it caught two bugs **in the splitter itself** — a one-token header
regex that silently **merged two pages** on the six pages in this corpus whose target field reads
`not resolved`, and a legend skip that ran off the end of a page with no `<= 4.5 Å` envelope band,
taking the flags, `site_of_change` and both SMILES with it. Both would have produced a page that
looked complete and was not.

```
python tools/check_contacts_against_evidence.py <batch> <letter>
```

Run this on your own file before you return it. See §5.

## 5. The checks, and what each one refuses to check

```
python tools/check_my_submission.py <batch> <letter>     # you, on yourself, before returning
python tools/check_contacts_against_evidence.py <b> <l>  # every citation vs that page's own table
python tools/verify_output.py                            # the completeness GATE -- exit 0 is done
python tools/check_package_clean.py                      # the package carries no answer key
```

**`check_my_submission.py`** — clerical. Coverage, key shape, value ranges, the caps, and a summary
of your own distributions. It holds no answer key, cannot see whether a cited contact belongs to the
atom you attached it to, and says so in its own output. **Do not edit a reasoning to make it
happier.** It has no opinion about your reasoning beyond its length.

**`check_contacts_against_evidence.py`** — the one check that reads the evidence. It re-derives
compound A's atom table from `batches/` and enforces the three things the brief says are
machine-checked before acceptance: the row exists, the distance matches to 0.01 Å, and the ligand
atom is in `site_of_change` unless `fate` is `retained`. Plus uncertain-row citations, the
fate/role contract, the caps, and the retained share. It has no answer key either, so it cannot tell
you whether the intent is the aim a chemist would have had — only that a citation cannot be true at
all.

It is proved against two completed and accepted labeller files from this round as positive controls,
0 failures over 120 pairs and 304 citations each. That discipline mattered: the first version of it
raised 8 failures and **all 8 were defects in the script**, not in the labels — atom names whose
element column reads `Cl` and not `CL`, and ribose atom names carrying a prime. **A check that
cannot pass a known-good batch is a broken check, not a finding.**

**`verify_output.py`** — the gate. Every manifest pair present exactly once in every file that should
hold it; no malformed key; every reasoning non-empty and within the brief's caps; every batch
carrying both labeller files and a chair file; every required field present with a legal value.
**Exit 0 is the definition of done.** It checks nothing about whether a label is right.

**`check_package_clean.py`** — run it once on arrival. It proves the package carries no answer key
and no per-pair provenance, and it plants one fault of every class into a copy and re-runs the same
scan in the same run, so a zero is a zero that proved it could be non-zero. README §11.

**`check_label_rules.py`** ships here and **cannot run here.** It scores rule compliance as columns
and never gates, but it needs the merged record sidecar, which is deliberately not in this package
(README §11). Its own error message says that and lists what to run instead. It runs on our side,
after your labels come back.

### There is no rule-compliance gate, on purpose

Compliance is a fact about a label, exactly as a REJECT verdict is. A gate on it would shrink the
corpus at the moment of collection, when the information is most expensive to recover, and it would
make mechanical compliance the cheapest way to finish. **If the honest reasoning breaks a rule,
write the honest reasoning and say so in `why`.** README §10 says how that interacts with pay.

## 6. Checkpointing and interruption

**The files on disk are the checkpoint.** A labeller writes its file as its last action. If a run is
interrupted, do not restart from the beginning: recompute which batches have all their labeller
files and no chair file, and run only those chairs.

**Never re-run a labeller whose file already exists.** Labellers are the expensive part and chairs
are cheap. If you must economise, never redo labeller work.

A chairs-only recovery pass:

```
for each batch NNNN in batch_manifest.json:
    if   label_out/raw/batch_NNNN_lab{A,B}.json   all exist
    and  label_out/batch_NNNN.json                does not exist
    then run the chair for NNNN
```

Three things that have cost this project real work, and cost nothing to avoid:

1. **Keep every output inside this folder.** Batch numbers here start at 0001 and other corpora in
   this project use the same numbers. A file written one level up overwrites real work.
2. **A batch directory must describe exactly one run.** A run that shrinks its output leaves the
   difference on disk looking like work to be done — and orphan files from a larger run are
   invisible to every manifest-driven check here, because the manifest no longer mentions them.
3. **Never key anything on a batch number plus a row position.** Key on the page id. README §8.

## 7. Known defects in the pages

**Read `KNOWN_DEFECTS.md` before the first batch, not after the first surprise.** 18 items, every
one of them measured over these 3,682 pages, none of them fixed on the pages — the pool is frozen
and fixing most of them would re-render every page. Six change what you should write; the rest are
context. The ones that change a decision are items 1 to 6 and they are first for that reason.

The pages have known gaps **and we want the ones that are not yet in that file.** A systematic
problem in the evidence is a result, not a labelling failure. Every item in `KNOWN_DEFECTS.md` was
found by a labeller or a chair reading a page, and four of them were found by three different
readers independently from three different batches.

## 8. What to report

Per reviewer **and** pooled, **with the spread**, on every number. Never a pooled number alone:
one arm of this project scored 25.6% and 12.5% on the same field across two panels, drift larger
than the effect being measured, and a pooled number with no spread beside it is how that went
unnoticed. Both tools do this by default.

- counts by verdict, per batch and pooled
- the `intent_source` split (`inferred` vs `none`), per labeller and per batch
- the rate at which the two labellers named the **same** `intent_target`, recorded per pair by the
  chair — **and the prose number beside it.** README §6: the field understates agreement, badly
- the `fate` split, and the share of labels carrying no number at all. The brief wants roughly one
  in eight to carry none. A batch whose citations are mostly `retained` has satisfied every rule
  while saying very little
- `verify_output.py`'s output
- `check_contacts_against_evidence.py`'s failure census per file, by category
- **any systematic problem in the evidence itself.** See §7

## 9. What not to do

- Do not modify `briefs/`, `batches/` or `batch_manifest.json`. They are the fixed inputs, and the
  checkers derive the schema and every count from the first two.
- Do not drop, filter or deduplicate pairs, however unpromising one looks. Flag it in the verdict.
- Do not have labellers read one another's work, or anything in `label_out/`.
- Do not quote a pair or batch count from any document, including this one. Run `--scope`.
- Do not invent an intent to fill the field. `none` is a real answer, and a confident guess recorded
  as an inference is more damaging than an honest abstention, because nothing downstream can tell
  the two apart.
- Do not ask which upstream stream a page came from, or what its entry codes are. README §7.
