# Extractor brief — mine every design intent in this paper

You are given the full text of one medicinal-chemistry paper. **You are not given any compound
pairs, and you should not ask for any.** Your job is to find every place where the authors say
what they were trying to achieve with a structural change, and to describe that change precisely
enough that we can find the matching molecules ourselves.

This is deliberately the reverse of the previous approach. We used to hand over pairs chosen by the
size of their potency change and ask what the paper said about them. That failed, and the reason is
measurable: the edits a paper actually explains have a *median* potency change of 0.40 log, while
pair-ranking by potency change selected 2.6 log and above. **A rational designed edit produces a
controlled, modest change; the large changes are exploratory misses that nobody explains.** So the
intent has to be found first, and the molecules matched to it afterwards.

## What counts as a design intent

A statement of **purpose** for a structural change. The purpose may be potency, selectivity,
metabolic stability, solubility, basicity, clearance, permeability, synthetic access — anything the
authors were aiming at.

Prospective markers to look for: *in order to*, *to reduce/improve/increase/avoid*, *we sought*,
*was designed to*, *our strategy was*, *in an effort to*, *this prompted us*, *to address*,
*with the aim of*, *to probe*, *to maintain while reducing*.

Also capture **retrospective rationale** — "the gain is attributed to…", "this may suggest…" —
but label it as such. Both are useful; they are different speech acts and we need them separated,
not merged.

**Not an intent:** a bare report ("compound 14 showed IC50 12 nM"), an assay method, a synthesis
step, or a trend statement that names **no specific from→to groups** ("straight chains of four to
six carbons were preferred" — a class with no reason attached, so `trend_only`).

Two things that example is NOT saying. A statement naming both sides of a change *is* an intent
even with no reason ("replacing the 4-amino group with S or O reduced activity") —
`reason_stated: false`. And a statement giving a clear reason *is* an intent even when the group
is only a class ("an electron-withdrawing substituent was introduced to reduce pKa") —
`matchable: false`. Only sentences with neither a reason nor nameable groups are `trend_only`.
This boundary is the largest source of disagreement between extractors; see the rules below.

## For each intent

```json
{"intent_id": "i1",
 "quote": "verbatim span from the paper, exactly as printed",
 "intent_type": "prospective | retrospective",
 "purpose": "what they were trying to achieve, in their words",
 "reason_stated": true,
 "matchable": true,
 "transformation": {
    "from": "the group/feature being replaced or removed, as chemically as you can state it",
    "to": "what replaces it",
    "position": "where on the scaffold, if stated",
    "smarts_from": "SMARTS for the 'from' feature, or null if you cannot write one confidently",
    "smarts_to": "SMARTS for the 'to' feature, or null"
 },
 "compounds_named": ["14", "15a"],
 "scope": "single_pair | series | programme",
 "pocket_related": true,
 "residues_verbatim": ["Asp86"],
 "evidence_location": "body | caption | table",
 "confidence": "high | medium | low"}
```

`smarts_from` / `smarts_to` are what let us find the molecules, so write them only when you are
confident they are right; a wrong SMARTS is worse than `null` because it will silently match the
wrong pairs. Prefer a narrow, specific pattern over a general one.

## Also report, once

```json
{"paper": {"paper_kind": "primary | review | qsar_or_methods",
           "paper_kind_evidence": "quote or location that establishes it",
           "does_structural_work": true,
           "structural_evidence": "crystal structure | co-crystal | docking | homology model | none",
           "n_intents_found": 7,
           "target": "..."}}
```

`paper_kind` must come from the **body**, not the title: one paper in the last round was titled like
a primary and its first body line was "Review article". A review's compounds come from many
different original papers, so knowing this changes how its pairs can be used.

## Two passes, not one

The first 20-paper run measured two systematic gaps. Both were found by an independent
auditor, not by the extractor grading its own work, and both are about **recall**, which is
the binding constraint here: audited precision was 0.828 while 13 intents were missed on a
single 29-intent paper.

**Pass 1 — the body, paragraph by paragraph, exhausting siblings.** When a paragraph states
several edits, record *every* one, not the first. The measured failure mode is taking one
clause and dropping the rest of the sentence: *"Replacement of the S atom (22) with an O
atom (36) reduced the potency … removal of the Cl atom at C-3 (6) and the N-atom (11)
resulted in considerable activity reduction"* produced one record out of three available
edits. A halogen swap with two named compounds is exactly the pair this pipeline wants.

**Pass 2 — `caption_text`, but expect almost nothing.** Read it, because a caption
occasionally carries a real SAR sentence and because the PDF text layer sometimes files body
prose under `caption_text` (one paper's entire discussion section landed there and was absent
from `body_text`, carrying 17 records). **Judge by content, not by channel.**

Do NOT spend effort trying to raise the caption yield. It was measured across the corpus and
the ceiling is not a reading problem:

| | |
|---|---|
| caption share of the text | 4.5% |
| caption share of the records | 0.8% |
| papers producing ZERO caption records | 8 of 10, 5 of 6, 8 of 8, 4 of 4 in four independent groups |

The captions are bare structure labels ("Fig. 51. 4-Thioalkyl-1,8-naphthalimides 81a-f"),
assay legends, colour keys and reprint notices. Crucially, the captions that *promise* SAR --
"Summary of significant SAR observation", "SAR analysis of..." -- deliver it **as colouring
and annotation over a figure image**, so the content is in the bitmap and simply absent from
the text layer. Two reviews with the richest such captions were checked specifically and both
came back correctly at ~0. Reaching that content needs figure OCR or a vision model; it
cannot be read out of these packets at all.

So: one careful pass, record what is genuinely there, and report an honest zero. A zero here
is a property of the file, not a miss.

## Rules

1. **Every intent needs a verbatim quote.** No quote, no intent. This is what stops our own
   paraphrases from being mistaken for authors' reasoning — an earlier round produced fluent
   sentences that contained no author intent at all and were only caught by a reviewer.
2. **Do not merge two statements into one intent.** If the authors give a programme aim and a
   specific edit, those are two entries with different `scope`.
3. **Do not invent a transformation** the quote does not support. If the purpose is clear but the
   change is not stated, give the purpose and leave `transformation.from`/`to` null.
4. **Quantity is expected.** A real medicinal-chemistry paper usually states several intents. If you
   find none, say so explicitly and name what you searched for — that is a finding about the paper,
   not a failure to try.

## Output — ONE list, flags decide everything

```json
{"paper": {...}, "records": [ ... ]}
```

**Extract every reason-bearing or SAR-bearing sentence into `records`, and let the flags
sort them.** Do not split them into separate buckets.

This is deliberate and it is the most important instruction here. The intent-vs-preference
boundary was redefined five times over one 20-paper sample, and each redefinition forced a
re-extraction because the split had already been baked in: the same paper came out at 29,
33, 38, 41, 42, 109, 114 and 198 "intents" from different readings of the same text. With
one list and flags, each of those readings is a **filter over the same extraction**, so a
100-paper run is never repeated because a definition moved.

Each record carries, in addition to the fields above:

- **`is_design_intent`** — `false` for a pure preference with neither a reason nor nameable
  groups ("bulky groups eliminated the activity"). This replaces the old `trend_only` list.

  **`is_design_intent: false` with `reason_stated: true` is not a legal combination.** If a
  sentence gives a reason it IS a design intent by rule 1, so the pair makes a record vanish
  from every filter at once -- it is in neither `is_design_intent AND reason_stated` nor
  `NOT is_design_intent`. An audit found 9 such records in one paper. When you are tempted by
  it, the sentence is one of two things: a rationale about a compound edit, which is
  `is_design_intent: true`; or a protein/mechanism fact with no edit attached, which belongs
  in `paper.excluded_counts` as narrative, not in `records`.
- **`reason_stated`** — the authors give a *why*.
- **`matchable`** — specific groups named on both sides, so a SMARTS can be written.

Then every consumer is a query, and none of them needs a new extraction:

| want | filter |
|---|---|
| rationale training | `is_design_intent AND reason_stated` |
| pair retrieval | `is_design_intent AND matchable` |
| edit-effect pairs, reason optional | `matchable` |
| the strict reading two extractors converged on | `reason_stated AND matchable` |
| SAR trends for context | `NOT is_design_intent` |

**Only genuine non-content is excluded outright**, and it is still worth one line in
`paper.excluded_counts`: assay methods, synthesis steps, bare measurements, pointer
sentences, screening and structure-based-design narratives, figure colour keys, and outlook
sentences.

Write the object with the Write tool to the path in your prompt. Valid JSON, no fences. Then
reply with the path, the total records, and the count under each filter in the table above.

## SMARTS hygiene — the traps that actually fired

Every item here was found by a chemist review of retrieved pairs, not invented. A wrong
SMARTS is worse than `null`, because it silently attaches an author's reasoning to a
measurement caused by something else.

- **`[CX4](F)(F)F` matches the carbon of an −OCF₃.** A nitro→CF₃ intent retrieved a
  nitro→OCF₃ pair; different group, different electronics, and a −0.63 log delta
  mislabelled. Exclude the ether: `[CX4;!$(C[OX2])](F)(F)F`.
- **`(OC)` / a bare `OC` matches OCF₂H and OCF₃.** Methoxy must be `O[CH3]`.
- **`OC(F)F` matches trifluoromethoxy.** OCF₂H must be `O[CH](F)F`.
- **A symmetric molecule makes one pattern fire twice.** Catechol/phenol patterns matched
  *both* arms of bis-indolyl compounds, so the pair is a double or quadruple edit, not one.
- **A ring pattern matches a fused analogue.** `c1cc[nH]n1` for a free pyrazole N-H also hit
  the pyrazole ring inside an indazole; write `[cH]`/`[CH2]` explicitly so a pattern cannot
  match its own substituted or fused analogue.
- **RDKit aromatises rings you may have drawn Kekule, and the pattern then silently matches
  NOTHING.** Measured on a 4H-3,1-benzoxazin-4-one series: every Kekule-style core pattern
  matched zero molecules until it was rewritten with `[#6]`/`[#7]`/`[#8]` atoms and `~` bonds.
  This is the worst class of trap because it raises no error and returns no hit -- it reads as
  "this edit retrieved nothing" rather than "this pattern is wrong". Any lactam, oxazinone,
  coumarin or fused heteroaromatic core needs the bond-order-agnostic form, and the positive
  control is what proves it.
- **Aromatic `n` in a SMARTS also matches an N-oxide `[n+]([O-])`.** So a pyridine ->
  pyridine-N-oxide intent matches itself on both sides and retrieves nothing meaningful.
  A neutral pyridine needs `[nX2+0]`.
- **A chain-length pattern must be anchored at BOTH ends.** An unanchored 5-methylene pattern
  matches inside a 6-methylene homologue, so a homologation intent passes in both directions.
- **Always write a negative control AND a positive one.** Build one molecule the pattern must
  match and one it must NOT, and run both before shipping the SMARTS. Every trap listed here
  was caught by an extractor that did this, and missed by one that did not.

## Do not reduce a context-dependent argument to a bare swap

If the author's reason depends on something *other than* the two groups being exchanged,
either encode that context in the SMARTS or set both SMARTS to `null`. Writing the bare
swap produces pairs that are chemically perfect and whose reason does not apply — the one
failure mode no structural filter downstream can detect.

The case that defined this rule: the authors argue that compound 35 carries a **second**
aryl group (7α-phenylthio) and that the site has room for only one. That was encoded as
`[CX3][SX2]Ph → [CX3][OX2]Ph`, which retrieved a textbook 4-phenylthio → 4-phenoxy
androstenedione pair **with no second aryl anywhere**. The pair is clean; the "only one
hydrophobic pocket" reason is simply about a different molecule. `null` would have been
worth more than that pattern.

Same rule for a stated **position** the pattern cannot express (sn-1 versus sn-2, a named
ring index), and for a swap claimed to move an *identical* group between two positions — two
independent patterns cannot enforce sameness, and in 4 of 6 retrieved pairs the group
leaving one position was not the group arriving at the other.

## If you are one of several extractors running at once

Write every temporary file under a name unique to YOUR paper — `caps_doc_125304.txt`, never
`caps.txt`. Parallel extractors have shared a scratchpad and clobbered each other's
intermediates, and the symptom is the dangerous kind: one extractor read a sibling's
`caption_text` dump, concluded the captions belonged to a different paper, and **skipped its
caption pass entirely** on that false premise. It produced no wrong quote, so no
verbatim check caught it; the loss was silent and only an audit found it.

If anything you read about your paper looks like it belongs to a different paper, do not
reason around it — re-read the packet directly and say so in `paper.labeller_note`.

## What the flags are for, and what they are NOT for

`is_design_intent` is **descriptive, never a filter.** Two blind extractors following this
brief agree on which sentences to extract (quote Jaccard 0.69-0.80, record counts within
1.5x) and then assign `is_design_intent` the same way only **70-81%** of the time. One shared
record in four gets a different label. Deriving the flag mechanically from the quote text
instead is 97% self-consistent and agrees with either extractor only **51%** -- stable and
wrong. So the flag is recorded and then left alone; nothing downstream gates on it.

**What the corpus is actually keyed on, all of it objective:**

| field | why it can be trusted |
|---|---|
| `quote` | verbatim and machine-checkable; 1 genuine failure in 1,677 |
| `compounds_named` -> ChEMBL id | a database lookup against the paper's own curation, not a judgement; 83% resolve |
| the measured delta | same-assay, from ChEMBL |

**So `compounds_named` is the field that decides whether a record is usable**, and it is worth
more care than the flags. Every label exactly as printed; a figure scope appended whenever a
bare number recurs in the paper; every compound the sentence names, in the sentence's order.

And one consequence worth stating: **the quote is the label.** A model learning to write
design rationale is learning to produce the sentence the chemists wrote. If that sentence
states no reason, the honest target is still that sentence. Filtering to reason-bearing
records is optional curation, not a precondition.

## `residues_verbatim` means in THIS quote, nowhere else

Put a residue in `residues_verbatim` only if it is printed in the quote you recorded. If the
paper names the residue in a neighbouring sentence and you are confident it applies, use
**`residues_from_context`** instead, and keep the two apart.

The reason is not pedantry. Pocket-grounded intent is the scarce thing this corpus exists to
buy, so the count of residue-bearing records is the number the whole premise is judged on.
Measured across 93 papers, **119 residue strings sat in `residues_verbatim` while being
absent from their own quote** -- 68% of them from just two papers. Every one checked was a
real residue of the real pocket, imported from a sentence nearby; none was fabricated. But
a record whose quote reads *"since the binding pocket was small, bulky substitutes did not
favour the inhibitory activity"* is not residue-grounded evidence, however true it is that
Asp295, His294 and Leu299 line that pocket, because nothing in the quoted sentence ties the
edit to them.

Keeping them separate costs nothing and means the residue-grounded figure can be trusted.
Same rule as everywhere else here: record it, label it honestly, and let the consumer filter.

## Residue strings that are not residues

A three-letter-plus-number regex over a paper's text produces false positives at a rate that
matters, because residue-level pocket grounding is the scarcest thing in this corpus and a
handful of fakes moves the number. Four classes, every one measured in this batch:

- **Bibliography titles.** "a Thr200-His variant" in a cited paper's title poisoned three
  separate carbonic-anhydrase papers with a `Thr200` that the authors never discuss. Likewise
  `Cys2` from "Crystal Structure of the Cys2 Activator-Binding Domain...".
- **A substituent abbreviation running into a number.** The table entry `CO2CH2-c-Pr` beside
  a Ki of `16.4` reads as `Pro16`. That paper names no protein residue at all.
- **Substrate phosphosites.** `Thr212` (Tau) and `Thr286` (cyclin D1) are not residues of the
  kinase being inhibited. Record them against the protein they belong to or not at all.
- **Monomer names in a peptide table.** Ten "residues" for one paper were manufactured from
  the D-Pro / L-Phe / Aib entries of a cyclic-tetrapeptide table, while its real pocket
  residues are printed one-letter (`H131`, `D166`, `Y297`) and were missed entirely.

So: a residue goes in `residues_verbatim` only if the **quote** prints it AND it is a residue
of **the target protein**. Check the one-letter form too -- it is the form a co-crystal paper
usually uses, and the form a three-letter regex never finds.

## Greek letters may be gone, and that changes which protein the paper is about

The PDF text layer sometimes loses Greek letters, and it is not consistent even within one
paper. Measured on this corpus: **5 of 98 packets render alpha as a literal `R`**, and **8
more contain no Greek characters at all** while naming a receptor family that only exists in
subtypes. 35 of 98 carry no Greek character anywhere.

Two mangling modes, both seen:
- **alpha -> `R`**: `PKCR` is PKC-alpha, `R-secretase` is alpha-secretase, `R-branched
  alkoxy` is alpha-branched, `PPARR/gamma` is PPAR-alpha/gamma.
- **beta dropped entirely**: in one paper bare `TR` means TR-**beta** while `TRR` means
  TR-**alpha** -- both modes at once, in the same file.

Why it matters more than a typo: TR-alpha and TR-beta are **different proteins**, so guessing
wrong gives the wrong sequence and every residue placed against it is wrong. And `R` / `R'`
are *also* genuine substituent variables in these papers -- one paper has 59 mangled alphas
and 66 surviving Greek characters side by side, so the same character means two things.

So: when a receptor family appears without a subtype, do not invent one. Record the target as
the paper prints it, say in `paper.labeller_note` that the subtype is unrecoverable from the
text layer, and read the PDF if you have it. Never silently expand `R` to alpha, and never
treat a bare `R` in a transformation as a Greek letter.
