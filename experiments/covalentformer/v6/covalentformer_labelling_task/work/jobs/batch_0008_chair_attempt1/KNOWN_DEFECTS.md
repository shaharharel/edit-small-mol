# Known defects in these pages

Every item here was found by a labeller or a chair **while labelling was live**, on a page like the
ones you are about to read, and then measured against the whole corpus. **Nothing here has been
fixed on the pages.** The pool is frozen; most of these fix only by re-rendering every page, which
would move every id and invalidate work already keyed to it.

Read items **1 to 6 before the first batch.** They change what you should write. Items 7 to 16 are
context — they explain a page that looks broken and is only known-broken. Items 17 and 18 are
defects of the hand-out, not of the chemistry, and are here so that nobody rediscovers them as a
finding.

**Every count below was re-measured on these 3,682 pages**, by the method stated, not carried over
from the log this file was written from. Where the re-measurement and the original disagree, both
are given — three of them do.

**No item names an individual pair.** The log this came from identified pairs by a serial from an
earlier numbering of the pool, and those serials are deliberately absent from this package (see
`README.md` §8), so every item is given as **a signature you can recognise on a page** plus the
corpus-wide count. That is a worse debugging experience and a better corpus: a list of ids is a list
of pairs somebody would treat differently.

Four of these were reached independently by three different readers from three different batches.
**A systematic problem in the evidence is a result we want, not a labelling failure.** If you find
one that is not here, report it; that is what §7 of `PIPELINE.md` asks for.

---

# The six that change a decision

## 1. 288 pages carry the wrong target accession — and it does not matter on the page

The `target` field on the `PAIR` header is wrong for one protein family. Found by a labeller who
noticed two pages carrying a **byte-identical** contact table under **different** accessions,
without being able to say which was right.

The pocket is `CYS38 / ARG41 / ASN42 / GLU115 / PHE119 / LYS122 / PRO167 / ILE168`. That is
**14-3-3σ, `P31947`**. The chain-B residue those pages also contact is the C-terminal residue of a
*client peptide* — so the other accession is the accession of the peptide, not of the protein whose
pocket was measured.

Measured here — pages carrying ≥6 of those 8 signature residues anywhere on the page:

| accession printed on the page | pages |
|---|---|
| **`P03372` — wrong; it is the client peptide** | **288** |
| `P31947` — right | 126 |
| `P04049`, `P04637` — unrelated, signature coincidence | 5 |

**What to do: nothing.** Cite residues, never accessions. The residue numbering on those pages is
the protein's own and is correct, so **no reasoning written against these pages is wrong because of
this.** Confirmed two independent ways: the pocket signature above, and the deposition titles, which
name both proteins.

It matters downstream, not on the page: the same protein appears under two accessions, so any
grouping, split or per-target metric over this family is wrong until the re-map lands. That is our
problem. It was also checked against the held-back benchmark and **no pair leaks** because of it —
neither accession is in the held-out target list, and both checks carried positive controls that
fired.

## 2. An edit that destroys a charge pair has no legal `fate` — state the loss in prose

Found by one labeller, independently on two pairs of one batch: a carboxylate going to a primary
amide where the oxygen carries a 2.77 Å salt bridge; a tertiary amine going to an amide where the
nitrogen carries 3.53 Å to an aspartate.

The mechanics: neither charged atom is listed in `site_of_change`, so `fate: retained` is **false** —
but the brief widened `spent` only to atoms that *are* listed. **The loss is the most important
thing about both edits and the enum has no value for it.**

| | pages |
|---|---|
| carrying ≥1 `SALT BRIDGE` row | 756 |
| …where **no** salt-bridge atom is in `site_of_change` | **681 (18.5%)** |
| *(the log's figure, over the smaller pool it was measured on)* | *(556, 17.7%)* |

**681 is the upper bound on the class, not its incidence.** On most of those pages the charged group
is simply untouched, which makes `retained` both legal and correct. The gap bites only where the
edit **neutralises or acylates** the charge, which cannot be detected without diffing the two
SMILES. Two hits in 120 pairs puts the real rate near 1.7%, so **corpus-wide it is nearer 75 pairs
than 50** — and the log's "of order 50" was scaled off the smaller pool.

**What to do.** Rule 1c licenses the *prose*: the atom exists in A and has the row, so **state the
loss in words**, anchor the structured citation on a changed atom elsewhere, and record the gap in
`notes`. The label is fine. It is the audit field that lies, and we would rather know.

This is the **third** time `fate` has failed this way — `gained` was uncheckable and removed, rule 1e
was unsatisfiable on a growth edit until `at_growth_point` was added, then unsatisfiable again for a
substitution boundary until `at_edit_site` was added. The pattern is that `fate` is defined over
`site_of_change` membership while the chemistry it describes is defined over what the edit *does*. A
fourth patch is not the fix, so do not expect one mid-round.

## 3. 58 pairs where the "edit" may be the covalent reaction itself — never reverse the direction yourself

Found by a labeller on a kinase pair: compound A is modelled as a **propanamide whose terminal
carbon is covalently bonded to a cysteine sulfur at 1.77 Å** — which is precisely the Michael adduct
of compound B, an acrylamide. B must therefore exist *before* A's crystal, whatever the deposition
dates say. **The two may be the same compound, before and after reaction.**

This matters more than a bad pair, because **direction is this round's central premise.** Deposition
order is the evidence for most of the crystallographic pairs here; where the pair is adduct-versus-
warhead that evidence is not merely weak, it is **inverted** — and a labeller told "direction is
evidence, not a coin flip" will write an intent sentence in the wrong direction with full confidence.

| | pages |
|---|---|
| carrying a `COVALENT BOND` row in A's table | 553 |
| …where B carries an unreacted warhead that **A lacks** | **58 (1.6%)** |

The warhead test is a SMILES-pattern heuristic over four motifs — acrylamide, chloroacetamide and
two alkynyl amides — so **treat 58 as a floor, not a count.**

**What to do.** The signature on the page: A has a `COVALENT BOND` row, and B's SMILES carries an
unreacted electrophile that A's does not. When you see it, **set `direction_conflict: true`, write
the trade the structure supports, and leave the stated order in place.** Do **not** reverse the
direction yourself, and do not write an intent sentence that assumes the stated order. The chair
treats `direction_conflict` on a covalent pair as a strong REJECT candidate. That is the chair's
call, not yours; your job is the flag and the honest sentence.

## 4. 18 corrupt generated analogues, confined to two accessions

Four labellers independently flagged the same shape of pair without seeing each other's work:
compound B carries a **new macrocycle containing a non-aromatic `C=C-C=C-C=C` chain and/or a ring
`N=N`**, at low similarity, with **no counterpart anywhere in A**. One called it a
"ring-closure/valence artifact", another a "kekulisation/ring-closure failure". A chair's own
analysis of one found a bridged pentacycle with 7-, 7-, 9- and 11-membered rings and two ring `N=N`
against A's acrylamide, similarity 0.298, **no ring of A surviving**.

A loose signature scan over every analogue SMILES in the corpus returns 24 candidates (0.65%), 14 of
them carrying two or more signatures. A tighter detector — similarity < 0.40 **and** ≥2 new rings
**and** aromatic rings *lost* — returns **18, and every single one is on one of two accessions**:

| accession | pairs | similarity range | signature |
|---|---|---|---|
| **`O14733`** (MAP2K7) | 10 | 0.286–0.364 | 3→5 rings, one aromatic ring lost |
| **`P9WQD9`** (M. tuberculosis) | 8 | 0.117–0.143 | 2→4/5 rings, one aromatic ring lost |

**The uniformity is the finding.** Ten pairs on one accession with *identical* ring deltas and
similarity inside 0.02 of each other are not ten independent chemistry failures — they are **one
generator failure applied ten times to the same input scaffold.** One labeller noticed the
clustering ("four on one target") before the scan was ever run.

**What to do.** Those two accessions are printed on the page, and this corpus carries 15 pages on
`O14733` and 38 on `P9WQD9`, so most pages on them are fine. On a page where A's rings do not
survive into B at all, **REJECT with a sentence about A's own pocket and say in `notes` that B looks
structurally generated rather than made.** Do not try to rationalise a ring system that cannot be
synthesised. Every SMILES in the set parses cleanly, which is why a parser was not a sufficient
gate: `MolFromSmiles` succeeding says nothing about a generated analogue.

## 5. `conserved_map` can hand two different analogues the same `site_of_change`

The module that decides which of A's atoms an edit touches has **no ground truth and one named
regression baseline.** It is the common root of items 2, 3, 8 and 9. Two ways it is visibly wrong:

- **It omits the atom that actually moves.** On one pair a fluorine migrates ortho→meta and **the
  fluorine is not listed** — only the ring carbons are marked `MOVED`. Its 3.02 Å row to a
  methionine therefore carries no legal `fate` and went uncited, although that migration is the
  entire edit. A chair confirmed the same root in a zinc mis-mapping on another pair.
- **It can hand two distinct analogues of the same compound A an identical `site_of_change`.**

Measured here: **2,977 pages share their compound A with at least one other page** (643 groups), and
in **380 of those groups — 1,160 pages — two or more pages with *different* analogue SMILES carry a
byte-identical `site_of_change` set.**

**1,160 is the upper bound on the class, not its incidence.** Most of it is correct: two analogues
substituted at the *same* atoms of A genuinely do have the same `site_of_change`. The tighter probe
run during the round, which required the two edits to be in different places, returned **178 pages.**
Both numbers are here because the difference between them is the whole content: **the loose scan
cannot tell a shared substitution position from a mis-assignment, and neither can the page.**

**What to do.** Read `site_of_change` against **both SMILES** before writing, every time. Where the
two disagree — an atom you can see changing that is not listed, or a listed atom you cannot see
changing — write the reasoning the SMILES support, anchor on a row that is genuinely at the edit,
and say in `notes` that `site_of_change` and the molecules disagree. **Do not describe an edit
`site_of_change` does not support just because the field is the easier thing to read.**

## 6. The corpus teaches writing around cofactors — 696 pages

The caveats forbid building a reasoning on an uncertain or unverified row, and on metalloenzyme pages
the forbidden row is often **the catalytic metal, which is plainly what the ligand was built
around.** Four pages found during the round have exactly that shape: a suspect or short metal
contact that the caveats bar, or a primary sulfonamide head sitting entirely inside
`NOTHING WITHIN 4.0 Å` with **no metal in the table or the envelope at all**, so the ligand does not
appear to be modelled in the canonical metal site.

Measured here, by the `*` flag the envelope legend defines as "cofactor or ion, not an amino acid":

| | pages |
|---|---|
| carrying a `*`-flagged cofactor or ion in the **`<= 4.5 Å`** band | **696 (18.9%)** |
| carrying one anywhere in the 8 Å envelope | 789 (21.4%) |
| *(the log's figure for the close band)* | *(22.5%)* |

The flag bars such a residue from being an `intent_target` — correctly, since an ion is not something
a chemist designs toward in the sense the field means. But the arithmetic is that **roughly one page
in five has a cofactor or ion in its closest band and is barred from naming it**, so a corpus built
from these pages will teach the model to write *around* cofactors.

**What to do: obey the flag.** It is the brief working as intended, and no reasoning should lean on a
barred metal row. **But say so in `notes`** when the metal is obviously the point of the ligand. That
is the only way the bias gets measured rather than discovered after training. On the four pages where
the metal is barred, the labels that were written leaned on nothing metal-related and the chair
adopted them.

---

# Context: nine more, measured, that explain a page that looks broken

## 7. Insertion codes are stripped from residue labels — 174 pages

Chymotrypsin-family numbering uses insertion codes — 60, 60A, 60B, 60C, 60D — and the renderer
**drops the letter**. One thrombin page therefore prints five physically distinct residues as
`TYR60`, `TRP60`, `LYS60`, `PRO60` and `LEU60` on a single chain, with no flag to suggest they are
anything other than five separate numbers.

| | pages |
|---|---|
| ≥2 distinct residue **names** sharing one residue number | **174 (4.7%)** |
| ≥3 names on one number — the severe form | **15** |

The 15 severe pages are all the same thrombin 60-loop.

**Cost: bounded but real.** A citation stays unambiguous **as long as you write `RESNAME+NUMBER`** —
`TYR60` and `TRP60` are still distinguishable. **Always write the name, never the bare number.** The
dangerous case is two residues with the *same* name and number differing only by insertion code;
those render as the same string, so the collision scan above cannot see them and neither can you.
That case needs the source coordinates and is not detectable from a page.

## 8. `site_of_change` omits the atom that actually moves

See item 5, first bullet. Same root, listed separately because the symptom is different: a row with
real geometry at the real edit site that **carries no legal `fate`** and so cannot be cited. Anchor
on a neighbouring atom that does carry one, and say so in `notes`.

## 9. `site_of_change` understates the edit — 8 named pairs across 3 batches

Three independent labellers reached this from three different batches. On several of those pairs **no
`TWO TRANSFORMATIONS` flag fires** although the two SMILES differ in more than one place, so a page
would let you describe one edit on a two-edit pair. Related, on the same pages: a pair that creates a
new stereocentre with **no `STEREO` flag printed**; and pairs with whole halves of the molecule
`NOT MODELLED` — four ester atoms on one, nineteen atoms of a second nucleoside on another — so a
clause about that half rests on the SMILES alone and not on any measurement.

**What to do.** **Name every site that changed.** These are same-series analogue pairs, not matched
molecular pairs: nothing constrains a pair to one transformation, and the absence of a
`TWO TRANSFORMATIONS` flag is not evidence that there is only one. Diff the SMILES yourself.

## 10. `spent` and `at_edit_site` still overlap on a `MOVED` atom

The contract fixed `fate` against all four `site_of_change` roles but did not disambiguate these two
for an atom marked `MOVED`, where both are arguable. A chair resolved 19 citations to `spent` by
fiat. **It needs a rule and does not have one**, so pick one, be consistent within your file, and say
which convention you took in `notes` on the first such pair.

## 11. `retained` is one batch away from needing teeth

On the first adjudicated batch, **48.8% of 332 citations were `fate: retained`** — the fate the brief
itself calls "the weakest thing you can write" and "the path of least resistance". The chair judged
it justified on 9 of the 13 all-retained pairs (unmodelled atoms, or every changed atom carrying a
barred tag), so it was not gaming. Across our completed files the share runs **29–49%**.

The brief says a batch that is mostly `retained` gets sent back. **`README.md` §10 says how that
interacts with pay.** It is reported on every file, so it is not a judgement anyone has to make
about you after the fact.

## 12. Two instances of a covalent-extraction bug, not one

A peptide aldehyde modelled as its cysteine hemithioacetal was **extracted back as a primary
alcohol**. The 1.76 Å carbon–sulfur distance is a **measured fact about A** and survives as a
consequence under rule 1c, because that carbon exists in A and has the row. What dies is any clause
calling it a *warhead* — the molecule as written has none. Neither labeller wrote one. A second
instance had the covalent partner omitted as a clash with its own cysteine.

**What to do.** Where A's SMILES and A's covalent row tell different stories, trust the row for the
geometry and the SMILES for the chemistry, and do not name a reactive group the SMILES does not have.

## 13. One mis-typed chalcogen bond

One page prints `probable covalent bond` to a glutamine side-chain oxygen at `[2.41 vs 1.60]`. It is
a **thiourea sulfur to amide oxygen chalcogen bond, not a covalent bond.** The typing threshold does
not know about S···O. If a `probable covalent bond` call looks a long way off its ideal length and
the donor is a sulfur facing an oxygen, treat the typing as wrong and say so.

## 14. The quality gate tests the input molecule only

The gate that flags non-medicinal-chemistry pairs tests **compound A**, so it misses pairs where the
*analogue* is the problem and it false-positives where the analogue is a designed mimic. Two
phosphate-free nucleosides went unflagged and were correctly rejected by the chair without the
flag's help; one designed nicotinamide mimic was flagged and correctly kept as a legitimate
medicinal-chemistry analogue. **Treat the absence of a flag as no information.**

## 15. The quality gate under-flags and over-flags, with counts

One labeller found **nine** non-medicinal-chemistry pairs in a single batch, several absent from the
flags: an RNA modification mark; three halomethylene nucleotide-triphosphate sets differing only in
nucleobase, where the correct base is set by a templating strand **not in the packet**; an
O-methyltransferase biosynthetic intermediate with its cofactor 3.26 Å from the edited oxygen; a
nucleotidyl-transfer catalytic species; a phosphoroselenoate. Plus one pair structurally broken —
similarity 0.122, B carrying a conjugated triene with no counterpart in A's saturated butyl chain.

The same labeller argued **against** two flags and was right both times: a cyclic dinucleotide going
to a bis-phosphorothioate is a nuclease-resistance design, and a 26-atom delta that is one decision
(a bis-amidate phosphonate prodrug) is one edit. **The heavy-atom guard measures size, not whether
the change is one decision.** Judge that yourself.

## 16. The contract moved mid-batch once, and it cost exactly two rows

See `PIPELINE.md` §2. It is in this list because the recovery worked **only** because the contract
hash is in the brief's header: the chair could tell which readings predated the change and repaired
both affected rows, one of which was its pair's strongest. **Note the hash you started on.**

---

# Defects of the hand-out, not of the chemistry

## 17. Sections 6 and 7 are worded differently on the two halves of the corpus

The two always-printed sections — the one saying no author rationale is shown, and the one saying no
outcome is shown — are **worded differently** on the two halves of this corpus, because they were
rendered by two different builders. Both wordings are truthful and **neither leaks author prose, a
result or compound B's geometry.** But they are distinguishable, so a labeller who reads several
batches can **partition the corpus into two halves** — which defeats the property the one flat id
space and the mixed batches exist to protect, by a different route.

Fixing it means making those two paragraphs constants in the shared renderer, re-rendering one half
and re-cutting, which moves every id. Not taken.

**Mitigation that costs nothing:** `tools/split_batch_packets.py` drops exactly those two sections,
so **a labeller working from split packets cannot see the tell.** If you are splitting anyway (and
`PIPELINE.md` §4 says why you probably should), this is closed for you.

**What not to do with it:** do not partition your reading, do not calibrate differently on the two
halves, and do not report a quality number split that way. If you notice the two wordings, note it
once and carry on.

## 18. A `RE-ORIENTED:` line appears on one half only

Some pages carry a line saying the pair was mined in the other order and the packet was rebuilt with
the roles swapped. It is true and it is **real content you need** — it tells you a `MOVED` row may be
a relabelling rather than motion — so blinding it would destroy information. But it is only ever
printed on one of the two halves of this corpus, on about half of that half's pages and none of the
other's, so it is a second route to the same partition as item 17.

Same instruction: **use it as evidence about the pair, never as a label for the corpus.** It is
recorded in our own gate's list of known tells so that a *new* tell still fails a build; it is listed
here so nobody reports it as a discovery.

---

## Where each item came from

| here | in the round's own defect log |
|---|---|
| 1 | item 1 |
| 2 | item 9 |
| 3 | item 13 |
| 4 | items 15 and 15b |
| 5 | items 10 and 14, plus the shared-input probe |
| 6 | item 11 |
| 7 | item 2 |
| 8 | item 10 |
| 9 | item 14 |
| 10 | item 5 |
| 11 | item 6 |
| 12 | item 7 |
| 13 | item 8 |
| 14 | item 3 |
| 15 | item 12 |
| 16 | item 4 |
| 17, 18 | the two frozen-pool records' own "KNOWN DEFECT" sections |

Three re-measurements disagree with the figures in that log, and in every case the log's number was
measured over a smaller pool or by a tighter test. Both numbers are given in items 2, 5 and 6. The
rule behind printing both: **a number that crosses a boundary gets recomputed on the receiving
side.** In this project a pair-level count asserted from memory once sat in the same sentence as a
computed atom-level share and propagated into two agents' statistics and a brief.

---

## Verifying the contract hash — read this before you try

`briefs/REVIEWER.md`'s header says the body sha256 covers "everything below this comment". Taken
literally that is `tail -n +7`, and **it does not reproduce the stated digest.** The comment block
closes on line 6 and line 7 is blank; the hash is computed over `tail -n +8`, excluding that blank
separator line:

```
tail -n +7 briefs/REVIEWER.md | shasum -a 256   ->  e320e412894c...   (does NOT match)
tail -n +8 briefs/REVIEWER.md | shasum -a 256   ->  ef1dc3588630...   (matches the header)
```

**`ef1dc3588630` is the correct body hash for contract v10.** Two labellers on this round reported
being unable to reproduce it and could not tell whether the convention differed or the contract had
moved under them — one spent real effort on it. The wording is a defect in the header, not a sign
that your copy is wrong.

The contract file itself is frozen and byte-identical to the one 1,885 pairs were labelled against,
so it has deliberately not been edited to fix the wording.
