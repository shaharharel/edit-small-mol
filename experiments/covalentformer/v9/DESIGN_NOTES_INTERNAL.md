# v9 extraction: internal design notes — NOT FOR LABELLERS

Why each rule in CONTRACT.md is the way it is. The contract itself carries none of this: a brief
that argues with its own history teaches the reader to look for loopholes in it.

## The measurements each rule answers

| rule | the finding behind it |
|---|---|
| structures withheld | labellers shown `before`/`after` named the edited group 79% of the time; labellers who were not, 35%. Same instructions both rounds. |
| rule 1 (goal only) | neither v6 nor v8 ever forbade naming the installed group. Four chemists re-read 625 v6-lineage `design_reason` rationales: only 34.9% stated a goal without specifying the product; 65% were `mixed`. |
| rule 2 (<=3 pairs) | median episode produced 1 pair, but 19% produced >3 and those carry 64% of all 85,926 pair_changes. One episode carried 129. Downstream `cap3` (`--max-per-prompt-reason 3`) cut 30,356 -> 19,654 blind; rule 2 moves that choice to a chemist reading the paper. |
| rule 3 (per-pair evidence) | 94.9% of v6 pairs already had a quote naming one of their own labels, so this codifies an achievable standard rather than imposing a new one. |
| tables shipped as rows | PyMuPDF `find_tables()` returns 0 on these PDFs (no vertical rules). 68% of the 50 pilot papers have >=1 reconstructed table, median 4 tables / 79 rows. |
| numeric columns unlabelled | v6 withdrew its `table_potency` grid before issue: a reconstructed grid cannot tell which numeric column is the assay under argument, and guessing shipped a cytotoxicity column as potency. |
| label list supplied | 172,766 curated labels over 3,210 papers, median 40/paper; only 0.2% map to >1 molecule, and 98.0% of papers have none. Pre-resolving means the labeller can only name pairs that will join. |
| rule 12 (intent_class is timing) | `design_reason` was repeatedly misread as "withholds the structure". It is provenance only: 89.4% of v8's labelled `design_reason` rows still name the group. |

## Open risks

1. Rules 1 and 2 are untested on real labellers. The pilot measures the goal-only rate; the gate is
   materially above 34.9%.
2. Rule 2's cap of 3 is a judgement call, not a derived optimum. The literature genuinely reasons
   about series (77.4% series vs 11.0% pair-specific), so capping has a real cost we are accepting
   on the fan-out argument alone.
3. Rule 1 cannot be enforced by program. check_my_submission.py catches install grammar, not every
   phrasing; a labeller who writes around it will pass. Budget a human pass on a sample.

---

## (previous draft of the contract, kept for reference)

# Extracting design decisions from a medicinal-chemistry paper (v9)

## What this task is, and what it is for

We are building a model that proposes the **next compound to make**. You give it a molecule and a
design goal — *"reduce basicity at the amine to cut hERG"* — and it should propose an analogue that
serves that goal.

To train it we need real examples of that exact move, taken from the medicinal-chemistry
literature: **a goal an author stated, and the compound pair they made to pursue it.** You are
producing those examples. One submission per paper.

**Why this round exists.** We have run this extraction three times. Twice the data came back
unusable for the thing we actually want, and both failures are worth your time to understand,
because the rules below are each a direct response to one of them.

- **Round A** showed labellers the two structures and asked why the edit was made. The rationales
  came back describing the edit: *"replace the phenyl with cyclohexyl"*. Measured, they named the
  edited group **79%** of the time. A model trained on that learns to translate a change
  description into a molecule — a task of no value, because if you can describe the change you
  already know the answer.
- **Round B** hid the structures, which helped — the group was named **35%** of the time instead of
  79%. But nothing in the brief actually forbade naming it, so a third of the corpus still gave the
  answer away. Four chemists later re-read 625 of those rationales: only **34.9%** stated a goal
  without specifying the product.
- **Round B also sprayed.** One stated reason was attached to every analogue in a series — the
  median episode produced 1 pair, but **19% of episodes produced more than three, and those carry
  64% of the entire corpus**. One reason was attached to 129 compounds. A model trained on that
  learns the sentence, not the molecule.

So the two things that decide whether your submission is useful are **rule 1** (the rationale
states the goal, never the product) and **rule 2** (at most three pairs per decision, each one the
paper actually argues about). Everything else is bookkeeping by comparison.

**What we are NOT asking for.** Not a summary of the paper. Not every pair of compounds in it. Not
SAR tables transcribed. Not your own medicinal-chemistry opinion about what the authors should have
done. Only the decisions the authors themselves made and stated, with the evidence quoted.

**A paper that yields two well-evidenced episodes is worth more to us than one padded to ten**, and
a paper that yields none is a legitimate answer. We would rather have a short honest submission
than a complete-looking one we cannot trust — we have no way to tell a confident guess from a
finding, so a guess poisons the training set in a way a gap does not.

---

You are reading one paper the way a medicinal chemist reads it: looking for the decisions the
authors made, what they changed, and why.

A **design episode** is one decision. It has up to four parts, and they usually sit in different
places in the paper:

| part | what it is | where it usually is |
|---|---|---|
| **intent** | what they were trying to achieve | introduction, or a design paragraph |
| **change** | what they actually did, for a named pair of compounds | the chemistry text, or a table |
| **mechanism** | why that change should work | the SAR discussion, after the data |
| **outcome** | what they measured | the SAR discussion or a table |

**One episode is normally assembled from several places in the paper, and you are expected to do
that.** Do not expect all four parts in one sentence or one section: the goal is usually stated
before the experiment (introduction or a design paragraph) and the mechanism after it (SAR
discussion), with the change in the chemistry text or a table. Take each part from wherever the
authors wrote it, quote each from there, and record in `evidence_section` where the *intent* came
from. An episode whose intent is in the introduction and whose pairs are in Table 3 is the normal
case, not an edge case.

**Use the tables.** Your task file carries `tables` — this paper's tables rebuilt from the PDF,
one entry per table with its page and its rows of cells. Much of the SAR, and often the design
argument itself ("Table 2 shows the effect of expanding the ring"), lives there. Two cautions:
reconstruction is imperfect, so a row may be mis-split or carry fragments of a drawn structure —
read it as evidence, not as gospel; and **the numeric columns are not labelled for you**. We
deliberately do not tell you which column is the assay the paper argues about, because a
reconstructed grid cannot know, and guessing once shipped a cytotoxicity column as potency. If you
read a value off a table, say which column you used in `outcome`.

**You will not see any structures.** Your task file gives you the paper and `compound_labels` —
the labels under which this paper's compounds are curated in a database. You name pairs using
those labels and nothing else. We hold the structures; you do not need them, and seeing them
changes what people write (measured: labellers shown `before` and `after` named the edited group
79% of the time against 35% for labellers who were not).

**Where the structures really are, if you need to reason about them.** Tables are often images
with no text behind them, and a row reading `1 32 OEt F 0.19` cannot tell you whether the F is R2
or R3. The experimental section usually names every compound in full IUPAC form — mine it.

## What to produce

For each episode: the intent in one sentence of your own words, the passage you took it from
quoted, and then **up to three compound pairs** the decision produced (rule 2).

```json
{"paper": "doc_12345",
 "episodes": [
   {"design_rationale": "Block the metabolic soft spot at the para position of the aniline.",
    "reason_verbatim": "...the passage the intent came from, quoted...",
    "evidence_section": "introduction|design|results|discussion|conclusion|unclear",
    "intent_class": "design_reason|post_hoc_explanation",
    "basis": "experimental_structure|model|sar_only|unclear",
    "outcome": "...what was measured, as the paper states it, naming the column if from a table...",
    "series_size": 7,
    "series_note": "Table 2 lists 7 analogues under this rationale; 15 and 17 are the ones discussed.",
    "pair_changes": [
      {"before": "12", "after": "15",
       "change_quote": "replacement of the 4-methoxy of 12 ... with trifluoromethyl",
       "mechanism_quote": "consistent with the lipophilic shelf near Phe435",
       "pair_source": "prose",
       "pair_evidence": "prose_names_pair",
       "before_inferred": false},
      {"before": "12", "after": "17",
       "change_quote": "17, bearing the same para substitution",
       "mechanism_quote": "",
       "pair_source": "table",
       "pair_evidence": "table_row",
       "before_inferred": false}
    ]}
 ]}

Note what the example does and does not do: the `design_rationale` says *block the soft spot*, while
the trifluoromethyl that was actually installed appears only in `change_quote`. Seven analogues sit
under this decision; two are listed, and the other five are recorded as a count.
```

## The rules

1. **`design_rationale` states the GOAL ONLY.** This is the rule this round exists for. Write what
   the authors were trying to achieve. Do **not** write the group, ring, substituent or scaffold
   they installed — that belongs in `change_quote`, and only there.

   | not allowed in `design_rationale` | allowed |
   |---|---|
   | "Replace the methyl carbamate with a methyl glycinate to extend the ester" | "Extend the ester one atom further from the ring nitrogen" |
   | "Swap the phenyl for cyclohexyl to remove aromaticity" | "Remove side-chain aromaticity at that position" |
   | "Expand the imidazole to a pyridine, giving a 2-methylquinoxaline" | "Enlarge the central ring to reach the back pocket" |

   Naming the **site** is fine ("at the para position of the aniline"). Naming what is **removed**
   is fine ("drop the free aniline"). Naming a **property class** is fine ("a less lipophilic
   group", "a non-basic polar substituent"). Naming a **specific group to install** is not —
   including unusual ones ("methyl glycinate", "norleucine", "piperidin-1-yl"): the checker cannot
   list every group name, so this one is on you.

   The test: *could a chemist draw the product from your sentence alone?* If yes, move the
   structural words into `change_quote`.

2. **At most THREE pairs per episode, and each must be a pair the paper argues about.** One
   reason must not be sprayed across a whole series. Measured on the previous round: the median
   episode produced 1 pair, but **19% of episodes produced more than 3 and those carry 64% of
   every pair in the corpus**, one of them 129 pairs. A rationale repeated across 129 molecules
   teaches a model the sentence and not the molecule.

   If the decision really produced more than three comparisons, pick the **three the authors
   discuss most directly** — the ones they name in the prose, or the rows they point at — and
   record the rest as a count, not as entries:

   ```json
   {"pair_changes": [ ... at most 3 ... ],
    "series_size": 12,
    "series_note": "Table 3 lists 12 analogues under this rationale; 5f/5g/5k are the ones discussed."}
   ```

   `series_size` is the honest record that the decision covered a series. It is not a licence to
   enumerate it. Fewer, better-evidenced pairs are worth more than a padded series — rule 10 applies
   here too.

3. **Each pair needs its own evidence.** A pair's `change_quote` must name at least one of that
   pair's two compound labels, or be a table row you identify. Do not reuse one episode's quote
   across pairs it never mentions. (The previous round managed this on 94.9% of pairs, so it is an
   achievable standard, not a stretch.) Mark how you found the pair:

   `"pair_evidence": "prose_names_pair" | "table_row" | "series_member"`

   Use `series_member` only when the paper genuinely groups the compound under the decision without
   discussing it individually — and then expect it to be weighted down or dropped downstream.

4. **Quotes are quotes.** `change_quote`, `mechanism_quote` and `reason_verbatim` must appear in
   the paper text. If the useful words are split across one sentence, join the two spans with
   ` ... `. Both halves must be real.

5. **Pairs use the labels you were given.** `before` and `after` must each be one entry from
   `compound_labels`. Never a range (`5a-5f`), never a plural (`15 and 16`). If the label you want
   is not in the list, the compound is not curated and the pair cannot be used — say so in
   `no_change_reason` and move on.

6. **Ambiguous labels.** If a label appears in `ambiguous_labels`, the paper uses it for more than
   one compound. Add `"figure_scope": "Fig 11"` (or the table/scheme) to that pair so we know which
   one you mean. Without a scope the pair is dropped.

7. **Tables count.** If the pair and its change are clear from a table or scheme rather than prose,
   set `"pair_source": "table"` and put the best available wording in `change_quote`. An honest
   table-read is worth more than a missing pair.

8. **If the parent is implied rather than named**, set `"before_inferred": true`. If you mapped
   several compounds to several substituents by the order they are listed, set
   `"assignment_by_order": true` on each pair. Both are honest answers; a silent guess is not.

9. **Keep the outcome out of the change and mechanism quotes.** No "-fold", no "improved", no IC50
   or nM figures. Those belong in `outcome`. At the point of designing, the result is not known.

10. **Refusing is a real answer.** If an episode produced no pair you can pin down, give
   `pair_changes: []` and one line in `no_change_reason`. A paper that yields two solid pairs is
   more useful than one padded to eight.

11. **One decision per episode.** Two separate arguments in one paragraph are two episodes.

12. **`intent_class` is about timing, not wording.** `design_reason` means the authors stated this
    as a goal before or while designing; `post_hoc_explanation` means they explained it after
    seeing the data. It does **not** mean "this sentence withholds the structure" — rule 1 handles
    that, and every episode must satisfy rule 1 regardless of its class.

## Before you send

Run `python check_my_submission.py <your file> <the task file>` on every submission. It checks the
rules that can be checked mechanically and names the line to fix.

It reports **errors** and **warnings**. Errors must be fixed. Warnings are for you to read and
judge: a program cannot enumerate every chemical group name, so where rule 1 is concerned a clean
run is not a pass — the final check is still yours, and it is the one question worth re-reading
every rationale for:

> **Could a chemist draw the product from this sentence alone?**

If yes, the structural words belong in `change_quote`.

## Questions

If a paper does not fit these rules, say so in the submission rather than bending them — an
unexpected shape is information we want. Where a rule and a paper genuinely conflict, write what
you did and why in `no_change_reason` or `series_note`, and we will read it.
