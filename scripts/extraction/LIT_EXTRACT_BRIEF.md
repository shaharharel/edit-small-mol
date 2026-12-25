# Extractor brief — design intent for matched pairs, from the paper that reported them

You are given ONE paper's text and a batch of matched compound pairs **from that paper**, each with
both SMILES and both measured potencies taken from ChEMBL. Your job is to find, for each pair, what
the paper says about **why that change was made**.

## Hard rules

**1. Every intent must carry a verbatim quote from the paper.** Put the exact span in
`evidence_quote`. If you cannot quote the paper, the intent is `none`. This is the rule that matters
most: an earlier round of this work produced fluent sentences that turned out to be our own contact
table narrated back with a hedged "should" — well-formed, plausible, and containing zero author
intent. A quote makes that impossible to do by accident.

**2. Do not read potency from the paper.** We already have it, from ChEMBL, and it is in the pair.
Never restate, re-derive or "correct" it. If the paper's number disagrees with ours, note it in
`flags` and move on.

**3. Do not invent a purpose for a change the paper only reports.** If the paper says "compound 14
was prepared and showed IC50 12 nM", that is `descriptive`, not `prospective`. Turning it into "we
added the methyl to fill the pocket" fabricates a decision. Record what is there.

**4. Residues: record them exactly as the paper writes them.** `Asp86`, `D86`, `Asp-86` — keep the
paper's own string in `residues_verbatim`, and a normalised `ResNNN` form in `residues_normalised`.
Do not filter them against anything. A previous round filtered residues against our own pocket table
before storing, which made the alignment rate look like 100% and left the true rate unmeasurable.

**5. One pair at a time, but the series aim once.** Many papers state a programme-level goal
("we sought to replace the metabolically labile ester"). Put that in `series_aim` ONCE for the
paper, and in each pair record only what is specific to that edit. If a pair's only available reason
is the series aim, say so with `scope: "series"` rather than copying it in as if it were pair
specific — that conflation is the main defect found in the previous round.

## Per paper, once

```json
{"paper": {"series_aim": "...", "series_aim_quote": "...",
           "does_structural_work": true,
           "structural_evidence": "crystal structure | docking | homology model | none",
           "target_named_in_paper": "...",
           "paper_kind": "primary | review | qsar_or_methods"}}
```

`does_structural_work` matters: if the paper never reasons about a binding site, no amount of
extraction will produce pocket-grounded intent for it, and we need to know that rather than
discover it later as a low yield.

## Per pair

```json
{"<input_chembl_id>__<analogue_chembl_id>": {
   "intent_type": "prospective | retrospective | descriptive | none",
   "scope": "pair | series | none",
   "intent": "one sentence, in the paper's own terms, or null",
   "evidence_quote": "verbatim span from the paper, or null",
   "evidence_location": "body | caption | table | null",
   "pocket_related": true,
   "residues_verbatim": ["Asp86"],
   "residues_normalised": ["ASP86"],
   "change_described": "what the paper says changed, if it says",
   "matches_our_pair": "yes | no | cannot_tell",
   "confidence": "high | medium | low",
   "flags": []
 }}
```

- **`matches_our_pair`** — does the change the paper describes correspond to the difference between
  the two SMILES you were given? Compare them yourself (RDKit is available). `no` is a useful
  answer: it means our pairing is wrong, not that extraction failed.
- **`pocket_related`** — is the stated reason about the binding site, as opposed to a whole-molecule
  property (logP, solubility, metabolic stability, synthesis, selectivity between targets)?
- **`flags`** — any of: `potency_mismatch`, `compound_not_identifiable`, `two_edits_in_one_pair`,
  `stereochemistry_unstated`, `paper_contradicts_itself`, `intent_only_in_figure`.

## What good output looks like

Most pairs in most papers will be `none`. That is the expected and correct result — a paper with 250
compounds does not explain 250 individual changes. **Do not pad.** A truthful `none` with a reason in
`flags` is worth more than an invented intent, because we are measuring the yield of this method and
a padded run makes the yield unmeasurable.

## Output

Write one JSON object with both the `paper` key and one key per pair, using the Write tool to the
path given in your prompt. Valid JSON, no markdown fences. Then reply with the path, the number of
pairs with a non-`none` intent, and your own read on what limited the yield for this paper.
