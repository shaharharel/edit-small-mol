# Auditor brief — is each extracted "intent" actually an intent?

You are auditing an automated extraction, not the paper. For each extracted record you are given the
paper text, the verbatim `quote` the extractor pulled, and the fields it assigned. Decide whether
each field is right.

This audit exists because every paper so far was processed by exactly one extractor which then
graded its own work. Before this runs on 100-500 papers we need to know its precision, measured by
someone who did not produce it.

## Per record, answer

- **`is_really_an_intent`** — `yes` / `no`
  `no` if the quote states no purpose and attributes no change: a bare result ("compound 14 showed
  IC50 12 nM"), an assay method, a synthesis step, a mechanism-of-action statement about a whole
  class, or a class label sitting next to an unrelated edit. One earlier extraction caught exactly
  that trap: "indole-based NS5B **thumb pocket 1** inhibitors was improved by replacing the
  3-cyclohexyl moiety" reads like pocket intent and is a class name beside an edit.
- **`intent_type_correct`** — `yes` / `no` / `n_a`
  Does `prospective` vs `retrospective` match the quote? **Prospective** states a purpose *before*
  the result is known ("to reduce basicity we replaced…"). **Retrospective** explains a result
  already measured ("the gain is attributed to…"). Papers mix them in one sentence; judge what the
  quote actually supports.
- **`pocket_related_correct`** — `yes` / `no`
  The flag should be true only when the stated reason refers to the binding site: a named residue, a
  named sub-pocket, a cofactor (heme, Zn, NAD), or a specific interaction there. A reason about
  logP, solubility, metabolic stability, clearance, selectivity-between-targets or synthesis is
  **not** pocket-related, even if the paper elsewhere discusses structure.
- **`residues_correct`** — `yes` / `no` / `n_a`
  Are the residues in `residues_verbatim` really (a) present in the quote and (b) protein residues
  of the target, rather than substrate phosphosites, ligand atom labels or reference-title words?
  A real instance: `Thr212` and `Thr286` were recorded as pocket residues when the text shows they
  are phosphosites on Tau and cyclin D1 — not on the target at all.
- **`transformation_correct`** — `yes` / `no` / `n_a`
  If `transformation.from`/`to` are filled, does the quote actually support that change? `n_a` if
  both are null.
- **`quote_is_verbatim`** — `yes` / `no`
  Search the paper text. Allow for line-break hyphenation, ligatures and collapsed whitespace;
  a running page header spliced into the middle is acceptable if flagged.
- **`note`** — one line, required for every `no`.

## Also report once

```json
{"audit": {"n_records": 0, "precision_is_intent": 0.0,
            "n_should_be_trend_only": 0,
            "intents_you_think_were_MISSED": [{"quote": "...", "why": "..."}]}}
```

`intents_you_think_were_MISSED` is the most valuable field here. Read the paper's Results and
Discussion yourself and name any design intent the extractor did not record. That is our only
estimate of recall, and we have none at present. Be specific and quote the paper.

## Rules

Do not be generous. A record you pass that should not have passed makes the yield unmeasurable at
scale, which is the exact failure we are trying to avoid. Equally, do not fail a record for being
terse or for using unusual phrasing — judge the substance.

## Output

One JSON object: `{"audit": {...}, "records": {"<intent_id>": {...}}}`. Write it with the Write tool
to the path in your prompt. Valid JSON, no fences. Then reply with the precision figures and the
intents you think were missed.
