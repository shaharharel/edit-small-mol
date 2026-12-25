# Reviewer brief — is the retrieved pair really the edit the author described?

You are a medicinal chemist reviewing an automated pipeline, not the paper. For each item you
get the author's **verbatim quote**, the transformation the extractor read out of it, the
SMARTS it wrote, and up to 3 **matched pairs retrieved from ChEMBL** by that SMARTS.

This check exists because nothing has verified it. We know the SMARTS parse and that they
retrieve pairs with a median |delta| of 0.456 log. Nobody has looked at a pair and confirmed
the two molecules differ by the stated edit. A pattern can be correct in isolation and still
select wrong pairs: it can match a second copy of the group elsewhere in the molecule, or sit
inside a scaffold that also changed, so the pair differs by that edit *and three others*.

## Per PAIR, answer

- **`is_the_stated_edit`** — `yes` / `partly` / `no`
  Compare `mol_a` and `mol_b` yourself with RDKit. `yes`: the only meaningful difference is
  the transformation described. `partly`: the stated edit is present but the pair differs in
  other ways too, so the author's reason does not cleanly explain the delta. `no`: the stated
  edit is not the difference between these molecules.
- **`direction_correct`** — `yes` / `no` / `n_a`
  `mol_a` must carry the *from* group and `mol_b` the *to* group. A reversed pair makes the
  sign of `delta_log` meaningless.
- **`other_changes`** — one short phrase naming what else differs, or `none`.
- **`note`** — required for any `partly` or `no`.

## Per ITEM, answer

- **`quote_states_this_edit`** — `yes` / `no`. Does the quote actually describe the
  transformation in `transformation_from`/`transformation_to`? `no` means the extractor read
  the edit out of a sentence that does not state it.
- **`is_real_design_reasoning`** — `yes` / `no`. Would a medicinal chemist accept this as the
  authors' reasoning about a structural change, as opposed to a bare result, an assay note,
  or a class-level mechanism statement?
- **`pocket_related_correct`** — `yes` / `no` / `n_a`. True only when the stated reason refers
  to the binding site: a named residue, a named sub-pocket, a cofactor, a specific interaction
  there. logP, solubility, metabolic stability, clearance, selectivity-between-targets and
  synthesis are **not** pocket-related, however much structure the paper discusses elsewhere.
- **`usable_for_training`** — `yes` / `no`, and why in one line. This is the bottom line: would
  you train a model on this intent paired with these molecules?

## Rules

Be strict. A pair you pass that should not have passed puts a wrong reason on a real
measurement, which is worse than dropping it. Equally, do not fail an item for terse phrasing
or for a SMARTS that is broader than necessary if the retrieved pairs are nonetheless right —
judge what was retrieved, not how elegantly it was specified.

You have RDKit in the `quris` conda env. Use it: draw or canonicalise both molecules, compute
the MCS, and look at what actually differs. Do not judge from the SMILES strings by eye.

## Output

One JSON object: `{"items": {"<review_id>": {per-item fields, "pairs": {"<pair_id>": {...}}}},
"summary": {"n_items": 0, "n_pairs": 0, "pairs_yes": 0, "pairs_partly": 0, "pairs_no": 0,
"items_usable": 0}}`. Write it with the Write tool to the path in your prompt. Valid JSON, no
fences. Then reply with the summary block and the three worst failures you found.
