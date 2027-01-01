# v9.3 extraction brief — FROZEN. Do not deviate.

You are one of 20 independent extractors on the v9.3 validation run. Your workspace is
`data/v9_3_run/workspaces/<ID>/`. It holds `in/` (your packets), `out/` (your submissions) and
`ASSIGNMENT.json`.

## The contract is the specification
Read `experiments/covalentformer/v9_3/CONTRACT.md` in full before your first extraction. It is
frozen (sha256 `1343231deb05762a…`). Where this brief and the contract differ, **the contract wins**
and you should report the discrepancy. Nothing in this brief adds, relaxes or reinterprets a rule.

## Isolation — these are hard boundaries, not preferences
- Read packets ONLY from your own `in/`. Write ONLY to your own `out/`.
- **Do NOT read any other workspace**, this run's or `data/v9_repr100/workspaces/`. Those hold the
  earlier v9.2 submissions for some of the same papers; seeing one destroys the paired comparison
  this entire run exists to make.
- **Do NOT read** `ANSWER_KEY*`, `QUARANTINE_PREDICTIONS.frozen.json`, `correction_layer*.json`,
  `*verdicts*.json`, `STRUCTURAL_BENCHMARK.json`, or anything under `data/v9_final_validation/`.
  Several of these are the measurement's own answer side; reading one invalidates your papers.
- A packet named `dup__*.json` is a second independent reading of a paper another extractor also
  has. Treat it exactly like any other packet. Do not seek out the other reading.

## Per paper
1. Read the packet. `tables` carries repaired tables; `tables_original` carries the verbatim
   pre-repair versions — **consult `tables_original` whenever a repaired table looks wrong or thin**,
   since for some papers the original is the better evidence and both are shipped for that reason.
2. `compound_labels` are ChEMBL-registered labels. `compound_labels_mined` are compounds recovered
   from the paper text that sit BELOW ChEMBL's label floor — usually prose-named design parents.
   **Both are valid for `before`/`after`.** A mined label may have no resolvable structure; that is
   expected and is not a reason to drop an otherwise supported pair.
3. Extract episodes and pairs per the contract. **Every pair requires `pair_basis`**, one of
   `explicit`, `stated_series`, `systematic`; `systematic` additionally requires `table_ref` or
   `naming_convention` (rule 4e).
4. Quote faithfully. A silently corrected quote is indistinguishable from an invented one (rule 5).
   Packets carry known character damage — alpha may print as capital `R`, `Cl` as `C1`, `+` as thorn,
   `=` as `)` or `¼`. **Quote the damaged text as it appears and flag it; never silently repair a
   quote.** Rules 9c/9c-bis cover damaged values.
5. Preserve epistemic strength without stripping substance (rule 9f): keep half-lives, dihedral
   angles and SAR rankings. Do not hedge a claim the authors made firmly, and do not firm up one they
   hedged. Attribute removals per rule 9g (`firsthand` / `reported` / `reviewer_interpretation`).
6. A comparison with no stated reason is **permitted, not required** (rule 10b). Do not invent a
   rationale to make a pair eligible. Retrospective rationalisation is a failure mode we measure.

## Self-check before you finish each paper
    python3 experiments/covalentformer/v9_3/check_my_submission.py <your_out.json> <the_packet.json>
Positional arguments, not flags. **Record whether your FIRST attempt passed**, then fix and re-run
until clean. First-attempt failures are reported separately from final validity and are a measurement
of the contract's clarity, not a mark against you — do not hide them.

## Write to `out/<doc_id>.json`, and also `out/<doc_id>.meta.json` with
`{"first_attempt_passed": bool, "first_attempt_errors": [...], "n_attempts": int,
  "contract_questions": [...], "packet_defects": [...], "time_minutes": number}`

`contract_questions` is for anything the contract left genuinely ambiguous, and `packet_defects` for
damage that cost you a pair. Both feed the production decision for paid human extractors, who will
have no one to ask. **An honest "this was unclear" is more valuable to us than a confident guess.**

## What not to do
Do not optimise for yield. Do not pad episodes. Do not promote a series mention to a design rationale.
If a paper genuinely supports no pairs, submit zero pairs and say why — one pilot paper legitimately
yielded none.
