# Completion checklist

Work through this once, after all five papers are drafted and before you send anything.

## Mechanics

- [ ] There is exactly one file in `answers/` for each file in `tasks/`, with the **same name**.
- [ ] Every file is valid JSON. (`python3 -c "import json;json.load(open('answers/X.json'))"`)
- [ ] The checker has been run on **all five** with the task file passed, and reports **0 ERRORs**:
      `for f in answers/*.json; do python3 tools/check_my_submission.py "$f" "tasks/$(basename $f)"; done`
- [ ] Every remaining WARN has been read and a decision made about it. Warnings you judged wrong
      are left in place deliberately, with your record unchanged.
- [ ] `answers/` contains nothing else — no notes, no drafts, no scratch files.

## Grounding

- [ ] Every quote field is **copied verbatim** from the paper, including any damage or typos.
- [ ] No quote has been tidied, joined, shortened with an ellipsis, or translated.
- [ ] Every rationale is supported by words that are actually in the paper.
- [ ] Pairs with no stated reasoning are **left empty** rather than filled with a plausible guess.
- [ ] Where a stated series rationale covers several members, **all qualifying pairs** are recorded
      and marked `pair_basis: stated_series` — not only the ones discussed individually.

## Numbers

- [ ] Units are recorded as printed, taken from the column header or caption.
- [ ] Nothing has been converted or computed; values are as printed.
- [ ] For every table the packet flagged as missing, the **page image in `pages/` was opened** and
      the values read from it.
- [ ] Figures were checked before concluding that a value does not exist.
- [ ] `observed_direction` describes which way **the number** moved, not whether the goal was met.
- [ ] On IC50/Ki/EC50, "less potent" is recorded as an **increase**.
- [ ] Author judgements ("no further benefit", "activity retained") are in `objective_met`, not in
      `observed_direction`.
- [ ] Outcomes that could not be established from the printed page are recorded as unverifiable,
      not guessed.

## Honesty

- [ ] Nothing in the submission states something you could not point to in the publication.
- [ ] No record was changed from what you believe is true in order to clear a warning.
