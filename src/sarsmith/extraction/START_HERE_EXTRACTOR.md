# Extraction assignment -- start here

You are one of several independent extractors. Everything you need is in this folder.

## Read, in order
1. `instructions/DISPATCH_BRIEF.md` -- the brief.
2. `instructions/RULES.md` -- the contract, and the specification.
3. `instructions/CLARIFICATIONS.md` -- three clarifications to the contract. Short; read it.

Where the brief or the clarifications appear to differ from the contract, **the contract wins**.
This folder is self-contained rather than part of a repository: the contract the brief refers to
is `instructions/RULES.md`, and your submissions go in `answers/`.

## Do
1. Your papers are in `tasks/` (packets), `pdfs/` (source PDFs) and `pages/` (page images
   rendered for tables whose PDF text layer was lost). `pages/` is supplied only where a table
   was actually lost, so for some assignments it is legitimately empty.
2. Write one answer file per paper into `answers/<paper_id>.json`.
3. Validate it:
   `python3 tools/check_my_submission.py answers/<paper_id>.json tasks/<paper_id>.json`
   Fix every error before submitting. Warnings are yours to judge.
4. Hand back what `instructions/SUBMITTING.md` asks for, if present; otherwise the `answers/`
   folder and a short `note.md`.

## Isolation
Work only inside this folder. Do not read another extractor's folder, and do not look for other
readings of your papers. As the brief says, some papers are read independently by more than one
person; seeing someone else's reading would invalidate yours.
