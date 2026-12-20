# Coordinator: start here

You are coordinating a **structured extraction task** across 12 independent extractors. This page is
for you. It is the only document written for the coordinating role; everything else in this package
is written for the extractors.

**Your job is logistics, not science.** Read the limits in "What you must not do" before you begin —
several of them are the reason this task is being run at all.

---

## What is in this folder

```
START_HERE.md          this page
instructions/          the shared scientific task: what to extract and how. ONE copy.
                       Every extractor reads this. Nobody edits it.
assignments/
  extractor_01/ ... extractor_12/
                       twelve isolated assignments, 5 papers each, with their own
                       packets, PDFs, page images, checker and empty answers/ folder
```

60 assignments across 12 folders. Each folder is self-contained apart from the shared
`instructions/`.

---

## What to do

**1. Launch 12 independent extractors, one per assignment folder.**

**2. Give each extractor exactly two things:**
   - its own `assignments/extractor_NN/` folder, and
   - read access to the shared `instructions/` folder.

   Each extractor starts by reading `instructions/README.md`, then its own `ASSIGNMENT.md`.

**3. Keep them isolated.** No extractor may see another's folder, another's submissions, or
   another's questions and answers. They must not communicate with each other.

**4. Collect, when all are finished:**
   - every file written into each `assignments/extractor_NN/answers/`
   - the checker output for each paper, as the extractor saw it
   - each extractor's short note on time taken and anything unclear
     (`instructions/SUBMITTING.md` asks them for this — please pass it on verbatim)

**5. Return one ZIP** containing all 60 submissions, preserving which extractor produced which, and
   the notes. Do not merge, reconcile or deduplicate anything.

---

## What you must not do

These are not stylistic preferences. Each one, if broken, destroys part of what this run measures.

**Do not resolve scientific questions on an extractor's behalf.** If an extractor asks what a rule
means, whether a value counts, or how to treat an ambiguous paper, **do not answer it**. Record the
question and return it with the results. Whether the written instructions can stand on their own,
without anyone to ask, is precisely what is being tested — an answer from you substitutes your
judgement for the measurement.

**Do not modify, summarise, rewrite or supplement the instructions**, and do not add guidance of
your own. The extractors must work from exactly the materials in this package.

**Do not perform adjudication.** Do not decide whether a submission is correct, do not score it, and
do not rank extractors. Pass the checker's own output through unaltered.

**Do not edit, complete or "improve" any submission**, including obvious-looking mistakes. A
submission that is wrong is data; a submission you corrected is not.

**Do not tell extractors anything about how papers were chosen**, and do not look for or infer
structure in the assignment. Some papers appear in more than one assignment by design. **Do not
identify, flag or mention this to anyone**, and do not place two copies of the same paper with one
extractor. Disclosing it would invalidate the comparison that the overlap exists to support.

**Do not reassign a paper between extractors**, and do not let one extractor finish another's work.
If an extractor cannot complete its assignment, return it incomplete and say so.

---

## If something goes wrong

Report it with the results rather than working around it:

- A missing or unreadable file, a PDF that will not open, a page image that is absent.
- The checker failing to run, or crashing with a traceback. A traceback is a bug in our tool, not a
  verdict on the extractor's work — return it and leave the submission alone.
- An extractor stopping partway.

An honest, incomplete return tells us more than a tidied one. We would rather receive 47 submissions
and a clear account of what happened to the other 13 than 60 of uncertain provenance.

---

## What success looks like

60 submissions, each the independent work of one extractor, each checked with the checker shipped in
its own folder, returned with their notes and nothing added or removed.
