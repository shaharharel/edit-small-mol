# Coordinator: start here

You are coordinating a **structured extraction task** across 12 independent extractors. This page is
for you. It is the only document written for the coordinating role; everything else in this package
is written for the extractors.

**Your job is logistics, not science.** Read the limits in "What you must not do" before you begin —
several of them are the reason this task is being run at all.

---

## What is in this folder

```
START_HERE.md          this page -- for you, the coordinator. Do not pass it on.
dist/
  extractor_01.zip ... extractor_12.zip
                       twelve COMPLETE, SELF-CONTAINED assignments, one per extractor
assignments/           the same twelve, unpacked, if you want to look inside
                       (may be absent if you received only the archives)
```

**Each assignment folder is complete on its own.** It contains the full scientific instructions, the
worked example, the checker, its own five papers with their PDFs and page images, and an empty
`answers/` folder. An extractor needs nothing outside their own folder, and no document inside it
refers to anything outside it.

The twelve copies of the instructions are byte-identical — verified at build time — so there is
exactly one version of the task.

---

## What to do

**1. Give each extractor exactly one thing: their own `dist/extractor_NN.zip`.** That archive is the
isolation boundary. An extractor who has only their own ZIP cannot see
another assignment, cannot see this page, and cannot infer anything about how papers were chosen.

**Do not hand an extractor the whole package**, and do not place two assignments where one extractor
can read both. Everything below depends on that.

**2. Launch 12 independent extractors**, one per assignment. Each starts at
`START_HERE_EXTRACTOR.md` inside its own folder.

**3. Keep them isolated.** No extractor may see another's folder, submissions, or questions. They
must not communicate with one another.

**4. Collect, when all are finished**, from each assignment:
   - every file written into `answers/`
   - the checker output for each paper, as the extractor saw it
   - the extractor's short note on time taken and anything unclear (`instructions/SUBMITTING.md`
     asks for it — pass that request on verbatim and return the answers unedited)

**5. Return one ZIP** containing all 60 submissions, preserving which extractor produced which, plus
the notes. Do not merge, reconcile or deduplicate anything.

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
