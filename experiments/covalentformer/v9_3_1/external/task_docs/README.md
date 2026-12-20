# Recovering design reasoning from medicinal-chemistry papers

You have **five papers**. For each one, your job is to recover *why* the chemists made the changes
they made, and *what happened* when they did — in a structured form, grounded in the paper's own
words.

You do not need to be a medicinal chemist to do this well. You do need to read carefully and to be
strict about one thing: **write what the paper says, not what it probably meant.**

---

## Start here, in this order

1. **Read `EXTRACTION_INSTRUCTIONS.md`.** Twenty minutes. It is the practical guide: what each
   field means and, just as important, when to leave one empty.
2. **Open the worked example side by side.** `example/task_doc_30775.json` is a paper packet like
   the five you have. `example/answer_doc_30775.json` is a complete, accepted answer for it.
   `example/WALKTHROUGH.md` explains that answer field by field, including why some fields are
   empty.
3. **Read `COMMON_MISTAKES.md`.** It is short, and every item on it is a mistake real extractors
   have actually made on this task. It will save you more time than anything else here.
4. **Do one paper.** Run the checker on it (below). Fix what it reports. Read its warnings.
5. **Do the other four.** Run the checker on all five. Work through `CHECKLIST.md`.
6. **Send your `answers/` folder back.** See `SUBMITTING.md`.

`RULES.md` is the full contract. It is long and you do not need to read it end to end before
starting. Use it when the checker points you at a rule number, or when `EXTRACTION_INSTRUCTIONS.md`
does not settle a question. It is the authority: where it and anything else disagree, it wins.

---

## What you are given

Two folders. **This one**, shared and read-only, holds the task:

```
README.md                 this page
THE_SCIENTIFIC_TASK.md    what you are recovering, and why
EXTRACTION_INSTRUCTIONS.md  the practical field-by-field guide
RULES.md                  the full contract (the authority)
VOCABULARY_REFERENCE.md   the allowed values
SCHEMA.md                 the exact output shape
COMMON_MISTAKES.md        read this one early
CHECKLIST.md              work through before you send
SUBMITTING.md             what to return
example/                  a complete accepted answer, with a walkthrough
```

**Your own assignment folder** holds your papers and your work:

```
tasks/      your five paper packets, one JSON file each
pdfs/       the original publication for each paper, as a PDF
pages/      page images for tables missing from the packet text (see below)
answers/    EMPTY. Your work goes here, one file per paper
tools/      the checker you run before sending
```

Work inside your own assignment folder. Everything in this shared folder is reference.

Each packet in `tasks/` holds the paper's extracted text, its tables, the compound labels the
authors used, and the compound pairs you are asked to explain. **The structures and the compound
identities are already verified — take them as given.** You are not being asked to check chemistry.

### The PDF is not optional

The packet text comes from the PDF's own text layer, and that layer is sometimes incomplete or
damaged. Printed tables go missing. Minus signs vanish. A micro sign (µ) can drop out and leave a
number looking a thousand times larger than it is.

**So: when a number matters, look at the PDF.** Specifically, you must check the original before
you conclude that a value does not exist, and before you resolve an ambiguous unit, an ambiguous
stereochemistry, or a comparison you cannot otherwise pin down.

Where we already know a table is missing from the text, the packet tells you so and `pages/` holds
a **page image of that table as it was printed**. Read the value off the image. That is a primary
source and it is the best evidence available for those tables.

If you still cannot establish a value after looking at the PDF, that is a real and acceptable
answer — record the outcome as unverifiable. **Do not infer a number from the surrounding prose.**

---

## What you write

One file per paper: `answers/<paper_id>.json`, matching the name of the packet in `tasks/`.

The shape is specified in `SCHEMA.md`, demonstrated in `example/answer_doc_30775.json`, and there is
an empty skeleton at `example/template_empty.json`. In outline:

- A paper contains **episodes**. An episode is one design decision: an objective, optionally a
  hypothesis and a strategy, and the constraints the chemists were working under.
- An episode contains **pair_changes**. A pair change is one specific modification — compound `5a`
  became compound `5b` — described in the authors' own terms, with the quote that supports it.
- A pair change contains **outcomes**. An outcome is one measured result for that pair: an
  endpoint, the two values, the units, and which way the number moved.

---

## Running the checker

```
python3 tools/check_my_submission.py answers/<paper_id>.json tasks/<paper_id>.json
```

Python 3.9 or newer. **No packages to install** — no pip, no internet, standard library only.

It prints `ERROR` and `WARN` lines.

- **ERROR means your submission will be rejected.** Fix every one.
- **WARN means something is owed but not wrong.** Read each one and decide. Some warnings are
  correct about your record and worth fixing; others are the checker reading an English sentence
  and getting it wrong, in which case leave your record as it is. **A warning is never a reason to
  change a record you believe is right.**

You can run the checker without the task file (`python3 tools/check_my_submission.py answers/x.json`)
while drafting; pass the task file for the complete set of checks.

---

## The two rules that matter most

**1. A quote must be verbatim.** Every quote field must be text copied exactly from the paper —
character for character, including its typos and its odd spacing. Do not tidy it, do not translate
it, do not join two sentences with an ellipsis. The checker searches the paper for your quote, and
if it cannot find it, that is an error. If you cannot find words that support a field, the honest
answer is to leave the field empty.

**2. An empty answer is a real answer.** Papers routinely report dozens of analogues without ever
saying why they were made. Roughly a quarter of pairs have no stated reasoning at all. For those,
leaving the reasoning empty is **correct and expected** — it is not a gap in your work, and we would
rather have an empty field than a plausible guess. Inventing a rationale is the single most damaging
thing you can do to this dataset, because it cannot be told apart from a real one afterwards.

---

## If something is unclear

Use your judgement and record the paper, not your inference. The guidance for genuinely ambiguous
cases — missing information, unsupported claims, contradictory evidence — is in
`EXTRACTION_INSTRUCTIONS.md` under "When the paper will not tell you". Where it says to leave
something out, leave it out. An incomplete record that is true is worth more to us than a complete
one that is partly invented, and the checker is designed on that assumption.
