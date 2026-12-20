# Running the checker

## Requirements

**Python 3.9 or newer. Nothing else.** No pip install, no internet connection, no packages. The two
files in this folder use only the Python standard library.

Check your Python:

```
python3 --version
```

If `python3` is not found, try `python`. On Windows, `py -3`.

## Running it

```
python3 tools/check_my_submission.py answers/<paper_id>.json tasks/<paper_id>.json
```

All five at once:

```
for f in answers/*.json; do
  echo "== $f"
  python3 tools/check_my_submission.py "$f" "tasks/$(basename "$f")"
done
```

While drafting, you can omit the task file:

```
python3 tools/check_my_submission.py answers/<paper_id>.json
```

That runs every check that does not need the paper — JSON shape, vocabulary, internal consistency —
but **not** the ones that verify your quotes against the paper text. Pass the task file before you
send.

## Reading the output

```
ERROR   episode 1 pair 2 outcome 0: ...
WARN    episode 3 pair 0: ...
```

The location is `episode <n> pair <n> outcome <n>`, counting from 0 within each paper, in the order
they appear in your file.

- **ERROR** — your submission will be rejected. Fix all of them.
- **WARN** — something is owed or questionable, but the submission is accepted. Read each one,
  decide, and leave the ones you judge to be wrong about your record.

Messages name the rule they come from (`rule 9c`, `rule 8c`). Look those up in `RULES.md` when the
message alone is not enough.

A clean run means your submission will not bounce on mechanics. It does **not** mean the content is
right — that part is yours.

## It is the same checker we use

The checker in this folder is the one your submission is checked with on receipt. There is no
second, stricter pass, and nothing is scored that the contract does not state. If it passes here,
it passes there.

## If it crashes

A traceback is a bug in the checker, not a verdict on your work. Send us the traceback and the file
that caused it; do not change your record to work around it.
