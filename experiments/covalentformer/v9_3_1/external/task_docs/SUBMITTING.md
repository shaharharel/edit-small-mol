# Submitting your work

## What to send

Send the **`answers/` folder** — one JSON file per paper, named exactly as the packet in `tasks/`.

Nothing else is needed. Do not send the packets, the PDFs or the page images back; we have those.

```
zip -r answers_<your-name>.zip answers/
```

## Before you send

Run the checker on all five and confirm **0 ERRORs**:

```
for f in answers/*.json; do
  echo "== $f"
  python3 tools/check_my_submission.py "$f" "tasks/$(basename "$f")"
done
```

Then work through `CHECKLIST.md`.

## What happens next

Your submission is checked on receipt with **exactly the checker in `tools/`** — there is no second,
stricter checker, and nothing is scored that the contract does not state. If it reports errors, we
will send it back with the checker's output and ask you to correct those specific items. Most
submissions that need correcting need one round.

## Please also tell us

A short note alongside your submission, in whatever form suits you:

1. **Roughly how long each paper took**, and how much of that was reading versus recording.
2. **Anything in the instructions that was unclear, contradictory, or that you had to guess at.**
3. **Any question you wanted to ask and could not.** This one matters: during the full run there
   will be nobody to ask, so every question that would have been asked needs answering in the
   materials beforehand.
4. **Any case where the checker rejected or warned about something you believe was correct.**

This note is genuinely useful to us — a difficulty you hit is a difficulty the instructions failed
to prevent, and we would rather fix the instructions than have the next person hit it too. Please
do not smooth it over.
