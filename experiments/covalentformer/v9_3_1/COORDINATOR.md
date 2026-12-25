# Production coordinator — 630 sessions, 20 parallel, rolling queue

For the labelling coordinator running the 3,000-paper extraction. Settings are taken from the
90-paper confirmation run's measured behaviour, not from estimates.

## Shape of the run

| | |
|---|---|
| Archives | `dist/extractor_000.zip` … `extractor_629.zip` |
| Papers per session | **5** (never change this: every measured figure is per-5-paper session) |
| Readings | **3,150** = 3,000 distinct papers + 150 independent duplicates (5%) |
| Concurrency | **20 simultaneous sessions** |
| Queue | **rolling** — when a session finishes, launch the next archive immediately |
| Expected wall time | **~15.8 h** at 20 parallel (630 ÷ 20 × ~30 min) |
| Expected worker time | **~315 h** cumulative |
| Expected attempts | **~8,600** (2.73 per reading, measured) |

Overnight execution is expected. **Reliability over speed**: do not raise concurrency to catch up.
The confirmation run achieved 100/100 with zero interventions at 20 parallel; that is the only
configuration with evidence behind it.

## Rolling queue

Keep exactly 20 sessions in flight. On each completion, launch the lowest-numbered archive not yet
started. Do not batch-launch in waves of 20 — a wave idles 19 workers while the slowest finishes,
and the confirmation run's per-paper times ranged from under 2 minutes to over 12.

## Per-session requirements

Each session gets ONE archive and a FRESH context. Same model and same reasoning effort for every
session — a mixed fleet makes the duplicate readings uninterpretable, because a disagreement then
confounds reader variance with model variance.

No session may see another session's archive, submissions, checker reports, or results. **150
papers are read twice by design; neither reader may know which, or that any paper is duplicated.**
Independence is the measurement — a leaked second reading destroys the only quality monitor that
runs during production.

## Checkpointing

Treat each **reading** as the unit of work, not each session.

- A reading is complete when `answers/<paper_id>.json` exists AND `tools/check_my_submission.py`
  reports 0 errors against its packet.
- Record per reading: archive id, paper id, attempt count, wall time, final checker status,
  and whether an operator intervened. Write it as the reading finishes, not at session end.
- A session interrupted after 3 of 5 papers resumes at paper 4. Do not restart the session: the
  three finished readings are valid and re-reading them wastes budget and produces a second
  reading of a paper that was not chosen for duplication, which corrupts the 5% sample.

## Retries

- **Automatic, up to 3 attempts per reading.** Measured: 2.73 attempts per reading, 65 of 100
  readings passed first attempt, and all 100 reached 0 errors with no operator turn.
- A checker error is a retry. Hand the extractor the checker's own output and let it fix its
  submission; do not fix it for them.
- After 3 failed attempts, stop that reading, record the last submission and the checker output,
  and move on. **Do not escalate to a human to repair the science.** A reading that cannot pass
  is data about the contract, and silently repairing it hides that.
- An infrastructure failure (timeout, crash, lost container) is NOT an attempt. Re-run it.

## Incremental collection

Collect continuously, not at the end. After each session: pull `answers/`, the attempt reports,
the final checker reports, and `note.md`. A 16-hour run that returns nothing until hour 16 gives
no chance to catch a systemic fault at hour 2.

**Return one consolidated ZIP** at the end containing all 3,150 submissions, every attempt report,
final validation reports, per-reading timing, and extractor notes.

## What to report per session

Model, reasoning effort, elapsed time per paper, attempt counts, any interruption or restart, and
any turn where an operator intervened. Extractor-reported limitations stay in `note.md` verbatim.

**Do not adjudicate the science, and do not modify the instructions.** If an extractor says a
packet is wrong, record that and move on — it is a finding.

## Stop conditions

Pause the run and report, rather than pressing on, if any of these appear:

- more than **10%** of readings exhaust all 3 attempts (confirmation: 0%)
- any session needs an operator turn to finish (confirmation: 0 of 20)
- first-attempt pass rate falls below **40%** over any 100 consecutive readings
  (confirmation: 65%)
- two or more sessions fail with the same infrastructure error

The first three mean something differs from the confirmation run, and that difference will be in
3,000 papers of output before anyone reads it.
