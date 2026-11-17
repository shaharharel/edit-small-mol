# Internal vs external intent labels — a blind head-to-head

Self-contained. Everything needed is in this folder: no database, no network, no account on
anything. **Read this file, then `briefs/JUDGE.md`.** The brief is the contract and outranks this
file wherever they differ.

---

## 1. What this is

The same analogue pairs have been labelled twice, independently:

* an **in-house** round — 19 chaired batches, two chemists plus a chair per batch
* an **external engagement** — all 32 batches, two labellers plus a chair per batch

Both wrote against the **same contract** (`REVIEWER.md` v10, body sha256 `ef1dc3588630`) and the
**same evidence pages**. So the question is not which corpus is bigger. It is: *given identical
evidence and identical rules, which reading is the better chemistry?*

That is a question for chemists. Three judge all 240 cases independently; a cohort reader then
adjudicates them and reports what the three jointly establish.

## 2. Scope — where every count comes from

```
python tools/check_citations.py        # cases, atom rows, citations, per-side error rate
cat manifest.json                      # cases, batches, strata, population shares, seed
```

No document here states a count that is not also derivable from the files. An earlier round of this
project shipped three documents in one folder claiming three different corpus sizes, each typed by
hand, with nothing in the task able to detect the disagreement.

At the time of writing: **240 cases, 4 batches of 60, over 141 target accessions**, drawn from the
**1,734** pairs that carry a usable (non-`REJECT`) label from both rounds.

## 3. What is blind, and what is not

* Which team wrote **LABEL 1** is a seeded per-case coin flip — internal on 125 of 240 cases,
  balanced within every stratum. The builder asserts both.
* Every field that identifies a round is removed before a label reaches a page: the chair's `why`,
  its `disagreement` prose, and `notes`. Those carried outright tells. Pages are checked against a
  banned-string list at build time.
* Case ids are neutral (`C0001`…). Neither round's own ids appear.
* **The key — which side was which — is outside this folder.** A key inside the folder is a key
  that gets read.

Not blind, and not hideable: length, number of contacts cited, and writing style. If you can tell
the two apart that way, say so in `notes` — it is a finding about the corpus.

## 4. The sampling is deliberately uneven, and that has a consequence

Of the 1,734 comparable pairs, 74% sit in the cell where both chairs said ADOPT — where the two
labels are most likely to be equally fine. Spending the judges' effort there would measure almost
nothing, so the informative strata are oversampled:

| stratum | drawn | population |
|---|---|---|
| both chairs ADOPT, crystal | 67 | 39.4% |
| both chairs ADOPT, literature | 67 | 35.0% |
| the two chairs' verdicts differ | 72 | 21.6% |
| the two rounds disagree on whether an aim is inferable | 33 | 4.0% |

The last row is small in the population and oversampled 3.5× on purpose: in the in-house round,
`intent_source` disagreement was the best defect detector available — 8/8, 6/6 and 4/4 across three
batches, with the *abstaining* side right every time.

**So the raw pooled win rate from this task describes no real corpus.** `tools/tally.py` prints it
labelled as such, beside the rate reweighted by the population shares in `manifest.json`. Quote the
reweighted one, or quote per stratum.

Clustering is capped rather than ignored: **at most 3 cases per target accession**. 1,885 pairs do
not sit in 1,885 independent series.

## 5. The one axis that needs no judge

```
python tools/check_citations.py --self-test     # run this first
python tools/check_citations.py
```

It re-reads every contact either label cites against that case's own atom table — row present,
partner correct, distance matching to 0.01 Å. No judge, no key. Already run on this build:

```
905 citations over 240 cases · LABEL 1 457, LABEL 2 448
citation errors: 0 and 0
self-test: a transposed distance, an off-page residue and a rowless atom are all CAUGHT
```

Both label sets are clean on the one thing that can be checked mechanically, which is why the
remaining four axes are opinions and have to be collected as such. The self-test exists because a
dedicated QA gate in this project once reported 7 of its 9 checks clean when all 7 were blind: **a
gate that reports zero must prove it can report non-zero in the same run.**

## 6. How to run it

```
batches/batch_0001.txt .. batch_0004.txt     60 cases each, evidence + LABEL 1 + LABEL 2
briefs/JUDGE.md                              the contract — four axes, forced choice, error records
briefs/COHORT.md                             the fourth reader: adjudicate, audit, report
tools/check_my_submission.py                 gate your own file before handing it in
tools/check_citations.py                     the objective axis, plus its positive control
tools/tally.py                               agreement first, then win rates per stratum
judge_out/                                   three judges write judge_A.json, judge_B.json, judge_C.json
```

1. Three chemists, each **all 240 cases**, independently. Do not read another judge's file.
2. Each runs `tools/check_my_submission.py` on their own output and fixes what is genuinely wrong.
3. The cohort reader runs `tools/tally.py`, resolves the three-way splits by reading the pages,
   audits the judges, and writes `cohort_out/COHORT_REPORT.md` per `briefs/COHORT.md`.

## 7. What a null result would mean

Worth saying in advance, so it is not read as a failure: the two rounds wrote against the same
contract. If the judges cannot tell the label sets apart, that is the finding that **the contract,
not the team, is doing the work** — which is the most portable result this comparison can produce.
An axis whose three-way agreement sits at chance has no headline at all, and `tally.py` marks it.
