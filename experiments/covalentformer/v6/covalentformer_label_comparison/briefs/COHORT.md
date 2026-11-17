<!-- COHORT brief v1. Read JUDGE.md first: you are adjudicating work written against it. -->

# COHORT — adjudicate the three judges, and report what the cohort actually establishes

Three chemists have each scored all 240 cases independently. You are the fourth reader. Your job is
**not** to re-score the cases, and not to average the three. It is to say what their three readings
jointly establish, and to resolve the cases where they split.

You work from `judge_out/judge_A.json`, `judge_out/judge_B.json`, `judge_out/judge_C.json` and the
same batch pages the judges read. You do **not** have the key that says which side is which, and
you must not try to infer it — your output is read beside that key, and a cohort that guessed the
assignment cannot be distinguished from one that found a real effect.

## 1. Run the tally first

```
python tools/tally.py --judges judge_out/judge_A.json judge_out/judge_B.json judge_out/judge_C.json
```

It prints, per axis: the three-way agreement, each pairwise agreement, Fleiss' kappa over the three
categories, the majority verdict per case, and the per-stratum breakdown. Quote its numbers rather
than recomputing them by hand. **Do not quote a pooled win rate as a corpus number** — the
informative strata are oversampled by design, which the manifest records and the tally reweights.

## 2. Resolve the splits yourself

A case is **split** when the three judges do not share a majority on `overall`, i.e. all three
disagree (`1`/`2`/`tie`). For every split case:

1. Read the page and both labels yourself.
2. Read all three judges' `why` and `errors` for that case.
3. Decide, and say which judge's reading you are adopting and why — or that none of them is right,
   which is a legitimate outcome and the most informative one.

Write these to `cohort_out/resolutions.json`, keyed by case id, each with `overall`, `adopted_from`
(`A`, `B`, `C`, or `none`), and a `why` of one or two sentences.

## 3. Audit the judges against the evidence

This is the part that cannot be automated and is the reason a cohort exists.

* **Check a sample of the `errors` claims.** For at least 25 claimed errors spread across the three
  judges, open the page and verify the claim. An error claim that is itself wrong matters more than
  a scoring disagreement, because it will be read as evidence. Report the verified rate per judge.
* **Check the abstentions.** Find every case where one label has `intent_source: none` and report
  how each judge treated it. The contract says an honest abstention must not be marked down for
  saying less than a guess; a judge who systematically prefers the confident label is a judge whose
  `intent_clarity` and `intent_usefulness` columns cannot be used.
* **Check for a style tell.** `tools/check_citations.py` reports the objective citation-error rate
  per side and the mean number of contacts cited per side. If one side is systematically longer, or
  cites systematically more contacts, a judge may have been scoring that rather than the chemistry.
  Report whether each judge's win rate correlates with contact count or word count.
* **Report every `page_defects` entry**, deduplicated, with your own verdict on each. A defect in
  the evidence invalidates both labels on that case, and those cases should be named so they can be
  dropped from any downstream number.

## 4. What to write

`cohort_out/COHORT_REPORT.md`, in this order:

1. **The headline, as a number with its uncertainty** — per axis, the majority win rate by stratum
   and the reweighted overall, with the three-way agreement beside it. An axis whose agreement is
   at chance does not have a headline, and you should say so rather than reporting its rate.
2. **What the cohort establishes, and what it does not.** Be explicit about the difference between
   "one side is better" and "the judges could not tell them apart". A null result here is a real
   and useful finding: these two label sets were written against the same contract, so equivalence
   would mean the contract, not the team, is doing the work.
3. **The resolved splits**, with counts by which judge was adopted.
4. **The judge audit** — verified error-claim rate per judge, abstention handling, correlation with
   length and contact count.
5. **Page defects**, with your verdict on each.
6. **Anything the three judges all missed** that you found while reading. Name the cases.

Numbers, with the file and case id they came from. No prose summary of a number you did not run.
