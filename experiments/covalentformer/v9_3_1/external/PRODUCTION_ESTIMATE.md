# Production cost and throughput — what is measured, and what is not

**Scope.** This estimates what it costs to run the extraction task at scale with **paid external human
extractors**. Every number is labelled **MEASURED** (with its denominator) or **EXTRAPOLATED** (with
the assumptions it rests on). Nothing here is a schedule.

**Standing constraint.** No external extraction is authorised. The internal pilot must be completed,
reviewed and explicitly approved first. This document prepares the estimate; it does not license the
spend.

---

## 0. The one thing this document will not do

**It does not project dataset quality or yield to 3,000 papers as if measured.** Three reasons, each
sufficient on its own:

1. **The pilot's paper selection was biased.** Papers were drawn to satisfy a compound-label coverage
   requirement, and known-hard packets were deliberately included. The 3,000-paper pool is not drawn
   the same way.
2. **The audit sample was deliberately skewed.** Predicted-faulty records were oversampled about 8x
   (80 of 200, against a 4.9% base rate). Pooled audit figures are reweighted where stated; raw counts
   are shown beside every weighted estimate. No per-reader rate in the audit is a corpus rate.
3. **The extractors were not human contractors.** The reference run's 120 extractions were produced by
   automated extractors working from the same contract. They are the right instrument for measuring
   **the contract's clarity** and **the task's intrinsic ambiguity**; they are a poor instrument for
   measuring **a human's hours**. Every per-paper time figure below inherits that limitation and says
   so.

Where a projected number is genuinely needed, it is given as a **model with named inputs**, so a
reader can substitute their own rate rather than inherit ours.

---

## 1. MEASURED — the reference run

Denominator throughout: **120 extractions, 20 extractors × 6 papers, covering 100 distinct papers**
(20 of the 120 are second independent readings of a paper another extractor also had).

### 1.1 Correction burden

| quantity | measured | denominator |
|---|---:|---|
| first-attempt checker pass | **92 (76.7%)** | 120 submissions |
| first-attempt failure | **28 (23.3%)** | 120 submissions |
| failures cleared in **one** correction round | **26 of 28** | 28 failures |
| failures needing a **second** correction round | **2 of 28** | 28 failures |
| mean attempts per submission | **1.475** | 120 submissions |
| submissions taking more than one attempt | **51 (42.5%)** | 120 submissions |

**The last row is the one to budget against, not the first.** 23 submissions passed the checker on
their first attempt and *still* went round again — the extractor revised on a warning or on its own
re-reading. So the real revision rate is **42.5%**, not 23.3%; the checker catches rather less than
half of what actually gets revised.

### 1.2 What the first-attempt errors were

The run recorded **65 first-attempt error entries** across the 28 failures. **Those 65 entries are not
65 individual checker errors.** Entries per failing submission run 1–5 (median 2), and several
entries are themselves *summaries* of a systematic defect: one reports **184 errors** from two
omissions in the extractor's own output builder; others report 27, 25, 15 and 9. A defensible reading
of the individual-error total is **several hundred**, concentrated in a handful of submissions.

Classified by cause (65 entries; classification rule stated so it can be re-derived):

| cause | entries | what it is |
|---|---:|---|
| quote does not name either compound of the pair | **23** | the pair-evidence rule; the sentence names a range, or names only the analogue |
| summary of a systematic defect, or extractor commentary | 14 | the entries described above |
| value outside an enumerated vocabulary | 8 | invented values such as `scaffold_hop`, `not_applicable`, `explicit_comparator` |
| quote not found in the paper text | 7 | ligatures and primes typed by hand; spans broken by page furniture |
| a judgement field set without its required basis field | 6 | `objective_met` without `objective_met_basis` |
| an episode with no pairs and no stated reason, or no reasoning level | 4 | the "nothing is a real answer" rule, applied as an error |
| ordered mapping, ambiguity-without-alternative, missing table reference | 3 | one each |

*(This is my own classification of the recorded entries, by keyword on the error text; a hand
classification handed to me earlier distributes the same 65 slightly differently — notably it counts 4
under the checker defect that penalises a legitimate case, and 2 under the stand-alone-statement rule,
which my keyword pass files under the summary bucket. The classification choice must be stated with
the number; the top row is identical under both.)*

**Two production-relevant readings:**

- **The single largest cause is mechanical, not interpretive.** 23 of 65 entries are a quote that does
  not name both compounds — and in several cases the extractor was right and the checker was wrong,
  because the sentence names its compounds **inside a range**. That is a tooling fix, not a training
  fix.
- **The expensive failures were self-inflicted output-builder defects, and they were cheap to clear.**
  The submission with 184 errors cleared in one pass, because all 184 came from two omissions. Cost
  tracks **error classes**, not error counts.

### 1.3 Time per paper — self-reported, by automated extractors

| quantity | measured |
|---|---:|
| submissions reporting a time | **118 of 120** |
| median | **55 min** |
| mean | **59.7 min** |
| range | **14 – 120 min** |
| median, papers yielding ≥20 pairs | **71 min** (n=66) |
| median, papers yielding <20 pairs | **46 min** (n=52) |
| median, submissions that failed the checker first time | **64 min** (n=28) |
| median, submissions that passed first time | **53 min** (n=90) |
| correlation of time with pair yield | **Spearman ρ = +0.631** (n=118, p < 1e-10) |

**Read this as a measurement of task size, not of human hours.** It tells you reliably that a
high-yield paper costs about **1.5x** a low-yield one and that a bounced paper costs about **1.2x** a
clean one. It does not tell you what a medicinal chemist bills for the same paper, and it must not be
quoted as if it did.

### 1.4 Questions the contract did not answer

| quantity | measured | per paper |
|---|---:|---:|
| genuine contract ambiguities raised | **483** | ~4.0 |
| packet defects that cost a pair | **667** | ~5.6 |
| submissions raising at least one of each | **120 of 120** | — |

**This is the most important number in this document for external readiness.** Our own extractors —
fluent in the schema, with the contract in front of them and a channel to ask — logged a median of
about **four genuine ambiguities per paper**. External extractors will have **no one to ask**. Every
one of those 483 either gets answered in the materials before dispatch, or gets guessed 3,000 times.

### 1.5 Yield per paper, and its concentration

Denominator: **3,021 recorded pairs over 100 papers** (97 papers yielded ≥1 pair; 3 yielded none).

| quantity | measured |
|---|---:|
| median pairs per paper | **24.5** |
| mean pairs per paper | **30.2** |
| quartiles (25th / 50th / 75th) | **10 / 24 / 40** |
| maximum, one paper | **283** |
| share of all pairs held by the top 10 papers | **33.4%** |
| papers yielding ≥20 pairs | **57 of 100** |

**A third of the corpus comes from ten papers.** Any per-paper pricing model is therefore pricing a
very long-tailed quantity, and a per-pair model pays a windfall on a handful of papers. §4 returns to
this.

### 1.6 Agreement between two independent extractors on the same paper

Denominator: **20 duplicate papers, 19 with a defined ratio** (on one, both readers recorded no
modifications — agreement on absence).

| quantity | measured |
|---|---:|
| median unordered Jaccard | **0.933** |
| median directed Jaccard | **0.913** |
| pooled unordered | **376/525 = 0.716** |
| pooled directed | **375/526 = 0.713** |
| direction agreement on shared modifications | **375/376 = 99.7%** |
| aggregate counts, reader A vs reader B | 419 vs 482 (**13% apart**) |
| median Jaccard, papers yielding ≥20 records | **0.690** (n=11, pooled 0.698) |
| median Jaccard, papers yielding <20 records | **0.967** (n=8, pooled 0.821) |
| correlation of agreement with paper yield | **Spearman ρ = −0.672, p = 0.0016** |

Both the median and the pooled figure must be reported: they measure different things, and the gap
between 0.933 and 0.716 **is** the finding — the pooled ratio weights by pair count, so it is
dominated by the large enumeration tables.

**Mechanism, and it matters for pricing:** disagreement is **not distributed noise. It is concentrated
in large enumeration tables** — exactly the papers that also cost the most time. Two careful readers
agree almost perfectly on *which direction a change went* (99.7%) and on *how many* modifications a
paper contains (13% apart), and divide on *which specific comparisons to enumerate* from a big table.

### 1.7 Record quality, from the blinded audit

Denominator: **200 unique records, 115 episodes, 57 papers, 40 doubly scored**, each verified against
the source PDF by an independent reader. **Predicted-faulty records were oversampled ~8x; weighted
figures reweight to the population, raw counts are given beside them.**

| axis | raw | weighted |
|---|---:|---:|
| faithfulness supported | 173/200 = 86.5% | 80.0% |
| attribution defect | 12/200 = 6.0% | 3.7% |
| structural inconsistency | 28/200 = 14.0% | 12.4% |
| identity, parent endpoint wrong | 2/200 = 1.0% | 1.6% |
| identity, product endpoint wrong | 16/200 = 8.0% | 3.3% |
| outcome direction wrong | 15/190 = 7.9% | 11.0% |
| outcome unit wrong | 8/149 = 5.4% | 7.8% |
| outcome value wrong | 1/148 = 0.7% | 1.1% |
| **clean on the core five axes** | **134/200 = 67.0%** | **67.4%** |
| clean on the core five **and** numeric **and** retrospective | **107/200 = 53.5%** | **47.8%** |

Endpoint identity accuracy: **380 of 398 scorable endpoints = 95.5%** (93.0–97.1), coverage 398/400 =
99.5%.

**The acceptance rate a production run should plan for is the union, not the best axis.** Half the
records in an 8x-faulty-enriched sample are clean on every axis at once; two-thirds are clean on the
core five.

---

## 2. MEASURED — what verification costs, and what it buys

- **The automated quarantine screen is not a substitute for reading.** Frozen before adjudication, it
  predicted 80 records faulty; 13 of the 18 genuinely identity-wrong records were among them.
  **Precision 13/80 = 16.2% (9.7–25.8), recall 13/18 = 72.2% (49.1–87.5).** It removes about **five
  sound records for every unsound one it catches**, and misses about a quarter of the unsound ones. It
  is a triage aid for human review, not a gate.
- **Rendered-page verification is a correctness requirement, not a nicety.** **Six auditors reached
  this conclusion independently**, by different routes and with no contact, and **all ten mention page
  rendering across 33 papers**; each recovered every value it needed by rendering at 170–400 dpi.
  Prevalence as counted by individual auditors over their own assignments: 8 of 16 papers, 4, 7 of 20,
  8 of 15, ~10 of 16, 4, and 6 of 14. One auditor's estimate for pre-2010 ACS papers in its sample:
  **~40%**.
  **Every confirmed wrong direction in the audit sat downstream of a table the text layer could not
  reach.**
- **There are two distinct table-loss mechanisms, and only one is OCR-shaped.** Raster tables are
  recovered by rendering. **Vector tables are not reachable by OCR or text extraction at all** — one
  audited page carries 1,073 vector drawing objects, 0 embedded images and 1,102 text characters, and a
  text search for the cell contents returns nothing. Rendering works because it flattens vectors to
  pixels. Costing an OCR step alone will under-cover the problem.
- **Rendered-page verification adds time per paper, and that time is being measured separately**
  (render-path workstream). It is **not** included in the §1.3 times, because most reference-run
  extractors did not have the render step available; the auditors who did it were doing a different,
  narrower job. **Treat the per-paper time in §1.3 as a floor that excludes rendering.**

---

## 3. EXTRAPOLATED — the cost model

Nothing in this section is measured. It is arithmetic over the measured quantities above plus three
inputs that only the buyer can set. **Substitute your own values.**

```
cost_per_paper  =  R x [ T_base x (1 + f_render) x (1 + f_revision) ]  +  Q x V
```

| symbol | meaning | value to use | source |
|---|---|---|---|
| `R` | extractor's hourly rate | **buyer's input** | — |
| `T_base` | hours on a median paper, before rendering | **buyer's input**; the reference run's 0.92 h is a floor from a different kind of extractor | MEASURED §1.3, limitation stated |
| `f_render` | fractional time added by rendered-page verification | **render workstream's measurement**; not yet available | pending |
| `f_revision` | fractional time added by correction rounds | **0.09** — 42.5% of submissions revise, and a revised paper's median time is 1.21x a clean one's (64 vs 53 min), so 1 + 0.425 x 0.21 = 1.09; sensitivity: **0.05** if only the 23.3% that fail the checker revise | derived from MEASURED §1.1, §1.3 |
| `Q` | fraction of records that get an independent PDF audit | **buyer's policy**; the reference audit read 200 of 3,021 = 6.6% | MEASURED |
| `V` | cost of one audited record | **buyer's input** | — |

**Three structural multipliers a flat per-paper price gets wrong:**

1. **Yield dispersion.** Quartiles are 10 / 24 / 40 pairs and the maximum is 283. A median-priced
   paper and a 95th-percentile paper are not the same job. Price per paper with a **yield band**, or
   per pair with a **cap and a floor**; a pure per-pair rate pays a windfall on ten papers that hold a
   third of the corpus, and a pure per-paper rate makes those ten papers the ones an extractor rushes.
2. **Rendering is per-paper and roughly independent of yield.** It falls on the long tail of small
   papers as heavily as on the big ones, and the §1.3 times exclude it.
3. **Enumeration disagreement rises with yield** (ρ = −0.672). The papers that most need two
   independent readings are precisely the expensive ones — so a duplicate-reading policy of "10% of
   papers at random" buys much less than "every paper above the 75th percentile of compound count".

**Expected failure rate to plan for, with its caveat.** Floor **23.3%** of submissions bouncing the
mechanical check once, from MEASURED §1.1. It is a **floor, not an estimate**, for external
extractors: the reference run's extractors were fluent in the schema, had the contract in front of
them, and could ask — and they still logged ~4 genuine ambiguities per paper. Expect the external rate
to exceed it; do not quote a specific higher number, because we have not measured one.

---

## 4. Per-paper cost drivers, ranked by what the data supports

1. **Pair yield / table size.** Drives time (ρ = +0.631) and disagreement (ρ = −0.672) simultaneously.
   It is the dominant variable in the task and the one that should set the price band.
2. **Whether the key tables survive into the text.** Decides whether the paper needs a render pass,
   and, if it is skipped, decides whether the record is *wrong* rather than merely thin. A large
   minority of papers need it; two distinct loss mechanisms; one audited 90-compound paper with all 18
   tables absent yielded **one** fully quantified pair.
3. **Correction rounds.** 42.5% of submissions revise; nearly all clear in one round. Cheap per
   round, and it is the easiest cost to over-forecast.
4. **Ambiguity handling with no one to ask.** ~4 per paper. The cost lands either in the materials
   (once) or in 3,000 silent guesses.
5. **Document type.** Reviews and perspectives are a **different kind of document** and the rules do
   not yet cover them; a modelling or virtual-screening paper may legitimately yield zero episodes.
   Both appear in the pool and both will cost an extractor time before yielding little or nothing.

---

## 5. Blockers to a production dispatch, as things stand

These are not timeline risks; they are items that would make the spend unsound.

1. **The constructed-quote channel is undetectable.** Where a pair is read from a table, a
   hand-written summary of the row can be submitted in place of a verbatim quote, and no check in the
   pipeline can distinguish it from a fabrication. The external materials now forbid it in terms; a
   **checker rule requiring the raw cell text, or an empty quote field, is the actual fix** and it is
   not in place.
2. **Two enumerated vocabularies have no "cannot be determined" value** — outcome direction and the
   stereochemistry class. An extractor with an unreadable table must either omit a required key or
   assert something false, and the field most likely to absorb the guess is the one most likely to be
   consumed as a training label.
3. **One contract requirement has no field to satisfy it.** The rules demand a quote for the
   hypothesis-role field and never name the key; two extractors independently invented the same field
   name. Measured satisfaction: **0 of 24** records in one auditor's sample carried it, while the role
   itself was populated in 16 of 24. This is the only requirement in the contract with a 0%
   satisfaction rate.
4. **Two rules have an empty intersection on real packets.** In 7 of 24 audited records, the only
   sentence naming a compound *is* a results sentence — so the rule demanding the quote name a
   compound and the rule forbidding outcome language in that quote cannot both be satisfied. An
   external extractor meeting this has no way to comply and no one to ask.
5. **`reported` has not been used correctly once in anything we have audited.** Of 14 audited readings
   of records using it, 13 were judged incorrect and 1 ambiguous; none correct, over 3 papers. The
   sample is small and oversampled for faults, so this is not a rate — but it means the value as
   currently specified has **no verified correct use** in our corpus, and it is now the subject of two
   scored qualification items.

---

## 6. What a production run should measure from day one

So that the next estimate is measured rather than modelled:

- **time per paper, per extractor, split before and after the render step** — the single missing input
  to §3;
- **first-attempt pass rate per extractor**, reported separately from final validity, exactly as the
  reference run did, and never used punitively, or it stops being reported;
- **contract questions per paper**, with the answer given — this is the early-warning signal that the
  materials are under-specified, and it saturates quickly;
- **duplicate readings weighted toward high-yield papers**, not sampled at random, with pooled *and*
  median Jaccard both reported;
- **the share of papers that needed a render pass**, and the share where it changed a recorded value —
  the second is what justifies its cost.
