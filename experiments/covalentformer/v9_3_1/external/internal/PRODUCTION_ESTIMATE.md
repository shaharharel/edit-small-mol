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
65 individual checker errors, and the list is not homogeneous.** Entries per failing submission run
1–5 (median 2); several entries are themselves *summaries* of a systematic defect — one reports **184
errors** from two omissions in the extractor's own output builder, others 27, 25, 15 and 9; and **14
of the 65 carry no checker message at all**, being the extractor's own commentary. An independent
count puts the 65 entries at roughly **322 actual checker messages**, concentrated in a handful of
submissions.

So the table below is **one classification of a heterogeneous list, not a measurement.** It is given
with its rule so it can be re-derived and disagreed with (65 entries, classified by keyword on the
error text):

| cause | entries | what it is |
|---|---:|---|
| quote does not name either compound of the pair | **23** | the pair-evidence rule; the sentence names a range, or names only the analogue |
| summary of a systematic defect, or extractor commentary | 14 | the entries described above |
| value outside an enumerated vocabulary | 8 | invented values such as `scaffold_hop`, `not_applicable`, `explicit_comparator` |
| quote not found in the paper text | 7 | ligatures and primes typed by hand; spans broken by page furniture |
| a judgement field set without its required basis field | 6 | `objective_met` without `objective_met_basis` |
| an episode with no pairs and no stated reason, or no reasoning level | 4 | the "nothing is a real answer" rule, applied as an error |
| ordered mapping, ambiguity-without-alternative, missing table reference | 3 | one each |

*(A hand classification of the same 65 distributes them slightly differently — notably 4 under the
checker defect that penalised a legitimate case, and 2 under the stand-alone-statement rule, which the
keyword pass files under the summary bucket. **The top row is identical under both.** Neither is more
authoritative; what matters is that the classification rule is stated beside the number, because the
underlying list mixes checker messages with extractor commentary and with summaries of 184 errors at
a time.)*

**A fifth of the error entries came from checker defects that no longer exist, and the baseline cannot
be re-measured.** The rules' own change log attributes **9 of the 65** entries to a dash class that
failed to resolve U+2212 compound ranges and **4** to a case-sensitivity bug on the named-label path,
both fixed in the current patch. So **76.7% was measured against a checker that has since changed, and
the change moves it up.**

**It cannot be re-measured by re-running the artifacts.** All 120 *final* submissions pass the frozen
checker with zero errors, and the first attempts were not kept — the baseline exists **only** in the
`*.meta.json` records written at the time. Any "new pass rate" is therefore a **replay**, not a
measurement, and must be labelled one. The replay figure is **82.5%**: 7 of the 28 failures would have
passed first time under the fixed checker.

Quote 76.7% as the pre-fix measurement it is, and 82.5% as a replay. Do not present either as the
current toolchain's measured pass rate, because nothing has measured that.

**Two further production-relevant readings:**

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
  **13 of the 15 records found to carry a wrong direction sit on a paper whose source table was lost
  from the text layer** — measured by the loss detector against the audit's own list of wrong
  directions. Two do not. An earlier revision of this document and of the extraction instructions
  said *every* one did; that was the impression from the auditors' prose before the detector was run
  against the list, and it is corrected here and there. The claim the measurement supports is strong
  enough without rounding it up: **87% of the wrong directions are downstream of a lost table**, and
  no other single cause comes close.
- **There are two distinct table-loss mechanisms, and only one is OCR-shaped.** Raster tables are
  recovered by rendering. **Vector tables are not reachable by OCR or text extraction at all** — one
  audited page carries 1,073 vector drawing objects, 0 embedded images and 1,102 text characters, and a
  text search for the cell contents returns nothing. Rendering works because it flattens vectors to
  pixels. Costing an OCR step alone will under-cover the problem.
- **The machine cost of rendering is now measured, and it is negligible.** Over the 100-packet
  cohort: **107 of 408 announced tables are lost** (71 raster, 36 vector) across **45 of the 100
  papers**, found at **227.9 ms per paper** of detection plus **75.8 ms per paper** of rendering —
  **~304 ms per paper**, 30.4 s wall for the whole cohort. Extrapolated to 3,000 papers that is
  **about 15 minutes of CPU and about 1.4 GB of cached PNGs** (46 MB for 88 rendered pages, scaled).
  Rendering is not a budget line. **Do not confuse this with the human cost below.**
- **The HUMAN time rendering adds is still not measured**, and it is the number that matters. It is
  **not** included in the §1.3 times, because most reference-run extractors did not have the render
  step available; the auditors who did it were doing a different, narrower job. **Treat the per-paper
  time in §1.3 as a floor that excludes rendering**, and `f_render` in §3 as genuinely unknown rather
  than small — the 304 ms says nothing about how long a chemist spends reading a recovered table.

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
| `f_render` | fractional time added by rendered-page verification, in HUMAN time | **not measured.** The machine cost is ~304 ms/paper (§2) and is irrelevant to this term; the reading time is not known. A buyer should price a pilot tranche rather than accept a number from us | pending |
| `f_revision` | fractional time added by correction rounds | **0.09** — 42.5% of submissions revise, and a revised paper's median time is 1.21x a clean one's (64 vs 53 min), so 1 + 0.425 x 0.21 = 1.09; sensitivity: **0.05** if only the 23.3% that fail the checker revise | derived from MEASURED §1.1, §1.3 |
| `Q` | fraction of records that get an independent PDF audit | **buyer's policy**; the reference audit read 200 of 3,021 = 6.6% | MEASURED |
| `V` | cost of one audited record | **buyer's input** | — |

### 3.1 Workload at 3,000 papers — arithmetic, with every input named

Each row is a measured per-paper quantity multiplied by 3,000. **Nothing here is a quality or yield
projection** (§0): these are volumes of work and of traffic, not predictions about what the corpus
will contain.

| quantity | per paper | at 3,000 | what the number is |
|---|---:|---:|---|
| extractor time | 0.92 h median | **~2,760 h** | a **floor from automated extractors** (§1.3), excluding rendering. It is task size, not a human's hours, and it must not be quoted as a labour estimate |
| papers returning for correction | 42.5% | **~1,275** | MEASURED §1.1. Nearly all clear in one round |
| submissions bouncing the mechanical check | ≥23.3% | **≥700** | MEASURED §1.1, and a **floor** for extractors who cannot ask |
| contract ambiguities raised | ~4.0 | **~12,000** | MEASURED §1.4, by extractors who **could** ask. External extractors cannot, so each is either answered in the materials before dispatch or guessed 3,000 times |
| packet defects costing a pair | ~5.6 | **~16,800** | MEASURED §1.4. Most are the lost tables of §2 |
| page rendering, machine | ~304 ms | **~15 min CPU, ~1.4 GB** | MEASURED §2. Not a budget line |
| records given an independent PDF audit, at the reference policy | 6.6% of records | **buyer's policy** | MEASURED denominator only; the record count follows from yield, which §0 forbids projecting |

**The three numbers above that are floors, and why.** 0.92 h was produced by extractors who had the
contract in front of them and were fluent in it. 23.3% was measured **against a checker that has since
changed** (§1.1) and cannot be re-measured, because every final submission passes the frozen checker
and the first attempts were not kept. 4.0 questions per paper came from extractors with a channel to
ask; the external stage has none by design, so the questions do not disappear — they turn into
undocumented decisions. Expect each of the three to be worse externally, and **do not quote a specific
higher number, because we have not measured one.**

### 3.2 Operational risks, ranked by what they would cost

1. **The ~12,000 silent decisions.** The single largest risk, and the only one that is structural
   rather than contingent: every ambiguity an extractor cannot raise becomes a judgement nobody sees.
   The mitigation is not a help desk — it is the ambiguity flag plus the note, used as the materials
   instruct, and a pilot tranche read before the rest is dispatched.
2. **A mid-round packet repair.** A repaired packet is a new hash and therefore a **new round for the
   papers it touches**, not a silent substitution. Repairing packets while a tranche is in flight is
   how two extractors end up graded against different inputs.
3. **A stale or hand-patched rules edition.** Mitigated mechanically: the bundle build refuses a stale
   edition and the edition's hash is reproducible, so a patched one is detectable.
4. **Pricing against yield dispersion** (below). Quartiles 10 / 24 / 40 pairs, maximum 283.
5. **The one open contract blocker**, `reported` with no verified correct use in anything audited
   (§5). Small sample, fault-oversampled, so not a rate — but unresolved.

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

**One-off, not per-paper: the table-transcription evidence set.** The requirement that a table-derived
record carry its page, both row identifiers, the column, the units and the printed numbers **fails 39
of the 120 reference submissions on its own** — not because any reading was wrong, but because nothing
in the older record shape could carry those fields. For an external round the cost is in the **output
template and the briefing**, paid once, not in per-paper effort; an extractor whose template carries
the fields from the first paper meets the requirement for free. An extractor who meets it as a
rejection pays it 39 times in 120. This is the strongest argument for putting the field set in front of
candidates before they start, which the instructions now do.

---

## 5. Blockers to a production dispatch — six closed, one open

### Closed in the current rules patch

Four of the five blockers recorded against the audited corpus were fixed in the rules while
these materials were being written. They are listed because the **cost figures in §1 were measured
before the fix**, and the direction of every one of those fixes is to reduce the external failure rate:

1. **The constructed-quote channel.** A change quote now declares whether it is **verbatim prose** or
   a **table transcription**, the distinction is enforced rather than merely declared, and a
   transcription must carry page, both row identifiers, the column, its units and the printed numbers.
   A transcription is welcome; a transcription presented as a quotation is now an error with a name.
   This also resolves the genuine two-rule conflict below.
2. **"Cannot be determined" now exists on both axes that needed it** — outcome direction gains
   `not_determined` (with a basis field separating measured values from an author's qualitative
   comparison), and the stereochemistry class gains `unverifiable`.
3. **The hypothesis-role quote has a named field.** Measured satisfaction before the fix: **0 of 24**
   records in one auditor's sample, while the role itself was populated in 16 of 24 — the only
   requirement in the contract with a 0% satisfaction rate, for the simple reason that there was
   nowhere to put the quote.
4. **The two rules whose intersection was empty.** In 7 of 24 audited records the only sentence naming
   a compound *was* a results sentence; declaring a transcription is now the sanctioned answer.

### Still open

5. **`reported` has no verified correct use in anything we have audited.** Of 14 audited readings of
   records using it, **13 were judged incorrect and 1 ambiguous; none correct**, over 3 papers and 12
   unique pairs. The sample is small and oversampled for faults, so **this is not a rate** — but the
   value as specified has not once been applied correctly in our corpus. The rules now carry a worked
   example, and the qualification exercise carries two scored items on it; whether that is enough is a
   question for the pilot review, not for me.

That is the only one left. Two items this section previously carried are now closed:

- **Balanced-and-wrong ordered mappings** are covered. The rule now sets out three paths — counts
  differ, counts balance with no corroboration, counts balance with corroboration — and only the last
  ends in an unflagged by-order pair. It also carries the clause that makes the rule work rather than
  backfire: **the ambiguity flag is not a penalty and not a rejection, and inventing corroboration is
  a worse outcome than a flagged pair.** That clause matters more for paid contractors than for us —
  an extractor who believes a flag counts against them will learn to write something plausible into
  the one field that has ever caught this error, improving every metric while destroying the detector.
  It is in the instructions in those terms and it is a mandatory qualification item.
- **The candidate edition of the rules document now exists, and is generated rather than written.**
  The revision chronology, internal paper identifiers, reader ids, repository paths and version
  numbers are stripped; the rule and its reasoning are kept; worked examples are cited by DOI. The
  generator refuses to write unless the enumerated vocabulary is carried through byte-identical and no
  banned pattern survives, and the manifest reports which source hash the edition was built from, so
  a stale edition shows as stale. **A dispatch must regenerate it**: the source document changed five
  times during this work.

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
