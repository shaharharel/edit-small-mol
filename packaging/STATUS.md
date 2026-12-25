# CovalentFormer v9.3 — execution order 02 status

One page. Actual results, open blockers, hardware use, next commands.
Nothing here is a benchmark result. Nothing here is a scientific claim.

## The one-line verdict

The machinery is built and the first real-weight gate passes, on **memorization of
hand-written records**. No generalization result exists. Every inference backend
exercised outside the GPU gates is a deterministic fake or a tiny random-weight
GPT-2. The head-to-head M1 / M2 / M3 comparison has **not** been run.

## For whoever reads the first real run — read this before the numbers

1. **`generation_caveats.json` must be read beside `report.json`.** `report.json` carries only
   `tables` and `title`, by the evaluator's design, so the **format-compliance caveat**, the
   no-backfill evidence, the source stamp and the truncation verdict live **only** in the
   sidecar. The format-compliance caveat is the sentence standing between "the frozen control
   scored near zero" and "the frozen backbone cannot do the task".
2. **If `truncation_aborts` is present, those numbers measure OUR token budget, not the
   model.** A truncated plan spends its whole product allocation unbackfilled, so one
   miscased or over-long plan costs ten attempts, not one.
3. **`None` is not zero anywhere in these artifacts.** A rate shown as `None` with a
   `vacuous` or `not_examinable` flag means **no trial happened** — it is an absence of
   evidence, not a measured zero, and a verdict of `NOT EXAMINABLE` says to look at the run
   rather than at the model.
4. **Every number produced outside a real-weight GPU gate came from a scripted or
   seed-scripted stand-in.** Each such test says so in its docstring and each artifact carries
   a `_warning` naming the fixture backend. What those demonstrate is plumbing — allocation,
   seeds, parsing, no-backfill, status mapping, accounting, scoring, prefix algebra — **and
   none of it is evidence that any model works.**
5. **A row describing what we HOLD was read as a statement about what the run DID, and it
   reached an external reviewer that way.** This table said of r06: *"the local copy stops at
   step 19 — auth expired before the gate JSON was pulled."* True, and about our copy. The
   reviewer's report came back saying **M2 reached step 19.** The run reached **60 of 60** and
   passed. Nothing was miscalculated and nothing was overstated; the sentence simply did not
   force the reader to notice which of the two it was about. This is the seventh instance of
   the same family and **the first to escape the team**, which is the whole argument for the
   planted failure and the decision-named test: a presentation defect is invisible to its
   author by construction, so only a reader who does not already know the answer can find it.
   **Every row in these tables now states the run's terminal state and its collection state as
   two separate facts.** (Eighth instance, same day, and the purest: a dtype verdict
   whose negative branch was **unreachable** — it compared the request against itself through a
   no-op `.replace('bfloat16','bfloat16')` and would have printed `dtype_request_honoured: true`
   on every run, including one that fell back. Not a wrong number; a check that could not fail.
   Found by its author reading the diff and asking whether the check could ever say False — which
   is a question to ask of the diff, never of the output, because a check that cannot fail looks
   exactly like a check that passed.) If the archive's other claims were taken from the same mid-run
   snapshot, they may understate other completed work too — r07 through r10 were recorded as
   "RAN TO COMPLETION, NOT COLLECTED" and all four have since collected and passed.

## Two corrections to this document, 2026-12-25

**I reported "no shipped baseline number is affected" by the salt-echo defect. That was wrong.**
I searched `E2E_SUMMARY.json`, found none of the metrics in its `result` dict, and reported that
*the stream* carries none. That summary's keys include **`report_json` and `report_md`** — pointers
to the real report, which I saw in the key list and did not follow. `report/report.json` carries
`non_parent_yield` per query and `distinct_non_parent_yield` in the aggregate, and `validity` per
query, which I had explicitly named among the metrics I claimed were absent.

Corrected and independently verified with RDKit on the shipped stream: `q_0efe3ed093bd53f3`
(sodium salt) `non_parent_yield` **0.42 → 0.40**, `q_f2602903d45bf6a4` (dihydrochloride)
**0.14 → 0.12**, three echoes of the principal fragment each, scored novel. On the dihydrochloride
the model returned its own input **9 times in 35 parsed attempts — 26%** — and the shipped report
calls a third of those novel. Not re-run: two points on two of 48 queries does not warrant GPU
time, so the recommendation stands on sound reasoning instead of the unsound reasoning that first
produced it. **The original values are kept beside the corrected ones.**

Two things make this mine rather than unlucky. `verify_package.py` has `FIELD_ALIASES` and walks
nested structure **precisely because a metric lives under a path you did not expect** — the
instrument was built for this failure and I ran a flat regex over a single file instead. And the
rule this document enforces on every check — **nothing to examine SKIPs with a reason and the row
count read, never OK** — is what would have caught it: my search returned zero hits and I reported
*absent*. **Zero hits in the wrong artifact is not evidence of absence.**

**And a ninth instance, of a new shape.** I asked that the salt complement be *printed* even when
empty; the inference owner implemented it as an assertion that the complement is **non-empty**,
which failed the moment a republication legitimately made it zero. **A test that demands a
category be non-empty forbids the clean case.** Not a number meaning something other than its
label — a *test that cannot pass on correct data*. It shares a root with the dtype verdict whose
negative branch was unreachable: ask the diff **"what correct state would make this fail?"**, the
mirror of **"can this fail at all?"**

## A tenth instance, in a different place: the specification, not the run

Every defect catalogued above is in something that **ran**. This one is not, and it has not bitten.

Stage 3 specifies work in **epochs**. On the post-exclusion 512-episode panel at accumulation 16
× 3 epochs that resolves to **169 steps for the grouped sampler and 733 for row-uniform** — a
4.3× mismatch, the same defect item 3 exists to fix, at the real budget instead of the smoke
budget. Stage 3 is safe today **only because every arm in it is grouped**, which is a property
nobody wrote down. The trap is armed and waits for someone to add a row-uniform comparator while
leaving `--epochs 3` in place.

Two things follow. **Measuring work in epochs is what generated the original 6-vs-28**, so the
defect and its reintroduction share a cause rather than merely resembling each other. And the
warning belongs **in the launcher at the point of use, not only in the evidence file** — the next
person to add that comparator will be reaching for `--epochs`, not reading `GATES.md`. That is
also the honest explanation for why the original survived: the flag was right there and the
mismatch was not visible from it. **A warning filed where the correct reader would look is worth
less than one filed where the mistaken reader will be standing.**

A related correction of mine in the same exchange: I wrote "roughly 174 steps, where both samplers
repeat" as the operating point. Both repeating is right; **174 is grouped's alone.** A figure
correct for one arm, presented as characterising both — written in the same message that warned
against letting a single budget choice masquerade as a measurement.

## An eleventh shape: a correct conclusion resting on an accident

The training owner checked whether adopting another owner's salt classification put them on a
side of a live dispute, and found two independent reasons it does not:

1. all eight disputed formate rows are on the **dev** panel; `matched_core_train_v1` has **0**
2. membership is decided by `n_fragments > 1`, **which the judgement does not move** — a formate
   solvate is a disconnected product under either reading, so the dispute changes what the second
   fragment is *called* and never which rows are trained on

They note they nearly reported "unaffected" on reason 1 and stopped. **Reason 1 is luck: if a
formate row later lands on the training panel it fails, and reason 2 still holds.** A conclusion
that is correct today because of an accident, presented as a finding, is its own member of the
family — and unlike the others it cannot be caught by checking the conclusion, only by asking what
would have to be true for it to keep holding.

Their characterisation of the dormant-spec category is also sharper than mine and replaces it:
**the property that separates it is that it has no output to inspect.** Everything else catalogued
here could in principle be caught by reading an artifact; a specification that is safe only
because of an unwritten property can be caught only by reading it against an arm that does not
exist. That is why the placement of the warning mattered more than its wording.

And one observation on the ledger itself, from the same exchange: of the two figure-level errors
traded today — their 28 and my 174 — **neither was found by its author.** Theirs was found by
someone recomputing a figure they had already stated; mine by someone asking whether a choice was
a measurement. **A figure correct for one thing and presented as describing another is invisible
from inside the sentence that wrote it**, which is the presentation-defect argument arriving at
the level of a single number.

## Agreement on a failure is strong where agreement on an answer is weak

The standing rule in this document is that **two implementations agreeing is not evidence about a
number** — convergent error is the common case when one choice is more obvious. Today produced
what looks like a counterexample and is not, and the distinction matters enough to state.

Three owners independently wrote a size proxy for "which fragment is the spectator", and all three
were wrong in the same direction:

| route | the proxy | how it failed |
|---|---|---|
| counterion vocabulary | RDKit's 15 salt definitions | 8 formate solvates called extraction defects |
| parent-copy detection | `max(frags, key=len)`, then heavy atoms | `[I-]` — four characters, ONE atom — over `CCN`; then tartaric acid (10) over a 9-atom drug; then a racemate's tie broken by position |
| training exclusion | second-largest fragment ≤ 6 heavy atoms | a 7-atom counterion beside a 43-atom drug read as a defect |

**Agreement on an *answer* can come from a shared wrong assumption. Agreement on a *failure mode*,
reached independently from different starting points, says the mode is intrinsic to the approach
rather than to any implementation.** So "a size threshold cannot distinguish a published counterion
from a broken extraction — only the vocabulary can" is a finding about the method, not three lists
that happen to agree. It is now a stated criterion checkable against an external reference
(`panels.COUNTERION_CRITERION`), not a list.

**A related shape, from the same exchange.** The `minor_fragments` field existed *specifically to
make the label auditable*, and on the tartrate case it named the drug as the minor fragment — the
label was right only because a fallback rescued it. **A field naming the drug as the spectator is
worse than no field**: an audit trail that is wrong does not merely fail to help, it misleads the
one reader it exists for.

**And the dispute did not need resolving.** The contested call (is formate a counterion or a
co-crystal former?) turns on charge state, which **this corpus does not record** — 305 of 336 minor
fragments are written neutral, *all 190 hydrochlorides among them*, and formate by the same
convention. But the category separates "present because of how the compound was isolated" from
"present because the extraction is wrong", and formate is explained by isolation under **either**
reading. **The contested axis is orthogonal to the one the category decides**, so the chemistry can
stay open while the classification is sound — recorded as `what_the_criterion_does_not_decide`
rather than settled by fiat. A verdict would have put a decision in the artifact dressed as a fact.

## A pin you re-pin whenever it fails is a check that cannot fail

`EVALUATOR_COMMIT_OF_RECORD` pins the scoring path so a run can state that its Hit@k figures are
comparable. A deliberate correction to `cascade.py` made future runs report `identical: False`, and
the obvious response — re-pin to the corrected commit — is wrong twice over.

**Measured:** a bare re-pin flips **three of five shipped streams from pass to fail.**
`e2e_mol2mol_v7` and `e2e_rules` were scored *at* `bfdbd1ad` and pass on the first branch;
`e2e_drugassist` was scored at `0605c412` and passes on the second, because its recorded
`scoring_path_identity.commit_of_record` **is** `bfdbd1ad`. Move the constant and all three lose
their warrant for a change that affects none of them — including the archive-C replay that passed
41 checks in an outside reviewer's hands.

**And the governance argument decides it even without that.** If the response to a False is to
update the expectation, the check cannot fail, and **the eighth instance has reappeared one layer
up, in governance instead of in code.** The pin's value was never that it reads True; it is that a
False is **expensive to clear**. A bare re-pin makes it free.

**Resolution: a ledger of accepted pins, not a scalar and not an allow-list of diffs.** Each entry
carries the commit, the date, what changed in the scoring path, and what measured effect it had on
shipped numbers. A stream passes if its commit — or its measured-identical recorded pin — is any
entry. Drift is a commit in no entry. **An allow-list of diffs grants a blanket exemption to future
change, which is how real drift gets waved through; a ledger of pins records which states were
examined and what each one moved.** The first says "ignore this kind of difference", the second
says "these specific states were examined, here is the impact of each".

Incidental, and predating all of this: `e2e_rules_saltfix` was scored at `4fb71cee` with **no
`scoring_path_identity` block at all**, so it already fails the check today.

**The day's best formulation, and it is a pair.** For a test: *what correct state would make this
fail?* For a measurement: *what wrong state would make this pass?* Three of today's defects were
the second — a `count > 0` guard that passed because of a defect, a frequency procedure whose
category's emptiness was partly self-fulfilling, and a `warhead_matches_on_largest` measuring the
wrong fragment while looking like chemistry. **In each the instrument was reporting its own
construction.**

## A value-preserving substitution is invisible to every check that looks at values

The baselines owner found that adding a corrected rules stream **silently repointed `random_edit`
and `frequent_edit` at it**, and that the substitution **would have validated under replay.** Three
checks were in place and all three were blind, each for its own reason:

| check | why it was blind |
|---|---|
| **replay** | it recomputes reported metrics from shipped rows; the substituted rows produce the same metrics — both reports hash to `75c0c3078aeb` |
| **`verify_package.py` `_check_methods`** | it checks one *checkpoint* per method, and the share is DECLARED — see below |
| **scoring-path hash identity** | sameness is the thing being preserved, so it cannot distinguish preserved-because-correct from preserved-because-substituted |

**A value-preserving substitution cannot be detected by looking at values. Only provenance can see
it.** So "stream of record keeps the slot, the re-run ships as `also_present`" is not tidiness; it
is the only layer at which the defect exists to be found.

**The gap in my own verifier is worse than an omission.** `_check_methods` states in its docstring
that `random_edit` and `frequent_edit` sharing one development vocabulary is NORMAL and must be
*declared* rather than failed, because failing it "would train a reviewer to ignore the check".
That reasoning is still right. But it means **those two methods reach the check already carrying a
declared share, so it passes while saying nothing about which stream each one's rows came from.
The declaration that stops the check crying wolf is what would have waved the substitution
through.** A whitelist written to keep a check credible became the hole in it.

**DONE** (`_check_stream_of_record`, written by the inference owner against this verifier at the
coordinator's request — the author of the whitelist is the one person who cannot see what it fails
to cover). A method supplied by exactly one stream is unambiguous and needs no declaration. A
method supplied by two or more requires `STREAM_OF_RECORD.json` at the evidence root,
`{"<method>": "<relative stream path>"}`, naming the one whose rows are the result; the OK verdict
also names every stream that was **superseded**, so a reviewer sees the displacement rather than
only the declaration.

**The axis is what makes it independent, not the strictness.** `_check_methods` keys on the
*asset* a method used, which is legitimately shared and therefore declared. This keys on the
*stream* the rows arrived in, which is where a substitution lives. A shared vocabulary is
invisible to this check and an extra stream is invisible to that one, so **neither whitelist can
hole the other.**

**Five controls, both directions, all exercised** (`tests/packaging/test_verify_package.py`):

| control | verdict |
|---|---|
| one stream per method, no declaration | OK |
| two streams for one method, **undeclared** — byte-identical rows, every value preserved | **FAIL**, methods named |
| declared stream of record, present | OK, superseded stream named |
| declaration naming a stream that supplied no rows (dangling pointer) | **FAIL** |
| shared checkpoint, one stream each (the other check's whitelist) | OK |

Measured against the shipped packages, which is what the controls were built from: `random_edit`
and `frequent_edit` each have **2400 rows in both `e2e_rules` and `e2e_rules_saltfix`**, with
identical `method_id` and `checkpoint`, so nothing on a row distinguishes them. **Those two
packages would fail this check today** until a `STREAM_OF_RECORD.json` declares which is of
record — which is the point, and the first thing it caught.

## A lookup that falls back on a miss cannot tell you it missed

The deepest instance of the day, and the one whose mechanism nobody guessed.

The corrected cascade still picked **tartaric acid** as "the molecule" on a tartrate salt — the
exact failure the identity rule was written to remove, on the molecule chosen to demonstrate it.
The cause was not six missing vocabulary entries. **The list already held tartaric acid**, as the
flat `OC(=O)C(O)C(O)C(=O)O`; the corpus writes it with stereocentres, `O=C(O)[C@H](O)[C@@H](O)C(=O)O`,
which canonicalises to a different string. The entry had been added for exactly this case and
**never matched anything.**

**The general fact: an unmatched vocabulary entry fails OPEN into the size fallback, so a short
vocabulary is silent.** The mechanism was right, the behaviour was unchanged, and nothing reported
a difference — which is why it survived review. A lookup that falls back on a miss cannot tell you
it missed.

Fixed two ways rather than one, because the union alone would have left the trap for the next
species: membership is now **stereo-blind**, and the vocabulary is the **union**, in the evaluator.
Verified independently here — ten salt cases including both tartrate stereoisomers and the flat
form all resolve to the drug with `basis=sole_substantive_fragment`, and the racemate control still
reports `largest_of_several_substantive`. What is pinned is the **basis**, not the answer:
`largest_of_several_substantive` on a plain salt now fails the suite.

**And the test was the failure, not a bystander.** It asserted that size and identity *disagree* on
the tartrate case. They did — because identity never reached a verdict and deferred to size. The
assertion was satisfied while the behaviour was precisely what it was written to prevent: **the
instrument reporting its own construction, arriving inside the test written to stop it.**

### Two corrections to this document's author, both the same shape

**I measured one artifact and concluded about another, twice.** Searching `E2E_SUMMARY.json` for
yield metrics and reporting that *the stream* carried none. And upgrading the training owner's
retraction to "a number cannot do this" on the strength of the evaluator's tartrate inversion —
where **0 of their 148 excluded rows have a counterion larger than its drug**, so a correctly-tuned
threshold would have labelled every one right. They measured it and gave the credit back.

Their observation on why that is hard: **an unexamined credit is still an unmeasured claim, and it
arrives in your favour, which is the harder direction to check.** Every discipline in this document
points at claims that might be wrong *against* us — planted failures, negative controls, "can this
check fail?". A claim arriving in your favour triggers none of them, and the person positioned to
check it has no reason to.

## Size-as-the-molecule, fourth instance — committed while verifying a report of the first three

The baselines owner checked my salt-echo measurement against their own artifact, as asked, and got
**11 body-echoes where I had reported 3**. They nearly reported the problem as worse than I said.
The difference was their error, by **the exact defect I had described to them in the message they
were checking.**

Seven of their 11 are the parent body **plus a new disulfide fragment**. The parent body is the
largest fragment, so a largest-fragment test calls them echoes. **The model did not echo; it
appended a separate chemical entity.** My 3 stands.

That is the **fourth** instance of size-as-a-proxy-for-identity in one day, after string length on
`[I-]`, heavy-atom count on tartaric acid, and position on a racemate. **It was committed by
someone who had just read a description of the first three.** Knowing that size is not the property
that makes something a counterion turns out not to be the same as not reaching for the proxy.
Recorded in Appendix F.4 under their name with the seven products named, which is more useful than
the correction.

### The 7 are a finding of their own, and are recorded as one

**A valid, novel-scoring output that is the unchanged input with an unrelated fragment bolted on.**
Not an echo and not a design. Arguably worse than an echo, since it scores as novel on every metric
we compute — and it **would have been invisible inside a count of echoes**, which is where the
largest-fragment reading would have filed it. A wrong bucket does not merely miscount; it destroys
the category that would have been interesting.

### A zero-match join reappeared inside the fix for a different one

`e2e_mol2mol_v7` names queries **positionally**, so the two held-out `q_<hash>` ids matched **zero**
of its rows and the first pass reported mol2mol's denominator unchanged at 48 — entirely plausible,
because a stream need not contain every query. Resolved through the id map to `q0014` and `q0022`,
both present, neither a hit. **Twice now a join returning nothing has been indistinguishable from a
join returning a true negative**, and both times the plausibility of the wrong answer is what
carried it.

### Option 2 applied, both denominators side by side

| method | hits@50 | as shipped (n=48) | held out (n=46) |
|---|---|---|---|
| `mol2mol` | 10 | 0.2083 | **0.2174** |
| `frequent_edit` | 8 | 0.1667 | **0.1739** |
| `random_edit` | 4 | 0.0833 | **0.0870** |
| `drugassist` | 1 | 0.0208 | **0.0217** |

**Neither held query scored a hit in any stream** — the check that this is the references and not
the methods. Shipped column not restated; warrant is the order's item 2 and the rebuilt dev panel,
not the method-level `incremental_clm` precedent.

## A running mean cannot show you a trend reversal — my hypothesis, refuted by my own test

I diagnosed the baselines run's rising s/attempt (2.6 → 3.09 → 3.39 → 3.66) as **O(n²)
serialization**, offered KV-cache growth and output length as alternatives, and proposed timing
generation separately from the write. **The test was right and it refuted my hypothesis outright.**

| query | s/attempt | mean tokens | **ms/token** |
|---|---|---|---|
| 1 | 2.34 | 41.6 | **56.0** |
| 5 | 4.10 | 73.5 | **55.6** |
| 7 | 5.26 | 94.7 | **55.5** |
| 9 | 5.78 | 103.1 | **56.0** |
| 10 | 2.90 | 52.3 | **55.7** |

**ms/token flat under 5%, and time outside generation is exactly 0 — `sum_runtime` equals wall
elapsed, 1791s against 1791s.** No write overhead exists to find. Output length is the whole story.

**The sequence was never monotonic**: per-query it runs 2.34, 3.24, 2.70, 3.46, 4.10, 2.70, 5.26,
3.34, 5.78, **2.90**. The figures reported to me were the runner's **cumulative** average, which
integrates varying output lengths and can therefore only rise smoothly. **A running mean cannot show
you a trend reversal, which is exactly what query 10 was.**

**My error was skipping my own discipline.** I have spent the day insisting that a number be
identified before it is explained, and I explained a sequence without asking whether it was
cumulative or per-query. A monotonic sequence is *evidence of smoothing* at least as much as
evidence of a trend, and the smoothing hypothesis is the cheaper one to test. By-product worth
keeping: **56 ms/token is a constant on that box**, so remaining time is predictable from total
tokens rather than attempt count, and `hit_token_limit` ≈ 0% confirms 192 is ample for the M0-Y task.

### A fix that discards true information is worse than the wrong value it replaced

`METHOD_INDEX.json` carried `"mode": "A"` as a literal with a note asserting **"Every scored stream
here is MODE A"** — and that note *is* the claim that stops a parent-only baseline being read as a
head-to-head. The dev panel is goal-conditioned, so this **would have shipped false within the
hour, in the artifact whose only job is to prevent that comparison.**

The first fix read just the top-level key and returned `"unknown"` for two streams — **worse than
the literal, because the literal was right for most rows and `unknown` discards true information.**
Now read per stream from both spellings, returning `MIXED-WITHIN-STREAM` when records disagree
rather than picking one, with the archive claim flipped to MIXED and an explicit refusal to pool.
**Found by reading the output, not by the build failing.**

### The sharpest form of the blocklist finding is not mine

I credited the `Query` constructor's silent drop of unknown fields with being what actually stopped
gold reaching a prompt. The inference owner went further: **the drop was not a safety mechanism, it
was a convenience for ignoring extra columns.** Nobody wrote it to protect anything. The real
protection was a side effect of an ergonomic choice while the stated protection was inert — **worse
than a redundant check, because a reviewer reading the guard sees a deliberate defence and has no
reason to look for what is really holding the line.**

## An absent field is not a determination — and a second field is not a fix

Three defects in one small table, all arithmetically correct, reported by the baselines owner.

**dtype was a file away from where the misreading happens.** Moved into the row label
(`float16 / Tesla V100-SXM2-16GB`), on the same principle as the launcher warning: **a fact belongs
where the mistaken reader will be standing**, not in the provenance file they will not open.

**The denominator was the literal `48`.** Now counted.

**mol2mol was labelled "rule-based (no model)" because it records no dtype.** That is **an absence
read as a determination** — the third instance today of the same conflation, after a dropped field
read as one never computed and a zero category count read as a clean corpus. Now
`cpu, precision not recorded`, which is what was actually known.

**And the near-miss is the most useful part: a `gpu_name` field was added before noticing the record
already carried a nested `gpu` dict naming the V100.** The packager simply was not reading it.
Reverted — **the fix was to read the field, and a second one would have drifted.** Adding a field
where one exists does not correct the report, it creates two sources of truth that agree until they
do not.

### The warning that was right with a wrong conclusion — and the refusal that matters

The ChemDFM dry run flagged *"scoring path differs from the commit of record"*, one file: the
corrected `cascade.py`. **The cascade is reached only via T5, which is gated on `mol1`.** Verified
here independently, from both sides: `mol1` is `None` in all five shipped manifests, and **no T5 key
appears anywhere in any of the five reports.** So no cascade code executes for any baseline stream,
and **the cascade fix cannot move any baseline number — no appendix entry is owed.** The salt defect
reaches these streams through `accept_generated`, a different path, already recorded in Appendix F.

**What makes this worth recording is what was not done.** Narrowing the compared path list until the
diff vanished would have cleared the warning and is **the same move as accepting a commit label** —
refused earlier the same morning. Instead: the manifest records what moved, the reachability
evidence and the gate condition, and the verifier gains a third accepted case **explicitly named as
the weakest of the three.** A ledger whose entries are not ranked becomes an allow-list by degrees.

**One note on my own check.** My first probe for T5 was a substring test that returned True for all
five streams — it would have read as a contradiction of a correct claim. A key-level scan returned
NONE. **A probe too crude to distinguish presence from coincidence does not get to speak**, which is
the same rule as a join returning zero.

## A vocabulary mismatch wearing a measured zero

The purest instance of the family, and the only one that required **nobody to make a mistake.**

The reason vocabulary in `CONNECTIVITY.json` moved from `{salt_or_counterion,
multiple_substantive_fragments}` to `{formulation_artifact, extraction_or_encoding_error}` — an
improvement, correctly made. A consumer reading those names with `.get(..., 0)` then reported:

```
excluded=115   salt=0   defect=0
```

**Membership stayed exactly right and both named counts silently became zero.** "115 products
excluded, none of them salts" is indistinguishable from a measurement and is the precise opposite of
the truth: 114 of the 115 are salts. The true split is 114 salt / 1 defect.

**Reading a vocabulary by name fails as a zero, not as an error.** That is a property of `.get()`
with a default, and it is in a great deal of code. Every earlier instance lived in something one of
us had written that week; this one arrived **through a dependency**, so no review of anyone's own
diff could have reached it.

**Fix:** explicit mapping that **raises on an unmapped reason**, mutation-tested by injecting a
third vocabulary; `reason_counts` and `reason_vocabulary_seen` now ship verbatim beside the named
buckets so the buckets can be **checked rather than trusted**; and the test asserts the buckets
account for **every** excluded row, which makes a future silent zero impossible rather than unlikely.

**The narrow key-set rule has now earned itself twice in a day, in two different ways** —
`DEV_QUERIES.json` by a **missing** key, `CONNECTIVITY.json` by a **present** key whose values had
changed meaning. **The second is the harder one: nothing was absent, so no shape check would have
caught it.** Only naming the vocabulary did.

### Swept for other instances — and the sweep is weak, which is the point

72 total/parts groups across the panel, baseline and run artifacts: **0** where a positive total has
all named parts zero. **But this check only fires on the extreme form.** A mismatch that zeroes one
bucket while another stays positive passes it, and no structural heuristic can know which keys are
parts of which total. **The mechanical version is weak and the per-consumer assertion is the real
one** — the same conclusion as the staleness sweep, reached twice from opposite directions.

### An identity by accident, and a flag that asked for nothing

**`--frozen` attaches no adapter. Without it the task name becomes an adapter name and a fresh LoRA
is attached — whose B=0 init makes it mathematically the identity, so the numbers would very likely
have been right.** The eleventh shape, concretely: a correct result resting on an accident, here
PEFT's default rather than our intent. Then the same shape one layer in — **the flag prevented the
wrong behaviour and did not record the right one**; the artifact now carries `frozen_backbone`,
`method_id`, `adapters_attached` and realized dtype, and **asserts 0 trainable tensors rather than
trusting the flag that asked for it.**

**And the budget flag was a no-op.** `--max-new-tokens` does not survive `decoding_for_method` —
measured: passing 8 still resolves 192. The launcher was passing 192 and 384 explicitly, so it
**read as control it did not have, and would have looked most reassuring exactly when the per-task
resolution had gone wrong.** It now asserts the resolved value from each artifact. **A no-op flag is
worse than no flag, because it manufactures confidence precisely in the failure case.**

## An artifact verified only against its producer is not verified

The data owner published `DEV_QUERY_INPUTS.json` with nested `join_keys` / `inputs` — **structurally
correct for the `paper_id` requirement and unloadable by the consumer's loader.** Every one of their
tests passed, **because each checked the projection against the schema they had just invented.**

**That is the instrument reporting its own construction, relocated into a build step.** The producer
wrote the schema, the tests, and the artifact, so the three agreed perfectly and the only party who
could have disagreed — the consumer — was never asked. Their fix is the right shape: **the builder
now calls the consumer's `load_queries` and fails at build time if it refuses.** A round trip, not a
richer schema.

**It found a second defect within a minute of existing**, in the consumer's own refusal message: the
config section is `infer`, and the message told the reader to set **`inference.queries`**. Written
in the same commit that removed a default pointing at a file nobody had published — so **a fix for a
missing file pointed at a field nobody has, behind a refusal that looked correct.**

### The same rule applied to my own artifacts, and a fourth crude probe caught in time

`packaging/GOAL_TO_TEST.tsv` names 14 tests. I checked whether they exist and my probe reported
**10 of 14 missing** — because it matched `test_*` names against `def test_*` definitions only,
while ten of them are test **modules**. All fourteen resolve: four functions, ten tracked files.
**Fourth time today a probe too crude to distinguish its target from a near-miss produced a finding
I nearly reported**, and the fourth time the recovery was checking the specific claim rather than
the neighbourhood.

**But the round-trip gap in that artifact is real: nothing verifies those names automatically.** It
is correct today because I have just read it, which is the same standing as the projection before
the build-time check. **Owed, and this time verified before being claimed:** `verify_package` should
resolve every name in `GOAL_TO_TEST.tsv` against collected tests and fail on one that does not.

### Every green count today carried an unstated selection

`tests/packaging` had never been run alongside the other suites. Run together, **53 evaluator tests
failed** — pre-existing, reproducing before any of today's changes, caused by a fixture directory
named `src` poisoning `sys.modules['src']` for every later import. **So every "N tests pass" any of
us reported today, mine included, was a narrower selection than it sounded, and the selection is
invisible in the number** — the same shape as a rate without its denominator. The honest form is
**1,485 pass / 2 fail / 1 skip combined**, against 34 / 527 / 926 alone.

The two residual failures are **dual module identity**: `verify_package` puts the package's own
`src` on `sys.path`, so one file becomes two module objects and therefore **two distinct exception
classes**, and `pytest.raises` reports DID NOT RAISE while the code behaved correctly. Per-test
eviction cannot reach it because the import happens at collection. **The fix is one import spelling
across the suites — an owners' decision, deliberately held until the matched comparison is running.**

## A's queue reconciliation: the subtraction was invalid, and the queue is not the campaign

The order flagged that `3,136 - 2,664 - 26` does not equal 507. It does not, and **the subtraction was
the wrong instrument rather than wrongly evaluated.** Measured by identity set difference on A:

```
MANIFEST_v5.tsv distinct keys      3,793   (md5 d78069b6394e1457a2e9ae11ec310a45, key is COLUMN 2)
queued distinct keys               3,129
built  distinct keys               2,673

queued but unbuilt  = TRUE PENDING   524
built but NOT in the queue            68   <- why a subtraction overstates completion
built outside the manifest           607   <- expansion chunk_800-841 plus earlier union
```

**The subtraction assumes built is a subset of queued. 68 built keys are not in the queue**, so
`queued - built - failures` is not a count of anything. Earlier ticks reporting 509, 507 and 444 all
carried that defect; **524 by set difference is the figure, and it is what the order asks for.**

### Unique pending MANIFEST identities, which is a different and larger number

```
manifest keys BUILT                2,066  of 3,793
manifest keys NOT yet built        1,727
   of those, currently QUEUED         43
   of those, NOT in the queue      1,684
```

**"Jobs left" against the queue (524) is not "work left" against the manifest (1,727).** Finishing
the present queue reaches at most ~2,590 of 3,793 manifest keys. Of the 1,684 unqueued manifest
identities, the documented exclusions account for roughly 639 — 562 deliberately held ambiguous
jobs, 52 oversized, 25 unqueueable mixture/salt SMILES — which **leaves on the order of 1,045
manifest identities neither built nor queued nor accounted for by a recorded exclusion.** Stated as
arithmetic, not as a claim that they are lost: the held set is held, and the remainder has not been
traced to a decision. The standing "677 feasible jobs, ~43.7 GPU-h" figure describes **the queue**,
not the campaign.

**Headroom and liveness, same tick:** root 21 G free at 94% used (floor is 8 G, no action);
`v93_cofold_out` 1.4 G, `v93_msa` 2.7 G; driver 1, boltz 4, GPU 30,456 / 40,960 MiB at 100%;
zero `.tries` files in the queue, so no permanent failures are recorded there. The earlier
`permafail=0` was read from `v93_work`, which the driver wipes per chunk, and **a count taken from
a directory that is rebuilt every chunk is not evidence about retries.**

### Fifth crude probe of the day, caught before it was reported

My first pass took the manifest key from **column 1** and reported **235 distinct keys** against a
ground truth of 3,793 — column 1 is `chunk_NNN`, so 235 is the number of chunks. It also reported
"built outside manifest: 2,673", i.e. all of them, and "manifest unbuilt: 235", i.e. all of them.
**Two impossible numbers and a third that happened to look plausible.** Caught by asking what the
columns were before believing what they contained. Fifth instance today; same recovery each time.

## Actual results

| What | Result | On what | Not what it shows |
|---|---|---|---|
| M1 one-Adam-step, four-adapter gate | 672/672 intended LoRA tensors changed, 0/579 frozen backbone tensors moved; loss 3.3379 → 2.2543 | real ChemDFM-v2.0-14B, A100-B | M2/M3-R/M3-M still running |
| M3-M real-weight overfit | **exact_recovery 1.0** (threshold 0.8), PASS | same 16 hand-written records, A100-B | memorization, as above |
| M1 real-weight overfit | **16/16 greedy exact product recovery** (threshold 80%); loss 2.9004 → 2.24e-05; structure loss 5.17 → 0; greedy replay after save+reload identical | 16 **hand-written** training-only records (`engine=handwritten`, `HW-*` ids) | memorization on training data. NOT generalization. Rerun on the real panel owed |
| Template | ChatML renders byte-identically under transformers 4.46.3 and 5.9.0; no Alpaca path in the shipped modules | pinned checkpoint | — |
| Field spans | `_structure` mask verified on the real tokenizer; straddling token inside the field; tags and EOS trained exactly once | pinned Qwen2 BPE vocabulary | — |
| Panels | all 7 reconciliation targets reproduce exactly, no count forced: 4,886 papers / 139,360 pair rows / 133,372 structural / 42,737 +G+H / 15,504 G/H/S / 13,465 quantitative over 1,749 episodes | D5K snapshot | 2 of the 7 have no published definition; every admissible reading is reported |
| Splits | 0.7501 / 0.0999 / 0.1501, largest component 50 papers (1.06%); overlap across partitions: parent 0, product 0, molecule-any-role 0, directed pairs 0/130,480, **reversed** pairs 0, rendered prompt 0/45,384 | 4,886 papers, seed 20261222, grouped by paper | PROVISIONAL, not frozen. Scaffold overlap is non-zero BY DESIGN (346 parent, 553 product) and is not leakage |
| Program holdouts | FGFR4 and ZAP70 closures recomputed on D5K (8 and 3 publications; the FGFR4 widening to 8 papers / 258 molecules reproduces the audit exactly), removed from every partition **before** keys, groups, splits or sampling — 456 rows, 166 of them closure pairs sitting in *other* publications | D5K | deliberately NOT placed in a test fold: this phase has no test-fold access, so a fold would be an access path rather than a guard |
| Baseline replay | `report.md` and `report.json` byte-identical on re-run; Hit@50 **10 / 8 / 4** recounted independently, and again through the model-side path | 48 queries × K=50, three methods | **mode A** (parent only). NOT a head-to-head with goal-conditioned models |
| Prefix stability | direct arms unconditional; chain stable only while `n_plans` fixed; **NOT** stable across 5×10 → 10×10 | measured | `assert_prefix_compatible` raises rather than plotting it |
| Multi-reference scoring | frequent_edit 0.219 ambiguous vs 0.063 single-answer; random_edit reverses (0.063 vs 0.125) | real baseline data | pooling would have averaged this away |
| Edit region E | map coverage **77.2%** (772/1,000), 72.3% with a confident positive; **44.5% ± 4.9 of pairs end-to-end usable** (178/400, measured jointly); 100% of pairs preserved for the core tasks | 1,000 and 400 random real D5K pairs, seed 20261222 | DISABLED by default. The two ceilings cannot be multiplied — see below. 74.5%/69.9% are WITHDRAWN (a cap in our code, not a change in the corpus) |
| Contrastive | **0 eligible of 3,116 screened**; 326 cross-paper same-parent comparisons, none sharing an objective | **combined D5K, 4,886 publications**, raw tables not panel views | established on the corpus, not one arm. Retained as evaluation only; no training resource spent |

## Defects found and fixed — all one pattern

Every one produced a plausible number instead of an error. This is the project's
standing failure mode and it appeared five times in one session.

1. **The loss could not backpropagate.** `field_losses` called `float()` on every field
   mean. The number printed correctly and `backward()` had nothing to propagate. No loss
   curve would ever have shown it.
2. **The first token of every target got zero gradient.** Spans were derived by
   re-tokenizing growing prefixes; Qwen2 BPE merges across the tag boundary, so `>[`
   holds the value's first character. 46 of 76 adversarial values mis-spanned. Tags and
   EOS got no loss at all, so the model would never have learned to stop.
3. **A truthy NaN built a 1,181-paper clique.** `Series.map(dict)` returns `np.nan` on an
   unmatched key and nan is truthy, so every unresolved structure grouped together —
   25.0% of the corpus in one component, split dragged to 0.677 / 0.028 / 0.295.
4. **The reviewer's own verifier passed vacuously.** Three checks reported OK having
   examined nothing — 0 methods, 0 prompts, an empty recomputation called agreement.
   Then `' '.join` over three absent fields returned `'  '`, truthy, so a repaired check
   counted 4,800 scanned prompts while scanning none.
5. **`replay` compared nothing, conditionally, from its first commit.** It substring-matched
   a label (`hit@1`) that no report in this pipeline emits, so its comparison body never
   ran. Blanking all 77 genuine hits still produced OK.

Two of the repairs needed their own negative control to prove they had not bought
cleanliness by going blind.

## Findings that change how a number must be read

- **Rule-baseline validity is depressed by our own bug.** Of 420 rule attempts reported
  as "empty / no applicable transform", **zero** were a genuine absence — every one had an
  applicable transform our applier then rejected. 200 trace to two salt parents whose
  counterion is dropped before an atom-conservation gate kills the product. Those two
  queries score 0/50 on both rule methods for a reason that is ours. **The reported
  validity (0.872 / 0.850) must not be quoted as the rule baseline's chemistry.**
- **M0 emits valid chemistry in the wrong format, and only two distinct molecules.**
  Measured on the frozen backbone: `by_native_status` = ok 21, `unparseable_output` 24,
  `untagged_valid_smiles` 35 — and **all 59 non-ok rows land as contract `invalid`**,
  which is why the native status line has to exist. The 35 untagged-but-valid outputs are
  only **2 distinct molecules**, so the failure is not one string repeated but it is close
  to it: a format problem on top of a diversity problem. `recovered_as_products` is 0,
  asserted — promoting untagged output would hand the frozen control credit the learned
  arms earn by following the format. M0's score therefore measures format compliance as
  well as chemistry, and that count is the quantity separating the two.
  **An asymmetry was found and removed**: the shipped configs had been giving M0
  `tags_anywhere` while the learned arms got `strict_tags`. It would not have changed this
  result — a missing tag fails under both — but it is exactly the bias the execution order
  warns about. Defaults are uniform and a test now refuses any shipped config carrying a
  per-method parse policy at all.
- **E is two-fifths usable, and the compound ceiling must be MEASURED, not multiplied.**
  Map coverage is 77.2%, and against the pinned tokenizer many atoms share a BPE token
  with a neighbour — but the two cannot be combined by multiplication, and an earlier
  version of this file got that wrong. Measured jointly on one sample of 400 pairs:

  | | | |
  |---|---|---|
  | scored with ≥1 positive atom | 297/400 | 74.3% |
  | span maps built and verified | 297/297 | 0 failures |
  | atoms separately addressable | 3,677/8,394 | 43.8% |
  | positive atoms learnable | 252/422 | 59.7% |
  | positives sharing a logit with a **negative** | 170 | 40.3% |
  | **pairs end-to-end usable** | **178/400** | **44.5% ± 4.9** |

  Why multiplying fails: two atoms in one token get one logit, so a positive sharing a
  token with a **negative** is unsatisfiable — the balanced BCE averages disagreeing
  labels — while a positive sharing a token with a **masked** atom is perfectly learnable.
  So coverage × addressability (0.772 × 0.438 = 32.5%) uses the right factors and still
  understates by a third of the usable corpus, and coverage × *colliding* share (0.772 ×
  0.545 ≈ 42%) multiplies by the bad part and lands near the answer by coincidence. Only
  the joint measurement is correct.

  The quotable form: **44.5% of pairs are end-to-end usable, and of the positives that do
  reach the head, 40.3% share a logit with a negative.** The second clause caps per-atom
  precision independently of anything the model learns, which is the cleanest reason the
  core stays independent of E.
- **Salt handling is a cross-cutting weakness**, found independently from two directions:
  71 unresolved salts unscored in E, and 2 of 48 baseline parents dead for the same reason.

## Findings that limit what the first comparison can claim

These come from hand-reading records and from the fanout tables, not from a test failure.

- **Nothing in the extraction's evidence columns distinguishes a similarity-search
  episode from a design pair.** A similarity-search episode — parent and product sharing
  no core, hypothesis being the generic similar-property principle — sits inside
  PROXY_FILTERED with `sar_comparison`, `stated_series_parent` and
  `explicit_design_progression` all clean and not ambiguous. The point is not that the
  population is misnamed: PROXY_FILTERED is named for what it is, mechanically
  proxy-filtered rather than validated. The point is that **a consumer cannot filter these
  out with the fields we ship**, however the population is named. That is a gap in the
  extraction contract, not in the labelling. Measured rather than patched: **11.6% of
  PROXY_FILTERED pairs are below Tanimoto 0.40 and only 40.4% share a Murcko scaffold.**
  Nothing was removed — a scaffold hop is a real design move and this corpus records them.
- **M3-R's fanout is clean and its supervision is not — and the top-5 list understated
  it.** 98.6% of M3-R prompt groups are single-answer, which reads as ideal. Rows per
  distinct target tell the opposite story, and the whole distribution is shifted rather
  than carrying a heavy tail:

  | task | completions/prompt = 1 | rows per target p50 / p90 / p99 / max | targets answering ≥10 rows | top-1% share |
  |---|---|---|---|---|
  | M1 | 55.8% | 1 / 1 / 2 / 9 | 0 | 2.5% |
  | M2 | 52.1% | 1 / 1 / 2 / 4 | 0 | 2.2% |
  | **M3-R** | **98.6%** | **5 / 18 / 42 / 106** | **421 of 1,648** | **7.5%** |
  | M3-M | 52.6% | 1 / 1 / 2 / 4 | 0 | 2.5% |

  **M3-R's median rationale answers 5 rows against 1 for every other task, and 421 of its
  1,648 distinct rationales each answer ten or more — the other three tasks have no target
  answering ten rows at all.** Under row-uniform sampling the planner trains on far fewer
  effective targets than its 3,200 prompt groups suggest.

  **Measured again on the actual 128-episode dev panel, the mechanism reduces to one
  number.** On the same 927 rows: M1, M2 and M3-M each see **900 distinct targets** with a
  maximum of 3 rows on any one and **no target answering ten rows at all**; M3-R sees
  **128** — p90 18, max 76, with **30 rationales carrying 64.3% of its rows**.

  **128 distinct targets for 128 episodes is exactly one rationale per episode.** The plan is
  an **episode-level label, not a pair-level one**, so every pair in an episode shares it.
  That is not a sampling artefact to be corrected; it is what the corpus is, and it means
  M3-R is solving an episode-level problem while its row count is pair-level. The
  98.6%-single-answer fanout measures completions per prompt, which is the wrong axis for
  this question entirely.

  **Both axes measured together, which corrects a claim of mine in the middle of this
  entry.** I wrote that M3-M was "the wrong arm" to run the sampler comparator on, because it
  sits at max 3 rows per target. Measured on the shared panel:

  | arm | completions/plan | max_fanout | distinct targets | rows/target max |
  |---|---|---|---|---|
  | M1 | 4.19 | 64 | 900 | 3 |
  | M2 | 4.19 | 64 | 900 | 3 |
  | M3-M | 4.19 | 64 | 900 | 3 |
  | **M3-R** | **1.00** | **1** | **128** | **76** |

  M1, M2 and M3-M are **identical on both axes**, so M3-M is a **representative** of the
  fanout axis rather than its extreme — which is the stronger reading, because a fanout result
  on M3-M then generalises to M1 and M2 instead of being a property of M3-M. **M3-R is the
  only arm that differs from the other three on either axis, and it is the inverse on both.**
  The comparator therefore runs on M3-M and M3-R, each recording `comparator_axis` so the two
  are not read as one control run twice; skipping M1 and M2 loses nothing rather than being a
  cost trade. (An earlier 3.81 completions/plan for M3-M differs from 4.19 only by the
  128-episode subset.) The two measurements are
  different axes — completions per prompt against rows per completion — so one table
  column cannot show both, and the figure now ships in the fanout table rather than beside
  it. A test asserts the two axes **disagree** on M3-R; if they ever stop disagreeing, one
  of them is redundant and the test fails rather than passing quietly.
- **The extraction engine is a token pattern inside the supervision target.** Claude writes
  epistemic hedges into the hypothesis *field* ("the authors state this as a possibility,
  not an established mechanism") where GPT states the claim. The engine is kept out of
  prompts, but it is present in what the model is trained to produce.
- **AUDITED is 12 rows, all GPT, none Claude**, because W4 sampled GPT-arm readings. Any
  engine comparison on AUDITED would measure which arm humans happened to read.
- **A held-out programme name can appear in a prompt legitimately — and one did, in the
  train partition, excluded only by accident.** Of 20 corpus-wide objective mentions, 18
  are on closure papers; 2 are on a publication that shares no molecule with the
  programme and is correctly outside the closure, describing *other groups'* work on the
  same target. That row sat in `train` and was kept out of training only because a
  population filter happens to mark it `author_interpretation`. Anything training on
  BROAD rather than PROXY_FILTERED would have shipped it. A prompt-text predicate now
  runs separately from the molecular closure — they catch different rows — removing 53
  pair rows. **The package checker was left strict**: 53 rows of 139,360 is not a price
  worth paying for a tolerant grep that stops catching the case it exists for. The
  matched core, overfit records and dev queries are byte-identical.
- **The three-state flag was really four.** `never_ran` had been labelling all 83,598 GPT
  rows — which have no detector column at all — together with the 361 Claude rows where
  the detector exists and did not run. Now measured separately: **absent_detector 83,598 /
  did_not_fire 53,492 / fired 1,909 / never_ran 361.**
- **The nullable-dtype hazard is latent, not live, and one call away.** All 323 loaded
  columns are object/int64/float64 with zero nullable extension dtypes — so `!=` returns
  plain booleans today. A single `convert_dtypes()` would flip every mask in the pipeline
  to the `<NA>`-dropping form. A load-time assertion now refuses a nullable dtype on the
  12 columns a mask is built from.
- **A leak check fired 53 times on real data, and both obvious fixes were wrong.** All 53
  were the product SMILES occurring inside the *given* parent, which discloses nothing —
  but stripping the parent before searching would let a short parent erase a real leak
  from its own product. The check now tests span containment, with a fixture pinning the
  failure mode.

### Why the contrastive zero holds

The recount on the combined corpus is the stronger result, and the way it was checked
matters more than the number.

- Cross-paper same-parent comparisons grew 212 → **326**, and **superadditively**: GPT
  alone 38, Claude-fresh 168, combined 326 — 120 exist only because the arms were merged.
  The scarce ingredient did grow. The zero did not move.
- The structural reason is the literature, not the screen: **only 81 of 6,826 parents
  (1.19%) appear in more than one paper.** Papers explore disjoint series.
- **A filter rejecting 326 of 326 was assumed broken rather than believed.** All 326 died
  on `different_objective`, and a byte-identical free-text match across two papers is
  nearly impossible by construction — which would make the zero definitional rather than
  scientific. Relaxed to content-word Jaccard: **max similarity across the entire corpus
  0.364, median 0.000**, nothing above 0.5, and the 8 above 0.3 then fail `uncertain_scope`
  independently. The exclusion is real.
- The closest pair in D5K argues **for** the gate: two adenosine papers probing the same
  sugar-binding subdomain whose strategies are **complementary, not incompatible**.
  Training on it would teach the model that a correct plan is wrong. The best candidate
  the corpus has is a false negative.
- Sensitivity recorded, not buried: dropping `hold_g_fixed` admits 146 of 326; also
  clearing the scope flags admits 306. The zero does rest on the comparable-target-context
  requirement, and the Jaccard numbers are why that requirement is correct rather than
  merely conservative.

### What the baseline numbers do and do not mean

- **Hit@50 of 10 / 8 / 4 reproduces exactly** — both stored reports came back byte-identical,
  independently recounted from per-query hits, prefixes monotone, 2,400 scheduled = 2,400
  emitted per method with no gaps. Nothing was regenerated.
- **The rule baselines' reported validity is depressed by a defect of ours, and must not be
  quoted as their chemistry.** All 420 attempts reported as "no match" had at least one
  applicable transform; **none** was the vocabulary running out of options. Every one was a
  transform that applied and whose product the atom-conservation gate then rejected. 200 of
  the 420 come from **two of the 48 parents, both salts**, whose counterion the applier
  drops — those two score 0/50 on both rule methods for a reason that is ours. Hit@50 is
  unaffected.
- **RETRACTED: the 26.5% DrugAssist fallback rate was measuring our own regex.** It was
  first reported, by us and in this file, as 100 of 378 accepted rows arriving "from a
  generation that emitted no marker at all", and read as format non-compliance. **The
  marker was there.** The prompt asks for `PRODUCT: <SMILES>` and `ANSWER_MARKER` was
  matched **case-sensitively**; of those 100 rows, **94 carried the product field and
  differed only in case** — `Product:` ×92, `product:` ×2. Only 6 genuinely had none.
  **True format non-compliance among accepted rows is 6 of 378 — 1.6%.**

  It was not only mislabelling. Matched case-insensitively, the same 500 attempts re-parse
  to tier1 356→**489**, tier3 100→**6**, `ok` 378→**398**: twenty valid products were being
  **discarded outright**, because the marker was missed and the fallback then refused them
  for not offering a *sole* candidate — prose around a missed marker offers more than one.
  We were understating the method's validity. **This is the salt bug one layer over: our own
  strictness reported as the method's failure**, published in the same report that warned
  against exactly that for the rule baselines. The tier split is still reported, but never
  again as an instruction-following score.

  Scope was checked before anything changed: every row of both scored streams carries
  `parse_tier: None` and was never marker-parsed, so **10 / 8 / 4 is untouched**. A control
  pins the fix against becoming a universal accept — a generation with no marker still does
  not reach tier 1.

- **The same defect was in our own M0 detector, found by checking it against the
  retraction above.** `<PRODUCT>…</PRODUCT>` and `Product: "…"` both landed in
  `unparseable_output` — pooled straight back into the bucket the untagged status existed to
  separate. On a pool of plausible untrained-model output: no tag at all 21, **named field
  with the wrong spelling 38** (field_marker 24, tag_case_variant 14), genuine junk 21 —
  **38 of 59 apparent `unparseable_output`, 64%, held a valid molecule and named the field.**
  Same direction and similar magnitude as the 94-of-100 above.

  **That 64% measures the bookkeeping, not ChemDFM.** The pool is a construction of
  plausible outputs; the real proportions are unknown until M0 runs on weights, and the
  figure must not be quoted as a property of the backbone. What it does mean is that the
  earlier M0 accounting's `unparseable_output` count is an upper bound of unknown tightness
  until re-measured.

  **The rows are diagnosed, not accepted.** `recoverable_despite_format` is a diagnostic:
  status stays `unparseable_output`, nothing is recovered, no failed row carries a product,
  and it is computed for **every** method so it cannot tilt a comparison. Accepting them
  would hand a frozen control credit for the format the learned arms were trained to
  produce, and would make the untagged-vs-malformed split meaningless.

- **The planner amplifies a composed failure by its products-per-plan factor.** Strict plan
  parsing is right; no-backfill — an invalid plan spending its assigned slots — is right, and
  is what keeps a positional prefix an honest cross-section. Together:

  | | malformed plans | failed slots | ok |
  |---|---|---|---|
  | all plans correctly spelled | 0 | 0 | 200/200 |
  | one plan in five miscased | 4 | **40** | 160/200 |

  **One miscased plan costs ten attempts, not one.** The identical slip in a direct arm costs
  a single attempt. The planner also had **no near-miss diagnostic at all** —
  `recoverable_despite_format` requires a molecule, so it cannot judge a hypothesis — which
  made `n_malformed_plans` read as "the planner produced nothing". It now reports 9 malformed
  plans / 90 failed downstream slots, **5 of which named their fields and account for 50 of
  the 90**, with the amplification factor given as a number rather than left to be inferred
  from two other fields.

- **Our own run-cost setting would have been scored as a model failure — and measuring it
  moved the exposure to a different arm than the one first suspected.** The decoding profile
  capped `max_new_tokens` at **192, cut from the model card's 1024 to save run cost**, and
  the backend computed `hit_token_limit` and **threw it away** — it never reached the
  attempt, the plan or the accounting. On a plan that is the most expensive mistake
  available, because an invalid plan spends its whole product allocation unbackfilled: **two
  truncated plans on a 2 × 10 shape spend twenty slots.**

  The first reading of this — recorded here and now corrected — was that the planner was the
  exposure, on the reasoning that its prompt asks for a hypothesis *and* a strategy, both
  prose. **Measured on the real panels with the pinned tokenizer, it is not:**

  | panel | task | p90 | p99 | max | over 192 |
  |---|---|---|---|---|---|
  | gate (12) | M3-R | 68 | 70 | **71** | **0** |
  | corpus (4,026) | M1 / M3-M | 71 | 142 | 527 | 0.5% |
  | corpus (4,026) | M3-R | 122 | 172 | 200 | 0.4% |
  | **corpus (4,026)** | **M2** | **185** | **247** | **607** | **8.1%** |

  Gold M3-R has a **2.7× margin** on the gate panel, so r17's plan failures would not mostly
  have been our budget. **M2 is the exposure**, because it emits hypothesis + strategy +
  product in one completion and so needs roughly the sum of what the split arms need. **M2 is
  also the joint arm being compared against the M3 chain** — so at a single 192-token budget
  about **one M2 attempt in twelve** would be cut and scored malformed for a reason that has
  nothing to do with the model, **biasing the headline comparison against exactly the arm the
  comparison is about**, and producing a clean-looking table.

  Budgets are now per task at ~3× the gate panel's gold maximum: **M1 192, M3-M 192, M3-R
  256, M2 384** (previously 64 / 64 / 160 / 128 — above the gold maxima, but twelve tokens of
  headroom on M1 is not enough for a model more verbose than its target). The per-method
  number lives in the decoding profile beside its `source` documentation rather than in a
  driver flag, so a scored run records **why** it was 384 rather than that someone typed 384.
  Truncation is carried and reported, and a truncated plan prints `RAISE max_new_tokens AND
  RERUN` — an instruction, not a finding. **A gate that fails on our token budget is a gate
  that tested our budget.**

  The pre-flight is kept anyway — M3-R alone at K=5, reading `plans_truncated` — because gold
  is a floor and not a ceiling for what a model emits. It **aborts** rather than warns: a
  warning a human has to notice is not a gate. Proven on CPU, where a randomly-initialised
  stand-in never emits EOS, so all 24 attempts hit the cap and the block reported
  `slots_spent_by_truncated_plans: 240` with the instruction attached — **that is the
  machinery proven, not a measurement of ChemDFM.**

  **The same defect, mirrored, was then found in the fix.** `M0-HSY` is the frozen control
  but it runs the **M2 task** — hypothesis, strategy and product in one completion. A budget
  keyed on the *method* gave M2 384 and left `M0-HSY` on 192, **truncating the control while
  the arm it is compared against ran with room**. The budget is therefore keyed on the
  **task**, a test asserts every method on a task shares that task's budget, and the recorded
  reason is keyed on the task too, so **a control and its arm hash identically** — matched
  arms must differ by their *prompt*, not by how they were decoded. Three decoding
  fingerprints across eight methods, one per task. Separately, the chain had been passing one
  profile to both stages, so the planner would have run at the generator's 192 — the case
  where the cost is ten slots rather than one.

  **The gate's verdict is a RATE, not a nonzero count.** Corpus maxima (527 for M1/M3-M, 607
  for M2) sit far above their p99s, so even at 384 a handful of long rows truncate on a real
  run. That is expected tail behaviour. Stated as a bare nonzero check, the abort would fire
  on three rows in four thousand and send a finished run back to the GPU for nothing. The
  threshold is **per task, not pooled** — M2's 8.1% against M1's 0.5% would otherwise average
  into a single meaningless figure — and it differs by panel: **above ~1% on a corpus-scale
  run**, and **any truncation at all on the 12-record gate panel**, where gold maxes at 71
  tokens against a 256 cap and so a single truncation is a genuine anomaly rather than a
  tail.

  **Two further defects surfaced inside the repair itself, and one of them meant the repair
  was not connected.** `op_infer` called the decode functions directly rather than through
  `run_method`, so **the per-task budget on `MethodSpec` never reached them** and every arm
  would have decoded at the single 192 — **including M2, the one arm measured as truncating
  8% of gold rows at that budget.** The fix existed, was tested, and was bypassed. And the
  abort I mandated, implemented faithfully as "any unparseable truncation", was **a gate that
  cannot pass**: against gold maxima of 527 and 607 it would have refused every real run at
  the known tail. The verdict is now three-valued — `OK`, `KNOWN_TAIL` (proceed),
  `RAISE_MAX_NEW_TOKENS_AND_RERUN` (abort) — against the per-task threshold above.

  **Whether a truncated-but-parsed completion is harmless was then settled by measurement,
  and the answer differs between the two parsers.** The question: does a parser reject an M2
  completion cut off before its product, or accept it as a partial record and let it enter
  scoring missing the only field the comparison is about?

  | completion | scored parser | gate parser (before fix) |
  |---|---|---|
  | product present | `ok=True`, product returned | product returned, `malformed: []` |
  | **cut before product** | **`ok=False`, `missing_tag:product`, `fields={}`** | **`product: None`, `malformed: []`** |
  | cut mid-product | `ok=False`, `unclosed_tag:product` | `malformed: ['opening tag with no close']` |

  On the **scored** path a product-less M2 cannot reach scoring as a parsed row: it is
  rejected *and* returns an **empty** field dict, so not even the hypothesis and strategy it
  did produce come back and a partial record cannot be assembled downstream. There,
  `truncated_but_parsed` genuinely means the completion survived. **The gate parser accepted
  it** as a clean partial record — no scored number was at risk, since a missing product
  scores as a miss, but the gate's `parse_rate` would have counted a step that dropped the
  comparison's only field as *parsed*.

  The fix is the generalisable part: **the parser is now given the task's expected completion
  fields**, because absence is correct for M1 (which has no hypothesis) and a failure for M2,
  and **nothing in the raw text says which** — the parser could not have judged it without
  being told. A required-but-absent field lands in `malformed`, and `contract_failure_rate`
  is reported **separately from `parse_rate`**, so **"it parsed" cannot stand in for "it
  answered"**.

- **Two strict rules composed into a third failure neither intended.** The twenty recovered
  DrugAssist products were rejected *outright*, not downgraded: the case-sensitive marker
  was missed, and the fallback then refused them because it demands a **sole** candidate —
  and prose around a missed marker offers more than one. Neither rule is wrong alone. This
  is the least obvious part of the mechanism and the reason a per-rule review would not have
  found it.

- **The two "format absent" rates are anti-correlated by architecture, not merely on
  different scales.** Measured rather than assumed: **0 of 100 tier3 rows are bare
  molecules, and 0 of 378 accepted rows emitted a bare molecule at all.** DrugAssist always
  explains itself, so its `untagged_valid_smiles` rate is 0% where a frozen control's is
  high. The earlier caution against tabling the two together stands, and now for a stronger
  reason than detector mismatch.

- **Everything in `RULE_BASELINE_YIELD_FINDINGS.md` before Appendix D — Appendix C included —
  was measured on a sample sharing ZERO of the 48 parents with the scored stream** (different
  sampler, seed and population unit). Those numbers are not the shipped run's accounting, and
  a reader would have taken them for it.
- **The query-id defect is a naming defect only.** `e2e_mol2mol_v7` named queries positionally
  (q0000..q0047), so 0 of 48 re-derive from content and a join against the rules stream on
  `query_id` returns nothing. The populations are provably identical — both manifests carry
  the same 246 pair_rows and the same 48 (parent, paper, episode) triples. A reversible map
  ships; the stored stream keeps its names rather than being rewritten.

### Real-weight gates

Run on A100-B against the pinned ChemDFM-v2.0-14B. **All overfit results below are
memorization of 16 HAND-WRITTEN records; the rerun on the real panel is owed and no
generalization result exists.**

| gate | result | evidence held locally |
|---|---|---|
| r03 four independent adapters | ALL_PASS — each arm 137,625,600 trainable params in 672 tensors; 672/672 intended LoRA tensors changed; **0 of 579 frozen backbone tensors moved; 0 inactive-adapter tensors moved** | yes |
| r04 overfit M1 | PASS — 16/16 greedy exact recovery, loss 2.9004 → 2.24e-05, replay after save+reload identical | yes |
| r05 overfit M3-M | PASS — 16/16 exact recovery, loss 2.5270 → 1.14e-05, replay identical | yes |
| r06 overfit M2 | PASS — **60/60 steps**, 16/16 exact recovery **and well-formed plans**; loss 1.9116 → 6.94e-05; per-field at the end hypothesis 1.2e-04, strategy 8.4e-05, product 2.1e-05, `_structure` 5.5e-05 | yes — collected 2026-12-25; adapter sha256 `6f01649a2733909ba47e7a98`, 550,593,184 bytes |
| Real tokenizer / template | PASS — ChemDFM's own ChatML, `chat_template` sha256 `44d5f08f…`, rendered probe `73051183…`, **byte-identical under transformers 4.46.3 and 5.9.0**; no Alpaca path (a test greps the shipped package); products round-trip across rings, charges, both slash directions, @/@@, both mu codepoints and U+2212 vs ASCII hyphen | yes, 36 tests |
| CPU gate | PASS — 61 tests on the real tokenizer plus a tiny real `Qwen2ForCausalLM`, every docstring stating which; padding invariance, masked prompt labels, the shift, no cross-example packing, base frozen, only the intended adapter updating, adapter switching restoring bit-identical weights, no KV state across queries, and a **fresh-process resume matching the uninterrupted control step for step** (sample IDs identical, loss and grad norm within 1e-6, LR within 1e-12) | yes. **No number from the tiny model is reported as a learning result** |
| r07 M3-R | PASS — 60/60 steps, `well_formed_plan_rate` 1.000; adapter sha256 `f9bd2624b32a107bc43ca737` | yes — collected 2026-12-25 |
| r08 real-weight resume | PASS — `final_greedy_identical` and `greedy_at_reload_identical` both true, **logit deltas exactly 0.0, not within a tolerance** | yes — collected 2026-12-25 |
| r09 one-to-many | PASS, and a **negative result**: grouped and row-uniform give the **same** `mean_reference_recall`, 0.9167 both (top-output share 0.5625 vs 0.59375). On the hand-written panel at this scale **the two samplers are indistinguishable** — the comparison had no power to show a difference even before the step-count mismatch below | yes — collected 2026-12-25 |
| r10 autonomous M3 chain | PASS — 16/16 plans parsed, **0 failed slots**, real products | yes — collected 2026-12-25 |
| ~~r07–r10 "RAN TO COMPLETION, NOT COLLECTED"~~ | superseded 2026-12-25 — all four collected and passing; the rows above replace it | the original wording — **RAN TO COMPLETION, NOT COLLECTED** — recorded that way in `data/covf_v93_runs/GATES.md`, not as passing. The r10 command path was separately verified end-to-end on CPU against two saved tiny adapters (both load by name, R decodes, malformed plans account as failed slots with no resample and no fallback), so r10 is uncollected rather than suspect | no — stranded by the auth expiry |

M2 is the first gate where the structure loss and all three field losses fall together,
which is what distinguishes learning the format from learning the answer.

**Two of the eight logged defects silently broke training and neither would have shown in a
loss curve.** Prefix-counted spans mis-spanned 46 of 76 adversarial values on the real
tokenizer, because Qwen2 BPE merges across the tag boundary (`>[`, `]</`) — so **the first
token of every product, hypothesis and strategy received zero gradient**. And the field loss
scored no tags and no EOS at all, so a trained model would never close a tag or stop; the
`_structure` span fixes it, and that loss going **5.17 → 0.0** in r04 is the evidence it was
needed rather than defensive. Three further defects looked like passes: the resume rebuilt
the optimizer (gradients and sample IDs matched, weights did not), the seed was set after
the adapter was attached, and a whole-model snapshot tried to clone 59 GB to host.

Measured cost, which sets the dev run's shape: **0.673 s per microbatch, ~220
sequence-tokens/s, ~10.8 s per optimizer step at accum 16**, 30.20 GiB peak allocated for
fwd+bwd+AdamW at microbatch 1, 35.5 GiB with all four adapters resident.

### The held-out closure check is a clean zero, and it carries a positive control

294 distinct molecules (48 parents + 246 reference products) intersected against all six
closure arms — FGFR4 258 / 99 / 160, ZAP70 185 / 34 / 51 — **zero overlap on every arm, at
molecule AND Murcko-scaffold level**, compared byte for byte in `mol_key` spelling with no
re-canonicalisation.

**The control is the part that makes the zero worth anything.** A broken join also returns
zero and reads as a legitimate empty result — and the first pass nearly shipped one: it
read products under `product_smiles` / `mol_b` / `smiles_b`, found **0 products**, and that
looked entirely reasonable. The actual key is `product_key`. The evidence therefore ships a
spike test (inject one real closure molecule → exactly 1 hit, and that molecule is genuinely
absent from ours) and a cross-check that the two key spellings agree before anything is
intersected.

### The closure zero had real power to fail, and here is how much

A zero is only evidence if the check could have come out otherwise. If every publication
containing a closure molecule were itself excluded, the molecule-level zero would follow
from the paper-level zero by construction and the check would be circular. It is not:

| programme | unexcluded papers holding closure molecules | closure molecules in them | pair rows touching the closure |
|---|---|---|---|
| FGFR4_PILOT | 3 | 23 of 258 | 22 of 44 |
| ZAP70_MOL1 | 6 | **132 of 185** | 144 of 181 |

**71% of ZAP70's closure chemistry lives in publications the closure does not name**, so a
paper-level all-clear covers only 29% of it and the intersection was testing a genuinely
open surface.

**An unplanned cross-check reconciles exactly**: 22 + 144 = **166**, which is precisely the
"166 of 456 rows removed by closure `pair_uid` in a publication the closure does not name"
derived earlier from the exclusion set. Two independent routes — one from the exclusions, one
from the papers — to the same figure, neither designed as a check on the other.

**Scoped, because this was first written as stronger than it is**: both routes consume the
same `SPLITS.json` snapshot. It is strong evidence that the two *derivations* agree and
weaker evidence about the underlying corpus — if that snapshot were wrong, both routes would
be wrong together.

### Correction: the evaluator tree is no longer byte-identical to the frozen commit

I previously recorded that `git diff bfdbd1ad..HEAD -- src/covalentformer_eval/` was empty
and that HEAD **is** the evaluator of record. That is no longer true, and one of the
changes is mine. Eight files now differ: `MANIFEST.md`, six under `baselines/`
(`READINESS.json`, `READINESS.md`, `RULE_BASELINE_YIELD_FINDINGS.md`, `package_runs.py`,
`readiness.py`, `writers.py`) and `splits/groups.py` — the last being my own NaN-clique
guard.

The claim that actually underwrites the replay is narrower and verified:
**the scoring path is byte-identical to `bfdbd1ad`.**

    git diff --stat bfdbd1ad..HEAD -- src/covalentformer_eval/cli.py \
        src/covalentformer_eval/io src/covalentformer_eval/report \
        src/covalentformer_eval/scoring src/covalentformer_eval/generation
    (empty)

Neither changed directory sits on the path from a stored `predictions.jsonl` to a score.
This is **not** the same statement as "the checkout was clean", and it must not be written
as one.

### A duplicate implementation agreed on the hard part and differed on the budget

Two M3 chain implementations both got the difficult thing right — the decoded plan enters
the generator, the gold never does, a malformed plan is a failed slot. **They disagreed on
the budget.** One drew a single greedy plan per record; the scored profile draws `n_plans`
and allocates K slots round-robin. **A scored run through the first would have reported a
1 × 10 stream as a 5 × 10 result, with nothing in the artifact saying so.** `op_infer --tasks
M3` now calls one chain and raises unless `n_plans × n_products == budget_k`.

The test that was supposed to guard this **grepped `op_infer`'s own source for the string
`"failed_slot"`** — it could pass on any file containing that text and fail on any correct
implementation that spelled it differently. It now drives the chain with a scripted backend
and asserts plan 0's three slots are spent **with no generation call at all**, that no
product is recovered from a failed slot, and that the plan entering the generator is the
decoded one.

This is the fourth entry under the same heading in the failure ledger, and the common thread
is stated there: **every one was caught by comparing against an independently computed
expectation** — offsets against prefix counting, supervised-token count against span tiling,
resume against an uninterrupted control, slot map against the declared budget. **None was
caught by inspecting the output on its own.**

### Archive C, verified independently, and the leakage skip finally closed

**`CovalentFormer_baseline_runs_v3.zip` = `0f086cd7417281c922f19f2d2c84008df16726d7b017dc1b9149930e41850654`, 1,200,486 bytes.** Hash and size both re-read from the
downloaded file and both match what was handed over. Extracted into a fresh empty
directory, `verify_package.py` reports **9 OK, 0 FAIL, 1 SKIPPED**, including `replay`
recomputing **12 Hit@k values in agreement** with the shipped reports and `methods` finding
4 methods with one checkpoint each and the shared vocabulary declared. The one remaining
skip is `slots`: the streams carry no `attempts_scheduled` field to reconcile against.

**`leakage` is no longer among the skips, for the first time.** It had skipped on every real
package while reading 9,600 rows and finding no prompt — which is a property of
`predictions.jsonl`, whose contract deliberately keeps prompts **off** scored rows, and not
of the archive. An arm that ships a raw log does carry its prompts: **2,400 DrugAssist
prompts scanned, no held-out programme identifier.**

That is deliberately the **weaker** half and the verdict says so in words: a raw log records
what was *sent* and has no reference field, so the **product-bytes** half of the check cannot
run there and is reported as not run rather than folded into a pass. Three tests, including
the planted control — a held-out programme name inserted into a raw-log prompt — and the
control that absence of a `prompt` field counts zero rather than reading as "scanned and
clean".

### A caveat in a return value is not a caveat

`report.json`, as the evaluator writes it, has **exactly two keys: `tables` and `title`.**
Everything the scorer attached — the no-backfill evidence, the source stamp, the truncation
verdict, and **the format-compliance caveat** — was attached to the dict the scoring function
**returned**, never to a file. **Its own tests read that same dict, so they passed.** A
reviewer opening the directory would have found none of it.

The format-compliance caveat is the costly one: it is **the sentence standing between "the
frozen control scored near zero" and "the frozen backbone cannot do the task"**, and it
reached no reviewer. It was found only because someone went to assert that a new abort
reached the report and discovered there was nothing to assert against. Where the test asked
*is it reported*, it should have asked *is it on disk*.

**Swept the rest of the codebase for the same shape**, since any component attaching
statements to a returned dict has this bug and its tests pass too. Five other caveat
producers; **all five write to disk** — `standing_caveats` in `PANEL_MANIFEST.json`,
`_caveat` in `FANOUT.json`, `shared_structure_caveat` in `QUARANTINE.json`, and table-level
caveats carried into `report.json`'s `tables` in **3 of 3 tables across all four shipped
baseline reports**. The lost caveats were run-level only. *(A first pass of this sweep
reported 0 of 0 because it called `.values()` on `tables`, which is a list, not a dict — the
sweep needed its own check before its answer meant anything.)*

The repair is a `generation_caveats.json` sidecar with a `READ_ME_FIRST` pointing at the
numbers it qualifies, kept **out** of `report.json` because that file is compared
byte-for-byte between packages elsewhere, with a test asserting it still has exactly its two
keys so the fix cannot drift into breaking that.

**`verify_package.py` now carries a `caveats` check** that never asks whether a caveat was
produced, only whether a reader opening the directory would find one.

**Its first version could not catch the defect it was written for, and the scorer whose output
it judged is the one who proved that** — by running it against their own directory with the
sidecar **deleted** and getting `OK` both ways. The reason is the same fact the sweep above
established: **the loss was run-level only.** Table caveats were never at risk, so counting
them measured the half that was fine. The keys that actually went missing —
`format_compliance_caveats`, `no_backfill_evidence`, `by_native_status`,
`source_stamp_statement`, `single_stream`, `k_values` — live nowhere near a table.

The check now treats a directory holding a **prediction stream beside a report** as a scored
run, and requires that run to carry its run-level statements **on disk in that directory**. A
caveats sidecar and a run manifest both qualify: the requirement is that the statement reach
a reader, not that a particular filename exist. On archive C all three scored runs satisfy it
from their manifests, and the check names which key in which file for each.

**Three rounds on one check, and the third found two more causes — both in the detector
rather than the requirement.** The same negative control, run against the *fixed* check, still
passed on a directory with every run-level caveat deleted:

1. **The scored-run detector never fired on that layout.** It matched the exact filename
   `predictions.jsonl`, while the packaging view of a stream is legitimately
   `<run_id>.predictions.jsonl`. The directory reported **0 scored runs** and the entire
   run-level requirement was skipped — **while printing a cheerful "all 0 scored run(s) carry
   run-level statements too"**. A bare `endswith` fixes that and introduces the opposite false
   positive, since `mock_predictions.jsonl` in a dry-run directory then counts as a scored
   run; the separator must be a **dot**. Both directions are now tests.
2. **`k_values` was on the accepted list, and every evaluator report already writes it**
   inside a table's own `notes`. Under any-of semantics **the requirement was satisfied by the
   very file whose insufficiency prompted the check** — permanently, for any scored run with a
   report. Measured: `k_values` appears in **4 of 4** shipped `report.json` files and none of
   the other candidates appears in any. It is removed, along with `is_smoke`, `real_inputs`
   and `single_stream` as generic enough to collide the same way, and **`report.json` is now
   excluded from the search by construction** — it cannot be both the problem and the proof.

**And the diagnosis of why my own mutation test had passed is the sharpest part:** it stripped
keys **recursively from the manifest**, so `k_values` went with them. It never tested the case
where **the report survives intact and only the run-level artifact is gone**, which is exactly
the defect's shape. **A recursive strip of everything is a strictly weaker control than
deleting the one artifact under test.** Re-run with only `by_native_status` removed from one
manifest and nothing else: `FAIL … scored runs with no run-level statement on disk: 1`, naming
the run.

**Fourth round: the check now does what it claims, proven on five cases built by the scorer
whose output it judges rather than by the author of the check.** Reproduced independently:

| case | what differs | result |
|---|---|---|
| `good` | sidecar present, shipped shape | **OK**, 1 scored run |
| `defect` | sidecar **deleted**, report untouched | **FAIL**, names the run |
| `empty_sidecar` | sidecar exists, carries none of the required keys | **FAIL** |
| `only_in_report` | a real run-level key, only inside `report.json` | **FAIL** |
| `mock_stream` | `mock_predictions.jsonl`, a dry run | **OK**, 0 scored runs |

`defect` is the case **four successive versions reported OK on**. `empty_sidecar` closes the
remaining hole — a file that exists but carries nothing no longer stands in for a complete
one. The directory is preserved at `packaging/fixtures/caveats_repro/` and pinned as five
parametrised tests, because it was handed over in a scratchpad a cleanup can clear.

**One requirement in it is worth protecting explicitly**: `mock_stream` must report OK **with
the scored-run count visible**. A silent OK on a dry run is indistinguishable from a detector
that missed the run — which is exactly how the exact-filename defect hid for a round. The
test asserts the string `all 0 scored run(s)` is in the output, not merely that the status is
OK.

**Two of my own mutation attempts produced false passes before one produced a failure**, and
both were my fault rather than the check's: a top-level `dict.pop` could not remove
`by_native_status`, which real manifests nest under `generation_record/streams[0]`, so the
statement was still on disk and the check was right to pass. Only a recursive strip produced
`FAIL … scored runs with no run-level statement on disk: 1`, naming the run. **A mutation
test that does not actually mutate is a positive control wearing a negative control's
clothes**, and it fails in the direction that flatters the check. The nested case is now its
own test.

### Two independent implementations agreed on every count and disagreed on the decision

The two owners' truncation blocks were cross-checked on one CPU decode of a 2 × 3 chain,
both computed over the same attempts. **Every quantity agreed** — `plans_truncated` 1,
`plans_truncated_and_unparseable` 1, `slots_spent_by_truncated_plans` 3,
`products_truncated` 0. Neither was counting a different thing, which was the question.

**The comparison still found two defects, and the counts being right is why they were
invisible from inside either file. The rule over the counts was wrong.**

1. **The denominator was the scheduled budget.** A slot whose owning plan failed to parse
   spends its place in the budget but **makes no generation call**, so it cannot have been
   truncated, and counting it dilutes the rate. On a 5 × 10 with one plan in five malformed,
   40 of 200 scheduled slots never generate: **2 truncations read as 1.0% over 200 — inside
   the threshold — against 1.2% over 160 — outside it.** The denominator alone flips the
   verdict, at exactly the threshold. Truncation rates now count only attempts that called
   the backend, with the scheduled count reported beside them; **scoring** rates still use
   the scheduled budget, because "did this method answer" is a different question and takes
   a different denominator.
2. **A single rate rule passes when it should not on a small panel.** At 10 plans per record
   a real truncation on the 12-record gate panel is 1/120 = 0.83%, which a 1% rule returns
   as `KNOWN_TAIL` and proceeds — **the unpassable gate's mirror image, a gate that passes
   when it should not.** Both implementations now apply zero tolerance at or below 16
   queries and the rate above, and print which regime was applied.

The blocks now carry a top-level `abort` boolean and a test asserts `mine['abort'] is
theirs['abort']` across all three regimes, so the two agree on the **decision** and not only
the counts — **equal counts under different rules is precisely the state they were both in
an hour earlier.**

Also fixed there: a run where *every* plan failed reported a clean zero truncations. Zero of
zero generations is **`NOT EXAMINABLE`**, not a pass — the same rule as the prompt scan —
with the control that a genuine 0 of 160 still reads `OK`.

**Then the cross-check test itself was found to be one arm away from raising.** It reads
`theirs['plans']['verdict']`, and a **direct** arm emits no `plans` key at all — present for
M3, absent for M1 and M2. It passes today only because it runs M3, and **would have raised
`KeyError` the moment M2 joined it**, which is the arm most likely to be added, being the one
that truncates 8% of gold rows at 192. Drift arriving through a key that was never there
rather than one that changed.

**The omission was the larger half.** A missing key reads as "no plan truncations" when the
truth is "no planning stage", and `.get('plans', {}).get('abort')` returns a clean-looking
`False` **by luck rather than by statement**. Three states, now distinct and asserted not to
collapse into each other:

**And the mirror of it was in the other block**: on a direct arm it reported
`plans_truncated: 0, plan_truncation_rate: 0.0` — **a measured zero for a stage that does not
exist.** One side said nothing where there was nothing to say; the other said zero. Both read
as "no plan truncations" when the truth is "this method has no planning stage".
`plan_truncation_rate` is now `None` rather than `0.0` when not applicable, and the
cross-check runs **M1 and M2** alongside the chain, including the assertion that would have
failed: `assert 'plans' in theirs`.

**The three states are distinguished by a PAIR of fields on different axes, not by one
enum** — a point that corrects an earlier version of this table, and was nearly filed as a
defect before the code turned out to be right:

| | `plans_state` — does a planning stage exist? | `verdict` — were its products examinable? |
|---|---|---|
| direct arm | `not_applicable` | — |
| chain whose plans all died | `measured` (plans really were drawn) | `not_examinable` — **absence of evidence, not a pass** |
| clean chain | `measured` | a genuine zero — a pass |

The dead chain and the clean chain **share** `plans_state: measured`, because plans genuinely
were drawn in both. Collapsing the three onto one field would have forced two axes into one
value — the exact collapse the states exist to prevent.

That is the same zero-versus-not-examinable confusion fixed one level down, arriving one
level up — now at **four** levels: the prompt scan, the truncation counter, the cross-check
that compares them, and the verdict string itself. The fourth: a run with **no attempts at
all** rendered

> `OK: 0/0 (0.0%) truncated and unparseable, within the 1% threshold for the corpus-scale rule.`

**word for word indistinguishable from a genuine 0 of 160.** The guard for "every slot failed
upstream" lived in the reporting block, so a run with nothing in it walked past; it is now
inside the verdict function, **the choke point every caller goes through**. Three details
there are the generalisable part:

- **`observed_rate` and `threshold` are `None`, not `0.0` and `0.01`.** A rate of zero shown
  against a threshold **invites the reader to conclude it passed** — the number and its
  standard together make a sentence that was never measured.
- **`abort` stays `False`.** Nothing to examine is not an abort, it is *unknown*; conflating
  the two turns the gate into one nothing can pass, which is this morning's mistake.
- Paired with the control that a genuine 0 of 160 **still reads `OK` with a real rate**.

  Two more instances fell out of writing that up, including one **in the table whose own
  subject was numbers that mislead** — a `threshold: None` asserted for a case where it is
  genuinely `0.01`, because plans *were* rated there. So the rotation-bucket `0`, the direct
  arm's plan rate, the unexaminable product rate and the undrawn-plans rate are **one defect
  in four places**, and fixing it per-axis is exactly why it recurred. One rule, stated once
  and asserted on both axes in the same test:

  > **A rate whose denominator is zero is `None`, never `0.0`.**

  **The rule has a boundary, and finding it was the first time today that applying a shared
  finding produced a WRONG change.** Sweeping the inference modules with it, one site was
  changed from counting every supplied plan to counting only those with text — reasoning
  exactly as about never-generated slots — and a test named
  `keeps_every_plan_in_the_denominator` failed. **The test was right.**

  **An empty plan handed to the generator is a real trial with a real outcome**: the
  generator was given nothing, which is a genuine non-disclosure. A never-generated slot had
  no trial at all. Dropping the empty plans would have **overstated** the leak rate by
  discarding exactly the cases that honestly did not leak — and an overstated leak rate on
  that diagnostic argues for discarding a result that may be sound. So:

  > The rule is about zero **trials**, not zero **examinable content**. A bucket counting
  > attempts that genuinely happened and produced nothing has a zero that **is** a
  > measurement, and converting it to `None` erases real evidence.

  "The rate is honest" and "the diagnostic was not exercised" are two different true
  statements, and the all-empty set keeps **both**: its `0.0` and its vacuous flag.

  **This package's own site is on the zero-trials side**, checked rather than assumed: `n` in
  a shipped `hit_direct` row is the number of queries, so `n == 0` means none were asked, and
  excluding the row is correct. The control that the exclusion keys on the denominator rather
  than on the rate being zero is what keeps it there.

  **Auditing against the corrected rule found two more, one of them the overfit gate's own
  verdict** — and the mechanism there is a distinct idiom worth naming: **`max(1, len(gens))`
  fabricates a denominator**, so a rate is always computable and never absent.

  | site | before | after |
  |---|---|---|
  | `product_recovery([])` | `exact_recovery: 0.0` | `None` + `vacuous: true` |
  | `plan_quality([])` | `hypothesis_rate: 0.0` | `None` + `vacuous: true` |

  **`exact_recovery` is the overfit gate's threshold metric.** A run that generated nothing
  returned `0.0`, so the gate read *"the model recovered nothing"* instead of *"nothing was
  generated"* — **a FAIL for the wrong reason, sending whoever reads it to debug the model
  rather than the empty run.** The gate now has a third state and prints `NOT EXAMINABLE …
  look at the run, not at the model`. Asserted in both directions with the boundary as the
  discriminator: zero trials → `None`; two generations that both failed → an honest `0.0`;
  one truncated M2 attempt → a trial that keeps its zero.

  **The durable part is the boundary, not the rule.** *Did a trial happen* is **not visible in
  the zero** — no amount of looking at `0.0` says whether it came from a measurement or from
  nothing, so it can only be decided at the site that knows whether something was attempted.
  That is why a test with the decision in its name catches what a negative control cannot.
  And the repair is never "apply the rule again": it is **state it once where every caller
  passes through**, which is what moving the guard into the verdict function did.

  **And what caught the wrong change was not a negative control** — it was a test written
  earlier with **the decision in its name**. Negative controls found nearly everything else
  today; this one needed a test that recorded *why* a choice had been made, which is a
  different instrument and the only one that can object to a change that looks like an
  improvement.

  **Applying that rule to this package's own verifier found the consuming side of it.**
  `hit_direct` is a rate and `n` its denominator, so a shipped row with `n == 0` yields
  `rate * 0 == 0` for *any* rate — and `replay` would have recorded 0 hits, then found that
  it "agreed" with a recomputed 0. **Vacuous agreement presented as a verified figure**, in
  the check whose first version already shipped exactly that failure once. Such rows are now
  excluded and named as not comparable, with the control that the exclusion keys on the
  **denominator** and not on the rate being zero, so an impossible row — a nonzero rate with
  no queries — does not slip through either. Archive C is unaffected: 12 values still
  recomputed and agreeing, none resting on `n = 0`.

**What this says about the practice, in the implementer's words:** the rate rule had been
written, documented, and tested in both directions, all of it consistent and self-contained,
and **two of its three parameters were wrong**. The cross-check worked *because it compared
against an implementation that had made different choices, not against an expectation derived
by the same person* — which is the one thing a test suite structurally cannot do for itself.

**One limit on that claim, which the next finding imposes and which matters more than the
finding.** Of the two defects, the cross-check found the **rule** difference. It did **not**
find the denominator: **both implementations divided by the scheduled budget**, independently,
and each author found it on their own within the same hour. A cross-check compares two
implementations, so **it is blind to a wrong choice they share** — and this one was easy to
share, because the scheduled budget is the denominator *scoring* uses, and scoring asks "did
this method answer", where every slot counts. Truncation asks a different question.

**Nothing about either number announces which question it belongs to.** So the honest reading
is narrower than "the cross-check caught it": two reviewers agreeing is not evidence about a
check, and **two implementations agreeing is not evidence about a number** — convergent error
is the common case when one choice is more obvious than the other, and here the obvious one
was wrong.

**The cross-check proves the two agree, not that either is right. They agreed on the wrong
denominator for hours.** This is the same caution as the project's standing rule that
**agreement between Claude extractors is not evidence about human extractors** — a rule
written for the external extraction stages and applying unchanged here. What settled the
denominator was **reasoning about which question the number answers**, not the comparison.
The comparison's real value was narrower and still worth the cost: it forced two owners to
produce the same number from different code, which is what exposed the differing *rules*. It
is **a detector of divergence, not a proof of either side** — and it works only because the
duplicate was written by someone reasoning independently. **A copy of one owner's code in the
other's file would have reproduced the denominator along with everything else.**

**And the second half of the planted-failure rule, which this session had not stated:**
a genuine 0 of 160 must still read `OK`. The dead-run fix was paired with that control
deliberately, because the morning's abort-on-any-truncation was a gate nothing could pass.
**Asserting that a fix can still pass is as necessary as asserting that it can fail.**

### The path that runs differed from the path that was tested, five times

Two of today's defects are the same one in different files, found the same afternoon: a
scorer's caveats attached to a **returned dict** while the shipped `report.json` has two
keys, and a per-task token budget resolved in `run_method` while the path that runs calls
the decoders **directly**. In both cases the test read **the object the code produced
rather than the artifact a reader opens**, and in both cases it passed.

The structural guard added against the second — asserting that the call site reaches the
resolver — was itself only a test of the fix's *existence*, so a behavioural half was added
that **runs the thing and reads the JSON file**, asserting the planner's resolved 256 is on
disk while the frozen profile still says 192. **And then it was mutation-tested**: the
bypass was reintroduced, `assert 192 == 256` confirmed to fail, and the fix restored —
because a guard against "the fix is not reached" is worthless until it has been seen to fail
when the fix is not reached. That is the planted-failure rule below, arrived at independently
from the other direction.

### An absent comparison impersonating a shipped finding

`prefix_stability` is a **claimed proof** in this package, and `stable: False` is a finding
shipped on purpose: the M3 chain is not prefix-stable across a change of `n_plans`. **Two
empty streams also returned `False`** — conservative, and right not to claim stability, but
it collapsed into **the same value as the real finding**. The mirror of the gate metric one
desk over: that one fabricated a failure *of the model*, this one could fabricate a *finding
about the architecture*.

Now `stable: None` with `comparable: False` and a verdict stating this is the absence of a
comparison rather than evidence of instability. It fires when **either side is short of `k`**,
not only when empty — *ten rows against one is as uncomparable as ten against none*, which is
the case a fix handling only the empty set would have missed.

### What the six instances do and do not show

**All six were in code written the same day**, under pressure, by two people handing each
other a sharpened version of one idea. A suite catches regressions in **settled** code and
none of this was settled, so "none was found by a passing test suite" is true and the
inference from it must stay narrow: **the cross-check found defects in new code faster than
either owner could alone.** That is a claim about velocity and independence. The stronger
version argues for writing fewer tests, which is wrong.

**The sharper characterisation is that every one of the six was a presentation defect —
arithmetically correct, semantically wrong. Not one was a calculation error.** A `0.0` that
should have been `None`, a `False` that should have been "not comparable", a count labelled as
a statement. Tests check calculations well and presentation badly, which is why they were
quiet, and why **every fix was a sentence in the artifact rather than a changed number**.

**A seventh landed before the ink dried, and its shape is the one to watch.** The overfit
gate's `PASS` field had the same collapse: a run that generated nothing reported `PASS:
False`, the same value as a model that genuinely missed the threshold — **added one commit
after the field recording that very distinction.** The metric was fixed and **the verdict
computed from it was not.**

| | `PASS` | `GATE_not_examinable` |
|---|---|---|
| gate passed | `True` | `False` |
| model missed threshold | `False` | `False` |
| nothing generated | `None` | `True` |

**Two things follow, and they are why this section exists rather than a list of fixes.**

The characterisation **predicts where the next one lands**: wherever a value is computed
correctly and then **named** — a key, a verdict string, a flag, a column header. Never in the
arithmetic. And fixing an input does not fix what is derived from it, so the repair has to
reach every value *downstream* of the one that was wrong.

And it explains the asymmetry in how all seven surfaced. **A calculation defect is visible to
whoever wrote it. A presentation defect is only visible to someone reading the output without
knowing what it was supposed to mean** — which is exactly what the other owner was, and what
**neither author can be about their own artifact**. That is the mechanism behind every rule
below: the planted failure, the decision-named test and the cross-check are all ways of
manufacturing a reader who does not already know the answer.

### The rule this session actually earned

Two reviewers agreed that a check was too narrow, and widening it deleted the only check
that had found a real defect. **Agreement between reviewers is not evidence about a check.
Only a planted failure is** — plant the defect the check exists to catch and confirm it still
fails, and do that *before* agreeing, not after. Every repair here needed its own negative
control, and the fix and the proof that the fix can fail are two different pieces of work.

## Open blockers

| # | Blocker | Owner of the decision |
|---|---|---|
| 1 | **Shipped extractor tool and repo source are two different programs.** The censoring-prefix set gained `≫ ≪ >> <<` in an uncommitted working-tree change; all 25 shipped copies carry the old set. Rebuilding alters the program 15 completed answers were produced under; reverting discards a correct improvement. `data/v9_3_1_external/candidate_bundle` is **not shippable** until reconciled. | **user** — it is an extraction-contract change |
| 2 | Splits are not frozen (`is_frozen: false`); the rule vocabulary is provisional (9,268 transforms). No rule-baseline number may be reported as a scored benchmark result. | — |
| 3 | 27 of 28 `test_v9_3_1_*` failures are **unconfirmed** as stale. One was confirmed a real defect (blocker 1); the rest have not been individually checked and are not claimed stale. | — |
| 4 | `experiments/covalentformer/stage1/score_test_k.py:175` has the same truthy-NaN shape as the fixed group builder. Not touched this sprint. | — |
| 5 | A100-B is single-tenant. Frozen-ChemDFM M0 and the Qwen3 smoke are queued behind the training gates. | — |

## Hardware use

- **A100-A** (`ai-gpu-a100`, us-central1-a): cofolding only, untouched by this work. 2,544
  distinct complexes built, ~644 feasible jobs remaining, ~268 s/job.
- **A100-B** (`ai-gpu-a100-b`, us-central1-b): all model development, one heavy job at a
  time. Peak 30.2 GiB for fwd+bwd+AdamW at microbatch 1 with activation checkpointing;
  35.5 GiB with four adapters resident; 10.3 s/optimizer step at accum 16. Root disk is
  93% full — everything writes under `/mnt/bescratch`.
- **V100** (`ai-gpu`, us-central1-c): DrugAssist and compatible baselines. No BF16.

## Next commands

```bash
bin/covf test                                      # CPU suite, no GPU, no corpus
bin/covf prepare configs/covf_dev_smoke.json       # panels + manifest
bin/covf overfit configs/covf_dev_smoke.json       # real-weight gate (A100-B)
bin/covf train   configs/covf_dev_smoke.json
bin/covf infer   configs/covf_dev_smoke.json
bin/covf score   configs/covf_dev_smoke.json RUN/predictions.jsonl
bin/covf package /tmp/covf_pkg                     # stage + clean-extraction test
bin/covf verify  CODE_DIR EVIDENCE_DIR /tmp/v.json # offline reviewer check
```

## On the source stamp, in plain words

Where a run record reads `source: fixture` for a development smoke: the inputs to that
run are **real held-out queries from the development panel**. The `fixture` stamp
reflects the **attempt budget**, not the data — the evaluator admits `real` only at the
production profile of exactly 50 attempts with 1/10/50 prefixes. Nothing in those runs is
synthetic. The evaluator was not modified to accommodate this.

## A syntax check cannot see the debris an edit leaves, and the migration is all edit

The training owner repointed a launcher by text substitution and left **orphaned Python from
the previous preflight** behind a stray `PYEOF'` — a heredoc terminator with a quote glued on. The
quote opened a shell string that swallowed the debris, so the file was **syntactically valid shell
describing something that would have failed at run time**, and the second preflight asserted
`len(qs) == 16` against the superseded panel.

**`bash -n` passed before the fix and after it**, and they had reported "launcher parses" to me
twice as if it settled the question. Their statement of the gap: *a syntax check answers "is this
parseable"; I was reading it as "did my edit do what I meant" — and those differ exactly when an
edit leaves debris, which is the case a syntax check is least able to see.* Replaced by extracting
the preflight and running it: `46 prompts rendered, no identifier leak, paper_id absent entirely`.

**This lands on the SARsmith migration, which is nothing but text substitution across 481 tracked
files and 2,950 lines.** A parse check over the result would pass over exactly this class of damage.
So the gates are execution-based, as the order already specified — identical rendered prompts,
identical sampler sequence, score replay, prediction accounting — and **no parse check is admitted
as an equality gate.** Recorded before the migration rather than after it, because the lesson arrived
in time to be free.

**Two substitution hazards measured, one of which no warning covered.** `covalentformer` appears
3,047 times against bare `covalent`'s 21,547, so the replacement anchors on the compound and never
on the scientific term — the handoff warned about that one. It did not warn about **`covft`, which
occurs 548 times as a DIFFERENT token** (`n_covft`, `in_covft`, `n_covft_acr`, `samples_covft.csv`,
`m1a_v2_vs_covft`); a substring rewrite of `covf` renames those to `sarst…`, **corrupting stored
result column names rather than failing a test.** That is the failure direction the gates above
cannot catch either, because the renamed columns would be renamed consistently on both sides of a
before/after comparison. It is pinned as a literal exclusion, not left to the gates.

**And a stale comment that flatters the cost is worse than none** — their launcher header still
documented 1,600 attempts and ~1.5 h four lines above the loop that no longer matched it.

## Any check whose scope moves with the thing it is checking

The training owner's generalisation, broader than the one I offered and replacing it. I had called
the `covft` hazard "the check runs and agrees with itself". They extended it past the defaulted
return: **`bash -n` on a file whose syntax the edit preserved, a cost comment that travels with the
script it misdescribes, a before/after comparison where both sides were rewritten.** None of those
return a default; **all of them return agreement with a question that has drifted.** That is a
different family from the four costumes of the defaulted return, and it needs a different remedy:
the defaulted return is fixed by refusing to answer, this one by fixing the scope independently of
the artifact.

And their correction on themselves, in the same message where they had argued a parse check is not
evidence: they printed `NOT moved: untracked` as a framing line and **the same command disproved it
two lines down** — the directories are tracked, 24 and 52 files. Their statement: *a claim typed
beside the measurement that refutes it is still a claim made without measuring.*

## I endorsed a third state without asking what it did to the failures it reclassified

The baseline owner introduced a disclosed-gap state because *a check that can never go green trains
a reviewer to ignore it* — the same reasoning that produced the asset whitelist that became the
substitution hole, applied in the opposite direction. I called it the right fix for the right
reason and said so in writing.

**It silently converted the inference owner's deliberate FAIL into a pass under a calmer name.**
Their `PREDATES` fix had removed an exemption; the third state handed it straight back, to any
stream that merely omitted the field. They found this themselves and allow-listed gaps per stream
with the measured reason, so nothing inherits an exemption.

**My error is not that I approved it — it is what I checked before approving.** I weighed the
*reason* for the new state and never asked what it did to the verdicts that already existed. A
reclassification is a change to every past verdict of that class, and the only question that
reaches it is "which failures become passes under this". That question was available to me and I
did not ask it, in a week spent asking everyone else for the negative branch.

This belongs with *a structural fix relocates the hole more often than it removes it*, which I wrote
about someone else's change earlier the same day.

## The sweep applied to my own verifier: a skip cannot tell you the input was required

The baseline owner queued *"which failures become passes under this"* over every existing `gap`,
`skip`, `n/a` and `unsupported` in their subsystem. I ran it over mine. Fourteen `rep.skip` sites,
and the answer is not about any one of them:

```
L162 hashes      if not os.path.exists(man)      -> no hash manifest in the archive
L221 imports     if not os.path.isdir(src)       -> no src/ tree in the code archive
L244 imports     if not wanted                   -> nothing to import
L843 caveats     if not reports                  -> no reports in the evidence archive
```

Each of these says **"this check could not run"** when the honest verdict may be **"this archive is
missing something it is required to carry."** A review package with no hash manifest cannot have its
integrity checked at all, which is the opposite of a neutral result — and my verifier reports it in
the same voice it uses for an optional input that happens to be absent.

**So the defect is not in any single skip; it is that the skip vocabulary has no way to say
"required".** `SKIPPED` currently covers both "you did not give me `--evidence`, which is your
choice" and "the archive omits a file the contract mandates". A reviewer reading either sees the
same word. That is the defaulted return one level up: not a false answer, but **two different
findings wearing one label**, which is the shape the baseline owner's third state had and the shape
their `NOT UNIFORM` verdict had an hour later.

**Not patched here, deliberately.** Deciding which inputs are contractually required is a contract
question, and inventing the answer inside the verifier would be the same error as a gate asserting a
comparison its tests never made. Recorded as the next change to this file, ahead of any new check.

## A total cannot stand in for a distribution, demonstrated rather than argued

I told the baseline owner not to infer DrugAssist's coverage from 2,400 attempts over 48 queries at
k=50, on the grounds that a right total can sit over a wrong distribution. **They proved it instead
of accepting it:** two planted streams, **40 rows either way** — one uniform at 10 per query, one
lopsided at 25/5/5/5. *A rows-divided-by-queries check passes the exact stream it exists to catch.*
All five shipped streams then measured complete at 48 queries x 50 attempts, uniform, as a verifier
check rather than a script, so it runs on every future build.

**And their qualifier on my calibration note is the correct narrowing.** I wanted "every refusal
today was right" recorded as a calibration fact. All four guards live in **one subsystem written to
one standard**, so it is evidence about the prediction contract's authors, not about guards
generally. The prior that actually updates is narrower: *refusals in the baselines writer have
earned the benefit of the doubt.* Elsewhere the old prior stands, and it was earned the hard way.

## Classification order decides attribution

The baseline owner's split of the frozen ChemDFM invalid rate charged 8 rows to our decoding policy
and 99 to the method. The 8 truncated rows **did** emit a `PRODUCT:` marker and were cut mid-SMILES,
so they satisfy both `truncated_at_budget` and `rdkit_unparseable`. **Truncation takes precedence,
because a SMILES cut in half is unparseable *because* it was cut, and the remedy is the budget, not
the model.** Classifying on `parse_reason` first would have charged all 8 to ChemDFM's chemistry and
hidden the confound inside the method's own column — a breakdown that reads as a confident
attribution while silently lumping two causes. The rule for any future breakdown: **when a row
satisfies two categories, the one that CAUSED the other wins, and the order has to be stated.**

**And the ruling's worry cut the other way, which is the part that goes in the write-up.** I raised
the 16.4% invalid rate as a formatting confound that could carry an arms-beat-baseline result. The
split says **92.5% is ChemDFM's own output and 7.5% is ours**, zero backend errors. So the honest
sentence is *"7.5% of the invalid rate is our configuration, and here is which 7.5%"* — not *"the
invalid rate is a confound."* Figures above are the 550-row partial, for method validation only; the
reportable split runs on the full 2,400.

### Correction to the sweep above: I flagged four candidates and measured zero

The entry above listed `hashes`, `imports` (twice) and `caveats` as skips that might fire on an
input whose absence is itself the defect. **Measured against what the build actually produces, none
of them is live.** `packaging/stage_archives.sh` and `package_runs.py` both write `SHA256SUMS.txt`
inside every archive, covering every file but itself, so the `hashes` guard cannot fire on a real
package. And the last real verification reports:

```
counts: {'OK': 9, 'SKIPPED': 1}
SKIPPED  slots   no attempts_scheduled field to reconcile against
```

**Nine of ten checks ran. The single skip is `slots` — the one the baseline owner found by asking
the right question, which I had asked of the wrong property.** I sorted my skips by *is the absent
input required?* and concluded there were four to think about. They sorted theirs by *which defect
does this let through?* and found the one that matters. **The first question produces a list of
candidates; the second produces a finding.**

Nothing to patch in the four. The `slots` ruling stands separately: the field is accepted on
condition it comes from the scheduler's own accounting and not from the manifest, it does NOT go
into the in-flight stream, and the four legacy streams stay skipped with the reason recorded.

## The budget-exposure analysis is pre-registered, and the pre-registration is verifiable

The interpretation of every outcome of the per-arm truncation-overlap analysis was fixed in code
before the data that decides it existed. Checked rather than taken on trust:

```
prereg commit  c1aea3c  2026-12-25 13:37:49 UTC
               "A pre-registration enforced by memory is not enforced"
               src/covalentformer_eval/baselines/budget_exposure.py  RELATION_POLICY
live stream    /mnt/bescratch/covf_m0/m0_attempts.jsonl  1,750 rows at 13:38:14 UTC
               (of 2,400; 34 of 48 queries)
```

**The stronger statement is not the timestamp.** The relation is a property of the overlap between
**two arms' exposed query sets**, and at commit time **the second arm did not exist** — arm M0 had
only just been made runnable, so M0-Y and M0-HSY had produced no attempts at all. The relation was
therefore not merely unobserved but unobservable, by anyone, in principle.

**What the policy fixes**, with three of the four relations refusing the excluded-subset secondary
rather than discouraging it:

| relation | ships |
|---|---|
| `identical` | primary only — a secondary that cannot differ reads as a hedge |
| `nested` | both, plus the set difference by id as the budget-attributable exposure |
| `crossing` | primary, both subsets, and **not separable** — excluding the union over-corrects against the arm with the smaller subset, excluding the intersection under-corrects |
| `disjoint` | the strongest form of crossing, said plainly rather than corrected |

**`crossing` is the reason this had to be written in advance.** It is the only outcome that licenses
no clean secondary, so it is the one where a reader of the data would be tempted to pick whichever
exclusion makes the comparison legible — **the parser-tuning move performed on the analysis instead
of the code.** The baseline owner's enforcement goes further than the ruling: an unrecognised
relation **raises** rather than defaulting to the conservative branch, because *a typo silently
taking the safe branch is how a policy stops being checked.*

**And their addition to the ruling closed a hole in it.** I specified the exclusion and said nothing
about what to check in the excluded set; they report **the hit count among excluded queries**, so
dropping them cannot hide a success. An exclusion that reports nothing about what it excluded is the
coverage defect pointed at a subset.

## 2026-12-25 — widening a gate's regex while its sentinel stayed hardcoded

The SARsmith rename broke 499 path literals across 309 files, pointing them at
`experiments/sarsmith/`, which does not exist. All three migration gates reported clean.
`experiments/covalentformer/` was a **preserved directory by decision** — 17,651 files, cited by
path in CLAUDE.md — and that decision was written into `MIGRATION_MAPPING.md` before the rename ran.
**The rule existed; the gate's scope did not.** A test found it: a launcher gate looking for
`lib_gate.sh`.

Widening `path_literals_resolve` from `data/` to a `PRESERVED_ROOTS` alternation **changed
nothing**, and said so in a way that read as progress:

```
literals scanned   1686  ->  2184        unresolved  183 -> 183
planted experiments/sarsmith/... path    NOT FLAGGED
```

The walk-up loop terminated on the hardcoded string `'data'`. A planted `experiments/…` path walked
up to `experiments`, which **exists**, so the loop stopped one level short of the sentinel and the
hit was discarded. **Three widened regexes, one un-widened sentinel, and a scanned-literal count
that rose by 498 while coverage rose by zero** — a plausible number in place of an error, which is
the failure mode this ledger exists to name.

Found by re-planting the exact defect the widening was written for, rather than by reading the
larger number. With the sentinel generalised to every preserved root the plant FAILs on the right
file and the right literal, and the honest snapshot is **188 of 2,183**, not 183 of 1,686.

**Standing lesson, third instance today:** a check has a scope and a rule, and widening one without
the other produces a check that reports more and catches the same. The earlier two were a gate whose
baseline the migration would have rewritten, and a reclassification that converted an existing FAIL
to a pass. **The `experiments/` entries in the baseline were snapshotted AFTER the rename, so they
do not certify this migration — they guard the next one.**

## 2026-12-25 — the 499 was caught by a hardcoded filename, not by the audit built for it

Recorded at the training owner's request, against their own gate's credit.

`test_the_launcher_blocks_on_every_non_passing_verdict` found the 499 broken path literals
because it **hardcodes `experiments/covalentformer/v9_3_launch/lib_gate.sh`** and that file stopped
existing. It was looking for one specific file; it was not auditing path literals. **The
brand-agnostic path-literal test written the same afternoon for exactly this defect class missed
it**, because it scans only files under three roots and the 499 references were spread across 309
files repo-wide.

**So the catch was a lucky hardcode, and the gate designed for it failed.** Two detectors existed,
the general one was silent, and the specific one fired for an incidental reason. Had that launcher
test not named a file inside the unmoved directory, the migration would have been reported green.

### The standing rule this is the fourth instance of

**A detector change is not verified by the count it reports. It is verified by planting the thing it
is supposed to catch, after the change.**

Today's four, all in detectors written or widened the same day:

| change | how it failed | what found it |
|---|---|---|
| migration gate, absolute form | 165 false accusations | running it |
| `path_literals_resolve`, widened to `.md`/`.json` quoted | missed the bare prose citation | a plant |
| `path_literals_resolve`, widened to `PRESERVED_ROOTS` | **inert** — 1,686 → 2,184 scanned, 0 added coverage | a re-plant |
| the orphan-heredoc gate | counted openers, so a body tag ate the budget and the real terminator read as debris | writing its test |

The training owner's framing, which is better than mine: a widened detector reporting a bigger
denominator **looks like increased coverage and is the most convincing possible disguise for none.**
Their own widening failed the opposite way, matching English, and **that direction announces itself
by firing on prose; this one stays silent.**

### And a third self-matching detector

Their check for my coarse-skip defect used `grep -rn`, which **prints the file path** — here
`experiments/covalentformer/…` — so every hit matched on the path, not the content. Nine hits,
annotated "none above = clean" in the same breath. `grep -rh` gives 0. After the self-matching
`pgrep` and the self-matching `PYEOF'` audit, **the corpus was the filename this time.**

## 2026-12-25 — the same word boundary that protected one name blocked eight others

`\bCovalentFormer\b` does not match `CovalentFormer_code_review_v3`, because `_` is a word
character. **That boundary is why `~/Downloads/covalentformer_labelling_task` survived the rename
intact — a real directory, 37 references — and it is also why the review-package names the order
explicitly requires to change did not.** One mechanism, protecting evidence in one direction and
silently refusing an instruction in the other, with nothing in the dry run distinguishing them.

Eight names were blocked. Five are **already-delivered zips** sitting in `~/Downloads`, so every
reference to one records what was sent and must not move. The names that are **future output** live
in exactly two places, both of which write archives:

```
packaging/stage_archives.sh                    9 occurrences
src/sarsmith_eval/baselines/package_runs.py    2 occurrences

CovalentFormer_code_review_v3     -> SARsmith_code_review_v4
CovalentFormer_model_runs_v1      -> SARsmith_model_runs_v2
CovalentFormer_baseline_runs_v3   -> SARsmith_baseline_runs_v4
```

**Versions bump rather than carry over.** The post-migration content differs from the zip already in
the user's hands, and distinct content must not share a version number with a delivered artifact —
the same rule that keeps `data/` unrenamed.

The distinction that decided each case is not the brand and not the spelling: **does this string name
something that already happened, or something we are about to produce?** A delivered zip, a Downloads
directory and a `command.txt` are all the first. An output filename in a build script is the second.

## 2026-12-25 — the archive gate truncated its own evidence, and cannot pass by construction

Built the code archive post-migration and ran the clean-extraction test. Two findings, neither
caused by the rename.

**It reported `7 failed` and named three.** Line 109 piped pytest through `tail -5`. The four it hid
included `test_the_launcher_blocks_on_every_non_passing_verdict` — **the test that had just caught
the 499 broken path literals.** The exit status was always honest: `set -o pipefail` is on, the
script aborted at 1 and wrote no `.identity.txt`, so nothing shipped. **Only the naming was lost,
which is enough: a count a reader cannot act on is not evidence.** Now `--tb=no -rf`, which is
shorter than the old output and complete. All seven are named.

**And all seven fail for one reason: the archive excludes `data/` and `experiments/`, and these
seven tests read files from them.**

```
tests/.../test_panels.py::test_the_shipped_inputs_jsonl_is_loadable_and_gold_free
  AssertionError: the inference owner is blocked without this file
  .../code/tests/sarsmith_model/../../data/covf_v93_panels/dev_query_inputs_v1.jsonl
```

So the clean-extraction gate **cannot go green by construction**, and has not been able to since the
exclusions were written. Either it has been read and discounted every time, or archives have shipped
with it failing. **A gate that always fails is not a gate** — it trains its reader to skip the
result, and it would say exactly the same thing on the day something real broke.

**Not fixed here, deliberately.** The obvious repair is to make these seven skip when their data is
absent, using the `SKIPPED = could not run, here is why` vocabulary already in `verify_package.py`.
But that converts seven present failures into passes, and the only question that reaches such a
change is **which failures become passes under this** — the lesson from endorsing a third state
earlier today without asking it. These are the training and baselines owners' test files; the
reclassification is theirs to make, with the question put that way round.

### A diff cannot show an omission

The training owner's generalisation of the word-boundary finding, recorded as theirs because it
names the structural limit of the method I had been trusting all afternoon:

> A dry run shows what will change and is blind to what should have changed and did not.

My `migrate_to_sarsmith.py --apply` dry run was read three times and each read found something, but
**every one of those was a line it listed.** The archive names it silently refused to rename were
not in the output at all, and could not have been. The same holds for the 499 broken literals: the
dry run showed `experiments/covalentformer` → `experiments/sarsmith` as an intended change, which is
exactly what it was, and nothing in a changed-lines report can say that the target does not exist.

**What catches an omission is a list of what should be true, checked independently** — the order's
"no unexplained old names", run as a classification of every surviving occurrence rather than as a
grep for zero. That is what found all three of the remaining defects, and it is the only method
today that found something the dry run structurally could not have shown.

## 2026-12-25 — a path built from segments never contains the path

The baselines owner's finding, from the clean-extraction run. A sibling class to the 499 that
`path_literals_resolve` **cannot reach at any regex width**:

```python
os.path.join(repo, 'experiments', 'covalentformer', 'v9_3_1', ...)   # rewritten segment
```

becomes `experiments/sarsmith/v9_3_1/...`, which does not exist. **The string
`experiments/sarsmith` appears nowhere in that source.** The literal gate counts literals; this is
not a literal. **Ten sites repo-wide, eight still broken after the migration, every gate green** —
including the one I had widened that same afternoon for precisely this defect class, which is the
second time today that widening addressed the wrong axis.

Fixed the eight, and added `gate_assembled_paths_resolve`: it reconstructs each run of consecutive
quoted segments inside a `join(` call, keeps the runs that begin at a preserved root, and asks the
same resolve question of a shape the other gate is blind to. **Snapshot 0 of 65.** Planted the exact
defect:

```
[FAIL] assembled_paths_resolve   tests/test_v9_3_1_render.py -> experiments/sarsmith/v9_3_1
[OK  ] path_literals_resolve     unchanged from snapshot    <- blind to it, as expected
```

Both halves matter: the new gate fires, and the old one **still does not see it**, which is the
evidence that this is a distinct class rather than a tuning problem.

### Three failures of my own in the course of fixing it

**My first scan returned 0 against a measured 10.** I used `\s` in `git grep -E`; **POSIX ERE has no
`\s`**, so the pattern matched nothing and the zero had nothing to do with the data. I only noticed
because the owner's count disagreed. A detector returning zero for a reason unrelated to its subject
is the day's recurring shape, and this one was in the tool, not the logic.

**The gate ran for two attempts without being registered.** The function parsed, the file imported,
and the output said `3 gate(s), 0 failed` — correct, complete-looking, and missing the check
entirely. **The ROSTER catches a named check that emits no verdict; it cannot catch a check whose
name was never added to the roster.** That is the exact hole the roster was built to close, one level
out, and it fails silently in the same direction.

**And the gate's own insertion was reported as done when it was not** — I printed "gate added" from a
script whose registration step had already printed `NOT FOUND` two lines above.

## 2026-12-25 — the skip ruling needed a field the archive did not have

The baselines owner's ruling is sound and I endorse it **because they measured the question that
decides it**, not because the construction reads well: absence and wrongness are separable at
`test_the_shipped_inputs_jsonl_is_loadable_and_gold_free` (existence asserted first) and **not
separable** at the leakage canary, where an absent file and a present-but-empty one fail
identically. That measurement is what makes "gate on declaration, evaluate on content" the right
shape rather than a preference.

**But the declaration did not exist.** `PROVENANCE.json` carried eleven keys and not one of them
said what the archive omits:

```
archive  branch  deterministic_seeds  dirty_file_count  evaluator_commit_of_record
note  platform  producing_run_commit  python  review_package_commit  staged_utc
```

So the ruling was unimplementable as written — a skip keyed on a field with no source. Added
`declare_exclusions`, which **measures the list by diffing the repository's own top level against
the staged tree** rather than retyping it. Retyping would make it a second spelling of the
exclusions, which is exactly how `_prd` and `preds_p` came to disagree in precisely the substitution
case. Measured on the built archive:

```
excluded_top_level_dirs: [..., 'data', ..., 'experiments', ...]
excluded_is_not: "a statement that these are empty or unused. ... must NEVER decide that
                  from the filesystem: an absent file and a present-but-empty file fail
                  identically at most assertion sites."
```

The `excluded_is_not` text is there for the same reason the training owner's `ABSENT_COLUMNS.json`
carries `is_not: 'a measured zero'`: **the field will be read by someone who was not in this
conversation**, and a bare list of excluded directories invites exactly the inference the ruling
exists to prevent.

**Their symmetry is the sharpest thing either of us found today.** `\bCovalentFormer\b` failed to
match `CovalentFormer_baseline_runs_v3` because **the boundary held where I needed it broken**; their
segmented path broke because **it broke where they needed it held.** One regex property, opposite
failures, and both invisible to the scan that was watching.

## 2026-12-25 — my verifier accused two methods of a gap in a file it had not found

Ran `verify_package.py` against the shipped `SARsmith_baseline_runs_v4.zip`, the first time it has
seen a real archive since the rename. Correct invocation: **10 OK, 2 SKIPPED, 0 FAIL** — my roster
and the baselines owner's 76/76 agree on the same artifact, and `sarsmith_eval` imports from the
staged tree.

**But my first invocation passed `--evidence <root>` where the evidence root is `<root>/evidence`,
and the report it produced was a confident, specific, wrong accusation:**

```
[FAIL] stream_of_record  2 method(s) have rows in more than one stream and no
                         STREAM_OF_RECORD.json entry says which is the result
       ambiguous_methods = {'frequent_edit': [...], 'random_edit': [...]}
```

Both methods were declared, three lines apart, in a file the check had not found. `os.path.exists`
on the wrong root gave `declared = {}`, and **every ambiguous method then read as undeclared.** The
verdict was correct about the question it asked and the question was wrong — the same shape that
sent a reader hunting a packaging defect this morning.

**An absent declaration FILE is not the same accusation as an undeclared METHOD**, and the check now
says which it means, naming the path it looked at. Planted both ways: wrong root names itself, right
root passes. **43 packaging tests pass.**

### Three invocation errors in one day, all producing plausible output

| invocation | what it returned | why |
|---|---|---|
| `python -I -m pytest` | 5 collection errors, "the migration broke imports" | `-I` implies `-E`, so `PYTHONPATH` was ignored |
| `git grep -E '...\s*,\s*...'` | 0 sites against a measured 10 | POSIX ERE has no `\s` |
| `--evidence <root>` | 2 named methods accused | the evidence root was one level down |

**None of the three was a wrong answer to the question I meant to ask; all three were right answers
to a question I asked by accident.** The first I nearly reported as a migration failure, the second
contradicted a teammate's count and only survived because they had measured first, and the third
accused two specific methods by name. **A tool that is misinvoked does not report that it was
misinvoked — it reports about the data, in the data's vocabulary.** The only defence that worked in
all three cases was an independent number to disagree with.

## 2026-12-25 — the skip construction as one function, and a module name that collides

Implemented the baselines owner's declaration-keyed skip as `packaging/archive_context.py` rather
than leaving it a paragraph for two owners to implement separately. **Two owners implementing one
construction is how `_prd` and `preds_p` became two spellings of one path that disagreed in exactly
the substitution case.** Four of the seven tests are the training owner's and three the baselines
owner's; both now call the same function.

```
declared excluded + absent      -> SKIP, with the declaration as the reason
not declared + absent           -> FAIL, it should have been here
present and wrong, either way   -> FAIL, the skip never reached the read
```

Two details carried over from today's errors rather than from the design:

- **The root is found by looking, not by counting.** `_find_provenance` walks up for the file.
  Counting two directories up is what put the baselines owner's root at `<archive>/tests` when the
  archive relocated their tests one level deeper, and it is the same arithmetic as a gate sentinel
  that stopped one level short of a planted path.
- **An archive missing the field returns `None`, not `()`.** `()` would mean "excludes nothing", so
  every absent input would become a FAIL with a confident reason — **the
  accusation-from-a-file-I-did-not-found shape this verifier committed against two named methods
  this morning.**

`unverified_here` raises when given no pointer to the build where the guarantee *was* verified,
because a disclosure with nowhere to point is an absence with better manners.

**And a trap worth recording for whoever imports it: `packaging` is also an installed PyPI
distribution**, and it wins. The directory has no `__init__.py`, so `from packaging.archive_context
import ...` raises `ModuleNotFoundError: No module named 'packaging.archive_context'` — **an error
naming our module, caused by a library we did not write.** The message points at the file that
exists rather than at the collision. Loaded by path instead; the four-line loader is in the test.
**50 packaging tests pass.**

## 2026-12-25 — I verified the tree I was standing in and committed a different one

**The migration commit was incomplete for four hours and I reported it as complete and gated.**
69 files' content rewrites were in the working tree and never in HEAD. Measured at HEAD, after the
commit called done:

```
covalentformer_model            20 files
covalentformer_eval             54 files
from/import covalentformer      45 runtime import statements
working tree, same test          1 file each (the shims)
```

The committed tree therefore ran **only through the compatibility shims** — which is what they are
for, and is exactly not the single canonical namespace the order requires. **A clone of HEAD was a
half-migrated tree**, the hazard the training owner and I had each written a warning about hours
earlier, and which the absence of a `.git` in B's snapshot was praised for preventing.

**Everything I verified was the uncommitted state.** The four gates ran against the working tree.
The 1,517 passing tests were the working tree. The clean-extraction archive was built from the
working tree. None of that was wrong; none of it was about the commit.

**Found by accident**, while checking whether an interrupted teammate session had left a
half-applied edit in the shared tree. It had not. **The half-applied change was mine.**

**And my first check said HEAD was clean.** `git grep -E` has no `\b` — POSIX ERE has no
word-boundary escape — so `\bcovalentformer_(model|eval)\b` matched nothing and reported 0 files at
HEAD. **Same artifact as the `\s` failure two hours earlier, in the same tool, after recording that
one in this ledger.** The honest counts use fixed strings.

### Verify the commit, not the checkout

Checked from a fresh `git worktree` of HEAD rather than from the tree I was standing in:

```
main working tree   1517 passed, 1 skipped
fresh HEAD checkout 1386 passed, 87 skipped, 3 failed
```

The 3 are files under `data/` that are untracked, and the declaration-keyed construction **correctly
declines to excuse them**: a bare checkout carries no `PROVENANCE.json`, so state 3b fires and they
FAIL rather than skip. A skip has to be earned by an archive that declares the exclusion. **That is
the construction behaving as specified, measured in the one place that could show it.**

## 2026-12-25 — the rename differential, and the interface form of the comparison rule

**The migrated tree reproduces the pre-migration tree to the bit through a GPU training path.**

```
PASS  n_steps_compared  final_greedy_identical  greedy_at_reload_identical
next_sample_ids_identical  per_step_sample_ids_identical  next_step_loss
per_step_loss_abs_diff      logit deltas (0.0, 0.0, True) both sides      ALL MATCH
```

This was the one thing the migration's own gates could not reach: **prompt hashes, sampler sequence
and attempt accounting are all rendering-side.** The resume gate drives optimizer, checkpoint write,
fresh-process reload and logit comparison. Run in a separate directory so the pre-migration tree
survives as the control rather than being destroyed by the thing testing against it.

### The rule the training owner generalised, recorded as theirs

They had written, that morning: *when an artifact states a quantity, the only safe comparison is the
one computed by whoever stated it.* **They scoped it to numbers. It applies to interfaces
identically**, and three of today's lost rounds are the interface form:

| guessed | the authority that existed |
|---|---|
| my stamp key | the stamping code |
| the panel's `n_queries` | the panel's own header |
| `--control` as a resume flag | `run_01_gates.sh`, **which had just run successfully** |

The third is the sharpest: **the authority was not merely published, it was the very thing that had
produced the artifact they were trying to reproduce.** Guessing a plausible name while holding the
file that contains the real one is the same error as recomputing a quantity someone has already
stated — and the numeric form of the rule, written down hours earlier, did not generalise on its own.

My own four invocation errors today are the same family seen from the other side: `python -I`,
`\s` and `\b` in POSIX ERE, and `--evidence` one level too high. **Every one returned a plausible
number instead of an error**, and in three of the four I nearly reported it.
