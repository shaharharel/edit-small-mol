# Rule baselines: applicability and generation yield — 2026-12-24

**Question put:** the 12–15 no-match outcomes per 20 attempts — intrinsic vocabulary coverage, or an
implementation fault?

**Verdict: IMPLEMENTATION FAULT.** Four separate defects, all in eligibility and site accounting,
none in the vocabulary. Fixing them raised the ok rate from **33.0% to 85.2%** (`random_edit`) and
**33.8% to 87.3%** (`frequent_edit`) **without changing a single transform**. `inconsistent_no_match`
fell from **1,182 to 123**.

## The evidence that settles it

Pre-fix, on 48 development parents (heavy atoms 8–119, 48 distinct Murcko scaffolds) against a
1,011-transform vocabulary:

- **0 of 48 parents had zero applicable transforms.** Median 154 applicable transforms, median 337
  transform × site combinations per parent.
- **1,182 of 1,182 no-match outcomes were `inconsistent_no_match`** — every single one occurred on a
  parent that *had* applicable transforms.
- **100% of them failed as `atoms_not_conserved`**, not as "nothing matched".

A coverage problem looks like the opposite: parents with nothing applicable, and no-match outcomes
attributable to an empty candidate set. Not one observation pointed that way.

## Confirmed on the FULL development partition

The ladder below was measured against a reduced vocabulary. The full build has since completed —
**9,268 transforms from all 79,396 eligible pairs, 2,744 papers**, fingerprint `1cdbfe4bed5aca67`,
54.3 min on 13 CPU workers. Re-measured on the same 48 parents:

| | reduced (1,011 transforms) | **full (9,268)** |
|---|---|---|
| ok rate `random_edit` | 0.852 | **0.872** |
| ok rate `frequent_edit` | 0.873 | **0.878** |
| `inconsistent_no_match` | 123 | 132 |
| parents with 0 applicable | ~~4 / 48~~ **2 / 48** | ~~2 / 48~~ **1 / 48** | <!-- CORRECTED: see Appendix B.1; the published figure counted method ROWS -->
| median applicable transforms | 33 | 177 |
| median site combinations | 72 | 388 |

The reduced measurement was a sound **lower bound**, as claimed: 9× the vocabulary raises the ok
rate and **halves the genuine-coverage term** (corrected: from 2 parents to 1 — Appendix B.1), while the verdict is unchanged.
Artifact: `data/baselines/RULE_YIELD_full.json`.

**Naming wart, stated so it is not mistaken for a caveat.** That artifact's provenance partition
reads `REDUCED_dev_allpairs_seed20261224_...` — the builder hard-coded the `REDUCED_` prefix. It is
a COMPLETE build; `allpairs` is the authoritative part of the string. The script now emits
`FULL_` when `--n-pairs 0`, but this artifact predates that and was not rebuilt to relabel it,
because recomputing the fingerprint to fix a label weakens what the fingerprint is for.

**Still provisional either way.** `is_frozen` is False for both vocabularies.

## Measured ladder

| arm | ok (random) | ok (frequent) | inconsistent_no_match | parents w/ 0 applicable | median applicable |
|---|---|---|---|---|---|
| 1 — pre-fix (shipped) | 0.330 | 0.338 | 1182 | 0 | 154 |
| 2 — + clean-substituent eligibility | 0.719 | 0.741 | 402 | 4 | 33 |
| 3 — + site→product position mapping | 0.730 | 0.754 | 369 | 4 | 33 |
| 4 — + drop the product sort that permuted it | **0.852** | **0.873** | **123** | 4 | 33 |
| C — control: `attach` stripped from arm 3 | 0.654 | 0.660 | 518 | 4 | 103 |

Arm 1's 0.330 corresponds to 13.4 failures per 20 attempts, which reproduces the reported 12–15.

Artifacts: `data/baselines/RULE_YIELD.json` (arm 4, current), `RULE_YIELD_fixed.json` (arm 1),
`RULE_YIELD_cleansite.json` (arm 2), `RULE_YIELD_attach_stripped.json` (control C, measured on
arm 3). The control was taken before arm 4, so it understates how much `attach` is worth now;
it is reported as measured rather than re-run and re-labelled.

## The three defects

### 1. Eligibility was strictly weaker than execution — the dominant one (+39 points)

`applicable()` asked "does the `before` fragment appear as a substructure". Execution additionally
requires that the match be a **whole substituent**. A mined fragment carries no record of its own
environment, so `[*]O` — mined from a phenol — matches the ether oxygen of an anisole. Eligibility
says yes; the reaction fires, deletes the unmapped oxygen, and the methyl hanging off it leaves
too. The product is short by an atom the transform never mentioned, the conservation gate rejects
it, and the attempt is charged to the baseline as a no-match.

Fixed by `vocabulary.is_clean_substitution_site`: every matched atom other than the attachment must
have all of its heavy neighbours inside the match. **Purely structural, applied to the parent, no
product built** — so it restricts the eligible set without reweighting it and without becoming
retrospective selection.

### 2. The site index meant different things on each side (+1.2 points on its own, +13.5 once unblocked)

`RunReactants` enumerates products over the **full** match list. A site drawn from the
**filtered** list and used as an index into those products selects a different site. Verified on
this corpus's patterns that the query pattern and the reaction pattern return identical match
tuples in identical order and `len(products) == len(matches)`, so eligible sites now carry their
position in the reaction's own enumeration (`applicable_detailed`).

`_apply` now also REFUSES rather than wrapping when a site index exceeds the product count
(`site_enumeration_mismatch`, reported as `STATUS_ERROR` — our failure, never the baseline's
chemistry). Across 48 parents × 1,920 attempts it never fired, which is the empirical check on the
order-correspondence assumption above.

### 2b. A product sort silently undid fix 2 (+12.2 points)

While making site selection non-retrospective I had `_apply` order the raw products by SMILES "for
determinism". Sorting permutes the very list the site index refers to, so every attempt landed on a
different site than the one drawn and recorded — which is why fix 2 appeared to buy only 1.2 points.
`RunReactants` is already deterministic for a given molecule and template because
`GetSubstructMatches` is, so the sort bought nothing and cost the correspondence. Removing it took
the ok rate from 0.730/0.754 to **0.852/0.873**. Recorded because it was my own defect, introduced
during this fix and caught by re-measuring rather than by reasoning.

### 3. `attach` was never serialised (worth ~9 points, measured at arm 3)

`to_json`/`from_json` omitted the per-transform `attach` field. **Every vocabulary reloaded from
disk had its attachment constraints reset to the bare wildcard**, letting the reaction template
match with the mapped atom on the fragment side and carry the scaffold away. Arm 4 measures it
directly: 0.730 → 0.654 and 369 → 518 inconsistent outcomes. Now written with
`schema_version: 2`, and `from_json` **refuses** a file without it rather than defaulting.

### Also found: the yield script had never run

`run_rule_baseline_yield.py` passed the method name as `condition=`, so `generate()` raised
`TypeError` on the first parent. Whatever produced the original 12–15/20 figure, it was not this
script.

## What is genuinely coverage, and it is small

**CORRECTED — see Appendix B.1.** ~~4 of 48 parents (8.3%)~~ **2 of 48 parents (4.2%)** have no
applicable transform, producing 80 of the 203 residual no-match outcomes. The published parent
count was a count of (parent x method) rows and was twice what it claimed; the 80 and 203 attempt
counts were correct. On the full vocabulary the corrected figure is **1 of 48 (2.1%)**. That is real vocabulary coverage and it is a minor term — and it only became visible
once eligibility was made honest: pre-fix, every parent looked well covered (median 154 applicable)
because eligibility was counting sites the reaction could not use.

## Residual, and the next ranked fix

123 `atoms_not_conserved` outcomes remain (6.4% of attempts). These trace to the **vocabulary**,
not to sampling: **32 of 1,011 transforms (3.2%) disagree between `before` and `after` about the
attachment BOND ORDER** — e.g. `[1*]C → [1*]#C`, `[1*]#N → [1*]N`. The product template then demands
a triple bond from an aromatic carbon, RDKit builds something degenerate, and the atom count
collapses (one observed case: expected 22 heavy atoms, got 2). The residual 123 and the 32
mismatched transforms line up: this class accounts for essentially all of what is left. A further 79 transforms (7.8%) are
multiple-bonded on both sides and self-consistent.

**Ranked fix 1:** `mine_transforms` should either carry the attachment bond order as an explicit
field of `Transform` and apply it consistently in the query, the reaction and the conservation
formula, or refuse bond-order-mismatched pairs at mining time. Not done here: it changes what the
vocabulary contains, and the measurement above is about the sampler.

**Accepted limitation:** the 111 bond-prefixed transforms are left in. Filtering them now would
improve the headline number by changing the vocabulary rather than the code, which is the kind of
improvement this measurement exists to avoid.

## Caveats, stated plainly

- **The ladder used a reduced vocabulary** (1,011 transforms from 6,000 of 79,396 pairs,
  fingerprint `c8aef78495a1c568`); the full-partition confirmation is above. Neither is valid for
  any claim about scored baseline performance.
- **Held-out parents.** `pick_parents` asserted in its docstring that parents are "never from the
  pilot programme or any reserved component" and applied **no filter at all**. The property held
  anyway — checked: 0 of the 48 selected parents are in the FGFR4 component, so every measurement
  here is unaffected — but it held because the component is 99 molecules out of 73,500, which is a
  sampling accident rather than a guarantee. The exclusion is now enforced in the script.
- **`provenance.is_frozen` is False.** No rule-baseline number may be published until the
  vocabulary is rebuilt from the frozen training partition — see
  `exclusions.REBUILD_ON_SPLIT_FREEZE`.
- Sampling was not touched: no resampling, no reordering, no retrospective selection. Every
  scheduled attempt is emitted whatever it returned, and `tests/test_baseline_rules.py` pins that
  (26 tests), including that an invalid draw still consumes an attempt and that restricting the
  candidate set leaves `random_edit` uniform and `frequent_edit` paper-weighted over the applicable
  subset.

## Build cost — a correction

An initial estimate of 9.4 s/pair (n=60) implied 8.6 days for the full corpus. **That estimate was
wrong**: the MCS cost is heavy-tailed and a 60-pair sample is dominated by a few overruns. Measured
over 6,000 pairs the cost is **0.53 s CPU/pair** — 11.7 h single-process, ~1 h on 13 workers.
`mine()` now takes `n_jobs` and `mcs_timeout_s`. `build_dev_vocabulary.py` (single-process) was
still running after 90 minutes of CPU and would have taken ~11.7 h, not 8.6 days.

Separately, MCS **timeouts** are now counted apart from multi-region rejections
(`n_pairs_mcs_timeout`): merged, our own compute budget read as a corpus full of multi-region pairs.
In the 6,000-pair build, 260 pairs (4.3%) hit the 8 s timeout.

---

# Appendix B — corrections, 2026-12-24 (baselines review v2)

## B.1 The uncovered-parent count was doubled

**Superseded numbers, kept:** this document and both shipped artifacts reported
`parents_with_zero_applicable` as **4 / 48** (reduced vocabulary) and **2 / 48** (full vocabulary),
and the prose read *"4 of 48 parents (8.3%) have no applicable transform"*.

**The error.** `run_rule_baseline_yield.py` kept a single `zero_applicable` counter and incremented
it inside `for cond in ("random_edit", "frequent_edit")`. A parent the vocabulary cannot touch was
therefore counted **once per method**. The published figure counted (parent × method) ROWS and was
exactly `n_methods` — two — times too large, and was then read against a denominator of *parents*.

**Corrected, measured from the shipped artifacts' own `per_parent` rows:**

| | reduced (1,011) | full (9,268) |
|---|---|---|
| uncovered PARENTS — as published | 4 / 48 (8.3%) | 2 / 48 (4.2%) |
| uncovered PARENTS — **corrected** | **2 / 48 (4.2%)** | **1 / 48 (2.1%)** |
| uncovered ATTEMPTS (unchanged) | 80 / 1,920 (4.17%) | 40 / 1,920 (2.08%) |
| inconsistent ATTEMPTS (unchanged) | 123 / 1,920 (6.41%) | 132 / 1,920 (6.88%) |
| all `no_match` ATTEMPTS | 203 / 1,920 (10.57%) | 172 / 1,920 (8.96%) |

The **attempt** counts were never wrong; only the parent count was. The one genuinely uncovered
parent in the full build is `Cl.c1ccc2c(c1)OCC(c1ncc[nH]1)O2`; the reduced build adds
`C#Cc1cncnc1`, which the full vocabulary covers (3 applicable transforms).

**The verdict is unchanged and is in fact strengthened**: the genuine-coverage term is half the
size previously reported. What changes is the headline denominator — the three numbers must be
quoted as *132 inconsistent attempts*, *40 uncovered attempts* and *1 uncovered parent*, each over
its own denominator, never as one `no_match` total.

**Fixed in code, not just in prose.** `rules.Attempt` now carries `no_match_kind`
(`NO_MATCH_UNCOVERED` / `NO_MATCH_INCONSISTENT`) stamped at the point of emission, and
`rules.account_attempts()` is the single accounting routine: it counts parents by distinct parent
and attempts by attempt, and every number it emits carries its `unit` and its `denominator`
(`denominator_unit` must equal `unit`). The misnamed `parents_with_zero_applicable` key is
**removed** from the summary rather than silently redefined, and `superseded_keys` explains why, so
an old consumer fails loudly instead of reading the old meaning out of a new file.
Pinned by 7 tests in `tests/test_baseline_rules.py`.

## B.2 Tested: the uncovered parents are not a salt-handling artifact

Both uncovered parents are recorded as salts (`Cl.…`, and an octahydrobromide dihydrate). The
obvious hypothesis — that coverage fails because the disconnected counterion defeats matching —
was **tested and refuted**: stripped to their largest fragment, both still return
`n_applicable == 0` against the 9,268-transform vocabulary. The residual coverage term is genuine.
Recorded so it is not re-investigated.

## B.3 A truncated parent key merged two parents and shared one random stream

`run_rule_baseline_yield.py` passed `query_id=p["smiles"][:24]`. `query_id` is both the parent's
identity for accounting **and** the seed material for the per-attempt stream
(`random.Random(f"{query_id}|{condition}|{seed}|{i}")` in `rules.generate`). Two parents sharing a
24-character prefix therefore merged into one parent in the counts *and drew from one shared
random stream* — the correlation `rules.__doc__` explicitly forbids.

This is not hypothetical: on the current development partition two peptides share the prefix
`CC[C@H](C)[C@H](NC(=O)[C`, which collapsed the parent denominator from 48 to 47. The shipped
artifacts happen to be unaffected (0 collisions among their 48 parents, checked), so their numbers
stand. Fixed by passing the full SMILES; `account_attempts` additionally takes `parent_key` so the
identity is the caller's stated choice rather than an assumption.

## B.4 `exclusions.counts` had the same class of defect

`seed_papers` and `papers_named_by_target` **overlap** — a seed document whose endpoint text also
names the held-out target falls in both. On the real corpus they read `1` and `4` beside a
`papers_excluded` of `4`, so adding them overstates the exclusion by one paper. Three partitioning
fields were added and now sum exactly to the total:

```
papers_seed_only 0  +  papers_named_only 3  +  papers_seed_and_named 1  ==  papers_excluded 4
```

`ExclusionSet.counts_overlap_note` states which fields overlap and names the document responsible
(`doc_124539`). The FGFR4 exclusion as measured: **4 papers, 99 molecules, 108 of 91,073 pairs
(0.119%)**, closure settled in 1 round.

## B.5 Reproducibility of the parent sample

`pick_parents` is deterministic: two in-process calls and two processes run under different
`PYTHONHASHSEED` values all return the same 48 parents (`sha256[:16] = b0c07779d7b0ecda`).

The corrected re-run nonetheless selects a **different parent set** from the shipped artifacts
(24 of 48 shared), because `pick_parents` now enforces the FGFR4 exclusion that it previously only
asserted in its docstring. The shipped artifacts therefore predate the filter and are **not**
directly comparable to the re-run. Both are reported rather than one being relabelled.

**Corrected re-run** — `data/baselines/RULE_YIELD_full_corrected.json`, same 9,268-transform
vocabulary, 48 parents × 2 methods × 20 attempts = 1,920 scheduled attempts:

| | value | denominator | rate |
|---|---|---|---|
| ok | 1,624 | 1,920 attempts | 0.8458 |
| invalid | 87 | 1,920 attempts | 0.0453 |
| error | 0 | 1,920 attempts | 0.0000 |
| `no_match` total | 209 | 1,920 attempts | 0.1089 |
| — of which **inconsistent** | **129** | 1,920 attempts | 0.0672 |
| — of which **uncovered** | **80** | 1,920 attempts | 0.0417 |
| uncovered **parents** | **2** | **48 parents** | 0.0417 |
| ok rate `random_edit` | — | — | 0.8385 |
| ok rate `frequent_edit` | — | — | 0.8531 |

## B.6 Unchanged: still provisional, still gated

`provenance.is_frozen` is **False** for both vocabularies and nothing here changes that. No
rule-baseline number above may be published as a scored result. When the split freezes, the
rebuild must use **training data only** and must exclude the whole FGFR4 programme and its
connected component — the 4 papers / 99 molecules / 108 pairs of B.4, not `doc_124539` alone.
No vocabulary was rebuilt or frozen for this correction; the re-run reads `vocab_dev_full.json`
as it stands.

## B.7 Provenance of the "12–15 no-match per 20 attempts" figure: unknown

Restated because it is load-bearing for how this document reads. `run_rule_baseline_yield.py`
passed the method name as `condition=` and raised `TypeError` on the first parent, so **it had
never completed a run**. Arm 1 of the ladder reproduces 13.4 failures per 20 attempts, which is
consistent with the reported range, but that is a reconstruction after the fact and not the
provenance of the original figure. The original figure should not be re-quoted as a measurement.

---

## Appendix C — the 132 inconsistent `no_match` attempts, investigated (2026-12-25)

Asked: do applicable edits actually exist for those parents, and is each failure a legitimate
sampling outcome or an implementation defect? Those have different consequences, so they are
counted separately and no failed attempt was dropped from a denominator.

### C.1 — every inconsistent attempt has ONE reason

From the artifacts' own `failure_reasons`, the two `no_match` kinds separate exactly:

| reason | random_edit | frequent_edit | total | matches |
|---|---|---|---|---|
| `atoms_not_conserved` | 69 | 60 | **129** | `inconsistent_attempts` = 129 |
| no transform in the vocabulary matches this parent | 40 | 40 | **80** | `uncovered_attempts` = 80 |
| | | | 209 | all `no_match` = 209 |

The partition is complete and the arithmetic closes. **Inconsistent `no_match` is
`atoms_not_conserved` and nothing else.** (129/80 are the corrected full-build re-run's figures;
the shipped artifact's 132/40 split the same way. See B.1.)

### C.2 — the verdict: LEGITIMATE SAMPLING FAILURES, not an implementation defect

`_apply` gates on **exact arithmetic**, not a similarity threshold:

```
expected = heavy(parent) - heavy(before_fragment) + heavy(after_fragment)
if heavy(product) != expected:  ->  atoms_not_conserved
```

A mismatch therefore means the reaction **did not perform the single clean fragment swap that was
drawn**. By the definition of the operation that is a correct rejection, whatever the product
looks like.

What it is guarding against is real and severe. The attachment wildcard `[*:1]` is unconstrained,
so a template can match with the wildcard on the FRAGMENT side instead of the scaffold side; the
unmapped atom then deleted carries the whole molecule away. Re-running the rejected reactions with
the gate removed shows exactly that:

| parent (heavy atoms) | transform | product the gate suppressed |
|---|---|---|
| 27 | `[1*]=O >> Cl` | **`Cl`** (1 heavy atom) |
| 51 | `[1*]C >> [1*]c1ccccc1O` | `Cc1ccccc1O` (8) |
| 59 | `[1*]C >> [1*]c1ccccc1` | `Cc1ccccc1` (7) |
| 45 | `[1*]c1ccccc1 >> [1*]NS(=O)(=O)CCCC` | `CCCCS(=O)(=O)NC(=O)OC` (12) |

**Every one of these is a valid, sanitisable molecule.** They parse, they sanitise, and they would
have counted toward validity, uniqueness, diversity and novelty. A rule baseline proposing `Cl` as
the next analogue of a 27-heavy-atom lead would have scored as a valid, novel, diverse generation.
Only the atom count reveals it, which is why the count is a hard gate and not a warning.

So the gate is load-bearing, and these 129 attempts are **the control failing honestly** rather
than the harness failing.

### C.3 — the real finding underneath: the VOCABULARY over-reports applicability

The defect this exposes is not in `_apply`; it is that **structural match ≠ applicable edit**.
`applicable_detailed` counts a transform as applicable when its `before` fragment matches
substructurally, but a mined fragment does not carry its local chemical environment. So
`n_applicable` and `median_applicable` OVERSTATE the true option set, and **6.72% of all scheduled
attempts (129 of 1,920) land on a transform that cannot actually execute at the drawn site**.

Consequences, stated in the direction they actually run:

* The reported `ok_rate` of 0.846 is, if anything, an **understatement** of what the rule
  baselines could achieve with an environment-aware vocabulary. Understating a control is the
  conservative direction and does not flatter the edit-effect method it is a baseline for.
* `median_applicable` should be read as *structurally matching transforms*, not as *available
  edits*. It is not a count of the choices the method really had.
* An environment-aware applicability test (matching the fragment **with** its first-shell
  environment) is the fix, and it would raise `ok_rate` rather than lower it. **Not implemented**:
  the vocabulary is still provisional and gated, so this is recorded as a known limitation rather
  than patched under a freeze.

### C.4 — limitation of the severity breakdown, stated rather than buried

A severity split was measured over these rejections — 78 of 124 reproducible cases catastrophic
(product under a third of the parent), median product/parent heavy-atom ratio 0.16, worst 0.004.
**That breakdown is approximate and should not be quoted as exact**, for a specific reason:
`rules.Attempt` does not record `site_index`, so the suppressed product could not be reconstructed
for the site that was actually drawn, and the measurement used the reaction's FIRST product
instead. The qualitative conclusion (the gate predominantly suppresses molecule-destroying
reactions) is supported by the worked examples in C.2; the percentages are indicative only.

Recording `site_index` on `Attempt` would make this exactly reconstructible and is the one change
that would turn C.4 from indicative into measured. It is not made here because the artifact schema
is in use by the shipped runs.

---

# Appendix D — the shipped scored stream is a DIFFERENT SAMPLE from everything above (2026-12-25)

Found while replaying the three 48-query / K=50 development streams for the v3 baseline package.
Everything in this document before this appendix, **Appendix C included**, was measured from
`data/baselines/RULE_YIELD_*.json`. The scored result that is actually shipped — Hit@50 of 8 and 4
for `frequent_edit` and `random_edit` — comes from `data/baselines/e2e_rules`. Those two artifacts
describe **two disjoint samples of 48 parents**.

## D.1 — measured: the overlap is zero

| | `RULE_YIELD_full_corrected.json` | `e2e_rules` (the shipped scored stream) |
|---|---|---|
| parents | 48 | 48 |
| **parents in common** | **0** | **0** |
| attempts per parent | 20 | 50 |
| attempts total | 1,920 (2 methods) | 4,800 (2 methods) |
| sampler | `run_rule_baseline_yield.py::pick_parents` | `run_end_to_end_mol2mol.py::pick_problems` |
| seed | 20261224 | 20261225 |
| drawn from | `ref.pairs` | `ref.eligible_pairs(use="structural", dedupe_identity=True)` |
| stratified by | heavy-atom band, then scaffold diversity | reference-set size band \|D\| (1, 2–3, 4+) |
| unit | a parent SMILES | a `(paper_id, parent_key, episode_uid)` design problem |
| vocabulary | 9,268 transforms, `vocab_dev_full.json` | the same |

Two samplers, two seeds, two population definitions, two units. **A zero overlap is the expected
consequence of that, not a defect.** The defect is that nothing above said so, so a reader arrives
at C.1's table immediately after the shipped Hit@50 figures and takes it for their accounting. It
is not. No number in §§1–C describes the stream that was scored.

## D.2 — the shipped stream's own `no_match` accounting

Recounted directly from `data/baselines/e2e_rules/{predictions,raw_log}.jsonl`, joined on
`attempt_uid` (4,800/4,800 joined, 0 raw rows without a prediction):

| | `random_edit` | `frequent_edit` | total |
|---|---|---|---|
| `ok` | 2,039 | 2,092 | 4,131 |
| `invalid` | 144 | 105 | 249 |
| `no_match` → contract `empty` | 217 | 203 | **420** |
| — of which `inconsistent` (a transform applied, product rejected) | 217 | 203 | **420** |
| — of which `uncovered` (the vocabulary offered nothing) | 0 | 0 | **0** |

**Not one of the 420 was the vocabulary running out of options.** Every one had
`n_applicable_transforms > 0` and every note is `atoms_not_conserved:expected_N_got_M`. Contrast
Appendix C's sample, where 80 of 209 were genuinely uncovered: that term does not merely shrink
here, it vanishes, because this sampler draws design problems from the deduplicated structural
pairs and C's draws parents by size band.

The consequence for reading the shipped artifact: `E2E_SUMMARY.json` reports a flat
`no_match: 217 / 203`, and a flat `no_match` reads as vocabulary coverage. For this stream it is
**100% our own eligibility-versus-execution disagreement** and 0% coverage.

## D.3 — root cause of 200 of the 420: counterion stripping, and it is ours

Bucketed by comparing each note's `expected_N_got_M` against the parent's own component sizes:

| attempts | cause |
|---|---|
| 198 | loss equals the minor component's heavy-atom mass **exactly** — the reaction writes only the reacting component and the counterion is dropped, then the atom-conservation gate rejects the product |
| 2 | multi-component parent, some other loss |
| 204 | single-component parent, a fragment genuinely lost (the attachment wildcard matching on the fragment side — the mechanism C.2 describes, and a correct rejection) |
| 16 | single-component parent, product collapsed to 1 heavy atom (also C.2's mechanism, the severe end) |

All 200 multi-component attempts come from **two of the 48 parents**, both salts:

* `q_f2602903d45bf6a4` — `Cl.Cl.O=C(Nc1ccc(NC2=NCCN2)cc1)c1ccc(NC2=NCCN2)cc1`, 29 heavy atoms, minor components 2
* `q_0efe3ed093bd53f3` — `O=C(O)/C=C/c1c(C(=O)[O-])[nH]c2cc(Cl)cc(Cl)c12.[Na+]`, 20 heavy atoms, minor component 1

Both score **0 of 50 on both rule methods** — 100 attempts each, every one rejected — and both have
plenty of applicable transforms (586 and 55 respectively). So 4.2% of the scored denominator is
dead for a reason that belongs to the applier, not to the vocabulary and not to the method.

**This does NOT contradict Appendix B.2.** B.2 tested the two *uncovered* parents of the *yield*
sample (`Cl.c1ccc2c(c1)OCC(c1ncc[nH]1)O2` and an octahydrobromide dihydrate) and refuted salt
handling as the cause of their **zero applicability** — correctly, and that refutation stands. The
two parents here are different molecules, in a different sample, failing for the opposite reason:
their applicability is high and their *products* are rejected. B.2 is about matching; D.3 is about
applying. Both can be true and both are.

### What this changes about the reported numbers

* **Hit@50 is unaffected.** Those two problems recover nothing either way, so 8 and 4 stand exactly
  as replayed.
* **Validity (0.872 / 0.850) and `distinct_non_parent_yield` (0.597 / 0.708) are depressed by our
  own defect** and must not be quoted as the rule baselines' chemistry. The direction is the
  conservative one — it understates a control — which is why it is a limitation and not a
  retraction.
* The fix is to apply the reaction to the largest component and reattach the counterions, or to
  compute conservation per reacting component. **Not implemented**: the vocabulary is provisional
  and gated, and changing the applier would invalidate the replay of the shipped streams.

## D.4 — a field that existed and was being thrown away (FIXED)

`rules.Attempt.no_match_kind` records `uncovered` vs `inconsistent` precisely so the D.2 split does
not have to be re-derived; its own docstring says it is there because the split "was re-derived
downstream, by each consumer separately". `writers._RAW_FIELDS` did not list it, so the writer
dropped it: it reached neither the prediction row nor the raw log, and every consumer went back to
re-deriving it from `n_applicable_transforms > 0`. That is why D.2 had to be **reconstructed** for
the shipped stream rather than read off it.

Fixed 2026-12-25: `no_match_kind` is in `_RAW_FIELDS`, and `PredictionStream.accounting()` now
reports `no_match_by_kind` whenever a stream has any `no_match`, with `unlabelled` named rather
than folded into either bucket. Regression test `tests/test_baseline_no_match_kind.py` (7 tests);
4 of them fail on the pre-fix writer, which is what makes them a regression test rather than a
description. The **stored streams are not regenerated** — their raw log still has no
`no_match_kind`, and the reconstruction above is shipped as a documented post-hoc derivation whose
rule the regression test pins against the writer's.

---

## Appendix E — the multi-component application defect: fixed, and worth nothing at the scored level

**Date:** 2026-12-25. **Status:** fix shipped; a consequence of it is escalated and unresolved.

### E.1 The defect

`_apply` ran the reaction on the whole parent and then checked atom conservation against the
whole parent. RDKit's `RunReactants` returns **only the component it matched**, so a salted
parent such as `CCO.Cl` came back as `CCN` — the counterion dropped wholesale — and the
conservation gate found the product short by exactly the counterion's heavy atoms and rejected
a correct edit as `atoms_not_conserved`.

Minimal reproduction, which is the whole bug:

| parent | product | parent heavy | gate expected | verdict |
|---|---|---|---|---|
| `CCO` | `CCN` | 3 | 3 | accepted |
| `CCO.Cl` | `CCN` | 4 | 4 | **rejected** |
| `CCO.[Na+].[Cl-]` | `CCN` | 5 | 5 | **rejected** |

### E.2 The fix

The reacting component is identified from the product's own `react_atom_idx` back-pointers, the
untouched components are carried through verbatim, and conservation is checked **within** the
reacting component. The reaction is still run on the whole molecule, so `RunReactants`'
enumeration — which `site_index` indexes into — is byte-for-byte what it was; running it per
component would permute that enumeration and land the draw on a different site, the exact
failure the surrounding comment warns about. For a single-component parent (46 of 48 queries)
`_react_scope` returns the parent untouched and every line reduces to the original computation;
that no-op property is pinned by its own test, as is the collapse gate's undiminished strength
both inside a single component and inside a salted one.

### E.3 What it recovered: 200 attempts, and no score whatsoever

| | shipped (pre-fix) | with the fix |
|---|---|---|
| `frequent_edit` empty / ok | 203 / 2092 | **103 / 2191** |
| `random_edit` empty / ok | 217 / 2039 | **117 / 2138** |
| residual `no_match` (both) | 420 | **220** |
| the two dead parents | 100 `empty`, 100 `empty` | **98 ok + 2 invalid, 100 ok** |

200 attempts stopped being falsely reported as "the vocabulary offered nothing"; 198 became
valid products. The two parents that were dead for a reason that was entirely ours now produce
chemistry. The remaining 220 are the known fragment-does-not-carry-its-environment limitation
and are correctly rejected.

**And not one reported number moved.** `validity` 0.8717 / 0.8496, `distinct_non_parent_yield`
0.5967 / 0.7075, `diversity`, `median_parent_distance`, and Hit@50 of 8 and 4 are all
**byte-identical**: the two `report.json` files have the same sha256, `75c0c3078aeb`, and an
independent re-score of the fixed predictions reproduces it again.

That identity was itself checked rather than assumed. A planted control — the same evaluator on
a 20-row truncation — returns a different sha, so the evaluator does read the file it is given.

### E.4 Why: the scorer rejects exactly what the fix now produces

`accept_generated` rejects disconnected output by spec §2, and deliberately refuses to strip to
the largest fragment, because "silently repairing a model's output would credit it for a
molecule it did not emit". The 198 recovered products are salts. They move from `empty` to
`invalid`, and `n_valid` — hence every quality column — is unchanged. The fix is correct at the
application layer and worth precisely zero at the scored layer.

### E.5 The consequence, which is NOT ours to settle

The corpus keeps salts: of 246 `pair_rows`, three carry a **disconnected `product_key`**, and
the convention is visibly the authors' own — one parent is a bis-hydrochloride whose published
product is a **mono**-hydrochloride, so the counterion count changes across the pair.

Those three references belong to just two episodes, and in both the count of reachable
references is **zero**:

| episode | references | disconnected | reachable |
|---|---|---|---|
| `930c311e76ffcdd8` | 2 | 2 | **0** |
| `c6b7d8802729db5f` | 1 | 1 | **0** |

A hit on them requires emitting a disconnected molecule, which the spec rejects. So **2 of the
48 problems (4.2%) cannot be scored as a hit by any method, ever**, and they currently sit in
the denominator as guaranteed misses for every arm — the project's own "do not count unsupported
inputs as misses" rule, broken one level down, at the reference rather than the input.

Three options, none of which may be chosen by the person who found it:

1. **Desalt references and generations symmetrically.** Changes every method's scores and
   contradicts spec §2's refusal to repair output.
2. **Mark the two queries unsupported** and hold them out of the denominator, as
   `incremental_clm` is held out — reported explicitly, never as a miss. Matches existing
   practice. Would move every published rate: Hit@50 denominators go 48 → 46.
3. **Leave it and document it.** Costs every arm the same 4.2%, so no ranking changes.

Option 2 matches how this project already treats the unsupported, but all three move or
annotate numbers that are already shipped, so the choice is escalated and **no number in this
appendix has been restated under any of them**. Recorded 2026-12-25; the fix is in, the
denominator question is open.

### E.6 Decision: option 2, forward only — both denominators recorded, nothing overwritten

**Decided by the coordinator 2026-12-25.** The execution order had already ruled on this class
one level up — *"use only recoverable references for the corresponding scored denominator.
Report exclusions. … Do not introduce arbitrary desalting"* — which excludes option 1 in so many
words and option 3 by implication, since "leave it, documented" keeps unreachable references in
the scored denominator. The dev panel was rebuilt on exactly this basis (six papers excluded,
16 of 16 scorable, 99 of 99 references recoverable, per-reference reasons published).

**Correction to the warrant I originally gave.** I justified option 2 as matching
`incremental_clm`'s holdout. That is a **method**-level holdout — the method has no general
pretrained prior and cannot be run at all. At the **query** level there is no baselines
precedent: all five shipped reports carry every query as `status: scored` (48, 48, 48, 96, 96).
Option 2 therefore establishes a query-level holdout in the baselines **for the first time**, and
the real warrant is the order's item 2 and the rebuilt dev panel, not `incremental_clm`. The
vocabulary already exists and was merely unused — `status`, `status_reason`, `maxtan_na` and
`hit_P: None` are all present in the shipped rows, so this populates a field rather than
inventing one.

**Both denominators, side by side. The shipped column is not restated.**

| method | hits@50 | as shipped (n=48) | with the 2 unhittable held out (n=46) |
|---|---|---|---|
| `mol2mol` | 10 | 10/48 = 0.2083 | 10/46 = **0.2174** |
| `frequent_edit` | 8 | 8/48 = 0.1667 | 8/46 = **0.1739** |
| `random_edit` | 4 | 4/48 = 0.0833 | 4/46 = **0.0870** |
| `drugassist` | 1 | 1/48 = 0.0208 | 1/46 = **0.0217** |

Neither held query scored a hit in any of the four streams, which is what "unhittable by
construction" predicts and is the check that it is really the references and not the methods.

**A join that returned the right answer for the wrong reason, caught.** `e2e_mol2mol_v7` names
its queries POSITIONALLY, so the two held `q_<hash>` ids matched **zero** of its rows and the
first pass reported mol2mol's denominator as unchanged at 48 — a plausible number, since a
stream legitimately need not contain every query. Applying `MOL2MOL_QUERY_ID_MAP.json` resolves
them to **`q0014` and `q0022`**, both present, neither a hit. The held-out column above is the
mapped figure. A zero-match join is the standing trap in this project and it reappeared inside
the correction for a different one.

Every arm moves by the same 4.2%, so **no ranking changes** — which is both what makes the
correction safe and what made the defect invisible.

---

## Appendix F — the salt-echo defect in the shipped DrugAssist report

**Date:** 2026-12-25. **Status:** corrected values recorded beside the originals; **not re-run**,
and the shipped report is **not overwritten**.

### F.1 The defect

A model echoing a salt parent's organic body canonicalises to that body alone, which never equals
the disconnected parent's key. The echo therefore scored `ok=True, is_parent_copy=False` — a
valid, **novel** product. On a salt parent the echo-the-input null was invisible.

### F.2 Corrected values

Measured on the shipped stream. `non_parent_yield` counts **unique** non-parent keys, so three
identical echoes remove exactly one unique entry:

| query | parent | as shipped | corrected |
|---|---|---|---|
| `q_0efe3ed093bd53f3` | sodium salt, 2 fragments | 0.42 | **0.40** |
| `q_f2602903d45bf6a4` | dihydrochloride, 3 fragments | 0.14 | **0.12** |

Two percentage points on two of 48 queries. The **1 of 48** headline, the 12 replayed Hit@k
values and the register pair are unaffected: reference matching does not depend on parent-copy
classification.

### F.3 Why it is recorded despite the magnitude

On the dihydrochloride, DrugAssist returned its own input **9 times in 35 parsed attempts — 26%**
(6 echoes of the whole salt, correctly counted; 3 echoes of the organic body, scored novel). That
is the degenerate mode the v8 covalent programmes measured our models falling into, sitting in a
shipped artifact and a third of it labelled novel. The magnitude of the metric correction is not
the finding; the 26% is.

### F.4 I over-counted this at first, by the exact defect under investigation

My own first measurement said **11** body-echoes, not 3 — I compared the largest fragment by
heavy-atom count of each product against the parent's. Seven of those 11 are
`CC(C)C(C)SSC(C)(C)Cl.Cl.O=C(...)`: the parent body **plus a new disulfide fragment**. The parent
body is the largest fragment, so a largest-fragment test calls them echoes. They are not echoes —
the model added a whole separate chemical entity.

The coordinator's 3 is correct and my 11 was wrong, and I reached 11 by using
**largest-fragment-as-the-molecule** — the precise assumption I had been warned about in the same
exchange, after the inference owner had already hit it three times in one morning (by string
length on `[I-]`, by heavy-atom count on tartaric acid, by position on a racemate). Mine is the
fourth instance, committed while verifying a report of the first three. **Size was never the
property that makes something a counterion**, and knowing that sentence is not the same as not
reaching for the proxy.

The 7 are their own finding and are not echoes: a valid, novel-scoring product consisting of the
unchanged input with an unrelated fragment appended. Recorded here rather than folded into either
bucket.
