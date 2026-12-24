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
