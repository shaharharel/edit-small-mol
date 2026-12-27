# DATA_GENERATION_AUDIT.md

**Living record of the CovalentFormer design-reasoning dataset: development, experiments,
validation and production readiness.**

Maintained continuously. Every significant experiment, finding, correction, methodological change
or production decision is recorded here as part of the work that produced it.

---

> ## STANDING PRODUCTION CONSTRAINT
>
> **No external extraction is authorized until the full 100-paper internal pilot has been
> completed, reviewed and explicitly approved.**
>
> The 3,000-paper and 10,000-paper stages are performed by **paid external extractors**, not by
> Claude agents. Everything the contract, checker and task packets do not say explicitly is
> unavailable to them. Agreement between Claude extractors is **not** evidence that human
> extractors will agree.

---

## 0. Executive summary

*Updated 2026-12-19 02:4x IST.*

We are building a corpus of **author-supported medicinal-chemistry design decisions** extracted
from primary literature, to train and evaluate models that propose molecular edits from stated
objectives, mechanistic hypotheses and experimental context.

The previous corpus (**v6cap3**, 14,117 rows, used for every shipped model to date) was audited
this session and found to carry multiple interacting shortcuts. A rebuilt extraction protocol
(**v9**) was designed, piloted on 10 papers with 2 independent extractors each, and 8 pipeline
defects were found and fixed. A 100-paper internal pilot is now building.

| Component | Status | Key number |
|---|---|---|
| Extraction yield | **promising** | 173 broad-tier eligible unique pairs / 10 papers; median 11, mean 21.6 |
| Pair-discovery reproducibility | **moderate** | 60.8% pooled Jaccard, 75.6% F1, 138 shared of 227 union |
| Direction reproducibility | **very encouraging** | 94.2% same direction; **0/111 reversals where both extractors assert a basis** |
| Textual leakage | **encouraging** | 8.6% name an exact modification; 91.4% still need a design decision (per distinct rationale, n=58) |
| Structure-conditioned leakage | **PENDING** | blocked on structure resolution |
| Reasoning informativeness | **needs quantification** | raters report under-specification is the *larger* problem than leakage |
| Molecular consistency | **PENDING** | no valid measurement exists; my automated proxy failed (§5.3) |
| PDF / table integrity | **known defective** | 30% of papers lost the micro sign; image-only SAR tables |

**Current gate:** 100-paper internal pilot (100 papers, 20 with duplicate extraction) must pass the
approval criteria in §8 before external extraction is considered.

**Next actions:** §10.

---

## 1. Research objective

### 1.1 What we are building

A dataset of medicinal-chemistry **design decisions**, each consisting of:

- a **starting molecule** (the design parent) and its experimental context,
- a hierarchy of stated reasoning — **objective → hypothesis → strategy → constraints**,
- the **molecular pair(s)** that implement the decision,
- the **outcome**, including failures.

### 1.2 The four learning tasks

These are *different tasks* and must not be conflated. The distinction drove the entire audit.

| Task | Model input | What it tests |
|---|---|---|
| **Goal-conditioned design** | parent + objective | translate a property goal into a structural change |
| **Hypothesis-conditioned design** | parent + objective + mechanistic hypothesis | translate mechanistic understanding into a design |
| **Strategy-conditioned design** | parent + objective + hypothesis + structural strategy | implement a stated general strategy |
| **Instruction-conditioned editing** | parent + explicit edit | follow a specified transformation (positive control) |

The intended contribution is a model that performs the **second**. The central risk, and the
subject of most of this document, is that a corpus which looks like task 2 is actually task 4.

### 1.3 The guiding principle

> Preserve the authors' chemical reasoning while withholding the specific implementation.

Information that **narrows the solution space through reasoning** is the scientific content and
must be kept. Information that **specifies the solution** is leakage. The distinction, not the
quantity of information, is what matters:

| Rationale | Class | Value |
|---|---|---|
| "Improve metabolic stability" | property objective | high |
| "Prevent oxidation at the aromatic ring" | mechanistic hypothesis | very high |
| "Reduce electron density at the aromatic ring" | physicochemical strategy | very high |
| "Introduce an electron-withdrawing substituent" | structural strategy | high |
| "Introduce fluorine at the para position" | implementation | leakage for tasks 1–3 |

**Optimise for information retained per example, not for information disclosed being minimal.**

---

## 2. Historical extraction versions

| Version | Target | Contract asked for | Corpus | Outcome |
|---|---|---|---|---|
| **v6** | pairs hunted from papers by labellers | design intent | 36,187 episodes / 85,926 pair_changes / 3,277 papers | base for v6cap3 |
| **v6cap3** | v6 + `--max-per-prompt-reason 3` | — | **14,117 rows**, 1,001 papers | **best shipped model to date**; audited and found shortcut-laden |
| **v7** | pre-resolved pairs | design reasoning | 59 papers / 707 pairs | literature reasons about **series** (77.4%), not pairs (11.0%) |
| **v8** | pre-resolved pairs | change description | 34,111 pairs / 3,315 papers | easier task; **not our task** — change description, not design intent |
| **v9** | decisions first, pairs second | reasoning hierarchy + evidence | pilot: 10 papers | **current**; see §7 |

### 2.1 Why v6 → v9

v6cap3's measured defects (all §5):

- **47%** of sampled rationales are product-revealing (text-only protocol, see §5.2 caveat).
- Intent–pair linkage is **37% pair-level**, 63% series-or-weaker.
- **19.1% of episodes carry 64.0% of all pairs** (max 129 pairs on one episode).
- The corpus carries **no episode id**, so episode-balanced sampling is impossible on it.
- `inv_k` reason weighting groups by **raw rationale string**, not episode — record as
  *rationale-balanced*, never *episode-balanced*.

### 2.2 Naming convention

Corpora should be named `<data>_<arm>_cap<N>_w<words>` so the capping is visible in the name.
`cap3` = `--max-per-prompt-reason 3`, applied by the corpus builder
(`build_v6_triplets.py:41-44`), **not** by `cap_rationale_multiplicity.py`. It cut 30,356 → 19,654
resolved pairs.

---

## 3. Experiment index

| ID | Date | Experiment | Verdict |
|---|---|---|---|
| E01 | 2026-12-18 | v6 reason-spray / fan-out concentration | measured |
| E02 | 2026-12-18 | v6 per-pair evidence vs fan-out | **negative** — cap cannot separate spray |
| E03 | 2026-12-18 | `inv_k` weighting audit | defect found |
| E04 | 2026-12-18 | Natural goal-sensitivity controls in v6 | controls exist |
| E05 | 2026-12-18 | Blind 2-stage hierarchy audit, 50 episodes × 2 raters | measured |
| E06 | 2026-12-18 | Hypothesis-marker test | **refuted** prior claim |
| E07 | 2026-12-18 | Semantic diversity panel, 400 items × 4 raters | measured |
| E08 | 2026-12-18 | Leak symmetry / goal-swap viability | **goal-conditioned arm = 0 cells** |
| E09 | 2026-12-18 | Verb-register test | **withdrawn as viability evidence** |
| E10 | 2026-12-19 | Corpus-wide structural audit | clean |
| E11 | 2026-12-19 | Edit magnitude (MCS) | **corrected E11a** |
| E12 | 2026-12-19 | Rationale/product consistency by element claim | **RETRACTED** |
| E13 | 2026-12-19 | Paper-type pre-filter screen | untested |
| E14 | 2026-12-19 | **v9 10-paper pilot, 2 extractors each** | 20/20 clean |
| E15 | 2026-12-19 | Inter-extractor agreement | **corrected E15a** |
| E16 | 2026-12-19 | Direction reversal cross-tab | clean separation |
| E17 | 2026-12-19 | Blinded **text-only** specificity audit, 160 ratings | encouraging |
| E18 | 2026-12-19 | Effective dataset size | measured |
| E19 | *building* | **100-paper internal pilot** | pending |

---

## 4. Experiments: v6 corpus audit

### E01 — Reason-spray and fan-out concentration
**Date** 2026-12-18 · **Motivation** ensure we are not extracting one reason and spraying it over
many unrelated pairs · **Method** group `pair_changes` by episode over the full v6 corpus ·
**Sample** 36,187 episodes / 85,926 pair_changes / 3,277 papers.

**Results**

| | value |
|---|---|
| pair_changes carrying a `change_quote` naming one of their own labels | **94.9%** |
| median pairs per episode | 1 |
| mean | 2.37 |
| max | **129** |
| episodes carrying 64.0% of all pairs | **19.1%** |

**Interpretation** Per-pair evidence was *not* the leak. The leak is **concentration**.
**Decision** Do not cap; record linkage per pair instead (→ E02).

### E02 — Does per-pair evidence degrade with fan-out?
**Hypothesis** high-fan-out episodes have weaker per-pair evidence, so a cap separates spray from
genuine one-to-many exploration.

| pairs in episode | per-pair evidence rate | regex-detectable rule-1 leakage |
|---|---|---|
| 1 | 93.2% | 5.4% |
| 2–3 | 96.1% | — |
| 4–8 | 96.6% | — |
| 9–20 | 96.3% | — |
| 21+ | 90.8% | **0.0%** |

**Result — NEGATIVE.** Evidence is flat across fan-out, and detectable leakage *falls*. A cap
cannot do the job it was introduced for.
**Limitation** the regex flags only **3.8%** of 5,848 distinct rationales, so it is a weak detector
(this became important in E07 — see the 65%-vs-3.8% discrepancy).
**Decision** **Cap removed.** Replaced by `intent_pair_link` recorded per pair.

### E03 — `inv_k` weighting audit
`mult = Counter(r.get('sentence') ...)` at `train_sft.py:823`; `k = multiplicity.get(r.get('sentence'), 1)`
at line 274.

| | value |
|---|---|
| distinct rationale strings | 5,848 |
| strings spanning multiple papers | **0** |
| punctuation-only splits | 0 |
| mean k | **2.41** (code help text claims 7.73) |
| corpus fields | `analogue_smiles, doc_id, input_smiles, intent_class, pair, sentence, split` |

**Defect** grouping is by **raw rationale string**, not episode; the corpus carries **no episode
id**, so episode-balanced sampling is *impossible* on v6.
**Decision** `episode_id` became a required v9 field. All v6 weighting is **rationale-balanced**.

### E04 — Natural goal-sensitivity controls
| | value |
|---|---|
| distinct parents | 6,438 |
| parents with ≥2 distinct rationales | **1,762 (27.4%)**, covering 57.1% of rows |
| max goals on one parent | 18 |
| (parent, goal) cells with ≥2 products | 2,711 of 9,695 |
| max products in one cell | **44** |
| cells spanning papers | **0** |
| cells with ≥10 products | 14 |
| rationale strings distinct | 41.4%; top-10 strings = 2.7% of rows |
| bare "improve \<endpoint\>" rationales | **0.0%** (literal phrasing only — weak test) |

**The 44-product cell, reconciled:** one paper (doc 14781), one rationale — *"systematically vary
small substituents at every available position…"* — a **substituent scan**, not a design
hypothesis.

### E05 — Blind two-stage hierarchy audit
**Protocol** [`AUDIT_PROTOCOL.md`](AUDIT_PROTOCOL.md) · **Builder**
[`build_audit_packets.py`](build_audit_packets.py) · **Scorer** [`score_audit.py`](score_audit.py) ·
**Data** `data/v9_audit/`

**Sampling** 50 episodes, 10 per fan-out stratum `[1, 2–3, 4–8, 9–20, 21+]`, 2 independent raters
each = **100 ratings**. Stage A identifies an episode **only by its compound pairs**; linkage pairs
drawn uniformly at random. Corpus reweighting via `SAMPLING.json`.

**Level availability**

| level | corpus-weighted | unweighted |
|---|---|---|
| objective | 98% | 99% |
| **hypothesis** | **51%** | 52% |
| strategy | 86% (distinct 78%) | 91% |
| constraints | 64% | — |
| all three | — | 52% |
| objective + strategy only | — | 39% |
| objective only | — | 8% |

**Inter-rater κ** hypothesis **0.84**, strategy **0.88**, constraints 0.59, objective 98% exact
with κ = 0.00 (degenerate at ceiling).

**Linkage by fan-out** (explicit + paragraph): 55% → 66% → 41% → 27% → **22%**.
Overall **37% pair-level / 63% series-or-weaker**; `unsupported` 1%, `inferred` 0%.
**n = 157 unique pairs clustered in 50 episodes** (not 312 — see C04).

**`intent_class`** 71 author_stated_intent / 18 author_interpretation / 11 unclear.

**Limitation** Stage B leakage ratings are **contaminated**: the same agent did Stage A and Stage B
and therefore knew the products when judging leakage (see C05).

### E06 — Hypothesis-marker test
**Hypothesis under test** hypotheses exist only where authors explicitly label them.

| | value |
|---|---|
| filled hypothesis quotes containing an explicit marker | **21%** |
| **null**-hypothesis papers containing a marker anyway | **35%** |

**Result — REFUTES the premise.** Absence of a marker does not explain absence of a hypothesis.

### E07 — Semantic diversity panel
**Builder** [`build_goalswap_bench.py`](build_goalswap_bench.py) · **Data** `data/v9_semantic/`
**Sample** 400 disjoint items / **800 slots** / 4 raters.

| measure | value |
|---|---|
| `structurally_informative` | 52.4% |
| `product_revealing` | 47.0% |
| **`goal_only`** | **5 slots = 0.6%** |

per-rater product-revealing 46/47/41/54%; per-rater goal_only 1/1/1/2.

**Semantic relations**

| relation | n | % |
|---|---|---|
| different objectives | 183 | 45.8% |
| **same objective, different hypotheses** | **126** | **31.5%** |
| different objectives, same modification type | 69 | 17.3% |
| paraphrase | 15 | 3.8% |
| conflicting | 7 | 1.8% |

**The 31.5% is the most scientifically valuable finding in the v6 audit**: it permits an experiment
holding molecule, context and objective fixed while varying only the mechanistic hypothesis —
`P(x'|x,g,h₁)` vs `P(x'|x,g,h₂)` — which a property-conditioned model cannot distinguish.
*Not yet established:* that those hypotheses are independently supported, genuinely different, and
predictive without revealing.

**Limitation (important)** Raters saw **both products**, so this is *"can the sentence distinguish
two candidates"*, not *"how constrained is the design space"*. The 0.6% is **withdrawn** as an
estimate of goal-only prevalence (C03). Selection bias also applies: the 400 slots come from
multi-rationale parents, not a random sample of v6.

### E08 — Leak symmetry and goal-swap viability
**3×3 contingency of arm classifications (n = 400 items)**

| ↓leak_1 / leak_2→ | goal_only | structurally_informative | product_revealing |
|---|---|---|---|
| goal_only | 0 | 2 | 0 |
| structurally_informative | 2 | **124** | 81 |
| product_revealing | 1 | 86 | **104** |

Reconciles the 376 product-revealing slots: 104×2 + 168 = 376. The 4-slot gap in the earlier
reading is `goal_only`-vs-`structurally_informative` asymmetry, not PR-vs-SI.

| symmetry class | n | % |
|---|---|---|
| **asymmetric** | 172 | **43%** |
| matched structurally informative | 124 | 31% |
| matched product-revealing | 104 | 26% |

**Why the paired Δ metric fails.** `Δ = s(x,g₁,x₁′)+s(x,g₂,x₂′)−s(x,g₁,x₂′)−s(x,g₂,x₁′)` cancels
additive product preferences but **not goal-specificity asymmetry**: if g₁ names the group present
in x₁′ and g₂ names nothing, Δ goes positive by transcription alone. 43% of cells have that shape.
Leak-matching must be an **inclusion criterion**, not a stratification.

**Task decomposition (projection from the sample, not a built benchmark)**

| task | usable cells |
|---|---|
| goal-conditioned design | **0** |
| strategy-conditioned design | ~1,951 |
| instruction-conditioned editing | ~1,637 |

**Decision** Full goal-swap GPU run **deferred** until after the v9 pilot, so the clean
goal-conditioned arm and the strategy arm can be measured on the same parents. 6,295 quadruples
preserved at `data/v9_goalswap/quadruples.jsonl` (1,677 parents, 707 papers, 199 same-endpoint
cells; dropped 94 near-duplicate-goal and 92 no-unique-product).

**Also found** the 625 chemist-panel-rated rationales have **zero** overlap with v6cap3's 5,848 —
the designbench was built from papers deliberately untouched by v6cap3, so old labels cannot
stratify this benchmark.

### E09 — Verb-register test *(withdrawn as viability evidence)*
Every objective appears in both open and structurally-explicit registers (activity 11%/33%,
potency 14%/28%, affinity 12%/29%, selectivity 15%/36%, solubility 32%/11%, stability 33%/24%;
overall neither 44%, open 34%, leaky 15%, both 7%).

**Originally reported as** "leakage is a property of the elicited sentence, not of the chemistry,
so v9 is viable."
**Withdrawn.** Finding both registers *across papers* does not establish that a *given* leaky
rationale can be rewritten faithfully. The correct experiment is same-example rewrite feasibility
(§9.4). Not re-run.

---

## 5. Experiments: molecular and structural integrity

### E10 — Corpus-wide structural audit
**Data** `data/v8/leak_v6cap3.jsonl`, **n = 14,117 parseable pairs** (0 unparseable).

| transformation | n | % |
|---|---|---|
| identical including stereo | 0 | 0.00% |
| multi-fragment (salt / mixture) | 0 | 0.00% |
| racemate → enantiomer (stereo gained) | 88 | 0.62% |
| enantiomer → racemate (stereo lost) | 8 | 0.06% |
| stereo swapped (epimer / anomer) | 260 | 1.84% |
| **duplicate inverse pairs (A→B and B→A both present)** | **103** | **0.73%** |

**Interpretation** The corpus is clean on representation artifacts. Stereochemical transformations
total **2.52%** and are *candidates for contextual validation, not automatic discards* — a
deliberate stereochemical probe is legitimate design. The 103 inverse pairs are genuine direction
ambiguity.
**Status** `relationship_type` added to the v9 schema to separate `design_analogue`,
`sar_comparison`, `synthetic_relationship`, `isolation_or_resolution`, `representation_variant`.

### E11a — Edit magnitude *(corrects E11)*
**Method** MCS via `rdFMCS.FindMCS(ringMatchesRingOnly=True, timeout=5)`, n = 779 sampled
(21 MCS failures).

| metric | median | mean | p90 |
|---|---|---|---|
| **changed atoms** (outside MCS, both sides) | **3** | 5.5 | **15** |
| net heavy-atom change *(the wrong metric)* | 1 | 1.9 | — |

| changed atoms | share |
|---|---|
| 0 | 4.9% |
| 1–2 | 44.0% |
| 3–5 | 21.7% |
| 6–10 | 13.6% |
| **>10** | **15.8%** |

MCS coverage of the larger molecule: median 0.93, **p10 0.70**. Edit regions: median 1, >1 region
in only 9%.

**See C02** for the correction. The corpus is a **mixture** of local optimisation and substantial
restructuring. ~16% of rows would be mishandled by a framework assuming single-site matched-pair
edits, and that fraction was invisible under net-size change.

### E12 — Rationale/product consistency *(RETRACTED — see C06)*
**Method attempted** for rationales naming exactly one of {F, Cl, Br, I, N, O, S}, require the
product to *gain* that element. 1,821 rows had an unambiguous single-element claim.

**Reported** 61.2% mismatch.
**RETRACTED.** The detector assumed *"mentions element X" ⇒ "product gains X"*, false for:

| reason the flag fired | n | % of 1,114 |
|---|---|---|
| unexplained (candidate real mismatch) | 621 | 56% |
| **probe/removal phrasing** (element is in the *parent*) | 300 | 27% |
| element genuinely removed (direction, not mismatch) | 105 | 9% |
| **enumerated alternatives** (this pair took a different option) | 88 | 8% |

Example false positives: *"Investigate the importance of the central pyridine nitrogen using phenyl
and N-oxide analogues"*; *"Compare oxo, chloro, and amino functions at the 6-position."*

The downstream inference ("57% have another molecule in the same paper satisfying the claim →
wrong-product assignment") was computed over the contaminated flag set and **also falls**.

**Status** **Molecular consistency remains unmeasured.** Chemist raters independently reported
3–6% contradictory rows (the "replace C7 carbon with nitrogen" / C7-fluoro case appears in two
raters' lists). The 621 unexplained rows are **4.4%** of the corpus, which brackets that range by a
route not trustworthy enough to count as corroboration.
**Required** an `edit_consistency` validator receiving **both structures plus source evidence** and
applying chemical judgement:
`"edit_consistency": "consistent | partially_consistent | contradictory | unverifiable"`.

### E13 — Paper-type pre-filter
**Screen** synthesis-section presence, over 3,279 papers with body text.

| class | n | % |
|---|---|---|
| has synthesis | 2,637 | 80.4% |
| no synthesis section detected | 391 | 11.9% |
| QSAR / ML / screening, no synthesis | 173 | 5.3% |
| review, no synthesis | 42 | 1.3% |
| compounds from literature, no synthesis | 36 | 1.1% |
| **cannot or likely cannot contain a design decision** | **642** | **19.6%** |

On the 4 papers then drawn it separated perfectly (flagged all 3 zero-yield, passed the one that
gave 11 pairs) — **but the test set was skewed by my own selection (C07), so 19.6% is untested, not
validated.** A later paper-type classifier using first-person markers was **abandoned** (C08).

---

## 6. Experiments: the v9 pilot

### E14 — 10-paper independent pilot
**Date** 2026-12-19 · **Contract** [`CONTRACT.md`](CONTRACT.md) · **Checker**
[`check_my_submission.py`](check_my_submission.py) · **Tasks** `data/v9_extraction/tasks/` ·
**Submissions** `data/v9_pilot/out/` (20 files)

**Design** 10 papers × **2 independent extractors** (`pNa`, `pNb`), no predefined pairs, parents,
directions or episodes. Extractors read the contract and the task only, were told not to read each
other's output, and self-validated with the checker.

**Paper selection — biased, see C07.** I preferred table-rich papers; QSAR papers are table-rich
because they carry large descriptor tables. Of 10 papers, **3 are reviews** (doc_116195,
doc_120426, doc_97714) and **3 are QSAR/CoMFA re-analyses** (doc_55596, doc_46926, doc_13199).

**Per-paper results (deduplicated on normalised `(before, after)` within paper)**

| paper | raters | episodes | unique pairs | broad-eligible | direction ok |
|---|---|---|---|---|---|
| doc_12131 | 2 | 8 | 62 | **57** | 44 |
| doc_114222 | 2 | 10 | 49 | **48** | 48 |
| doc_113329 | 2 | 11 | 53 | **46** | 45 |
| doc_116195 | 2 | 13 | 21 | 17 | 6 |
| doc_120426 | 2 | 3 | 5 | 5 | 1 |
| doc_123015 | 2 | — | — | — | — |
| doc_97714 | 2 | — | — | — | — |
| doc_13199 | 2 | 4 | 6 | **0** | 0 |
| doc_46926 | 2 | 3 | 0 | 0 | 0 |
| doc_55596 | 2 | 0 | 0 | 0 | 0 |

**Eligibility tiers**

| tier | definition | pairs |
|---|---|---|
| **strict** | `parent_basis ∈ {explicit_reference, stated_series_parent}` ∧ `direction_basis = explicit_design_progression` ∧ `intent_pair_link = explicit` | **31** |
| **broad** | + `sar_comparator`, + `contextual_progression`/`undirected_comparison`, + `paragraph_context`/`series_context`/`inferred` | **173** unique |

mean **21.6**, median **11.0** eligible pairs per paper.
**Concentration: 3 papers contribute 151 of 173 (87.3%).** Three papers yield **zero**, so the
distribution is bimodal — a pre-filter governs yield more than extraction depth does.

**Field distributions (233 raw pairs before dedup)**

| field | distribution |
|---|---|
| `parent_basis` | stated_series_parent 83 · sar_comparator 72 · explicit_reference 52 · unknown 23 · **structural_inference 3** |
| `direction_basis` | contextual_progression 120 · explicit_design_progression 49 · undirected_comparison 44 · unknown 20 |
| `intent_pair_link` | series_context 100 · **explicit 87** · paragraph_context 31 · inferred 10 · unsupported 5 |

Only **3 of 233** pairs rest on `structural_inference`, the category the contract forbids.

**The decisive qualitative result.** On doc_13199 both extractors independently identified the
paper's only genuine design decision (the paracyclophane P1′/P3′ linkage) and **both returned it
with zero pairs**, for the same reason: no parent is named, the compounds are compared only to
"the members of the training set" collectively, and the one compound in every figure is the
docking template. Both also independently checked the activities and found the authors' own
P2-bulk guideline **fails on 3 of 4 pairs**. On doc_55596 and doc_46926 both returned **0
episodes** — correctly, these papers synthesise nothing.

**That is the contract working: honest nulls instead of invented intent.**

**Critical limitation.** All 20 submissions were produced against a checker that changed underneath
them — **8 defects were fixed while the extractors were running** (§6.2). The pilot did its job
(finding those defects) but its yield and agreement figures measure a moving target. **A frozen
re-run is required** for a clean baseline.

### E14.1 — The defects were anti-correlated with pair quality

**16 episodes across the 10 papers are pairless because of a checker or label defect**, and they
are disproportionately the *best-evidenced* decisions. From the extractors' own notes:

- doc_113329: *"The three pairs the paper explicitly ties to this programme objective all have
  WM-8014 as the parent"* — 3→55, 3→80, 3→133, the headline decision, blocked by label `3; WM-8014`.
- doc_116195: *"This is one of only two explicit 'motivated the design' statements in the paper"*.
- doc_123015: *"A clean objective and hypothesis with a pair I cannot record, and the reason is the
  label"* — `3R,4S-102b`.
- doc_123015 ep0/ep15: parents are marketed drugs the review numbers 1, 108, 109, absent from
  `compound_labels`.

**Mechanism** the strongest pairs are tied to *named lead compounds*, and named leads carry house
codes (`WM-8014`, `CTX-0124143`, `CIP-36`) or stereodescriptors — exactly the strings the
range/plural regex rejected. **Both yield and quality figures are biased downward, hardest against
the records we most want.**

### E15a — Inter-extractor agreement *(corrects E15, see C09)*

**Method** canonicalise each pair to an **unordered** `frozenset` of normalised labels, then
intersect and union consistently.

| paper | A | B | shared | union | Jaccard |
|---|---|---|---|---|---|
| doc_114222 | 46 | 46 | 43 | 49 | **0.878** |
| doc_120426 | 7 | 6 | 6 | 7 | 0.857 |
| doc_116195 | 16 | 11 | 11 | 16 | 0.688 |
| doc_12131 | 43 | 53 | 37 | 59 | 0.627 |
| doc_13199 | 5 | 4 | 3 | 6 | 0.500 |
| doc_113329 | 30 | 53 | 26 | 57 | 0.456 |
| doc_97714 | 4 | 6 | 3 | 7 | 0.429 |
| doc_123015 | 17 | 18 | 9 | 26 | 0.346 |
| doc_46926 | 0 | 0 | — | — | *exact agreement on zero* |
| doc_55596 | 0 | 0 | — | — | *exact agreement on zero* |

| metric | value |
|---|---|
| A pairs / B pairs | 168 / 197 |
| shared | **138** |
| union | **227** |
| **pooled Jaccard** | **60.8%** |
| mean per-paper Jaccard (non-empty, n=8) | **59.8%** |
| **pair-level F1** | **75.6%** |
| non-shared | 89 |

**Nesting vs divergence** 2 of 8 paired papers nest (doc_116195: p1b's 11 pairs are a *complete
subset* of p1a's 16; doc_120426 likewise) — depth, not conflict. The other **6 genuinely diverge**.

**Decision** Exhaustive-extraction instruction **rejected** (C10). Precision over recall: with 138
pairs in the intersection alone (13.8/paper) there is no yield pressure forcing the trade, and an
exhaustiveness instruction reintroduces rationale propagation.

**Not yet measured** semantic agreement on the 138 shared pairs (objective, hypothesis, direction
basis, linkage, decision type, values) and **episode-level agreement independent of pair
selection**. Two extractors may identify the same decision and pick different series
representatives — far less concerning than contradictory reasoning on the same modification.
A validated sample of the 89 non-shared pairs is also outstanding.

### E16 — Direction reversal cross-tab

| | value |
|---|---|
| shared pairs (direction-agnostic) | 138 |
| same direction | **130 (94.2%)** |
| reversed | **8 (5.8%)** |

**Cross-tabulated against `direction_basis` strength**

| | both extractors assert a direction | at least one weak/unknown |
|---|---|---|
| same | **111** | 19 |
| **reversed** | **0** | **8** |

**0/111 (0.0%)** reversals where both assert `explicit_design_progression` or
`contextual_progression`; **8/27 (29.6%)** where at least one is weak.

**Interpretation** Contradictory supervision is **fully predicted by the metadata**. A downstream
filter on `direction_basis` removes it with no manual adjudication. The 5.8% is a property of the
broad tier, not of the extraction. The 8 reversals cluster in three episodes already labelled
`undirected_comparison`.

### E17 — Blinded **text-only** specificity audit

**Framing (per reviewer):** this is a **text-only specificity audit**, *not* the molecule-conditioned
leakage assessment. Raters received the parent **label** (e.g. "compound 17"), which carries
essentially no chemical information; they judged the specificity of the *text*. Reasoning levels
were also shown **simultaneously**, which can bias assessment of the objective alone.

**Design** 160 items / 4 raters × 40, built by stratified shuffle from 292 eligible episode-pairs.
Raters received `objective`, `hypothesis`, `strategy`, `constraints`, `parent_label` — **no
product, no paper, no document id** — and were instructed not to read the pilot outputs.
**Data** `data/v9_leak/`

| measure | all 160 ratings | **per distinct rationale (n=58)** |
|---|---|---|
| names an exact modification | 6.9% | **8.6%** |
| leaks at no level | 84.4% | **79.3%** |
| many plausible solutions | 71.2% | 60.3% |
| **one** plausible solution | 3.8% | **6.9%** |
| requires a real design decision | 92.5% | **91.4%** |
| site pinned exactly | 47.5% | **51.7%** |
| **group pinned exactly** | 5.0% | **8.6%** |

**Denominator correction** 160 ratings rest on only **58 distinct rationale texts** (2.8 ratings
per text). Three raters flagged this independently (one 9-item cluster, two 5-item clusters, one
6-item cluster of the same "4e ring scan" text). *Always report the per-rationale denominator.*

**Where leakage lives, when it does:** strategy 10 · hypothesis 9 · objective 4 · constraints 2.
Strategy is where a writer slips from *why* into *do this*.

**Finding: the characteristic shape is site-specific, group-open** — the text says *where* (51.7%)
and almost never *what* (8.6%). All four raters described this independently. That is narrowing,
not leakage.

**Finding: leak by reference — a mode no automated check can catch.** Two raters isolated it:
*"carry over the substitution at the same ring position that already raised activity"*;
*"combine the two substitution patterns that each helped on their own."* These contain **no
chemical noun**, so they score as fully non-specific, yet a reader holding the earlier series
transcribes rather than designs. Rater-4: *"invisible to any metric that looks for chemical nouns."*
4 items across 2 raters. **Every regex leak detector we have or could build is blind to this by
construction.**
→ **Decision:** contract rule **3b** added (§7.3).

**Finding: under-specification is the larger problem than leakage.** Rater-2: *"roughly 6–8 of 40
sit at the vague end versus 3 clear leaks."* Worst cases: positions referenced but never
reproduced; hypotheses saying only *"changing the substitution alters the kinetics of the
ligand–receptor interaction"* — which states that an experiment happened, not a direction. This is
the over-correction risk, now measured.

**Do not compare 8.6% against v6's 47%** (C11): different protocols, different populations. The
comparison requires both corpora through the same blinded, structure-conditioned assessment on
matched examples.

### E18 — Effective dataset size
*(10-paper pilot, both extractors pooled)*

| unit | count |
|---|---|
| unique papers | 10 |
| unique design episodes | 153 |
| **unique reasoning statements** | **130** |
| unique parent–reasoning combinations | 174 |
| unique molecular pairs | 227 |
| raw rows (pairs × raters) | 367 |

**2.8 rows per unique reasoning statement.** Rationales are **episode-level** while pairs are many,
so an episode with nine pairs repeats one rationale nine times. Episode-balanced sampling must key
on the **130 reasoning statements**, not the 367 rows. v6's `inv_k` balanced *strings*; keying on
rows would repeat that error.

**Always report all six denominators.**

---

## 7. Current extraction methodology (frozen)

### 7.1 Schema

Frozen as of 2026-12-19. **No further expansion** without a material data-integrity finding.

```
episode:
  episode_id
  objective   { text, quote }        nullable
  hypothesis  { text, quote }        nullable
  strategy    { text, quote }        nullable
  constraints [{ text, quote }]
  distinct_from_above
  intent_class      author_stated_intent | author_interpretation | unclear
  decision_type     property_optimization | mechanistic_probe | exploratory_sar |
                    synthetic_feasibility | other | unclear
  relationship_type design_analogue | sar_comparison | synthetic_relationship |
                    isolation_or_resolution | representation_variant | unclear
  hypothesis_role   design_motivation | prior_knowledge_applied | post_hoc_explanation |
                    background_only | unclear
  parent_basis      explicit_reference | stated_series_parent | sar_comparator |
                    structural_inference | unknown
  direction_basis   explicit_design_progression | contextual_progression |
                    undirected_comparison | unknown
  synthesis_status  synthesized | proposed | unclear
  pair_changes[]:
    before, after, change_quote, figure_scope
    pair_source      prose | table        (+ table_ref required when table)
    pair_evidence    prose_names_pair | table_row | series_member
    intent_pair_link explicit | paragraph_context | series_context | inferred | unsupported
                     (+ intent_pair_link_quote for explicit/paragraph)
    before_inferred, assignment_by_order
    outcomes[]:      endpoint, value_before, value_after, fold_change, unit_suspect,
                     observed_direction, desired_direction, objective_met, objective_met_basis
  no_change_reason   required when pair_changes is empty
```

### 7.2 The leading instruction

> Never infer a design objective from the structural difference between two compounds, or from
> their measured outcomes. If the authors describe what they made, or what happened, without
> stating why they pursued it, leave the design objective `null`. Do not convert a retrospective
> explanation into an intention.

### 7.3 Key conventions

- **Rule 3b (reference leakage, from E17):** every reasoning statement must be independently
  interpretable given the starting molecule and supplied context. References to previous
  modifications, compound numbers or substitution patterns require their scientific rationale to be
  stated, or the level is `null`.
- **Rule 10b (decisions first):** find the decisions the authors state, *then* which compounds
  implement each, *then* parent and direction. Never start from pairs of similar molecules.
  Decisions with no parent, no hypothesis, or no pair are all valid records.
- **`parent_basis` / `direction_basis` prohibition:** compound numbering, table order and structural
  similarity are **never** evidence of direction. Distinguish the **design parent** from the
  **synthetic precursor**.
- **`observed_direction` is the direction of the NUMBER** (IC50 100→20 nM = `decrease`).
  `desired_direction` comes only from the authors' stated goal — raising an off-target IC50 is a
  success. Fold-change-only reports keep `fold_change` and null the values.
- **`unit_suspect`:** where a paper shows no micro sign yet quotes mM, record as printed, flag, and
  never convert. Direction and fold-change survive; absolute values do not — *and only if both
  measurements share the corruption*.
- **Rule 8 scope:** outcome language is banned from the **model input** (objective / hypothesis /
  strategy). `change_quote` is provenance, so outcome language there is a **warning**, not an error.

### 7.4 Eligibility tiers (downstream filter, not an extraction change)

The schema records *what the evidence is* separately from *whether we accept it*, so tiering is a
pure downstream filter and needs no re-extraction.

| category | treatment |
|---|---|
| too vague to guide | downweight or exclude |
| **informative, solution-open** | **primary training data** |
| constrained but requiring chemical reasoning | strategy-conditioned training |
| deterministic or product-revealing | instruction-following only |

**Key metric going forward: % of informative, non-deterministic examples** — not leakage alone.

Strict tier → evaluation. Broad tier + confidence weights → training.
Strict on three things only: (1) rationale grounded in the paper, (2) pair correct and consistent
with the rationale, (3) input does not give away the product for the goal-conditioned task.

### 7.5 Validation architecture — information visibility

**Different validation tasks require different information.** This is the generalisation of most
errors in §C.

| stage | paper | parent | product | extracted reasoning |
|---|:-:|:-:|:-:|:-:|
| decision discovery | ✓ | no predefined parent | no predefined product | — |
| evidence verification | ✓ | ✓ | ✓ | ✓ |
| molecular consistency | ✓ | ✓ | ✓ | ✓ |
| **leakage validation** | — | **✓ (structure)** | **—** | ✓ |
| semantic relationship | — | ✓ | — | both rationales |
| goal-swap evaluation | — | ✓ | both candidates | both rationales |

| validator input | question actually answered |
|---|---|
| rationale alone | does the sentence describe a modification? |
| parent + rationale | how strongly does it constrain the design space? |
| parent + rationale + two products | can it distinguish two candidates? |
| parent + rationale + paper | does it reveal a known historical decision? |

---

## 8. Production-readiness gates

### 8.1 Remaining 10-paper validations

| priority | validation | status |
|---|---|---|
| 1 | Blinded **structure-conditioned** leakage, levels revealed progressively | **BLOCKED** on structure resolution |
| 1b | Blinded text-only specificity | **done** (E17) |
| 2 | Semantic agreement on the 138 shared pairs + episode-level agreement | not started |
| 3 | Molecular consistency (`edit_consistency`) and direction | direction **done** (E16); consistency **not started** |
| 4 | PDF, table, unit and compound-label integrity | diagnosed, **not fixed** |
| 5 | Non-shared pair quality assessment (89 pairs) | not started |
| 6 | Frozen 10-paper re-run for a clean baseline | not started |

### 8.2 100-paper internal pilot (E19 — building)

100 papers randomly selected from the production population, **20 with independent duplicate
extraction**. Tasks building at `data/v9_pilot100/tasks/`.

**Approval criteria**

| metric | target |
|---|---|
| usable training pairs per paper | ≥3 desirable, ≥2 acceptable |
| correct molecular identity | ≥98% |
| rationale supported by source | ≥90% |
| correct intent–pair association | ≥90% |
| goal-conditioned inputs without product giveaway | ≥90% |
| correct numerical outcomes and units | ≥95% |
| contradictory rationale–product mappings | ≤3% |
| mechanistic hypothesis availability | measure, no threshold |

Aggregate metrics are **not sufficient**: episode diversity, yield concentration, failed design
attempts, direction reliability and representative examples are reviewed manually.

### 8.3 Subsequent stages

| stage | gate |
|---|---|
| 3,000 papers (**external extractors**) | **requires explicit approval of the 100-paper results** |
| 10,000 papers | separate assessment of the 3,000-paper dataset |

---

## 9. Open scientific questions

1. **Incremental value of reasoning.** Measure `Δ_goal = P(x,c,g) − P(x,c)`,
   `Δ_hypothesis = P(x,c,g,h) − P(x,c,g)`, `Δ_strategy = P(x,c,g,h,s) − P(x,c,g,h)` on the *same*
   examples, candidates and protocol. Retrieval establishes the conditioning signal; generation and
   experimental outcome establish design utility.
2. **The 31.5% hypothesis-contrast experiment** (E07) — hold molecule, context and objective fixed,
   vary only the mechanistic hypothesis. Candidate for the central experiment of the paper.
   Needs independent source verification first.
3. **Strategy-conditioned goal-swap** on ~1,951 leak-matched cells (E08), with benchmark difficulty
   levels 1–5 (same parent → same specificity → same region → same objective → same edit magnitude)
   and a **site-matching baseline** to measure how much is explained by localisation alone.
4. **Same-example rewrite feasibility** (replaces E09): take 100 existing rationales stratified by
   leakage class, return to the source papers, and measure recoverability, rewrite feasibility,
   information preservation, attribution, blinded leakage and utility against matched alternatives.
5. **Extraction recall** — decisions found by both extractors, by one only, and valid decisions
   missed by both (independent expert review). *Evaluate episode discovery before episode attributes.*
6. **Review deduplication** — a decision extracted from a review and from its original paper would
   appear twice across a train/eval split. Record the original reference; deduplicate pairs across
   papers before splitting.
7. **Stratified checkpoint evaluation** — score existing checkpoints by leakage class
   (explicit-product / near-deterministic / clean) as a mixture of reasoning and instruction
   supervision. Potentially a strong methodological result: is apparent performance driven by
   trivial transformations and explicit instructions?

### 9.1 Potential contributions

1. A **dataset** of experimentally grounded, author-supported medicinal-chemistry decisions.
2. A **benchmark** distinguishing genuine goal-conditioned design from structural instruction
   following.
3. A **model** that proposes molecular edits from objectives, mechanistic hypotheses and
   experimental context.

The quality of (1) and (2) bounds how convincing (3) can be. **v6 is preserved permanently as a
versioned baseline** — it may become a compelling demonstration of how apparently reasonable
molecular-design datasets contain multiple interacting shortcuts.

---

## 10. Current status and next actions

**Now running**
- 100-paper task build → `data/v9_pilot100/tasks/`
- Machine A: `v6R_fromcap3` training, step ~550/12,944, ~28 h remaining
- Machine B: ZAP70 `programme_v6cap3` generation (mol1 complete, 3 arms × 1,024)

**Immediate**
1. Finish the 100-paper build; draw the 100 + 20 duplicates; dispatch extraction.
2. Semantic agreement on the 138 shared pairs + episode-level agreement.
3. Structure resolution (ChEMBL `compound_key` lookup) → unblocks structure-conditioned leakage and
   `edit_consistency`.
4. Frozen 10-paper re-run.
5. PDF/table prepare-time pass: render table images, repair the micro sign, fix `compound_labels`
   dropping unnumbered analogues.

**Deferred**
- Full goal-swap GPU run (after the v9 pilot).
- `newv6cap3` training; ZAP70 structural scoring and docking (docking protocol needs validation
  against reference ligands first; 4K2R is 3.0 Å, autoinhibited, D461N kinase-dead — 1U59 is a
  complementary reference).

---

---

## E19 — 100-paper internal pilot (v9 contract): 97 primary extractions COMPLETE

**Date** 2026-12-19. **Status** primary extraction COMPLETE (97 of 97); 7 duplicate batches
(20 papers) running under the frozen contract; agreement scoring pending.

**Motivation.** The standing production constraint requires a full internal pilot before any
external extraction is authorized. The 10-paper pilot (E13) was too small to estimate yield,
level occupancy or the distribution of linkage evidence, and its paper selection was biased by
me (see C07).

**Method.** 97 packets built by `build_v9_tasks.py` from `~/Documents/first_100`. Each paper
extracted by an independent agent reading `CONTRACT.md` in full, with no access to other agents'
output or to `ANSWER_KEY_DO_NOT_SHIP.json`. Every submission self-validated against
`check_my_submission.py`. 20 papers additionally assigned to a second extractor for agreement
(pending).

### Results (67 papers)

| quantity | value |
|---|---|
| episodes | 496 |
| pairs | 1,734 (25.9 per paper) |
| zero-pair papers | 16 (24%) |

Reasoning-level occupancy, per episode:

| level | 67 papers | **97 papers** |
|---|---|---|
| objective | 65% | **498 (65%)** |
| hypothesis | 51% | **395 (51%)** |
| strategy | 15% | **119 (15%)** |
| constraints | 24% | **187 (24%)** |
| no level at all | 18% | **135 (18%)** |

`intent_pair_link`, per pair (n=1,734):

| value | 67 papers | **97 papers (n=2,770)** |
|---|---|---|
| series_context | 51% | **1,531 (55%)** |
| paragraph_context | 17% | **455 (16%)** |
| explicit | 15% | **415 (15%)** |
| unsupported | 16% | **346 (12%)** |
| inferred | 1% | **23 (1%)** |

### Reason reuse and the cap question (measured on the final 97)

2,770 pairs rest on 539 pair-bearing reasoning statements: **0.20 reasons per pair**, i.e. each
reason is reused ~5x. The reuse is highly concentrated:

| | share of corpus |
|---|---|
| top 1 paper (doc_16893) | 298 pairs, **11%** |
| top 10 papers | **45%** |
| 22 episodes with >=20 pairs each | **34% of all pairs** |
| largest single episode | **198 pairs from one sentence** |

Effect of a per-reason cap:

| cap | pairs kept | % | reasons/pair |
|---|---|---|---|
| 1 | 539 | 20% | 1.00 |
| 2 | 914 | 33% | 0.59 |
| **3 (v6's setting)** | **1,170** | **42%** | **0.46** |
| 5 | 1,496 | 54% | 0.36 |
| 10 | 1,909 | 69% | 0.28 |
| none | 2,770 | 100% | 0.20 |

Cap 3 keeps **42%** here vs **65%** in v6 (30,356 -> 19,654): v9 is more spray-prone because it
asks for decisions first and then enumerates implementing compounds, which structurally invites
one-to-many. **Decision: extraction stays uncapped** (the enumerations are truthful -- doc_16893's
Table 1 prints each parent's own KI, making 200 genuinely directed pairs) **and the cap moves
downstream to training**, where `--max-per-prompt-reason` already lives and can be varied. These
statistics are recorded so that nobody trains uncapped by accident.

**Interpretation.**

1. The protocol works and the contract's nulls behave as designed: 18% of episodes carry no
   reasoning level, and QSAR re-analyses and method papers correctly return zero episodes
   (doc_14246, doc_13343, doc_110669, doc_17523, doc_109628).
2. **The strategy level is nearly empty (15%).** Papers state why they acted and what they
   believed; they rarely state the plan. This is a property of the literature, not of the
   contract, and it bears on the four-task framing in §2: strategy-conditioned design is the
   task this corpus supports least.
3. **Only 15% of pairs are linked to their reasoning explicitly.** Over half rest on series
   membership. A strict eligibility tier is therefore roughly the explicit 15% plus part of
   paragraph_context — a much smaller evaluation set than the raw pair count suggests.
4. `unsupported` is **concentrated, not diffuse**: 272 pairs across 27 of 52 papers, with 75%
   coming from six SAR-catalogue papers (doc_11960=87, doc_30584=33, doc_125304=25,
   doc_126714=22, doc_127553=19, doc_47494=17). Half the papers contribute none. It measures
   empty papers, not sloppy extraction.

**The binding constraint is packet completeness, not the literature and not the protocol.**
Measured, in this tranche:

| defect | measurement |
|---|---|
| episodes with stated reasoning but no pair | 56 of 139 (**40%**), 29 papers scored |
| compounds named in prose, absent from `compound_labels` | 832 of 2,408 (**34.6%**) |
| labels inside a printed series range that never appear as text | 665 of 1,566 (**42%**), 26 papers |
| packets with zero reconstructed tables | 21 of 97 (**22%**) |
| reconstructed objects that are furniture, not data tables | 170 of 850 (**20%**) |
| packets with ambiguous label stems | 5 of 97; 69 of 17,945 stems (0.4%) — a **floor**, see D22 |

The series-range result identifies the mechanism and makes it fixable: papers print `9a-l`
while the label set holds `9a..9l`, so intermediate members exist in ChEMBL but never occur as
text and can never satisfy rule 2. The compounds are present; the matching is not.

**Limitations.**

1. Extractors are Claude agents, not the paid human extractors who will run the 3,000-paper stage;
   agreement among them is not evidence about humans (see `v9_external_extractors_not_us`).
2. 30 primary papers and all duplicate batches are outstanding, so every number above is
   provisional. The 40% stated-but-pairless figure rests on 29 papers.
3. **THE CONTRACT AND CHECKER WERE MODIFIED WHILE THE TRANCHE WAS RUNNING.** This is a confound I
   introduced, flagged by extractor x100-b16, and it is the most serious limitation on E19. Rules
   4b, 4c, 8b, 9c-bis, 9c-ter, 9d and roughly ten checker fixes (hyphen/ligature/soft-hyphen/dash
   normalisation, combined labels, cross-table `table_ref`, truncation fallback, conditional rule-8
   warning, packet-level unit warning) landed *between* batches. Consequences:
   - Papers were not all extracted under the same instructions. Early batches had no rule 8b, so
     stated numeric targets tripped warnings; no 9c-ter, so the range-as-"e" trap was undetected;
     no truncation fallback, so at least one extractor filed ~50 genuine table rows as
     `pair_source: "prose"` to avoid errors that the current checker would not raise.
   - **Per-paper error and warning counts are therefore NOT comparable across batches**, and
     "0 errors" means different things in batch 2 and batch 30.
   - Agreement between a primary and a duplicate extraction of the same paper is confounded if the
     two ran under different versions.
   The protocol error was treating a live tranche as a development environment. **A frozen re-run
   of the full 97 under the final contract is required before any number in E19 is quoted as a
   measurement of the contract rather than of a moving target.** Individual packet-defect
   measurements (label coverage, series ranges, table quality, the "e" artifact) are computed from
   the *task files*, not the submissions, and are unaffected.

**Decision.** External extraction remains **NOT APPROVED**. The prepare-time PDF/table pass is
promoted to the top-priority fix ahead of the structure-conditioned leakage work: it is the
largest single recoverable loss measured anywhere in this project.

**Artifacts.** `data/v9_pilot100/{tasks,out,PLAN.json}`; contract
`experiments/covalentformer/v9/CONTRACT.md`; checker
`experiments/covalentformer/v9/check_my_submission.py`.

---

## E20 — inter-extractor agreement, v9 pilot (COMPLETE: 20 of 20 duplicate papers)

**Date** 2026-12-19. **Status** COMPLETE. All 20 duplicate papers scored. Every headline figure
was stable across 6 -> 15 -> 18 -> 19 -> 20 papers (Jaccard 38.1/38.6/37.9/37.9/37.5; direction
98.3/96.7/97.3/97.3/97.2; linkage 54.2/53.5/47.1/47.1/46.7), so none is a small-sample artifact.

**Method.** 20 of the 97 pilot papers were independently extracted a second time by a different
agent, which was instructed not to read any `__a.json`, any other agent's output, or the answer
key. Scored by `experiments/covalentformer/v9/score_agreement.py`. Pair identity is matched
**direction-agnostically** (the unordered {before, after} set), so that two readers who find the
same chemical relationship but disagree about which compound is the parent are scored as agreeing
on the pair and disagreeing on the direction. Conflating those two was the C09 error.

### Results

| quantity | value |
|---|---|
| pairs shared / union | 285 / 759 |
| **pair-selection Jaccard (pooled)** | **37.5%** |
| F1, A as reference | 54.6% |
| **direction agreement on shared pairs** | **277/285 (97.2%)** |
| reversals where BOTH readers assert a strong `direction_basis` | **0** |
| reversals where at least one basis is weak | **8 of 8** |
| **`intent_pair_link` class agreement** | **133/285 (46.7%)** |
| level occupancy: objective | A=62, B=82 (~1.3x) |
| level occupancy: hypothesis | A=73, B=76 (near-identical) |
| level occupancy: strategy | A=20, B=35 (~1.75x) |

### Interpretation

**1. Direction is solved, and the solution is a metadata filter.** 97.3% agreement, and *every*
reversal has a weak `direction_basis` on at least one side; there are zero reversals among pairs
where both readers assert a strong basis. This replicates E16 (0/111 with both strong, 8/27 with
one weak) on an independent sample: **0 of ~277 strong-basis pairs reversed, across two studies**. Filtering on `direction_basis` removes the contradictory-
supervision risk with no re-extraction.

**2. Pair selection disagreement is about EXHAUSTIVENESS, not chemistry.** The per-paper spread is
large and runs in both directions -- doc_11960 91 vs 23, doc_125063 5 vs 95, doc_129007 11 vs 45,
doc_47494 76 vs 48 -- while papers where both readers enumerate comparably overlap heavily
(doc_8441 21/22, doc_47494 47 shared, doc_49661 36). Excluding the single worst paper raises
shared/union to ~75%. **The contract contains no stopping rule**, which is the direct consequence
of the E19 decision to extract uncapped and cap downstream. Two duplicate readers predicted their
own disagreement in advance, unprompted: a class-level objective repeated per section can
legitimately be attached to every parent->hybrid pair via `series_context`, or recorded once and
left unattached, and both are contract-compliant.

**3. `intent_pair_link` does not replicate (47.1%), and this is a finding AGAINST the eligibility-
tier proposal recorded in E19.** That field is the foundation of the proposed strict/broad/
unexplained tiers and of E19's 47% risk-set measurement. Two careful readers reproduce it barely
better than chance. Pair enumeration can be repaired with a stopping rule; an unreliable linkage
field undermines every downstream filter built on it. **Any tiering scheme must be revalidated, or
rebuilt on `direction_basis`/`parent_basis`, which do replicate.**

**4. Readers reliably PREDICT their own disagreements -- the most actionable result here.**
Three duplicate readers, unprompted and with no sight of the other reading, named in their notes
the exact call most likely to differ, and in each case they were right:
- doc_111463: "a second reader could legitimately attach the class-level objective to the
  parent->hybrid pairs via `series_context`" -- the linkage disagreement.
- doc_14690: "a zero-episode reading is equally defensible ... the likeliest point of disagreement
  with the other extractor on this paper" -- and indeed A recorded 3 episodes, B recorded 1.
- doc_8804/doc_8441: "I used `author_interpretation` throughout rather than `author_stated_intent`.
  A second reader could defensibly go the other way."
This suggests most of the 53% linkage disagreement and much of the episode-count spread is
**identifiable at extraction time by the extractor**. A required `ambiguous: true` + `alternative`
field would convert silent disagreement into recorded disagreement at near-zero cost, and would let
a downstream consumer exclude contested rows without a second extraction. That is a far cheaper
instrument than duplicate extraction of the whole corpus, and it is the one schema change E20
supports on evidence rather than on reasoning.

**5. Level occupancy differs by WHICH level, not WHETHER reasoning is present.** Hypothesis is
near-identical (73 vs 76) while strategy differs ~1.75x (20 vs 35) and objective ~1.3x (62 vs 82).
This is the rule-1-vs-rule-3b tension (D25) surfacing as measurement noise: when a statement names
the installed group, one reader files it as strategy and another leaves it null.

**Limitations.** Primaries ran under MIXED contract versions and duplicates under the frozen one
(E19 limitation 3; `FREEZE.json`), so every agreement figure here is a **lower bound** -- some
disagreement is version drift, not reader disagreement. Both readers are Claude agents; this says
nothing about human extractors (`v9_external_extractors_not_us`). 2 papers outstanding.

**Decision.** External extraction remains **NOT APPROVED**. Two blocking items are now specific and
actionable rather than general: (a) the contract needs an explicit **stopping rule** for one-to-many
enumeration, (b) `intent_pair_link` needs either a sharper definition with worked examples or
replacement in the tiering scheme by fields that replicate, and (c) an `ambiguous`/`alternative`
field should be added, per interpretation 4 -- the cheapest high-value change the pilot identified.

**One encouraging control:** on doc_7913, the confirmed three-article packet, BOTH readers
independently returned 1 episode and 0 pairs. The contract's conservatism holds on the single
worst packet in the corpus -- the failure mode there is lost data, not fabricated data.

**Artifacts.** `experiments/covalentformer/v9/score_agreement.py`;
`data/v9_pilot100/out/*__{a,b}.json`; `experiments/covalentformer/v9/FREEZE.json`.

## E22 — what v9.1a's two new fields measure (interim, 25 of 97 papers)

Both fields were added on 2026-12-19 at the reviewer's direction; neither existed when the pilot
ran, so these are first measurements, not comparisons.

**`source_remove` (rule 9e) -- secondary sources are half the episodes and a fifth of the pairs.**

| | episodes | share | pairs carried | share of pairs |
|---|---:|---:|---:|---:|
| `reported` (someone else's decision) | 127 | 51.4% | 125 | 18.3% |
| `firsthand` (these authors decided) | 120 | 48.6% | 559 | 81.7% |

Per paper: 9 firsthand-only, 8 reported-only, 5 mixed, 3 with no episodes.

This refines the decision to keep reviews. They are not half the *data*: a review episode carries
0.98 pairs on average against a firsthand episode's 4.66, so reviews contribute episode-level
reasoning while primary papers contribute nearly all the molecular pairs. The earlier figure that
reviews are "57% of episodes" was right about episodes and silent about pairs, which is the
quantity the training task needs. Reviews remain worth keeping for reasoning-only records -- but
they should not be expected to supply pairs, and a per-paper pair target applied to a
review-heavy tranche would be missed for reasons that have nothing to do with extraction quality.

Three extractors independently reported that *all* of their re-run papers were reviews, which is
consistent with the composition bias identified in E21 (the selection scorer awards `review` +3.0,
its largest single term).

**`ambiguous` (rule 4d) -- flagged on 115 of 247 episodes (46.6%).**

Readers flag nearly half of all episodes as genuinely contestable. Two readings, not yet
separable:

1. The contract is genuinely underdetermined at this rate, in which case the inter-reader
   agreement figures (pair Jaccard 37.5%, `intent_pair_link` 46.7%) are explained rather than
   anomalous -- readers disagree where they themselves predict they will.
2. The flag is being applied defensively and does not discriminate, in which case it carries little
   information and cannot serve as a filter.

These are distinguishable once duplicates land: if flagged episodes disagree between readers at a
materially higher rate than unflagged ones, the flag is informative. **Until that is measured the
flag must not be used to filter, weight or exclude anything.** The dominant flagged case is already
known from three independent reports -- whether a review's own prospective framing ("thus,
hybridization with X may provide...") is the review authors' decision or a report of someone
else's -- and r08 supplied the sharpest instance: a review narrating "agents identified by
Treventis" in the third person where all four authors are at Treventis and the cited patents are
their own.

## E21 — the pilot is drawn from the 99.9th percentile of the corpus (2026-12-19)

**Motivation.** Reviewer challenge: 79 of 97 pilot papers carry 121--250 curated compound labels
and none fewer than 61, which "suggests a possible upstream selection bias". The request was to
compare label distributions across the full pool, `first_100`, and the built tasks, and to
establish whether `first_100` was sampled or ranked.

**Method.** Joined PDF filenames (DOI-derived) to `data/literature_intent_papers_reranked_full.csv`
(41,622 papers, the ChEMBL-derived candidate pool) on DOI, and compared `n_compounds` and
`est_sar_pairs` for: the whole pool; the 98 of 100 `first_100` papers that matched; the 97 built
tasks; and each of the eight download batches in `~/Documents/github/paper_extract` (12,880 of
13,050 PDFs matched). Percentiles are of the pool's own `n_compounds` distribution.

**Results.**

| population | n | median `n_compounds` | median `est_sar_pairs` | pool percentile |
|---|---:|---:|---:|---:|
| candidate pool | 41,622 | 22 | 46 | 50% |
| all downloaded PDFs | 12,880 | 28 | 76 | 65.6% |
| `first_100` | 98 | 168 | 2,850 | 99.9% |
| built tasks (E19/E20) | 97 | 169 | 2,867 | 99.9% |

Per download batch: `pdfs_top1000` median 88 (98.8th pctile), `pdfs_next1k` 29, `pdfs_next2k` 28,
`v4` 29, `v5` 28, `v6` 26, `v7` 25, `v8` 24 (55.1st pctile).

- `first_100`'s **minimum** `n_compounds` is 97, itself the 99.9th percentile; the built tasks'
  minimum of 73 curated labels is the 97.7th percentile.
- Only **375 of 41,622 pool papers (0.9%)** meet `first_100`'s own minimum `est_sar_pairs` of 940.
- Only **366 of 12,880 downloaded papers (3%)** meet its minimum `n_compounds`; **97% sit below it**.
- Journals: 58 of 98 J Med Chem; median year 2011 vs the pool's 2012 (no material year skew).

**Interpretation.** The pilot is not a sample of the corpus; it is a sample of the corpus's extreme
upper tail, and specifically of the tail of `pdfs_top1000`, the one download batch that is itself
extreme. Every batch fetched after the first converges toward the pool median, so **the downloaded
13k is near-representative while the pilot is not** -- the skew is in paper selection, not in
acquisition.

The decisive consequence for production: **E19's 28.6 pairs per paper cannot be extrapolated to a
representative 3,000-paper tranche.** This is not an uncertainty statement. The pilot contains no
paper resembling the corpus median (28 compounds), so it provides no basis at any confidence for
predicting yield there. The same caveat applies to the zero-pair rate, the reason-reuse
distribution and the cap table, all of which plausibly depend on series size.

**Correction to the first reading (C19).** I initially attributed the skew to the scoring function
in `scripts/extraction/lit_rank_papers.py:64` (`review` +3.0, `qsar_or_methods` -4.0,
`est_sar_pairs` up to +1.0). That attribution is withdrawn: `first_100`'s `rank_new` spans
169--41,544 with median 27,420, so that ranking was not the selection axis. The selection acted on
compound count through some other path. The scoring function's review/QSAR weighting remains a
real and separate **composition** bias -- it is the most likely origin of E19's 48% secondary-source
share -- but it is not the cause of the size skew.

**Also retired: `MIN_LABELS = 8` was never binding.** The lowest built task has 73 labels. The
three papers lost from `first_100` (including the ritonavir discovery paper) were not excluded by
that floor at the observed margin; lowering it to 2, as directed, is correct but changes nothing on
this sample.

**Limitations.** `n_compounds` and `est_sar_pairs` are ChEMBL-derived proxies for curated coverage,
not measures of reasoning content; E19's own strata show hypothesis availability nearly flat
between its two populated buckets (53% at 121--250 labels, 49% at 251--600), so size and reasoning
richness are not the same axis and this analysis does not show that smaller papers reason less. Two
of 100 `first_100` DOIs did not match the pool and are unexamined.

**Decision.** Yield per paper, the zero-pair rate and the retention rate must be measured on a
stratified sample drawn at the corpus median before any per-paper figure is used to size or price
the external tranche. Proposed to the reviewer; not yet authorised. Artifacts:
`data/literature_intent_papers_reranked_full.csv`, `manuscript/scripts/collect_numbers.py`.

## Appendix A — Defect registry

| # | defect | impact | resolution | verified | status |
|---|---|---|---|---|---|
| D01 | `SDZ-282967` prose prefix rejected by `(?<![\w-])` lookbehind | correct prose pairs mislabelled `table_row` | optional house-code prefix in the pattern | 6 cases + 2 negative controls | **fixed** |
| D02 | comma/hyphen labels the task itself supplies rejected as "range or plural" | **killed the best-evidenced pairs** (E14.1) | exempt exact `compound_labels` members | all 20 submissions | **fixed** |
| D03 | label suffixes `80(S)`, `144(isomers A+B)`, `Ref 34, Cpd 1` | prose-named pairs downgraded to `series_member` | `_stems_of()` stem matcher | 7 label forms | **fixed** |
| D04 | leading stereo prefix `(R)-52a`, `3R,4S-102b` | same | stem matcher extended | verified | **fixed** |
| D05 | PDF line-break artifacts `D-glu- curonic`, `com- pounds` | correct quotes rejected by rule 5 | `_norm()` rejoins hyphen-at-linebreak at all 3 check sites | 3 forms + negative control | **fixed** |
| D06 | `-fold` banned in `change_quote` | mangled the only pair-naming sentence in reviews | downgraded to warning; rule 8 scoped to model input | re-checked | **fixed** |
| D07 | **`pair_source: "table"` skipped all quote verification** | **exploitable bypass**; external extraction is paid per paper | requires `table_ref`; both labels must appear in the **referenced table**; full-text fallback emits a warning | 41 errors raised on 3 pre-fix submissions | **fixed** |
| D08 | `pair_source` undocumented — found only by reading the checker | external extractors cannot infer it | documented as rule 4b | — | **fixed** |
| D09 | micro sign destroyed in PDF extraction | **1000× error** in absolute values; 30% of papers have no µ yet quote mM | contract convention `unit_suspect`; detect both U+00B5 and U+03BC | 50 papers screened | **mitigated, not fixed** |
| D10 | image-only SAR tables | doc_114222 loses Tables 1/4/5 (3 of 5); doc_113329 Tables 1/2/6; doc_12131 `n_tables: 0` with all SAR in Tables I–IV | render table images at prepare time | — | **OPEN — top task-builder item** |
| D11 | `compound_labels` numbers the parent, drops the unnumbered analogue | 5 pairless episodes in one paper incl. its best failed attempt | preserve decision + evidence; recover structure downstream | — | **OPEN** |
| D12 | table-scoped label collisions (`"14, Table 1"` / `"14, Table 2"`) not flagged in `ambiguous_labels` | ambiguity detector misses them | — | — | **OPEN** |
| D13 | one-digit label mismatch (paper prints 284652, labels hold 284852) | compound unusable; extractor correctly refused to guess | — | — | **OPEN** |
| D14 | `pdftotext -layout` shreds two-column PDFs | historical | use PyMuPDF geometry | — | fixed (pre-session) |
| D15 | `hypothesis_role` undefined when hypothesis is null | annotator ambiguity | `null` accepted | — | **OPEN (minor)** |
| D16 | no field for a hypothesis's **fate** (refuted later in the same paper) | scientifically valuable signal has no home | — | — | **OPEN (deferred — schema frozen)** |
| D17 | `_norm` hyphen fix applied to one side only | *correct* quotes rejected | strip all intra-word hyphens both sides + NFKC | 4 positive + 1 negative control | **fixed** |
| D18 | ligatures, series notation `12b,c`, OCR `lOx` for `10x` | false ERRORs on valid labels/quotes | `_stems_of`, `_quote_names_label`, `_norm` | unit tests, 8 + 4 + 7 cases | **fixed** |
| D19 | `d` shadowed by a per-level dict in the episode loop | later top-level checks would read the wrong object | renamed to `lvd` | — | **fixed** |
| D20 | 20% of reconstructed table objects are furniture; some mislabelled "Table N" | `table_ref` validates against a scheme footnote | drop junk objects at prepare time | 170 of 850 objects | **open** |
| D21 | `table_ref` scoping matched one table only | cross-table pairs unrecordable | parse every table named in the ref | — | **fixed** |
| D22 | sub-tables restarting at 1; en dash as "e" (`121e123` vs label `121e`) | **wrong** molecule, not missing | needs table structure; no safe auto-repair | 0.4% of stems is a floor | **open** |
| D23 | multi-article packets undetectable (3 methods tried) | adjacent article's text enters the packet | — | doc_7913 rank 1/97, doc_8441 rank 91/97 | **open** |
| D24 | rule 8 fired on stated numeric design targets | 13 warnings in one paper; 39/39 pairs in another | rule 8b; warning made conditional | — | **fixed** |
| D37 | **"e" also means +/-, not only an en dash** | rule 9c-ter explains the artifact as a range; on some packets `3.0 e 0.3` is 3.0 +/- 0.3 | 9c-ter's remedy (record no value) stays safe; its explanation is wrong | confirmed doc_11960; prevalence **unmeasurable** | **open (brief defect)** |
| D36 | the checker's normaliser **collapses real en-dash ranges** | "108-114" becomes one token, so a range can never name its own member in a quote | extractor quoted other sentences; checker fix deferred (frozen) | doc_104697 + any paper citing ranges | **open (checker)** |
| D35 | inequalities **dropped entirely**, not mangled into e/g | "IC50  1 mM" was "IC50 <= 1 uM": a bound reads as a point value | NONE. Unlike D28 this leaves no detectable trace | confirmed doc_104548; prevalence **unmeasurable** | **open (silent)** |
| D34 | **rule 10b makes reason-free pairs OPTIONAL ("may")** | two readers who agree on all the chemistry can still differ by many pairs | candidate explanation for the 37.5% pair Jaccard; unresolved, contract frozen | 1 extractor, 2 of its own papers | **open (contract design)** |
| D33 | **label coverage, not reasoning, was the binding constraint** on doc_111463 | the two places the review states an aim or a parent outright are exactly where `compound_labels` has no entry | unresolved; tension with the E19 parent-bias test (n=44, refuted) | 1 paper, ~11 named series absent | **open (candidate systematic)** |
| D32 | zero-episode papers have **nowhere to put `ambiguous`** | rule 4d is episode-level; a paper-level "zero vs one episode" call cannot be recorded | extractor put it at top level as a workaround; schema gap, frozen | 3 papers, 2 extractors | **open (schema gap)** |
| D31 | `compound_labels` filled with **supplementary-table placeholders** | 220 of 249 labels are `Table S1, RnnnC2`, pointing at a table absent from the packet | none; the labels are unusable and inflate `n_compound_labels` | doc_110669 | **open** |
| D30 | packets do **not record the ChEMBL version** that built them | pilot version unknown; repr20 used ChEMBL 36 and label counts differ from the ranking CSV | record the version per packet (post-freeze) | all packets | **open (provenance)** |
| D29 | the rule 4d check **shadowed the ambiguous-labels set**, crashing the checker on every pair | nobody could validate any real submission; rule 7 was unreachable | renamed to `ep_amb`; re-frozen as v9.1a | 2 independent extractor reports, reproduced | **fixed mid-run (blocker)** |
| D28 | `<=`/`>=` print as the letters `e`/`g` (`e20 nM` = `<=20 nM`) | a bound read as a value; NOT the 9c-ter range shape | none; 5 of 8 affected packets get no 9c-ter warning | 18 occurrences, 11 of 97 packets | **open (rare)** |
| D27 | `table_ref` parsed EVERY number as a table number | "Table 6, rows for 85 and 93 (entry 9)" scoped to tables 6/85/93/9 -- silently permissive | parse only numbers following "table"; fix prepared in `check_my_submission.next.py`, NOT applied live | 5 cases incl. roman + ranges | **fix ready, deliberately not applied mid-run** |
| D26 | **the paper itself misnumbers its own compounds** | prose and table disagree; trusting prose yields *wrong* pairs | cross-check against the table (rule 4b) — this worked | doc_117574, 1 confirmed case | **open (source defect, not ours)** |
| D25 | rules 1 vs 3b; series parents; joint parents | real decisions become unexplained comparisons | recorded, not resolved (schema frozen) | 3 independent extractor reports | **open** |

### D33 addendum / correction C20 — label coverage DOES dominate, in reviews

**Measured 2026-12-19 from the extractors' own `no_change_reason` fields**, which is a direct
instrument: for every episode that yielded no pair, the extractor recorded why. This supersedes the
regex-on-prose estimate recorded above.

| why no pair | v9.1a re-run (133 pair-less episodes) | representative-20 (19) |
|---|---:|---:|
| label absent from `compound_labels` | **90 (67.7%)** | 3 (15.8%) |
| paper ties the reasoning to no individual pair | 3 (2.3%) + much of "other" | **15 (78.9%)** |
| table or figure lost | 11 (8.3%) | 1 (5.3%) |
| other (proposed-not-made, programme-level target, library decision) | 29 (21.8%) | — |

**C20: the earlier attribution was wrong, and the three extractors who raised it were right.** The
regex measurement reported that label coverage explained only ~11% of this channel, with 79% of
cases naming no compound at all. That test matched numeric labels only and was blind to named drugs
-- amodiaquine, chloroquine, Pam2CSK4, MXD-42, RO-5126766, podophyllotoxin, Acadesine -- which is
precisely the class reviews cite. The blind spot was flagged at the time and the 11% was recorded
as a floor; it turns out to be a floor roughly six times below the truth for review-type papers.

**But the mechanism splits by paper type, and that is the useful finding.**

- In **reviews** (the re-run population, ~51% `reported`), missing labels are the dominant cause at
  **67.7%**. r07's doc_125250 is the clearest case: 8 of 20 episodes carry `pairs: []`, and the
  decisions lost are the paper's *best-reasoned* ones -- Sakata's pi-pi stacking triad, Capela's C5
  metabolic block, Uno's hERG fix 261a->262a, Xing's BRD4 permeability round, the amodiaquine->FAQ
  fluorination. This is recoverable: it is a `compound_key` coverage problem in the label builder,
  not a property of the literature.
- In **primary papers** (the representative population, 100% `firsthand`), label absence explains only
  **15.8%**, and **78.9% is the paper genuinely attaching its reasoning to no individual pair** --
  a programme-level objective, a library-composition decision, a proposal never made, or a
  half-molecule series never paired with a named parent. This is *not* recoverable by any packet
  repair.

**Consequence.** Repairing label coverage would recover a large share of review pairs and little
else -- and reviews carry only 0.98 pairs per episode against firsthand's 4.66 (E22). So the fix is
worth making but should not be expected to move the headline yield much, because the papers whose
pairs we actually depend on are limited by what the literature states, not by our labels. The
earlier framing ("the label builder is where the loss is, not the contract") is correct for reviews
and incorrect for the primary papers that supply 82% of the pairs.

### D37 — the "e" artifact has two different sources, and the contract names only one

Reported by extractor r05 on `doc_11960` (J. Med. Chem. 1993). Rule 9c-ter tells extractors that
`<number>e<number>` is an en dash that did not survive conversion, so `4.6e9.7` is the range
4.6-9.7. On this packet the same letter is something else entirely: the **plus-minus sign** is
OCR'd differently almost row by row -- `1.5 . 0.8`, `3.0 e 0.3`, `1.4 S 0.2`, `0.7 # 0.1`,
`1.0 6 0.3`, `1.9 ft 0.9` -- so `3.0 e 0.3` is **3.0 +/- 0.3**, an estimate with its standard error,
not the range 3.0-0.3.

**The contract's remedy survives this; its explanation does not.** 9c-ter instructs the extractor to
record *no* value and set `value_suspect`, so an extractor following it loses the central value but
does not write a wrong one. The hazard is the stated reason: an extractor who has internalised
"e means en dash, therefore a range" may record an interval running downwards, or may read the
error term as a second measurement. The dispatch briefs used in this re-run repeat 9c-ter's
explanation verbatim, so the defect is in our instruction, not only in the contract. r05 recorded
central values and dropped the mangled error terms, which preserves more than 9c-ter allows and is
the better reading of the same evidence.

**Prevalence is unmeasurable, for the third time today.** A regex for `N <char> N` with a smaller
second number returns 12 of 97 packets, but inspection of the top hits shows it is matching compound
numbers and structural prose (`NH2 26 R = N02`, `compare 4-7 to 6-4`), not error terms. The figure is
discarded. As with D35 and with the named-drug attempt under D33, **the defect class is real and
corpus-wide prevalence cannot be established by pattern matching.**

**Methodological note, recorded because it keeps recurring.** Three prevalence estimates in one day
-- named-drug label absence (D33), dropped inequalities (D35) and plus-minus mangling (D37) -- were
each contaminated by the pattern matching something superficially similar, and each was withdrawn
only because the examples were inspected. The operating rule adopted earlier ("extractors find
defect classes, corpus-wide counts find rates") is therefore too optimistic about the second half:
for defects defined by what a character *meant* rather than how it *looks*, no regex over
`paper_text` can establish a rate, and a sampled manual read is the only sound instrument. Any
prevalence figure in this document that was produced by pattern matching and not checked against
examples should be treated as suspect.

**No instruction was broadcast.** Reinterpreting 9c-ter for the batches still running, having not
told the batches already finished, would corrupt the comparison the re-run exists to make, and the
rule as written fails safe. Rule 9c-ter must be rewritten for the representative-100 round to name
both sources of the artifact and to distinguish them by their shape: `4.6e9.7` with no spaces and an
ascending pair is a range; `3.0 e 0.3` with spaces and a much smaller second number is an error term.

### D35 — a silent variant of the inequality defect, and why it is worse than D28

Reported by extractor r00 on `doc_104548`, and explicitly noted as a defect the task brief does
not describe: `<=` and `>=` are not always turned into the letters `e`/`g` (D28). Sometimes they
are **dropped entirely**, leaving `"IC50  1 mM"` where the source read `IC50 <= 1 uM`, and
`"distance  2 A"` for `<= 2 A`.

**This is more dangerous than D28 and than the en-dash defect, because it leaves no trace.** `e20
nM` and `4.6e9.7` are both visibly wrong and a reader or a regex can catch them. A bound whose
symbol has vanished is indistinguishable from a measured point value: it reads as perfectly normal
data and will be recorded as an exact number by any extractor who has not been told to suspect it.

**Prevalence is unmeasurable with the artifacts we have.** The only candidate signature -- a
comparator term followed by two or more spaces and a digit -- fires in just 3 of 97 packets (9
occurrences), and inspection of those shows ordinary column spacing rather than lost inequalities
(`doc_127065`, `doc_129001`, `doc_41395`). So the signature neither confirms nor bounds the defect:
the one confirmed instance was found by a human-equivalent reader noticing that two adjacent
footnotes of the same table disagreed, which no corpus-wide regex reproduces. Recorded with an
explicit **unknown denominator**; it must not be reported as "3 packets".

The only sound remedy is upstream: fix the symbol mapping at PDF-text extraction time, where the
glyph is still present, rather than trying to infer a missing character downstream. This raises the
priority of the prepare-time repair already listed as the largest recoverable loss.

### D36 — the checker's own normaliser makes range members unquotable

Also from r00. `_norm` strips intra-word hyphens to survive line-break hyphenation (the D17 fix).
A genuine en-dash range in the source -- `"108-114"`, `"9-11"`, `"173-176"` -- is therefore
collapsed into a single token, with the consequence that **a quote containing a range can never be
matched when the extractor needs it to name one of the range's own members**. The extractor worked
around it by quoting different sentences where that mattered, and said so.

This is a checker defect introduced by an earlier checker fix, which is the same pattern as D27. It
is left unrepaired for the duration of the re-run: it is permissive in the wrong direction only in
the sense of rejecting valid quotes, so it costs recall rather than admitting errors, and changing
the quote matcher mid-run would alter what every remaining batch can record.

### Independence disclosure affecting the re-run (not a defect)

Extractor r00 disclosed voluntarily that a summary script it ran globbed `data/v9_rerun/out/*` and
therefore exposed per-file episode and pair counts for other agents' submissions. It states its own
three files were complete and validated before that ran and that it changed nothing on the basis of
it.

Taken at face value this does not contaminate r00's own submissions, which were already written.
It is recorded because (a) the claim cannot be verified from the artifacts, and (b) it identifies a
real hazard for the duplicate-agreement measurement specifically: the primary and duplicate
submissions live in the same directory, so any extractor running a directory-wide summary can see
the other reader's counts. For the representative-20 duplicates the `__a`/`__b` suffixes sit side
by side in `data/v9_repr20/out/`, which is the same exposure. **For the representative-100 round the
duplicate reader's output must be written to a separate directory that the primary reader cannot
enumerate.** No agreement figure computed from co-located submissions can be called fully blind.

### D34 — the pair-selection disagreement may be a contract defect, not a reader defect

Surfaced by extractor r09, which asked whether the round wanted reason-free SAR comparisons
captured, having treated two of its own papers differently: it recorded Indomethacin->26a and
Naproxen->37a reason-free in doc_125558, and declined four directed comparisons in doc_125559.

**Both choices are contract-compliant.** Rule 10b lists "a molecular comparison with no stated
design intention" among records an extractor *may* return. May, not must. The contract nowhere
says whether to exercise that permission.

The consequence is that **two readers can agree completely about the chemistry, the reasoning and
the direction, and still differ by an arbitrary number of pairs**, purely because one exercised a
permission the other declined. E20 measured pair Jaccard at 37.5% and that figure has been read
throughout as readers disagreeing about which pairs are real. At least part of it is a second
mechanism entirely, and this one is a defect in the instrument rather than in the readers: no
amount of extractor training or recruitment quality would close it.

This is testable once the duplicates land. If a large share of the non-shared pairs are
reason-free comparisons -- `intent_pair_link: unsupported` with all reasoning levels null -- present
in one reader's submission and simply absent from the other's, rather than contradicted by it, then
the disagreement is optionality rather than judgement. The earlier observation that `unsupported`
accounts for 346 of 2,770 pilot pairs (12%) bounds how much of the gap this can explain from the
recorded side, but says nothing about pairs a reader declined to record at all, which is the
quantity that matters and which no submission contains by construction.

**No instruction was issued and no file was changed.** Resolving it mid-run by telling one extractor
what the other 32 were not told would corrupt exactly the comparison the re-run exists to make. r09
was asked only to make its declined comparisons identifiable in `note`, so that a second reader's
extra pairs can be matched against them afterwards -- which converts a judgement call into a
measurable quantity without altering the judgement.

**If confirmed, the fix is a contract change for the representative-100 round**: rule 10b must say
whether reason-free comparisons are in or out, and not leave it to the reader. That is a decision
for the reviewer, not for extraction.

### D33 — stated reasoning that yields no pair is the largest single loss channel (MEASURED)

**Measured 2026-12-19, across the 97-paper pilot and the first 20 re-run papers.**

| population | episodes | with a stated objective | of those, NO pair recordable |
|---|---:|---:|---:|
| v9 pilot (97 papers) | 769 | 498 | **198 (39.8%)** |
| v9.1a re-run (20 papers, in flight) | 162 | 113 | **53 (46.9%)** |

Episodes carrying *any* populated reasoning level but no pair: 222 of 769 (28.9%) in the pilot,
61 of 162 (37.7%) so far in the re-run. **This is the largest identified loss channel in the
dataset** -- larger than zero-pair papers, larger than any packet defect.

**Attribution is only partly resolved, and the extractors' reading is narrower than it first
appeared.** Of the 198 pilot cases:

- **157 (79%) name no compound at all** in their own evidence. The authors state an objective and
  never tie it to identifiable compounds. This is not a label-coverage failure and no packet fix
  would recover it; the pair does not exist in the source in recordable form.
- **22 (11%) name a numeric compound label that is absent from `compound_labels`** -- the
  r02/r06 claim, confirmed. Examples: doc_112108 `3b`, doc_125341 `134`/`3b`/`10b`,
  doc_125368 `11`, doc_125559 `3b`/`9d`.
- **19 (10%)** name a label that *is* present, yet no pair was recorded -- cause unexamined.

So label coverage is real but accounts for about **11% of this channel, not the majority**. Both
extractors who raised it were reading *reviews*, where it genuinely dominates (r06: on doc_120426
the parent of every hybrid -- podophyllotoxin, epipodophyllotoxin, etoposide, teniposide -- is
absent, so not one parent->hybrid pair is recordable in a paper entirely about parent->hybrid
design). Their observation is correct for their papers and over-general for the corpus.

**11% is a FLOOR, not an estimate.** The test matches numeric labels only. An attempt to extend it
to named drugs returned 24 of 24 "missing" and was discarded as an artifact: the suffix pattern
cannot distinguish a drug name from a ring-system name, so it counted `imidazole`, `pyrrolidine`,
`piperidine` and `carbazole` -- substructures that would never be in `compound_labels` -- alongside
the two genuine cases (`podophyllotoxin`, `epipodophyllotoxin`). **The share attributable to named
drugs is therefore unmeasured**, and it is exactly the class both extractors cited, so the true
label-coverage share is above 11% by an unknown margin. This is the same blind spot that weakened
the earlier E19 parent-bias test (8 of 44, 18.2%), which is why that test's apparent refutation of
the parent-bias hypothesis should not be treated as settled either.

**Consequence for production.** The 79% majority is a property of the literature, not of our
pipeline: those papers state goals without naming implementing compounds. No contract change,
packet repair or extractor instruction recovers them as *pairs* -- but they remain usable as
reasoning-only records, which is an argument for retaining goal-level episodes with empty
`pair_changes` rather than discarding them. The 11%+ label-coverage share IS recoverable, by
resolving ChEMBL `compound_key` coverage against the compounds a paper actually discusses.



Reported by extractor r02 on `doc_111463`, a 30-page review. The claim is sharper than "labels are
incomplete": **the specific places where the source does everything we ask are the places we cannot
record.**

Two instances in one paper:
- **ep6**, the single point in thirty pages where an aim is attributed to the original workers
  ("a series of 1,2,3-triazole-pyridine hybrids 72 *were developed as* dual inhibitors of NAMPT and
  HDAC") -- compound `72a` is absent from `compound_labels`, so the episode carries no pair.
- **Acadesine -> 115a**, where the review names the parent explicitly ("320- to >5000-fold more
  active than the **parent** Acadesine") -- *neither* label exists in the packet.

Series discussed in the text with no label entry at all: 72a, 82--87, 95a, 97, 115a, 116a, 123a,
127g, 132a, 143.

**This is in direct tension with an E19 measurement and I am not resolving it here.** The E19 test
asked how often a compound described as a parent/lead/reference in prose is absent from
`compound_labels` and found 8 of 44 (18.2%), *below* the 34.6% rate for prose-named compounds
generally -- which refuted the parent-bias hypothesis. That test was weak (n=44, and blind to named
drugs such as Acadesine, which is exactly the class r02's counter-example falls in). So we have one
quantitative result saying parents are *not* preferentially lost and one detailed paper-level
reading saying the design-bearing mentions specifically are. The E19 test's blindness to named
drugs is a plausible reconciliation but is itself untested.

Resolution requires a measurement the pilot cannot supply: over the re-run and the representative
20, count episodes whose `objective` or `parent_basis` is `author_stated` yet whose pair could not
be recorded for want of a label, and compare against the base absence rate with named drugs
included. Deferred until both runs complete; recorded now so the contested state is not lost.

**Also from r02, relevant to D31 and to table reconstruction generally:** `n_tables = 0` on this
paper is *not* a reconstruction failure -- the review genuinely has no data tables, all numbers
being in running prose with structures in 29 figures the packet never receives. Roughly 14 further
series-level pairs were correctly left unexpanded because the member-to-member mapping would have
had to be guessed from listing order. A zero table count therefore does not by itself indicate a
defective packet, which matters for how the 6-of-20 zero-table rate in the representative sample is
read.

**Scale of the symbol defects on this one paper:** 851 en-dash-as-"e" occurrences -- every IC50 in
the paper is a range printed as `2.5e175.9` -- plus the micro sign absent throughout, which the
review disproves against itself ("IC50 values in single-digit **micromolar** level" beside
"5.16e9.44 **mM**"). The extractor recorded no value from any range and set `value_suspect` /
`unit_suspect` rather than converting. Also 25 comparator drugs in `compound_labels` that are
activity yardsticks with no structural relation to the series, and two OCR'd drug names
(`Paciltaxel`, `Nacodazole`).

### D30/D31/D32 — three defects surfaced by the re-run and the representative build

**D30 (provenance).** Task packets record `doc_id`, `doi`, `source_pdf`, `compound_labels`,
`ambiguous_labels`, `tables`, `paper_text` and counts -- but not which ChEMBL release produced the
labels. The 97 pilot packets' version is therefore unrecoverable from the artifacts. The
representative 20 were built against ChEMBL 36 (`~/.data/chembl/36/chembl_36.db`; no ChEMBL 35
exists on this machine). The two are demonstrably not interchangeable: `10.1021/jm00137a020` has
`n_compounds` 15 in `literature_intent_papers_reranked_full.csv` but 60 `compound_labels` in its
ChEMBL-36 packet. Any cross-experiment comparison of label counts is confounded until packets
carry the release.

**D31.** `doc_110669`'s label set is 249 entries of which **220 are `Table S1, RnnnC2`
placeholders** referring to a supplementary table that is not in the packet. These are not
compound identifiers at all: they cannot be matched to prose, they inflate `n_compound_labels`,
and they would defeat any label-count-based selection rule. Reported by extractor r02. The
prevalence of placeholder labels corpus-wide is **unmeasured**; it is a candidate explanation for
part of the gap between curated counts and usable labels.

**D32 (schema gap).** Rule 4d places `ambiguous`/`alternative` on the episode. The commonest
ambiguity in the representative and review papers is *whether the paper has an episode at all* --
a zero-versus-one judgement that has no episode to attach to. Extractor r02 recorded it at
submission top level as a workaround on two papers; r00's doc_14690 case is the same shape. The
checker neither requires nor rejects a top-level flag, so such calls are currently recorded
inconsistently or lost. Resolution deferred: the contract is frozen for the duration of the
re-run.

### D29 — the frozen checker could not validate anything (BLOCKER, fixed mid-run)

Reported independently, within minutes of each other, by re-run extractors r08 and r09; both
diagnosed it correctly and neither modified the frozen file, validating instead against a local
copy carrying the one-line rename and saying so.

`check_my_submission.py:164` binds `amb` to the task's `ambiguous_labels` set. The rule 4d check
I added on 2026-12-19 rebound `amb` at line 247 to the episode's boolean `ambiguous` flag. The
pair loop at line 282 then evaluated `if lab in amb`, raising
`TypeError: argument of type 'bool' is not iterable`. **Every** submission containing at least one
pair crashed; `true`, `false` and an omitted key all failed. Only pair-free submissions validated,
which is why the 2-paper partial re-run tally looked like zero-pair papers rather than an error.

Two consequences, the second more important than the crash:

1. No extractor could validate a real submission under the frozen version, so the re-run was
   blocked until this was repaired.
2. **Rule 7 — `figure_scope` required for an ambiguous compound label — had been dead code.** It
   was unreachable before the crash too, because the shadowing preceded the first pair test on
   every path. v9.1a is therefore *stricter* than v9.0 and than the original pilot on rule 7, and
   this is the one respect in which the re-run is not a pure contract comparison.

Verified after the fix: the TypeError is gone for `ambiguous` true, false and omitted; rule 7
raises on a genuinely ambiguous label from a real packet (`doc_*` label `Page no 32, R2C1`) and
clears when `figure_scope` is supplied.

This is the **third** instance in this campaign of a variable-shadowing defect in this checker
(after D19, `d` -> `lvd`) and the fourth of an edit whose effect I did not verify at the point of
writing. The standing rule -- assert that an anchor occurs exactly once, and exercise the changed
branch -- was followed for the anchor and not for the branch: the new checks were tested in
isolation on episodes without pairs, which is precisely the case that cannot reach line 282.

### D28 — a third symbol-mapping casualty, partly outside the 9c-ter net

The same failed font mapping that drops the micro sign (9c-bis) and turns en dashes into "e"
(9c-ter) also renders **`<=` as `e` and `>=` as `g`**: `e20 nM` means *at most* 20 nM, `g50%` means
*at least* 50%. Found by duplicate extractor x100-d5.

Measured: **18 occurrences across 11 of 97 packets** -- rare. But the shape is different from the
range form (no digit before the `e`), so rule 9c-ter's instruction ("`<number>e<number>` is a
range") does not cover it, and **5 of the 8 most-affected packets contain no range-`e` at all**, so
they never trigger the packet-level 9c-ter warning either. `doc_15434`'s `e20 nM` sits in a packet
the checker calls clean.

Not fixed in the frozen checker (see D27 on why nothing is being patched mid-run). The prepare-time
repair is the same one D20/D22 need: fix the symbol mapping rather than teach extractors to decode
its casualties one shape at a time. That is now the third distinct shape from one upstream cause.

### D23 addendum — doc_7913 is THREE articles, independently confirmed

The duplicate reader of doc_7913 reports the packet opens with ~2 pages of the *preceding*
dihydropyridine paper -- whose compounds 6a/9a/10a could be mistaken for this paper's labels -- and
ends at the first line of the *next*. The primary reader reached the same conclusion independently.
So the known multi-article packet is three articles, not two, and the contamination is at both
ends. It also carries two independent numbering systems (one per assay table), which is the source
of its 25 ambiguous labels and of its rank-1 position in the duplicate-stem test (D23).
Prevalence across the corpus remains **unmeasured**; three detector attempts have failed.

### D27 — my cross-table fix traded one bug for another (fix ready, held back)

D21 widened `table_ref` matching to allow cross-table pairs, using `re.findall(r'[0-9ivx]+')` over
the whole reference string. That also captures compound numbers and entry numbers, so
`"Table 6, rows for 85 ... and 93 (entry 9)"` scoped verification to tables **6, 85, 93 and 9**, and
a label present in any of them passed. Found by extractor x100-b24.

The error is **permissive only** -- it produces fewer warnings, never a false ERROR, and corrupts no
recorded data. The fix is written and unit-tested in `check_my_submission.next.py` (parse only
numbers that follow the word "table"; handles roman numerals and ranges) but is **deliberately NOT
applied to the live checker**, because the 7 duplicate batches were already running under the
frozen version and patching mid-run would repeat precisely the error recorded as E19 limitation 3.
Apply it as part of the frozen re-run.

**Lesson, the second of its kind tonight (see D17): both self-inflicted checker bugs came from
widening a pattern without constraining what the wider pattern could now match.**

### D26 — the source is wrong (and rule 4b caught it)

doc_117574's prose states the mono-fluoro analogues are "7-F (**40**), 8-F (**41**), 9-F (**42**)",
but its Table 4 assigns 41 = 7-Br and 42 = 7-I, with 8-F = 47 and 9-F = 48 — and the three IC50
values quoted in that same sentence match 40/47/48, not 40/41/42. **The paper misnumbers its own
compounds.** An extractor trusting the prose produces two confidently wrong pairs with correct-looking
quotes; no amount of quote verification detects it, because the quote is faithfully transcribed.

This is the first defect class located in the *source* rather than in our pipeline, and it is the
one argument for the table-verification requirement that nothing else provides: the extractor found
it only by cross-checking the named compounds against the referenced table, which is exactly what
rule 4b and `table_ref` were added to force. **Recorded as a positive result for rule 4b** — the
check has now earned its cost once, against a failure mode that is otherwise invisible.

Prevalence unknown; n=1 confirmed. Cannot be detected automatically without parsing substituent
definitions out of the tables, which is the same prepare-time work D20 requires.

### Detail on D17–D25
### D17 — `_norm` hyphen fix was itself a regression (FIXED)

Joining `drug-\nresistant` into `drugresistant` while leaving a typed `drug-resistant` intact made
*correct* quotes fail. Found by an extractor, not by me. Fixed by stripping all intra-word hyphens
on both sides plus NFKC; later extended to `/`-at-linebreak and U+00AD soft hyphens. Verified on
positive and negative controls. **Lesson: a normalisation that is applied to only one side of a
comparison is a bug by construction.**

### D18 — ligatures, compressed series, OCR digits in labels (FIXED)

`ﬁ`/`ﬂ`/`ﬀ` (NFKC), series notation `12b,c` and `110a-c`, and OCR `lOx` for `10x` / `lOd` for `10d`
all caused false ERRORs. All handled in `_stems_of` / `_quote_names_label` / `_norm` with unit tests.

### D19 — `d` shadowed in `check_my_submission.py` (FIXED)

The submission dict was overwritten by a per-level dict inside the episode loop; renamed to `lvd`.
Found by an extractor. Harmless at the time, but any later top-level check added after that loop
would have read the wrong object.

### D20 — table objects that are furniture, and mislabelled tables (OPEN, prepare-time)

20% of reconstructed table objects (170 of 850) are scheme footnotes, page furniture, download
watermarks or running text rather than data rows. In doc_104859 these are **mislabelled as
"Table 2/4/5/6"**, so `table_ref: "Table 2"` validates against a scheme footnote and a compound
number that happens to occur there passes. This is worse than absence: a missing table is visible,
a junk table silently verifies nothing. Scoping table verification to the referenced table (added
this session) made this failure mode possible; the truncation fallback demotes it to a warning.
The 680/170 split is computable at prepare time, so junk objects can be dropped before extraction.

### D21 — cross-table pairs were unrecordable (FIXED)

My `table_ref` scoping matched a single table, so a parent in Table 4 with its analogue in Table 5
could only be filed as prose. Now parses every table named in the reference. Self-inflicted.

### D22 — ambiguity invisible to the label set (OPEN, severity: silently wrong)

doc_14246's Table 1 is eight sub-tables each restarting at 1: the paper contains eight different
"compound 12" while `compound_labels` holds `12` once. 60 of 73 labels are ambiguous *in the paper*
and 0 are ambiguous *in the label set*, so the packet-level measurement (0.4% of stems, 5 of 97
packets) is a **floor, not an estimate**. Detecting it requires table structure, not the label list.
Related: doc_126114 renders the en dash as "e", so the range 121-123 prints as "121e123", colliding
with the valid label `121e`. Unlike the micro sign this has no safe automatic repair. Both produce
*wrong* molecules rather than missing ones, which is the most damaging class in the corpus.

### D23 — multi-article packet detector: three failures (OPEN, prevalence unmeasured)

Three attempts: front-matter signatures (scored the known doc_7913 as 0, flagged 21 false
positives), page-range counting (contaminated by bibliographies; one packet scored 32 "ranges", all
citations), and duplicate compound numbering (doc_7913 rank 1 of 97 at 25% ambiguous stems,
doc_8441 rank **91 of 97** at 0%). The third fails for a legible reason: doc_8441's bound-in second
article contributed no compounds to ChEMBL, so its numbering never enters the label set. A detector
that depends on the second article having been curated cannot find uncurated ones. **No prevalence
estimate exists.** 13 of 97 packets are pre-1995, where the defect was observed.

### D24 — rule 8 fired on stated design targets (FIXED)

"Single-digit nanomolar potency and >500-fold selectivity" is a pre-specified goal, not an outcome;
it tripped 13 warnings in one paper. Added **rule 8b**: a numeric target set before starting is
allowed, results stay banned. A check that fires on every row trains extractors to ignore it, which
is worse than no check — the rule-8 warning was separately observed firing on 39 of 39 pairs and is
now conditional on an input level also carrying outcome language.

### D25 — contract tensions with no clean resolution (OPEN, by design)

Three were raised independently by extractors and none is a bug:
- **Rules 1 vs 3b on carried-over knowledge.** "Since the amino ethers were quite active, it was
  decided to replace the amine by imidazole" is an SAR observation plus the name of the group to
  install, with no property behind it. Writing it into a level breaks rule 1; inventing a property
  breaks the leading rule. Extractors resolved it by leaving all levels null with
  `no_change_reason`, which converts a real decision into an unexplained comparison.
- **Series parents.** Objectives whose parent is "this series" / "the homobivalent beta-carbolines"
  can only be recorded as `pair_changes: []`, losing the fact that the objective *was* implemented.
- **Jointly attributed parents.** "Analogues of compounds 1 and 2" has no slot: rule 6 forbids a
  plural label and rule 9b forbids guessing.
Recorded, not resolved: the schema is frozen for the pilot.

## Appendix B — Corrections and retractions

Superseded results are preserved deliberately. Each entry: what was reported, how the error
surfaced, the corrected measurement, and what it changes.

**C01 — Yield arithmetic, mixed denominators.** Reported v6cap3 yield as 16.4% by dividing 14,118
rows (1,001 papers) by 85,926 pair_changes (3,277 papers). User challenged it. **Corrected:** on the
971 shared papers, 27,182 pair_changes → 13,733 rows = **50.5%**, 14.1 rows/paper; 1,594 new papers
→ ~22,500 rows (~36,600 total).

**C02 — Edit magnitude measured net size change, not edit magnitude.** Reported "median edit is 1
heavy atom, 77% change ≤2" using `|N_heavy(x′) − N_heavy(x)|`, which scores a C→N swap as a
zero-atom edit. **Corrected (E11a):** by MCS-changed atoms, median **3**, p90 **15**, and only
**49%** change ≤2, with **15.8% changing >10**. The claim "this corpus is local optimisation, not
scaffold hopping" was an overstatement built on the wrong metric.

**C03 — The 0.6% goal-only figure is withdrawn.** Presented as an uncontaminated estimate. Raters
**saw both products**, which changes the question from "how constrained is the design space" to
"can you distinguish these two candidates." Selection bias also applies. What survives: four raters
converged tightly *under that protocol*.

**C04 — Linkage sample size.** Reported 312 linkage observations as n. **Corrected:** 157 unique
pairs clustered in 50 episodes.

**C05 — Stage B leakage contaminated.** The same agent did Stage A and Stage B, so it knew the
products when judging leakage. The 39/31/30 split (70% leaking) is **not a clean estimate**.
Also: Stage B linkage summed to 80% because my flattener mangled dict-valued verdicts; parsed
correctly it is yes 168 (58%) / partly 114 (39%) / no 9 (3%) = 100% of 291.

**C06 — The 61.2% rationale/product mismatch is RETRACTED.** An artifact of my own detector
(E12). At least 44% of flags are explained artifacts. The 621 unexplained rows (4.4%) bracket the
chemists' 3–6% reading but by an untrustworthy route. The "57% satisfied elsewhere in the paper →
wrong-product assignment" inference also falls.

**C07 — Pilot paper selection was biased by me.** I preferred table-rich papers; QSAR papers are
table-rich because of large descriptor tables (doc_55596 had 17 tables, doc_13199 15). I
over-sampled papers that cannot contain design decisions, then generalised about yield from them.
3 of 10 pilot papers are reviews and 3 are QSAR re-analyses. The 19.6% pre-filter is therefore
**untested**, not validated.

**C08 — Paper-type classifier abandoned.** A first-person-marker classifier called doc_12131 (a
1993 primary J. Med. Chem. paper, 57 pairs) "secondary" because 1993 papers use passive voice and
scored 0 first-person hits. The derived "87% concentration is a paper-type effect" claim is
**withdrawn**.

**C09 — Agreement arithmetic.** Reported union 235, pooled Jaccard 59%, mean per-paper 45%. I
matched shared pairs **direction-agnostically** but built the union **direction-sensitively**, so
a pair recorded A→B by one extractor and B→A by the other counted once in the numerator and twice
in the denominator; I also averaged the two zero-pair papers in as 0.00 when they are *perfect*
agreement. **Corrected (E15a):** union **227**, pooled **60.8%**, mean per-paper (non-empty)
**59.8%**, F1 **75.6%**; doc_116195 = 0.688, doc_120426 = 0.857.

**C10 — "Extract until exhaustion" withdrawn.** Proposed after seeing 30-vs-53 pair counts. An
exhaustiveness instruction pushes extractors to attach reasoning to every constructible comparison
— rationale propagation by another name, the exact v6 failure. Precision over recall.

**C11 — Do not compare v6's 47% with v9's 8.6%.** Different validation protocols and different
sampled populations. The comparison requires both corpora through the same blinded,
structure-conditioned assessment on matched examples.

**C12 — Heterogeneity in hypothesis availability withdrawn.** Reported "51% ± 20" across slices and
inferred paper-selection heterogeneity. The binomial sd at n=10 is 15.8%; χ²(4) = 7.53 against a
critical 9.49 → **not distinguishable from sampling noise**. Slice and rater are also confounded by
design. *Additionally:* the χ² is at best approximate because slice percentages average two
correlated ratings per episode, so the withdrawal does not rest on that test.

**C13 — Joint distribution vs marginals did not reconcile** (52% all-three > 51% hypothesis
marginal). Cause: the joint table was **unweighted**, the marginals **corpus-weighted**.
Unweighted: objective 99%, hypothesis 52%, strategy 91%, all-three 52%, obj+str 39%, obj-only 8%.

**C14 — A teammate pattern that did not replicate.** One rater reported leakage tracking relation
type (30% vs 62%/83%) and inferred a goal-sensitivity/leak-freedom tradeoff. Pooled over 4 raters:
46/47/48/53/57% — **flat**.

**C15 — "Goal-swap experiment cancelled" was too absolute.** Dead as a *goal-conditioned* test
(0 cells) but alive as a **strategy-conditioned** test on ~1,951 leak-matched cells.

**C16 — v9 leakage denominator.** First reported over 160 ratings; the ratings rest on **58
distinct rationale texts**. Per-rationale rates are 8.6% / 79.3% / 6.9% / 91.4% (E17).

**C17 — "3.4 eligible pairs per paper".** Wrong by ~6×; the deduplicated figure is mean **21.6**,
median **11.0** (E14).

**C18 — 3.2% structural contamination is "structurally flagged", not a floor.** The detector has
both false positives (legitimate stereochemical probes) and false negatives (intermediates outside
five templates). True prevalence could lie either side.

---

## Appendix C — Scripts and artifacts

| path | purpose |
|---|---|
| [`CONTRACT.md`](CONTRACT.md) | the frozen extractor contract (what external extractors receive) |
| [`check_my_submission.py`](check_my_submission.py) | self-validation; ships with the packets |
| [`DESIGN_NOTES_INTERNAL.md`](DESIGN_NOTES_INTERNAL.md) | internal rationale per rule — **not for extractors** |
| [`build_v9_tasks.py`](build_v9_tasks.py) | PDF → task packet (text, compound labels, reconstructed tables) |
| [`build_audit_packets.py`](build_audit_packets.py) | stratified two-stage audit packets (E05) |
| [`score_audit.py`](score_audit.py) | level availability, κ, linkage by fan-out (E05) |
| [`build_goalswap_bench.py`](build_goalswap_bench.py) | paired goal-swap quadruples (E08) |
| [`AUDIT_PROTOCOL.md`](AUDIT_PROTOCOL.md) | the blind two-stage protocol (E05) |
| `../reconstruct_tables.py` | word-coordinate table reconstruction (PyMuPDF `find_tables()` returns zero on journal SAR PDFs) |
| `data/v9_extraction/tasks/` | 50 built tasks (10-paper pilot drawn from these) |
| `data/v9_pilot/out/` | 20 pilot submissions (E14) |
| `data/v9_pilot100/tasks/` | 100-paper pilot tasks (E19, building) |
| `data/v9_audit/` | E05 packets, ratings, `SAMPLING.json`, `paper_features.json` |
| `data/v9_semantic/` | E07 panel items and ratings |
| `data/v9_goalswap/quadruples.jsonl` | 6,295 quadruples (E08) |
| `data/v9_leak/` | E17 blinded text-only specificity audit |
| `data/v8/leak_v6cap3.jsonl` | the v6cap3 corpus, 14,117 rows — **preserved as baseline** |

**Reproduce the agreement figures**
```bash
# E15a / E16: canonicalise pairs as unordered frozensets before intersecting
python - <<'PY'
# see §E15a; key on frozenset((norm(before), norm(after))) per paper
PY
```

---

## Changelog

| date | change |
|---|---|
| 2026-12-19 | E31 added: frozen gold benchmark INSTRUMENT built (`data/v9_gold/`, 170 items over 67 papers, 640 reviewer-items, seed 20261219, deterministic). Not adjudicated. Empty/thin cells recorded as findings: 4 null edits corpus-wide; E29's three confirmed identity contradictions unreachable from the pair pool, so a `label_identity` item kind was added; unsupported-claim concentrated in 4 papers. Builder: `experiments/covalentformer/v9/build_gold_benchmark.py`. |
| 2026-12-19 | E20 added (inter-extractor agreement, 18/20 duplicates): direction 97.3% and fully predicted by `direction_basis`; pair Jaccard 37.9% driven by absent stopping rule; `intent_pair_link` 47.1% -- a result against E19's own tiering proposal. Defects D27, D28, D23 addendum. |
| 2026-12-19 | E19 added (100-paper pilot, first 67 papers). Defects D17–D25 registered. Rule 8b added to the contract. Checker: cross-table `table_ref`, soft hyphen, `/`-at-linebreak, combined labels, conditional rule-8 warning, `lvd` rename. |
| 2026-12-19 | Document created. E01–E18 recorded; defect registry D01–D16; corrections C01–C18. Schema frozen. 100-paper pilot build started. |

---

## E23 — Scientific faithfulness: 64.0%, and the defect is overstatement, not fabrication

**Date:** 2026-12-19. **Motivation:** faithfulness was the last unmeasured quality axis, and the one
the lead declared non-negotiable. **Method:** 36 reasoning-bearing episodes, stratified over six
strata (population x `source_remove` x `ambiguous`), seed 20261219, judged by three independent
validators with access to the full source packet but not to the answer key, each level scored
`supported` / `overstated` / `retrospective` / `unsupported` / `unverifiable` with quoted evidence.
Scripts: `experiments/covalentformer/v9/aggregate_faithfulness.py`; sample
`data/v9_faithfulness/SAMPLE.json`; verdicts `data/v9_faithfulness/verdicts/v{0,1,2}.json`.

**Result (75 populated levels, 36 records):** supported 48 (64.0%), overstated 20 (26.7%),
retrospective 5 (6.7%), unsupported 2 (2.7%), unverifiable 0. **Target was >=90%: MISSED.**

| level | n | supported | overstated | retrospective |
|---|---:|---:|---:|---:|
| objective | 30 | 73% | 23% | 3% |
| **hypothesis** | 22 | **41%** | **41%** | 9% |
| strategy | 12 | 75% | 25% | 0% |
| constraints | 11 | 73% | 9% | 18% |

Attribution correct 36/36 (100%). Pair link correct 19/22 (86%). Firsthand 67.9% vs review-reported
54.5%. **The `ambiguous` flag does not discriminate** (64.9% flagged vs 63.2% unflagged) — second
independent confirmation it is not usable as a quality filter.

**Interpretation.** The failure is a systematic *generation* bias, not a fabrication problem:
extractors delete the source's hedges when paraphrasing, while the record's own `quotes` field
usually preserves them. Representative examples: "may not be favorable in vivo" -> "is what makes it
unfavourable"; "would be well tolerated" -> "so the change cannot cost binding"; "we also wanted to
determine whether X might reduce cytotoxicity" -> "Reduce the cytotoxicity". Because the evidence
survives in the record, the defect is repairable without re-extraction.

**LIMITATION, stated prominently.** The three validators scored 52.4%, 54.5% and 78.1% on the same
rubric. A 26-point inter-reader spread is comparable in size to the deficit being measured, so
64.0% is a real central estimate but "does it clear 90%" cannot be adjudicated at this n by three
readers. Any production gate on faithfulness needs either more readers or an adjudication step.
A population-weighted figure was not computed: `SAMPLE.json` keys its strata differently from the
aggregator's assumption, and the raw figure is reported rather than a guessed reweighting.

**Decision.** Blinded repair experiment launched before any contract change or re-extraction
(`data/v9_repair/`). The epistemic-preservation rule the lead proposed is PREPARED BUT NOT APPLIED:
the contract is frozen for the running re-run, and E20's lesson (the v7 hedge clause deleted
half-lives, dihedral angles and SAR rankings) means a hedging instruction must be shown not to cost
substance before it ships. The repair brief therefore requires preserved specifics explicitly.

## E24 — Structure-conditioned leakage: 16.7%, and leakage lives in the same field as usefulness

**Date:** 2026-12-19. **Method:** 24 records, each with a REAL resolved parent structure (parent and
product both resolvable to distinct ChEMBL structures), three fresh validators, strict progressive
disclosure: objective -> +hypothesis -> +strategy -> +constraints, committing a concrete proposal,
a confidence and a classification at each level before the next was revealed. The product was
withheld from the task file entirely. Scripts: `aggregate_leakage.py`; task `data/v9_leakage/TASK.json`.

| Input | n | Product-revealing | Informative and open-ended | Too vague |
|---|---:|---:|---:|---:|
| Objective | 24 | 1 (4%) | 8 (33%) | 15 (62%) |
| + Hypothesis | 18 | 2 (11%) | 14 (78%) | 2 (11%) |
| + Strategy | 10 | 2 (20%) | 7 (70%) | 1 (10%) |
| + Constraints | 8 | 1 (12%) | 6 (75%) | 1 (12%) |

Deepest level per record: informative_open 75.0%, **product_revealing 16.7% (target <=10%: MISSED)**,
too_vague 8.3%. Mean confidence 2.5 -> 4.1 -> 4.4 -> 4.2 of 10.

**Interpretation.** All four leaks are `strategy`/`hypothesis` clauses naming a site or a swap
("Place strongly electron-donating substituents at C7 of the fused benzene ring"). The same field is
the only one that makes these design tasks rather than vague wishes: objective alone is 62%
too_vague at confidence 2.5. **Leakage and informativeness therefore live in the same field**, and a
blunt tightening of `strategy` would push the corpus from 75% open back toward 62% vague — exactly
the v7 failure. The fix must be narrow: prohibit naming the specific substituent AND its position,
not prohibit stating a direction. `constraints` never once changed a proposal — it is guardrail
text, not design direction, which has implications for conditioning on it.

**DEFECT D38 (procedural, self-disclosed).** Validators were handed the raw `TASK.json`; two
disclosed that reading it exposed multiple levels at once before level-1 answers were committed.
This compromises the **Objective row specifically**, the row most dependent on strict ordering; the
deepest-level figure is largely unaffected. Cause: my design handed out the data file instead of a
reveal harness that serves one level at a time. Required fix before the representative-100.

## D39 — Molecular identity remains UNMEASURED; the formula cross-check is not an instrument

**Date:** 2026-12-19. An automated check (`verify_molecular_identity.py`) compared the molecular
formula implied by each ChEMBL structure against formulas printed in the packet. Result: of 409
labels in papers stating any formula, 58.4% supported, 41.6% not found. **This figure is not an
identity error rate and must not be quoted as one.** The confound hypothesis (reference drugs lack
elemental analysis) was tested and FAILED: paper-numbered compounds score 57.9%, named drugs 64.5%.
The likeliest explanation is that characterisation data lives in Supporting Information the packets
never contain, and the instrument cannot distinguish that from a mis-mapped `compound_key`.
Molecular identity is therefore still unverified, and the 99.9% molecular-consistency figure (E22)
cannot cover it: consistency sees a mis-mapping as a perfectly sensible pair. An agent-based check
reading the papers' own IUPAC names against ChEMBL structures is in progress.

## E25 — Leakage re-adjudicated: 8.3%, and the leak is in the PARENT, not the prose

**Date:** 2026-12-19. **Motivation:** the lead challenged the four `product_revealing` calls of E24,
arguing that naming a site and a property class may still leave several distinct implementations
open, and supplied a three-category scheme the original panel did not have. **Method:** two
adjudicators, independent of each other and of the original panel, blind to the product and to the
source papers, judged the four flagged records plus four unflagged controls as
`goal_conditioned` / `strategy_conditioned` / `product_revealing`, and were required to NAME at
least three distinct implementations or explain why fewer exist. Artifacts:
`data/v9_leakage/adjudication_{A,B}.json`.

**Result: adjudicators agreed on 7 of 8 records (88%) and on all four contested records.**

| record | A | B | n implementations | outcome |
|---|---|---|---:|---|
| L001 | strategy_conditioned | strategy_conditioned | 6 / 6 | OVERTURNED |
| L010 | strategy_conditioned | strategy_conditioned | 7 / 8 | OVERTURNED |
| L009 | product_revealing | product_revealing | 2 / 2 | upheld |
| L020 | product_revealing | product_revealing | 2 / 2 | upheld |

**Adjudicated product leakage = 2/24 = 8.3% (95% Wilson CI 2-26%), WITHIN the <=10% target.**
E24's 16.7% is superseded; it was computed under a rubric that conflated "names a position" with
"names a compound". That rubric defect was mine: the brief defined `product_revealing` as stating
"the group, the position, or both".

**The scientifically interesting finding.** Both upheld leaks fail through the PARENT, not the
wording. L020's reasoning ("two pairs of side chains lie close together, so joining them") is
ordinary strategy language, but RDKit confirms the parent carries exactly two terminal olefins and
no other pairable handles, so ring-closing metathesis to one macrocycle is forced. L009's objective
is itself a positional scan: holding lipophilicity constant pins the substituent and para-symmetry
leaves exactly {2-F, 3-F}. **Leakage therefore cannot be controlled by a contract rule about
wording.** It needs a structural check on how many implementations the parent admits. Both
adjudicators independently reached the same boundary -- *adjudicate against the parent, not the
prose* -- and the same operational test: *name three implementations a chemist would argue about.*

**Repairability:** L020 is fixable by re-issuing the task with the des-olefin parent, which reopens
ring size, tether chemistry and which pair to join. L009 is not: the positional-scan framing IS the
disclosure. The floor on unfixable leakage in this sample is therefore 1/24 (4.2%).

**DISAGREEMENT, recorded rather than resolved.** B holds that the original panel was systematically
inconsistent (unflagged controls L012/L015 are specified to identical depth as flagged L010);
A holds it was "neither systematically harsh nor lax -- right half the time", with all four controls
clean. Two adjudicators who agree on every contested record do NOT agree on the diagnosis. The
rubric defect is established from the brief's own wording; the claim that the panel applied it
*inconsistently* is one reader's view and is not established.

## E26 — Eligibility waterfall in consistent units; structure resolution is NOT the constraint

**Date:** 2026-12-19. An earlier claim that "molecular identity is the binding constraint" compared
276 EPISODES against 455 PAIRS -- different denominators, so the comparison was void. Recomputed in
both units by `experiments/covalentformer/v9/eligibility_waterfall.py`:

| stage | repr: episodes | repr: unique pairs | pilot: episodes | pilot: unique pairs |
|---|---:|---:|---:|---:|
| all extracted | 147 | 452 | 458 | 1,197 |
| containing reasoning | 120 | 341 | 360 | 870 |
| containing a molecular pair | 117 | - | 284 | - |
| both structures RESOLVED | 117 | 452 | 283 | 1,192 |
| both identities VERIFIED | not measured | - | not measured | - |
| reasoning AND a resolved pair | **90** | | **186** | |

Combined: **276 episodes with reasoning and a resolved pair; 1,644 unique resolved pairs** over 64
papers. **Resolution loses almost nothing** (455/455 representative, 1,194/1,199 pilot), so the
binding constraint is the co-occurrence of reasoning with a recordable pair at the EPISODE level
(120 have reasoning, 117 have a pair, only 90 have both) -- the same channel as D33. The claim that
identity/resolution is the bottleneck is WITHDRAWN. Identity verification nevertheless matters more
now, not less: with resolution near-total, a mis-mapped `compound_key` is the one defect that passes
every check currently in place.

## E27 — Matched-record informativeness: the hypothesis carries the gain

**Date:** 2026-12-19. E24's level table had changing denominators. Recomputed on the SAME records:

| matched, n=18 (records with both levels) | informative and open-ended | 95% CI |
|---|---:|---|
| objective alone | 33% (6/18) | 16-56% |
| + hypothesis | 78% (14/18) | 55-91% |

Per-record transitions: **9 of 18 records rescued from `too_vague` by the hypothesis, 1 worsened.**
Exact two-sided McNemar on 10 discordant pairs: **p = 0.0215**. On the 6 records carrying both
hypothesis and strategy: hypothesis 83% informative / 0% revealing, strategy 67% / 17%.

**Interpretation, with its limits stated.** This is the first evidence for the project's central
premise -- that mechanistic reasoning converts an underspecified objective into an actionable design
problem -- and it survives matching. BUT: n=18 supports the direction, not the magnitude; records
are not independent (several share a paper); the objective baseline of 33% is the LEAST trustworthy
figure in the table because D38's compromised disclosure means some validators had seen later levels
before committing a level-1 answer, which would bias that row optimistically. The claim that
strategy is *detrimental* is NOT supported at n=6 and is withdrawn; the honest statement is that
strategy showed no informativeness gain over hypothesis here while showing nonzero leakage.
Replication under the enforced harness (`reveal_harness.py`) on the 40-record joint sample is the
priority experiment.

## E28 — Blinded repair experiment: 72% -> 92% faithfulness, +15 net levels

**Date:** 2026-12-19. **Method:** an independent agent repaired the 36-record faithfulness sample,
blind to the validators' verdicts, scoped to CERTAINTY (preserve epistemic strength, scope and
conditionality; add no new scientific claim; preserve positions, groups, mechanisms and numbers).
Originals preserved byte-identical. Both arms were then shuffled, stripped of arm labels and scored
by three validators, with BOTH arms of a record going to the SAME reader (round-1 reader effects
could not be ruled out). Scripts: `aggregate_blind_repair.py`; artifacts `data/v9_repair/`.

**Repair activity:** 24 of 75 levels changed, **0 nulled**. Types: hedge_restored 16,
scope_narrowed 5, intention_reframed 2, causality_softened 1. 15 of 24 edits at `hypothesis`.

| arm | levels | supported |
|---|---:|---:|
| original | 75 | **72.0%** |
| repaired | 75 | **92.0%** |

| level | original | repaired |
|---|---:|---:|
| objective | 87% | 97% |
| **hypothesis** | **36%** | **86%** |
| strategy | 83% | 100% |
| constraints | 91% | **82%** (WORSE) |

**TRANSITION MATRIX, blinded arms only** (corrected: an earlier version mixed round-1 non-blind
verdicts into the "original" column and overstated the net gain as +21):

| original (blind) | repaired supported | still defective |
|---|---:|---:|
| supported | 53 | 1 |
| overstated | 16 | 2 |
| **retrospective** | **0** | **3** |

**16 corrected, 1 broken, NET +15** (54 -> 69 of 75).

**NEGATIVE CONTROL:** on the 17 records whose two arms are byte-identical, scorers agreed on
**31/31 level-judgements (100%)**. The +20 pp is therefore the text changing, not reader drift.

**Interpretation and limits.** Repair's effective scope is overstatement ONLY: 16 of 18 = 89%.
It fixed **0 of 3 retrospective** levels, consistent with the pre-registered overlap analysis
showing it edited none of them; an earlier claim that it "generalised beyond its brief" was an
artifact of the mixed baseline and is WITHDRAWN. Information was not lost -- three repairs ADDED
quote-licensed substance the paraphrase had dropped (an 11-12 A separation, "more than 400 genes",
a published-structure basis) -- so the v7 hedge-clause failure did not repeat. Constraints got
WORSE (91% -> 82%), the one place repair may have rewritten what did not need rewriting.

**ATTRIBUTION IS NOT MEASURABLE AS DEFINED.** bs1 scored 11 review-sourced records and failed 0;
bs2 scored 8 and failed all 8. Comparable material, opposite verdicts: bs1 accepted the structured
`source_remove: reported` field as attribution, bs2 required attribution in the reasoning TEXT. The
contract never says which, so the 88% figure is an average of two incompatible rubrics and is
withdrawn. Fix for v9.2: a three-way split (firsthand / reported / reviewer-interpretation) with
explicit in-text attribution required for reported reasoning, and the provenance marker ("which the
authors state") that distinguished an honest speculation record from one reading as a finding.

## E29 — Molecular identity: 91% accuracy at 43% coverage, and the filter does NOT fix it

**Date:** 2026-12-19. **Method:** 100 label->structure mappings, stratified 25 each over numbered /
named_drug / stereochemical / table_scoped, four independent auditors reading the publication's own
IUPAC names, formulas, R-group tables and stereochemical specifications. Coverage (checkable at
all) reported separately from accuracy (of the checkable, how many are right), per the lead's
instruction. 75 of 100 returned so far.

| | total | verified | contradicted | unverifiable | accuracy | coverage |
|---|---:|---:|---:|---:|---:|---:|
| before filtering | 75 | 29 | 3 | 43 | **91%** | **43%** |
| after filtering | 36 | 19 | 3 | 14 | **86%** | 61% |
| (excluded part) | 39 | 10 | 0 | 29 | 100% | 26% |

**THE FILTER IS NOT AN ACCURACY INTERVENTION.** It removes 0 of 3 confirmed contradictions while
removing 10 verified-correct records, so accuracy FALLS 91% -> 86%. It raises coverage by deleting
unauditable records. Framing it as an identity-risk control was wrong: unverifiability and
inaccuracy are different failures and the filter addresses only the first.

**Three confirmed contradictions, all surviving the filter:**
1. `doc_127553` **24b** -- series offset: ChEMBL's 24b is the paper's 24a (4-bromophenyl where
   4-methylphenyl belongs).
2. `doc_50305` **33** -- ChEMBL's own curation error. Verified against the ChEMBL 36 database: doc
   50305 IS the right paper (DOI 10.1021/jm9007399) and ChEMBL itself records key "33" as a
   dichloroanilide; the paper's 33 is a brominated oxazole intermediate. NOT a pipeline defect.
3. `doc_109135` **(-)-21** -- ChEMBL REGISTRATION error: 4,5-dihydrothiazole stored for the
   aromatic thiazole (C18H20 vs the stated HRMS C18H19F6N2O3S2, and an NMR with no ring CH
   protons). Corrected SMILES supplied by the auditor. Two of the three stereocentres RDKit finds
   exist only because of the erroneous saturated ring, so the stereo defect resolves once the
   constitution is fixed -- fix constitution first.

**Per stratum:** numbered 89% acc / 50% cov; named_drug 88% / 44%; stereochemical 92% / 71%;
table_scoped **100% / 14%** -- the last is NOT evidence of reliability, it is evidence of
unauditability, and must not be read as an accuracy result.

**Stereochemistry under the corrected three-way rule** (unspecified-vs-specified = representation;
explicit R-vs-S = contradicted; racemate-vs-enantiomer = its own class): 41 not_applicable,
15 match, 14 representation, 5 racemate_vs_enantiomer, **0 explicit configuration contradictions**.
Two auditors confirmed computationally that no verdict changed under the corrected rule. Where a
paper states configuration, ChEMBL agreed every time, including discriminating cases.

**Coverage diagnosis, the headline finding.** In one batch 11 of 25 labels are not labels any paper
uses -- they are ChEMBL curator indices into figures, Markush tables and SI (`Table 1, Series 5,
76`, `Fig 47, Cpd 11`, `G12`). For one paper the authors number only 1a-16a and never number a
Table 1 structure, so "Series 5, row 76" has **no paper-side referent to be right or wrong about**.
Those records are unauditable by anyone, human or model.

**Correction to an earlier claim:** "ChEMBL introduces an irreducible error rate" was overstated.
We cannot change ChEMBL, but a versioned correction layer (original structure, corrected structure,
supporting experimental evidence, rationale, verification status) is feasible, and the thiazole case
already has its corrected structure and NMR reasoning. The accurate statement is "not fixable in our
mapping code".

**Open escalations:** `doc_120143` M067/M074 possible generation swap between Okombo 2017 and
Mayoka 2019; `doc_46926`'s two tables disagree by one above compound ~100 and assign different
structures to "152"; M050/M068 sit one piece of SI evidence away from `contradicted`; and the
eight sibling ChEMBL keys for one constitution (`10b-36-14(...)`) which the paper reports as
chromatographically distinct substances with distinct Ki -- if they resolve to identical structures
any pair set drawn from them carries same-structure pairs with different measured potencies, noise
shaped exactly like SAR.

## E30 — Series-level identity detection: it ranks, it does not classify

**Date:** 2026-12-19. **Motivation:** E29 showed label->structure errors cluster by series
(doc_49661: 27/27 of series 20; doc_8441: 21 structures; doc_50305: 13 of 18), so the compound is
the wrong unit of checking. **Script:** `experiments/covalentformer/v9/verify_series_consistency.py`
(development only; the frozen v9.2 pilot was not touched). **Corpus:** the mapping tables of
`data/v9_pilot100` + `data/v9_repr20` — 117 papers, 18,978 labels, read-only. **Outputs:**
`data/v9_series_check/`.

**Method.** Labels are grouped into series by stem: the trailing lowercase run is the member variant
(`20l`->`20`), stereo prefixes are stripped (`(-)-21`->`21`), and for hyphenated labels the varying
hyphen position is read off the paper itself (`4-1`->`4` in doc_8441, `10b-1-8`->`10b-8` in
doc_36920). No label format is treated as unreliable — the E29 format filter is not reintroduced.
Per series: dominant Murcko scaffold, the fraction sharing it, the outliers. Three flags, all with
their feature vocabulary derived from the molecules, none encoding the tert-butyl-ester or triazine
signatures: **A** minority core inside a consistent series; **B1** a fragment uniform in one series
that a same-Murcko sibling series lacks; **B2** a ring-heteroatom composition uniform in one series
and rare in the rest of the paper. **The script flags for human verification and never rewrites,
corrects or drops a structure.**

**Results.** 13,977 series (12,888 singletons; 481 with >=4 members — i.e. only 3.4% of series are
large enough to check at all, which is a coverage ceiling, not an accuracy result). 97 flags over 30
of 117 papers, 807 structures: A 19, A_truncated_core 5, B1 64, B2 9.

**Recall against the 6 audited contradictions: 2 of 6, both for the right mechanism.**

| record | paper / label | caught | why |
|---|---|---|---|
| M094 | doc_49661 20l | **yes, B1** | rank 2 of 64; witness fragment `CC(C)(C)OC(=O)CCC` recovered from the data, 27/27 vs 9 of 10 clean siblings |
| M084 | doc_8441 9-12 | **yes, B2** | rank 1 of 9; 19/19 at 5 ring N vs a paper 94% at 4 |
| M023 | doc_109135 (-)-21 | no | the dihydrothiazole is uniform across `20`, `(+)-20`, `(-)-20`, `21`, `(+)-21`, `(-)-21` — internally consistent, so no internal evidence exists. Needs the HRMS, i.e. `verify_molecular_identity.py`. |
| M030 | doc_127553 24b | no | a series offset: 24b and 24a are both in series 24 on the same scaffold. Scaffold consistency is blind to a permutation within a series, by construction. |
| M086 | doc_50305 25u | no | same, 13 of 18 sit on a different letter; series 25's dominance is 0.39 so it fails the consistency gate too |
| M034 | doc_50305 33 | no | a bare singleton label; there is no series |

**This is the headline: three of the four misses are not tuning failures, they are out of scope.**
A within-series label permutation (M030, M086 — and on E29's own evidence the single largest error
mode) and a uniformly-wrong series (M023) leave no internal inconsistency to find. Series
consistency and the per-compound formula check are complementary, not substitutes, and neither
addresses permutation; that needs the paper's R-group table.

**Hand precision (24 type-A flags adjudicated individually, 18 B1, all 9 B2; structures only, papers
not consulted; `data/v9_series_check/manual_spotcheck.json`).**

| flag | n | error-class-consistent | precision |
|---|---:|---:|---:|
| A_minority_scaffold + A_truncated_core | 24 | 10 | 0.42 |
| A_truncated_core alone | 5 | 4 | **0.80** |
| B1 (top 18 by score) | 18 | 1 | 0.06 |
| B2 (all) | 9 | 1 | 0.11 |

False positives on the audit's own 39 `verified` records: 3 (M088, M090, M099), all B1 — 7.7%.

**Two corrections made during the work, both from hand adjudication, neither from the two motivating
papers.** (1) Murcko scaffold changes when an R-group is cyclic rather than acyclic, so a series
with a morpholine amide among its alkyl amides splits into several scaffolds; this was the majority
of type-A false positives. Requiring that a flagged member NOT contain the series' dominant scaffold
cut type A from 86 flags to 24 with no loss of recall. (2) B1's sibling test used the max over
siblings, which let doc_49661's genuinely Boc-protected series 75/76/77 suppress the series-20 flag;
the min (at least one same-chemotype sibling lacking the fragment) is correct and is what recovers
M094.

**Does it generalise past the two papers that motivated it?** Partly, and the honest answer is that
it is a triage ranking, not a detector. B1 and B2 each recover their motivating paper at or near
rank 1 and are each ~1-in-10 right otherwise, because "uniform in this series, absent in a sibling"
is also the definition of a designed analogue series. No structural rule separates a protected
precursor from a designed series without potency, paper text, or a protecting-group vocabulary —
and that vocabulary is exactly the overfit the lead warned against, so it was not added. B2's true
positive is separated from its 8 false positives by `paper_modal_fraction` (0.94 vs 0.51-0.65), but
a 0.9 threshold would be tuned on n=1 and the shipped default stays 0.5.

The one sub-signature that stands on its own is **A_truncated_core** (4 of 5, found by adjudication,
not by either motivating paper): a member whose scaffold is *contained in* the series consensus is
missing part of the core, which is what a synthetic precursor registered under the product's label
looks like. doc_125771 `2b`, doc_126641 `52e/52h/52j` and `51d`, doc_126114 `304f/304g` are the
candidates; none is verified.

**Usable conclusion.** 97 flags over 807 structures is a tractable human queue (E29's audit cost 100
records for 6 findings). Review order: A_truncated_core (5), then B2 restricted to single-chemotype
papers (1), then B1's top 3, then A. Do not quote the flag counts as an error count.

## E31 — Frozen gold benchmark: instrument built, 170 items, NOT yet adjudicated

**Date:** 2026-12-19. **Motivation:** every quality round so far drew a fresh sample and wrote a
fresh rubric, so the sample, the rubric and the pipeline moved together and no comparison was
possible — faithfulness 64.0% (E23) then ~72% on overlapping material (E27), leakage 16.7% (E24)
then 8.3% on re-adjudication (E25), and a specificity gap that was defended three times and then
retracted as 85% paper-ID. A fixed item set with adjudicated reference answers removes two of the
three degrees of freedom.

**Scope and standing constraint.** Development only; the frozen v9.2 pilot run was not touched.
Built from the already-extracted v9.1/v9.1a corpora (`data/v9_pilot100`, `data/v9_repr20`), primary
`__a` submissions only; the 25 duplicate `__b` submissions are a different question
(inter-extractor agreement) and would put the same pair in twice.

**Method.** `experiments/covalentformer/v9/build_gold_benchmark.py`, seed 20261219, deterministic
(identical SHA-256 across reruns). Two-stage design: Stage 1 purposive failure-mode cells filled
scarcest-first, Stage 2 representative backbone (paper type x reasoning depth) and yield cells.
Per-paper cap 4, relieved to 6 for failure-mode cells and recorded. An item is assigned to exactly
one cell; every other cell it matches is recorded. **No verdicts were assigned** — this is the
instrument, not the answers.

**Denominators (distinct, not conflated).** 117 papers = 117 primary submissions; 916 episodes;
255 episodes with no pairs; 3,225 pair records; 3,199 unique `(doc_id, before, after)`; 19
zero-yield papers; 6 low-yield (1–2 pairs).

**Output, 170 items over 67 papers:** 131 `pair`, 22 `episode_no_pair`, 17 `label_identity`.
Adjudication cost **640 reviewer-items** = 257 faithfulness level-decisions (scored per level
independently) + 279 identity leg-decisions + 104 leakage decisions.

| artifact | role |
|---|---|
| `data/v9_gold/CANDIDATES.json` | adjudicator-facing. Anchor + record + evidence. No cells, no detector flags, no prior verdicts. |
| `data/v9_gold/LEAKAGE_TASK.json` | leakage pass, **product withheld**, in the shape `reveal_harness.py` already consumes (D38's structural fix). |
| `data/v9_gold/STRATA_DO_NOT_SHIP.json` | ours. Cells, detector definitions, fill log, denominators. |
| `data/v9_gold/SCHEMA.md`, `FREEZE.md`, `MANIFEST.sha256` | rubric, freeze rules, pre-adjudication hashes. |

**Why strata are withheld from the adjudicator file.** Telling a reader an item came from the
overstatement cell hands them the hypothesis. Detector flags are sampling filters, never verdicts:
"hedge in the source quote, absent from the paraphrase" is a reason to look, not a finding.

**NOT A PREVALENCE ESTIMATE.** Failure-mode cells are purposive oversamples. A rate across all 170
items is not a corpus rate; rates are per cell, reweighted by the recorded denominators for any
corpus-level claim.

**Empty and thin cells — the important findings, stated rather than padded.**
1. **Null edits: 4 pairs exist in the entire 3,225-pair pool, across 3 papers.** All four are in.
   The mode is represented, not measurable.
2. **Identity contradictions are unreachable from the pair pool.** None of E29's three confirmed
   contradictions (`doc_127553` 24b, `doc_50305` 33, `doc_109135` (-)-21) is a leg of any extracted
   pair. A `label_identity` item kind was added — the unit identity is actually decided at — and
   the three enter mixed with 14 blind controls stratified over E29's four label strata. Those
   three carry a prior adjudicated verdict and are therefore **not independent evidence about the
   rate**; they are a calibration check on the adjudication round itself.
3. **Unsupported-claim items are concentrated in 4 papers** (97 eligible pairs, 4 papers). This
   replicates E-series finding that `unsupported` is concentrated, not diffuse. Per-paper and
   per-item effects are not separable in this cell.
4. **Structure-conditioned leakage detects in only 51 pairs / 13 papers** under a site-and-group
   proxy, because `strategy` is populated in a minority of episodes at all.
5. **Paper type has no metadata field in the corpus** and is a regex guess over title, document-type
   line, presence of an experimental section and compound-label count. The deciding signals travel
   with every item and adjudicators are asked to correct it. Treat the 2x4 primary/review backbone
   as approximate until corrections return.

**Known limits of "score without re-adjudicating".** Identity transfers mechanically (label →
canonical SMILES). Faithfulness transfers only through a required `licensed_claim` field — the
strongest statement the paper supports at that anchor — and the grader-vs-human gap must be
measured on first re-score, not assumed. Leakage transfers only through the frozen
`distinct_implementations` sets and must be reported as such, never as "re-adjudicated". All three
are written into `FREEZE.md` §2 with the invalidation conditions in §7.

**Decision.** The instrument is ready for an independent adjudication round. Adjudication must be
blind to `STRATA_DO_NOT_SHIP.json`, and the leakage pass must use different people from the
faithfulness/identity pass, since the latter sees the product structures. The benchmark is never
training data: the 67 `doc_id`s are a paper-level blocklist (`FREEZE.md` §3).

### D41 — packet text can contain MORE THAN ONE ARTICLE (recorded 2026-12-19, pilot NOT interrupted)

**Found by** extractor e02 during the representative-100 run, in `doc_10342` (triazoloacridinones,
J Med Chem 1990): the packet's `paper_text` carries three different articles — the target paper, the
preceding tiazofurin paper's experimental section (including a cell-line paragraph a reader would
naturally take for this paper's methods), and the following PAF-antagonist paper's design
discussion. **Compound numbers 1–6 and 9–14 have three different meanings inside one packet.**

**Why this is the most dangerous defect class found so far.** Every other packet defect (destroyed
tables, lost glyphs, missing labels) DESTROYS information and is visible as absence. This one ADDS
information that looks native. A reasoning quote can be lifted, in good faith and with a correct
verbatim check, from a different paper about different compounds — and the checker cannot catch it,
because the quote genuinely appears in `paper_text`.

**Scope, measured.** A mechanical scan of all 100 representative packets for multi-article
front-matter signals (foreign DOIs, repeated Received/Accepted blocks, multiple volume headers;
flag at >=2 of 3) returns **3 of 100**: doc_92947 (25 foreign DOIs), doc_127491 (5 Received blocks),
doc_10058 (2 Received blocks, 2 volume headers).

**The detector missed the known case.** doc_10342 scores 0 of 3 — a 1990 scan carries no DOI and no
parseable volume header. So **3/100 is a FLOOR, not an estimate of prevalence**, and the true rate
is unknown. Pre-DOI-era papers are exactly the ones the detector is blind to.

**Decision: recorded, pilot NOT interrupted**, per the standing instruction to record noncritical
defects without interrupting. It does not meet the catastrophic-corruption bar on present evidence
(3–4% of packets, and the one confirmed case was caught and handled correctly by the extractor, who
restricted every quote to the correct page block and said so). It DOES mean:
- quote-verbatim checking is not sufficient evidence that a quote came from the right paper;
- cross-article contamination must be a `source_conflict`-adjacent class in v9.3;
- the extraction step that assembles `paper_text` needs a page-range boundary, not a PDF-wide dump.

**Not fixed in v9.2.** Fixing the assembler mid-run would invalidate the frozen packets.

**SECOND CONFIRMED CASE (2026-12-19, later the same day): doc_9720** (Yamamoto, benzothiazoline
Ca2+ antagonists, J Med Chem 1988). Extractor e16b: "The packet contains two articles -- ~60 lines
of an unrelated serotonin/NE-uptake paper precede the title, with its own compounds numbered 1-12."

This **confirms the floor caveat rather than the 3/100 figure**: doc_9720, like doc_10342, is a
pre-DOI scanned paper and scores 0 of 3 on the detector. Both confirmed cases were found by human
reading, neither by the scan. Two of the two confirmed cases are invisible to the instrument, so
the measured 3/100 says nothing about the pre-DOI era, which is where the problem lives.

**THE DETECTOR ALSO HAS FALSE POSITIVES. doc_92947 was flagged (25 foreign DOIs) and is ONE ARTICLE.**
Extractor e14b resolved it before extracting: the 25 foreign DOIs are the per-reference dx.doi.org
links in refs [1]-[34], all appearing after the single `References` header at char 103,034. It
verified single authorship positively -- one masthead/abstract/author block, the running head
"E. Pesce et al. ... 99 (2015) 14e35" on every page break with page numbers 15->35 consecutive, no
second author string, declared DOI matching, continuous compound numbering -- and took no quote from
the reference list.

**So the instrument is wrong in both directions**: 2 of 2 confirmed multi-article packets scored 0
(false negatives, both pre-DOI), and at least 1 of its 3 flags is a false positive (reference-list
DOIs). The 3/100 figure should not be quoted as a rate in either direction. What stands is the
defect's existence and its mechanism, confirmed twice by human reading.

Aggravating factor in doc_9720: the foreign article's compounds are numbered **1-12** and the target
paper's series includes labels such as 3-10, 3-11, 3-12. A quote mentioning "12" is ambiguous
between two papers' compounds, and nothing in the packet marks the boundary.

### D42 — two checker normalisation defects (recorded 2026-12-19, NOT fixed; v9.2 is frozen)

Found by extractor e06 during the representative-100 run. Both make the frozen checker reject
submissions that satisfy the contract, so extractors route around them and the routing is invisible
in the output.

1. **`_norm` strips intra-word hyphens on both sides**, so `hydrogen bonding` != `hydrogen-bonding`.
   A verbatim quote whose hyphenation differs from the packet's fails the quote check.
2. **`_quote_names_label`'s `(?![a-z]{2})` guard makes en-dash damage block label matching
   entirely**: `4a-4e` rendered `4aee` matches no label. In doc_73823 this forced the c/d/e series
   members onto `pair_source: "table"` even though the prose names them.

Neither is fixed: the contract and checker are frozen by hash for the duration of the pilot, and
changing the checker mid-run would mean different packets were validated by different instruments
(the D40 mistake, repeated at the validation layer). Both go into the v9.3 queue.

**Consequence for reading the pilot's results:** `pair_source` is not a clean signal of how a reader
established a pair. Some table-sourced rows are prose-sourced rows that the checker refused.

### E32 — extraction cost per usable pair is wildly uneven, and reviews are the tail

Measured, representative-100 run, from extractor self-reported timings (n=5 papers, one extractor):

| paper | cost |
|---|---|
| doc_73823 (primary, 30 pairs) | ~3 min/pair |
| batch mean | ~5.5 min/pair |
| doc_127491 (**review**, 2 pairs) | **~50 min/pair** |

The review took ~100 min and produced 2 pairs, both with `direction_basis: unknown`; a second reader
could decline both and take the paper to 0. It holds 1 damaged table for 44 pages and 0 of 142
figures were reconstructed.

**Interpretation.** A flat per-paper price for external extraction would pay the same for a 30-pair
primary and a 2-pair review. This is a contracting problem, not only a yield problem. Reviews are
identifiable up front (publication type), so they can be priced differently or excluded; but note
E31 found reviews are also where rule 9g's `reported` / `reviewer_interpretation` values are
exercised at all, so excluding them removes the only material that tests that part of the contract.

### E33 — whole tables vanish from BOTH packet fields, and it is the lead compound's table (2026-12-19)

Reported independently by extractors e05, e09 and e12 during the representative-100 run, then
measured corpus-wide.

**Corpus measurement (all 100 representative packets):** 414 table objects, **148 (36%) are stubs or
watermark fragments**, and **11 packets carry zero table objects at all**. The 36% is a FLOOR: e11
recorded three tables as intact and the checker's rule-4b truncation warnings proved otherwise
(Table 1 stopped at (R)-20, Table 2 omitted exactly the three carbamates the paper's argument turns
on, "Table 3" ran past its own footnote into the next page). **Truncation is silent and extractors do
not catch it by eye** — only the checker warning did. Self-reported "tables usable" notes across this
pilot are therefore biased optimistic.

**The worse class is absence, not truncation.** In 3 of e05's 5 papers an entire table was gone from
`tables` AND from `paper_text` — doc_105774 Tables 1-3, doc_17207 Table 5, doc_126779 Table 3 — and
in each case it was the table holding the paper's own lead compound. doc_117577 (e12) is the extreme:
text is clean born-digital (micro sign, =, +/-, Greek all intact) and all five SAR tables are gone
from both fields, so of 24 pairs exactly ONE carries both values.

**But the aggregate is better than the anecdotes.** Of 1,776 pair records extracted so far,
**1,460 (82%) carry both endpoint values**, 110 (6%) one, 206 (12%) neither — because extractors
recover from `paper_text` when `tables` fails. Table damage raises COST more than it destroys yield.

**Cost consequence, measured.** e05: ~1.5 min/pair mean over 154 pairs, with a 10x spread; the
expensive papers are not the complex ones but the ones whose damage is *recoverable with effort*
(reading numbers by position out of a flattened stream) rather than plainly absent. e11 reports an
11x spread, 1.7-19 min/pair. Two extractors independently conclude: **fixing table reconstruction
would cut external extraction cost more than simplifying the contract.**

### D43 — rule 4e is under-determined and it is worth tens of percent of total yield

Three extractors hit the same fork and resolved it three ways, each documenting the choice (so the
contract's disclosure requirement works; its decision rule does not):
- e12/doc_13375: stopped at the 5 prose-named pairs where a series sentence would license ~25.
- e12/doc_83976: deliberately did NOT stop, recorded all 10, stated the deviation.
- e03/doc_16893: enumerated all 200 parent->derivative pairs from a naming-convention sentence; a
  strict level-1 reading drops 195. That single paper is **18% of the whole corpus's pairs**.

Related under-determined calls, all flagged `ambiguous` by the extractors who hit them:
- **May one compound carry two parents under two episodes?** e05 recorded doc_126779's 7b-7e against
  both 8 (benzylation) and 7a (substituent) as different changes with different stated reasons: 9
  pairs where a one-episode-per-compound reading gives 4-5.
- **Parent choice on staged series** (synthetic intermediate vs previous series' member): would move
  15 before-labels in doc_126779 alone. Named the single biggest divergence source by two extractors.
- **Set-against-set comparisons**: e05's doc_126779 ep5 {9a,9f} vs {7b,7c,7d} justifies 0, 3 or 6.

**v9.3 decision required.** Not a brief fix: the contract must either decide these or declare them
reader's discretion and stop treating the resulting spread as reader error.

### D44 — one checker error class is self-inflicted and cheap to remove
8 of e05's 11 checker ERRORs were ASCII transliterations of micro, beta, degree and angstrom inside
`quote` fields, costing a round-trip on 3 of 5 papers. One contract sentence ("quote fields must
carry the paper's own characters; only your own prose may transliterate") removes the class. Queued
for v9.3; NOT applied, v9.2 is frozen.

### D43-bis — rule 4e is not merely under-determined, it is PERVERSE (2026-12-19)

Extractor e17 found the decisive case, in doc_21666 (NHE-1 guanidines), within a single paper and a
single table:

- For the **mono-substituted** set, one sentence happens to name the parent, so rule 4e **step 1
  fires and stops** -> 21 readable Table 1 rows are dropped, **4 pairs recorded**.
- For the **di-substituted** set, no sentence names a parent, so **step 3 fires** -> all rows are
  kept, **24 pairs recorded**.

Same table, same data quality, same paper. **The contract yields SIX TIMES more pairs where the
authors said LESS.** A paper that explains its own comparison is punished relative to one that does
not; the better-documented chemistry produces the smaller dataset.

This is strictly worse than D43 as previously recorded (three readers resolving one fork three
ways). That was indecision. This is a rule whose output is inversely related to the thing we are
trying to collect.

**Scope at corpus level:** 24% of retained pairs are `explicitly_discussed`, 76%
`systematically_enumerated` (n=1,942 retained pairs over 83 papers at the time of measurement). If
step 1 systematically truncates the discussed cases, the enumerated majority is partly an artifact
of the stopping rule rather than of the literature.

**Not fixed; v9.2 is frozen and this is a contract-semantics decision, not a defect patch.** It is
the first item for v9.3, and it must be resolved BEFORE any external extraction is priced per pair:
a per-pair price under this rule pays least for the papers whose reasoning is most explicit.

### E34 — the extraction bill is the DAMAGE AUDIT, not the pairs (2026-12-19)

Three extractors converged on this independently, in their own words:
- e18: "The expensive failure mode is not the pairs, it is proving what the packet lost... the pairs
  are nearly free and the damage audit is the whole bill." (~1.3 min/recorded pair)
- e15: "The cost is NOT in the pairs -- it is in establishing which values are real." The two
  cheapest papers per pair were simply the two with the least damage.
- e05: the expensive papers are not the complex ones but those whose damage is *recoverable with
  effort* rather than plainly absent.

**Consequence for pricing external extraction.** Per-pair cost tracks PACKET DAMAGE, not scientific
value: e15 spent an hour on 5 pairs from the cleanest reasoning in its batch and 3h20 on 56 pairs
from one stated decision plus bulk SAR. Combined with D43-bis (rule 4e yields 6x more pairs where
the authors said less), a per-pair price pays LEAST for the papers we most want. Price per paper,
or per paper-with-damage-tier; never per pair.

### D45 — range-to-range mappings are the most dangerous construct in the corpus

Named by e18 as the single most dangerous; corroborated by the "respectively" findings from e05,
e09, e13, e15 and e17 (7 lists in one batch alone).

Shape: "ester intermediates 13-19 afforded the target acids 4-10", or "at the 3, 4, or 5 positions
... quinazoline 7g, quinoxaline 7f, and 1,5-naphthyridine 7c". The reader must map two ordered sets
onto each other with nothing but order.

**Why it is worse than it looks:** a list that does NOT balance looks identical to one that does
until you count. e18 found four amino acids against three residues (doc_97607); e14 found nine
compounds against ten (doc_14594); e13 found a 46-48 list whose order does not match the compound
numbers. Where corroboration exists (Experimental-section IUPAC names, ring names, surviving
substituent columns) extractors who checked found both outcomes: e15 checked five lists in
doc_21491 and ALL FIVE held; e09 found a three-way conflict between the chemistry paragraph, the
experimental section and Table 1.

**An external extractor will not corroborate unless the contract requires it.** v9.3 must (a) require
counting both sides of a respectively-list and reporting imbalance, and (b) name the corroboration
sources. Currently `assignment_by_order: true` records the risk but demands no check.

### D46 — rule 2 rejects a pair whose only describing sentence covers a RANGE

e18: four ester pairs were rejected because the only sentence describing the change names "13-19"
and one member. The fix -- quoting the compound's own IUPAC name from the Experimental section --
is not obvious and is not in the contract. Needs an explicit worked example in v9.3.

### E35 — missing `compound_labels` entries are systematically the design PARENTS

e18, across five papers: "the absent labels were almost all design PARENTS or synthons" -- 9 fully
determined pairs lost. The same pattern in every batch this run: allopregnanolone and pregnanolone
(doc_72175), the HTS lead compound 3 (doc_76467), LY289612 (doc_13375), delta-9-THC (doc_14173),
JMV1116 (doc_15485), cholesterol (doc_53879), tamoxifen (doc_17246), compound 8 (doc_118816),
29b -- the paper's most potent compound (doc_13760), the unsubstituted core 11 (doc_97607).

**This is not incidental attrition.** ChEMBL curates what was ASSAYED in the paper; the design parent
is frequently a reference drug, a prior-work compound or a synthetic intermediate, which is exactly
what does not get a compound_record. The loss therefore falls preferentially on the pairs carrying
the paper's own stated reasoning -- the opposite of random. Recorded as the mechanism behind the
selection effect noted earlier: what survives extraction is systematically less design-like than
what the paper argues.

### E35-bis — the missing design parent costs the paper's MOST INFORMATIVE pair, including its failures

Duplicate reader d01, unprompted, on 5 papers: "in 3 of 5 papers the single most informative pair was
lost to a missing design parent, not to packet text damage."

The sharpest case: doc_46752. Compound **7** is absent from `compound_labels`, so the pair 7->8
cannot be recorded -- and **8 is the paper's ONE clear failure**, the only compound that did not
inhibit the effector caspases. *The most valuable negative pair in the paper is unrecordable for want
of one label.*

This sharpens E35. The loss is not merely non-random (falling on design parents); it falls hardest on
**stated failures and stated comparisons**, which are the scarcest and most valuable records in the
corpus -- a design model needs to learn what did not work, and those are precisely the compounds a
paper does not carry forward and therefore ChEMBL may not register.

d01's recommendation, which matches E35's diagnosis: **widen the label set to the compounds the prose
names as parents**, not only the assayed set.

### D47 — regioisomer MIXTURES can never be pairs under rule 6, and organofluorine papers are full of them

doc_46752 assays 10+11, 13+14, 16+17, 21+22, 31+32, 34+35 as inseparable mixtures. Rule 6 excludes
them correctly (a mixture is not a molecule), but that cost 5 further named conversions in one paper,
and e00 reported the same shape earlier in the run. Recurring and structural, not incidental. No
action proposed: the rule is right. Recorded so the yield loss is attributed to chemistry rather
than to a defect.

### E36 — quote verification against the checker's `_norm` is pure overhead, and it is the SECOND biggest cost sink

d01: "Quote verification against the checker's _norm (line-break hyphens, non-overlapping re.sub,
page footers splitting sentences) was the second biggest sink and is pure overhead -- a packet that
preserved sentence boundaries would remove most of it."

Combines with D42 (two `_norm` defects) and D44 (ASCII transliteration in quote fields). Three
independent cost reports now point at the same place: **the quote-checking layer, not the science.**
A v9.3 packet that preserved sentence boundaries plus the three `_norm` fixes would remove a
measurable fraction of external extraction cost without touching the contract's semantics.

### E37 — molecular consistency on the representative-100 cohort: 86.8% consistent (weighted)

Validator vc1, 100 sampled retained pairs, weighted to the 2,534-pair cohort. **All 200 endpoints
resolved**; no pair shares a molregno.

| verdict | raw /100 | weighted |
|---|---|---|
| consistent | 86 | 86.8% |
| extra_change | 9 | 8.0% |
| no_change | 2 | 2.1% |
| consistent_under_alternative | 2 | 2.0% |
| wrong_change | 1 | 1.1% |
| unresolvable | 0 | 0% |

**The split that matters is corrupting vs representational, and the validator drew it itself:**
- **Corrupting, ~6%**: wrong structure-to-text mapping. Six pairs attach a single-point rationale to
  a multi-point delta ("the simple chloro analogue" also swaps pyridyl->phenyl; "alanylamide added"
  also drops a meta-Cl), plus one genuinely wrong change and the 2 null edits. This is the failure
  mode that teaches the wrong attribution.
- **Representational, ~9%**: tautomer mismatch between endpoints (5 pairs, 5.2% wtd) and similar.
  Does not corrupt the mapping; does corrupt the fingerprint. Fixable by normalisation.

**A NEW SYSTEMATIC CHEMBL DEPOSITION FAULT, found incidentally and worth a targeted sweep.** In
doc_21491 all three amide replacements (36 benzamide, 37 nicotinamide, 38 phenylurea) **lost their
amide carbonyls in ChEMBL**. Compound 38 is deposited as an aminal with no carbonyl; 36 becomes
structurally identical to 31 but for an alkoxy. This is per-paper and systematic, not a single bad
record -- the same shape as the doc_49661 / doc_8441 series errors (E29), and it argues the
versioned correction layer should be built around *paper-level* sweeps.

**Null edits reconciled with the earlier 9/4,446 count.** Judged on SMILES exactly as stored, ZERO
pairs here are identical; the 2 surface only after salt stripping (LargestFragmentChooser) -- which
is how the prior check must have counted them. Two further pairs collapse only when stereo is ALSO
stripped, and those are genuine, correctly represented enantiomer/diastereomer edits, NOT null edits.
So the null-edit rate depends entirely on the normalisation applied, and any quoted rate must state
it. The 2 found: a metal complex (free ligand + disconnected Zn; the record's own note says outright
it is not an MMP) and a racemate->enantiomer separation where "racemic" is inexpressible so the only
computable edit is "add HCl", with a real measured delta of 0.04 log.

**`scaffold_differs` (54/100) is nearly uninformative** as a flag: 3 are stereo-only, 25 are one
scaffold inside the other, 11 more share the generic framework. **53 of 54 ARE the described change.**
Only one pair genuinely crosses a series boundary undeclared. Do not use this flag as a defect proxy.

### E38 — leakage on the representative-100 cohort: 14.6% product-revealing at the deepest level

Two passes, 82 items (the 18 of 100 sampled pairs with no populated level are rule-10b records with
nothing to disclose).

**Pass 1 is SUPERSEDED, by my own defect.** `ANSWER_KEY_DO_NOT_SHIP.json` is keyed by bare doc number
("6690"), not "doc_6690", so my task builder resolved zero parent SMILES and all 82 items shipped
label-only. The validator reported 8.5% and flagged the gap itself as its main limitation, which is
the only reason it was caught. Pass 2 rebuilt with 82/82 parents resolved, fresh validator, no access
to pass 1.

| | pass 1 (no parent) | pass 2 (with parent) |
|---|---|---|
| product_revealing (deepest) | 8.5% | **14.6%** |
| informative_open | 86.6% | 79.3% |
| too_vague | 4.9% | 6.1% |

**The parent structure changed or sharpened 73 of 82 judgements (89%)** -- in BOTH directions, which
is why the label-only number was not merely conservative:
- *toward revealing*: "the single stereocentre" determines 2 enantiomers once the parent shows
  exactly one; "lengthen the chain" is unbounded from a label but pins n=2/n=4 from the structure;
  "the smaller of the two alkylthio groups" fixes locus and direction once the parent shows S-Me.
- *toward open*: "the intracyclic aromatic residue" reads unique until you count three aromatics in
  the macrocycle; "a hydroxyl that tolerates a bulkier cap" is 1-of-5 on quercetin.
- *direction flips*: four items where the named position is ALREADY substituted, so the edit is
  replacement or enlargement, not installation.

**Defensible range 2.4%-23.2%**; only 2 of the 12 revealing items are uncontested. Quote the range.

**Replicated across both passes and both cohorts: CONSTRAINTS NARROW NOTHING.** Mean confidence gain
+0.00, **0 upgrades out of 24 items**. They are activity/solubility gates or freeze-the-rest clauses
that confine the edit to one locus without ever naming the group. The earlier cohort found
constraints never once changed a proposal; this is the third independent confirmation. Hypothesis
(+0.93) and strategy (+0.67-0.78) do all the narrowing.

**Adding levels moves items OUT of too_vague, almost never INTO product_revealing**: of 24 upgrades,
22 land on informative_open. No item was ever downgraded.

**The strongest single evidence against leakage is structural.** 18 items in 8 groups carry
byte-identical reasoning; in FOUR of those groups the identical text sits on the IDENTICAL PARENT
with two different products. Identical text + identical parent + different products => the text
cannot determine either. This is a property of the corpus, not of a rubric.

**Per-level comparison limit, stated by the validator:** strategy n=21 and constraints n=24 are not
random slices -- they are the deeper-curated subset -- so "strategy reveals more than objective"
partly measures which papers got a strategy field at all. Only the within-item transition table is
a clean comparison.

### E39 — molecular identity on the representative-100 cohort: 92.3% accuracy at 84.5% coverage

Validator vi1, 100 sampled pairs = 200 endpoints over 60 papers. Coverage and accuracy reported
separately, as required.

| | raw | weighted |
|---|---|---|
| **accuracy** = verified/(verified+contradicted) | **92.3%** (156/169) | 93.4% |
| **coverage** = (verified+contradicted)/total | **84.5%** (169/200) | 85.3% |

Endpoints: verified 156, contradicted 13, unverifiable 29, source_conflict 2.
**Pairs with BOTH endpoints verified: 72/100** -- the number that matters for training.

**Coverage is 84.5% here against 45% in the earlier audit.** Cause: these packets carry the full
experimental section far more often. Evidence types: 64 endpoints from an IUPAC/systematic name, 45
from an elemental-analysis/HRMS formula, 42 from a substituent-table row, 5 from prose. A strict
re-score admitting only the first three gives 92.1% accuracy at 82.0% coverage (69 both-verified),
so the headline is NOT sensitive to that convention. **This retires the standing worry that identity
coverage is capped near 45% and that SI retrieval is required to lift it** -- the earlier 45% was a
property of that sample's packets, not of the method.

**ALL 13 CONTRADICTIONS ARE CHEMBL REGISTRATION ERRORS. ZERO confirmed label-matching errors.**
The mapping picked the record ChEMBL files under the paper's own label; that record's structure is
wrong. This is a different defect from ours and is correctable on our side via the versioned
correction layer.

They are concentrated, not spread -- 13 endpoints in 7 papers, and the largest is systematic:
- **doc_13145, 5 endpoints**: compounds 1, 8, 15, 20, 64 are registered as the COMPLETE ENANTIOMERS
  of the published cyclic pentapeptides. Verified independently: Table 3 gives 8 as
  cyclo(-D-Trp-D-Asp-Pro-D-Val-Leu-) MH+ 611.3193, the mapped record carries the exact mirror, and
  ChEMBL's *other* entry (pref_name "BQ-123") carries the correct configuration. Compound 5 is the
  one correctly registered compound, so the 1->5 pair also encodes a DIFFERENT EDIT than the paper's.
- **doc_15485, 2**: HOE140/icatibant position 9 is Oic (octahydroindole-2-carboxylic acid); the
  mapped structures carry aromatic indoline-2-carboxylic acid, 6 H short. Connectivity, not
  representation.
- **doc_21189, 2**: Table 1's MW column (<1 Da on every clinical reference in the same table) gives
  615 and 769; mapped structures are 480.6 and 557.6.
- **doc_21491, 1**: the phenylurea registered as an aminal -- the same paper's systematic
  carbonyl-loss fault found independently by the consistency validator (E37).
- **doc_97607, 1**: diethyl bis-valinate registered as the dimethyl ester (HRMS and NMR both settle
  it).
- **doc_112668, 1**: stereocentre contradicted.
- **doc_13760, 1**: label 20b resolves to TWO ChEMBL records; one matches the published name and
  analysis, the other is actually the paper's 29b and is keyed under both '20b' and '6b'.

**doc_21491 is now implicated by two independent validators** (identity and consistency) for the same
paper-level carbonyl loss. That is the strongest evidence yet that the correction layer must work by
PAPER-LEVEL SWEEP, not per compound.

### E40 — faithfulness on the representative-100 cohort: 92.5%, UNREPAIRED

Validator vf2, 100 sampled pairs, 159 populated level instances, scored per level independently.
Written incrementally across 16 batches after a first attempt (vf1) fanned out to 12 sub-scorers,
went idle before they reported and produced NO output file at all -- the whole pass was lost. Lesson
recorded: validator briefs must forbid delegation and require incremental writes.

**147/159 supported = 92.5% raw, 92.6% design-weighted** (agreement to 0.1pp means defects are not
concentrated in over-sampled strata). 89/100 pairs fully clean. **0 unverifiable. 1 incoherent.**

| level | supported |
|---|---|
| objective | 63/65 (97%) |
| hypothesis | 42/44 (95%) |
| strategy | **21/21 (100%)** |
| constraints | **21/29 (72%)** |

**This clears 90% WITHOUT a repair pass.** It is NOT the same measurement as the earlier 64%->92%
result: that cohort was 64% pre-repair, this one is 92.5% pre-repair. The plausible cause is rules
9f/9g, written against exactly the overstatement defect -- but this is two different cohorts scored
by different validators, so **no causal claim is made.**

**CONSTRAINTS CARRY 8 OF THE 12 DEFECTS** (28% defective vs <=5% elsewhere), in two shapes:
(a) *result-as-requirement*, 4x retrospective: "PKC potency had to be held" resting on a sentence
    reporting that 21b WAS as active; "keep a substituent at R1" quoted from "indicating the need
    for an R1 substituent" -- a conclusion drawn from compound 5's data.
(b) *purpose clause bolted onto a verbatim fact*, 4x overstated: the held-fixed ring is verbatim,
    "so that the second ring's effect is read on its own" is not.
doc_104720/e4/p8 and doc_21693/e4/p1 record the identical shape CLEANLY, so this is extractor
inconsistency, not a contract hole.

**CONVERGENT CASE FOR DROPPING CONSTRAINTS IN v9.3.** Three independent lines now agree:
- leakage (E38): constraints produce ZERO narrowing, 0 upgrades in 24 items, third confirmation;
- faithfulness (E40): constraints carry two-thirds of all defects;
- extraction cost (E34): they are a field extractors must populate.
A field that adds no information, carries most of the error and costs effort should go.

**Null discipline is the strongest thing in the cohort.** 18 wholly-null pairs, 79 null strategies,
and exactly **2 omissions in 100 pairs**, both mild. Several records argue the null explicitly under
rule 1/3b. The contract's hardest instruction -- decline to invent a rationale -- is being followed.

**Zero unverifiable is itself a finding.** Packet damage is severe and ubiquitous (10+ destroyed
tables, lost micro signs, `±`->`(`), but records DISCLOSE it and several quantify the cost
(doc_122807: 8 of 16 members unpairable; doc_45103: 6 pairs declined and named). No level was
undecidable because of damage. All 6 automated quote-NOTFOUNDs were match artifacts (broken hyphens,
page breaks, ligatures), each verified by eye or grep: **no fabricated quote in 188 scored items.**

**Sensitivity: strict pass ~88%, lenient ~95%**, 20 items flagged at confidence <=3 with the
alternative reading spelled out. Quote 92.5% as the middle reading with that band.

### E41 — JOINT USABILITY: the intersection on one sample

All five validations scored the SAME 100 pairs, so the intersection is computable.

| criterion | raw | weighted |
|---|---|---|
| faithfulness: no defective level | 89% | 88.8% |
| identity: both endpoints verified | 72% | 73.7% |
| identity: neither endpoint contradicted | 91% | 91.9% |
| consistency: consistent | 88% | 88.8% |
| leakage: not product-revealing | 81% | 80.4% |
| **JOINT, strict (identity VERIFIED)** | 45% | **45.5%** |
| **JOINT, practical (identity not CONTRADICTED)** | 63% | **63.7%** |
| JOINT practical AND carries reasoning | 49% | 49.6% |

The strict/practical gap is entirely **unverifiable** endpoints -- absence of evidence, not evidence
of error. 63.7% is the production figure; 45.5% is the floor if positive proof of every structure is
demanded.

**A measurement error of mine, corrected here:** my first intersection scored the 18 wholly-null
(rule-10b) pairs as faithfulness FAILURES because they have no supported level, giving a spurious
33%. A record with no stated reason is not unfaithful -- the contract permits it and E40 confirms the
nulls are correct. Corrected to vacuous-pass, which reconciles exactly with vf2's independent
"89/100 fully clean".

**Joint by enumeration class**: explicitly_discussed 55.2%, systematically_enumerated 66.2%. The
enumerated majority scores HIGHER, because table-derived pairs inherit fewer reasoning defects and
cleaner endpoint identity. This cuts against treating enumerated pairs as the lower-quality tier.

### E42 — duplicate-extraction agreement, all 20 papers, split by brief version as requested

Two independent readers per paper, duplicate reader always on frozen brief v3, blind to the primary.

| comparison | n | pairs identical | pairs within 20% | episodes identical | median rel. diff (pairs / eps) |
|---|---|---|---|---|---|
| **v3-v3 (same brief)** | 12 | 3 (25%) | 8 (67%) | 3 | 18% / 30% |
| **cross-version (v1/v2 -> v3)** | 8 | 2 (25%) | 6 (75%) | 2 | 7% / 24% |
| ALL | 20 | 5 (25%) | 14 (70%) | 5 | 13% / 27% |

**THE BRIEF VERSION DID NOT DRIVE DISAGREEMENT.** Cross-version pairs agree at least as well as
same-brief pairs on every measure (median difference 7% vs 18%). D40 -- the two mid-run brief
revisions -- therefore does NOT confound the yield figures. This was the open methodological worry
the user accepted as a documented limitation; it is now measured and closed. Note the direction: if
anything v3-v3 looks *worse*, which is noise at n=12, not evidence that v3 is harmful.

**Corpus level: 461 pairs vs 436 pairs over the same 20 papers -- 5.6% apart.** Per-paper counts
diverge far more than the aggregate. For a production contract priced and planned in aggregate,
reader variance is ~6%, not ~30%.

**Episode counts disagree MORE than pair counts** (median 27% vs 13%), and the pattern repeats from
the interim check: doc_13145 gave 15 vs 11 episodes with **exactly 63 pairs both times**; doc_6690,
doc_72198 and doc_8136 likewise converge on pairs while differing on episodes. Episode segmentation
is a presentation choice; the pairs are the stable unit. **Do not use episode count as a yield or
agreement metric.**

**The three large divergences are all rule 4e, and they are the production risk:**
- **doc_30775: 30 pairs vs 0.** The duplicate searched the full text, found the only prospective
  statement is series-level, the docking explicitly post hoc, and **Table 1 identifies no parent for
  any row** -- so under its reading no level of rule 4e yields a pair. It reconstructed Table 1
  successfully; zero is a contract judgement, not a table failure. The primary built 30 R-matched
  pairs from that same table. **This is the 6:1 rule-4e spread (D43-bis) at its extreme: 30x.**
- **doc_14594: 51 vs 15.** Same mechanism; the duplicate also found a **broken "respectively" list**
  naming nine compounds against ten, closing by R-group only if compound 45 is dropped, and took all
  mappings from the R-group columns instead (D45).
- **doc_16201: 8 vs 16** -- confirmed by the duplicate's own report as rule 4e level 3 vs level 1.

**Conclusion: inter-reader agreement is acceptable in aggregate (~6%) and the single largest source
of per-paper variance is rule 4e's under-determination, not reader skill, packet damage or brief
version.** Fixing rule 4e is the highest-value change before external extraction -- it is now
implicated by the agreement data, the cost data (E34) and the yield data independently.

New damage artifacts found by this cohort, for the v9.3 packet fix: **the reaction arrow prints as
`f`** ("45 f 49"); prime prints as `0`; `+` prints as thorn (99x in one paper); **en dashes dropped
entirely, fusing ranges** ("0.020.17 L/h/kg" = 0.02-0.17; "compounds 13" = 1-3) -- a silent
corruption worse than a visible substitution, because the fused string parses as a plausible number.

### E43 — the two numbers required before external production

Both computed on existing artifacts at the user's request, 2026-12-19.

**(a) STRICT joint usability restricted to reasoning-bearing pairs.** The 45.5% strict figure
included pairs with no reasoning, which cannot support the primary learning task. Restricted:

| | raw | weighted |
|---|---|---|
| strict joint (identity verified) | 45% | 45.5% |
| **strict joint AND carries reasoning** | **33%** | **32.9%** |
| practical joint | 63% | 63.7% |
| practical joint AND carries reasoning | 49% | 49.6% |

Of the 82 reasoning-bearing pairs in the sample, **40% are strictly usable and 60% practically
usable.** Projection at mean 25.34 pairs/paper: **3,000 papers -> ~25,000 strictly usable
reasoning-bearing pairs; 12,880 papers -> ~107,000.** (The user's table projected 34,589 strict for
3,000; that figure did not restrict to reasoning-bearing. The corrected number is ~25,000.)

**(b) EXACT PAIR-LEVEL AGREEMENT across the 20 duplicates. The user's challenge was correct and my
aggregate-count statement was inadequate** -- equal counts can hide disjoint selections. Measured
properly, by paper-local label pairs:

| comparison | n | median Jaccard (unordered) | median Jaccard (directed) |
|---|---|---|---|
| v3-v3 | 12 | **0.84** | 0.80 |
| cross-version | 8 | 0.79 | 0.79 |
| ALL | 20 | **0.82** | 0.79 |

Pooled: A 460 unique pairs, B 429, **shared 370. Pooled Jaccard 0.713.** 80.4% of A's pairs were also
found by B; 86.2% of B's by A.

**DIRECTION AGREEMENT IS 98.9%** -- only 4 direction disagreements among 370 shared pairs. Readers
differ on WHICH comparisons to record, essentially never on which way round the edit runs. This
matters because direction is the supervised signal.

**FOUR papers reach Jaccard 1.00** (doc_13145 at 63/63 pairs identical, doc_14173, doc_6690,
doc_8136; doc_11945 is 0.95, not 1.00). So the earlier "identical count" finding was not
coincidence: where readers agree, they agree pair-for-pair.
[CORRECTED 2026-12-19: this entry originally said "Five papers reach Jaccard 1.00" and then listed
four at 1.00 plus one at 0.95 -- an arithmetic slip in my own prose, caught by preflight 2
reproducing the figure from the data. The shared-pair denominator is 370, not the 374 I later quoted
in a workstream brief; direction agreement is 366/370 = 98.9% either way.]

**The low tail is entirely rule 4e, confirming E42 from a different direction:** doc_30775 J=0.00
(30 pairs vs 0 -- disjoint by construction), doc_14594 J=0.29, doc_13777 J=0.50, doc_16201 J=0.53.
Remove the three rule-4e papers and the median rises above 0.84.

**Corrected conclusion, superseding the "~6% reader variance" statement of 2026-12-19:** aggregate
pair COUNTS agree to 5.6%, but pair IDENTITY agrees at Jaccard 0.71 pooled / 0.82 median. These are
different quantities and only the second bears on reader reliability. The honest summary is: readers
agree on ~80% of pairs, agree on direction 98.9% of the time, and disagree almost entirely through
rule 4e's enumeration ambiguity.

**Quality gates NOT passed, recorded explicitly** (correcting my "clears every quality gate"):
- **product leakage 14.6% vs a 10% nominal target -- FAILS**, though the defensible band is
  2.4%-23.2% and 4 of the 12 revealing items leak by degree-of-freedom collapse (homologous series,
  stereo-inversion sets) rather than by naming a group.
- **edit consistency 86.8% -- below target**, of which ~6% is corrupting (single-point rationale on a
  multi-point delta) and ~9% representational (tautomer mismatch, normalisation-fixable).

### E44 — CORRECTION: joint usability was understated. 50.6% strict, 38.1% strict-with-reasoning

Found while building the external review export (E45), by recomputing the intersection field-by-
field instead of by recursive verdict-string collection.

**The bug was mine, in the aggregation, not in any validator's verdicts.** My intersection code
walked each verdict record recursively and collected every string that looked like a verdict, then
required all identity strings to equal `verified`. But identity records also carry `stereo_class`
with values `match`, `representation` and `not_applicable` -- perfectly good annotations. Those are
not `verified`, so `all(x == 'verified')` failed, and **21 pairs with sound stereo annotation were
scored as identity failures.**

| | reported (wrong) | corrected |
|---|---|---|
| strict joint | 45.5% | **50.6%** |
| **strict joint, reasoning-bearing** | 32.9% | **38.1%** |
| practical joint | 63.7% | **68.8%** |
| practical joint, reasoning-bearing | 49.6% | **54.7%** |

**Per-instrument marginals were NOT affected** and need no correction: faithfulness 89/100,
identity 72/100 both-verified, consistency 88/100, leakage 12/100 product-revealing. Only the
intersection was wrong.

Corrected projection at mean 25.34 pairs/paper: **3,000 papers -> ~28,900 strictly usable
reasoning-bearing pairs** (not ~25,000); 12,880 papers -> ~124,000 (not ~107,000).

**A second aggregation bug, same export, same cause (reading a shape instead of checking it).** My
first validation-CSV pass read faithfulness verdicts only from the `levels` dict and reported 96/100
clean. The validator stored `constraints` as a **top-level list**, one entry per constraint item,
because an episode may carry several -- so all 29 constraint verdicts were silently dropped, and
since constraints carry 8 of the 12 defects, the clean rate inflated from 89 to 96. Caught by
disagreement with the validator's own independently reported 89/100.

**Lesson, now twice in one day: never aggregate a verdict file by pattern-matching its values.
Read the named fields, and reconcile against the validator's own reported total before quoting.**
Both bugs inflated or deflated a headline; both were caught only because an independent count
existed to contradict them. The export scripts now recompute joint eligibility from named fields
with the definition inline, so it is inspectable rather than trusted.

### E45 — external review package exported

`experiments/covalentformer/v9/export_review_package.py`, `export_validation_csv.py` and
`export_visual_review.py`, written to `~/Downloads/res_pair/` and zipped. Read-only; the frozen
cohort was not touched.

2,534 pairs x 64 columns; 673 episodes (134 with zero pairs, exported deliberately); the 100-pair
validation sample x 81 columns carrying every instrument's per-item verdict, note and quote; 100
unflattened JSONL records; a 51-page visual PDF of 50 depicted examples at seed 424242 across five
strata, **with validation verdicts withheld** so a reviewer judges the examples first; and a README
documenting fields, the `|| `-joined index-aligned multi-value convention, eligibility, the
missing-value convention ('' vs absent key), per-instrument denominators, sampling weights, and the
four known defect classes including the E44 correction.

**99.7% of pairs (2,527/2,534) carry a SMILES for both endpoints** -- a number worth recording,
because structure RESOLUTION at 99.7% and identity VERIFICATION at 84.5% coverage / 92.3% accuracy
are different quantities and have been confused before.

### E46 — external review found three real defects; two were mine. Corrected rates

An external reviewer inspected the exported CSVs, JSONL and structures independently and raised
four concrete claims. **All four checked; three confirmed, one reattributed.**

1. **CONFIRMED, my bug: coherence was absent from joint eligibility.** `doc_92947/e22/p3` was scored
   `joint_strict=True` while its own faithfulness validator recorded `coherent=False`. A pair
   faithful to the paper but attached to a DIFFERENT transformation than it describes cannot train
   the task. Coherence is now required.

| | before | **corrected** |
|---|---|---|
| strict joint | 50.6% | **49.6%** |
| strict joint, reasoning-bearing | 38.1% | **37.0%** |
| practical joint | 68.8% | **67.8%** |
| practical joint, reasoning-bearing | 54.7% | **53.7%** |

2. **CONFIRMED, my bug: case-folded label lookup collapsed two distinct compounds.** doc_16893
   prints `7l` AND `7L` as different compounds with different structures; the export lower-cased
   labels, so `7L` carried `7l`'s molecule. Now exact-match first, folding only where nothing
   collides, and an ambiguous collision returns NO structure rather than a guess. **Corpus-wide
   blast radius exactly 2 rows.** Worth noting the general lesson: compound labels are
   CASE-SENSITIVE and the pipeline must treat them so.
3. **CONFIRMED, not our bug: `5Q2`/`5R2` carry identical SMILES** as distinct keys in ChEMBL -- a
   registration duplicate in the paper already implicated for metal-complex rows (E37).
4. **CONFIRMED exactly: duplicate-structure counts.** Of 2,527 pairs with both structures, **6
   identical as supplied, 19 after largest-fragment stripping, 96 after salt AND stereo stripping.**
   13 of the 19 are doc_16893. The 96 is NOT a defect count -- correctly represented enantiomer and
   diastereomer edits collapse under stereo stripping. This reconciles E37's "0 as stored, 2 after
   salt strip" (which was the 100-pair SAMPLE) with the corpus figure: different denominators.

**THE REVIEWER'S MOST IMPORTANT FINDING, now measured corpus-wide: an episode-level hypothesis need
not explain every pair under it, and usually cannot.** Over the 265 episodes carrying a hypothesis
and the 1,254 pairs they cover:

| pairs sharing one hypothesis | episodes | pairs | % of hypothesis-bearing pairs |
|---|---|---|---|
| 1 | 75 | 75 | **6.0%** |
| 2-3 | 87 | 204 | 16.3% |
| 4-10 | 84 | 489 | 39.0% |
| 11-30 | 18 | 286 | 22.8% |
| 31+ | 1 | 200 | **15.9%** |

**Only 6.0% of hypothesis-bearing pairs have a hypothesis of their own; 38.8% share one across 11+
pairs.** The EN2771->19a case the reviewer raised (episode hypothesis reasons about chlorine; the
recorded product installs a nitro group) sits in an episode serving 12 pairs.

**This is not a tail defect. It is the dominant structure of the corpus under this contract, and
episode-level faithfulness scoring CANNOT detect it** -- the hypothesis is a true statement about
the series and a false explanation of the individual edit. Our 92.5% faithfulness figure is
therefore measuring something narrower than we have been implying: faithfulness TO THE PAPER, not
sufficiency FOR THE PAIR. Both matter; only the first is measured.

**Consequence for v9.3: pair-level reasoning alignment becomes priority 1, above rule 4e.** Rule 4e
determines how many pairs we get; alignment determines whether the reasoning attached to them can
train the task at all. It also reframes the three-dataset split the reviewer proposed (design /
mechanistic reasoning / SAR-outcomes) from a convenience into a necessity: 6.0% is the honest ceiling
for a pair-specific mechanistic-reasoning set under the current contract, unless extraction is
changed to record per-pair rationale explicitly.

### E47 — pair-level rationale APPLICABILITY: 95.2% nominal, 80.7% FIRM. The decisive v9.3 measurement

Two independent auditors, 125-item stratified sample (9 strata: episode size x enumeration class),
111 items complete at the time of this entry (A 48/62 still running, B 63/63 done). Pool: 774 pairs /
149 episodes / 300 parent-episode combinations. Verdicts under the user's four-category scheme;
auditors were told explicitly that an UNSUCCESSFUL experiment is a valid hypothesis test, and that
constructing a plausible chemical link the paper does not state is the auditor's reasoning, not the
paper's (-> `series_context_only`).

| verdict | n | % |
|---|---|---|
| `implements_or_tests` | 106 | 95.5% |
| `different_modification` | 3 | 2.7% |
| `series_context_only` | 2 | 1.8% |
| `insufficient_evidence` | 0 | 0% |

**Weighted 95.2%; excluding the single 200-pair episode, 93.2%. Per parent-episode: 76/81 = 93.8%.**

**THIS REFUTES MY 6.0% FRAMING COMPLETELY, and the user was right to reject it.** I had reported
that only 6.0% of hypothesis-bearing pairs have a hypothesis of their own and called that a ceiling
for pair-specific reasoning. That measured rationale UNIQUENESS. Applicability -- whether the shared
hypothesis actually applies to each edit -- is **95.2%**. A hypothesis covering many designs is not a
diluted hypothesis; in the clearest case it specifies every one of them.

**THE EXPECTED DIRECTION IS INVERTED, and this is the substantive finding.** Applicability does NOT
decay as an episode grows, and enumerated pairs are MORE applicable, not less:

| | applicable |
|---|---|
| explicitly_discussed | **30/34 = 88%** |
| systematically_enumerated | **76/77 = 99%** (45/46 = 98% excluding the 200-pair episode) |
| episode size single / small / medium / large / xlarge | 12/12, 16/17, 24/27, 23/24, 31/31 |

Both auditors found this independently. The mechanism is visible in the largest case: a 7 x 20
combinatorial matrix (polyamino-polycarboxylate tails x sulfonamides) is precisely the situation
where ONE hypothesis genuinely specifies every edit -- "attach tail n at a free
amino/imino/hydrazino/hydroxy position" -- and the auditor verified the tail identity against the
SMILES in all 31 sampled cases. **All four non-applicable explicitly-discussed items sit in
small-to-medium episodes.** The intuition that systematic enumeration dilutes the rationale is
wrong on this corpus; if anything prose-level reasoning is the looser attachment.

**Consequence: the applicability filter is NOT the yield-destroying selection step I expected, and
Amendment 1's worry about it is resolved in the favourable direction.** Applying it costs ~5-7% of
hypothesis-bearing pairs, not the majority.

**13.5% (15/111) are genuine FAILED hypothesis tests** -- predictions the experiment contradicted,
several carrying the authors' own post-hoc reinterpretation (a predicted NH-Asn433 contact that
proved water-mediated; predicted hydrophobic contacts replaced by a Glu223 salt bridge; a loss
attributed to solvation entropy). These are valid supervision and among the most informative rows
in the corpus.

**Honest limits, flagged by the auditors themselves and not to be omitted when this is quoted:**
- **One episode is 31 of 111 items (28%)** and is 15.9% of the hypothesis-bearing pool by itself.
  Both the 95.2% and the 93.2% are reported for exactly this reason.
- **Auditor B found ZERO `series_context_only` in 63 items** while A found 2 in 48. The category is
  demonstrably live, but B's half may have been anchored by the worked example being a
  `different_modification` case. A third blind re-score of a subsample would settle it; it is not
  run, and the rate should be read as an upper bound on applicability.
- **Several borderline items were scored `implements_or_tests` on the paper's stated INTENT while
  the stated CHEMISTRY strains**: a nitro group described as "more hydrophobic", a nitrile as
  "electron-rich", a methyl probing a "bulky substituent" idea. A reader applying the chemistry
  rather than the intent would move all three. The auditors flagged them rather than burying them.
- **A090 is a real parent-assignment error found by structure, not by text**: the hypothesis argues
  replacing a phenyl with smaller groups to cut ClogP, but the recorded parent carries a free
  secondary amine and the edit ADDS a propanamide (MW 396->452) -- lipophilicity and mass go the
  wrong way. The product is a genuine series member; the recorded parent is from the wrong series.
  This is the failure mode structural checking catches and quote verification cannot.

### E47-bis — COMPLETE at 125/125, and the headline needs a second number

Auditor A finished (62/62); combined with B's 63, all 125 items are judged.

| verdict | n | % |
|---|---|---|
| `implements_or_tests` | 119 | 95.2% |
| `different_modification` | 4 | 3.2% |
| `series_context_only` | 2 | 1.6% |
| `insufficient_evidence` | 0 | 0% |

**But 18 of the 119 applicable verdicts are confidence 3.** Auditor A flagged this unprompted and it
is the most important qualification in the result: in those items the hypothesis names only a LOCUS
or a PROPERTY GOAL and nothing that distinguishes one substituent from another at it -- "affinity
differences stem from the tail regions" (so any tail substituent counts), "variation here could
increase the pi-stacking with Arg-85", "add an electron-rich moiety". A stricter grader would read
several as `series_context_only`.

| | nominal | FIRM (confidence 4-5) |
|---|---|---|
| applicable, raw | 95.2% | **80.8%** |
| applicable, weighted | 94.9% | **80.7%** |

**Report both. 95.2% is the ceiling; ~81% is the defensible figure.**

**THE ENUMERATION INVERSION HAS A MECHANISM, AND IT PARTLY DISSOLVES THE FINDING.** A's explanation,
confirmed by the confidence split:

| | applicable | FIRM |
|---|---|---|
| explicitly_discussed | 30/34 = 88% | **29/34 = 85%** |
| systematically_enumerated | 89/91 = **98%** | **72/91 = 79%** |

Enumerated episodes pass more often because they carry **vague locus-level hypotheses that any
member satisfies** -- unfalsifiable rather than well-supported. Explicitly discussed episodes carry
sharp structural claims that a pair can actually FAIL. **On nominal applicability enumerated pairs
look better; on FIRM applicability the ranking reverses.** A put it exactly right: "pass rate and
evidential value run in opposite directions here."

So E47's first reading -- that enumeration is harmless and needs no filtering -- was too generous.
The corrected reading: enumerated pairs are not *mis*-attached, but a large share are attached to
reasoning too vague to constrain the edit. That is a different defect from the one we were hunting
and it is not fixed by selection on `enumeration_class`; it needs a specificity test on the
hypothesis itself. **Recorded as the open question v9.3 does NOT resolve.**

Episode size, FIRM: single 92%, small 88%, medium 71%, large 62%, xlarge 100%. The xlarge 100% is
the single combinatorial-matrix episode where the hypothesis genuinely names each edit; the
large-episode 62% is the real signal, and it does suggest some decay with episode size that the
nominal rate hides entirely.

**Inter-auditor difference in strictness, which must be disclosed:** among applicable verdicts A
scored 15 at confidence 3, B scored 3. B also found zero `series_context_only` against A's 2. A is
the stricter reader. The FIRM figure is therefore not uniform across halves, and a third blind
re-score of a subsample is the right way to settle it. **Not run.**

**Three structural defects found by computing the edit, not by reading the text** -- the strongest
argument for making structural checking part of eligibility:
- **A002/A003 reproduce the canonical defect INSIDE ONE EPISODE**: the halogen/chlorine hypothesis
  with A003 adding F at the named meta position (applicable, and a failed test) while A002 installs
  **OCF3**, which the paper's own change_quote calls electron-DONATING.
- **A044**: the quote describes only a C-4 aminoamide, but the edit also **deletes the chlorine from
  the 7-O-benzyl**, contradicting the paper's own stated strategy to "leave position 7 as it is".
- **A090**: hypothesis argues replacing a phenyl to cut ClogP; the recorded parent carries a free
  secondary amine and the edit ADDS a propanamide (MW 396->452). Right product, wrong series parent.

**Failed hypothesis tests: 18/125 = 14.4%** -- consistent across both auditors (9 each). Genuine
negatives, several with the authors' own reinterpretation: a proposed amide carbonyl giving ZERO
corrector activity; the "most tolerant intracyclic residue" losing 100-fold; a predicted NH-Asn433
contact proving water-mediated.

### E48 — validation infrastructure consolidated: one scorer, and a regression test per ANALYSIS defect

**Motivation.** Six scripts measured the same corpus with six different ideas of what a verdict is
(`aggregate_faithfulness.py`, `aggregate_leakage.py`, `aggregate_blind_repair.py`,
`score_agreement.py`, `measure_molecular_consistency.py`, `eligibility_waterfall.py`). Every
analysis defect in this registry is a consequence of that arrangement: a quantity computed twice,
differently, caught only when an independent count happened to contradict it. Measurement code had
no tests at all, while the extraction checker had 19.

**Artifacts.**

- `experiments/covalentformer/v9_3/score_all.py` — one definition per metric, printed next to the
  number. Importable, so the tests exercise the same functions the CLI does.
- `tests/test_v9_3_scoring.py` — 40 tests, one or more per documented analysis defect, plus
  two that run on the frozen cohort: one asserting `score_all.py` and `export_validation_csv.py`
  agree pair-by-pair on joint eligibility, and one asserting the nine headline rates still
  reconcile with E46 to 0.1 points.
- `tests/test_v9_checker.py` — extended from 19 to 31; `pair_basis` (rule 4e) is now enforced by
  test against the v9.3 checker.

**Reconciliation, the point of the exercise.** `score_all.py` was written from the verdict files
independently of the export path and reproduces E46's corrected figures exactly: faithfulness
89/100, identity 72/100 both-verified with **84.5% coverage and 92.3% accuracy reported as two
numbers**, consistency 88/100, leakage 12/100, joint strict 49.6% weighted, strict-with-reasoning
37.0%, practical 67.8%, practical-with-reasoning 53.7%. Two independent implementations of the
intersection now agree; before E44 there was only one, and it was wrong twice in a day.

**What is new rather than consolidated: CONFIDENCE INTERVALS, CLUSTERED BY PAPER.** Nothing
reported in this campaign had an interval of any kind. Rows within a paper are not independent
draws -- one episode contributed 200 pairs (15.9% of the hypothesis-bearing pool, E46) and
doc_16893 contributes 225 of 2,534 cohort pairs -- so the bootstrap resamples papers, not rows.

95% CIs on the 100-pair sample (60 contributing papers), `--boot 4000`, seed 31415:

| metric | point (weighted) | 95% CI, clustered by paper |
|---|---|---|
| faithfulness clean | 88.8% | 81.9% - 95.0% |
| identity both verified | 73.7% | 60.0% - 83.3% |
| consistency | 88.8% | 81.0% - 94.3% |
| product leakage | 12.8% | 5.1% - 19.8% |
| **joint strict** | **49.6%** | **35.6% - 62.9%** |
| **joint strict, reasoning-bearing** | **37.0%** | **25.4% - 50.0%** |
| joint practical | 67.8% | 55.8% - 77.5% |
| joint practical, reasoning-bearing | 53.7% | 41.7% - 64.9% |

(Endpoints move 1-2 points between bootstrap sizes; quote the draw count with the interval. The
point estimates do not move at all -- they are not bootstrap quantities.)

These intervals are wide and they should be quoted with the point estimates from now on. The
strict-with-reasoning figure that the 3,000-paper projection rests on spans 25%-50%; the
projection inherits that, and a single number for it overstates what 100 pairs from 60 papers can
support. Product leakage at 5.1%-19.8% **spans the 10% target in both directions** -- it is not
measurably above or below it on this sample. The earlier "14.6% vs a 10% target -- FAILS" (E43) and
this cycle's 12.8% are both inside the same interval.

**Yield, reported three ways as required:** median 21.0, mean 25.34, 10%-trimmed mean 21.56 pairs
per paper over the 100-paper cohort; max 225, which alone is 8.9% of all pairs. The mean is the
figure the projections use, and it is 20% above the median for that reason.

**Eight analysis defects now have a regression test each**, every one verified by mutation: the
defect was reintroduced into `score_all.py` and the suite confirmed to turn red (13 mutations, 13
caught, 0 escapes).

1. `stereo_class` treated as an identity verdict (E44) — `identity_endpoints()` reads the named
   `verdict` field only; the recursive string-collecting reading is reimplemented inside the test
   and asserted to disagree.
2. Constraints verdicts stored OUTSIDE `levels`, in a top-level list (E44) — both locations read,
   neither double counted; a 7-of-100 fixture reproduces the 89→96 inflation.
3. Case-folded compound labels (E46.2) — `7l` and `7L` resolve to different structures; a folded
   spelling two structures claim resolves to nothing rather than a guess.
4. Answer-key prefix mismatch — `doc_6690` resolves against a key keyed `6690`, and a genuinely
   missing paper raises instead of looking like an empty one.
5. Mean-vs-median yield — `yield_stats()` has no mean-only form.
6. Field-name errors returning a false zero — `pair_changes` not `pairs` (an episode carrying only
   `pairs` now raises); `{text, quote}` objects not strings.
7. Denominator mixing — `rate()` takes unit-carrying `Count`s and refuses episodes/pairs.
8. Episode count as a yield or agreement metric (E42) — `yield_stats(unit='episodes')` is refused;
   episode counts are reported under a key named `_DESCRIPTIVE_ONLY`.

Four further properties are tested because they were corrections rather than code defects: null
levels pass faithfulness vacuously (rule 10b), coherence is part of joint eligibility (E46.1),
coverage and accuracy have no combined form, and every rate is returned raw and weighted together.

**`pair_basis` is now enforced by test** (rule 4e, the field that makes the 30x inter-reader spread
inspectable): required on every pair, enum-constrained, and `systematic` rejected without a
non-blank `table_ref` or `naming_convention`. The test that the error is *attributable* uses a
minimal single-pair fixture, because every golden pair is `pair_source='table'` and would fail
rule 4 first — measuring rule 4 instead of rule 4e. Three mutations of the 4e checks were
introduced and all three were caught.

**A harness defect found and fixed in passing:** `tests/test_v9_checker.py` ran its
`if __name__ == '__main__'` block ABOVE the three v9.2 tests, so the script runner silently
reported 16 of 19 while pytest collected all 19. The two runners disagreed about how many tests
exist, in the file whose purpose is to stop exactly that class of error. The block is now last.

**Residual, untested, and named so it is not mistaken for covered.** The leakage ladder
(cumulative-level table, deepest-level-reached), inter-extractor agreement (Jaccard, the
direction-agnostic matching that corrected C09) and the blind-repair aggregation are NOT
reproduced in `score_all.py` and have no tests; the figures they produce still come from the
legacy scripts and are not reconciled against a second implementation. `measure_molecular_
consistency.py`'s own normalised-label collision guard is the same bug class as defect 3 above but
is tested only in `score_all.py`'s copy. `verify_molecular_identity.py`'s formula regex is
untested. `aggregate_faithfulness.py` has a silent fallback when the stratum weights are not keyed
as it expects ("raw figures above stand") -- an unmeasured path that could have published a raw
rate as a weighted one. The v9.3 checker is a FORK of the v9 one and has no source-level
shadowing guard: `test_D19_no_variable_shadowing_in_pair_loop` reads the v9 file only, so D19/D29
could recur in `v9_3/check_my_submission.py` undetected.

**Not done, and deliberately so.** The six legacy aggregators are left in place and untouched:
they carry the campaign's provenance and several produce tables (the leakage ladder, the
eligibility waterfall, inter-extractor agreement) that `score_all.py` does not reproduce. The
consolidation claim is that there is now ONE definition of each metric a decision rests on, not
that the old scripts were deleted. Anything quoted from them should be re-derived here first.

### E49 — independent packet ground truth: the v9.2 table floor is 0.04, not 64% intact

Workstream C3, built blind to the repair agent's code and report (it never opened either). 20 papers
with documented failures, 100 real table objects, row counts eye-verified from 170-dpi page renders.

| metric | v9.2 floor |
|---|---|
| **existence recall** (table recovered >= 1 real data row) | **0.04 (4/100)** |
| table recall (tables with GT row labels) | 0.148 (4/27) |
| row recall (222 eye-counted rows) | 0.176 (39/222) |
| value-column recall of recovered tables | 0.75 (3/4) |
| **object precision** (packet "tables" that ARE tables) | **0.125 (6/48)** -- 39 prose, 3 watermark |
| missing-label recall | 0.00 (0/13) |
| corruption recall | 0.00 (0/9) |

**Only FOUR of 100 real tables survived into the `tables` array at all.** One of the four
(doc_118816 T1) recovers all 13 compound IDs but **zero value cells -- the TAK1 IC50 column is
gone**, which is why value-columns are scored separately; row recall alone would call it a success.

**TWO CORRECTIONS TO MY OWN AUDIT LOG, both from this independent measurement:**

1. **"148 of 414 table objects damaged (36%)" UNDERSTATES IT.** C3's classifier finds **255 of 414**
   carry no multi-cell data content, and in its 20-paper set **42 of 48 packet table objects are
   prose or watermark, not tables**. I had called 36% a floor; the floor is roughly 62%.
2. **E35 is substantially WRONG: missing compound labels is largely NOT a failure.** Checking 11
   papers against eye-verified label sets, **9 were complete**. The apparent misses were FORMATTING
   (`9b` stored as `9b; i44`, `16` as `16; SHR0687`) -- the label is present, combined with another
   string. Only two real cases survive: `doc_10058` (labels start at 22, so compounds 1-7, 10,
   15-17, 20 are absent including the prose-named design parents) and `doc_8136` (`VI-1` stored as
   OCR'd `VI-I`). **E35's claim that missing parents are systematic is retracted; it is rare.**
   This also lowers the priority of the label-recovery work in workstream C.

C3 also **rejected two corruption candidates** rather than accept the brief's list: `MMP-13·10d` in
doc_104622 is a legitimate complex dot, and `016.122.302` in doc_112668 is a grant number. And it
**could not find the `0.020.17` fused range** I cited for doc_60171 -- the packet text does not
contain it. I should not have put an unverified example in a brief; that is the fifth brief-writing
error of this campaign and the same error each time (writing from memory of a finding rather than
from the artifact).

### E50 — reconciling a 0.04 table floor with 4,361 table-sourced values. No fabrication

E49 appears to contradict the corpus: 4,361 outcome values are attributed to `source=table`, and
79.1% of pairs carry both endpoint values, yet only 4% of real tables reached the `tables` array.

**Resolved, and the resolution is favourable.** E49 measures the `tables` ARRAY. Extractors read
BOTH that array and `paper_text`, and multiple extractors reported independently that destroyed
tables often survive in `paper_text` as flattened runs ("Tables 1-3 are flattened runs there, not in
`tables`"). Only **30.9% of pairs cite a `table_ref`** at all.

**Direct falsification test on the case E49 names.** For doc_118816, whose Table 1 value column E49
confirms is gone: the extractor recorded **3 of 27 pairs with values, and those 3 cite Table 2, not
Table 1.** It recorded 24 pairs with NO values rather than inventing them.

**So destroyed tables cost VALUES, not fabricated values** -- consistent with E33 (table loss is cost,
not yield), with faithfulness's zero `unverifiable` verdicts, and with records that quantify their
own losses. The integrity of the corpus does not depend on the table pipeline; its COST and its
outcome coverage do.

**Consequence for v9.3 priority: table recovery is worth less for YIELD than I claimed and more for
VALUE COVERAGE.** 20.9% of pairs have no endpoint values at all, and those are the pairs a
property-prediction task cannot use. Recovery should be judged on value-column recall, not on
whether a table object appears.

### E51 — packet repair scored against the INDEPENDENT ground truth: 2.7-3.3x, value columns 13/13

The repair agent (wsC) and the benchmark agent (wsC3) worked blind to each other: C3 never opened
`packet_repair.py` or its report, and built the ground truth from the source PDFs by eye. Scoring
C's output with C3's scorer is therefore a check, not a self-report.

| metric | v9.2 floor | v9.3 repaired | change |
|---|---|---|---|
| existence recall (>=1 real row) | 0.04 | **0.13** | 3.3x |
| table recall (gt-labelled) | 0.148 (4/27) | **0.481 (13/27)** | 3.3x |
| row recall (222 verified rows) | 0.176 (39/222) | **0.469 (104/222)** | 2.7x |
| **value-column recall** | 0.75 (3/4) | **1.00 (13/13)** | every recovered table keeps its values |
| object precision | 0.125 (6/48) | **0.384 (38/99)** | 3.1x |
| missing-label recall | 0.00 | 0.00 | **no change** |
| corruption recall | 0.00 | 0.222 (2/9) | partial |

**Value-column recall of 13/13 is the result that matters**, given E50: destroyed tables cost VALUES,
and 20.9% of pairs carry no endpoint values at all. Every table this repair recovers keeps its value
column -- the doc_118816 failure mode (13 compound IDs recovered, IC50 column gone) does not recur in
the repaired set.

C's own corpus-wide counters, consistent in direction with the independent score: usable table
objects 134 -> 212, stubs 280 -> 173, packets with zero tables 11 -> 3 (9 rescued), watermark-bearing
objects 108 -> **0**, label rows 1,466 -> 2,762, 44 roman-numeral tables recovered.

**C's stub count (280/414) independently corroborates C3's 255/414 and confirms my 148/414 (36%) was
wrong by a factor of ~1.8.** Two agents using different methods agree; my figure was the outlier.

**What did NOT improve, stated plainly:**
- **Missing-label recall is still 0.00.** Neither of the two real cases is fixed. Per E49 this is a
  rare defect, not a systematic one, so it is correctly deprioritised -- but it is not fixed.
- **Corruption recall 2/9.** The unicode restoration catches a minority. The alpha->R and
  plus->thorn substitutions in doc_60171 are the bulk of the remaining miss.
- **Row recall 0.469**: more than half of eye-verified rows are still not recovered.
- **Two regressions**: one packet LOST all its tables under repair (net 9 rescued, 1 lost), and
  prose-contaminated rows rose 190 -> 249. Object precision improved overall (0.125 -> 0.384) but 60
  of 99 objects are still prose.

**Residual loss is therefore large and quantified**, which is the right state to freeze in: per the
standing instruction, recover demonstrated failures, flag what is unresolved, quantify what remains,
and do not chase perfect reconstruction.

### E52 — v9.3 contract consolidation, and a risk it creates

Workstream D: CONTRACT.md 25.1 KB -> 42.7 KB, checker 28.2 -> 42.1 KB, **107 tests passing**
(31 checker + 36 contract + 40 scoring), 0 crashes replaying all 100 real v9.2 submissions.

New rules 1b (parent-conditioned leakage), 1c (retrospective claims, both measured shapes as worked
examples), 8c (D45 respectively-lists with required `order_counts`); rule 2 gains the D46 range
example; rule 5 gains D44 ("a silently corrected quote is indistinguishable from an invented one");
rule 6 gains D47 regioisomer mixtures; rule 4e gains the fixed total mapping to
explicitly_discussed / systematically_enumerated. Constraints are now optional and out of the default
model input. **Two self-contradictions fixed**: the worked JSON example omitted the required
`pair_basis`, and rule 9e's table listed two `source_remove` values while 9g adds a third -- the
exact class of contract/checker disagreement that a test now guards against across every enumerated
field. D42.1 and D42.2 `_norm` defects fixed, plus a dead isinstance guard, an AttributeError and 10
wrong rule citations in error messages.

**THE RISK THIS CREATES, recorded because nobody asked for it:** the contract is now **70% longer**
and the external-extractor constraint is that it must stand alone for paid human readers who never
speak to us. Every v9.2 quality figure was produced by Claude extractors reading a 25 KB contract.
A 43 KB contract is not evidence-neutral -- longer instructions can lower compliance, and we have
measured compliance exactly once (0 checker errors in 100 submissions, on the SHORTER contract).
9f's history is the precedent: a well-intentioned addition stripped scientific substance and had to
be rolled back. **The v9.3 validation must report checker-error and rule-violation rates against the
v9.2 baseline, and a rise is a defect of the contract, not of the extractors.**

### E53 — packet repair, final build: two of my own rules were corrupting values. Both removed

**Date** 2026-12-19. **Artifacts** `experiments/covalentformer/v9_3/packet_repair.py`,
`data/v9_3_packets_repaired/tasks/` (100 packets), `data/v9_3_applicability/packet_repair_report.json`.
`data/v9_repr100/tasks/` is UNTOUCHED — verified by re-hashing a source packet against the
`sha_old` the report recorded, and the script refuses an `--out` inside the frozen cohort.

**Motivation.** E49/E50 put the v9.2 table floor at 0.04 and E51 scored a first repair build at
2.7–3.3x. This entry is the finished build and, more importantly, the **audit of the repair's own
output**, which found two rules that were damaging values rather than restoring them.

**Method.** Old vs new over all 100 known packets, one classifier applied to both: `empty` = no
non-empty cells; `fragment` = <12 non-empty cells; `collapsed` = ≥80% of non-empty rows hold
exactly one non-empty cell (gutters lost); `usable` = otherwise. Note this is a STRICTER stub
definition than the 148/414 (36%) figure the workstream opened with: under it the v9.2 cohort has
**280/414 (67.6%) stubs**, because 153 collapsed tables were not being counted as damage.

**Measured, 100 packets.**

| | v9.2 | repaired |
|---|---|---|
| table objects | 414 | 391 |
| stubs (fragment+collapsed) | 280 | **175** |
| usable | 134 | **216** |
| label-bearing rows | 1,466 | **2,791** |
| packets with zero tables | 11 | **2** (9 rescued) |
| watermark-bearing tables | 108 | **0** |
| prose-contaminated tables | 190 | **103** |

Plus: 44 Roman-numeral tables recovered (invisible to `Table \d`; all 7 tables of doc_10058 were
lost this way), 6,027 text substitutions + 1,121 cell substitutions, 2,333 flags, broken sentence
boundaries 294 → 209, 15 image-only tables in 12 papers detected and NOT OCR'd, 341 compound labels
mined from paper text of which **94 are design parents below ChEMBL's own label floor, across 15
packets** (10/10 correct in a sampled audit: all are author labels attached to a chemical name).

**ROOT CAUSES FIXED** (all four found by reading geometry, not output): in-prose "(Table 2 and
Fig. 2)" was accepted as a caption and opened a region running to the page bottom — the fragment
generator; the region end scanned every block regardless of column, so a Scheme caption in the
OTHER column truncated the table; captions were `Table \d` only; and the gutter vote let a single
page-wide footnote row veto every column boundary — the collapse generator.

**THE TWO RULES I REMOVED, after auditing my own substitutions. This is the finding of this entry.**

1. **`ge_le_before_value` (g/e → ≥/≤) was wrong in 4 of 4 firings.** In "lead tetraacetate
   (4.85 g, 95%, 10.4 mmol)" the `g` is GRAMS, and the rule emitted "4.85 ≥ 95%". A reagent mass
   followed by a percentage yield has exactly the shape the gate looked for, so no tightening is
   available. Removed; ≥/≤ are now flagged and never rewritten.
2. **`ctrl_byte_to_endash` was wrong in the majority of 805 firings.** The control bytes are a
   **per-paper font symbol map, not one lost character**: measured over this cohort they stand for
   the degree sign (350, always before a C), and also for an accented e (Politécnico), a minus
   sign, a multiplication sign, alpha, beta and phi. Rewriting all as en dashes turned "90 °C"
   into "90 –C" and β-cyclodextrin into "–-cyclodextrin". Narrowed to the degree reading only
   (339 applied); the remaining 466 are flagged `ctrl_byte_unresolved`.

**EN-DASH RANGE RECOVERY: a clean negative.** The detector is built and unit-verified (the brief's
`0.020.17` → `0.02–0.17` resolves uniquely once every digit-run suffix is enumerated), but on this
cohort it finds **zero** en-dash range fusions, in prose or in table cells. Of 92 raw fused-decimal
hits, 90 are versions, EC numbers, grants, beamlines or dates; the 2 that remain and 3 others are
fused **NMR shift lists** — a lost comma, not a lost en dash, now reported as its own kind. The
plural-label detector, once gated on the decisive test (a fusion requires that the fused form is
NOT a label the paper uses, while both halves are), drops from 204 hits to 15, none splittable —
those 15 are label-coverage misses, not fusions. **`compounds 13` damage is not present at
measurable rates in these 100 papers**; the examples that motivated the work must come from
elsewhere. No range is ever rewritten by default (`--apply-ranges` is opt-in and off).

**Honest residue.** 175 stubs remain (124 of them collapsed — narrow single-column grids whose
gutters are genuinely unrecoverable from word positions); 12 packets lost usable tables even as the
cohort gained 82 net, and the old extractor's `split_side_by_side` handling of two half-tables under
one caption was NOT reimplemented, which is the likely cause in doc_126152 (6→2) and doc_126779
(7→3). 103 tables still carry prose. 2 packets still have no table. Width selection was chosen by
MEASUREMENT, not argument: scoring label-bearing rows gives 216 usable / 175 stubs, while
subtracting a prose penalty gives 175 / 188 because the penalty also fires on real header and
footnote rows — so prose contamination is reported, not penalised, and the 2,237 pure-prose rows
removed from grids are preserved in each table's `rows_dropped_as_prose`.

**Reversibility.** Every applied substitution is recorded in `repair.repair_log` with offset and
before/after, so the repair inverts exactly; flags and fused ranges are carried but never applied.

**CORRECTION TO E51.** E51 scored an intermediate build. Its "prose-contaminated rows rose
190 → 249" and "one packet LOST all its tables (net 9 rescued, 1 lost)" are both SUPERSEDED: the
final build gives 190 → 103 and `packets_lost_all_tables` is empty. E51's corruption-recall figure
(2/9) was also measured against a build still containing the two defective rules above, so it
describes a repair that no longer exists; it should be re-scored before being cited. The opening
"148 of 414 (36%) stubs" is likewise superseded by 280/414 under the stricter definition — the
earlier figure was not wrong, it counted fragments and watermark fragments but not collapse.

### E51-bis — CORRECTION to E51's caveats; the headline scores stand, two of my caveats were wrong

wsC disclosed that E51 scored an INTERMEDIATE build containing two substitution rules it later
removed after auditing its own output. I re-scored the FINAL build against C3's independent ground
truth.

**The independently-scored headline is UNCHANGED** -- existence recall 0.04 -> 0.13, table recall
0.148 -> 0.481, row recall 0.176 -> 0.469, **value-column recall 0.75 -> 1.00 (13/13)**, object
precision 0.125 -> 0.384, corruption recall 0 -> 2/9, missing-label recall 0 -> 0. The two removed
rules did not touch the 20-paper benchmark, so E51's table is safe to cite.

**But two caveats I published in the readiness report were wrong, and in the favourable direction:**

| caveat as I reported it | actual, final build |
|---|---|
| "prose-contaminated rows rose 190 -> 249" | **190 -> 103, an improvement, not a regression** |
| "one packet LOST all its tables" | **zero packets lost all tables**; 9 rescued, 2 still empty (from 11) |

Final corpus-wide: stubs 280 -> 175, usable tables 134 -> 216, label rows 1,466 -> 2,791,
watermark-bearing tables 108 -> **0**, 1,040 watermark spans removed, broken sentence boundaries
294 -> 209, 6,027 text + 1,121 cell substitutions, 2,333 flags, 44 Roman-numeral tables recovered,
15 image-only tables detected in 12 papers (NOT OCR'd).

**wsC caught two of its own repair rules making things WORSE, which is the behaviour the blind-pair
design was meant to produce:**
1. **`g` -> `>=` was wrong 4 times out of 4.** In "lead tetraacetate (4.85 g, 95%)" the `g` is
   GRAMS; the rule emitted "4.85 >= 95%". A mass followed by a yield has exactly the gated shape, so
   no tightening can separate them. Rule removed; those spans are flagged, not rewritten.
2. **Control-byte -> en dash was wrong in the majority of 805 firings.** The bytes are a PER-PAPER
   font symbol map -- degree (always before C), but also e-acute, minus, multiply, alpha, beta, phi.
   It turned "90 degC" into "90 -C". Narrowed to degree only (339 firings); the other 466 are flagged
   unresolved rather than guessed.

### E54 — the en-dash fused-range damage DOES NOT EXIST in this cohort. Clean negative

I cited `0.020.17 L/h/kg` (= 0.02-0.17) and `compounds 13` (= 1-3) as evidence that en dashes are
dropped and fuse ranges, and put both in a workstream brief. **Two agents independently could not
find them.**

wsC built and unit-verified the recovery (`0.020.17` does resolve uniquely once every digit-run
suffix is enumerated) and then measured: of **92 raw fused-decimal hits, 90 are version numbers, EC
numbers, grant numbers or dates**; the remaining few are fused **NMR shift lists** -- a lost comma,
not a lost en dash. The `compounds 13` detector falls from 204 hits to 15 once gated on the decisive
test (the fused form must NOT itself be a label the paper uses, while both halves ARE), and those 15
are label-coverage misses, not fusions. **Zero range fusions exist in these 100 papers.** C3
separately could not locate the doc_60171 instance and rejected two further candidates of mine as a
legitimate complex dot and a grant number.

**So the artifact is real in the abstract and absent here, and I asserted it as a corpus defect from
memory.** Fifth brief-writing error of the campaign, same cause each time. The recovery code is kept
but rewrites nothing by default. **Recorded as a NEGATIVE result: do not cite en-dash range fusion
as a v9 packet defect.**

### E55 — E35 PARTIALLY REINSTATED: 94 design parents sit below ChEMBL's label floor

E49 (C3) checked 11 papers against eye-verified label sets, found 9 complete, and I retracted E35 as
rare. wsC measured it differently -- mining labels from the paper text and comparing to ChEMBL's
floor -- and found **94 design parents below the floor across 15 of 100 packets, 10/10 correct in a
sampled audit**, plus 341 labels mined in total.

**Both are right; they measure different things.** C3 asked "are the labels ChEMBL supplies complete
as labels?" -- mostly yes, and the apparent gaps were formatting (`9b` stored as `9b; i44`). wsC
asked "does the packet contain the compounds the paper designs FROM?" -- and for 15 papers the
answer is no, because ChEMBL's label set starts above them. doc_10058 is the clear case: all labels
start at 22, so compounds 1-7, 10, 15-17 and 20, including the prose-named design parents, cannot be
recorded at all.

**Corrected position: E35's mechanism was right and my framing of its scope was wrong twice.** It is
not "systematic" (not most papers) and not "rare" (not two cases): it affects **15% of packets** and
costs those papers their design parents specifically -- the highest-value pairs. Label recovery
therefore stays in v9.3, and the benchmark's missing-label recall of 0.00 understates the work done,
because C3's 13-label ground truth covers only 2 papers while the real population is 94 labels in 15.

### E56 — molecular identity correction layer: 6/7 faulty papers caught, and the formula channel is not usable alone

`experiments/covalentformer/v9_3/correction_layer.py`, run over all 100 papers.

**Recall against the 13 adjudicated contradictions (E39):**

| | result |
|---|---|
| label directly flagged | 6/13 |
| endpoint inside a flagged paper | **11/13** |
| **papers holding a known fault** | **6/7** |

**The sweep independently reproduced BOTH validators' paper-level findings by mechanical signal
alone** -- doc_21491's compounds 36/37/38 all flagged with the SAME delta `{O:+1, H:-2}`, which is
exactly a lost amide carbonyl, and doc_13145 caught by a printed-D/L-sequence vs CIP-multiset mirror
test. That is the strongest evidence yet for the paper-level-sweep design over per-compound checks:
the shared delta IS the signal, and no per-compound audit can see it.

**The two misses are both honest and were not forced:**
- **doc_15485** (Oic -> indoline, 6 H): the packet prints no formula for a label that is a peptide
  SEQUENCE. Not mechanically detectable.
- **doc_112668**: the fault is argued from the synthesis route ("hydrolysis cannot touch a remote
  stereocentre"); no printed descriptor contradicts the mapping.

**PRECISION, hand-checked on 17 findings -- the important negative result:**
- **Duplicate-structure channel: 6/8 true positives.** The best channel, and again something
  per-compound auditing cannot see: doc_8136 has four Table VI labels on one molregno; doc_17443 maps
  "42 (isomer A)" and "43 (isomer B)" to the same record.
- **Formula / shared-shape channel: 3 true, 5 false, 1 unresolved.** The failures are overwhelmingly
  PDF text-layer artifacts, not ChEMBL faults -- a middot read as a digit
  (`C22H23N3O2.1.25H2O` -> `O23`), formulas hyphenated across line breaks (`C21H24N4- OS`, which
  actually MATCHES), `Cl` read as `CI`, and formulas belonging to intermediates in the same
  paragraph. Even after adding OCR re-reading, counterion/adduct decomposition and bibliography
  stripping (a `(20)` in a reference list was being read as compound 20), the residue is mostly
  noise. **Consequence: formula-only papers are tiered `review` and NEVER auto-quarantined.**

**28 of 100 papers flagged** (13 strong, 15 review) -- a reviewable load, not a dragnet, which was the
stated bar.

**wsB found and fixed a FALSE POSITIVE of its own, worth recording because of its size:** an earlier
version compared SALT-STRIPPED parents and reported 15 duplicates in doc_16893. ChEMBL correctly
stores `...cc1` and `...cc1.[Zn]` as different records; `FragmentParent` had removed the zinc. That
single defect accounted for 30 flagged labels and ~35 spurious pair quarantines. The duplicate test
now compares structures AS DEPOSITED, and counterion/metal-only collisions are reported separately
and never quarantine. **This is the same class of error as my own stereo_class bug (E44): a
normalisation applied before a comparison that the comparison should not have been normalised for.**

**Quarantine, per the already-fixed decisions:** 244 of 2,534 pairs carry any record -- 189
`quarantine_pair`, 21 `review_queue`, 16 `normalise_only`, 13 generation-training-only, **5
`exclude_from_primary_training`** (both identities contradicted). 21 spurious tautomer edits
normalised with originals preserved in their own fields. 2 pairs correctly blocked by the `7l`/`7L`
case collision returning no structure rather than a guess. No label blacklists; nothing mutates the
answer key or the frozen cohort. `verify_series_consistency.py` left untouched and unwired, per the
standing decision that it ranks rather than classifies.

**Could not verify:** whether the 9 new strong candidates are real beyond the 8 checked by hand;
doc_17246's `{O:+2}` shape across 3 labels remains unresolved.

---

### E57 -- Scoring-integrity preflight: silent weighting fallbacks removed, absence policy made explicit and tested (2026-12-19)

**Motivation.** Preflight check 2 for the v9.3 validation launch. Two defect classes were suspected
across the scorer and the six legacy aggregators: (a) a weighted figure silently degrading to an
unweighted one, and (b) an ABSENT observation silently scoring as a PASS. Both produce a healthy
looking number that is indistinguishable from a measured one.

**(a) Silent weighting fallbacks -- 4 instances found, all removed.**

| file | defect | now |
|---|---|---|
| `v9/aggregate_faithfulness.py` | printed *"(stratum weights in SAMPLE.json not keyed as expected; raw figures above stand)"* and exited 0 | raises `WeightError`; `--unweighted` is the only way to a raw-only figure and labels it |
| `v9/aggregate_faithfulness.py` | `if w is None: continue` -- an unkeyed stratum left the weighted mean with no trace | `lookup_weight()` raises and names the stratum |
| `v9/aggregate_faithfulness.py` | stratum key read `meta['population']`, which is **None on every real record** (the field is `src`) | `stratum_key()` names the fields and raises on a missing one |
| `v9_3/score_all.py` | `float(it.get('weight') or 1.0)` -- a row with no sampling weight silently became weight 1.0 | `row_weight()` raises naming the row; `rate_raw_and_weighted(..., unweighted=True)` / `--unweighted` reports `weighted=None` |

**Finding, recorded because it changes what the v9 faithfulness numbers are.**
`data/v9_faithfulness/SAMPLE.json` carries **`strata: null`**. The weighted block was therefore
never entered at all, and the script's own docstring ("Results are reported raw and
population-weighted") was false for every run it has ever had. The 36-episode level-fidelity
figures are **raw means over six strata of unequal size and are not corpus estimates.** The script
now refuses to run without `--unweighted`, so the claim cannot be made by accident again. **No
previously reported number changes; what changes is what may be said about it.**

**(b) Absence policy -- one decision per metric, declared in `score_all.ABSENCE_POLICY` and tested.**

| metric | absent counts as | why |
|---|---|---|
| faithfulness | **PASS (vacuous)** | rule 10b; 18/100 pairs; scoring them as failures gave the spurious 33%. Now flagged `faith_vacuous_pass`, never incidental |
| coherence | **PASS only with no reasoning** | nothing to disagree with; with a rationale present and no verdict the pair is unmeasured and is refused |
| identity | **FAIL** | `all([])` is True, so the `bool(eps)` guard is the only thing between an unverified pair and a strict pass |
| consistency | **FAIL** | never-checked is not checked-and-consistent |
| leakage | **PASS only with no reasoning** | the probe asks whether the REASONING reveals the withheld product; nothing to leak. Verified on the cohort: **all 18 unjudged pairs are exactly the 18 carrying no reasoning** (0 reasoning-bearing pairs unjudged) |

A reasoning-bearing pair whose leakage or coherence was never judged is now refused joint
eligibility and counted in a new **"WHAT WAS NOT OBSERVED"** block in the report, so a pass granted
by absence is visible on the page. In this cohort that count is 0, so **every E46 headline
reconciles unchanged**: faithfulness 89/100, identity 72/100 both-verified (84.5% coverage / 92.3%
accuracy), consistency 88/100, leakage 12/100, joint strict 49.6% weighted, strict-with-reasoning
37.0%.

**Three further absent-becomes-a-pass instances in the legacy aggregators:**
`100*deepest['product_revealing']/max(1, tot)` printed **0.0% PRODUCT LEAKAGE** over zero parsed
judgements, passing the <=10% target vacuously (now `NoObservations`); `if ca:` printed **nothing**
when the blind-repair negative control formed no twin pair, which reads exactly like a control that
passed (now raises); and `idx.get(doc, ({}, {}))` in `measure_molecular_consistency.py` /
`K.get(doc) or ({}, {})` in `eligibility_waterfall.py` marked every pair of a key-missing paper
`unverifiable` -- the one verdict the report tells the reader *not* to read as an extraction error
(now raises, as `score_all.answer_key_entries` already did).

**(c) Regression tests for the three previously untested legacy metrics.** Each was refactored into
a pure function the tests drive (`ladder_table` / `deepest_rates`; `agreement` / `pooled_and_median`
/ `episode_agreement`; `paired_arms` / `negative_control`), and `score_agreement.py` was wrapped in
`main()` so importing it no longer scans a data directory.

Reference values reproduced on the 20 twice-read papers
(`workspaces/*/out/*__a.json` vs `dup_workspaces/*/out/*__b.json`): **median unordered Jaccard
0.821, pooled 0.713, direction agreement 366/370 = 98.9%.** Two figures in the brief did not
reproduce and are corrected here: the shared-pair denominator is **370, not 374** (98.9% either
way), and **4 papers reach Jaccard 1.00, not 5**. doc_13145 reproduces the E42 example exactly: 15
episodes vs 11, 63 pairs both times, pair Jaccard 1.000. Blind-repair negative control: **31/31
unchanged.**

Two agreement defects were fixed, not just tested: an **empty union now returns `None`**, not 1.00
(5 such papers in the v9_pilot100 set would have entered a median as perfect agreement out of no
observation), and the **leakage headline is the deepest POPULATED rung by ladder depth**, not
whichever entry came last in the list. Unordered and directed Jaccard are reported separately
(1.00 vs 0.00 on a direction-reversed pair) and the per-paper median beside the pooled figure,
which differ by 11 points on this set.

**Verification.** 139 tests pass (`test_v9_checker.py`, `test_v9_3_contract.py`,
`test_v9_3_scoring.py`; was 107 -- 32 added, 2 replaced). **19 mutations injected, 19 caught, 0
missed**: every absence decision, both weighting fallbacks, the leakage depth rule, the 0/0 leakage
rate, the null-classification rung, both Jaccard denominators, the empty-union rule, the episode
refusal, the median/pooled pair, the unkeyed-item count and both negative-control defects.

**Two tests that enshrined the defects were replaced, not deleted:**
`test_missing_coherence_field_does_not_silently_fail_a_pair` asserted a reasoning-bearing pair with
no coherence verdict still passed strict eligibility, and
`test_weight_defaults_to_one_when_the_manifest_has_none` asserted the silent 1.0 default. Both old
readings are reimplemented inside their replacements and asserted to disagree.

**Not verified / out of scope.** `v9/score_audit.py` carries the same pattern
(`w = corpus.get(st, 0)`: a stratum absent from `SAMPLING.json` contributes zero weight silently)
and was NOT in the owned set -- it should get the same treatment. `tests/test_baseline_integration.py`
fails to import on a pre-existing unrelated missing module and was not touched.

### E57 — preflight 2: four silent weighting fallbacks removed, and a weighted block that NEVER RAN

139 tests pass (107 -> +32, 2 replaced). **19 mutations injected, 19 caught, 0 missed.** Every frozen
E46 figure reconciles unchanged.

**THE FINDING THAT MATTERS MOST.** `data/v9_faithfulness/SAMPLE.json` carries `strata: null`, so
**`aggregate_faithfulness.py`'s weighted block was never entered on any run it has ever had**, while
its docstring promised population weighting. The 36-episode level-fidelity numbers are **raw means
over six unequal strata, not corpus estimates.** No previously reported number changes -- what changes
is what may be SAID about those numbers. The script now refuses to run without `--unweighted`, which
labels its output as raw.

Four silent fallbacks removed: the "raw figures above stand" exit-0 path; `if w is None: continue`
(an unkeyed stratum left the weighted mean with no trace); a stratum key reading
`meta['population']`, which is **None on every real record** (the field is `src`); and
`float(it.get('weight') or 1.0)` in `score_all.py`, where a weightless row silently became weight 1.0.

**I fixed a fifth myself**, in `score_audit.py` (outside pf2's owned set): `w = corpus.get(st, 0)` let
a stratum absent from `SAMPLING.json` contribute weight 0 silently, so a whole stratum could vanish
from the printed WEIGHTED column with no trace. Now raises.

**Absence policy, now declared in `score_all.ABSENCE_POLICY` with one tested decision per metric:**
faithfulness PASS (vacuous, rule 10b) · coherence PASS only when there is no reasoning · identity
FAIL · consistency FAIL · leakage PASS only when there is no reasoning.

pf2 **verified the leakage pass empirically instead of assuming it**: all 18 unjudged pairs are
exactly the 18 carrying no reasoning, with zero reasoning-bearing pairs unjudged. A reasoning-bearing
pair now cannot gain joint eligibility through a missing judgement, and a new **"WHAT WAS NOT
OBSERVED"** block puts any pass-by-absence on the page.

**Three further absent-becomes-pass instances in legacy code, all now raising:**
- `.../max(1, tot)` printed **"0.0% PRODUCT LEAKAGE"** over ZERO judgements -- vacuously passing the
  <=10% target. This is the same shape as Amendment 4's unfailable-criterion problem, in code.
- `if ca:` printed NOTHING when the blind-repair control formed no twin, reading exactly like a
  control that passed.
- `idx.get(doc, ({},{}))` marked every pair of a key-missing paper `unverifiable` -- the one verdict
  the report explicitly tells readers NOT to read as extraction error.

**Two agreement defects fixed, not merely tested:** an empty union now returns `None` rather than
1.00 (five papers in v9_pilot100 would have entered a median as PERFECT agreement out of no
observation), and the leakage headline is the deepest populated rung by ladder depth rather than
whichever entry came last.

**Two reference values I supplied did not reproduce, and pf2 was right:** the shared-pair denominator
is **370, not 374**, and **4 papers reach Jaccard 1.00, not 5** -- E43 above is corrected in place.
The 5-papers figure was an arithmetic slip in my own prose (I listed four at 1.00 and one at 0.95,
then wrote "five"); the 374 was a transcription error into a brief. Sixth brief-writing error of the
campaign. Median Jaccard 0.821, pooled 0.713 and direction agreement 98.9% all reproduce exactly, as
does doc_13145's 15-vs-11 episodes with 63 pairs both times.

### E58 — preflight 1: packet regressions eliminated, and the cause split by measurement

Entry written by me on pf1's behalf: it was told not to edit this file and correctly declined, then
said so rather than leaving the gap unrecorded.

**The 12 packets that lost usable tables, cause split by measurement rather than assumed:** 7 were
the missing `split_side_by_side` (the rebuild emitted a side-by-side pair as ONE merged grid;
doc_126152 had three such regions) and **5 were genuine losses** where the rebuild picked the narrow
read or missed a region. So my guess that the absent split was "the likely cause" was right for 7 of
12 and wrong for 5.

**Fix:** `experiments/covalentformer/v9_3/table_merge.py` ports the split back (with an added check
that both halves still read like a table, so a repeated sub-header cannot cut a good table in two).
Every packet now carries `tables_original` -- the verbatim pre-repair list, verified byte-identical to
the v9.2 packet on all 100 -- and `tables` is every rebuilt table PLUS every v9.2 table the rebuild
does not restate. Each table object records `source`, `selection_reason`,
`content_coverage_by_repair` and `classification`.

**The selection unit was settled by measurement, which is the methodologically interesting part.**
Coverage over CELLS is too brittle -- the rebuild re-cuts gutters, so `2.9 ± 0.8` and `2.9` / `± 0.8`
disagree -- and it kept 104 of 134 v9.2 tables as "unique content", roughly one redundant copy per
packet. Coverage over **labelled rows** (label + >=50% of its tokens) keeps 76. Rows chosen. Keep
policy was then measured at three settings: `usable` (shipped), `usable+lost`, `any`; the two wider
settings buy **zero** extra recall while costing precision (0.3922 -> 0.3846) and adding a second
watermark object, so they were rejected. The stubs remain available in `tables_original`.

**Verification, all 100 packets:**
- **Zero packets lose usable tables.** Usable: 134 original -> 219 rebuild alone -> **297 shipped**.
  78 v9.2 tables kept alongside across 44 packets.
- **56 v9.2 usable tables judged superseded, every one at fact coverage 1.00** -- not a single
  labelled row was dropped as "covered" on partial evidence.
- Label-bearing rows 1,466 -> **3,588**; the 9 rescued packets preserved (11 -> 2 with zero tables).
- **The guard fails loudly, proven end to end:** `--keep-original none` exits 2 and names the 5
  papers.
- **Independent benchmark improved on every axis** (`packet_benchmark.py` unmodified): existence
  0.13 -> **0.14**, table 13/27 -> **14/27**, row 104/222 -> **122/222**, value-column 13/13 ->
  **14/14**, object precision 0.3838 -> **0.3922**. Label recall (0/13) and corruption recall (2/9)
  unchanged. v9.2 floor cleared on every axis.

**One gain traded away, disclosed:** watermark-bearing shipped tables is **1, not 0** -- doc_119373
Table 5. Stripping its watermark shards would have demoted it out of `usable` and failed the guard,
so it ships dirty. pf1 notes that table is a weak "usable" anyway: its gutters are lost and a stray
`20` from the watermark column is what the metric counts as a label row. The clean v9.2 form is in
`tables_original`.

### E59 — preflight 3: the pipeline runs end to end, and 11 integration breaks only visible when connected

All seven stages ran on 6 known-failure papers. **Every known identity fault caught at paper level**
(doc_21491 shared-delta SHAPE, doc_13145 stereo mirror, doc_8136 duplicate structures, doc_16893
case-collision separated from metal-only collisions; doc_60171 correctly silent, its faults being
textual not identity). Zero crashes. Originals verified preserved by hash.

**Every v9.2 submission FAILS the v9.3 checker** -- correct behaviour, since v9.3 requires
`pair_basis` -- with 4 to 56 errors per paper and empty stderr.

**Three BLOCKING breaks, fixed by me after the report:**
- **F1**: `packet_repair` mines below-the-floor design parents into `compound_labels_mined`, but the
  checker read `compound_labels` only and **hard-errored on the labels the repair had just rescued**
  (`before='1' is not in compound_labels`). An extractor could not have used the repaired packets at
  all. Fixed: mined labels accepted, with a warning marking their weaker provenance. **This is the
  single most valuable thing the smoke test found** -- every component passed in isolation and the
  chain was unusable.
- **F4**: the case-collision quarantine lowercased labels before testing group membership, so BOTH
  `7l` and `7L` were discarded under a reason whose own name asserts no structure was returned --
  while the index resolves each to its own distinct structure. Fixed to fire only on genuine
  non-resolution.
- **F6**: `export_review_package.py` silently dropped **`pair_basis`**, the one field v9.3 adds,
  because it was absent from `PAIR_COLS` and `DictWriter` uses `extrasaction='ignore'`. Reviewers
  would never have seen it. Fixed, with `naming_convention`.

**Open, recorded, not blocking:**
- **F3**: `correction_layer.main()` defaults to the FROZEN packets, so sweeping the repaired ones
  changes nothing even where tables go 0 -> 8. Only `sweep_mw` reads `tables`, and it fires on 1/100.
- **F5**: `score_all.py` mentions neither quarantine, correction layer nor repaired packets -- every
  figure is over the UNCORRECTED cohort. Addressed in E60.
- **F7**: `STRUCTURAL_BENCHMARK.json` is consumed by nothing. **No structural-anomaly detector
  exists**; the benchmark is a fixture with no consumer, which is exactly what asking pf3 to
  "actually execute it" was for.

### E60 — F5: scoring now reads the corrections, and the correction "gain" is PURE DENOMINATOR

Entry written by me on f5's behalf (it was barred from `v9/` and said so rather than leave the gap).
174 tests pass. `score_all.py` reports three views with per-metric exclusion cost.

**Audited 100-pair sample, 60 papers, boot=2000:**

| metric | RAW (n=100) | CORRECTED (n=88) | QUARANTINED (n=12) |
|---|---|---|---|
| joint strict (wtd) | 49.6% | 55.9% | **0.0%** |
| strict + reasoning | 37.0% | 41.7% | **0.0%** |
| practical | 67.8% | 74.1% | 18.2% |
| identity accuracy | 92.3% UNCERTAIN | 100.0% **MET** | 44.9% **MISSED** |
| faithfulness clean | 89/100 | 90.9% | 75.0% |
| leakage | 12/100 | 10.2% | 25.0% |

RAW still reproduces E46 exactly, now also with the correction layer loaded.

**THE FINDING. The quarantine is selecting hard -- and the improvement is entirely denominator.**
Not one quarantined pair was strictly usable (0/12), its identity accuracy is 44.9% [26-74] MISSED
and its leakage 25% vs 12%, so the quarantine is demonstrably not blind. **But audited usable pairs
go 37 -> 37: mean within-paper delta +0.0000 [0, 0], 0 discordant papers of 60.** Every point of the
+6.27pp strict improvement comes from removing 12 rows from the denominator, not from gaining a
usable example. **This is exactly the error Amendment 5 was written to prevent, caught by the
instrument Amendment 5 required**, and the decomposition now prints on the same line as the figure.

A rate that rises only because the denominator shrank is not an improvement in what we can train on.
Under Amendment 6's per-paper usable-yield metric the correction layer scores **zero gain** -- which
is the honest number, and the one to carry into the production decision.

**A paper can be emptied.** Cohort-wide, 194 of 2,534 pairs leave primary training (244 records; 50
carry non-removing scopes) across 18 papers, pairs/paper median 21 -> 18. **`doc_21189` loses 15 of
15 and `doc_13145` 56 of 63.** The policy's "preserve unaffected pairs from the same paper" is true
pair-by-pair and still empties a paper, because for those two papers the identity fault is systemic
(doc_13145's five peptides are registered as complete enantiomers). Pair-level quarantine was the
right decision and this is its honest consequence, not a defect in it.

**Criterion 5's pre-registered numbers mixed denominators**, now separated and both named: 15.5%
[7.1-24.8] over reasoning-bearing pairs (12/82) and 12.8% [5.5-21.0] over all pairs, the latter
reconciling with the audit's 12.8% [5.1-19.8]. **Both UNCERTAIN against <=10%** under Amendment 5's
three-word verdict.

**Mutations: 3 injected, all caught** -- deleting the exclusion (6 tests fail, both guards), collapsing
the scopes so `normalise_only` excludes (4 fail, so the guard is NOT satisfiable by over-excluding),
and screening extreme-baseline papers out of the pairing (6 fail, Amendment 5). The mutation tests
re-run at suite runtime, so the guards stay self-checking.

**Honest limits f5 stated:** no v9.3 extraction exists, so "newly recovered pairs" is reported as
`UNMEASURED: NOT zero` behind a `--recovered` hook with a test proving a recovery enters the same
per-paper delta -- **the per-paper comparison is currently one-sided, removals only.** And the
per-paper yield is thin: 100 pairs over 60 papers, 53 at an extreme raw value, all included and none
screened, so the [0,0] interval means nothing moved, not that it is precise.

### E61 — F3: the correction layer now reads the repaired packets, and the recovered evidence changes almost nothing

Entry written by me; f3 was barred from `v9/` and asked rather than editing. **Regression check
first, as instructed:** all six known-failure papers behave identically on both corpora and
identically to the pre-change code (doc_21491 shared `{O:+1,H:-2}` across 36/37/38 strong; doc_13145
`enantiomer_of_published` strong; doc_8136 two duplicate-structure groups strong; doc_16893
case-collision strong with its 13 metal-only collisions still separated and never quarantined;
doc_10058 review; doc_60171 clean). Recall unchanged at **6/13 labels, 11/13 endpoints, 6/7 papers**;
`quarantine_pair` stays at 187 in every configuration. 174 tests pass.

**The defect:** `--tasks` defaulted to the FROZEN v9.2 packets, so the layer had never swept the
repaired evidence. It now defaults to `data/v9_3_packets_repaired/tasks` and every run prints and
records the directory, a content sha256 over all packets, per-packet hashes, and whether the corpus
is `repaired` or `frozen_or_mixed` (repaired `466873507c8a2ee2`, frozen `f41a9d500b8e85ea`).

**MEASURED ANSWER TO THE QUESTION THAT MATTERED: the recovered evidence barely helps.**
Apples-to-apples on the new code, frozen 71/16/13 -> repaired 70/17/13 (clean/review/strong).
**Exactly one paper moves: doc_21693 clean -> review**, adding 2 pairs to the review queue. No new
quarantine, no tier reversal. I expected the 134 -> 297 usable tables and 1,466 -> 3,588 label rows to
matter here and they do not, because the identity sweeps were never table-limited in the first place.

Channel by channel:
- **Formula column**: 148 tables with a formula header vs 82. Wired into the existing formula channel,
  attributed by the compound's own row, and excluded from the two-signal test so formula evidence
  still cannot auto-quarantine. Corpus-wide it **confirms 123 labels** and raises 3 mismatches, all
  review. Its value is confirmation, not detection.
- **MW sweep** widened from row 0 to any row: 8 tables carry an MW header instead of 1, but **7 of the
  8 are prose** ("molecular weight (459 g/mol)") swept into a table block. **Net new MW findings:
  zero.** Still a one-paper channel (doc_21189).
- **96 mined below-floor labels across 15 packets** have no structure to check, so they are consumed
  as formula-ATTRIBUTION BLOCKERS and reported unverifiable. They withheld 5 formulas from registered
  neighbours, all 5 correctly (doc_10058's `Anal. (C3H3NS3)` belongs to intermediate 10, not compound
  22) -- but **with the blockers disabled the tier and flag sets are identical**: the
  one-verdict-per-label rule and the window already neutralised all five. **A documented safeguard
  with zero current effect, not a win** -- f3's own characterisation, and the right one.

**Three of five new findings were this layer's OWN false positives, found and fixed:**
- doc_9720 `C27H36N2OgS` / `C34H42ClNg05S` -- **O3 parsed as oganesson, N3 as Ng**. Fixed with an
  element whitelist in `implausible()`.
- doc_16614 `2` -- the repair splices recovered captions into `paper_text`, and a Figure 2 caption
  landed 119 chars before compound **8**'s own `Anal. (C20H20N2O)`. Fixed: caption blocks are excluded
  from attribution, since a caption is not a characterisation heading. **This is a defect the repair
  introduced and only the connected pipeline could surface.**
- doc_16418 `13b` -- formula cell disagreed with a mapped 2-chloroadenosine monophosphate, but the
  same row's calcd 382.0319 is [M+H]+ of the MAPPED structure to 4 dp. ChEMBL is right. Fixed: a
  tabulated HRMS mass in the row now confirms the label.

Two survive as **review**, both one digit character from agreement, now carried as
`one_digit_from_match`: doc_21693 `44` (`{C:+10}`, plainly C18 misread as C28) and `38` (`{N:+1}`),
plus doc_14348 `1l` (`{O:-1}`). f3 could not settle 38 and 1l from the packet **and said so in the
report rather than guessing** -- the correct outcome for a channel that must never auto-quarantine.

---

## 2026-12-20 — v9.3.1 production patch, workstream D: contract and checker

**Motivation.** 28 of the 120 validation-run submissions failed the checker on first attempt
(76.7% first-attempt pass, 65 recorded errors). Five checker defects had been verified at source
during the run (F-R20, F-R21, F-R45, F-R49, F-R67) and several contract requirements had been shown
unmeetable or unauditable. v9.3 is frozen; all work is in `experiments/covalentformer/v9_3_1/`.

**Method.** The baseline was re-derived from the run's own records rather than assumed: every
`data/v9_3_run/workspaces/*/out/*.meta.json` carries `first_attempt_passed` and
`first_attempt_errors`. Summing them reproduces 92 passed / 28 failed / 65 errors / 76.7% exactly.
Impact was then measured three ways: (1) replaying the real packet + submission data behind each
defect-attributable error through both checkers; (2) re-running all 120 final submissions through
the patched checker; (3) mutation-testing every fix — 18 reverts, each of which must turn its own
test red.

### Measured, and a correction to my own framing of the baseline

**The 120 FINAL submissions all pass the frozen v9.3 checker with ZERO errors.** The 76.7% is a
*first-attempt* rate and the first-attempt submissions were not kept, so **it cannot be re-measured
by re-running the shipped artifacts** — it lives only in the 120 `*.meta.json` records. Any claim
of the form "the patched checker raises the pass rate to X%" must be read as a replay of the
recorded errors, not as a re-run of the run.

**Reconciliation of the two published sums (63 vs 65).** Both count *entries in the
`first_attempt_errors` lists*; 65 is correct and reproduces exactly. Two further distinctions matter
and were not previously drawn:

| unit | count |
|---|---:|
| recorded error ENTRIES (the 65) | 65 |
| checker MESSAGES those entries stand for | ~322 (one entry reads "184 errors", another "25 x ...") |
| entries that carry no checker message at all (root-cause notes, warning summaries) | 14 |

So the 65 is neither the number of checker errors (~322) nor the number of distinct defects (51
message-bearing entries). Per-cause splits of the 65 are therefore classification-dependent, and the
earlier 8-row breakdown should be read as one such classification rather than as a measurement.

**Attribution to the five defects — LOWER than the stated upper bound.** Measured: **17 of 65 error
entries (26%)**, not 27 (42%). F-R20 nine (x03/doc_113700 x2, x03/doc_83263 x3, x05/doc_66602 x4),
F-R49 four (x13/doc_122555), F-R45 two (x00/doc_122084, x11/doc_64899), F-R67 two (x00/doc_57816,
x11/doc_7829), **F-R21 zero**. Four further entries are narrative notes *about* those defects, which
is the likeliest origin of the higher figure.

**F-R21 caused none of the 65, and is recorded as preventive.** x03's 27-error first attempt on
doc_99275 was ligature *codepoint* typos (U+FF01 fullwidth where the packet has U+FB01 `fi`), which
no fold can reconcile, plus one page-break join. The `~`/prime defect is real but did not fire in
this run. Blast radius, measured over the 122 packets: U+2212 in 53 packets (8,435 occurrences),
U+2032 in 64, U+223C in 48.

**Replayed impact: 7 of the 28 failed submissions would have passed first time → 99/120 = 82.5%.**
Of those seven, five are replayed directly on real data (doc_113700, doc_83263, doc_66602 — all nine
F-R20 errors resolve on the ORIGINAL first quote span; doc_57816 and doc_7829 — the rule-12 error
disappears once the test looks at `pair_changes`, and both episodes do carry pairs). doc_122555 is
replayed on 2 of its 4 spans, with all four attributed to F-R49 by the extractor's own root-cause
note. doc_122084's lost pair 5 -> 6 is replayed from the sentence the extractor recorded verbatim in
`no_change_reason` when the label-stem defect forced the pair to be dropped.

**Fixes that change no real submission's outcome, recorded as such rather than as wins:** the F-R21
folds (0 of 65); promoting `order_corroboration` from warning to error (all 472 ordered-mapping pairs
in the run already carry it); `stereo_class: unverifiable` (no submission carries the field).

### Contract defects fixed

- **`hypothesis_role_quote` is now NAMED.** It appeared 0 times in CONTRACT.md while the rule
  demanded "its own quote" and the exporter had held the column all along — the only requirement in
  the contract with a 0% satisfaction rate (empty in 24 of 24 audited records while
  `hypothesis_role` was non-`unclear` in 16 of 24), with two extractors independently reporting that
  they invented the field name.
- **`stereo_class` gains `unverifiable`** — the same absent-value defect as `observed_direction`, in
  a second enum. **Companion change still owed:** `score_all.py`'s `STEREO_ANNOTATIONS` does not
  contain `unverifiable`; that file is not workstream D's and the gap is flagged, not patched.
- **Rule 9e carries the doc_16893/e4 worked example** — `source_remove: reported` used for the
  authors' OWN decision by six independent auditors across ten pairs, reproduced on a second
  reading. A borrowed *motivation* is `hypothesis_role: prior_knowledge_applied` on a `firsthand`
  decision; `reported` is reserved for a decision someone else made.
- **Rule 12 states that `no_change_reason` is about PAIRS, not reasoning** — the contract-side half
  of F-R67, asked for by the extractor who hit it.
- **Rule 8c carries doc_17443/e3/p4** as its worked example (the ordered reading of the Aib
  replacement list gets 5 of 11 assignments wrong), the doc_129713 / doc_13344 vindications, and a
  new `order_reversed` field so a declared reversal — doc_76255/e3/p7, "if a checker flags it, the
  checker is wrong" — is recordable and auditable rather than invisible.
- **Rules 2 and 4b carry `change_quote_kind`** (`verbatim_prose` | `table_transcription`) and the
  table-evidence set. There is no scientific reason to force a table into a prose quotation, and
  rule 2's compound-naming demand collided with rule 9 in 7 of 24 audited records because the only
  compound-naming sentence was a results sentence. The distinction is **enforced**, which is the
  answer to the audit's warning that "a paid extractor can fabricate here with no detection": a
  quote declared `verbatim_prose` must be in `paper_text` whatever `pair_source` says, and a
  transcription must carry page + table, both row identifiers, the column (units warned), and the
  measurements as reported.

### Cost of the new requirements, measured

Re-running all 120 final submissions through the patched checker: **81 pass, 39 fail, 944 errors —
every one of them the new `change_quote_kind` requirement** on a table-derived pair, which no
pre-v9.3.1 submission can carry. **No fix invents an error the frozen checker did not raise**; that
is asserted as a test. The 39/120 is therefore a measure of how far the existing corpus sits from
the new standard (32.5% of submissions contain at least one table-derived pair), not a regression,
and it is not comparable with the 76.7% baseline.

### Regression evidence

`tests/test_v9_3_1_checker.py`, 33 tests, each carrying an injected mutation from the real failing
case. **18 reverts were applied one at a time and every one turned its own test red**; the suite is
green with all fixes in place. Full suite: 411 passed. `experiments/covalentformer/v9_3/` is
untouched, asserted by a test that reads `git status`.

### Deferred, not fixed (no silent scientific corruption)

- F-R73 (`endash_as_e` false positives on labels `5e`/`8e`/`10e` and footnote markers) is a
  packet-repair flag, not a checker rule.
- F-R68 (page furniture inside quote spans) is the leading identified cause of first-attempt
  failures — 7 of the 65 entries — and the fix is packet-side (mark furniture spans), not here.
- Workstream B's conditional obligations for `observed_direction_basis` / `direction_quote` are
  stated in CONTRACT.md but **not yet enforced by the checker**: only their vocabulary is mirrored.
  `check_my_submission.py` is workstream D's exclusive file, so the rule itself needs a handoff
  rather than a guess.
- The new vocabulary (`change_quote_kind`, `order_reversed`, `stereo_class: unverifiable`,
  `hypothesis_role_quote`) and the two worked examples are in CONTRACT.md but **not yet in
  `experiments/covalentformer/v9_3_1/external/`** (`VOCABULARY_REFERENCE.md`,
  `EXTRACTION_INSTRUCTIONS.md`, `QUALIFICATION_EXERCISE.md`), which another workstream owns. The
  external packet must stand alone, so this is a blocking dependency for external extraction.

## F-C1 — PDF EVIDENCE: the two table-loss mechanisms are now DETECTED, and the detector would have flagged 13 of the 15 wrong directions

**Date** 2026-12-20. **Workstream C of the v9.3.1 production patch.** Code:
`experiments/covalentformer/v9_3_1/page_render.py` (new), additions to
`experiments/covalentformer/v9_3_1/packet_repair.py`, tests `tests/test_v9_3_1_render.py` and
`tests/test_v9_3_1_packet_repair.py` (45 tests, each with an injected mutation it proves is
caught). Artifacts under `data/v9_3_1/render/`. v9.3 is untouched.

**Motivation.** All ten auditors of the 200-pair audit independently concluded that SAR tables
reach the packet as images or vector drawings, and A-14/A-21/A-33 established that the loss causes
WRONG records, not merely missing ones: the direction is inferred from prose when the numbers are
absent.

### C1.1 — a09's and a06's instrumentation reproduces exactly
`page_profile()` measures embedded-image count, vector drawing-object count and text-character
count per page. **doc_13917 p.6 = 0 embedded images, 1,073 vector drawing objects, 1,102 text
characters**, byte-for-byte a09's numbers, and a text search of that page for `1.4` and `4Cl-Ph`
returns nothing. **apcin (doc_121876) Table 1 is confirmed as a pure vector table with
image_area_frac 0.0** and 1,692 in-region drawing objects, as a06 reported. Both are pinned as
regression tests.

### C1.2 — the detector is a CONJUNCTION, and that is the finding
Neither geometric signal is sufficient alone, measured over the 100-packet v9.3 run cohort:
- image fraction alone false-positives (doc_97455 T4 0.299, doc_113700 T4 0.395, doc_126343 T7
  0.49 — figure-rich pages whose tables DID come through);
- drawing count alone false-positives (doc_126343 T3 251 objects / 51 usable rows, doc_13344 T5
  308, doc_122084 T1 373).

So a table is reported lost only when **its body is absent from the packet** AND **the PDF
geometry explains why**. "Body absent" is a DATA-ROW test, not a classification test: doc_121876's
Table 1 ships a 15-row object the classifier calls `usable` whose cells are the ACS download
watermark set vertically in the margin (`article-pdf/13/2/188/3904506/...`, `by`, `BAR-ILAN`,
`14`, `November`) plus the footnote. Measured on 33 tables the audit named lost and 49 it read
successfully: the lost tables carry **0 data rows in 32 of 33 cases**; a present grid carries up
to 70. Bare numeric-token counts do not separate them (doc_121876's watermark object scores 34).

### C1.3 — prevalence, and what the detector claims
| | n |
|---|---:|
| packets scanned | 100 |
| table captions found in the PDFs | 408 |
| **tables lost** (body absent AND a raster/vector signature) | **107 (26.2%)** |
| — raster (embedded image) | 71 |
| — vector (drawing objects) | 36 |
| **papers with at least one lost table** | **45 of 100** |
| body-test inconclusive (no loss claimed) | 49 |

45% of papers matches the auditors' own prevalence (a00 8/16, a02 7/20, a04 8/15, a05 ~10/16,
a06 4, a07 6/17, a09 6/14) without being fitted to it.

**NEGATIVE RESULT, recorded and deferred.** The 49 `inconclusive` tables are NOT a loss claim and
raise no render directive. Spot-checking showed the bucket is dominated by **transposed property
tables** — one row per endpoint, one column per compound, `ERK1 IC50 (nM) | 2.75 ± 0.35` — whose
data DID reach the packet but whose rows do not open with a compound label, so the data-row test
cannot see them. Calling them lost would put a render directive on a table an extractor can
already read. This is a known limitation of the body test, not of the PDF.

### C1.4 — THE ACCEPTANCE TEST: 13 of the 15 wrong directions
For each of the 15 records the consolidated audit marks `numeric_direction = bad`, the source
table was taken from its auditor's own `numeric_check.paper_prints`. **The detector flags the
source table for rendering in 13 of 15** (`--validate-directions`, report at
`data/v9_3_1/render/wrong_direction_validation.json`):

| pair_uid | source table | detector |
|---|---|---|
| doc_121876/e2/p0 | T1 | **vector**, p3 |
| doc_122084/e3/p3 | T3, T2 | **vector**, p3 |
| doc_124288/e3/p1 | T6 | **vector**, p8 |
| doc_129493/e3/p4 | T1 | **vector**, p2 |
| doc_129493/e3/p5 | T1 | **vector**, p2 |
| doc_13917/e3/p3 | T2 | **vector**, p6 |
| doc_13917/e5/p1 | T2 | **vector**, p6 |
| doc_16342/e3/p15 | T3, T2 | **raster**, p7/p6 |
| doc_45103/e1/p0 | T2 | **raster**, p2 |
| doc_57816/e15/p0 | T1 | **raster**, p2 |
| doc_60171/e4/p6 | T2 | **raster**, p6 |
| doc_72701/e2/p9 | T1 | **raster**, p3 |
| doc_97455/e3/p0 | T3 | **raster**, p3 |
| doc_13344/e0/p0 | T1 | not flagged — **body present** |
| doc_13344/e0/p4 | T1 | not flagged — **body present** |

**The two unflagged are TRUE NEGATIVES, not misses.** doc_13344's Table 1 is in the text layer
(889 in-region words, 85 numeric, 40 shipped rows), and a08's and a03's own notes locate those two
faults in `strategy_text` (an amino-versus-carboxyl functional-group error) rather than in a lost
table. So the causal claim of A-14 is confirmed and sharpened: **every table-loss-caused wrong
direction in the audit is detectable from the PDF before extraction begins**, and the two that are
not table-loss faults are correctly left alone. The brief's prior estimate of "9 of 15" is
superseded upward.

Every brief-named case is also flagged: doc_16342 T1–T4 (all four, raster), doc_113700 T1–T3 (all
three, raster), doc_57816 T11–T17 (six of seven raster; **T15 is correctly NOT flagged — a07 read
its text**), doc_124288 T2/T4/T5/T6 (vector; T3's body is present), doc_126343 T1 (vector),
doc_72701 T1–T2 (raster), doc_52902 T3 (raster).

### C1.5 — measured cost of the render path
PyMuPDF 1.27.2, CPU, conda env `quris`, one core, 100 papers.

| step | per paper |
|---|---|
| diagnose (profile + table regions + figure regions) | **228 ms** |
| render every lost table's page at 200 dpi, first pass | **76 ms** (mean over all 100; 169 ms over the 45 affected) |
| re-scan with a warm cache | 0 ms render, 91 ms diagnose |
| whole 100-paper cohort, cold | **30.4 s** |

Single-page render cost scales as expected: 53 ms / 248 KB at 150 dpi, 58 ms / 293 KB at 170,
71 ms / 359 KB at 200, 127 ms / 562 KB at 300, 202 ms / 803 KB at 400. The cohort's 88 rendered
pages occupy 46 MB at 200 dpi. The cache is keyed on (document, page, dpi), so a hit costs a
`stat()`. **At 3,000 papers the whole render path is ~15 minutes of CPU and ~1.4 GB at 200 dpi.**

### C1.6 — figures carry lead-compound data, and are pointed at, never claimed as lost
A-13/A-29: doc_128818's Fig. 3 holds AV-2's structure AND its hAChE/hBChE/hBACE-1 values, and the
record states "the structure of AV-2 appears nowhere" — true of the text, false of the paper.
`diagnose()` inventories figure captions with their page profile and marks
`carries_values_risk` on raster/vector-heavy pages. **doc_128818 Fig. 3 (p.4) is flagged.** This is
deliberately an evidence POINTER and not a loss claim — a figure is a picture by construction, so
flagging every figure would say nothing — and the packet note tells a reader to check those pages
before concluding a value does not exist. doc_128818 has **no** detected table loss, so the figure
pointer is the only signal available on that paper.

### C1.7 — units: the dangerous/benign split, and `unit_suspect` now has somewhere to live
A-20 traced the doc_98319 1000x error end to end and found the chain ends in the export having
nowhere to carry the warning. `packet_repair.unit_suspect()` is that place, and it is now written
into every repaired packet at `repair.unit_suspect`.

The split the audit says must never be conflated is implemented as a taxonomy:
- **dangerous** — the damage yields a DIFFERENT REAL unit or number, parses cleanly, and is wrong
  by a factor: `ambiguous_molarity_mM` (×1000), `ambiguous_molarity_pM` (×10⁶),
  `molarity_dropped`, `orphan_micro_sign`; plus the numeric channel (`endash_as_e`,
  `ctrl_byte_unresolved` — doc_57816's `75\x0180`) and the structure channel (`C1_chlorine_or_ring`).
- **benign** — the damage yields a NON-unit and fails loudly: `superscript_power_of_ten`
  (`10-8`), `bare_g_or_e_inequality`, `star_plusminus`.

**The split goes one level deeper than the brief asked, and it has to.** Summing the unit and
numeric channels makes the unit flag useless: 79 of 100 packets carry dangerous damage of some
channel, and the numeric channel alone accounts for 503 of doc_98319's sites. Reported separately:
**62 of 100 packets carry unit-channel damage, 35 numeric-channel, 6 structure-channel**; 657 /
1,315 / 18 sites respectively, 344 benign sites, worst factor seen 10⁶. Both audited 1000x cases
raise the flag with `worst_factor = 1000` and name `ambiguous_molarity_mM` (doc_98319: 48 sites;
doc_73823: 13). doc_57816 correctly raises `numeric_suspect` and **not** `unit_suspect`. The
alpha-as-capital-`R` repair fires exactly once on doc_48493 ("R-" → "α-") while leaving a genuine
CIP `(R)-enantiomer` alone.

### C1.8 — numeric cells survive the repair: measured, not assumed
`check_cell_preservation()` fingerprints every numeric and unit token by table/row/column
position, so a repair that MOVES a value is caught as well as one that edits it. Over the 50
fresh packets, raw versus repaired: **4,034 numeric cells, 7,563 numeric tokens, 0 numbers
changed, 0 cells lost, 0 units changed.** A unit may change only in the direction the gated repair
runs (`lM`/`mM` → `µM`); the reverse — a repair turning µM into mM — fails the guard, and that
mutation is injected in the tests.

### C1.9 — CORRECTION to the brief: whole-span quote checking does NOT produce false fabrication calls
The brief stated that automated quote checking "will produce FALSE fabrication calls unless it
checks sentence by sentence". **Measured over all 756 quote spans of the 200 audited records, it
does not.** 727 of 756 (96.2%) are verbatim-present as whole spans; splitting them into sentences
recovers **zero** further spans; and **not one** of the 29 failures has all its sentences present
(`false_fabrication_risk = 0`). The 29 are a06's CONSTRUCTED table-derived quotes (A-26), which a
containment check is right to reject. Verifying the quotes against the pre-repair packet text as
well returned 0 spans present in the raw packet and absent in the repaired one, so the repair
introduces no false fabrication either.

**The real defect runs the other way, and is now detected.** A 2,500-character span that is mostly
table dump PASSES containment and is therefore accepted, so a checker that only tests containment
accepts an unusable quote. `quote_contamination()` tests usability instead, and the discriminator
is TYPESETTING, not prose: a caption is `Table N.` or `Table N:` followed by a capital, or
`Table N (Continued)`; a cross-reference is followed by lowercase or a bracket. A content-density
gate was tried first and **missed doc_16893/e2 entirely** (its captions are followed by more
caption, with the cells later in the span), while scoring 71 false positives on sentences like
"the data of Table 1 show that". **20 of 756 spans (2.6%) are spliced**: table_dump 3,
table_caption 6, issn_or_doi 12, copyright 7, running_head 1. Both named cases reproduce —
doc_16893/e1 `hypothesis_quote` at 2,547 characters (three records) and doc_13344 `strategy_quote`
at 2,474 (two records) — plus doc_16893/e2 (four spans), doc_76255/e4/p0 and doc_129713/e5 (four
spans).

`verify_quote()` reports BOTH readings and a `false_fabrication_risk` flag that is True only in
the state that would make a whole-span checker wrong (span fails, every sentence passes). Since
that state does not occur on this cohort, a checker reporting it should be believed and the span
read as a constructed quote.

### C1.10 — residual limitations, recorded and deferred
1. **The data-row test is blind to transposed property tables** (C1.3). 49 tables sit in the
   `inconclusive` bucket for this reason; none is claimed as lost. Fix would be a second,
   column-oriented body test.
2. **Nothing here reads pixels.** No cell is parsed from a rendered page and no value is written
   into a packet. Recovering the values still requires a reader or a separately-measured OCR step,
   which this workstream was explicitly scoped out of.
3. **~90% of packets still carry publisher watermarks** in `paper_text`. `WATERMARK_CELL` keeps
   them out of the table grid and `span_furniture` detects them inside a quote, but removing them
   from the prose is a prepare-time fix in the builder, which is not this workstream's file.
4. **`unit_suspect` is written into the packet but an exporter must still carry it.** A-24's
   `order_counts` / `order_corroboration` omissions are a different workstream's.
5. The 62-of-100 unit-channel rate is a count of SITES WHERE A MISREADING IS POSSIBLE, not of
   errors: `ambiguous_molarity_mM` fires on genuine millimolar too. Per-site offsets and examples
   are carried so a consumer can inspect rather than trust the headline.

**Reproduce:**
```
python experiments/covalentformer/v9_3_1/page_render.py --scan data/v9_3_run_tasks \
    --out data/v9_3_1/render/table_loss_report.json --render-lost --dpi 200
python experiments/covalentformer/v9_3_1/page_render.py --validate-directions data/v9_3_run_tasks
python experiments/covalentformer/v9_3_1/packet_repair.py --tasks data/v9_3_run_tasks --unit-audit
python experiments/covalentformer/v9_3_1/packet_repair.py --tasks data/v9_3_run_tasks \
    --quote-audit 'data/v9_3_audit200/auditors/*/in/records.json'
python experiments/covalentformer/v9_3_1/packet_repair.py \
    --cell-guard data/v9_3_run/tasks_fresh_raw data/v9_3_run/tasks_fresh
pytest tests/test_v9_3_1_render.py tests/test_v9_3_1_packet_repair.py
```

### 2026-12-20 (same day, later) — workstream D addendum: severity policy, and B's semantics wired in

Two binding instructions from the lead landed after the patch above: **results-language detection
must warn, never reject**, and **workstream B's `outcome_semantics.py` is the single place the
numerical-axis rules live, with `direction_basis_missing` shipping as a warning.** Both are
implemented; this records what was measured.

**The retrospective rewrite, calibrated on the audit's own records rather than on judgement.** The
rule warns when results-language appears in the objective or hypothesis quote WHILE
`intent_class == author_stated_intent` AND the record also asserts a design direction
(`direction_basis` explicit_design_progression / contextual_progression) or the quote itself carries
a measured value. Measured against all thirteen records the lead named: **it fires on 10 of 10
positives and on 0 of 3 honest retrospective declarations.**

The conjunction was not optional. The specified rule — results-language plus `author_stated_intent`
— **flags doc_76255/e3/p7, which the audit judged CORRECT.** `direction_basis` is what separates
them: p7 records `undirected_comparison`, so it never claims a design progression, while nine of the
ten positives record `explicit_design_progression` or `contextual_progression`. The tenth,
doc_98319/e4/p18, is `undirected_comparison` too and is indistinguishable from p7 on every recorded
field; it is caught by the second limb instead, because its objective quote carries `IC50 = 0.34 mM`
and a measured value in an input-level quote is rule 8's own territory. p7's quote carries no number.

**Two character-level findings, same family as F-R21.** doc_66602's trigger phrase is printed
`con(fi)rmed` with the U+FB01 LIGATURE, so the commonest results-language phrase in the corpus is
invisible without NFKC folding; and doc_97455's trigger is `provided notable improvement`, a shape
the first draft of the pattern missed. Both are in the pattern and both have tests.

Corpus prevalence of the warning: **52 episodes across 33 of the 120 papers (27.5%)**, never gating.

**`direction_basis_missing`: the lead's ruling, independently re-measured.** On the 120 submissions
(3,461 pairs / 5,822 outcomes) it fires on **1,128 outcomes / 819 pairs = 23.7% of every pair** —
consistent with B's 918 / 745 / 24.7% on its own 100-paper export cohort. The lead asked how many
are resolvable by adding a quote versus by downgrading: **82 could point to an existing quote;
1,046 (92.7%) have nothing to quote and could only be satisfied by downgrading to
`not_determined`.** B measured 849 of 918 (92.5%) on a different cohort. Two cohorts, two
measurements, the same conclusion — an error here is a rule satisfied by deleting information.

**The share principle applied to the units family, and where the line falls.** The lead wrote that
"the same severity principle applies to any other new rule of B's that fires on a comparable share".
Three units codes qualify and are now warnings: `unit_suspect_without_correction`
(567 outcomes / 384 pairs, 11.1%, 11 papers), `units_field_carries_prose` (398 / 266, 7.7%,
7 papers), `units_field_is_damaged` (94 / 52, 1.5%, 3 papers). All three fire because
`units_verbatim` and the corrected-unit convention are NEW, and the audit measured `units` at 94.6%
correct as recorded.

**The discriminator is "does this fail only because the field is new", not the share alone.**
`endpoint_names_no_measured_quantity` fires on a comparable share (238 outcomes / 212 pairs, 6.1%,
27 papers) and **stays a hard error**, because the endpoint field has always existed and those
records genuinely name a quality word instead of a metric — a content fault the lead kept
deliberately. `mixed_units_not_normalised` is the latent 1000x class (one side in uM, the other in
nM) and stays an error: small, specific, dangerous.

**One of my own new rules was demoted on the same principle.** The requirement that a table
transcription's `table_ref` name a PAGE is now a warning: "does this free-text field name a page?"
is a shape inference, and a reference written "Table 3, printed on 4512" satisfies the requirement
while failing the regex. A false positive would push an extractor to invent a page number. Naming
the TABLE stays an error — the literal word has to be there, and that is decidable.

**A FALSE POSITIVE IN B's TOLERANCE RULE, found by running it over the corpus.**
`unchanged_outside_tolerance` fires exactly once, on doc_14594/e1/p6/o2: long-term cures recorded
`5/5` -> `4/4` mice, which the rule reads as a 1.25x change. **Both values are 100% cures and the
extractor is right.** `parse_value` is reading `5/5` as the number 5. This does not contradict B's
"the 1.20x tolerance catches ZERO existing violations" — there is indeed no genuine violation — but
it is a hard error firing on a correct record, which is precisely the failure mode the lead's
severity principle exists to prevent. Recorded for B; not patched here, since the parser is B's.

### First-attempt pass rate, split by hard errors and warnings

| cohort / instrument | result |
|---|---|
| validation run's own records (the baseline) | **92/120 = 76.7%**, 65 recorded errors |
| 120 FINAL submissions through FROZEN v9.3 | 120/120, 0 errors (the finals are post-fix) |
| 120 FINAL submissions through v9.3.1, HARD ERRORS | **45/120 = 37.5%**, 1,269 errors |
| ... excluding the new required field `change_quote_kind` | **70/120 = 58.3%** |
| ... clean of warnings as well | 9/120 = 7.5%, 4,083 warnings |
| carrying a content fault the lead kept hard | 48/120, of which **21 carry only `endpoint_names_no_measured_quantity`** |

**No warning gates anything** — asserted by a test that checks the exit code agrees with the error
count on all 120 submissions. The drop from 76.7% is almost entirely new required fields on a corpus
written before they existed (944 `change_quote_kind` + the OSEM field conventions = 86% of the
errors before the units downgrade), and is not comparable with the baseline.

Regression: 45 tests in `tests/test_v9_3_1_checker.py`, **25 injected reverts each proven to turn
its own test red**, full suite 452 passed. `experiments/covalentformer/v9_3/` untouched.

### 2026-12-20 (third entry) — the severity ruling executed, and rule 8c made enforceable

**`OSEM_SEVERITY` is gone.** The checker holds no severity table and routes on
`outcome_semantics.SEVERITY` alone. My extension of the lead's share principle to
`unit_suspect_without_correction`, `units_field_carries_prose` and `units_field_is_damaged` was
**overruled**, and the reasoning is worth keeping because it corrects a mistake of mine that was
coherent and still wrong.

I argued from the DESCRIPTION — all three fire only because `units_verbatim` is new, so they are
migration artifacts like `direction_basis_missing`. The lead's ruling rests on the ARGUMENT, which
is narrower: *a rule whose only available responses are inventing content or deleting content will
be satisfied by deleting content.* That premise holds for `direction_basis_missing` (849 of 918 rows
have nothing to quote; the fix needs the PDF) and **fails for the unit codes, because the
information is already in the record** — in both confirmed 1,000x cases the extractor diagnosed the
defect correctly in its note and only the machine-readable field was wrong. Moving a unit into
`units_verbatim` invents nothing and deletes nothing. Two further reasons, each sufficient: a
1,000x unit error reaches the consumer silently with its correction in free text no consumer reads,
and that is the last rule to weaken before 3,000 externally extracted papers; and whether v9.3's
existing rows can be repaired is a COHORT question, now handled as
`outcome_semantics.V93_COHORT_EXEMPTION` — exempt by declaration, not by passing, with the rules
still firing and `unit_suspect` still reaching the export. **The discriminator is "does this fail
only because the field is new", never the share alone**, and it is now written down once, in
`ERRORS_BY_RULING`.

A test asserts the checker has no severity table of its own; a mutation that reintroduces one turns
it red. **The override was itself an instance of the defect class this patch exists to fix** — two
statements of one rule that can drift apart — which is the strongest argument against it.

**Rule 8c is now enforced, including the case that actually fails.** Workstream B added the
balanced-but-uncorroborated trigger to the contract; the checker now enforces it. Predicate:
`assignment_by_order` true AND (the counts differ OR nothing was available to corroborate the order)
⇒ `ambiguous: true` with a non-empty `alternative`. One defect raises one error — the unbalanced
case was already covered and is not double-reported.

**The flag must not be escapable by typing, and that is the hard part.** A flag you can clear by
writing something manufactures FAKE corroboration, and corroboration is the only mechanism that has
ever caught an order error, so poisoning it would be worse than the hole it closes. The checker
therefore requires a CHECKABLE reference, not merely a non-empty field.

**AND MY FIRST DRAFT OF THAT TEST WAS A FALSE-POSITIVE FACTORY — measured, not guessed.** It
demanded a named location (Experimental section, Table N, an NMR assignment) and **rejected 73 of
the run's 472 ordered pairs**, including doc_57816 e14, the audit's own balanced-and-correct
control. The corpus says why: the run's 472 ordered pairs carry 228 distinct corroboration texts,
and the commonest legitimate form is not a citation but a **quoted clause whose own structure
settles the mapping** — *"'Scaffolds S-1 (compound 15) and S-5 (compound 16)' maps two scaffolds
onto two compounds in printed order; corroborated by the earlier sentence ..."*. A hard error firing
on correct records is precisely the failure mode this patch exists to prevent, and I had just
written the paragraph saying so.

The rule now accepts a text that does any ONE of three things, each of which gives a reader
somewhere to go: quotes a span of the paper, names a source or location, or states the assignment
label by label. **Measured: 471 of 472 real pairs accepted, 1 correctly routed to the honest
"nothing was available" answer, 0 rejected — while all nine bare assertions tested ("confirmed",
"checked and it is fine", "looks right", "yes", "it matches", ...) are still refused.** The
acceptance of the real texts is now itself a test, with a mutation that restores the
name-a-location draft and turns it red.

**Footprint of the new trigger: 31 pairs across 9 papers** (doc_104622, doc_126343, doc_13664,
doc_53924, doc_72701, doc_7829, doc_83263, doc_83963, doc_98458) out of 472 ordered pairs — of which
52 give the honest "nothing to check" answer and 125 already carry `ambiguous: true`. These 31 are
**not** a migration artifact: `ambiguous` and `alternative` both already existed, so they are
genuinely unflagged mappings resting on printed order alone, which is the defect the rule exists for.

**B's narrowed `observed_direction_basis` predicate is accepted and implemented** — required only
where the sign does not already follow from two recorded values, since demanding it on the numeric
path would add ~4,000 rows restating what the checker derives, and a field that is always demanded
stops carrying information. Verified against the module directly: a measured row with the basis
omitted is clean; `author_qualitative` on a row whose values decide the sign errors; no values and
no basis warns.

**A SECOND FALSE-POSITIVE CLASS, in B's module, found by running it over the corpus.**
`classify_hedge` returns `comparative` only for fold-change and equivalence phrasings. It returns
`None` for the ordinary comparatives the literature actually uses — *"compound 3 is slightly more
potent than 2"*, *"showed improved potency relative to 7"*, *"the analogue was less potent"*,
*"a great decrease in binding affinity"*, *"substantially increased activity"*. Under
`observed_direction_basis: author_qualitative` those raise `direction_without_evidence`, a HARD
ERROR, on an honest record. Measured on every outcome-level quote in the 120-submission run
(`data/v9_3_run/workspaces/*/out/*.json`): of 27 quotes on rows where the numbers do not decide the
sign, **21 (78%) classify as `None`, and 12 of those 21 state a comparison in plain words.** Small
denominator — the field is new, so only 31 outcome quotes exist corpus-wide — but the shape is
unambiguous and it will scale with the field. Reported to B; NOT patched here, since forking B's
rules is exactly what the single-source-of-truth decision forbids.

**A denominator convention, after B and I measured one rule two ways.**
`endpoint_names_no_measured_quantity` is 238 outcomes / 212 pairs on the **120-submission
validation run** (`data/v9_3_run/workspaces/*/out/*.json`, 5,822 outcomes / 3,461 pairs) and
217 / 194 on the **export source records** (`data/v9_3_run_export/v9_2_source_records.jsonl`,
5,081 outcomes). Both are right; they are different corpora. **From here on, every count in this
log and in the modules names its corpus beside the figure.**

### Final pass rate, with the ruling in force

| cohort / instrument | result |
|---|---|
| validation run's own records (the baseline) | **92/120 = 76.7%**, 65 recorded errors |
| 120 FINAL submissions through FROZEN v9.3 | 120/120, 0 errors |
| 120 FINAL submissions through v9.3.1, HARD ERRORS | **41/120 = 34.2%**, 2,358 errors |
| ... excluding the new required field `change_quote_kind` | **61/120 = 50.8%** |
| ... clean of warnings as well | 9/120 = 7.5%, 3,065 warnings |

The gap to the baseline is new requirements on a corpus written before they existed — 944
`change_quote_kind` plus 1,064 unit-convention errors are 85% of the total — and is not comparable
with 76.7%. No warning gates anything, asserted by a test over all 120 submissions.

Regression: **51 tests, 29 injected reverts each proven to turn its own test red, full suite 470
passed, `experiments/covalentformer/v9_3/` untouched.**

### 2026-12-20 (fourth entry) — rule 8c corrected again: candour is not absence

**The 8c trigger shipped one round earlier was wrong, and workstream B found it with a
counter-example from the run.** My implementation read any corroboration sentence that mentioned
something it could not check as "nothing was available", and raised a hard error. x02/doc_53924
e1/p0 refutes it:

> *"Table 1 gives 17c and 15c the same P20 group (3,4-OCH2O-), so the third member of '17a-c' maps
> to the third member of '(2, 3, and 15c)'. The P20 groups of 2 and 3 are not given anywhere in
> this paper's text or tables ... so the first two elements of the mapping could not be checked."*

That extractor **corroborated the member this pair concerns** against Table 1's P20 column and then
stated exactly what remained open. It is the best record in the class and the checker was about to
bounce it. **A rule that treats candour as absence teaches extractors to delete the caveat** — the
same self-poisoning shape as inventing corroboration, and it costs the more useful half of the
record.

**The cohort says the rule had almost nothing to do.** On the 120-submission validation run
(`data/v9_3_run/workspaces/*/out/*.json`): of **472** pairs with `assignment_by_order: true`,
**437 balance**, **0** have an absent or empty `order_corroboration` — so v9.3's "required, not
advised" already landed in full — only **4** state nothing was available, and **24** name a source
*and* record a gap. My 31 errors were essentially those 4 + 24. The 24 are the candid records and
they were never the target.

**Corrected predicate and severities, as B wrote them:**

| condition | severity | population (120-run) |
|---|---|---|
| `order_corroboration` absent or empty | **ERROR** — structural, unambiguous | **0 pairs** |
| counts differ without `ambiguous: true` | ERROR (pre-existing, unchanged) | — |
| corroboration names no source this checker recognises | **WARNING** | 65 balanced pairs |
| corroboration names a source AND records a gap, balanced, unflagged | **WARNING** | 24 pairs |

Corroboration **is** established when the field names a source checked for the member this pair
concerns, and **stays** established when the same field also records what could not be checked.
Whether a sentence amounts to "nothing was available" is a reading of free text no checker can
settle — B's own pattern missed x12/doc_72897 e2/p2 (*"nothing in the packet fixes which label is
the 2-pyridyl and which the 3-pyridyl"*), a genuine nothing-available — so the judgement half warns.
**Measured after the correction: rule 8c raises 0 errors and 82 warnings across the 120 submissions,
and doc_53924 is clean.** A test asserts the zero, and a mutation that restores the
candour-as-absence reading turns it red.

**Two false positives of mine in two rounds, both on hard errors, both found by running the rule
over the corpus rather than reasoning about it.** First the name-a-location corroboration test
(73 of 472 real pairs rejected), then candour-as-absence (31 records, 24 of them the candid class).
Both were written in the same week as the paragraph arguing that a hard error firing on a correct
record is the failure mode this patch exists to prevent. **The lesson is procedural: a new rule's
blast radius over the real corpus must be measured BEFORE it is given a severity, not after** — and
every new rule of mine now carries a corpus-footprint test.

### Severity ruling, final

The lead reverted my three unit downgrades and the reasoning is recorded in the third entry above.
Adding one correction the lead supplied: **the 94.6%-correct `units` figure is a measurement of THIS
cohort**, written by extractors who could ask us questions. It is not a prediction about paid
contractors working from a document alone, and I had been using it as one.

The lead also ruled that **rule 1's install-phrasing heuristic stays as it is** — pre-existing,
validated in v9.3, and changing it is a reasoning-hierarchy change the user placed out of scope.
**Recorded as an accepted limitation: a natural-language heuristic that raises a hard error,
knowingly retained.**

### Pass rate, final, with its cause attached

**43/120 = 35.8% on hard errors; 64/120 = 53.3% once the new required field `change_quote_kind` is
excluded; 9/120 clean of warnings as well.** Baseline 92/120 = 76.7%.

**This is NOT comparable with 76.7% and is NOT a regression.** The 76.7% is a first-attempt rate
whose attempts were not kept, and it cannot be re-measured — all 120 FINAL submissions pass the
frozen v9.3 checker with zero errors. The drop is new required fields applied to a corpus written
before they existed: 944 `change_quote_kind` plus 1,064 unit-convention errors are 85% of the total.
**This sentence travels with the number, in the same breath, every time it is quoted.**

Regression at close: **53 tests, 29 injected reverts each proven to turn its own test red, repo
suite 472 passed with 2 failures in workstream B's in-flight `test_v9_3_1_outcomes.py`,
`experiments/covalentformer/v9_3/` untouched.**

### 2026-12-20 (fifth entry) — the confirmation EVALUATION PLAN, and criterion 4's arithmetic

**Specification only. Nothing dispatched; the gate still fails closed on 60/60 absent packets.**
Artefacts: `data/v9_3_1_confirm/EVALUATION_CRITERIA.md` sections 10–15 (amendments),
`data/v9_3_1_confirm/CONFIRMATION_PROTOCOL.md` (new), gate assertions A13.1–A13.9 and
`--write-docs` in `experiments/covalentformer/v9_3_1/prepare_confirmation.py`. Both documents are
GENERATED; A13.1/A13.2 fail on drift.

**CRITERION 4 HAD AN 88.9% FALSE-ALARM RATE AND IS CORRECTED BEFORE ANY DATA EXISTS.** The rule as
pre-registered — a class fails when its count exceeds its 200-pair Wilson upper bound — was applied
independently to **12** classes at the **20** audited fresh records section 7 specified. Computed
exactly (one-sided binomial at each class's bound, reference rates from section 4): P(at least one
class false-alarms under the null) = **88.9% at n=20**, 70.4% at 40, 57.1% at 60, 40.7% at 80,
25.0% at 120. Per-class FPRs run 8.8%–30.2% (`attribution = incorrect` trips on ≥2/20 with
probability 30.2%). **This is the fourth hard-error-on-a-correct-record of the week, at the
criteria level instead of the checker level** — and it would have made the confirmation unpassable
for the wrong reason. Replaced by 4a (Bonferroni-exact per-class trigger, α_family 0.05/12,
**requires ≥60 audited records, family-wise FPR 3.0%**), 4b (zero tolerance on five mechanism
classes — one instance refutes a mechanism claim), 4c (descriptive). **Honest power, stated in the
document: 4a detects a 3x regression on the four commonest classes at 54–86% and a 2x regression at
12–28%. It cannot detect a doubling.** The binding constraint is the AUDIT SAMPLE, not the paper
count: 25 fresh papers will yield ~700 pairs, so 60–120 audited records cost auditor time only.
Consequent scope change: audited fresh 20 → ≥60, audited affected unchanged at ≥20 (criterion 2 is
a census of instances, not a rate estimate), duplicate audit records 4 → 8.

**CRITERION 2 NOW CARRIES ITS BOUND.** One-sided 95% upper bound on residual persistence given that
every instance clears: C01 (15 instances) 18.1%, C05 (10) 25.9%, C17 (9) 28.3%, C16 (8) 31.2%,
C07/C08/C11 (7) 34.8%, C03/C15 (6) 39.3%, C12 (5) 45.1%, C09 (3) 63.2%,
**C02/C04/C10/C13/C14 (2) 77.6%**, C06 (1) 95.0%. **A class cleared on two instances bounds its
residual rate only below 78%**, which is the quantitative reason section 2 forbids reporting these
verdicts as percentages.

**THE REGRESSION CONTROLS, MEASURED RATHER THAN ASSERTED** (v9.3 120-submission run,
`data/v9_3_run/workspaces/*/out/*.json`, 3,461 pairs / 5,822 outcomes):
  * **193 of the run's 472 ordered pairs (40.9%) sit on 20 of the affected 25.** Rule 8c's blast
    radius is genuinely exercised by this cohort. doc_57816 **e14** carries **2** ordered pairs with
    the balanced-and-twice-corroborated text that draft 1 of 8c rejected.
  * **30 of the 31 outcome-level `quote` fields corpus-wide, and 26 of the 27 on rows where the
    numbers do not decide the sign, sit on the affected 25 — but 25 of those 26 are on ONE paper,
    doc_13917.** The hedge false-positive class (`classify_hedge` → `direction_without_evidence`)
    is therefore pre-registered **`single-paper, not generalisable`**, the same disclosure C06
    carries. doc_13917 is also a C02 and C05 paper.
  * **doc_76255/e3/p7 is simultaneously a fault instance and a control** — it carries the audited
    `attribution = incorrect` row that puts C10 in the cohort AND the correctly-declared order
    reversal that is the C11/direction control. Binding consequence, now registered: **criterion 2
    verdicts are per (record, AXIS), never per record**, or clearing one would look like clearing
    the other.
  * `doc_53924 e1/p0` (candour counter-example) and `doc_129713` (printed order refuted by the
    structures) are **not in the cohort** and are declared replay-only / disclosed-gap, not counted
    as tested. C11 is tested on seven papers and on none of them is the correct answer the
    counter-intuitive one.

**THE INTENDED FALLS ARE NOW BOUNDED BY A COUNT.** Section 3 named the falls that are not
regressions but set no ceiling, so any fall could have been excused by them. Ceilings fixed: fewer
asserted directions ≤ the per-paper count of v9.3 rows that asserted a direction with no value;
null-edit removal ≤ 13 pairs on 5 papers; wrong-parent removal = doc_17246 only. **A fall beyond its
ceiling is a regression even when it is the same KIND of fall.**

**A DENOMINATOR RECONCILIATION, found while writing the usability section.** The headline broad
joint-usable figure of **53.35% is not regenerated by any committed script**: `metrics_from_table.py`
prints the same numerator over the 198-adjudicable denominator (1611.7/2973.1 = 54.2%) and over the
retained-only denominator (53.7%). 53.35% is **1611.7 / 3021.0**, the all-200 denominator that
Tier 1 (1235.1/3021.0 = 40.88%) and Tier 2 (845.1/3021.0 = 27.97%) use. Quoting the broad figure on
one denominator beside the tiers on another makes the three non-comparable — Amendment 5 exactly.
Canonical form registered: **broad = 1611.7/3021.0 = 53.35%, raw 115/200.**

**USABILITY CANNOT GATE AT THIS COHORT SIZE, AND THE DOCUMENT SAYS SO.** Tier-2 pairs/paper
half-width scales as 1/√(papers): **±57% of the point estimate at 25 fresh papers**, ±52% at 30,
±40% at 50, ±28% at 100. A 25-paper arm cannot resolve a change smaller than ~±50%. Registered as a
gross-loss floor only (fresh Tier 2 < 3.01 or Tier 1 < 6.93 → FAIL, each the baseline's own lower
95% bound); everything else descriptive with intervals. **Reasoning DIVERSITY is separated from
coverage** — level-profile TV distance, mean populated levels per pair (v9.3 reference 1.841, the
one diversity measure that gates), distinct decision_type/intent_class/basis counts, and the
pair-specific-vs-series ratio (v7: 77.4% series vs 11.0% pair-specific), which is reported and
deliberately gates nothing.

**A NEW PRECONDITION THAT COSTS NOTHING: P1, the replay triage** (gate A13.8, fails closed). Run
the frozen v9.3.1 checker over every v9.3 submission for the affected 25 and the named controls and
triage every hard error on a record adjudicated clean, excluding the two declared new-field classes
(944 `change_quote_kind` + 1,064 unit-convention = 85% of the total). **All three known false
positives were found exactly this way**, it needs no extraction, no GPU and no papers, and a
non-empty result changes what should be dispatched — so it is a precondition, not an analysis step.

**ARE 50 PAPERS NECESSARY — answered with the arithmetic.** Exhaustive search over the coverage
matrix: the **minimum cover giving ≥2 papers per primary class C01–C12 (C06 once) is 10 papers**;
all 17 classes at ≥2 is **13**. So the affected 25 is ~2x the minimum cover, and the extra 12 buy no
new class — they buy instance count, which is the only thing that turns "it cleared" into a bound
(cutting to 13 would put C01 at 5 instances, loosening 18.1% → 45.1%). **Recommendation: run all 50,
change the audit rather than the cohort.** The fresh arm is kept not for criterion 4's power — the
audit sample is the binding constraint there — but because it is the only un-enriched base rate, the
only arm unconfounded with prior reading, the only place the Tier-2 continuity number means
anything, and the only place 4b can fire honestly. A cheaper variant is on the record and not
recommended: **18 affected + 25 fresh = 43**, saving ~14% and loosening C01's bound to ~30%; the
fresh arm must not be cut.

**Three fixes cannot be validated against any existing artefact, and this is why the run exists:**
the render fix changes what the extractor SEES (no replay can show it); the new required fields have
**no value in any existing record**; and the 76.7% first-attempt baseline cannot be re-measured
(attempts were not kept, all 120 finals pass the frozen checker, and at 60 readings the interval is
±10.7pp against a 7.5pp effect — registered DESCRIPTIVE, with "zero first-attempt failures
attributable to the four verified defects" as the one decidable result).

**Production thresholds fixed before the data**, with a fourth verdict pre-registered because it is
the likeliest real outcome: **PARTIAL** — the render step clears C01/C02 and through them C04/C05 as
ONE mechanism while a secondary class persists → GO for the 100-paper pilot with that class named
as an open defect, provided no control changed and 4b is clean. NO-GO includes **≥2 new
false-positive classes** (the pattern, not the instance: three in one week). "Approval" never means
external extraction; the standing constraint is untouched.

Regression at close: **19/19 in `tests/test_v9_3_1_confirmation.py`** (the fail-closed test now also
requires A13.8 to fire while `REPLAY_TRIAGE.json` is absent, and the 8 evaluation-layer assertions to
be green), **136 passed** across the three v9.3.1 suites, gate **39/49 with A11.2 DISPATCH GATE still
FAILING CLOSED**, `experiments/covalentformer/v9_3/` untouched, and no fresh-holdout paper opened.

---

## 2026-12-20 — External package: the shippable set is now BUILT, and three files that were marked *ship* could not be

**Motivation.** `QUALIFICATION_ANSWER_KEY.INTERNAL.md` sat in the same directory as the
candidate-facing materials. The README said "NO — never, under any circumstances" and the key is
marked DO-NOT-DISTRIBUTE in its title and first line, but that is a convention: `cp -r external/ ...`
or a zip of the directory shipped it, and by our own rule a candidate who has seen the key must be
re-qualified on a fresh item set — so one shell command voided the round. The same applied to
`PRODUCTION_ESTIMATE.md` (internal cost and blocker analysis).

**Method.** Internal-only files moved to `external/internal/`; the candidate bundle is now assembled
by `external/make_candidate_bundle.py` into `data/v9_3_1_external/candidate_bundle/` from an explicit
list, and the build **refuses to write** — naming the offender and deleting its staging directory —
unless ten assertions hold: closed set; withheld artefacts absent **by hash** and **by distinctive
content line**; no grading secret (answer key, adjudication, quarantine prediction, prior submission,
verdict file, absolute local path, agent name); **no verdict row** (an internal record coordinate
attributed to a reader on one line); no internal reference in any candidate-facing document; an
extension allowlist; a non-stale rules edition; nothing per-run in the bundle; and **no paper of the
fresh confirmation cohort cited by id or DOI**. Proven by `test_candidate_bundle_guard.py`, which
plants eight pieces of contraband in the staging area and asserts for each that the build exits
non-zero, names the offender, leaves the previous bundle untouched and writes nothing.

**Results — three files marked *ship to candidates* could not be shipped, and the convention had not
noticed any of them.**

1. **`page_render.py` embeds fifteen auditor verdicts** on named internal records
   (`('doc_121876/e2/p0', 'doc_121876', ['1'], 'a09')` and fourteen more). It is excluded; the
   verdict-row clause refuses it even if someone adds it to the shippable list, which the guard test
   asserts against the real module. Candidates do not need it — rendering is now described
   tool-agnostically (any viewer, 170–400 dpi), and the instruction *"the tooling is supplied with
   your packet"*, which is what made shipping it look obligatory, is gone.
2. **`VERSION_MANIFEST.md` and `make_version_manifest.py`** both name the answer key and enumerate the
   whole repository layout. Shipping either told a contractor the key exists and where. Both are now
   internal; the external team gets the bundle's own `BUNDLE_MANIFEST.json` + `verify_bundle.py`
   instead — the same hash-identity guarantee with none of our paths in it.
3. A mutation test (disabling the hash and content checks) confirmed the guard test is not vacuous:
   an **excerpt** of the answer key — different bytes, different filename — shipped with those two
   checks off and was caught only by the content fingerprints.

**Correction to a claim this log and the instructions both carried.** *"Every confirmed wrong
direction sat downstream of a table the text layer could not reach"* is **not** what was measured:
`wrong_direction_validation.json` reports **13 of 15 flagged, 2 not**. The instructions and
`PRODUCTION_ESTIMATE.md` §2 now say 13 of 15 (87%) and name the two exceptions; the superseded
wording is recorded here rather than deleted. The surrounding table-loss figures are restated as
measured rather than estimated: **107 of 408 announced tables lost across 45 of 100 papers (71 raster,
36 vector)**, at **~304 ms/paper** (227.9 ms detect + 75.8 ms render), i.e. **~15 min CPU and ~1.4 GB
for 3,000 papers**. That machine cost is explicitly separated from `f_render`, the **human** reading
time, which remains unmeasured.

**Accepted limitation, stated rather than fixed.** `check_my_submission.py` and `outcome_semantics.py`
ship **byte-for-byte** — we grade with those bytes and an extractor disputing a rejection must be able
to show which bytes they ran. Their comments and docstrings carry **41 internal paper ids, 28 record
coordinates, 6 reader ids, 5 finding ids, 6 version numbers, 4 repository paths and 3 workstream
names**. They are exempt from the internal-reference clause **by name**, with the reason recorded, and
the build counts every reference into `CANDIDATE_BUNDLE.provenance.json`, so the exemption is measured
rather than assumed. Removing them cleanly is possible — comment stripping is provably
behaviour-preserving (the AST is unchanged; verified) — but it needs a second generator plus a handful
of docstring and runtime-message substitutions, and it moves the identity story from *same bytes* to
*same parse tree*. Not taken; it is a decision for the pilot review, not an oversight.

**Package completeness, against the production list.** Added: the checker's exact invocation, what a
pass looks like, the exit codes, and that warnings do not gate (instructions §8); what to deliver, the
per-paper metadata fields, acceptance/return/withdrawal/set-aside outcomes and **one correction round
by default** (§9, §10); rendering before declaring a value, a stereocentre or a unit unavailable (§5,
§6b); and a 3,000-paper workload table and ranked operational risks (`PRODUCTION_ESTIMATE.md` §3.1,
§3.2) built only from measured per-paper quantities, with 0.92 h/paper labelled **task size, not human
hours**, and 23.3% and 4.0 questions/paper labelled **floors**. No dataset-quality or yield projection
was added; §0's prohibition stands.

**Qualification provenance, now mechanical.** All 13 DOIs cited by the exercise resolve to papers in
the audited development corpus; **0 of the 25 fresh-cohort papers appear anywhere in the bundle**, by
id or DOI, asserted on every build. The cohort file was read for its identifier list only.

**Artifacts.** `experiments/covalentformer/v9_3_1/external/make_candidate_bundle.py`,
`.../test_candidate_bundle_guard.py`, `.../internal/`,
`data/v9_3_1_external/candidate_bundle/`, `data/v9_3_1_external/CANDIDATE_BUNDLE.provenance.json`.
Bundle roll-up `5a975d62…`, rules edition `ec326993…` (not stale, source `cc427a0a…`), enum block
`3232026c…`, checker `f2e8a742…`. Determinism test 3/3, guard test 8 plants all refused.
**No external extraction is authorised and none was initiated; no fresh-holdout paper was opened.**

**RESOLVED, same day — the verbatim-shipping question is closed, and the exemption is narrowed.**
Ruling: ship `check_my_submission.py` and `outcome_semantics.py` **byte-for-byte**; do not build the
derived-checker generator. We grade with those bytes, so a parse-tree identity would trade a property
that matters for one that does not, and a second generator is a second thing that can drift. The
check that decided it: **neither file contains the verdict-row shape** — zero lines pairing a record
coordinate with a reader id, zero reader ids in the checker, and the two in `outcome_semantics.py`
are aggregates (`a06: 15 records over 12 papers`, `a08 found the same instability at -15%`), not
verdicts on named records. The line is **the verdict on a named record**, and these files are on the
right side of it; a contractor learning a fault class has 15 instances learns nothing usable.

The by-name exemption is therefore **narrowed to the internal-reference clause alone** — which is how
`make_candidate_bundle.py` was already written (`kind` is consulted in exactly one place in
`verify_dir`), but it was not pinned. It is now: `plant_verdict_in_tool` plants an adjudication line
inside a copy of the shipped checker **at its own bundle path**, so it is checked as a verbatim tool,
and asserts the build refuses. A mutation widening the exemption to the verdict-row clause makes that
plant ship, and the test reports `THE PLANTED BYTES ARE IN THE OUTPUT` — so "safe because it was
measured tonight" is now "safe because it cannot pass". The hook grew a `DEST=FILE` form for this;
a bare plant is still left out of the expected set so the closed-set clause keeps being exercised.

**RELEASE FREEZE BUILD — and one pattern narrowed, because it blocked the build.** Regenerated against
the final contract `01777622ab815241…`: edition `0d1504794e21a0c5…`, enum block `fe6685c98bbab42c…`
carried through **byte-identical**, 19 fields, bundle roll-up `89da8dd4d248acd9…`. Determinism 3/3 and
byte-identical across two consecutive separate-process runs for both the edition and the whole bundle;
guard test 9 plants all refused; `tests/test_v9_3_1_recorded_digests.py` 4/4; `stale: false`;
`missing_roles: []`.

The build **refused twice before it wrote**, on the word `adjudicat` in the new contract text and in
`outcome_semantics.py` — both the AGGREGATE form ("the audit's largest adjudicated fault group, 15
records over 12 papers"), which carries no record coordinate and no verdict on a named record. The
pattern was narrowed to adjudication **artifacts** (`adjudicat* table|file|sheet|log|export|csv|json`,
`adjudications.json|csv`), the same correction already made for `auditor's verdict`, and for the same
reason: the leak is clause 5, a verdict attached to a **named internal record**, which is universal and
exempts nothing. Coverage is unchanged — a prose list of record verdicts still trips clause 5; what is
no longer refused is prose that teaches from an aggregate. Measured on the release bundle: **0 verdict
rows in any file**, `page_render.py` absent, 0 holdout papers cited, `doc_12345` the only paper id in
any candidate document.

**OPEN, not fixed (recorded for the owner of rule 9c-decies).** `observed_direction_basis` gained
`fold_change`, and **neither candidate-facing document moved**: `VOCABULARY_REFERENCE.md`
(`34afef40…`, unchanged) never mentions `observed_direction_basis` or `fold_change` at all, and
`EXTRACTION_INSTRUCTIONS.md` §5 still presents a three-row table as the complete basis mapping with
only two of the three values in it. The contract gives the third a rule, a table row and a required
companion field. This is the 2026-11 failure mode inverted — then a rule added a value the checker
rejected; now the contract and checker carry a value the extractor instructions do not teach.

**RETRACTED, same night — half of that finding was my misreading.** §5's table was never an enumeration
of the basis vocabulary: its three rows are three kinds of **sentence**, and the first routes to
`objective_met`, not to a basis at all. So "three cases, three rows" was correct and there was no
internal contradiction; `"2-fold less potent than 7"` is correctly `author_qualitative`, because it is
PROSE and the contract scopes `fold_change` to a table with only a fold or relative-potency column.
`VOCABULARY_REFERENCE.md` is likewise out of scope by its own title — "the six distinctions that cost
the most" is a targeted document, not an enum listing — and **no basis enum is to be added to it.**
Recorded because the retraction matters: I read a routing table as a vocabulary table and reported a
contradiction that was not there.

**What WAS real, and is now fixed.** The concise instructions had **no routing row for a fold-only
table**: `fold_change` appeared once, as a field, never as a basis value, so an extractor working from
the quick guide alone had nowhere legal to go — `measured_values` errors on a fold-only row and
`author_qualitative` is for prose. **197 outcomes in our own corpus carry a fold change**, so it is a
first-attempt-failure generator. One row was added to the §5 table, copied from the contract's own
routing (9c-decies) so no new reading is introduced, plus the contract's refusal rule: `fold_change`,
like `author_qualitative`, is refused when the absolute values are present and decide the direction.
The §5 table now has the same four rows as the contract's.

Two notes on that edit. The lead-in read "the three cases are kept apart" above what became a four-row
table, so **the count was removed rather than restated** ("the cases are kept apart") — true now and
true if a fifth row is ever added. And the table's header still reads "the sentence you have" while the
new row is a column rather than a sentence; the row text was dictated and the header is out of scope,
so it stands, recorded here.

**Residual recorded by the lead, deferred.** Clause 5's 80-character window means a record coordinate
and a reader id far apart on one line do not trip it. In documents clause 6 catches both identifiers
independently; the exposure is only inside the two executables, which are exempt from clause 6 alone.
`page_render.py` and its fifteen verdicts are correctly outside the exempt list, so nothing exploits
this today. Minor.

**Header fixed too, and that closed the loop on the row.** The table header read "the sentence you
have" above a four-row table whose new row is a table COLUMN, so an extractor skimming for a sentence
shape could skip the one row that exists to catch the fold-only case — the header decides whether the
row gets read. Changed to "the evidence you have". One word; rows, lead-in and everything else
untouched.

**FINAL FREEZE HASHES.** Edition `0d1504794e21a0c558fa43f1823a6e7ee99d29606f0c68bac40ccdd66768cd96`
from contract `01777622ab815241cd7f2bb4a848cae2022d7d5160bfe2fc6f4bc542f6d629ed`; enum block
`fe6685c98bbab42cbb3996504a9494466406aad7879d942b5ad45474e84fffd9` (19 fields, carried through
byte-identical); instructions `90226db614808c5c8daeaba3b0e0c5fb5ecde70054b9eedc3204a012865c7e43`;
**bundle roll-up `0352bea94f3bee6aff1553a8ef36c7f28c7b1ea8f982b69e78e6029354b60563`** over 8 listed
files + `BUNDLE_MANIFEST.json`. Determinism 3/3 and the bundle byte-identical across two consecutive
separate-process runs; guard 9/9 plants refused; recorded-digest guard 4/4; both verifiers clean;
`stale: false`; `missing_roles: []`; `page_render.py` absent from the candidate set; 0 verdict rows;
0 holdout papers cited. **No external extraction is authorised and none was initiated.**

---

## 2026-12-20 — Numerical layer: two silent-corruption defects closed, two majors resolved

**Motivation.** An independent review of the v9.3.1 numerical-integrity layer
(`data/v9_3_1_review/NUMERICAL_REVIEW.md`, 20/20 green, every figure recomputed on slice A) found
that the two rules written to catch the dataset's most dangerous defect classes were both failing,
and failing *silently in the dangerous direction*. Development is closing, so the brief was: fix
exactly these, prove each, stop.

**Slices, named.** **Slice A** = `data/v9_3_run/workspaces/*/out/*.json`, 120 submissions over 102
papers, 5,822 outcomes — every figure below. **Slice B** = `data/v9_3_run_export/v9_2_source_records.jsonl`,
100 papers / 5,081 outcomes. **None of the 25 fresh holdout papers was opened**; the cohort file was
read for its identifier list only, to exclude them. No extraction, no dispatch, no agents, no GPU.

### C1 — the one-sided inline unit: a hard error on the correct record, a silent pass on a 1000x inversion

`mixed_units_not_normalised` required **both** value cells to carry an inline unit. With one
annotated the guard never fired and the direction check then compared two numbers a thousand-fold
apart, in both directions at once:

| record | science | before | after |
|---|---|---|---|
| `'0.892 μM' → '864.1'`, `units='nM'`, `decrease` | 892 → 864 nM, **correct** | `direction_contradicts_values` **[ERROR]** | `mixed_units_not_normalised` only |
| `'0.892' → '864.1 nM'`, `units='μM'`, `increase` | **a 1000x inversion** | **CLEAN** | `mixed_units_not_normalised` |

**Method, and the one judgement call.** The review proposed converting through `_UNIT_CANON` (take
the annotated cell's unit as authoritative for that cell and `units` for the other). The lead
overrode that and the override is right: *which* cell `units` governs is not recoverable from the
record, so the fix **refuses the comparison and says why** rather than picking a scale. Guessing
here would be the same 1000x fault committed by the checker. `numeric_direction` returns reason
`one_sided_inline_unit`; the units axis asks for `value_before_normalised` /
`value_after_normalised`. Supply them and the correct record is **clean with both cells still
verbatim**; supply them on the inversion and `normalised_values_contradict_direction` catches it —
**there is no state in which the inversion passes.**

Two secondary corrections were needed to stop the fix creating new faults, both measured:
`units_field_unit` tests the inline unit against the **tokens** the `units` field names, so `'51%'`
under `'% degradation'` agrees (an earlier draft compared canonical strings and made six
doc_127471 rows look like a hazard); and `unit_mismatch` / `one_sided_inline_unit` now join
`units_field_names_two_units` in the branch the module already labelled *"a direction here is a
unit defect, not a sign defect"*, so the record takes one hard error naming the defect instead of a
second aimed at `observed_direction_basis`, the one field that is not wrong.

**Measured footprint.** 4 outcomes, 2 submissions, **one paper** (doc_64899, `'>1 mM' → '34.2'`
under `units='μM'` — a real ~30-fold decrease the layer declined to read). **All four were already
hard-erroring on `unit_suspect_without_correction`, so no submission newly bounces.** The
false-pass half has no slice-A instance, which is the point: nothing would have detected one.

### C2 — `author_qualitative` accepted either sign for the same quote

`classify_hedge` returned only `'comparative'` and exposed no polarity, so on `endpoint='hERG IC50'`
with `direction_quote='compound 7 was 10-fold less potent than 6'`, **all three of `increase`,
`decrease` and `unchanged` passed clean** — the audit's largest adjudicated fault group (a06, 15
records / 12 papers: a sign inferred from prose) walking through the path built to *preserve* those
rows.

The classification now exposes its polarity (`classify_hedge(..., with_polarity=True)`,
`comparative_polarity`), resolved through an explicit, reviewable **endpoint-polarity table**
(`endpoint_polarity`): IC50/EC50/Ki/Kd/MIC/CL lower-is-better, pIC50/pKi/solubility/t½/AUC/%F/Papp
higher-is-better. **Endpoint polarity is not property polarity** — "10-fold less potent" on an IC50
means the NUMBER goes UP — and the inversion runs in exactly one direction (a stated change in a
*quality*, on a lower-is-better endpoint), so the contract's separation of `observed_direction`
from `desired_direction` is untouched; an opposite observed/desired pair is still clean.

**Hypothesis under test: does the polarity reading invert correct records?** Measured against the
only ground truth available — the **24 outcome-level `quote` fields in slice A that classify
comparative**, author verbatim sentences of exactly the shape `direction_quote` will carry: polarity
**agrees with the extractor's recorded direction on all 12 where it resolves, declines on the other
12, and contradicts none**. The declines are the equivalence statements ("retain antiischemic
potency", "potency similar to the ethyl ester 6") recorded as `unchanged` — the rows that must not
be flagged.

**Three negative results found and fixed during that sweep**, each a hard error on a correct record
that the first draft would have shipped:
1. the clause regex **consumed** its match, so "a more significant loss in binding affinity" matched
   `more … binding` first, swallowed the word `loss`, and returned a confident *opposite* reading.
   Wrapping the clause in a lookahead makes the scan overlap; the two polarity words now disagree
   and the sentence is correctly reported unreadable. **A conflict must never be resolved by
   whichever clause the regex engine reaches first.**
2. a **negated** comparative read as its opposite — "did not have better potency than…", "without
   any loss of EP2 agonist activity", both real corpus sentences. Negation within three words now
   **drops** the clause: "not better" does not mean "worse".
3. whole words instead of stems lost "led to a reduction in … potency" entirely, the same suffix bug
   `COMPARATIVE_STATEMENT` was already fixed for.

**Footprint today: zero** (no `author_qualitative` rows exist in v9.3). Prospectively: every
qualitative row of the 3,000-paper external run. **Severity: error, by argument not by oversight** —
recorded in `ERRORS_BY_ARGUMENT`. It reports an *internal contradiction* between the record's own
quote and its own direction field (the shape of `direction_contradicts_values`, with the quote
standing in for the numbers); complying deletes nothing (flip the sign, or record `not_determined`
and keep the quote); and it is the only check on a06. It fires **only** on a strict
increase↔decrease opposition, with every clause agreeing and the endpoint polarity resolved, and it
reads `direction_quote` **only** — never `note`, never `quote`, so review finding M6 (the
annotator's own prose deciding a severity) is not reproduced here.

### M4 — `check_outcome` crashed on a non-string field

`endpoint`, `units`, `units_verbatim` and `direction_quote` reached regexes and `.strip()`
unguarded. Slice A already carries **46 dict-valued `fold_change` fields**, so non-scalar outcome
values are not hypothetical. A traceback is worse than a missed rule: the submission stops being
checked at all and a paid external extractor gets no line to fix. Now
`outcome_field_not_a_string` (error, structural), naming the field and the type, with the rest of
the outcome still checked. `quote` and `note` are covered too — they reach GOAL_INTERPRETATION
through `str()`, which does not crash but reads a dict's *repr* as prose. **0 firings on slice A**:
a guard, not a new bounce.

### M2 — the cohort exemption resolved by RE-LABELLING, not by wiring

`V93_COHORT_EXEMPTION` was declared and **read by nothing**: `check_my_submission.py` mentions it
in a comment and routes purely by severity, so **1,059 of slice A's 1,394 outcome-level hard errors
(76.0%) were "exempt" by declaration and bounced anyway**, 524 of them on `x12/doc_13344`.

**Decision: documentation only, stated as such.** It was *not* wired in, for three reasons: the
checker cannot tell a v9.3 record from a v9.3.1 one, so routing would need a cohort flag the
*submission* asserts — a switch for turning the 1000x rules off on 3,000 externally extracted
papers; on a v9.3 record the one response that clears `unit_suspect_without_correction` is to
**delete `unit_suspect`**, the sole record that a 1000x defect exists; and the 1,059 findings are
*true* of those records, so suppressing them would mask the real faults among them. The dict now
carries `enforced: False`, `documentation_only: True` and `effect_on_the_checker: NONE`, and
CONTRACT.md states plainly that **the 120-submission v9.3 validation run does not pass the v9.3.1
checker and is not expected to**; whether it is re-run or re-labelled stays a separate costed cohort
decision. Its slice labels are corrected: `applies_to` named slice A while the counts were slice B's
(556 / 379 / 10); slice A is **567 / 386 / 11** and both are now carried, each labelled.

### Re-measurement

| | before | after |
|---|---|---|
| slice-A outcome-level hard errors | 1,394 | **1,398** |
| `mixed_units_not_normalised` | 9 | **13** |
| `direction_basis_missing` (warning) | 1,117 | **1,110** |
| `direction_contradicts_values` | 7 | 7 |
| `qualitative_direction_contradicts_quote` | — | 0 |
| `outcome_field_not_a_string` | — | 0 |
| direction-axis errors clearable by **deleting content** (review C4) | 92 / 97 (95%) | **96 / 101 (95%)** |

The +4 is doc_64899's now-visible 1000x hazard; the −7 is the unit-defect rows the direction axis no
longer second-guesses. **The self-poisoning measure did not move** — deleting the values and
blanking `note`/`quote` still clears 95% of the direction axis, and these fixes are not claimed to
close it. Closing C4 requires an EMPTY cell to cost what a wrong one costs, i.e. the deferred
severity decision on `direction_basis_missing`, which stands on its own evidence: on the rows it
warns about, `measured_values` errors on **100%**, `author_qualitative` on **98.0%**, and only
**2.0%** carry a promotable quote, so `not_determined` — deleting the direction — is the single
error-free answer. **It stays a WARNING.**

### Accepted limitations, recorded and NOT acted on

* review **M3**: `fold_change` is still invisible to the whole axis (197 slice-A outcomes carry one,
  `fold_change_direction` null on all 114 in the prescribed shape, no code mentions it);
* review **M5**: `not_determined` still has no downstream counter, so the deferred severity decision
  still cannot be measured — one counter in `score_all.py`'s outcome block, not this workstream's
  file;
* review **M1** (`endpoint_names_no_measured_quantity` ignoring the `units` field that names the
  metric, 72 of 238 firings) and **M6** (the `note` channel deciding `goal_interpretation_as_direction`,
  81% of its firings) are **open**; they were outside this brief;
* minors **m1–m5**, including `direction_within_tolerance` sitting unraisable in `CODES`;
* fix 2 does **not** flag `unchanged` against a quote stating a fold-change: `unchanged` is not the
  strict opposite of a direction, and reading a magnitude out of prose is a second inference.

### Proof and artifacts

Each fix is proven **twice** — on the real failing record, and by **injected mutation**: the fix's
own mechanism is neutered inside the test and the pre-fix behaviour must return. Neutering
`one_sided_inline_unit` brings back both the false error and the silent pass; neutering
`endpoint_polarity` to a constant makes **11 of the 24 real author quotes read backwards**;
emptying `_TEXT_FIELDS` restores the traceback. Changed:
`experiments/covalentformer/v9_3_1/outcome_semantics.py`,
`experiments/covalentformer/v9_3_1/CONTRACT.md` (9c-bis extended, 9c-quater's polarity clause,
new 9c-nonies, the scope note rewritten, four Appendix B2 rows),
`tests/test_v9_3_1_outcomes.py` (section 8: 19 new tests, 83/83 green) and
`tests/test_v9_3_1_numerical_review.py` (the four defect tests **inverted** and the moved footprints
re-measured, per that suite's own rule that a defect test which quietly starts passing the other way
is a lie; 20/20 green). `experiments/covalentformer/v9_3/` is byte-identical.

---

## 2026-12-20 (same day, round 2) — Numerical layer: the value-notation class closed as one table

**Motivation.** An adversarial tester found C1-A…C1-F, all in `outcome_semantics.py`, all one
failure mode — **a number the parser misreads produces a hard error on the correct record and a clean
pass on its reversal.** The lead stacked them on one workstream rather than opening a second front,
on the ground that three passes over `parse_value` means three chances to re-break each other, and
asked for **one enumerated table of every spelling we know about** as the artifact.

**Slice A** throughout (`data/v9_3_run/workspaces/*/out/*.json`, 5,822 outcomes / 102 papers). The
25 fresh holdout papers were not opened; the cohort file was read for its id list only, and every
loader asserts no holdout id appears. No extraction, no dispatch, no agents, no GPU.

### C1-B (Critical) and C1-A (Major) are ONE defect: ASCII-only number glyphs

`1.2 × 10−6` — **the spelling this module's own docstring quotes as a real corpus unit**
(`'× 10−6 cm s−¹'`) — parsed as the **mantissa** `1.2`, so Caco-2 Papp falling 1.2e-6 → 3.4e-7 read
as a *rise*: the correct `decrease` hard-errored and `increase` passed clean. The same root made
`−0.5` (U+2212) parse as *nothing*, so logP, logD, ΔTm, ΔG and ΔΔG — every legitimately negative
endpoint — raised `measured_basis_without_numbers` on a measurement that is present, whose two
cheapest responses both delete it. The 2026-12-19 fix for `4.1e-4` (doc_9720) had covered the `e-`
spelling only, so the typographic form was never reached.

**Fix: `_VALUE_GLYPHS` / `_fold_value_glyphs`** — U+2212, U+207B and the superscript digits, folded
in `parse_value`'s own copy. `Measurement.raw` keeps the packet's characters (rule 5).
**Field-typed, as wsB's ligature fold is:** value cells only, never `units`, because `_UNIT_SHAPED`
deliberately accepts `× 10−6 cm s−¹` as a real compound unit and a full NFKC fold would rewrite the
superscripts it depends on. The map touches no letter, slash, middot or micro sign.

### C1-C (Major) — the `5/5` fix was anchored to the bare form

`_COUNT_FRACTION` required a cell that is *entirely* `n/m`, so `5/5 (100%)`, `5/5 mice` and `5 of 5`
— the same result transcribed as a table prints it — fell back to the scalar reading, 5 against 4,
a 1.25× change, and a correct `unchanged` took `unchanged_outside_tolerance`. **The 2026-12-19
defect surviving one parenthesis**, with misreporting the value as the only visible workaround.

Widened in **three closed ways, never by relaxing the anchors** (the anchors are what keep
`260 (2/6)` = 260 and `140.0 (98.9-198)` = 140.0): the written form `n of m` / `n out of m`; one
trailing parenthetical percentage that must **agree** with n/m — `5/5 (80%)` states two readings and
is **refused** rather than guessed, on the `9/4` precedent; and one trailing noun from a **closed
list** of what gets counted, because `1/2 mL` is a volume, not one of two millilitres, and an open
`\w+` reads it as 0.5.

### C1-D (Major) — the fix did not reach its own motivating record

`tolerance_na` kept `6(1)`'s point value and suspended the tolerance — and `numeric_direction` then
returned reason `sign_only`, which is not `outside_tolerance`, so a recorded `unchanged` fell *past*
the `unchanged_outside_tolerance` branch into `direction_contradicts_values`. **Only the error's name
had changed**, on doc_17246's MIC `4.9(4) → 6(1)`, the record the suspension was written to spare.
Two parts: `unchanged` on reason `sign_only` is no longer a finding (we cannot know whether the move
sits inside a dispersion we cannot read), and `_DISPERSION_IN_PARENS` gained one optional trailing
parenthetical so doc_17246's own printed form `3.5(2.7) (N=28)` reaches its own rule. **A reversed
sign still hard-errors** — cures falling 5/5 → 1/5 recorded as an `increase` remains a fault, which
is exactly what the suspension's own comment promised.
**Verified end to end on the paper, not on a fixture: all 91 of doc_17246's outcomes carry an
adjacent-parenthetical cell, and 0 now raise a direction-axis hard error.** *The lesson is the test:
verify a fix end to end, not just the rule you changed.*

### C1-E (Major) — a measured fold change could not declare itself

Tables printing **only** a relative-potency column got `measured_basis_without_numbers` on
`measured_values`, and the one escape that cleared it was `author_qualitative` + a quote — which
files a number the paper **printed** in the same class as a sentence somebody **wrote about it**.
That corrupts the provenance of the evidence, not merely the severity.

**`fold_change` is now a third `observed_direction_basis`**, requiring the `fold_change` field
(`fold_change_basis_without_fold_change`), and refused when the absolute values are present and
decide the direction. **`measured_values` deliberately still errors on such a row**: it means *the
absolute values in this record decide the sign*, which `qualitative_basis_with_numbers`, the exporter
and the scorer all read, and widening it would destroy the distinction this fix exists to protect.
This is why the tester's own `test_C1_E_fold_change_only_row_may_declare_measured_values` stays
xfail: the remedy is a new basis, not a wider one. **197 slice-A outcomes carry a fold change, 163
of them sit on rows warned by `direction_basis_missing`, and 0 remain unresolved once they declare
it** — the only change in either round that *adds* information rather than flagging.

### Blast radius: measured, not argued

**Every one of the 5,822 slice-A outcomes has a byte-identical finding set before and after round 2,
and the hard-error total is 1,398 either way.** All five are prospective guards: these spellings are
rare in v9.3 and happened not to collide with a recorded direction. Six value cells on two papers
carry U+2212 or a superscript; 27 cells parse as counts and 118 carry a suspended tolerance, both
unchanged.

**One silent semantic change, reported rather than buried.** doc_126779 writes its MIC ranges with
U+2212 as the **range dash** (`'7.94−30.5'`). Folding the glyph makes `_BARE_RANGE` match, so two
cells now read as `unchanged` (overlapping intervals) where they previously read as a point
comparison. No finding moves — `nd == 'unchanged'` on overlapping intervals is deliberately not one
— and this is the existing hyphen-range policy applied uniformly, not a new policy. It does mean a
reversed sign on those two rows is no longer refutable, identically to every hyphen-written range in
the corpus.

### Found while verifying, and deliberately NOT fixed

* **C1-F, thousands separator** (`'1,250'` → 1.0). The tester graded it Minor and the lead did not
  route it here. A comma is ambiguous between a thousands separator, a European decimal point and a
  list — `1,25` is 1.25 in half of Europe — so deciding it is a **contract** question, not a parser
  tweak. Named in the table and in 9c-decies, which tells the extractor to write `1250`.
* **A `±` cell with a trailing exponent** (`'5.82 ± 0.26 × 10−6'` → 5.82), found in the corpus at
  `doc_128818/e0/p1/o1` while proving C1-B, because `_PM` matches before the exponent. **Left on
  purpose, and the reason matters:** its partner cell is `'6.03 ± 0.48'`, both are mantissas under a
  header carrying the 10⁻⁶, so **the record is correct as stored and comparing 5.82 with 6.03 is the
  right comparison**. Multiplying the annotated cell alone would hard-error a correct record — this
  is C1's one-sided problem with a scale *factor* instead of a unit, and it needs C1's
  refuse-don't-guess treatment, not a parse tweak. Recorded, open.
* **Review M1** is still open and now has a second instance: `ΔG binding (kcal/mol)` raises
  `endpoint_names_no_measured_quantity` because `MEASURED_QUANTITY` has no `kcal`.
* **Review M3's other half**: `fold_change_direction` is still null on all 114 rows in the
  prescribed shape and is **not** checked against `observed_direction` through the endpoint's
  polarity; `fold_change_reference` is not required.
* A **stale duplicate** of `_NOT_A_NUMBER` and `_COUNT_FRACTION` was deleted (two identical copies
  sat 20 lines apart, so an edit to the first would silently have changed nothing — the exact drift
  hazard this module keeps warning about). `_CONCISE_UNCERTAINTY` is kept, now labelled dead.

### Proof and artifacts

**The table is the artifact.** `tests/test_v9_3_1_outcomes.py` section 9 enumerates **42 spellings**
with their expected point, count, tolerance-suspension and refusal, plus **3 named as not handled**,
and asserts separately that for every spelling where the numbers decide a direction **the correct
record is clean and its reversal hard-errors** — the single assertion that would have caught C1-A,
C1-B and C1-F on the day each was written. Injected mutations: emptying `_VALUE_GLYPHS` restores the
mantissa reading, the false error, the silent pass *and* C1-A together (the evidence that they are
one defect); re-anchoring `_COUNT_FRACTION` restores `unchanged_outside_tolerance`. Changed:
`outcome_semantics.py`, `CONTRACT.md` (new 9c-decies and 9c-undecies, the basis enum, four
Appendix B2 rows), `tests/test_v9_3_1_outcomes.py` (96/96), and the inverted defect tests in
`tests/test_v9_3_1_numerical_review.py` (20/20) and `tests/test_v9_3_1_adversarial.py`.
`experiments/covalentformer/v9_3/` is byte-identical.

**Enum-block hash event (2026-12-20).** Adding `fold_change` changed CONTRACT.md's machine-readable
vocabulary block for the first time in seven source revisions:
`3232026cf7dfd340…` → **`62f9723f65ec7b79…`** (`sha256` of the `<!-- ENUMS:BEGIN -->` fence,
`n_fields` 19 unchanged, `observed_direction_basis` 2 → 3 values). This is the event the hash exists
to make visible, so it is recorded rather than absorbed. `external/CONTRACT.candidate.md` is already
regenerated and its block is byte-identical to the source's. **Two recorded digests are now stale and
need regeneration by the workstream that owns them** (`external/internal/make_version_manifest.py`;
not this workstream): `data/v9_3_1_external/VERSION_MANIFEST.json → artifacts.rules_enum_block`
(`sha256` 3232026cf7dfd340…, and `fields.observed_direction_basis` still lists two values) and
`data/v9_3_1_external/CANDIDATE_EDITION.provenance.json → enum_block_sha256` (fe6685c98b…, which was
already one revision behind before this change). **Nothing in the test suite compares either digest
against the live block**, which is why the suite stayed green and the drift had to be caught by
reading — a gap worth closing before freeze.

---

## 2026-12-20 — PRECONDITION P1 (replay triage): implemented, run, and it finds NO false positive

**Motivation.** `CONFIRMATION_PROTOCOL.md` §2 and `EVALUATION_CRITERIA.md` §11.5 make the replay
triage a **precondition of dispatch** — "do this BEFORE the run, it costs nothing" — and gate
assertion A13.8 reports it as NOT RUN. The check was documented and **nothing implemented it**. All
three known rule false positives were found exactly this way, each in the same week as the argument
against it, and a non-empty result changes what should be dispatched.

**Method.** `experiments/covalentformer/v9_3_1/replay_triage.py` (new; nothing frozen was touched).
The frozen v9.3.1 checker is run as a subprocess over **every v9.3 submission for the affected 25
plus the named control papers** — 32 submissions / 27 papers, including the 5 duplicate readings —
each against **the packet its own extractor was given**. No extraction, no GPU, no papers, no
packet rebuilt. The 25 fresh holdout papers have **no submission in the v9.3 run at all**; the
target list is asserted disjoint from the pinned holdout before any file is opened, and
`tests/test_v9_3_1_holdout_uncontaminated.py` still passes 4/4.

Two joins were hazards and are recorded because getting either wrong would have silently
mis-assigned verdicts. (1) The checker prints `episode <list index>`, but **doc_8136 stores its
episodes as ep0, ep7, ep1, ep2, …**, so the e-number of a `pair_uid` is taken from `episode_id`,
never from the index. (2) A duplicate reading writes `out/<doc>.json` while its packet is staged as
`in/dup__<doc>.json`; run without its packet, **doc_128818 raises 56 hard errors and with it 0**.
The checker discards the finding code when it prints a message, so codes are recovered by calling
`OSEM.check_outcome` on the same outcome and matching the message exactly.

**`clean` is the audit's own definition**, not a new one: a `pair_uid` among the 200 adjudicated
records and absent from `AUDIT_AGGREGATE.json → _meta.union_defective_pairs`. **143 of the 200
audited pairs sit on the affected 25 and 77 of those are clean**; all 3 audited pairs on the two
replay-only control papers are clean, so the universe is drawn from **80 clean adjudicated
records**.

### Result — 1,487 hard errors, 38 on clean records, 0 class 2

| | count | share |
|---|---|---|
| hard errors, 32 submissions | **1,487** | — |
| the two declared new-field classes (`change_quote_kind` 595; unit-convention 789) | **1,384** | 93.1% |
| residue after the declared exclusions | **103** | 6.9% |
| residue on records the audit never read | 92 | — |
| residue on records adjudicated **defective** | 8 | — |
| residue on records adjudicated **clean** | **3** | — |
| **triage universe** (every hard error on a clean record) | **38 on 22 records** | — |
| class 1 — new required field, NOT a regression | **36** | — |
| **class 2 — genuine false positive** | **0** | — |
| class 3 — true positive, checker right | **2** | — |

The whole residue is four codes: `endpoint_names_no_measured_quantity` 68,
`goal_interpretation_as_direction` 17, `both_values_censored_same_bound` 14,
`mixed_units_not_normalised` 4. The declared share here (93.1%) is higher than §11.5's corpus-wide
85% because this cohort is 27 papers, not 102.

**The discriminator was applied by name, with the absence measured, not asserted.**
`change_quote_kind` and `units_verbatim` occur **0 times** in `v9_3/CONTRACT.md`, **0 times** in the
v9.3 checker and in **0 of the 120 v9.3 submissions**. `doc_76467/e1/p32`'s
`both_values_censored_same_bound` is class 1 on the same test although it is **not** one of the two
declared classes: the remedy the checker names is `observed_direction=not_determined`, and across
**all 5,822 outcomes of the v9.3 run the observed values are decrease 2,927 / increase 2,412 /
unchanged 483 and `not_determined` 0** — the v9.3 contract and checker admitted only the three. Both
endpoints are already recorded as the same censored bound (`>20` → `>20`), so the new enum value is
supplied from what the record already holds. Nothing is invented and nothing is deleted.

### The two class-3 records — doc_129713/e5/p0 and e5/p1

Both carry `endpoint: "5-HT2A receptor affinity"`, `observed_direction: "increase"`, **no values**
(Table 1 was lost from the packet — the record's own note says so), and a note that reads *"affinity
worse, so the measured dissociation constant rises"*. **Read as fields, the record states that
affinity increased** — the opposite of the paper's "replacement of sulfur with oxygen decreases
activity at the 5-HT2A receptor". That is the realised form of the ambiguity rule 9c names, so the
checker is right and the records are not complete under the new contract. They are **not class 1**:
`endpoint` has existed since v9.3, every record carries a value for it, and
`outcome_semantics.ERRORS_BY_RULING` already rules the same way in the frozen source. The audit
adjudicated both `numeric_direction = ok` on **one reader (a00)**, with `numeric_values` and
`numeric_units` both `unknown` because the table was missing — the thinnest form the verdict can
take. **Nothing was fixed.**

### The five named controls: all UNCHANGED, and none of them vacuously

| control | record present | hard errors in scope | its §11.1 regression condition | verdict |
|---|---|---|---|---|
| doc_76255/e3/p7 | yes — `53 → 52` | **0** | any error on the order or direction axes | **UNCHANGED** |
| doc_57816 e14 | yes — 2 pairs | 2, both rule 9c | any **rule-8c** error | **UNCHANGED** (0 rule-8c) |
| doc_13917 | yes | 4, all `goal_interpretation_as_direction` | any `direction_without_evidence` error | **UNCHANGED** (0) |
| doc_53924/e1/p0 | yes — `15c → 17c` | **0** | must stay clean | **UNCHANGED** |
| doc_129713 | yes | 13, all rule 9c | none — disclosed gap | not testable by replay |

Existence is asserted per control: **an absent control raising no error is not a pass**, and that is
the shape this release exists to close.

### What this does NOT settle, and a gate tension that is the lead's call

**§14 GO item 5 as literally worded is NOT met.** It requires *zero* hard errors on clean records
excluding the two declared classes; there are **3**. Zero of the three are class 2 — the thing the
check exists to detect — and the §14 CONDITIONAL clause "hard errors … all traced to a single rule"
does not hold either (two rules: 9c and 9c-quinquies). The reading is pre-registered and the
decision is the lead's; this entry does not resolve it.

**`endpoint_names_no_measured_quantity` fires 68 times and only 2 of them have an adjudication.**
Both came back class 3. **That is a measurement on 2 records, not a rate on 68**: this replay does
not measure the rule's false-positive rate on correct records, and the fresh arm is where that rate
is honest (§6.3). The 92 residue errors on unadjudicated records and the 8 on defective records are
recorded in `REPLAY_TRIAGE.json` with their codes and are **not** classified — classifying them
would mean inventing an adjudication.

**A13.8 checks only that the file EXISTS.** It does not read it, so the assertion cannot distinguish
this triage from an empty file at the same path — the absent-measurement shape again. Recorded, not
fixed: changing an assertion during the freeze is out of scope. What currently stops the vacuous
pass is inside the script: a hard error on a clean record whose code has no adjudication, or a
not-class-1 code with no per-record adjudication, **aborts with exit 2 and writes nothing**. Both
guards were fired deliberately and both abort, leaving the previous output byte-identical.

**Artifacts.** `experiments/covalentformer/v9_3_1/replay_triage.py` (new),
`data/v9_3_1_confirm/REPLAY_TRIAGE.json` (81 KB; per-record rows with paper, episode/pair
coordinate, rule code, full audit verdict, class and the discriminator's one-line reason). Gate:
**A13.8 now PASSES — 40 of 49** (was 39). The remaining 9 failures are all P2, the packet build,
still fail-closed at 60/60 absent packets. Frozen files untouched: `experiments/covalentformer/v9_3/`,
`check_my_submission.py`, `outcome_semantics.py`, `CONTRACT.md` and `external/` are byte-identical;
`tests/test_v9_3_1_data_integrity.py` + `tests/test_v9_3_1_adversarial.py` 92 passed / 8 xfailed /
30 xpassed.

## 2026-12-20 — The 682-pair gap is v9.3 OVER-extracting, and the 240 zero-outcome rows are mostly CENSORED outcomes, not missing science

**Motivation.** v9.3 produced 1,597 unique directed pairs on the 50-paper cohort against v9.3.1's
1,147 (915 shared, 682 v9.3-only, 232 v9.3.1-only), and 240 of v9.3's pair rows carry zero outcomes
against v9.3.1's 27. Two readings were open and they point opposite ways: either v9.3 captured
science v9.3.1 missed, or v9.3 sprayed pairs. Nothing in the yield numbers distinguishes them.

**Method.** Both arms re-derived from the raw answer files, first reading per paper (10 of 50 papers
were read twice; the lower extractor index wins). All five headline facts reproduced exactly:
1,597/1,147/915/682/232, 240/27, and 98 of 119 hypothesis-bearing episodes without `hypothesis_role`.
Row counts: v9.3 1,656 pair rows, v9.3.1 1,155. Then (a) a random 30 of the 240 (seed 20261220,
`random.Random(seed).sample` over the sorted row list) read against the paper by four independent
readers, 7–8 pairs each over 16 papers; (b) the three largest outcome-bearing exclusive fans read as
whole episodes, because the 30-sample is drawn from zero-outcome rows and cannot reach the 521
outcome-bearing exclusive pairs; (c) structural statistics over all 1,656 + 1,155 rows.

### Result 1 — the 240 are three different things, and the biggest is a SCHEMA limit, not an extraction failure

30 of 240 classified against the paper: **valid_comparison 14 (46.7%), redundant_enumeration 9
(30.0%), no_data_in_paper 7 (23.3%), unsupported_parent 0**.

All 14 `valid_comparison` rows are the same shape: the authors make the comparison, both compounds
share an endpoint, and the *after* compound's result is **censored or qualitative** — `inact` (12b,
doc_108264), `> 5000 nM` (2, doc_127523), `(inactive)` (8, doc_51825), `no suppression` (147,
doc_51825), `inactive at 10 μM` (three D-amino-acid OXA analogues, doc_76454), `Inactive`
(10 and 16, doc_36647), `32 %e / 19 %e inhibition at 1 μM` against a parent's 8 nM IC50 (23/24,
doc_53940). In every case the extractor's own `note` field already carries the correct value in
prose. The pipeline read it; the outcome schema could not hold it.

**This loss is biased in the worst possible direction.** A censored "inactive" is an activity cliff —
the most informative edit for an edit-effect model. Dropping these 14 and keeping the measurable
deltas skews the corpus toward small effects. Corroborating arm-wide: v9.3 records a non-numeric
`value_after` on 787 of 3,321 outcome values (23.7%) and a null one 9 times; v9.3.1 records 1,241 of
2,891 (42.9%) non-numeric and 44 null. v9.3.1's near-absence of zero-outcome rows (27 vs 240) is
substantially **v9.3.1 writing the censored value down** where v9.3 wrote nothing.

**Distribution of all 240.** 25 of 50 papers, 64 episodes; top 1/3/5/10 papers = 14.2% / 37.5% /
55.4% / 76.7%; max 27 in one episode (doc_127024__ep7); 14 episodes hold ≥5. Concentrated, not
spread. `relationship_type: synthetic_relationship` on 142 of 240 (59%), of which 124 sit in
episodes typed `synthetic_feasibility`; `intent_pair_link: unsupported` on 129; `parent_basis:
unknown` on 50, absent on 17. 239 of 240 episodes are `synthesis_status: synthesized`.

**They do cluster in the exclusive pairs: 161 of 240 (67.1%) are v9.3-exclusive, against a 42.7%
baseline and 39.0% for the outcome-bearing rows.**

**One field separates the should-not-exist rows cleanly.** On the labelled 30,
`relationship_type == synthetic_relationship` flags 15 rows: 13 bad / 2 good — 87% precision, and it
catches **9 of 9** `redundant_enumeration` rows. `intent_pair_link == unsupported` flags 12 at 83%.
The 9 redundant rows are all one move: a synthesis sentence ("…to afford intermediates 16a−i",
"treatment of 17a−i with 18 afforded 19a−i", "2-chloropyrimidine-4-carboxylic acid (19) with…to
furnish 22−48") expanded into one pair per analogue, between compounds that were never assayed.

### Result 2 — the 682 extra pairs are mostly enumeration; 56% are not even new molecules

Decomposing why v9.3.1 lacks each of the 682:
- **384 (56.3%) are the same *after* compound paired against a DIFFERENT parent.** Not extra science —
  the same molecule re-anchored. 100 of these carry `intent_pair_link: unsupported`.
- 273 (40.0%) introduce a molecule v9.3.1 never paired; 80 of those are `synthetic_relationship`
  and 97 are zero-outcome.
- 21 (3.1%) pair two molecules v9.3.1 knows but never joined; 4 (0.6%) are direction flips.

v9.3 assigns 1.39 parents per product (30.5% of products have ≥2, max 7); v9.3.1 assigns 1.14 (12.3%,
max 4). Max fan-out 74 vs 28; 39 parents fanned to ≥10 vs 18; **62.0% of the exclusive pairs sit
under a parent fanned to ≥10 analogues, against 31.3% of the shared.** Exclusive pairs are
`synthetic_relationship` 24% vs the shared 3% (8×) and zero-outcome 23.6% vs 8.3% (2.8×).

**The decisive signal — and it is a perfect separation.** v9.3 anchors **174 of 1,656 pair rows
(10.5%) on a `before` label absent from the packet's own `compound_labels`**. v9.3.1 does this
**0 of 1,155 times**. All 174 are v9.3-exclusive; **0 of the 915 shared pairs** have it. A parent
that is not a labelled compound in the paper cannot be a matched-pair partner.

**Three largest outcome-bearing fans, read as whole episodes (~172 of the 682): ~18 (~10%)
defensible.**
- *doc_13752* (parent 13a, fan 74, 70 exclusive) — MIXED, 12/74 legitimate. 13a is the real lead
  ("One of the lead compounds generated by the screening program was … (13a)"), but the Discussion
  moves the anchor after one step: "The acetamide **17c**, which differs from the lead compound 13a
  only by replacement of the 3-acetic acid with a 3-acetamide … **When the 1-benzyl group of 17c was
  replaced** …". 62 of 74 pairs differ from 13a at 2–4 positions at once. v9.3's parents are
  13a×75 / 17c×20; v9.3.1's are 17c×16 / 13a×4 — the paper's own ratio. **The paper supports v9.3.1.**
- *doc_12958* (parent 2, fan 57, all exclusive) — MECHANICAL, 0/57. **Compound 2 is not in this
  paper**: it is a 4-(arylamino)quinoline from part 3 of the series, absent from
  `compound_labels` (verified: labels start at '10'), with no row in any table. All 57 rows carry
  `before_inferred: true` and 56 of 57 carry the identical `value_before` of `0.1`, lifted from one
  parenthetical. Meanwhile the authors spell out fourteen "cf. compounds X and Y" comparisons —
  which **v9.3.1's 56 pairs reproduce almost item for item and v9.3 did not capture**. Both arms
  produced ~57 pairs in this paper and agree on none.
- *doc_12727* (parent 2, fan 47, 45 exclusive) — MIXED, 10/45. Parent 2 is genuinely the stated
  starting point and Table 1 is a substitution table on its backbone, so 10 single-acyl
  substitutions are real misses by v9.3.1; the other 35 are 2–6 substitutions at once. v9.3 emits
  85 rows for 57 unique pairs here, the same fan applied twice across two episodes.

Outcome *values* survive scrutiny throughout — a dozen spot-checks against printed tables found no
fabrication. The defect is the **pairing and the change description**: for 70 of 74 pairs in
doc_13752 the `change_quote` is two synthesis-section compound names concatenated, and in doc_12727
it is a table cross-reference ("substitution for 2: as above"), with an HPLC retention time spliced
in for 47/48/49 — the only field that distinguishes those three compounds is the one the quote drops.

**Verdict: the 682-pair gap is v9.3 over-extracting, not v9.3.1 under-extracting.** A conservative
union of disqualifiers (synthetic_relationship OR zero-outcome OR unsupported link OR off-packet
parent) covers 313 of 682 (45.9%) against 26.0% on the shared pairs; the read fans put the real
defensible residue near 10%. The recoverable part is identifiable and narrow: **single-site edits
off a reference compound the authors explicitly anchor their table on.**

### Result 3 — `hypothesis_role`'s absence is NOT extractor error, and a mechanical back-fill would be guessing

**The contract question first.** v9.3's `CONTRACT.md` *does* define the field (rule 9b line 360 and
Appendix A line 690, same five values as v9.3.1), but the same paragraph says "**The fields stay
optional**; a value outside the list is an error", and `v9_3/check_my_submission.py` carries the
comment "*Everything here is optional: a missing axis is a finding, a misspelt one is a defect*" —
it validates the value and never the presence. The field is absent from the "Required, every pair"
list. **98 of 119 blank is a finding the contract anticipated and chose not to enforce, not
extractor error.** v9.3.1 reaches 91/91 (88 with a quote) because rule 9b was fixed to *name*
`hypothesis_role_quote` — until then the rule demanded a quote with nowhere to put it, had a 0-of-24
satisfaction rate, and two extractors invented the field name.

**Recoverability, all 98 adjudicated from the record alone** (hypothesis text, its quote, objective,
strategy, intent_class, decision_type — two readers, 49 each):

| role | n | confident | ambiguous |
|---|---|---|---|
| design_motivation | 50 | 37 | 13 |
| post_hoc_explanation | 28 | 22 | 6 |
| prior_knowledge_applied | 17 | 9 | 8 |
| background_only | 2 | 0 | 2 |
| unclear | 1 | 0 | 1 |
| **total** | **98** | **68 (69.4%)** | **30 (30.6%)** |

Of the 30 ambiguous, **22 would be settled by opening the paper** (they turn on where the passage
sits — Introduction vs design narrative vs Discussion — or on the provenance of a phrase like "this
result") and **8 are definitionally indeterminate**: sentences that are simultaneously prior
knowledge and this episode's design rationale ("Based on this previous work, we surmised…", "the
rationale originated from our previous SAR study…"), which the contract's own note that prior
knowledge "is still a legitimate design motivation" permits without giving a tie-break.

**All 98 records carry a non-empty `hypothesis_quote`** — the evidence the role depends on is
present. That is what makes re-adjudication possible and a bulk default unnecessary.

**Would a mechanical back-fill be sound? For one value, yes; for the rest, no.** Against the 112
labelled episodes available as ground truth (v9.3.1's 91 + v9.3's own 21): a majority-class rule
scores 44.6%. `intent_class` scores 81.2% and its power is entirely one-sided —
`author_interpretation` → `post_hoc_explanation` in **41 of 41** cases, `author_stated_intent` →
post_hoc in 1 of 71. Both readers found the same regularity independently. But within
`author_stated_intent` the field splits 50 design_motivation / 20 prior_knowledge_applied and no
column predicts it; `decision_type` scores 65.2% and `basis` 47.3%, below the quote-level reading.
Applied to the 98, that rule assigns 24 confidently and leaves **74 needing the quote read**.

**Recommendation (the lead's call):** a one-pass re-adjudication of the 98 stored quotes — no
re-extraction, no paper access — settles ~68; ~22 need a paper lookup; ~8 need a contract tie-break
rule. Writing the modal label into the remaining 30 would reach schema completeness with a third of
the field carrying no information, which must not be reported as recovered.

**Also noted: two of the five vocabulary values are dead.** Across all 112 labelled episodes in both
arms, `background_only` and `unclear` are used **0 times**, while the readers wanted
`background_only` for 2 of the 98 (review-paper framing with `n_pairs: 0`). The axis is operating as
a three-value vocabulary.

### Limitations

- The 30-pair sample is drawn from the **zero-outcome** rows only. It cannot speak to the 521
  outcome-bearing exclusive pairs; those rest on the three read fans (~172 pairs, 3 papers) plus
  arm-wide structure. The ~10%-defensible figure is a three-paper read, not a sampled rate.
- The 87% / 9-of-9 filter precision is measured on 30 labelled rows. It is a usable triage signal,
  not a validated classifier.
- `intent_class → hypothesis_role` is measured on records where the **same extractor set both fields
  in the same session**. The 41/41 separation may be extractor self-consistency rather than a
  property of the papers; it should not be treated as a validated imputation rule.
- Packet loss is a live confound and is under-reported. doc_127523's Figure 2 carries five compounds'
  EC50s while `page_evidence` reports `n_figure_pages_that_could_hide_values: 0` — a false negative
  in exactly the case its own note warns about; doc_129036 reports `n_lost: 0` with 7 such pages.
  Readers recovered 5 of the 30 from page renders. The extractors evidently had that path; whether
  it is guaranteed is not established here, and without it those rows would silently mis-bin as
  "paper has no data".
- Reader-assigned classes for the 30 and roles for the 98 are single-adjudicator judgements; no
  second rater, so no agreement rate.
- One record defect found incidentally and not pursued: doc_129036__ep3's pair 164→165 attaches a
  change_quote describing an edit that does not hold between those two compounds (165 is an
  unrelated hydrazide; the authors' sentence is likely a typo for 175).

**Artifacts.** `experiments/covalentformer/v9_3_1/analyse_zero_outcome_pairs.py` (new; reproduces
every headline count and the seeded 30-sample), `experiments/covalentformer/v9_3_1/
compare_arm_pair_quality.py` (new; field profile, fan-out, outcome density),
`experiments/covalentformer/v9_3_1/dump_packet_text.py` (new; read-only packet→text helper).
No extraction output was modified.

---

## 2026-12-21 — Downstream production pipeline built and dry-run on the confirmation cohort

**Motivation.** Production extraction (3,000 papers, external) is dispatched. The downstream side
had to be ready before the first batch returns, and two defects found by the audit panels had no
mechanical detector.

**Artifacts.** `v9_3_1/ingest.py`, `batch_monitor.py`, `export_tables.py`, `unit_consistency.py`,
`REASONING_CLASSIFICATION_PROPOSAL.md`. Dry-run: the 90-paper confirmation cohort, end to end.

### Corrections to previously reported numbers

**1. The constructed-quote separator was NOT lossless.** Reported earlier as perfectly separable on
`pair_evidence == 'table_row'`, based on PANEL1's 135 audited records. Measured across all 2,959
rows it holds for only **89.2%**: 290 genuine prose quotes cite a table, and 30 `table_row` rows
hold a bare cell value (`5a D-Phe`) that is neither quote nor description. Replaced with a direct
verbatim test against paper text + tables: **1,853 verbatim (62.6%), 1,104 constructed (37.3%)**,
2 short cell values. The earlier 1,091/36.9% figure was close by coincidence, not by method.
*Lesson: a rule validated on an over-sampled audit subset is not validated on the corpus.*

**2. Eligible quantitative outcomes: 5,173 and 6,150 answer different questions.** The earlier
figure ANDed in a pair-level gate without saying so. Now two explicit columns:
`outcome_eligible_quantitative` (the measurement is sound) = **6,150**;
`outcome_usable_quantitative` (and the pair is usable) = **5,080**. The 93-row difference from the
old 5,173 is the new unit-contradiction block. A pair-level gate alone discards **314 clean
measurements** sitting on 147 pairs that mix clean and suspect outcomes.

### New: outcome-note vs unit self-contradiction detector

doc_117214 shipped a 1000-fold unit error (`mM` where Tables 1-3 print `IC50 (uM)`) **with its own
`outcome_note` saying the printed unit was uM**. Nothing compared a record's prose to its own
fields. `unit_consistency.py` does, needs no PDF or render, and finds **77 rows over 9 papers**
with **2/2 recall on the known-wrong papers** (doc_117214, doc_126113).

Three iterations, each a negative result worth keeping:
- v1 **missed doc_117214, the case it was built for**: the note names *both* units and the rule
  accepted any overlap. Fixed by extracting the unit adjacent to the assertion phrase.
- v1 produced ~40 false positives treating a bare `u` (micro sign with the `M` lost to a damaged
  text layer) as a different unit from `uM`.
- v2 flagged doc_122885's 23 rows, where the field is `%` inhibition and the note names `1 mM` as
  the *test concentration*: different quantities, both correct.

Residual: 1 known false positive (doc_49806). Treat the 77 as triage, not 9 confirmed errors. The
check reports a record disagreeing **with itself** — strictly weaker than "the unit is wrong", and
far more reliable, since `mM` and `uM` are both valid and no vocabulary separates them.

### Pipeline (dry-run results, 90-paper cohort)

2,959 pairs / 90 papers / 489 episodes / 1,031 reasoning rows / 7,468 outcome rows.
Dedup by structure found **59 in-batch duplicates**. 0 parse failures. Views: structural 2,770,
quantitative 2,067, design-reasoning 767. Join integrity: 0 dangling keys, 0 duplicate primary
keys, 0 pairs without an outcome row. Roles: 210 extractor-provided, 821 inferred (flagged).

Five linked tables (papers / episodes / pairs / reasoning / outcomes) replace the flat export.
This is not tidiness: the flat form put `mM || %` in one `units` cell, which is **how the 1000-fold
error reached a consumer**. Original submissions are copied verbatim and are the record of record.

`batch_monitor.py` compares each batch to the confirmation baseline on six metrics and **reports
without interrupting**; stop conditions are reported, never enforced, because an automated halt on
metrics this noisy would fire on normal variation. On the dry run it surfaced **33 fields empty in
every row**, including `outcome_reported_sd_*` — this extractor population wrote `sem_*` instead,
confirming the schema-drift finding.

### Open: reasoning classification at scale

Projected **34,367 reasoning rows over 98,633 pairs** at 3,000 papers (11.5 reasoning rows/paper).
The audit panels covered 270 records = **0.8%** of that. `series_context_only` (144) +
`no_reasoning_recorded` (42) were **77% of all Tier-1 losses**, so this is the largest unresolved
quality question.

Proposal written, **NOT launched**: 650-row gold set read twice -> candidate bake-off against two
nulls (majority class, and the content-free length oracle that already beat a real arm on this
corpus) -> apply with abstention. ~1,600 classification readings. **Per-reading time is not
measured and is deliberately not estimated.** Recommendation: run stage 1 only, then stop — if two
readers cannot agree on `series_level` vs `pair_specific`, no classifier can, and the plan dies
cheaply.

## 2026-12-24 — Evaluation suite v2: seven independent-reviewer regressions closed

**Motivation.** An external reviewer wrote seven regression tests against
`src/covalentformer_eval/` (delivered as `test_covalentformer_v2_cli.py`, copied verbatim to
`tests/covalentformer_eval/test_v2_cli_independent.py`). All seven FAILED. Each encodes a
scientific requirement, not a coding preference; the tests are the instrument, the requirement is
the finding.

**Method.** Fix the requirement, not the symptom. Reviewer assertions untouched. Full suite run
before and after; 61 additional regression tests added that pin the *mechanism* rather than the
reviewer's numbers.

**Measured result.** Suite 578 passed / 7 reviewer tests failing -> **707 passed, 0 failed**
(639 pre-existing, including 61 in two `test_lm_*` files added to the tree the same day by other
work; 7 reviewer; 61 new). The suite no longer needs `PYTHONPATH=src` or a particular working
directory.

**The seven defects, as corrected.**

1. *The scoring population was the prediction file, not the schedule.* A method that emitted
   nothing for a query vanished from its own denominator: 1 of 1 instead of 2 of 2, so 50% printed
   as 100%. The population is now built from the scheduled query x method x condition x seed
   cells (`cli._build_schedule`), with the legacy `scheduled` totals TRANSLATED explicitly. A
   scheduled cell that returned nothing is scored as a real zero and stays in every denominator;
   a task a method cannot express is declared `unsupported` with a reason and held out. The two
   absences are now distinct statuses in T0 and distinct columns (`n_missing`, `n_unsupported`)
   in T2. A method that answers a cell it declared unsupported is an error.
2. *Intervention arms were pooled into primary results.* T1/T2 aggregated by method alone and took
   mode/split from whichever row came first, so a `condition_id="swap"` arm's zeros entered the
   headline figure. Aggregation is now by method x checkpoint x mode x split x condition x seed,
   with `result_class` marking every intervention row. Seeds are pooled only on explicit request
   (`seed_aggregation: "pooled"`).
3. *Reference isolation was optional, so accidental merging was silent.* The CLI now isolates by
   publication BY DEFAULT and `build_reference_sets(..., merge_papers=False)` RAISES
   `ReferenceMergeError` on a cross-paper group instead of producing a wider denominator;
   `ReferenceSets.assert_isolated()` is the gate every scoring consumer runs. Deliberate
   paper-level aggregation remains available via `merge_papers=True` / `merge_reference_papers`.
   A query whose `paper_id` does not match its pair rows is now an error, not an empty reference
   set rendering as "unavailable".
4. *Mixed-checkpoint streams were accepted.* `attempt_uid` includes the checkpoint, so the
   duplicate-attempt assertion passes precisely BECAUSE a stream is mixed. Added
   `assert_single_checkpoint`, raising `MixedCheckpointError(PredictionContractError, ValueError)`.
   The checkpoint now travels onto every result row.
5. *T1 was a second, unreconciled measurement.* Uniqueness and novelty printed `--` while T0 held
   real per-query values, and the parent-distance column was hardcoded `None`. T1 is now the mean
   of the T0 rows in its group, parent-distance statistics are computed per query by
   `parent_distance_summary` and propagated, and training novelty is wired through
   `manifest["training_keys"]`.
6. *The manifest could supply T3-T5 results.* `case_scores`, `programmes` and `mol1` now carry
   EVIDENCE (candidate lists, dated programme cards, split declarations) and every reported figure
   is recomputed by `redirection_score` / `score_step` / `run_cascade`. A manifest that supplies a
   derived field is REFUSED (`ManifestEvidenceError`) rather than ignored — see the decision note
   below.
7. *Only four of the five tables ever ran.* The dry run now exercises T0-T5 end to end: T4 from a
   mock programme card with dated successors (prospective and retrospective arms scored against
   separate reference sets), T5 from Mol1 candidates through the real C1-C4 cascade with C3/C4
   UNSCORED for want of poses.

**Decision: refuse, not ignore (requirement 6).** Both options stop the manifest overriding the
evidence. Ignoring leaves the wrong number sitting in the manifest where the next reader takes it
for the result that was reported, and leaves no trace that the pipeline was handed something it
refused. The error names the offending field, so the manifest gets fixed instead of quietly
disagreeing with the report built from it.

**Incidental defect found and fixed.** `io/predictions.reconcile` had a botched edit that folded
the `out_of_range` entry inside a `dict.get()` default: `n_queries_touched` was the length of a
one-item fallback dict, and the out-of-range attempt count — the entire point of the in-range
split, which exists so `attempt_index=99` cannot cancel a genuinely missing slot — never reached
the report at all.

**Dry-run output change (declared, not quietly regenerated).** `dry_run/` reproduces
byte-identically across repeated runs. Against the frozen v2 artifact: two tables added (T4, T5);
columns added (T0 `checkpoint`/`seed`/`uniqueness`; T1 and T2 `checkpoint`/`condition`/`seed`/
`result_class`, plus T1 `n_queries` and T2 `n_missing`/`n_unsupported`); and previously-`--`
cells now carry computed values (T1 uniqueness 0.0 / 0.700 / 1.000; median parent distance 0.587
and 0.506). **No previously-reported number changed value** — every hit, recall, validity,
yield, diversity and MaxTan cell is identical, and the T3 row recomputed from evidence matches the
old manifest-supplied row exactly, which is the evidence that the old manifest was not wrong, only
underived.

**Limitation, stated plainly.** `build_reference_sets()` called with NO merge policy still pools
and records rather than raising, because `test_reference_isolation.py::
test_without_paper_key_the_collision_is_explicit_not_silent` pins that legacy behaviour. Isolation
is the default for every consumer and an accidental merge cannot be SCORED, but the bare library
default remains permissive. Flipping it means deleting that test — a call for the owner, not for
this correction.

**Artifacts.** `src/covalentformer_eval/{cli.py,io/predictions.py,references/build.py,
report/tables.py}`; `experiments/covalentformer/v9_3_1/eval_dry_run.py`; `dry_run/`;
`tests/covalentformer_eval/{conftest.py,test_v2_cli_independent.py,test_v2_corrections.py}`.

---

## 2026-12-24 — The FGFR4 held-out exclusion was a one-document filter; the programme spans 4 papers

**Motivation.** The rule-baseline transform vocabulary must not be mined from the held-out FGFR4
pilot. `build_dev_vocabulary.py` enforced that by dropping `paper_id == 'doc_124539'`. A document id
excludes a DOCUMENT; what must be held out is a PROGRAMME.

**Hypothesis.** A programme leaks past a document filter through three doors: other papers on the
same target, shared compounds in the pair graph, and scaffold-identical re-drawn analogues.

**Method.** `src/covalentformer_eval/baselines/exclusions.py` — a reusable exclusion computing the
programme's connected component over the pair graph (molecules as nodes, pairs as edges), seeded
from the held-out document, from papers whose outcome `endpoint` text names the target, and from
named compound ids; with one non-transitive Murcko-scaffold expansion step. 15 tests in
`tests/test_baseline_exclusions.py` against synthetic tables carrying a planted sister paper, a
planted shared compound and a planted re-drawn analogue.

**Results (authoritative v9.3 tables, 91,073 pairs).**

| | document filter | connected-component exclusion |
|---|---|---|
| papers | 1 | **4** |
| pairs | 29 | **108** |
| molecules | — | 99 |

The three additional papers are `doc_124682` (16 pairs), `doc_127217` (45) and `doc_128958` (18),
each naming FGFR4 in its own outcome endpoint text (32, 26 and 25 outcome rows respectively).
**The single-document filter left 79 FGFR4 pairs across 3 sister papers available for mining.**

**Interpretation — any vocabulary built with the document filter alone is compromised** and must be
rebuilt. The vocabularies built today use the component exclusion
(`after_component_exclusion` = 79,396 of 79,502 `use_structural` pairs; 106 of the 108, as 2 are not
`use_structural`).

**Negative results, both verified rather than assumed.**

- **The pair graph contributes nothing here.** Closure settled in 1 round: no FGFR4 molecule appears
  in any other paper's pair.
- **Scaffold expansion contributes nothing here.** Checked exhaustively against all 73,401
  non-cohort distinct molecules: **zero** share a Murcko scaffold with any of the 99 cohort
  molecules (99/99 cohort molecules do have a scaffold; 56 distinct). An earlier spot-check
  suggesting 46 shared scaffolds was an artifact of sampling from the whole table, cohort rows
  included — corrected here. The machinery is load-bearing in principle
  (`test_a_redrawn_analogue_sharing_the_scaffold_is_caught`, with a disabling control) and finds
  nothing on this corpus.

So the entire gain is the target-name paper expansion, 1 → 4 papers.

**Limitation.** `CHEMBL5189310` (compound 7) **is not resolvable from the corpus** — no pair records
that id — so it contributes no seed molecule and the exclusion rests on the paper-level seeds. This
is recorded in the exclusion's own `reasons` output rather than passing silently as "nothing to
exclude".

**Judgement deliberately not made for the caller.** A paper that merely contributes one excluded
pair is reported as `papers_touched` but not excluded, and scaffold expansion is not transitive by
default. Either made automatic would propagate programme membership through a single shared
analogue or a common hinge binder; both variants are implemented and measured.

**Required follow-up, recorded not implemented.** Once the train/validation/test split freezes, the
vocabulary must be rebuilt from TRAINING DATA ONLY; this exclusion then becomes a redundant safety
net rather than the mechanism. Until then every buildable vocabulary carries
`provenance.is_frozen == False` and no scored rule-baseline number may be published
(`exclusions.REBUILD_ON_SPLIT_FREEZE`).

**Artifacts.** `src/covalentformer_eval/baselines/exclusions.py`;
`tests/test_baseline_exclusions.py`; `experiments/covalentformer/v9_3_1/build_reduced_vocabulary.py`;
`data/baselines/vocab_dev_reduced.report.json`.

### 2026-12-24 (same day, addendum) — Full development vocabulary built; the reduced measurement was a sound lower bound

**Method.** `build_reduced_vocabulary.py --n-pairs 0 --n-jobs 13` over all 79,396 eligible pairs
(91,073 total → 79,502 `use_structural` → 79,396 after the FGFR4 connected-component exclusion).

**Result.** 9,268 transforms from 2,744 papers, fingerprint `1cdbfe4bed5aca67`, **54.3 min wall on
13 CPU workers** (0.041 s/pair wall, 0.53 s CPU/pair) — matching the corrected estimate exactly.
Mining rejections over 79,396 pairs: 32,859 not-one-region (41.4%), 17,426 addition-at-matched-atom
(21.9%), 8,345 fragment-too-large (10.5%), 3,600 MCS timeout (4.5%), 1,552 identity (2.0%); 15,614
pairs (19.7%) yielded a transform.

**Rule-baseline yield re-measured on the same 48 parents:**

| | reduced (1,011) | full (9,268) |
|---|---|---|
| ok `random_edit` / `frequent_edit` | 0.852 / 0.873 | **0.872 / 0.878** |
| `inconsistent_no_match` | 123 | 132 |
| parents with 0 applicable | 4 / 48 | **2 / 48** |
| median applicable / site combos | 33 / 72 | 177 / 388 |

**Interpretation.** The reduced vocabulary behaved as the claimed lower bound: 9× the transforms
raises the ok rate and **halves the genuine-coverage term**, with the
implementation-fault verdict unchanged. See
`src/covalentformer_eval/baselines/RULE_BASELINE_YIELD_FINDINGS.md` for the four-defect ladder.

**Two labelling corrections, recorded rather than silently fixed.**

1. `vocab_dev_full.json`'s provenance partition reads `REDUCED_dev_allpairs_seed20261224_...` — the
   builder hard-coded the `REDUCED_` prefix. **It is a COMPLETE build**; `allpairs` is the
   authoritative part. The script now emits `FULL_` when `--n-pairs 0`. The existing artifact was
   NOT rebuilt to relabel it: recomputing a provenance fingerprint to correct a cosmetic label
   weakens the thing the fingerprint exists to prove.
2. `run_rule_baseline_yield.py`'s docstring asserted that parents are "never from the pilot
   programme or any reserved component" while applying **no filter at all**. Checked: **0 of the 48
   selected parents are in the FGFR4 component**, so every measurement reported today is
   unaffected — but the property held because the component is 99 molecules out of 73,500, which is
   a sampling accident, not a guarantee. The exclusion is now enforced in `pick_parents`.

**Still provisional.** `is_frozen` is False for both vocabularies; no rule-baseline number may be
published until the rebuild from the frozen training partition.

**Artifacts.** `data/baselines/vocab_dev_full.json` (+ `.report.json`),
`data/baselines/RULE_YIELD_full.json`.

---

## 2026-12-24 — Evaluation suite v4: eight independent-reviewer findings closed; figure-borne SAR is recoverable downstream without touching the frozen contract

**Motivation.** A second independent reviewer ran evaluation v3 against the full production
dataset. All 719 existing tests, all 16 previous acceptance tests and the byte-for-byte dry run
reproduced; eight NEW independent tests failed. Instruction: address them without weakening their
scientific requirements. One item from the same turn bears directly on extraction and is recorded
here for that reason.

**Method.** Each finding was written as a RED test first and confirmed to fail for the reviewer's
stated reason before any source changed (`tests/covalentformer_eval/test_v4_review.py`, 29 tests).

**Results, in the two that matter for the dataset record:**

1. **T4 conflated future publication with experimental improvement.** v3 scored two arms --
   published-before and published-after the step cutoff -- and rendered the published-after arm
   under the column heading `improved`. That asserts an experimental result from a date. A
   medicinal-chemistry programme publishes the compounds that failed as readily as the ones that
   worked, so recovering a later compound is not evidence of anticipating an advance. T4 now
   reports five counts independently: `known` and `future` (chronology), `improved` and
   `unsuccessful` (comparable experimental evidence -- same endpoint, same assay context, same
   units, both values present -- against a criterion carrying its `prespecified_on` date), and
   `unknown`. Unknown stays unknown and is never redistributed into either outcome arm. A
   reference asserting its own `successful`/`improvement` is now refused: it made the criterion
   decorative. See `src/covalentformer_eval/programs/historical.py::classify_outcome`.

2. **Figure-borne data recorded as prose is now recoverable DOWNSTREAM, with the contract
   untouched.** `PAIR_SOURCE = {'prose','table'}` has no `figure` value, so extractors reading a
   potency off a plot recorded `pair_source='prose'` and named the figure in the free-text
   reference. Measured on the authoritative v9.3 reference (`pairs.parquet`, 91,073 pairs):

   | population | count |
   |---|---|
   | evidence reference names a figure and NO table, `pair_source='prose'` | **178** |
   | same, but `pair_source='table'` (mislabelled the other way) | 48 |
   | cites a figure ALONGSIDE a table, recorded as prose | **323** |
   | most affected papers | `doc_122509` 36, `doc_72217` 31, `doc_114062` 20 |

   `doc_122509` and `doc_72217` are entire SAR series read off figures. The reference text lives
   in `table_ref` on 90,807 of the pairs that have one and in `figure_scope` on only 193, with
   `figure_scope` null on 90,880 rows -- so a derivation reading `figure_scope` alone would have
   found almost nothing. The shape was established from the contract and the authoritative tables
   before deviation from it was measured.

   `src/covalentformer_eval/adapters/evidence_origin.py` derives
   `evidence_origin ∈ {prose, table, figure, figure_and_table, unknown}` with
   `evidence_origin_basis` (the exact citation the call rests on) and
   `evidence_origin_differs_from_pair_source`. **THE FROZEN EXTRACTION CONTRACT IS NOT CHANGED**:
   no `figure` value is added to `PAIR_SOURCE`, no submission is mutated, nothing is written back,
   and `annotate_evidence_origin` raises if `pair_source` ever differs from its input. `Scheme`
   and `Chart` are deliberately not treated as tables -- a scheme is a synthetic route and a chart
   a structure panel, and calling either a table would assert a tabulated measurement that may not
   exist.

**Limitations.** The derivation is a reading of the submitted reference TEXT, not a
re-extraction. It establishes that a pair's evidence reference names a figure; it does not
establish that the value is right, that the figure was read correctly, or that an extractor who
recorded no reference had no figure. The 48 figure-only rows labelled `pair_source='table'` are
mislabelled in the opposite direction and are surfaced by the same flag, not corrected.

**Also closed in the same pass, in the evaluation layer only** (no dataset consequence): reference
isolation extended to episode and applicable target context with accidental merges raised rather
than pooled; intervention budgets validated (a 200-percentage-point redirection score was
arithmetically possible); pocket effects and the falsification verdict computed from matched arm
predictions instead of read from the manifest; attempt reconciliation per scheduled
query/method/condition/seed cell, so a surplus in one cell no longer cancels a deficit in another;
T4 metric labels state the K they were computed at; and the Mol1 CLI path now passes `mol3d`,
`sg_pos` and `bond_declared` into the cascade -- C3/C4 were PERMANENTLY unscored through that path,
so the `--` was a plumbing artifact that no real pose evidence could have changed.

**Artifacts.** `/Users/shaharharel/Downloads/CovalentFormer_evaluation_review_v4.zip`
(sha256 `66a1dc4b083f4ff74752008ecbb162e221e4a3d0e7f462f54f37e617c7e78616`), verified from a clean
extraction: 742 passed / 10 skipped inside the package, the independent reviewer's seven
untouched and passing, dry run byte-identical across two runs and against the committed baseline.
v2 and v3 ZIPs unmodified.

**Standing constraint unchanged.** The C3/C4 geometry thresholds remain provisional and
specificity still requires negative/decoy controls; positive reference structures establish
sensitivity only. Wiring poses through made the columns measurable, not validated. And no external
extraction is authorized until the 100-paper internal pilot is completed, reviewed and approved.

## 2026-12-24 — W3 CF-v93-Shared300: the controlled GPT-vs-Claude comparison, and the within-engine ceiling that decides what can be merged

**Motivation.** The consolidation campaign (`data/v93_d5k/CAMPAIGN_MANDATE.json`) needs a
decision on how to combine the external GPT cohort (CF-v93-GPT-3K, 91,073 pairs / 2,991 papers)
with this campaign's Claude cohort (CF-v93-Claude-2K). The 300 publications both engines read are
the only place that decision can rest on a controlled experiment.

**Method.** Read-only over both cohorts; no submission or label modified. Every derived predicate
computed by one code path for both engines
(`experiments/covalentformer/v9_3_1/shared300/`). Definitions are PROVISIONAL-W1 and tagged as
such — W1's unified rules had not landed — but are symmetric, which is the property that matters.
Strata separated throughout: the draw oversampled 75 GPT double-read papers (π=0.394737) against
225 from the remaining pool (π=0.082721), a 4.77× enrichment, never pooled unweighted;
Horvitz-Thompson estimates reported beside every publication-level number.

**Input identity — the gate, and it passes.** All 300/300 shared papers have byte-identical
packets across 11 hashed fields (`paper_text` raw and NFKC, `tables`, `tables_original`,
`tables_rebuilt_only`, `page_evidence`, `table_selection`, `repair`, `compound_labels`,
`compound_labels_mined`, `compound_labels_mined_detail`, `ambiguous_labels`) plus `doi`,
`source_pdf` and the three counters. `page_evidence` summaries identical on all 300. The two
answer keys (GPT 3,000 docs, Claude 2,296) overlap on exactly the shared 300 and agree on all
**10,625** label→SMILES mappings with **0** disagreements and **0** one-sided labels, so the
structural ground truth is identical too; replaying the key for the GPT arm reproduces its own
ingested structures 8,494/8,494. **A yield difference on these papers is not an input difference.**

**Result 1 — the trade is directional.** Paired bootstrap, 10,000 resamples of whole PAPERS
(pairs within a publication are not independent). GPT yields more pairs per publication
(29.36 vs 27.34, diff −2.01, CI [−3.75, −0.24]); the advantage does not survive into structurally
eligible (CI [−3.44, +0.09]) or quantitative pairs (CI [−3.11, +0.41]). Claude yields more of
every reasoning component: unique hypotheses +0.91 [+0.74, +1.08], pair–hypothesis associations
+3.51 [+2.06, +4.93], unique strategies +1.22 [+1.02, +1.44], mechanism-bearing pairs
+1.92 [+1.51, +2.35], quantitative+objective+hypothesis+strategy +3.62 [+2.44, +4.83]. All 12
metrics carry the same sign of difference in BOTH strata; HT weighting shifts no conclusion.

**Result 2 — the GPT duplicate readings ARE reachable, and that gives a ceiling.** The mandate
recorded this as open. `V93Reference.primary_only()` filters by `reading_uid`, but the parquet
tables underneath are unfiltered: `pairs.parquet` holds 87,133 primary AND 3,940 duplicate-reading
rows over 149 duplicate readings. Reading the tables directly exposes both readings as competing
assignments. Further, all 75/75 papers of the oversampled stratum carry both GPT readings, so
GPT–GPT and GPT–Claude are measurable ON THE SAME PUBLICATIONS. Recomputed GPT–GPT pair Jaccard
0.705 against `duplicates.parquet`'s shipped label-keyed 0.682 — the recomputation is sound.

**THE DECISIVE FRAME.** The within-engine Jaccard is a reproducibility ceiling; cross-engine
agreement is read against it, not against 1.0.

| component | GPT–GPT | GPT–Claude | Claude–Claude | cross/within |
|---|---|---|---|---|
| objective | 0.825 | 0.835 | 0.798 | 1.01 |
| hypothesis | 0.513 | 0.517 | 0.677 | 1.01 |
| quantitative | 0.978 | 0.961 | 0.951 | 0.98 |
| pocket_residue | 0.580 | 0.502 | 0.486 | 0.87 |
| pocket_interaction | 0.568 | 0.408 | 0.554 | 0.72 |
| strategy | 0.196 | 0.111 | 0.515 | 0.57 |
| pocket_spatial | 0.810 | 0.386 | 0.667 | 0.48 |
| author_stated | 0.583 | 0.064 | 0.387 | **0.11** |
| mechanism | 0.600 | 0.012 | 0.151 | **0.02** |

Objective, hypothesis and quantitative content are as reproducible ACROSS engines as WITHIN one:
for those the engines are interchangeable readers and the cohorts merge coherently.
`author_stated` and `mechanism` collapse against their own ceilings — **engine-defined, not
paper-defined**, now demonstrated against a within-engine bound rather than inferred from a rate
gap. This is independent support for the standing quarantine. `strategy` is a separate finding:
GPT's SELF-agreement is 0.196, so the field is noise within GPT (Claude 0.515), and its low
cross-engine number is mostly GPT's unreliability.

**Result 3 — measurements agree; endpoint VOCABULARY does not. This is the merge blocker.**
On 5,763 canonically matched directed pairs (paper, canonical parent, canonical product), only
651 can be compared on (endpoint, units) — 4,838 (84.0%) mismatch on the LABEL. Where comparable,
agreement is 99.4% with **one** genuine value disagreement. Ignoring the endpoint label, **98.8%
of shared pairs carry an identical (value_before, value_after) tuple**. The engines transcribe the
same numbers and name the endpoint differently. Endpoint text must be normalised centrally over
both cohorts before any measurement-level join, which currently drops ~84% of its candidates.

**Result 4 — structural matching confirms the label-keyed pair match rather than correcting it.**
The earlier `author_stated_shared300.json` warned that matching on (before_label, after_label) is
"a floor on agreement, not a measure of disagreement". Canonical RDKit identity gives 5,763 shared
pairs against label matching's 5,737 — +0.5%. The caveat was sound; the effect is negligible.

**Result 5 — the mechanism gap, split three ways.** VOLUME: 30/8,807 (0.34%) GPT vs 605/8,203
(7.38%) Claude on identical packets, consistent with 192/91,073 vs 5,097/65,467 corpus-wide.
GROUNDING pulls the OTHER way: present in some faithful reading 100% vs 96.0%, but byte-exact
3.3% vs 46.3%. APPLICABILITY, screened for a stated physical cause and NEGATIVE-CONTROLLED against
the identical screen on `change_quote` from pairs with no mechanism: GPT 93.3% vs an 11.0% floor
(+82.3 pp), Claude 58.5% vs 16.9% (+41.6 pp). On the very pairs that carry a mechanism, their own
`change_quote` screens 0.0% / 18.2%, so it is the mechanism field carrying the content, not the
prose. **This screen passes its control, unlike the retired `author_stated` verdict-sentence
screen, which is NOT rebuilt here.** A 19-row hand read calibrates it: ~7/12 Claude-only
annotations state a genuine physical cause, 2/12 are pure SAR/ADME trends. Net: Claude's 20×
volume buys ~12.6× more genuinely mechanistic annotation (354 vs 28) at a precision cost
(93%→59%). It is BOTH recovering real mechanism and reading the field more broadly.

**NEGATIVE RESULT — the render hypothesis for unlocatable quotes FAILS its first direct test.**
`QUOTE_VERBATIM_NOTE.json` left "correlate ABSENT against packet damage" as the untested benign
explanation. It was untestable as written: `check_quote_verbatim.packet_damage` reads
`page_evidence['n_lost']` while the packet stores the counters under `page_evidence['summary']`,
so it returned `None` for every paper. Read at the right level, absence is INDEPENDENT of
announced packet damage — GPT 30.2% in damaged vs 29.2% in clean packets; Claude 13.5% vs 15.0%,
i.e. slightly LOWER where damage was announced. The existing mechanism audit's render split points
the same way (Claude ABSENT 158 without render directives vs 77 with). The residual (GPT 25.5%,
Claude 8.4% of quoted spans) remains **unattributed**; it is still NOT a fabrication rate — the
decoy-packet control gives 0.0% false-present for both cohorts — but the leading benign
explanation should no longer be repeated as though established. Strongest candidate for W4.

**METHOD FAILURE RECORDED, because it is the same failure as before.** A first-principles quote
matcher written for this workstream scored **72.2%** of GPT `change_quote`s absent — against a
validated residual of ~21%. Causes: it searched only `paper_text` and not the shipped `tables`,
and handled neither ellipses nor line-break hyphenation. That is the exact failure
`QUOTE_VERBATIM_NOTE.json` already documents ("the first run reported 70.6% absent; the real
figure is 21%, and every step down was my error"). The naive numbers were discarded,
`check_quote_verbatim.classify` reused unchanged, and the export was rewritten so the naive
figures could not reach W6's review package. A second defect, caught by a sanitizer added for the
purpose: a loop variable `A` shadowed analysis A's result dict and replaced the entire analysis
with a set of value tuples — it serialised silently and would have shipped as a missing section.

**Recommendation.** Combine, with both cohorts' shared-paper extractions kept as separate linked
records and fields partitioned by the ceiling test: merge objective / hypothesis / quantitative /
pairs freely; normalise endpoint vocabulary first; keep `author_stated` and `mechanism` out of
default supervision and treat the two cohorts' `mechanism` as different fields with the same name
(engine-tagged, never pooled); retain the original GPT primary reading for shared publications and
do NOT select the richer extraction per paper — the richer engine is systematically Claude on
reasoning and GPT on pair count, so a retrospective per-paper choice would be a selection artefact
aligned with the measured quantity; prefer the Claude `strategy` field on reliability grounds
(0.515 vs GPT's 0.196 self-agreement), the one field where the evidence supports preferring a
cohort and it rests on a within-engine measurement, not a volume comparison; do not use GPT quote
spans as positional supervision (0.46% byte-exact).

**Limitations.** W1's definitions had not landed, so absolute counts are provisional (the paired
comparisons are robust to a shared rule change). Claude–Claude is on 56 papers DISJOINT from the
shared 300 (56 of 75 scheduled internal duplicates delivered, all fresh-pool) — a second ceiling,
not a matched third arm. Mechanism's GPT–GPT ceiling rests on 3 both-cells. 227 of Claude's 605
mechanism quotes match neither applicability vocabulary and are unclassified, so 58.5% is a FLOOR
on its precision. `comparison_quote` (2 non-null in 91,073 GPT pairs) cannot support an
"unsupported comparisons" metric, and neither engine ever records a claim text without a quote,
so quote PRESENCE does not discriminate — both are reported as not-measurable rather than as
zeros. 11 GPT and 3 Claude shared papers yielded zero pairs; separating valid zero yield from
extraction failure is W1's.

**Artifacts.** `data/v93_d5k/SHARED300_CONTROLLED_COMPARISON.md` plus
`shared300_{packet_identity,metric_table,quote_grounding,analyses_ab,reproducibility,mechanism_applicability,mechanism_sample}.json`,
`shared300_per_paper_{gpt,claude}.json`, and W6-ready CSVs
`shared300_{metric_table,analysis_a,analysis_b_cells,reproducibility}.csv`.
Scripts: `experiments/covalentformer/v9_3_1/shared300/`.

**Standing constraint unchanged.** No external extraction is authorized until the 100-paper
internal pilot is completed, reviewed and approved.

## 2026-12-24 — A100-B released: two v9.3 cofold pipeline defects found, and the "size wall" refuted

Context: A100-B was released from the v9.3 cofold campaign for baseline work. Reconciliation of
both machines produced two findings that change how the remaining campaign should be read.

### Finding 1 (defect) — the MSA cache is written but never read

`v93_driver5.sh` caches one MSA per protein sequence under `~/v93_msa/<seqhash>.csv` and strips an
`msa:` reference whose cached file is missing. **No yaml on either machine contains an `msa:` line
at all** — measured as `grep -rl "[[:space:]]msa:" --include="*.yaml"` over
`~/v93_cofold/cofold`: 0 of 2,852 on A and 0 of 2,693 on B. The driver's own per-chunk log line has
read `0 jobs carry a cached-MSA reference` for every v5 chunk, including the three most recent.

The cache is otherwise sound and usable: `MANIFEST_v5.seqhash` **is** `sha256(sequence)[:16]`,
verified on `CHEMBL3409999__CHEMBL1163125` (computed `3c818ee2c080f534` = manifest value, with a
22 MB cache file present). 288 of B's 337 cache files match a manifest seqhash, and **438 of the
778 remaining jobs (56.3%) had a cached MSA on disk that was not used**. The waste is pure wall-
clock: these are the long proteins where MSA construction dominates. `MANIFEST_v5.msa_cached` is 1
for 3,160 rows, i.e. the manifest records a planned state the yaml generator never implemented.
The defect is upstream in yaml generation, NOT a bad cache copy. 4.4 G of cache (729 files) is now
backed up locally. Time saved by a fix is UNMEASURED: no v5 chunk has ever run with a cache hit.

### Finding 2 (correction) — the 1,187-residue "wall" is an artifact of queue order

D14 reported 1,188-1,400 aa building at 62.9% and 1,401-2,000 at **0 of 97**, read as a hard size
limit, and the 97 were slated for quarantine as infeasible. **None of the 18 chunks holding those
97 jobs has ever been attempted** — zero `(attempt N)` lines in either progress log, and no
`.tries` file. "0 of 97" measures zero attempts, not 97 failures.

Restricting the build rate to chunks that were actually attempted:

| band | in attempted chunks | built | rate |
|---|---|---|---|
| ≤1187 | 3,356 | 3,338 | **99.5%** |
| 1188-1400 | 203 | 198 | **97.5%** |
| 1401-2000 | 0 | — | never attempted |

The apparent 62.9%/65.6% at 1,188-1,400 is 98 jobs sitting in never-attempted chunks, not failures.
Chunks are ordered by increasing protein length, so the long jobs are simply last in line. There is
**no demonstrated size wall above 1,187 aa**; 97.5% vs 99.5% is not a wall. Above 1,400 aa is
UNTESTED, not impossible. Supporting evidence: OOM does occur (188 `ran out of memory, skipping
batch` events across both boltz logs) but all 18 permanent failures are ≤1,104 aa, so observed
failures are not length-driven. Longest built 1,362 aa; longest queued 1,647 aa — both confirmed.

The 149 oversized jobs were quarantined as directed (reversible, nothing deleted), but the
quarantine is **not** evidence-based. Recommendation: attempt ~5 jobs in the 1,401-1,650 band
(~25 min of A100 time) before treating them as lost coverage.

### Also corrected
- "4 chunks failed on each machine" is **13 individual jobs on A and 5 on B** (18 total), all
  ≤1,104 aa.
- The `.done`-on-empty-directory trap cannot fire in driver v5: `[ "$total" -eq 0 ] && continue`
  precedes the `todo == 0` path, so an emptied or absent chunk dir is skipped, never marked done.
  Audited all 222 markers across both machines: 0 false positives (the one orphan, A's
  `chunk_201`, logged `COMPLETE: 26 structures + 0 permanent failures` and has no manifest rows).
- Two mislabelled complexes quarantined (W2 D12): `CHEMBL16326__CHEMBL3457` (doc_16524, rat KMO
  O88867 used for HIV-1 integrase) and `CHEMBL240597__CHEMBL5409` (doc_21066, GPBAR1/TGR5 Q8TDU6
  used for FXR). The corrected `CHEMBL240597__CHEMBL2047` already exists and is correct;
  `CHEMBL16326__CHEMBL3471` was queued. Only the two PARENTS are named in the surviving record —
  the product partners of those 4 pairs are not identifiable without the pair table.

### Artifacts
`data/v93_cofold_out/` (4,795 complexes, 6,285 cif, all parse under gemmi 0.7.4; MSA caches,
input yamls, manifests and provenance), `MANIFEST_new_approved_20261224.tsv` on A.

---

## 2026-12-25 — W1/W6: CF-v93-Claude-2K ingested through the GPT-3K pipeline; 61,900 vs 58,996 resolved

**Motivation.** The final-dataset consolidation (`data/v93_d5k/CAMPAIGN_MANDATE.json`) required
the Claude cohort to be ingested through the SAME downstream pipeline as the 3k, with identical
eligibility, structural resolution, numeric parsing and deduplication, so that Workstream 3's
controlled comparison measures the engines and not the plumbing.

**Method.** `experiments/covalentformer/v93_d5k/` — `build_claude_answer_key.py`,
`checker_sweep_claude.py`, `ingest_claude2k.py`, `reconcile_and_yield.py`,
`build_review_package.py`. The driver is a staging shim only; eligibility is decided by the
unmodified production modules (ingest.py → build_tables.py → merge_production.py), and the
Claude submissions were presented to them through symlinks. No original submission was copied,
rewritten or touched, and nothing was written inside any `answers/` directory.

### Result 1 — the 61,900 vs 58,996 reconciliation (RESOLVED, exactly)

| number | what it is | verdict |
|---|---|---|
| **61,900** | `use_quantitative` on the 2,898 primary passing GPT readings | **CORRECT** under the unified definition |
| 58,996 | 61,900 − 2,904, the rows removed by the retracted `duplicate_status=='first'` filter | superseded; quote only as a retraction |
| 60,237 | 61,900 − 1,663, identity-level dedup | opt-in evaluation filter, reported separately |

Reproduced from the shipped package alone. 61,900 appears independently in
`MERGE_MANIFEST.json` ("views") and `PRODUCTION_STATS.json` ("quantitatively_usable"). The
retracted filter discarded 1,591 genuinely unique pair identities (INCIDENTS.jsonl, 2026-12-23).

### Result 2 — manifest reconciliation: the schedule is 2,375, not 2,372

`ASSIGNMENT_CLAUDE.json` declares its own totals: readings 2,375, distinct_papers 2,300,
internal_duplicates 75, 475 sessions × 5. Measured: 2,373 packets staged, 2,298 distinct, 75
staged exactly twice, 0 staged 3+.

    2,375 scheduled − 2 never staged = 2,373 staged − 1 safeguard-excluded = 2,372 deliverable
    delivered 2,372 / 2,372 deliverable (complete, 2026-12-25)

Never staged: `doc_21573` (claude_259), `doc_131260` (claude_405). Safeguard-excluded:
`doc_83154` (claude_000). All three are FRESH papers; the shared 300 and the 75 internal
duplicates are intact. **Correction to MANIFEST_RECONCILIATION.json's first pass**, which
treated 2,372 as the schedule and therefore read 2,373 staged packets as "one spare": there is
no spare, and claude_259/claude_405 are genuine shortfalls. 2,372 is correct as a *deliverable*
denominator but is reached by two independent subtractions that must not be collapsed.
Stratum: fresh 2,000 → 1,998 staged → 1,997 deliverable; shared 300 → 300 → 300 (independently
confirmed: exactly 300 Claude papers occur in the GPT-3K answer key); duplicates 75 → 75.
`SAFEGUARD_BLOCKED.json` records TWO incidents; the second (`doc_109557`) was recovered by a
resumption worker and passed, so it is **not** an exclusion.

### Result 3 — structural resolution is provably identical across engines

The Claude cohort was staged without an answer key, and the GPT-3K key covers only the 300
shared papers. Rebuilt from ChEMBL 36 with the same SQL as `v9/build_v9_tasks.py` (doc_id +
compound_key → canonical_smiles). Verified by rebuilding the 300 shared papers and diffing
against the GPT key: **300 identical / 0 different**. 2,298 papers, 84,047 labels, 83,903 with a
structure (99.83%).

### Result 4 — zero-yield is separated from extraction failure, and both yield denominators

| | CF-v93-Claude-2K | CF-v93-GPT-3K |
|---|---|---|
| readings | 2,372 (2,359 passed / 13 exhausted) | 3,140 (3,041 / 99) |
| primary passing readings | 2,285 | 2,898 |
| papers containing a design episode | 2,273 | 2,889 |
| zero-yield: no design episode | 12 | 9 |
| zero-yield: episodes but no pair | 43 | 107 |
| pairs / ALL eligible publications | **27.912** | **28.847** |
| pairs / publications WITH an episode | **28.060** | **28.937** |
| use_structural / quantitative / design_reasoning | 61,623 / 54,268 / 24,777 | 79,502 / 61,900 / 19,307 |

Zero-yield papers were DELIVERED and PASSED and recorded no pair; they stay in the all-eligible
denominator and contribute 0. Failures (never staged, safeguard-excluded, or delivered with
checker errors) belong in NEITHER denominator. Anchor verified: `claude_470/doc_21514` is among
the 12 zero-episode papers. The same analysis code reproduces every authoritative GPT value
(79,502 / 61,900 / 19,307 / 83,598 / 2,898 / 15,979), which is the evidence that it is correct
on the Claude cohort.

### Five pipeline defects found by running a second cohort through single-cohort code

All measured before and after; **none can alter the GPT tables**.

1. `ingest.py` had no passthrough for `export_review_package.py`'s existing
   `--max-papers-without-key` budget, so a cohort containing a paper whose ChEMBL
   `compound_structures` rows are absent could not be ingested at all. Both cohorts contain
   exactly 2 (GPT `doc_16085`/`doc_15069`; Claude `doc_12989`/`doc_17814`). Added, default 0.
2. The `' || '` reversibility assertion walked every string at every depth, though the property
   it protects applies only to JOINED fields. Calibrated on 120 records. Measured: GPT 0
   occurrences in any field; Claude 2, both in `paper_note`, an identity-transform scalar that
   is never split. Narrowed to joined fields; scalars reported.
3. Constraints text/quote alignment asserted on any count difference, but a shift needs two
   populated sequences. One row reached it (`doc_21564`), whose episode wrote `constraints` as
   bare strings rather than `{text, quote}` objects. Shape measured first: Claude 1,150
   list-of-dict / 1 list-of-string / 21 single-dict; GPT 697 / 0 / 0.
4. **`hypothesis_role_backfill.py` crashed with `bad role None`** — a latent defect present in
   the 3k path that never fired. The per-episode cache stored `role_inferred=None` when the
   first row carried an extractor role, so a later row of the same episode without one produced
   `eff=None`. GPT: 0 of 658 episodes disagree internally. Claude: 265 of 5,046 disagree, 7
   mixing set with blank. Fixed to infer when needed; provenance is now per ROW and a row never
   inherits a sibling's extractor label (258 episodes show it is not constant within an episode).
5. **Silent, total eligibility loss from a staging-layout mismatch.** `build_tables.py` keys its
   checker-status join on the submission's immediate parent directory, while the exporter globs
   `workspaces/*/out/`. Under one root the parent is literally `out`: status loaded for 2,373
   readings and **0 joined**, every reading became `checker_status='unknown'`, and because
   `merge_production.py` requires `checker_status=='passed'`, **use_structural / use_quantitative
   / use_design_reasoning all came out as 0**. Two staging roots now mirror the 3k's own
   arrangement. This is the most dangerous of the five: it produced a complete, internally
   consistent, entirely wrong eligibility view with no error.

### A correction to my own method, recorded because it is the repeated error

The first checker sweep used `v9_3_1/check_my_submission.py` and parsed pass/fail from line
prefixes, reporting **1,748 of 2,372 readings as failing**. Both halves were wrong: all 475
workspaces ship a byte-identical checker (md5 `62a41d5810900daebff56f1fb8cefc63`) that differs
from the dev copy by 950 lines, so the dev copy measures a contract the extractors were never
given; and the verdict is a line the checker prints (`N error(s), M warning(s).`) while its
finding lines begin `WARN`, not `WARNING`. Re-run with the shipped checker and the contract's
own verdict line: **2,359 passed / 13 failed / 1 excluded**, reproducing
`FULL_CHECKER_SWEEP.json` on all 1,673 readings it covered, with one row (`claude_327/doc_105411`,
16 errors) since fixed by its extractor. Establish the instrument and the output format before
measuring deviation from them.

### Artifacts

`data/v93_claude2k_ingest/` (staged symlinks, per-batch ingest, `tables_csv/`, `reference/` =
7 merged tables), `data/v93_claude_cohort/ANSWER_KEY_BUILD.json`, `CHECKER_SWEEP_FULL.json`,
`timing_and_status.csv`, `data/v93_d5k/W1_RECONCILIATION_AND_YIELD.json`,
`data/v93_d5k/W6_PACKAGE_v1.json`.
Review package: `~/Downloads/CovalentFormer_D5K_review_v1.zip`, 89,327,925 bytes, 103 files,
sha256 `6c078bcf54c11bdd4529c5429af40e505ed995ab1ca5d7b1f5acbd1fb0c7207f`. Verified from a clean
extraction: every headline statistic recomputes from the shipped parquet, the
61,900/58,996/60,237 waterfall reproduces from the shipped GPT table alone, 0 of 102 files
disagree with the manifest on size, and no answer key, PDF, image or weight is present.

### 2026-12-24 (same day, correction) — the >1,400 aa wall is disproven outright; quarantine reversed

The entry above quarantined 149 jobs >1,400 aa "as directed, but not evidence-based". A second,
stronger test settles it: **the wall does not exist.**

Mapping every target in the global union of complex keys (35,870 keys / 1,841 targets) to a
sequence length via ChEMBL 36, then counting BUILT complexes by band:

| target length | complexes built |
|---|---|
| ≤400 | 11,447 |
| 401-700 | 15,755 |
| 701-1000 | 4,707 |
| 1001-1187 | 2,715 |
| 1188-1400 | 1,000 |
| **1401-2000** | **246** |

**246 complexes above 1,400 aa are already built.** Ground-truthed by counting polymer residues in
the structures themselves rather than trusting ChEMBL lengths:

- `CHEMBL2426479__CHEMBL2424509` — chain A **1,972 residues**, 1,360,751 bytes, parses
- `CHEMBL4225904__CHEMBL2176777` and `CHEMBL4228040__CHEMBL2176777` — **1,801 residues** each
- `CHEMBL5183990__CHEMBL5358` — **1,649 residues**

The longest queued job in the campaign is **1,647 aa — shorter than four structures already built.**
"Longest built 1,362 aa" (D14) was MANIFEST-SCOPED and is wrong as a statement about the pipeline.

So both legs of the wall fail: the 1,401-2,000 band's "0 of 97" came from **zero attempts**, and the
band is demonstrably buildable elsewhere. All 149 oversized jobs were RESTORED to A's live queue.
The downside is bounded by the driver itself: `MAXTRY=2` records a permanent failure after two
attempts, so "repeatedly attempting" cannot occur — the stated reason for quarantining.

Coverage that would have been lost had the quarantine stood: 97 parents, 15 targets, **469
quantitative examples, 146 objectives, 70 hypotheses**, 15 pocket-reasoning rows, 99 paper
mentions; plus 242 of 1,581 `pairs_unlocked` (15.3%) from the approved expansion.

**Reconciliation note:** the global union of *complex-shaped* keys is **35,870**, matching W2's
35,860 within 10. An earlier figure of 46,838 in this work counted every `*_model_0.cif` basename,
including ~10,968 non-complex names from other campaigns; the 494 dedup used that wider superset,
so it is a stricter test, not a wrong one.

Still NOT queued, by design: **562 unlaunched non-manifest jobs** (A `chunk_600-605` + B
`chunk_700-705`, created 2026-12-23 21:30, 0 structures built) in
`~/v93_cofold/holding_ambiguous_20261224/` on A, plus B's originals in
`~/v93_cofold/transferred_to_A_20261224/`. These are the "additional ambiguous complexes" the
standing instruction forbids launching. **They are held, not lost — do not re-queue them as
recovered work.** Also not queued: 25 approved rows whose ligand SMILES is a mixture/salt.

### 2026-12-24 — backup ops: two silent failure modes on SPOT machines

Both cost nothing to fix and would have cost the campaign everything.

1. **A SPOT preempt changes the external IP, and a hard-coded IP makes the sync copy nothing while
   still looking alive.** `scripts/ops/sync_v93_cofold.sh` held `34.122.110.203`; A rebooted and
   came back as `136.80.27.37`. The loop ran every 20 min for **~17 hours** logging
   `ssh: connect to host … Operation timed out` and `A cif=2982` unchanged every pass — a frozen
   number reported as a successful pass. Resolve the instance by name at run time
   (`gcloud compute instances describe … --format='get(networkInterfaces[0].accessConfigs[0].natIP)'`),
   and treat an unchanged count across passes as an alarm, not as "nothing new".
2. **`--exclude='msa'` silently dropped every MSA.** 4.4 G / 729 cache files were never backed up
   at all. Combined with Finding 1 above (the cache is never read), the campaign both failed to
   use and failed to preserve its alignments.

Acceptance test now passing, with its command:
`find data/v93_cofold_out -name '*_model_0.cif'` + gemmi 0.7.4 parse of every file →
**6,285/6,285 files parse, 4,795/4,795 distinct complexes recoverable, 0 failures**, and every
structure has its confidence JSON. B: 2,369 remote complexes, 2,369 covered locally, 0 missing.
Compare key sets with `LC_ALL=C sort` on BOTH sides — Linux/macOS collation differ, which produced
a spurious 16-key discrepancy at equal counts during this work.

### 2026-12-25 addendum — v1 package revised: reading provenance and the six W3 corrections

**Identifier contract gap (for the external run).** `check_my_submission.py` gates on `episodes`
only; its failure message names `paper` but nothing reads it, so **11 submissions with no
top-level `paper` passed with 0 errors**. Ingestion was unaffected because `build_tables.py`
derives paper_id from the filename, never from `sub['paper']` — all 11 ingested, none dropped.
Resolved against `ASSIGNMENT_CLAUDE.json` (not the filename alone) and cross-checked against the
packet: **0 identifier disagreements, 0 papers absent from the manifest**. So this is a
missing-key finding, not a drift finding. The 11: claude_355/doc_117948, claude_355/doc_99599,
claude_395/doc_30216, claude_395/doc_49221, claude_395/doc_82297, claude_457/doc_12736,
claude_463/doc_14955, claude_463/doc_66674, claude_466/doc_21617, claude_466/doc_49852,
claude_466/doc_74125. No submission edited; `identifier_in_file` preserves the original verbatim.
One line in the checker closes the gap.

**Metadata provenance gaps: 118**, not 120 or 123 — 2,254 sidecars against 2,372 submissions
(`ls data/v93_claude_cohort/workspaces/*/answers/*.meta.json | wc -l`, 2026-12-25). The earlier
figures were taken before extraction finished. Not re-extracted; carried per reading as
`provenance_gap_no_meta_sidecar`.

**Delivered ≠ checker-passing, measured not assumed:** delivered 2,372 · passing 2,359 ·
failing 13 · unparseable 0 · excluded 1.

**Honest zeros reconciled across two populations: 13 delivered, 12 primary-passing.** The 13th is
`claude_369/doc_47477`, delivered with a paper_note but not on a primary passing reading, so it
falls outside the yield denominator. Both numbers are correct on their own population; the
distinction is why the two yield denominators differ.

**Duplicate readings, as their own line:** GPT 2,991 primary + 149 duplicate (pairs 87,133 /
3,940); Claude 2,297 primary + 75 duplicate, with all 75 internal-duplicate papers delivering
BOTH readings. A coordinator estimate of "56 delivered" was superseded by the measurement.

**Six shared-300 corrections recorded** in `data/v93_d5k/W3_CORRECTIONS_READ_FIRST.md`, each
naming its superseded value: (1) "67.8% F1" is not an F1 → 0.687 [0.633, 0.743] matched-75 /
0.713 all-300; (2) every section-6 ceiling is conditional on shared pairs AND presence-only, so
"merge freely" for objective and hypothesis is UNPROVEN on the cited evidence while pairs and
quantitative stand; (3) 98.8% identical tuples means the engines read the same cells, not that
measurements are comparable — only 12.5% carry comparable context and neither schema holds an
assay id, target or conditions; measurement agreement is 647/651 = 99.386%, not "99.4% of 925";
(4) mechanism precision ~92% on 12 quotes/11 papers vs ~58% on 305 quotes/127 papers, Claude's
58.5% a floor [58.5, 96.0]; (5) Claude unlocatable change_quote is 1,434, not 3,919, plus the
ELIDED class (GPT 364 / Claude 565) as its own category; (6) comparison_quote (2 of 91,073) and
quote-absence are NOT MEASURABLE and must not ship as zero rates.

**Endpoint-vocabulary normalisation deliberately NOT built in v1.** 4,838 of 5,763 shared pairs
are value-incomparable on (endpoint, units) strings, decomposing 4,128 units-match / 616 neither
/ 59 / 35, with 26 order-of-magnitude unit conflicts. The constraint requires assay identity,
target, conditions, units and censoring; **three of the five are absent from both schemas**, so a
map built now could satisfy at most two. Deferred to v2 beside W2's target attribution, which is
the only route to the missing three. Recorded as a decision, not an omission.

**Artifacts.** `experiments/covalentformer/v93_d5k/reading_provenance.py`,
`data/v93_claude2k_ingest/reading_provenance.csv`, `data/v93_d5k/W1_READING_PROVENANCE.json`,
`data/v93_d5k/W3_CORRECTIONS_READ_FIRST.md`. Package v1 revised:
`~/Downloads/CovalentFormer_D5K_review_v1.zip`, 89,409,279 bytes, 108 files, sha256
`339e467f6caa4fcd89ab7ee14a404ee2ea6c366e497db526c5ac416a101b52bb`. Verified from a clean
extraction: Claude `readings` is 2,372 x 35 with provenance joined one-to-one
(identifier_normalised 11, provenance_gap_no_meta_sidecar 118, honest_zero_candidate 13,
cross-check DISAGREE 0), 0 of 107 files disagree with the manifest on size, and no answer key,
PDF, image or weight is present.

### 2026-12-25 addendum 2 — W2 follow-up artifacts folded into v1; the three eligibility flags must not be collapsed

**The Claude snapshot equals the final ingest.** d5k-w2b computed its Claude arm against a
hash-recorded copy taken while `data/v93_claude2k_ingest/reference/` was being rewritten, and
asked whether to re-run. Re-verified at build time: papers `677ca389…`, pairs `1821c1ec…`,
outcomes `6d4d406c…` — all three byte-identical to `claude_snapshot/SNAPSHOT.json`. No re-run
needed. The churn it observed was real and was this pipeline mid-repair: the 23:41 state
(pairs.csv 87.8 MB, use_quantitative 54,707) was `export_tables.py` output, the 23:47 state
(96.2 MB, 54,268) is `merge_production.py`, and between the two reads the staging-layout fix
landed that had been driving every eligibility view to 0. Snapshotting with hashes caught a
genuine moving target.

**THE THREE QUANTITATIVE ELIGIBILITY FLAGS GENUINELY DISAGREE — measured here, over the 164,302
outcomes of `quantitative_eligibility_outcomes.parquet`:**

    absolute_both_sides_eligible  146,920      relative_eligible  157,015
    directional_eligible          152,196
    all three eligible            138,985      none of the three    5,278
    DISAGREE on at least one       20,039  (12.2%)
    relative OK but absolute NOT   11,801   <- an absolute-only boolean DROPS these
    absolute OK but relative NOT    1,706   <- a relative-only boolean SHIPS these wrongly
    directional OK but absolute NOT 11,668

So no single `quantitative_eligible` boolean can be derived: whichever family it is built from it
either discards ~11.8k outcomes whose RATIO is sound while only the absolute scale is broken, or
admits ~1.7k whose ratio is unsound. W2 confirmed the mechanism on the verified subset (196
outcomes with a shared unit-scaling error, ratio safe / absolute broken; 35 with a proven
one-sided one, ratio broken and direction wrong in 13 of 35); the 12.2% above is the full
disagreement footprint, an order of magnitude larger than the verified subset. Absolute
eligibility is decided PER SIDE and rolled up, because a unit error can affect one side only.
Written into FILTER_DEFINITIONS.md beside the flags, so a consumer meets the reason at the point
of temptation.

**Row units, stated verbatim in the package** because the 164,302-vs-157,468 confusion came from
misreading them: `target_attribution.parquet` is ONE ROW PER OUTCOME, **GPT-only** (164,302
outcome_uid, 0 duplicated, 61,900 pairs) and a one-to-many target association creates no extra
rows; `measurement_validation.parquet` (GPT) and `measurement_validation_claude.parquet` (Claude,
261,556 rows) are both ONE ROW PER PARSED MEASUREMENT SIDE. `91,073 + 66,395 = 157,468` against
164,302 compares two cohorts' PAIR rows to one cohort's OUTCOME rows; the 6,834 difference is not
a quantity that exists.

**Package v1 rebuilt** with the 16 Workstream 2 files (was 9), the three-flag documentation and
the row-unit statements: `~/Downloads/CovalentFormer_D5K_review_v1.zip`, 89,435,179 bytes, 113
files, sha256 `c7c77b06ea0451ca4b817b283ccffa592d0745b85b5896a493c5559566b5e32f`. Verified from a
clean extraction: all five W2 parquet row counts exact (164,302 / 321,722 / 261,556 / 321,722 /
164,302), 0 of 112 files disagree with the manifest on size.

---

## 2026-12-25 — The FGFR4 exclusion is INSUFFICIENT for the combined corpus: 99 → 258 molecules

**Motivation.** The held-out FGFR4 exclusion closure was measured on the GPT-side production
reference alone (see 2026-12-24, "The FGFR4 held-out exclusion was a one-document filter"):
4 papers, 99 molecules, 56 scaffolds, 108 of 91,073 pairs, fixpoint in one round. The Claude arm
(CF-v93-Claude-2K, ingested 2026-12-25) adds 66,395 pair_changes over its own papers. A molecule
of the held-out programme reached through a Claude-arm pair leaks exactly as much as one reached
through a GPT-arm pair, so the closure had to be re-run over both arms together.

**Hypothesis.** The Claude arm would add few or no new publications, because both arms were drawn
from overlapping literature. **This was wrong.**

**Method.** `experiments/covalentformer/v9_3_1/combined_fgfr4_closure.py`. Three closures — the
production reference alone, the Claude snapshot alone, and the two concatenated — each grown to
fixpoint by `exclusions.build_exclusion` from the same `FGFR4_PILOT` seed definition (documents,
target names, compound ids). The Claude tables are owned by the d5k-ingest workstream and were
still being written, so the script reads the pinned snapshot at `data/v93_d5k/claude_snapshot`,
**verifies the recorded sha256 of all three tables before reading a row, and hard-stops on
mismatch**. All three verified; snapshot taken 2026-12-24T21:52:27Z.

**Results — measured.**

| corpus | pairs | papers | papers excl. | molecules excl. | scaffolds | pairs excl. |
|---|---|---|---|---|---|---|
| production reference | 91,073 | 2,878 | 4 | 99 | 56 | 108 (0.119%) |
| Claude snapshot | 66,395 | 2,242 | 6 | 160 | 59 | 159 (0.239%) |
| **combined** | **157,468** | — | **8** | **258** | **105** | **283 (0.180%)** |

Widening against the production-only list: **+4 papers** (`doc_103918`, `doc_119039`,
`doc_123759`, `doc_124893`) and **+159 molecules**, a 2.6× increase in the molecule list.

**Interpretation.** The new molecules are the held-out chemotype itself, not incidental graph
neighbours — acrylamide warheads on 2-anilinopyrimidines bearing a 2,6-dichloro-3,5-dimethoxybenzyl
ether, i.e. the fisogatinib/BLU-554 covalent FGFR4 series. Examples:
`C=CC(=O)Nc1c(C)cccc1Nc1ncc(OCc2c(Cl)c(OC)cc(OC)c2Cl)cn1`,
`C=CC(=O)Nc1cc(C(F)(F)F)cc(Cl)c1Nc1ncc(OCc2c(Cl)c(OC)cc(OC)c2Cl)cn1`.

**Decision.** Any training split, rule vocabulary, retrieval index or few-shot example set built
over the **combined** corpus must use the combined exclusion list (8 papers / 258 molecules), not
the production-only list. An exclusion applied to training but not to a retrieval index or an
example set leaks just as effectively. The shipped vocabularies were built against the production
reference alone and are therefore **not retrospectively contaminated**, but they become wrong the
moment the combined corpus is used.

**Limitations.** Scoped to the pinned snapshot; d5k-ingest owns those tables and was still writing
them, so this must be re-run against the final tables before any freeze. `scaffold_transitive` was
left at its default (off), so these are the non-transitive closures.

**Artifacts.** `data/baselines/FGFR4_CLOSURE_COMBINED.json` (all three closures, the widening
delta, the full new-paper list, snapshot hashes, git rev); script as above.

---

## 2026-12-25 — Mol2Mol was not reproducible: a model load evaluated after its seed call

**Motivation.** Asked whether the baseline adapters generate once per query or once per K (a
prefix-discipline question). Answered — Mol2Mol generates once per query, the LM adapters derive
each attempt's seed from `(query_id, condition, seed, attempt_index)` with no `k` term and so are
prefix-stable by construction — but the probe written to answer it revealed something worse.

**Finding, measured on real weights.** Two consecutive `Mol2MolAdapter.run` calls with an
**identical seed and identical k returned different molecules**: `DETERMINISTIC: False`.

**Root cause**, isolated by running the two orderings side by side rather than inferred.
`run()` called `torch.manual_seed(seed)` and *then* evaluated `model=self.load()` inside the
sampler's argument list. `load()` consumes RNG on its first, uncached call and is cached
afterwards, so the first run sampled from a post-load RNG state and every later run from a
pre-load one. Load-then-seed is deterministic; seed-then-load is not. Both directions confirmed
against the real prior.

**Fix.** The load is bound to a local before the seed call. Real prior now reads
`DETERMINISTIC: True`. Guarded by `TestMol2MolIsReproducible`: an AST check that the load precedes
`manual_seed` and is not nested in the sampler's argument list, a behavioural test over a stub
that reproduces the mechanism, and a **negative control** asserting two different seeds still
differ (without which seeding once at import would satisfy the first test while making every
replicate identical — understating variance rather than being unreproducible).
**Mutation-tested**: reintroducing the original line fails exactly those two tests.

**Scope.** An AST audit of the sibling adapters found Mol2Mol was the **only** one affected;
IncrementalCLM, PROBE, Delete and Diffleop do no global RNG seeding in `run()`, and the LM adapters
pass an explicitly derived per-attempt seed to the backend.

**Consequence, and a retraction.** The 2026-12-24 mol2mol end-to-end run — reported as this
benchmark's first end-to-end scored result — is **retracted on two independent grounds**: it
scored through the untracked pre-v5 evaluator, and its generator was unreproducible. Its molecules
came from an RNG state that cannot be re-derived. The run's *plumbing* evidence (schedule, attempt
accounting, reference isolation, writer, reconciliation; `all_accounted_for` true over 48/48 cells)
is evaluator-version-independent and is retained; the **scores are not quoted**. See
`baselines/READINESS.md`, whose `end_to_end` cell for mol2mol carries the retraction in full.

**Also measured.** Even with seeding fixed, Mol2Mol is **not prefix-stable across budgets**:
`prefix(4)` of a k=8 run ≠ a k=4 run, because `batch_size=k` changes the sampling shape. So the
"generate once at the maximum budget and slice" rule is load-bearing for this method rather than
hygienic, and @K values from separate runs at different budgets are not comparable.

## 2026-12-25 — W5: combined dataset readiness; the eligibility regression is real but 251 papers wide, and `use_quantitative` does not imply a parseable number

**Motivation.** The user's external reviewer independently reconstructed the corpus and filed six
items. Workstream 5 owns items 1-5 plus the provisional combined dataset (CF-v93-Combined5K).
Every reviewer figure and every figure relayed by the coordinator was re-derived from the tables
before anything was built on it.

**Method.** `experiments/covalentformer/v93_w5/` — `common.py` (one `flag()` helper and one
`must()` assertion used by every aggregation), `item1_eligibility_regression.py`,
`item2_eligibility_bridge.py`, `item2_crosstab.py`, `item4_claude_attribution.py`,
`item4_combined_coverage.py`, `w5_combined.py`. The Claude attribution imports the GPT arm's
`classify()`, `endpoint_type()` and the four `w2_chembl_core` resolution functions **unmodified**;
no attribution rule is re-implemented. No extraction value, label or eligibility flag was
modified. No modelling split was frozen.

### Result 1 — the eligibility regression is CONFIRMED, and its denominator is 251 publications

`ingest.py:271-273` zeroes `use_quantitative`/`use_design_reasoning` on
`unit_self_contradiction`; `merge_production.py:282-291` recomputes both without that check, so
the zeroing is lost. Measured on the Claude pairs table (66,395 rows, asserted on load):
2,230 rows carry the flag · **1,645** also carry `use_quantitative=1` · all 1,645 are
primary+passed · **791** also carry `use_design_reasoning=1`. All three reviewer figures exact.

**1,645 pair rows are 512 episodes and 251 publications** — 11.0% of the 2,285 primary-passing
Claude papers. Reporting the row count alone repeats the multiplicity error W4 found in the
hypothesis cell. Two further distinctions the reviewer's framing omitted: the detector's
footprint (2,230) is not the regression's blast radius (1,645), the other 585 being already
ineligible; and **361 rows are NaN on the flag** — the detector did not run — which is a third
state and not a zero.

**GPT's mechanism is an ABSENT COLUMN, not null values.** `pairs.parquet` has 54 columns and no
`unit_self_contradiction`, so no population exists over which it is null. GPT therefore has **no
unit-contradiction suppression of any kind** — a coverage gap, not a clean result, and the
asymmetry that matters for a combined dataset.

**These are DETECTOR WARNINGS, not confirmed errors.** On the 4,819 outcome rows of the 1,645
pairs only 250 carry `unit_suspect` and 84 `value_suspect`, so ~95% have no corroboration.
`unit_self_contradiction` has never been adjudicated against source tables. The established claim
is that the pipeline disagrees with itself, NOT that 1,645 extractions are wrong.

**Regression test shipped:** `tests/test_eligibility_suppression_honoured.py`, two independent
tests, both FAILING (the correct state while the defect is live). The behavioural test parses
`merge_production.py`'s own right-hand side out of the AST and evaluates it, so it tracks the real
rule; the static test requires every eligibility-flag assigner to reference every suppression flag
and names exactly one offender. Verified capable of passing under the honoured rule. **Not fixed**
— the one-line fix rewrites 1,645 flags in the authoritative tables and that is a coordinator
decision.

### Result 2 — 8,285 vs 6,469 is definitional, and the two counts are NOT NESTED

W3's predicate, replayed by importing `shared300/common.py:is_quantitative_outcome` unmodified
over the production outcome table, returns **8,285 digit for digit**. Production's six-predicate
bridge closes **exactly** on 6,469.

    8,285 = 6,452 shared + 1,833 W3-only        6,469 = 6,452 shared + 17 production-only

Row universes are identical: production's PRIMARY rows on the shared 300 are **8,807**, equal to
W3's 8,807; the 2,115 duplicate-reading rows are correctly absent. The 11 shared publications with
no production pair row are **zero-yield**, asserted against W3's own `pairs == 0`.
The 1,833 W3-only rows, by excluding predicate (non-exclusive): no clean outcome 1,176 ·
synthetic_relationship 572 · structure_unresolved 146 · null_edit 54 · checker 0.

**NEW DEFECT CLASS — `use_quantitative` does not guarantee a parseable numeric pair.** The 17
production-only pairs, over 9 publications, carry `use_quantitative=1` while no outcome on them
has a number on both sides: `"comparable"/"comparable"`, `"2.1"/"NI"`, `"reference"/"no binding"`,
`"867.0 ± 1.1"/"NA"`, `"4 µM IC50"/"not active"`, and **`"140"/"c)"`, a table footnote marker
captured as a value.** `unit_suspect`/`value_suspect` are 0 on nearly all. So
`outcome_kind == 'numerical_comparison'` is an extractor-assigned CATEGORY, the suspect screen
does not test parseability, and **parseability must be a separate named predicate**. Corpus-wide
rate NOT measured. Published as layer L4 of the layered definition in
`data/v93_d5k/w5/W5_ELIGIBILITY_DEFINITIONS.md`.

**Null handling, standardised:** both engines use true null exclusively — zero empty strings and
zero whitespace-only values in every text field checked. Test with `isna()`, never `== ''`.

### Result 3 — Claude target attribution exists; the cofold queue is GPT-scoped

`data/v93_d5k/target_attribution_claude.parquet`, **134,002 rows x 45 cols, one row per OUTCOME**,
over 54,268 pairs and 2,080 papers. 2,297/2,297 DOIs resolve; 389,674 activities; 3,437 targets.
Six classes sum to the denominator exactly: directly_supported 10,339 (7.72%) ·
multi_target_outcome_specific 20,514 (15.31%) · plausible_unresolved 41,676 (31.10%) ·
unsuitable_endpoint 28,264 (21.09%) · conflicting 111 (0.08%) · **no_chembl_evidence 33,098
(24.70%)**. `endpoint_type` unrecognised 15.1% in BOTH arms.

Carrying W2's correction forward, verified structural coverage (cofolded protein IS this outcome's
protein): **GPT 14,794 = 9.00%, Claude 856 = 0.64%, combined 15,650 = 5.25%** of 298,304 outcome
rows; queue overstatement 3.18x / 5.98x / 3.33x. The GPT column **reproduces all six of W2's
figures exactly** (46,997 / 14,794 / 9.00% / 30,956 / 1,247 / 3.18x), which is the evidence the
Claude column uses the same rule.

**The cofold manifest was built from the GPT cohort**, so a Claude parent enters it only by
coincidence of ligand identity. Claude's 0.64% measures the QUEUE, not the extraction, and it is
why only 63 of Claude's 661 disagreements (9.5%) are counter-screens against GPT's 1,165 of 1,247
(93.4%).

**A screen was discarded and the discard is the finding.** A keyword regex over endpoint/target
names recovered only **479 of the 1,239** counter-screens W2 established on GPT (38.7%
sensitivity) and would have reported ~768 GPT "candidate mis-attributions" against W2's measured
8. Replaced by W2's own criterion (is the cofolded target one of this publication's own ChEMBL
targets?), which calibrates at **94.0%**. Its residual is an **upper bound, not an error count**:
82 on GPT where W2 adjudicated 8. **Claude's 598 is unadjudicated.** A projection from GPT's ratio
would give order 60 and must not be reported as measured.

### Result 4 — item 5's four denominators verified, and the multiplicity is LARGER than W4's

The complete quantitative-reasoning cell: 13,465 pair rows · **1,749 distinct episodes** · **1,722
publication-scoped hypothesis texts** · **3,356 parent structure strings** — four for four exact —
plus a fifth the reviewer did not supply, **1,230 distinct publications**. **Effective
multiplicity 7.70 pair rows per episode**, larger than W4's ~4-5x in the hypothesis cell (1,611 ->
379). 13,465 overstates independent examples by ~7.7x on the episode axis and ~10.9x on the
publication axis.

**Distinct-entity counts do not sum across arms even when publications are disjoint:** the arms'
parent-SMILES counts sum to 3,365 but the union is **3,356** — 9 parent structures recur across
engines on FRESH publications.

**Objective-relevant availability, separated from presence of a quantitative outcome.** Over
331,716 combined outcomes, recorded ARITHMETIC direction is complete (increase 171,976 / decrease
141,783 / unchanged 17,957, zero blanks) while BIOLOGICAL desirability is not: `desired_direction`
blank on **196,249 (59.2%)** and `objective_met` blank on **274,398 (82.7%)**. For ~6 outcomes in
10 the corpus records which way the number moved and not whether that was an improvement. The two
are never merged.

### Result 5 — the combined dataset, with the no-double-count rule as an assertion

Shared publications are exactly **300** (asserted). The shared 300 are carried by their ORIGINAL
GPT PRIMARY reading; Claude's 8,018 primary-passing pair rows on the same papers are retained as
separate LINKED records and excluded from every headline count; **no per-paper selection of the
richer extraction was performed**, including now that W4's recall result favours Claude. The build
FAILS if the two headline arms share a publication.

**Two publication denominators, both correct:** publications with a primary passing READING =
2,898 + 1,988 = **4,886** (the reviewer's figure, exact); publications contributing >=1 PAIR ROW =
2,782 + 1,936 = **4,718**. Zero-yield A-B: GPT 116 (= W1's 9 + 107, exact), Claude fresh 52. A is
the yield denominator; B is the only correct denominator for a per-pair rate.

17-row availability table x 3 columns and the seven distributions:
`data/v93_d5k/w5/w5_availability_table.csv`, `w5_combined.json`. Five of the reviewer's six row
counts reproduce exactly (139,360 / 133,372 / 109,361 / 36,290 / 13,465). `author_stated` (GPT 967
/ Claude fresh 14,209) and `objective_met_basis` (17,662 / 41,060) are EXCLUDED from default
supervision and RETAINED as their own rows.

Endpoint vocabulary is **19,625 distinct strings over 331,716 outcomes**, most frequent 477 — the
quantitative statement of why endpoint normalisation stays unbuilt (three of the five required
attributes are absent from both schemas).

**Splits NOT frozen.** A split-safety key is emitted and no split assigned: group by `paper_id`
across both engines and all reading roles, **4,833 groups**, 300 of them shared, so a shared
publication and every duplicate reading of it cannot cross a split.

### Two more instances of the project's dominant failure mode, both caught by assertions

1. **`author_stated` returned 0 for both engines** because it was read off
   `episodes.hypothesis_role`, where that value does not exist (roles are post_hoc_explanation /
   design_motivation / prior_knowledge_applied / unclear / background_only). A broken match
   reading as a clean quarantine result. Correct predicate:
   `outcomes.objective_met_basis == 'author_stated'` (`shared300/extract.py:218`). A positive
   control now runs before the count.
2. **`NA != 'synthetic_relationship'` evaluates to `<NA>`**, falsy in a boolean mask; it silently
   dropped 2,694 rows and made the bridge miss by 2,232. Caught only because the bridge asserts it
   closes on the shipped flag.

With Result 1's float-string trap (`'0.0'/'1.0'` vs a `'1'` comparison) this is the **sixth**
costume of the string/NA-boolean trap. Every W5 aggregation now coerces numerically through one
`flag()` helper that prints raw `value_counts` before filtering and raises on any value outside
{0,1,NA}, asserts on its own denominator, and proves a positive control before reporting a zero.

### What could NOT be established

Whether the 1,645 item-1 rows are actually wrong (needs the cited table's own column header,
which the packet text does not localise — the same blocker as the x1000 class); the corpus-wide
rate of unparseable `use_quantitative` pairs (measured on the shared 300 only); whether Claude's
598 cofold disagreements are mis-attributions (upper bound only, unadjudicated); why
`no_chembl_evidence` is 24.70% for Claude against 11.08% for GPT (measured, not explained — and
not evidence of extraction error by the class's own definition); built vs queued cofold coverage
(unchanged from W2).

### Artifacts

`data/v93_d5k/w5/` — `W5_REPORT.md`, `W5_ELIGIBILITY_DEFINITIONS.md`,
`item1_eligibility_regression.json`, `item2_eligibility_bridge.json`, `item2_crosstab.json`,
`item4_claude_attribution_summary.json`, `item4_combined_cofold_coverage.json`,
`w5_combined.json`, `w5_availability_table.csv`,
`w5_cofold_coverage_by_verified_target.csv` (390 targets),
`w5_cofold_coverage_by_reasoning_stratum.csv`, `claude_chembl_cache.pkl`.
`data/v93_d5k/target_attribution_claude.parquet` (134,002 x 45).
`tests/test_eligibility_suppression_honoured.py`.

---

## 2026-12-25 — Training panels materialised from D5K: all seven reconciliation targets reproduce exactly, and six defects found in the panel builder itself

**Motivation.** Execution order 02 required the real training and development panels, built from
the D5K source tables rather than the W5 summaries (`w5_combined.json` and
`w5_availability_table.csv` are derived aggregates; training on them would train on counts). The
handoff supplied seven target counts to reconcile against.

**Method.** New package `src/covalentformer_model/data/` (`loader`, `panels`, `splits`,
`manifest`, `cli`). Typed validated load of all seven linked tables for both engines, enum
validation, join-cardinality checks before every join, then two nested populations, splits, the
matched core, and a fanout report. 69 tests in `tests/covalentformer_model/test_panels.py`.
Full rebuild is deterministic at seed 20261222 (re-running left every artifact byte-identical
except the ones whose definition changed).

### Result 0 — the seven reconciliation targets reproduce exactly, with zero deltas

| target | measured | delta |
|---|---|---|
| publications (primary + passed) | 4,886 = gpt 2,898 + claude-fresh 1,988 | 0 |
| pair rows | 139,360 = 83,598 + 55,762 | 0 |
| structural | 133,372 | 0 |
| structural with G and H | 42,737 | 0 |
| G/H/S | 15,504 | 0 |
| quantitative G/H/S | 13,465 | 0 |
| episodes behind those | 1,749 | 0 |

No count was forced. **Two of the seven have no published definition**, so
`RECONCILIATION.json` reports every admissible reading rather than quoting only the one that
lands: 42,737 is reproduced by two different definitions and the ungated reading gives 44,191.
A target that several definitions satisfy is weaker evidence than one that only a single
definition satisfies, and the artifact says so rather than hiding it.

Independently verified on this snapshot: null discipline is clean in both engines (zero empty
strings, zero whitespace-only cells); all join match rates are 1.0000 with zero right-key
duplicates; `pair_hypotheses` is exactly one-to-one with `pair_uid` (gpt 26,916/26,916, claude
29,981/29,981) and the linked hypothesis text equals the episode hypothesis text 100% of the
time, so multiple rationales never multiply pair rows.

### Result 1 — the SEVENTH costume of the string/NA-boolean trap: a truthy NaN fused 1,181 publications into one split component

`pandas.Series.map(dict)` returns `np.nan` for a key the dict does not hold, and **`nan` is
truthy in Python**. `covalentformer_eval/splits/groups.py` tests `if par:`, so every pair row
whose SMILES did not resolve to a canonical key passed that test, landed in the same
`by_parent[nan]` bucket, and those publications were built into one clique.

Measured before the fix: **161,573 `shared_parent` edges and 230,866 `parent_product_crossover`
edges, in a largest component of 1,181 publications — 25.03% of the corpus.** Independent count
of the graph's own input: only 1,303 molecular keys are shared by more than one publication, at
most 9 publications per key, so **at most 2,158 cross-paper edges are possible**. The graph was
roughly two orders of magnitude larger than anything its input could justify.

The consequence was not confined to a diagnostic. That fake component contained reserved
publications, so `assign_split` sent the whole of it to test, and the achieved split was
**train 0.677 / validation 0.028 / test 0.295** against the 75/10/15 target. A reader who
trusted the fraction and not the component report would have concluded the splitter was
mis-tuned and adjusted the targets, which would have buried the defect permanently.

After the fix (`_keys()` maps every missing value to `None`; a `must()` rejects any
non-string-non-None key; the maximum possible edge count is computed independently and printed
before the graph is built; a post-build assertion refuses a graph larger than its own molecular
sharing permits): **largest component 50 publications (1.06%), split 0.7501 / 0.0999 / 0.1501,
`deviation_over_5pp` false on all three partitions, and no component broken to get there.**

Cross-partition overlap after the fix: parent 0, product 0, molecule-in-any-role 0 of 121,609,
directed pairs 0 of 130,480, **reversed** directed pairs 0, rendered prompt X+G 0 of 45,384.
Scaffold overlap is deliberately non-zero (346 parent, 553 product) and is not leakage.

This is the **seventh** costume of the trap catalogued in the 2026-12-25 W5 entry, and the first
that is not a string/NA comparison: `nan` defeats both standard guards at once, because it is
truthy (so it survives `if value:`) and unequal to itself (so it fails every equality test,
including against another `nan`).

### Result 2 — PROXY_FILTERED admits pairs that are not matched pairs, and NO evidence column marks them

Found by reading twelve records by hand, not by any predicate. Inspection slot
`gpt_missing_strategy` returned **doc_109660, inside PROXY_FILTERED**:

- X `COc1cc(N2CCCC2)c(OC)cc1/C=C1/NC(=O)NC1=O` — a methoxy-pyrrolidinyl benzylidene hydantoin
- Y `CC(=O)c1cc2c(cc1NC(=O)CCC(=O)O)OCO2` — an acetyl benzodioxole with a succinamic acid chain
- G "Find similar compounds to help understand structure–activity relationships for lead optimization."
- H "Molecules with similar physicochemical properties are assumed to have similar biological activity."
- S absent

The two molecules share no common core; there is no edit that takes the first to the second.
The objective is a similarity-search objective and the hypothesis is the *generic* similar-property
principle — not a claim about this molecule, this target or this edit.

**The finding is not the record, it is that nothing marks it.** `relationship_type` is
`sar_comparison`, `parent_basis` is `stated_series_parent`, `direction_basis` is
`explicit_design_progression`, `intent_class` is `author_stated_intent`, `ambiguous` is False.
Every evidence column the extraction ships is clean. A consumer cannot filter these out with the
fields we publish, however the population is named — so this is a gap in the **extraction
contract**, not in the population's labelling.

Rate measured over PROXY_FILTERED (32,538 pairs, Morgan r=2/2048 Tanimoto between parent and
product, 0 unparseable):

| statistic | value |
|---|---|
| Tanimoto p05 / p25 / median / p75 / mean | 0.300 / 0.521 / 0.659 / 0.760 / 0.632 |
| fraction below Tc 0.40 | **11.64%** (3,789 pairs) |
| fraction below Tc 0.50 | 21.68% |
| fraction sharing a Murcko scaffold | **40.38%** |

**No row was removed on this measurement, deliberately.** A low Tanimoto is not by itself an
error: a scaffold hop is a real design move and this corpus records them, and this project's
established gate for literature SAR pairs is Tanimoto *together with* a potency delta, never
Tanimoto alone. The number is published (`SHARED_CORE.json`, carrying
`provenance: found by hand inspection, not by any predicate in this package`) so that a consumer
who wants a matched-pair gate adds one knowingly rather than inheriting one silently.

### Result 3 — "never ran" was conflating an ABSENT DETECTOR with a detector that did not run

The three-state `unit_self_contradiction` contract (fired / did not fire / never ran, 361 NaN
rows) was accepted by the user and is honoured. Building it, this package made the same mistake
one level up: the GPT arm has **no `unit_self_contradiction` column at all**, and all 83,598 GPT
rows were being labelled `never_ran` alongside the 361 Claude rows where the detector exists and
did not run.

An absent column is a coverage gap; a NaN in a present column is a detector that did not run.
Reporting one number for both makes the gap invisible — the same error as reviewer item 1 at a
smaller scale. Now four-valued, measured:

| state | rows |
|---|---|
| `absent_detector` (GPT, no column) | 83,598 |
| `did_not_fire` (Claude) | 53,492 |
| `fired` (Claude) | 1,909 |
| `never_ran` (Claude, NaN) | 361 |

The accepted three-state contract is preserved *inside the arm that actually has the detector*.
The loader now emits `ABSENT COLUMN (not null values)` as a distinct diagnostic wherever a column
is missing rather than empty.

### Result 4 — M3-R: low fanout and high target repetition are DIFFERENT problems, and a fanout table can only show one

Fanout report over the four tasks (prompt-group level, pinned local ChemDFM tokenizer,
110,103 prompts rendered and checked):

| task | groups | 1 | 2-3 | 4-9 | 10+ | max | plans/prompt | compl./plan | x-partition |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 9,212 | 55.8% | 20.7% | 15.1% | 8.5% | 106 | 1.02 | 3.46 | 0 |
| M2 | 3,200 | 52.1% | 22.0% | 16.0% | 9.8% | 106 | 1.02 | 3.81 | 0 |
| M3-R | 3,200 | **98.6%** | 1.4% | 0.03% | 0 | 5 | 1.02 | 1.00 | 0 |
| M3-M | 3,263 | 52.6% | 21.8% | 16.0% | 9.6% | 106 | 1.00 | 3.81 | 0 |

**M3-R's row looks ideal and is not.** 98.6% single-answer says almost every planner prompt has
one rationale. But its most-repeated targets carry **106, 97, 76, 69 and 64 raw rows each** — one
H+S text is the gold answer for up to 106 different pair rows. Under row-uniform sampling that
rationale is weighted 106x.

These are different failure modes on different axes and no single column can show both: fanout
counts *distinct completions per prompt*, target repetition counts *rows per completion*. A
reviewer reading only the fanout fractions would conclude M3-R is the cleanest of the four tasks.
`most_repeated_targets` is reported per task beside the fanout so the second axis is visible.

Zero prompt groups span multiple publications or multiple engines, and cross-partition group
collisions are 0 for all four tasks. Row-uniform/grouped weight distortion: 3.53x (M1), 3.90x
(M2, M3-R), 3.83x (M3-M). Token p99 prompt+completion: M1 928, M2 1,053, M3-R 523, M3-M 1,008.
Recorded in the artifact: **distinct wording is not proof of a different scientific idea** —
`plan_group` is an exact-text key, so near-duplicate plans stay distinct and inflate the
plans-per-prompt figure.

### Result 5 — two cross-engine asymmetries, both inside the supervision target or the audit

**5a. The epistemic hedge is an engine-identifying token pattern.** Claude writes hedges into the
hypothesis *field* itself — doc_12355's H ends *"The authors state this as a possibility, not an
established mechanism."* GPT states the claim without the hedge. A model trained on both arms
sees two registers in the same field, and the marker correlates with the extraction engine.

This is worse than engine-in-the-prompt, which is stripped by construction (`engine` is in
`FORBIDDEN_IN_PROMPT` and `assert_prompt_clean` renders every prompt and refuses the engine name):
a confound inside the *target* cannot be stripped without rewriting the supervision. Any arm
comparison on mixed-engine data is exposed. Noted against the earlier v7.2 finding that an
explicit hedge instruction failed its gate by deleting substance — here the hedge survived into
the shipped text.

**5b. AUDITED is 12 rows, all GPT and none Claude.** The W4 adjudication sampled GPT-arm
readings, so the Claude arm has no adjudicated rows to contribute. This is an asymmetry in the
*audit*, not in the *corpus*: an engine comparison drawn on AUDITED would measure which arm
humans read. AUDITED is the only view in the package backed by human reading and it cannot
support a cross-engine claim.

Population counts by engine for reference: gpt 83,598 rows / 69,609 BROAD / 17,508
PROXY_FILTERED / 12 AUDITED; claude 55,762 / 47,141 / 15,145 / 0.

### Result 6 — a prompt-text guard the molecular closure cannot provide (and an exclusion that was an accident)

The FGFR4 and ZAP70 closures were recomputed on D5K **before** keys, groups, splits or sampling.
FGFR4_PILOT combined: 8 publications / 258 molecules / 105 scaffolds / 283 pairs (production_only
4/99/56/108, claude_only 6/160/59/159) — reproducing the 2026-12-25 widening entry exactly.
ZAP70_MOL1 combined: 3 / 185 / 16 / 202. **456 rows leave every partition**, 290 by publication
and **166 by closure pair_uid sitting in a publication the closure does not name** — a pair can
be inside the programme's molecular component while its document id is not, and excluding only
the named papers would leave the held-out chemistry in training under another id.

Disposition recorded: removed from *every* partition rather than reserved to test, because this
phase has no final-test or historical-programme access and a test fold would be an access path
rather than a guard. W4 calibration (180 publications) and FRESH_50 (50) are reserved to test at
publication level instead, because what must not be reused there is the *adjudication*, not the
chemistry.

Separately, a textual gap the molecular closure cannot close. `packaging/verify_package.py` greps
every shipped prompt for `FGFR4`, `ZAP70`, `fisogatinib`, `BLU-554`, `BLU554`. Measured
corpus-wide: **20 episode objectives match, 18 on closure papers and 2 on doc_122709, which is
NOT in the closure and correctly so** — it shares no molecule with the programme; its objectives
describe other groups' FGFR4 work ("The reported Blueprint Medicines program sought
isoform-selective FGFR4 inhibitors").

That row was sitting in the **train** partition, kept out of training only because the population
filter happens to mark it `author_interpretation`. The protection was an accident of an unrelated
filter, not a guarantee, and anything training on BROAD would have shipped it and failed the
reviewer's leakage check. A prompt-text predicate now excludes any row whose G/H/S names a
held-out programme, independent of closure membership: **53 pair rows leave BROAD**
(116,796 → 116,750; PROXY_FILTERED 32,676 → 32,653). The matched core, overfit records and dev
queries are byte-identical, so nothing downstream moved.

The checker was **not** relaxed. It is cheap, what it protects is expensive, and 53 rows of
139,360 is not a price worth weakening it for. A test asserts this package's pattern matches
`verify_package.py`'s own `HELD_OUT_PROGRAMS` spelling token by token, so the two cannot drift
into the panel passing a check the reviewer's copy fails.

### Two checks that were correct for something other than their label

The session's recurring shape, recorded because neither would have raised an error.

1. **`most_repeated_targets` was reporting plans under a label saying products.**
   `GroupedSampler.groups` is four levels deep — `(task, prompt_group) → paper → plan →
   completion → [row ids]`. This package read it as three. The crash was at the engine set; the
   counter was silently keyed on `plan_key` instead of `completion_key` and would have shipped a
   plausible table of the wrong thing.
2. **`assert_prompt_clean` fired on real data and both obvious responses were wrong.** 53 of
   32,676 M1 prompts contained the product string — **all 53 inside the given parent SMILES, none
   in the objective text**. The parent is handed to the model by design, so a product string
   contained within it discloses nothing; accepting the failure would have been wrong, and so
   would deleting the check. The non-obvious trap is the natural fix: `body.replace(parent, '')`
   destroys a *genuine* leak whenever the parent is a short string occurring inside its own
   product (parent `CCO`, product `CCOCCO`, objective "Make CCOCCO" → the check passes something
   it must refuse). Containment is now tested on spans, with a fixture pinning that exact failure.

Related, on the disclosure proxy: its sensitivity against the W4 panel labels is near zero
(edit_revealing 0.011, product_revealing 0.000). This was investigated rather than tuned, and the
decisive measurement is that **of the 48 W4 cases labelled `product_revealing`, 0 name the product
in the fields that enter a prompt and 23 name it in `change_quote`**, a field already excluded
from every prompt. The panels rated the extraction *record*; the proxy rates the model *input*.
Low sensitivity is the expected result and is not evidence that prompts leak. Recorded in the
artifact as `THE_PANEL_RATED_A_DIFFERENT_OBJECT`.

### Limitations

- **Splits are PROVISIONAL** (seed 20261222, grouped by publication). Nothing here freezes them.
- **PROXY_FILTERED is not validated.** Every predicate is a mechanical proxy read off the
  extraction's own evidence columns; a quote match is not scientific validation. `unknown` (146
  rows) is preserved as its own status rather than resolved either way.
- **Twelve hand-read records cannot support a rate for anything**, and the slots were chosen to
  over-represent edge cases, so the impression they give of field completeness is not the
  corpus's. Every slot that found a defect found it in a record the pipeline had already
  excluded — except doc_109660, which is why that one became a measurement.
- **Identity agreement between engines cannot verify the mapper**, because both arms use the same
  structure lookup. The 31 proposed corrections remain `applied: false`; 17 are identity or
  structural, and the affected records (10 GPT + 13 Claude pair_uids) are quarantined and logged
  rather than repaired.
- The shared-core measurement uses Tanimoto alone, **without** the potency delta this project's
  own gate pairs it with, so it bounds the problem rather than identifying which pairs are wrong.
- The engine-hedge asymmetry (5a) is observed on inspection records and not quantified
  corpus-wide; no rate is claimed.

### Decisions

1. Programme closures leave **every** partition, not just training — order enforced and asserted.
2. Nothing is removed on the shared-core measurement; it is published for consumers to act on.
3. The leakage checker stays strict; the panel excludes the 53 rows instead.
4. `PROXY_FILTERED`, never `VALIDATED`, as the name of the large view.

### Artifacts

`src/covalentformer_model/data/` — `loader.py`, `panels.py`, `splits.py`, `manifest.py`,
`cli.py`. Entry point `python -m covalentformer_model.data.panels --config CONFIG`
(`bin/covf prepare`), with `--check-only`; `split_seed`, `split_fractions`, `split_group_by`,
`held_out_programs` and `panel_dir` are refused on disagreement rather than honoured quietly.
`tests/covalentformer_model/test_panels.py` (69 tests; the executable test named by
`packaging/GOAL_TO_TEST.tsv` rows R17 and R18).
`data/covf_v93_panels/` — `README.md`, `INSPECTION_NOTES.md` (the twelve records written up),
`RECONCILIATION.json`, `POPULATIONS.json`, `SPLITS.json`, `SPLIT_ASSIGNMENT.json`,
`SHARED_CORE.json`, `FANOUT.json`, `LOAD_DIAGNOSTICS.json`, `QUARANTINE.json`,
`DISCLOSURE_CALIBRATION.json`, `INSPECTION_SAMPLE.json`, `MATCHED_CORE.json`,
`OVERFIT_RECORDS.json`, `DEV_QUERIES.json`, `DEV_REGRESSION_PANEL.json`, `ONETOMANY_PANEL.json`,
`PANEL_MANIFEST.json`, `manifest.csv` (138,904 x 49, hashes only — no text), and the training
inputs `overfit_v1.jsonl` (12), `matched_core_train_v1.jsonl` (4,026), `matched_core_dev_v1.jsonl`
(584), `dev_regression_v1.jsonl` (24). Closures publish `molecules`, `scaffolds` and
`pair_uids_list` in `molkey.mol_key` spelling, not only counts.

### 2026-12-25 (same day, addendum) — Result 4 understated it: M3-R's repetition is the shape of the task, not a tail

Result 4 above quoted M3-R's five most repeated targets (106, 97, 76, 69, 64 raw rows), which
reads as five unlucky outliers in an otherwise clean task. Promoting the measurement from a
sibling key into the fanout table proper — so the axis is visible without opening the JSON —
produced the distribution, and the distribution says something stronger.

| task | completions per prompt = 1 | rows per distinct target p50 / p90 / p99 / max | targets answering ≥10 rows | share of rows on the top 1% of targets |
|---|---|---|---|---|
| M1 | 55.8% | 1 / 1 / 2 / 9 | 0 | 2.5% |
| M2 | 52.1% | 1 / 1 / 2 / 4 | 0 | 2.2% |
| **M3-R** | **98.6%** | **5 / 18 / 42 / 106** | **421 of 1,648** | **7.5%** |
| M3-M | 52.6% | 1 / 1 / 2 / 4 | 0 | 2.5% |

**M3-R's median rationale answers 5 pair rows, against 1 for every other task**, its p90 is 18,
and **421 of its 1,648 distinct rationales each answer ten or more rows**. The other three tasks
have *no* target answering ten rows at all. So this is not a heavy tail on an otherwise
well-spread distribution — the whole distribution is shifted, and under row-uniform sampling the
planner task is trained on a much smaller set of effective targets than its 3,200 prompt groups
suggest.

The inversion is now asserted rather than described: a test requires M3-R to look *cleaner* than
M1 on completions-per-prompt **and** *worse* than M1 on rows-per-target. If those two columns
ever stop disagreeing, one of them is redundant and the test fails rather than passing quietly.

Why this is recorded as a correction to my own entry rather than an improvement: the top-5 list
was accurate and was being read to mean the opposite of what the data supports, which is the same
defect class as the rest of this day's findings — a number that is correct about something other
than what a reader will take it for.

---

## 2026-12-25 — Connectivity eligibility: a short salt list calls ordinary chemistry a defect

**Motivation.** An independent reviewer found that three of the sixteen shipped development
queries (`doc_37284`, `doc_15926`, `doc_120830`) have *exclusively disconnected* reference
products, so every reference fails `accept_generated` and the query cannot be hit by any
generation. Three of sixteen scored queries were impossible.

**Confirmed, with a positive control.** Exactly those three return zero recoverable references;
the other thirteen pass on every reference (81 recoverable). The zero is a measurement, not a
broken join — the dominant failure mode in this pipeline is a broken match reading as a
legitimate empty result, so the complement was checked before the finding was accepted.

### Result 1 — it is six papers, not three (measured)

Replacing only the three named papers pulls in the next candidates in the deterministic rank
order, and **three of those are themselves unscorable**: `doc_104700`, `doc_129183`, `doc_53111`,
each with every reference a TFA or HCl salt. A fix addressing only the reported three would have
**reintroduced the identical defect under new document ids, with the original report looking
satisfied.** Eligibility is now evaluated *before* a candidate is selected, so replacement is the
next paper in the existing seed order rather than a re-draw.

Final panel: **16 of 16 scorable, 99 references, 99 recoverable.** Excluded: 6 papers / 26
references, **every one a salt**, published as a list with per-reference reasons, not a count.

### Result 2 — my own classifier reported 8 correct extractions as likely defects (corrected)

The first version of `classify_disconnection` used RDKit's default `SaltRemover`, which ships
**15 salt definitions and does not include formic acid**. Every `.O=CO` formate solvate was
therefore classified `multiple_substantive_fragments` — i.e. reported as a likely extraction
defect. **All 8 multi-fragment exclusions in the dev pool were formate solvates.** Had that
shipped, it would have commissioned an audit of eight records that are correct extractions of
correctly-reported formate salts.

Corrected by enumerating every minor fragment actually present in the matched core rather than
guessing at a list (evidence over intuition): Cl 190, TFA 26, `[I-]` 24, Br 20, **formic 13**,
tartaric 11, mesylate 10, water 7, oxalic 6, acetic 6, Na+ 4, fumaric 3, and others. **The
genuine defect surface is 4 records, not 22.**

**Limitation accepted:** the vocabulary is only as complete as the corpus it was built from. A
species absent from these 287 disconnected records will be misclassified the same way formate
was. This is why every excluded record now publishes its fragments: the category is only as good
as the list behind it, and **a short list does not fail loudly — it calls ordinary chemistry a
defect.**

### Result 3 — size is not the property that makes something a counterion (measured, 3 routes)

Three implementations reached one finding independently:

| route | the error | direction |
|---|---|---|
| this entry | 15-entry salt list | salts called defects |
| training owner | second-largest fragment ≤ 6 heavy atoms | counterions called defects (retracted) |
| inference owner | largest fragment is "the molecule" | drug called the counterion |

The inference owner's case is the sharpest: in a genuine tartrate salt, **tartaric acid (10 heavy
atoms) is larger than ethoxybenzene (8)**, so any size rule names the drug as the spectator.

**This was live in this pipeline too.** `_minor_fragments` returned "every fragment except the
largest", so (a) tartrate-shaped records reported the drug as the minor fragment — the label
survived only because a fallback happened to rescue it — and (b) `doc_46215`'s two 10-atom
enantiomers made `max()` break the tie **by position**, naming an arbitrary one of the two. The
field had been added expressly to make the label auditable, and a field that names the drug as
the spectator is worse than no field.

Rewritten on identity: fragments are partitioned per fragment by vocabulary lookup into
`counterion_fragments` and `unrecognised_fragments`, and **a record is a salt iff exactly one
fragment is unrecognised.** Size appears nowhere. **The labels did not move** (147/1 product,
136/3 parent, corpus-wide): the defect was in the auditable field, not the classification.

### Result 4 — the salt/co-crystal boundary is NOT recoverable from this corpus (measured)

The inference owner's independent classifier reads formic acid as *substantive*, so the two
implementations disagree about the same molecule. They correctly identified that salt versus
co-crystal turns on the **charge state of the partner**, which neither classifier inspects.
Measured over all 336 minor fragments in the matched core:

| spelling | n | examples |
|---|---|---|
| written as an ION | 31 | `[I-]` 24, `[Na+]` 4 |
| written NEUTRAL | **305** | `Cl` 190, TFA 26, `Br` 20, `O=CO` 13, mesylic 10 |

**All 190 hydrochlorides are written `.Cl` — neutral.** Formic acid is written `.O=CO` by the
same convention. A charge-based criterion would therefore place HCl and formate in the same
class, and that class would be "neutral". **Charge state as recorded carries no information about
this boundary.**

**Interpretation:** the contested axis is orthogonal to the axis the category decides. The
category separates "this fragment is here because of how the compound was isolated" from "this
fragment is here because the extraction is wrong". Formate is a pharmaceutical counterion *or* a
crystallisation co-former; **under either reading its presence is explained by isolation, not by
an extraction error**, so both readings yield the same label. The two implementations can
continue to disagree about the chemistry without disagreeing about the classification.

**Recorded as an open boundary, not resolved.** `what_the_criterion_does_not_decide` and
`contested` are published in the artifact, including the fact that the zero multi-fragment count
on the dev pool is **partly a consequence of the contested call** — which a reader cannot infer
from the number alone.

### Result 5 — a zero category count cannot be distinguished from a detector that never ran

The dev pool legitimately contains no two-piece record, so the count is `0`. A consumer cannot
tell that from a detector that silently failed. This is the zero-denominator rule (a rate whose
denominator is zero is `None`, never `0.0`) **escalated from rates to categories**, and it is
strictly weaker there: a rate at least carries its denominator, while a category count carries
nothing at all.

The artifact therefore publishes `multi_fragment_detector_positive_control` — five probes with
known answers (two genuine two-piece records including the `doc_46215` enantiomer pair, a
hydrochloride, a formate, a connected molecule), reporting `detector_verified` only if the
classifier separates them. A zero is meaningful only beside it.

**This proves the detector RUNS. It does not prove it FIRES on real data** — a separate claim,
established by the corpus itself (`doc_46215` ×3, `doc_17142` ×1) and cross-referenced in the
artifact. Neither claim establishes the other.

**A superseded proxy, preserved.** The inference owner's cross-check asserted
`multiple_substantive_fragments > 0` as a stand-in for "the detector works". **All eight of those
exclusions were misfiled formate solvates, so the proxy was measuring this pipeline's bug.** A
test that pins a number pins whatever produced it, defect included — and a test that demands a
category be non-empty forbids the clean case.

### Result 6 — the two sides of a pair are not symmetric (decision, with the number)

`accept_generated` is a **generation-side** rule: its own docstring states that silently
repairing a model's output would credit it for a molecule it did not emit. Applying it to an
*input* over-extends it.

| side | policy | connected | salt | two pieces |
|---|---|---|---|---|
| product (supervision target) | **excluded** | 4,462 | 147 | 1 |
| parent (an input the model is handed) | **flagged, kept** | 4,471 | 136 | 3 |

The case that settles it: **`doc_16427` has a salt parent and ten clean references** and is
perfectly scorable; a naive "disconnected → exclude" rule would have dropped a good query for an
input property. Excluding on both sides costs ~287 of 4,610 rows (6.2%) to buy nothing. Both
lists are published per row so the training owner could decide with the number in front of them
rather than inherit this judgement silently; they adopted it and retained their membership
cross-check, which agrees 148/148 per panel.

**The exclusion is pair-level, not episode-level**, which matters because M3-R carries one
rationale per episode: the training owner measured M3-R losing 17 of 512 distinct targets (3.3%)
against 2.9% for the other arms, with identical row loss. The general form survives and is worth
carrying forward: **any episode-level operation costs M3-R roughly 7× more per unit than the
other arms.**

### Limitations

- The counterion vocabulary is corpus-derived and will misclassify an unseen species exactly as
  formate was misclassified. Mitigated by publishing fragments per record, not by completeness.
- The salt/co-crystal boundary is unresolved and unresolvable from these records (Result 4).
- `classify_disconnection` consults RDKit's list as a secondary check, so it inherits whatever
  that list contains; the primary rule is the published vocabulary.

### Decisions

1. **No desalting, no repair, no regeneration.** Out of scope and a contract change. Every
   excluded record retains its original SMILES.
2. Exclusion is a **function applied per artifact**, never a list copied between panels — the dev
   panel yields 3 impossible papers and the matched-core panel 5, with different membership, and
   both are correct for their own artifact.
3. Exclusions key on `query_id`, which is 1:1 with `paper_id` on this panel — the reason to key on
   it rather than a reason it does not matter.
4. The panel stays at **16 = 13 retained + 3 replacements**; the 50-attempt budget is unchanged.

### Artifacts

- `data/covf_v93_panels/CONNECTIVITY.json` — both sides, per row, with fragments named by identity
- `data/covf_v93_panels/DEV_QUERIES.json` — `unscorable_papers_excluded`, per-query
  `reference_eligibility`, the positive control, `criterion`, `contested`
- `src/covalentformer_model/data/panels.py` — `COUNTERION_CRITERION`, `split_fragments`,
  `classify_disconnection`, `reference_eligibility`, `connectivity_report`
- Commits `e2d2ecb`, `23ca3e1`, `fbcc3d7`

### 2026-12-25 (same day, addendum) — the counterion criterion was circular; superseded

**Correction to Result 2/3 above, raised by the inference owner and upheld.** The criterion
published earlier today was *"a fragment is a counterion iff it is a species that occurs as a
pharmaceutical counterion or crystallisation solvent"*, and the list behind it was built by
**enumerating the minor fragments actually present in the matched core**. That makes a fragment a
counterion **because it recurs**, so the error category could only ever hold *rare* fragments
whatever their chemistry — and **the 8 → 0 reported above was partly guaranteed by the
construction rather than demonstrated by it.** A genuinely substantive co-former appearing 13
times would have crossed into the formulation bucket on exactly the evidence that moved formate.

This is the same defect this entry criticised in someone else's `count > 0` guard (Result 5),
arriving back at its author. Frequency is a serviceable proxy — there are only ~20
pharmaceutically common counterions — but **a proxy that coincides with the truth is still a
proxy**, and the earlier numbers are not retracted because the labels were independently correct,
only the reasoning offered for them.

**Superseding criterion (provenance form), which does not depend on counting:**

> A disconnected record is a **formulation artifact** if every fragment but one comes from how
> the compound was salted, solvated or co-crystallised. It is an **extraction or encoding error**
> if two or more fragments are substantive species.

| record | class | why |
|---|---|---|
| formate solvate | formulation | how it was crystallised |
| `doc_46215` racemate as two enantiomers | **encoding** error | one substance, written as two |
| `doc_17142` appended benzamidine | **extraction** error | a fragment that is not there |

**The reason values were renamed with it**, because `salt_or_counterion` and
`multiple_substantive_fragments` describe the *shape* of the SMILES while the criterion is about
provenance: `salt_or_counterion` → `formulation_artifact`, `multiple_substantive_fragments` →
`extraction_or_encoding_error`. `doc_46215` is the case that separates them — a racemate is two
substantive fragments and is an *encoding* error, not a failed extraction. Old spellings ship as
`reason_vocabulary_migration` and the old report keys are retained, because a consumer reads
`reason` and **a silent rename is a broken consumer**. The corpus enumeration survives as
`CORPUS_DERIVED_SPECIES`, provenance only, with the circularity recorded against it.

**A fifth instance of the enumerated-list-for-a-criterion error, from the inference owner:** a
gold-field guard that **blocklisted** `reference_product` (singular) while the artifact writes
`reference_products` (plural), so it *accepted* a scoring record; nothing leaked only because the
`Query` constructor silently drops unknown fields — an incidental whitelist doing the work the
docstring credited to the check. **Generalisation adopted: enumerate what is ALLOWED, defined by
purpose (a closed set), never what is FORBIDDEN, defined by what you have seen (an open set).**

### 2026-12-25 (same day, addendum) — an unmatched vocabulary entry fails OPEN

**Measured by the inference owner, and it defeats the identity rule on the very molecule used to
demonstrate it.** The evaluator's vocabulary held tartaric acid as the flat
`OC(=O)C(O)C(O)C(=O)O`; **this corpus writes it with stereocentres**,
`O=C(O)[C@H](O)[C@@H](O)C(=O)O`, which canonicalises to a different string. The entry therefore
never matched, **neither** fragment of a tartrate salt was recognised, the lookup concluded
"several substantive" and **fell through to size — picking tartaric acid at 10 heavy atoms over a
smaller drug.**

**A lookup that falls back on a miss cannot report that it missed**, so a short list is silent
rather than loud. Fixed: membership is stereo-blind, and `panels.py` now **imports** the
evaluator's vocabulary instead of mirroring it (one list, since with two "checkable against an
external reference" is ambiguous about which list the reference checks). The six species this
panel contributed — tartrate, tosylate, fumarate, sulfamate, sulfurous acid, ethyl acetate — were
load-bearing, not hygiene.

**A near-miss of this entry's author, recorded because the discipline is the finding.** Checking
whether the merged vocabulary covered this panel's species returned **0 of 14**. The report was
half-written when the roundness stopped it: `_is_formulation_fragment` takes a `Chem.Mol` and was
being passed SMILES strings, so every call raised and a blanket `except Exception: return False`
converted a *calling* error into a confident negative. Re-measured with mols, **all 14 resolve**.
The standing rule — *a zero or a suspiciously round number is a bug until proven otherwise* —
caught a defect in its own holder's measurement, which is the only real test of it.

### 2026-12-25 (same day, addendum) — three corrections of record

1. **The training owner's 28 multi-fragment defects are RETRACTED.** Their split keyed on
   "second-largest fragment ≤ 6 heavy atoms", so a 7-heavy-atom counterion beside a 43-atom drug
   read as an error. Corrected to **114 formulation / 1 error**, with membership agreeing 148/148
   throughout. The 28 had been cited in `DEV_QUERIES.json` as independent evidence that the
   detector fires on real data; **it was never that**, and the field now states that the control
   fires on *probes*, not data, so a zero complement must not be read as "no errors exist in the
   corpus". This panel's own 4 records are the real-data evidence.

2. **Size inverts, it does not merely mis-threshold.** The formate miscall and the 6-atom cutoff
   were each repairable by moving a number. **Tartaric acid (10 heavy atoms) against ethoxybenzene
   (8) inverts the ordering, so no cutoff value whatsoever classifies it correctly.** That is the
   difference between a badly-chosen parameter and the wrong instrument, and it is a stronger
   argument for the identity rule than the one available when it was written.

3. **Three independent implementations failing the same way is evidence, where three agreeing
   would not be.** Agreement on an *answer* can come from a shared wrong assumption (the standing
   convergent-error warning). Agreement on a *failure mode*, reached from different starting
   points — a 15-entry RDKit list, a heavy-atom count, a 6-atom cutoff — shows the mode is
   **intrinsic to the approach rather than to any implementation.**

### 2026-12-25 (same day, addendum) — the stale-artifact class, and why the general detector fails

**Two artifacts shipped a capability the code had and the file did not.** `DEV_QUERIES.json` was
caught by a consumer's `KeyError`. **`CONNECTIVITY.json` was caught by nobody**, because the only
consumer reads `pair_uid` and `reason` and **cannot miss a field it does not read** — the
auditability built expressly so a label would not have to be trusted was unreachable by the
consumer it was built for.

**Fix adopted (narrow):** a key-set assertion per consumed artifact, **naming its consumer in the
docstring**, so whoever widens what they read has a reason to widen the assertion.

**Fix rejected (general), with the measurement:** the proposed mechanical rule *any artifact whose
generator has been edited since it was last written* flags **472 of 472** artifacts under
`data/baselines` and **37 of 37** under `data/covf_v93_runs`, including vendored tokenizer files no
generator of ours ever wrote. **A detector with a ~100% false-positive rate is indistinguishable
from no detector** — the category-count problem in another costume. Timestamps record when a file
was touched, never whether its output contract moved. Good for a one-off sweep, not for a gate.

### 2026-12-25 (same day, addendum) — the inputs-only projection

`DEV_QUERIES.json` carries gold by design and can never be the model's input, and no inputs-only
artifact existed, so the smoke config could not run. **`DEV_QUERY_INPUTS.json`** is derived from
the panel by the same code that writes it and **stamped with the panel's SHA-256**, since a derived
artifact that goes stale when its source is republished is this day's defect twice over, and
republication of the source is routine.

Built as a **whitelist defined by purpose**: `inputs` carries `parent_smiles` and `objective`
only. `join_keys` carries `query_id` and `paper_id` as a **separate nested object the renderer
cannot reach** — structural, not conventional, because **our own R-arm work measured that longer
training buys paper identification rather than specificity, and that 85.4% of an apparent
specificity gap was paper identification**, making `paper_id` the highest-value memorisation
handle in this corpus. `parent_is_disconnected` is excluded as derivable from `parent_smiles`;
`engine` as provenance that would label the hand-written records.

**Declined, and recorded as declined:** correcting `doc_46215`. The racemate is one substance
written as two enantiomer fragments — an *encoding* error whose fix belongs upstream in extraction,
not in a classifier or in better downstream guessing. No correction was fabricated; the records
keep their original SMILES. 3 rows on one paper, already excluded under the product rule.

**Artifacts:** `DEV_QUERY_INPUTS.json`; `panels.py` (`COUNTERION_CRITERION`,
`REASON_VOCABULARY_MIGRATION`, `CORPUS_DERIVED_SPECIES`, `dev_query_inputs`,
`RENDERABLE_QUERY_FIELDS`, `QUERY_JOIN_KEYS`). Commit `0cc86f1`. 1,450 tests pass.

### 2026-12-25 (same day, addendum) — the first projection could not be loaded by its consumer

**Correction to the projection entry above, within the hour.** `DEV_QUERY_INPUTS.json` shipped as
a single JSON object whose queries were nested `{join_keys: {...}, inputs: {...}}`. That
expresses the required structural separation of `paper_id` from the renderable fields exactly —
and **the only consumer cannot read it.** `load_queries` reads one flat JSON object per line and
refuses any field that is not a declared `Query` field.

**Every test passed, because every test checked the projection against the schema written minutes
earlier in the same file.** The consumer was never in the loop, so "verified" meant nothing. This
is the measure-the-mechanism-conclude-about-the-world error in its most domestic form: not a
synthetic probe standing in for the corpus, but a producer's own schema standing in for a
consumer's.

**Fix (structural, not a corrected file):** `write_query_inputs_jsonl` writes the file and then
**loads it back with the consumer's own `load_queries`**, raising at build time in this pipeline
rather than in someone else's run; a second test does the same against the bytes that ship. A
full rebuild reproduces both the JSONL and its manifest byte-identically, so the artifact is a
pipeline product rather than a hand-written file that clears a gate.

**Shipped:** `dev_query_inputs_v1.jsonl`, 16 flat rows carrying `query_id`, `parent_smiles`,
`objective`, `paper_id` — every one a declared `Query` field, so the loader's whitelist accepts
them by construction rather than by this side remembering to match it. All ten gold/meta field
names absent, asserted against the shipped bytes.

**Amendments adopted:** `parent_is_disconnected` is excluded not as redundant but because **it
encodes a judgement two independent implementations got wrong today** — a precomputed verdict as
an input freezes whichever version of the rule was live when the projection was built, which is
the stale-artifact defect in a *field* rather than in a file. `source` excluded alongside
`engine`: provenance about a record is not input to the problem.

### 2026-12-25 (same day, addendum) — this classifier's failure direction is the safe one

**Observed by the team lead about this panel's design, and recorded because it was a property
rather than luck.** When a vocabulary entry is missed, this classifier reads the record as *two
unrecognised fragments* and labels it an error — it fails toward **false positive in a category
whose fragments are published**, never toward picking the wrong molecule.

That is why the charge-state trap (31 of 336 minor fragments written charged, so a species
written two ways is two vocabulary keys) was **live in the evaluator's cascade and merely latent
here**: the same miss costs the cascade a molecule choice and costs this panel only an auditable
false positive. Measured on the panels: **139 multi-fragment occurrences, 16 carrying a formal
charge, 0 where identity disagrees with size.** The trap is armed and not firing; it is a
property worth pinning, not a fire. A superseded claim that it was a live defect here was
withdrawn by its author, who had measured synthetic probes built against a deliberately tiny drug
and concluded about the corpus.

### 2026-12-25 (same day, addendum) — the verifier was inside the loop four times

**The day's single recurring defect, stated as a class because four separate findings were
instances of it: the party that built a thing verified it against its own construction.**

| what was verified | against what | how it failed |
|---|---|---|
| counterion vocabulary | the panel's own fragment frequencies | a fragment was a counterion *because it recurred*, so the error category could only hold rare fragments |
| `multiple_substantive_fragments > 0` | a count a defect had produced | the guard and the bug were load-bearing for each other |
| `DEV_QUERY_INPUTS.json` | the schema its author wrote minutes earlier | expressed the contract exactly and **could not be loaded** by the only consumer |
| `source_sha256` | the convention its author chose | three consumers recomputed it three ways and all three read a **convention error as staleness** |

**Two of these were verified by a second party and still failed**, which is why this is a class
and not four mistakes: the projection was independently reviewed against the *requirements the
reviewer had written*, and it passed. **Neither loop contained the consumer, and both felt like
verification from inside.** Tests and an independent reviewer are the two things that normally
make a check trustworthy; here they were the two things that hid it.

**The only check that broke the loop, in every instance, was calling the consumer's own code.**
Everything adopted today has that shape — a key-set test per consumed artifact **naming its
consumer**, `write_query_inputs_jsonl` **loading its own output back through `load_queries`**, and
`verify_source_stamp` published so no consumer reimplements the hash. Stated as a rule:
**whoever did not write the thing is the one who asserts it.**

#### The stamp-convention instance, measured

```
stamp on file                                 4d328699e4c88fcff6da6cf5
json.dumps(dev, sort_keys=True)               4d328699e4c88fcff6da6cf5   MATCH
raw file bytes (the natural guess)            4fe5f0bed0b7361653451693
```

A hash is only checkable if its convention travels with it. Three independent recomputations
(raw bytes ×2, canonical-compact, queries-only) all mismatched, and **every mismatch read as
staleness rather than as a convention error** — the dangerous direction, because a consumer was
about to record `USABLE_PROVENANCE_STALE` about a fresh artifact and nothing downstream would
have contradicted it. Fixed with `source_stamp()` as the single implementation and
`verify_source_stamp()` as the consumer entry point, returning a **verdict rather than raising**
so a caller reports instead of crashing. A test asserts the raw-bytes hash **differs**, since if
it ever coincided the convention would be silently untestable.

#### Which file is of record

`dev_query_inputs_v1.jsonl` is the model's input. `DEV_QUERY_INPUTS.json` is the **manifest** and
is deliberately not loadable — its queries are nested `{join_keys, inputs}` precisely to keep join
keys structurally out of the renderer's reach. Resolving the manifest as the input would surface
as a loader bug rather than a path mistake, so it carries `THIS_FILE_IS_NOT_AN_INPUT`, and a test
feeds it to `load_queries` and asserts refusal: the claim is **verified, not written**.

#### A property not earned, recorded as such

This classifier's failure direction is safe — a missed vocabulary entry reads as *two
unrecognised fragments* and fails toward an auditable false positive, never toward picking the
wrong molecule. **That was not designed.** It follows from the rule shape ("a record is a
formulation artifact iff exactly one fragment is unrecognised"), which was chosen for
identity-over-size; the safe direction came with it. Recorded because a future rule change could
lose it silently, and because the same charge-state miss that was **live** in the evaluator's
cascade was only **latent** here for exactly this reason.

## 2026-12-25 — Frozen ChemDFM M0 scored 9/48; an absence read as a zero changed what we were allowed to report

**Motivation.** Close the baselines queue: run the frozen M0 control on the same 48 mode-A
parents as the other arms, then rebuild the review package.

**Method.** `OpenDFM/ChemDFM-v2.0-14B@b3b1d2143bb3`, unmodified weights, pinned ChatML,
bfloat16 on A100-B, seed 20261225, 48 queries x 50 attempts = 2,400 attempts, 9,270 s,
**peak 27.846 GiB allocated of 40 GB — the precision was NOT lowered to make it fit**, so the
control is comparable to the arms without a per-number footnote. Stream
`data/baselines/e2e_chemdfm_m0`; all 2,400 accounted for; 48/48 queries uniform at 50.

**Result.** Hit@50 **9/48 = 0.1875**; corrected denominator **9/46 = 0.1957** (the two
zero-reachable-reference problems; neither is among the 9, so the numerator is unchanged).
**Hit@1 = 0 and Hit@10 = 0.** On the same mode-A population: mol2mol 10, chemdfm 9,
frequent_edit 8, random_edit 4, drugassist 1.

**Limitation, and it is not fixable by re-running.** These 48 problems carry **no objective**.
The number is a mode-A control and cannot be set against a goal-conditioned arm. Scientific
readiness is therefore PARTIAL while engineering is complete — a method can be complete for
engineering and still blocked for scientific use.

**Quality.** invalid 351/2400 = 14.6%, split before anything was concluded from it:
unparseable_product 281 and emitted_nothing 20 (method's), truncated_at_budget 49 and
policy_declined 1 (ours) — **301 attributable to the method (85.8%), 50 to us (14.2%)**.
Reported as a column, never softened into the single 14.6%: the two shares answer different
questions and a reader who sees only the total attributes it to whichever side they already
believed. Parse tiers: tier1 2,368, tier3 6, none 26; 0.29% of `ok` needed a fallback.

### Finding 1 — the wrong file produced the MORE PERMISSIVE answer

`hit_token_limit` lives on the **raw evidence rows**, not on `predictions.jsonl`. Reading
predictions reported drugassist — a 2,400-attempt arm — as having **zero** truncation exposure.
It has **82 attempts over 9 queries**.

The consequence is not lost information, it is a changed entitlement. Zero exposure for one arm
makes the exposure relation **NESTED**, and under the policy pre-registered on 2026-12-25
(before any of these numbers existed) nested **licenses a secondary**. The measured relation is
**CROSSING** — chemdfm 10 queries, drugassist 9, only 6 shared — which licenses **none**.
The secondary would have shipped.

```
chemdfm_base   10 exposed    only chemdfm      4
drugassist      9 exposed    only drugassist   3
shared          6            RELATION: CROSSING -> ship_secondary = False
```

So what ships is the primary over the full scheduled budget, both subsets by id, and
"the budget confound is NOT SEPARABLE on this population" — weaker than either exclusion would
license, and the true one. mol2mol and the rule arms carry no `hit_token_limit` field because
neither decodes freely; they are **excluded from the comparison rather than entered as zeros**.

**Fix:** `truncation_affected_queries` now REFUSES rows that do not carry the field. "Measured,
nothing truncated" and "the field is not here" licensed opposite conclusions and both returned
`set()`. This is the MISSING-versus-SKIPPED rule applied to data instead of to checks.

**It was caught by the pre-registration, not by inspection** — which is the argument for
pre-registering the next one.

### Finding 2 — the join had no key, and the match rate is what said so

`predictions.jsonl` and `raw_log.jsonl` share **no field at all**: the join matched **0/2400**.
Printed before anything was built on it, per the standing rule. `query_id` is a segment inside
the composite `attempt_uid`; it is parsed and the parse **validated against predictions on all
2,400 rows** before use.

### Finding 3 — comparability is measured by replay, not argued from a diff

Scoring ran post-migration, so the stream's commit is not the commit of record and the package
verifier **failed it**. Correctly: a per-file diff read in a terminal is an argument, not
evidence in the archive.

Measured instead — the same 2,400 attempts re-scored with the **commit-of-record versions of
every genuinely-differing scoring file** (`cli.py`, `molkey.py`, `report/tables.py`,
`scoring/cascade.py`, `scoring/metrics.py`), with only the namespace rename normalised so the old
code imports under the new name. **T0, T1 and T2 returned identical content hashes.** Of the 13
flagged files, 8 are byte-identical after normalisation, 4 differ by one report-title or
docstring string, and 1 is the salt fix in `cascade.py`, unreachable here (`mol1` is None, no T5).

The acceptance branch **re-derives the shipped hashes from the report in the archive** before
believing the record; a forged hash and `identical=False` were planted and each produced two
independent failures. Without that re-derivation the branch would be a way to **declare**
comparability rather than measure it.

Also recorded per moved file: identical-after-normalisation, or the **changed lines themselves** —
"cosmetic" is a judgement a reviewer must be able to check rather than accept. An empty file and
a missing file are separated with `git cat-file -e`, because `if not content` calls a
legitimately empty file absent; four 0-byte package inits were briefly misreported that way.

### Finding 4 — a hand-written status went wrong exactly as its neighbour's comment predicted

`G09 frozen ChemDFM as M0` sat at **BLOCKED**, evidence `"(none -- never executed)"`, **while
the stream it describes was being scored.** G07's own comment says why: *"A hand-written status
is a status that is wrong one build later -- and this one in particular flips the moment a
blocked run is collected, which is exactly when nobody remembers to edit a table."* G09 is now
DERIVED from whether the stream is in the build, like G07. **This is better evidence for
deriving statuses than any argument for it.**

### Ops note — two claims that are not the same claim

I reported "A100-B is free. Nothing of mine is running on it." The first clause did not follow
from the second: the training owner's stage-1 overfit gate (PID 258076, 30.8 GB of 41 GB at 38%)
was on the card. **"Nothing of mine is running there" is a statement about my jobs; "the card is
free" is a statement about the machine, and I had only checked the former.** Had the Qwen3 smoke
been launched on that reading it would have landed on top of a gate whose verdicts stages 2 and 3
depend on. Qwen3 is held; weights stay staged at `/mnt/bescratch/_lm_ckpt/Qwen__Qwen3-8B`.

**Artifacts.** `SARsmith_baseline_runs_v4.zip`, sha256
`e9cb63f9c0fd32e33cacabe5266df0b35cc9d1e3956a363d1bdc46bb82766eaf`, 1,652,058 bytes;
76/76 package checks, 3 disclosed gaps, 0 failures; clean extraction from an empty directory
566/69/18 passed, all three tranches exit 0. Run record:
`data/covf_adapters/real_inference/chemdfm_base_a100b_2026-12-25.json`, whose `prompt` field is
the **verbatim prompt preserved from the run**, not one re-rendered afterwards.

### 2026-12-25 — An absent molecule, hashed, welded 744 papers into one component

**Motivation.** A reviewer found a monitor/fit molecule overlap that panel-scope checks
could not see. Re-derived independently from `manifest.csv` (138,904 rows, 4,705 papers,
121,610 molecule hashes) rather than from the coordinator's figures.

**Finding 1 — the empty-string hash.** The manifest stores a missing molecule as
`e3b0c44298fc1c14`, which is `sha256("")[:16]` — verified by computing the digest, not by
recognising the string. It is a well-formed hash and joins like any other, so union-find
over the molecule graph welds every paper with a missing molecule into one component:
**744 papers share it; the next most-shared REAL molecule has 10.**

Incidence by field: `parent_hash` 4,848 rows (3.5%), `product_hash` 1,645 (1.2%),
`objective_hash` 27,018 (19.5%), `hypothesis_hash` 89,210 (64.2%), `strategy_hash`
106,520 (76.7%).

The same manifest represents absence a SECOND way: `prompt_group_*` and `plan_group` use a
BLANK, which cannot weld anything and is correct. The right representation is already in
the file, so this is an inconsistency, not a missing capability.

**Consequence, measured both ways.** Treating the hash as a molecule implicates 7 of 24
monitor papers, 84 fit papers and **619 fit rows (16.9%)**. Excluding it leaves 1 monitor
paper (`doc_128415`), 1 fit paper (`doc_36693`) and **2 rows (0.05%)**. A 300-fold
difference turning entirely on whether a missing molecule counts as a shared one. Both
numbers are published; the superseded one is the evidence that the check had teeth.

This is the `budget: None` defect at corpus scale — an absence participating in a
computation as though it were a value — and it sits in the manifest, upstream of every
consumer.

**Finding 2 — panel scope was the wrong scope.** The earlier claim "no monitor paper
shares a canonical molecule with any paper whatsoever" was TRUE AT PANEL SCOPE and false as
written. `doc_128415` reaches `doc_36693` through `doc_35634`, which has **zero rows in the
panel**: a bridge paper outside the panel is invisible to an owners graph built from panel
rows. Corrected in place, not removed. The corrected claim is also scoped explicitly: 15
monitor molecules are shared with papers that have no fit rows, which are not leaks
because there is nothing to train on.

**Remedy.** `doc_36693`'s 2 rows RESERVED (preserved with provenance). Manifest-scope
transitive check now returns 0 mixed components.

**Finding 3 — substring leak detection is wrong for this corpus, in both directions.** The
prompt-side scan over all 46 E1Dev queries reported 7 leaks. All 7 were one query where the
parent `CCOc1cc(-c2c(C)noc2C)cc(C(O)c2ccccc2)c1` literally contains the reference
`COc1cc(...)` — an ethyl ether written as one character more than its methyl homologue.
This corpus is built from homologous series, so that is the common case, not a corner one.
Substring matching would also MISS a genuine leak written as a different valid SMILES.
Re-run on canonical molecular identity: **0 leaks over 46 queries, 322 prompts, 2,065
reference comparisons**, 7 of 10 tasks, the 3 unrendered named with reasons. The same false
positive then reappeared one function over in the M3-M handoff check and had to be caught
twice.

**M3-M plan handoff, checked separately.** M3-M requires a hypothesis as INPUT, so it never
renders from an inputs-only query and a prompt-side sweep silently skips it. Checked by
building a record with a GOLD plan and GOLD product, passing it through
`autonomous_record`, substituting a GENERATED plan: **0 gold fields reach the prompt across
46 queries**, generated plan confirmed present, and non-vacuity proved by bypassing
`autonomous_record`, which makes the gold plan render.

**Downstream (one recomputation, peptides + reservation).**

| | v1 | v2 (peptides) | v3 (reservation) |
|---|---|---|---|
| fit rows | 3,671 | 3,649 | **3,647** |
| fit papers | 412 | 409 | **408** |
| fit episodes | 469 | 466 | **465** |
| fit queries | 855 | 851 | **849** |
| distinct targets | 3,650 | 3,628 | **3,626** |
| M1 coverage | 42.82% | 42.75% | **42.72%** |

Monitor UNCHANGED at every stage: 240 rows, 24 papers, 26 episodes, identical paper ids.

Ledger: 4,026 → 3,911 (product-disconnected 115) → 3,889 (peptide 22) → **3,887**
(reserved 2).

**Limitation.** The manifest defect is reported, not fixed; fixing it is an upstream change
outside this panel's scope. No panel row carries an empty molecule hash or an empty
molecule field, so the panel itself is unaffected.

### 2026-12-25 — FGFR4 retrospective completion: the series never cross a paper

**Scope.** Preparation only, item 9. No scoring, no model runs, no extraction.

**Inventory.** 261 FGFR4 pairs across the 8 closure papers; **259 usable** after dropping 2
with unresolved structures. 97 distinct series, where a series is (paper × product Murcko
scaffold).

| tier | series | molecules | share |
|---|---|---|---|
| ≥2 members | 38 | 200 | 77% |
| ≥3 members | 15 | 154 | 59% |
| ≥5 members | 8 | 129 | 50% |
| ≥8 members | 6 | 117 | 45% |

**The decisive finding: 0 of 97 scaffolds appear in a second paper, and 0 of 219 products
appear in a second paper.** Every series lives entirely inside one publication. A
chronological split separates *papers*, so no chronological boundary cuts through any
series: **time-ordered retrospective series completion is NOT possible from these tables.**

Verified non-vacuously. A spike test planting one scaffold into a second paper is detected
(1, as expected), so the zero is not a broken grouping. A near-neighbour check finds the
closest cross-paper scaffold pair at **Tanimoto 0.694** — an aza-swap, distinct — so exact
matching is not hiding near-identical series.

**What remains possible** is within-paper leave-one-out analogue RECOVERY over the 15
series of ≥3 members. That is a weaker claim and must not be dressed as the stronger one:
recovering a member of a known series is not a prediction of what came next.

**Chronology is DOI-inferred, not recorded.** The `year` column is **100% null** for all 8
papers. Years are decoded from the ACS DOI (`7b`→2017, `0c`→2020, `4c`→2024), giving a
2017–2024 span. A first attempt mapped `0c`→2010 and produced a chronology in which a 2017
paper sorted last; the incoherence is what exposed it. `doi_year` returns **None** for a
non-matching DOI rather than a guess.

**Dtype defect caught in my own inventory.** `structures_resolved` holds `1` (int, 153),
`'1'` (string, 106) and `'0'` (string, 2) in one column. A naive `== 1` reported **153
usable pairs across 5 papers**; the true figures are **259 across 8**. The filter silently
discarded 41% of the data and three entire papers while looking like a clean result. This
is the string-boolean trap in its classic costume, in a column whose name suggests a
boolean.

**The reserve, as a property rather than a list.** `src/sarsmith_model/data/reserve.py`
builds the reserve from the authoritative molecule-level lists in `SPLITS.json`:
**FGFR4 258 molecules / 8 papers / 283 pair_uids, ZAP70 185 / 3 / 202 — 443 molecule keys,
11 papers, 485 pair_uids**, all keyed, none unkeyable. The declared key spelling
(`covalentformer_eval.molkey.mol_key`) was confirmed to be the same function object as
`sarsmith_eval.molkey.mol_key` through the migration shim.

An earlier version derived keys from the excluded papers' pair rows and got **234 of 258**.
The missing 24 are the point: **23 of FGFR4's 258 closure molecules, and 132 of ZAP70's
185, live in publications the closure does not name**, so a reserve built from excluded
papers alone cannot see the molecules most able to slip through.

The gate refuses rather than reports:
- an empty or all-empty reserve cannot be constructed;
- a molecule list disagreeing with its own declared count raises;
- a screen over 0 rows raises, because a scan with nothing to scan reports clean;
- a screen whose molecule comparisons never ran raises, even with rows present.

It scans the **filing side**: every row is checked whatever the artifact declares about
itself. Measured: `matched_core_train_v3.jsonl` clean over 3,887 rows / 7,774 molecule
comparisons; `matched_core_dev_v1.jsonl` clean over 584 / 1,168. Planting a reserved
molecule, paper or pair_uid is refused on each axis.

Scaffolds are carried as an **advisory** axis only — a shared Murcko scaffold is not a
reserved molecule, and a hard fail on it would over-block legitimate training rows.

**Denominators kept distinct:** reserved 443 molecules / 11 papers; excluded for other
reasons 2 pairs (unresolved structure — a data defect, not a holdout).

**Decision needed before item 3.** Whether analogue recovery without chronology is worth
running, since the retrospective framing was the stated point. The ZAP70 interface is NOT
built pending that answer.

### 2026-12-25 — ZAP70 evaluation interface (reference side, prepared not run)

**Scope.** Item 9's second half. Preparation only: the interface exists and is tested, no
scoring has been run and no model has been invoked. FGFR4's retrospective half is HELD
pending the user's scope decision.

**What it refuses, and why each refusal exists.**

| refusal | reason |
|---|---|
| empty reference set | scores every candidate a miss; indistinguishable from a model that recovered nothing |
| reference where no molecule keys | the comparison vocabulary is unreachable, so every result is a vacuous miss |
| a bare list passed instead of a `ReferenceSet` | the guard is the type; a list would let an empty reference through |
| `ZAP70_MOL1` absent from `SPLITS.json` | a reference that could not be loaded is not a reference |
| molecule list disagreeing with its declared count | the list or the count is wrong and neither can be trusted |

**Absence is never a zero.** Zero creditable candidates gives `precision: None` with
`precision_is_none_because`, not `0.0`. A Hit@K depth holding no creditable candidate is
`None` with a reason, **not `False`** — reporting `False` at rank 1 when the slot held a
served-support echo would read as a model failure, which is the same absent-versus-zero
confusion the file exists to prevent. This was caught in my own first draft.

**Served support earns no credit.** Recovering a molecule the system was shown is
retrieval, not design; those candidates are excluded and counted separately, so the metric
cannot reward echoing the input.

**The claim is refused, not only the number.** ZAP70 Mol1 is a lead-design showcase with
no ground truth, so every result carries `what_this_does_NOT_establish` and a
`FORBIDDEN_CLAIMS` list ("successful prediction of potency", "predicted the next
compound", "the model designed a better molecule", "validated lead"). A match means the
candidate IS a molecule the programme produced — nothing about potency, selectivity or
synthesisability.

**MaxTan is reported on misses only**, as a descriptive distance from anything the
programme made, never as a quality score. A parent baseline is reported when a parent is
supplied, because a candidate no closer to the reference than the molecule it started from
is not progress.

**Reference provenance.** Built from the authoritative molecule list
(`SPLITS.json → closures.ZAP70_MOL1.closures.combined.molecules`, 185 molecules, 0
unkeyable), NOT from the 3 excluded papers: **132 of the 185 live in publications the
closure does not name**, so the paper-derived construction would miss 71% of the reference.

**The reserve and the reference are the same molecules used in opposite directions**, and
they are kept apart by two entry points: `Reserve.assert_absent` for anything
developmental, `ReferenceSet` for scoring. Scoring is handed its reference explicitly and
never reaches into the reserve, so a development caller cannot acquire it by accident.

**Not done, deliberately:** no scoring run, no candidate generation, no threshold tuned.
Execution belongs to the evaluation owner.

---

## 2026-12-25 — Four absent values presenting as measurements, and the invariants that caught them

**Motivation.** Four independent subsystems produced a confident, well-formed, wrong number in a
single afternoon. None was caught by reading the code or the output carefully. All four were caught
by something that held a number and could contradict them. That pattern, not any individual bug, is
the finding.

### Finding 1 — A null `parent_key` scored a control at 0/46 when it was 12/46

**Method.** `build_reference_sets` files references under `(parent_key, goal, paper)`; the scorer
looks them up with `mol_key(parent).key`. `E1Dev_scoring_only.json` carries no `parent_key`, so the
E1Dev reference merge wrote `None`. Every reference was filed under a null parent and every lookup
missed.

**Result.** Mol2Mol on E1Dev printed **Hit@50 = 0/46** — no error, no warning, no missing data. The
contradicting measurement: global product/reference overlap was 26, and **79 attempts across 12
queries had produced a product that IS a reference of their own query**, with 0 cross-query matches.
A same-query match scored as a miss is impossible. After carrying `mol_key(parent).key` onto both
`qmeta` and every `pair_rows` entry: **Hit@50 = 12/46 = 0.2609**, exactly the 12 predicted.

**Interpretation.** A context-blind control scoring 0 on a goal-conditioned panel is the single most
plausible wrong answer in this experiment — it is what everyone expects to see. The defect was
invisible precisely because it agreed with the prior.

**Consequence, recorded because it is larger than the bug.** `writer_bridge` writes `pair_rows=[]`
by design, and every E1Dev arm merges references at score time from the same panel. The defect
therefore hits M0-Y, M0-HSY, M1, M2 and M3 identically. Unnoticed, **the E1a primary contrast would
have been M2 − M1 = 0 − 0 = 0: a null result on the headline claim of this evaluation, manufactured
entirely by a join.**

**Why the existing guard did not fire — the general lesson.** The evaluator already refuses to score
a query that does not declare the reference key its sets are keyed on, and that guard *worked*: it
correctly refused the first E1Dev attempt with *"query e1_… does not declare 'episode_uid'"*,
because E1Dev has no episode level. It then let the null `parent_key` through, because **it checks
that the QUERY declares a key, not that the REFERENCE was filed under a reachable one. A guard on
the declaring side cannot see a failure on the filing side.** Both sides need one.

**Decision.** `src/sarsmith_eval/baselines/join_gate.py` — a hard precondition that **refuses to
emit a score** when same-query matches coexist with a zero Hit@k, plus an assertion that no
reference may be filed under a null parent key. It is a gate rather than an oracle because it is
checkable without knowing the true answer. It stays silent on a genuine zero, since a gate that
fires on every zero is one that gets read past on the zero that matters. Verified both ways on the
real artifact: the shipped stream passes (79 same / 0 cross / 12 hits); the same artifact with
`parent_key` nulled is refused. **The corrected 0/46 is preserved beside the 12/46 with its cause.**

**Artifacts.** `src/sarsmith_eval/baselines/join_gate.py`, `data/baselines/e1dev_mol2mol/`,
commits `d22c816`, `2a18d68`.

### Finding 2 — `--budget-k 50` was accepted, governed nothing, and the evidence recorded the default as a declaration

**Method.** `--budget-k` governs only the M3 chain; the direct arms read `--k` (default 8). M0-Y was
launched with `--budget-k 50`, which argparse accepted without complaint.

**Result.** The arm ran **46 × 8 = 368 slots** against a contracted 2,300, and the evidence recorded
`budget_k: 8` — true, and useless, because it reads as a budget someone chose. **Every other field
in that run was correct**: `frozen_backbone: true`, `adapters_attached: []`, 0 trainable tensors,
192 tokens resolved, truncation 0.27% under its known 1% tail.

**Interpretation.** A run can be right in every field anyone thought to check and still be wrong
about the one quantity the experiment is made of. The stated invariant **46 × 50 = 2,300** is the
only thing that fired. A flag that names the exact quantity you mean, is accepted, and governs
nothing is worse than no flag at all, because it reads back as confirmation.

**Decision.** `--budget-k` on a non-M3 task is now a parse-time `ConfigError` naming `--k` as the
correct flag; proven not to block the correct invocation. Evidence now carries `budget_declaration`,
recording whether the flag *arrived* alongside what it *resolved to*, so "the flag never arrived"
and "the budget is 8" no longer look alike. Same distinction as `budget: None` vs `budget: 0`.
**One such invariant is to be stated in advance for every arm; M0-HSY's is the same 2,300 at 384
tokens.** The under-budget run is preserved as `m0y_k8_UNDERBUDGET_do_not_report` and is now
evidence for the guard.

**Artifacts.** `src/sarsmith_model/cli.py`, `tests/test_baseline_integration.py`, commit `86cec78`.

### Finding 3 — The train-only vocabulary was nearly mis-sourced in two independent ways

**Method.** Rebuilding the rule-baseline vocabulary from the training partition only, to remove the
development build's exposure to evaluation-paper transforms.

**Result.** Two distinct errors, neither of which would have shown up in any count.
1. **A superseded panel.** The named source, `matched_core_train_v2.jsonl` (3,889 rows), was
   superseded seven minutes later by a tracked `matched_core_train_v3.jsonl` (3,887 rows, sha256
   `bc99913dc2278787`) — v2 minus two rows, from the M1/M2 sampler fix in `f483e85`.
2. **The wrong population entirely.** The builder mined `V93Reference().pairs` — the reference pairs
   table, 79,396 pairs over 2,748 papers — **not the matched-core training slice at all.**
   Restricting that table to train papers yields a vocabulary that is train-only in the split sense
   and still wrong in the sense that matters, *and every count reconciles.*

**Interpretation.** Two rows is small, and "small" is not a reason — it is the same argument that
would have excused v1's 22 quarantined peptides. A superseded panel does not become acceptable by
being nearly right. Note also that **no file has 3,911 rows**: `4,026 → 3,911 → 3,889 → 3,887` is a
record-count progression, not a file series, and quoting an intermediate stage beside file shas
invites exactly this confusion.

**Decision.** Mined from `matched_core_train_v3.jsonl`, verified independently of the file's own
`partition` field against `SPLIT_ASSIGNMENT.json`: **3,887 rows, all `train`, 432 papers all `train`,
zero E1Dev papers.** The vocabulary's `partition` label now carries its source filename and sha
inside the artifact, with a report sidecar, because an artifact that can be mis-sourced invisibly
must name its source where it cannot be separated from it. Result: **528 transforms**, fingerprint
`6163f2381a9a2478`.

**Limitation.** The split assignment itself is still `PROVISIONAL` (`is_frozen: false`), so the
partition may change. **2,744 → 2,031 papers is a leak closed, not a dataset shrunk**, and papers the
assignment table does not mention are excluded rather than assumed train: *not listed as held out is
not evidence of being train*, the same rule as *a missing ChEMBL measurement is not proof of an
extraction error*.

### Finding 4 — Rule controls on E1Dev: an honest zero, and what it is not evidence for

**Method.** `frequent_edit` and `random_edit` on the 46-query E1Dev mode-B panel, train-only
vocabulary, 50 attempts, seed 20261225.

**Result.** **4,600 rows = 2 × 46 × 50**, reconciling exactly with failure slots preserved (ok 4,113,
empty 163, invalid 324). **Hit@50 = 0/46 for both.** The join gate reports 0 same-query and 0
cross-query matches — the case it is built to pass in silence.

**Interpretation and limitation.** On the legacy mode-A 48-parent panel with the *development*
vocabulary these controls scored 8 and 4. **Two variables changed at once — the panel (A→B) and the
vocabulary (9,268→528 transforms) — so the drop is not attributable to either alone, and in
particular it is not a measurement of what closing the leak cost.** Recorded as an open question,
not a finding. Mode A and mode B answer different questions and are never pooled.

**Also reproduced:** all 163 no-match attempts classify as `inconsistent`, **0 as `uncovered`**, even
against a 528-transform vocabulary where coverage gaps should be common. This reproduces the mode-A
finding and remains an open defect in the classifier. `no_match_kind` reads as absent on
`predictions.jsonl` and lives on the raw rows — correct per the contract, and the same file-of-record
trap as `hit_token_limit`, where reading the wrong file reported DrugAssist at zero truncation
exposure when it had 82 affected attempts, and the wrong file gave the *more permissive* answer.

**Artifacts.** `data/baselines/e1dev_rules/`, `data/baselines/vocab_train_only_v3.json`, commit
pending.

### Standing practice drawn from all four

An absent value must never participate in a computation as though it were one, and **unobserved is
not zero**. The four instances — `sha256("")` welding 744 papers into one component, a null
`parent_key` scoring a clean zero, a failed ssh printing `remote MISSING`, and a flag bound to
nothing — share no code and no subsystem. What they share is that each produced a plausible number,
and each was caught only by a quantity stated in advance that could contradict it. **Invariants are
to be written down before an arm runs, not after it looks wrong.**

### 2026-12-25 — FGFR4 retrospective SAR analogue recovery benchmark (prepared, not run)

**The primary result is unchanged and stands first:** chronological cross-publication FGFR4
series completion is **unavailable in the current dataset** — 0 of 97 scaffolds and 0 of 219
products cross a paper boundary, verified by a planted cross-paper scaffold (detected) and
a nearest-cross-paper-pair check (Tanimoto 0.694). What follows is a separately labelled
secondary experiment approved under modified option 3. **Evaluation is NOT authorized; no
scoring has been run and the held-out programme stays sealed.**

**Label, everywhere including captions and file names: retrospective SAR analogue
recovery.** Forbidden: chronological, potency improvement, prospective discovery,
"predicted the next compound".

**The meaningfulness check ran and removed 4 of 15 series — 15 → 11.** Shared scaffold does
not establish series membership, and existing annotations were sufficient to test it (no
new curation):

| paper | members | why dropped |
|---|---|---|
| doc_124893 | 4 | **1 distinct constitution** — a stereochemical resolution of one compound, already annotated `isolation_or_resolution` |
| doc_123759 | 4 | **2 distinct constitutions** — stereochemical resolution |
| doc_128958 | 17 | 8 of 17 carry no `relationship_type`: the analogue relationship is UNESTABLISHED, not denied |
| doc_124682 | 3 | 3 of 3 carry no `relationship_type` |

The two stereochemical cases are worth recording: four members sharing a scaffold **and a
Morgan fingerprint** (median pairwise Tanimoto 1.000) look exactly like a four-member
series until stereochemistry is stripped. They are one compound written racemic, (R) and
(S), with one duplicate.

**Unit correction — the molecule, not the pair row.** The same product appears in several
pair rows with different parents: one series holds **24 rows over 13 distinct products**,
and another 17 rows over 9. A row-based denominator overstates what there is to recover by
up to 46% and would have inflated every recall figure. Across the 15 series: **154 rows,
126 distinct molecules.** The 11 kept series hold **109 molecules and 98 recovery targets**.

**Tasks.** Primary single-lead exploration, 11 tasks: one seed plus the series objective,
no hypothesis/strategy/product attached, recovering the remaining members. Secondary
few-shot completion, 5 tasks (series with ≥8 molecules), fixed hash-selected support —
**offered only to methods that accept a support set**, since synthesising that capability
for a method that lacks it would compare two tasks and call it one.

**Seeds cannot encode the answer, and this is proved rather than asserted.** Preference is
the author's stated series parent (**9 of 11**); the remaining 2 fall back to a
deterministic hash where the paper names no parent. `seed_independence_evidence` permutes
every potency-shaped field — reversed, rotated, flattened to a constant — and re-selects:
**225 trials over 15 series, all invariant, 0 failures.** The selector is additionally
handed a projection containing only `SEED_VISIBLE_FIELDS`, so outcome fields are absent
rather than merely unused.

**Exclusions.** Every supplied molecule is removed from its own target set by canonical
identity. All 98 targets confirmed inside the sealed FGFR4 reserve. The training-exclusion
closure is preserved — all 8 papers remain out of training.

**Reporting policy fixed in the artifact:** per-series results plus a macro average, with
the macro named the honest number and the aggregate named as dominated by the largest
series, which holds **27.6%** of all targets.

**Recorded here as instructed: the `structures_resolved` dtype defect.** The column holds
`1` (int), `'1'` (str) and `'0'` (str). A naive `== 1` reported **153 usable pairs across 5
papers** against a true **259 across 8** — silently discarding 41% of the rows and three
entire papers while looking perfectly clean. It would have produced *"too sparse to
complete"*: **the right answer by accident, which is worse than a wrong one, because
nothing downstream would ever have contradicted it.** Fix is a `truthy()` normaliser at the
boundary, not vigilance at every comparison.

**Limits honoured:** no new extraction, no external search, no new curation, sealed
partition untouched, and this yields if it ever competes with training readiness.

### 2026-12-25 — The fit/monitor split existed in the analysis and not in the run

**LAUNCH BLOCKER, confirmed independently.** `grep -n "monitor\|is_monitor\|partition"
src/sarsmith_model/cli.py` returns **zero hits**, and line 2217 defaults `matched_core` to
`matched_core_train_v1.jsonl`. The CLI applies the connectivity filter and **no partition
filter at all**, so every launch — default v1 or supplied v3 — selects all 240 monitor rows
into training. `prepare_e1.py` computes the split; the launcher never reads it.

**Every exposure figure reported to date, mine included** — 2,547 visits, 42.72% tuple
coverage — describes a population the launcher would not have trained on.

**Materialized as explicit artifacts, not a read-time filter**, so "which rows did this run
train on" is answerable from a hash rather than reconstructed from a code path:

| artifact | rows | papers | episodes | X/G prompts | sha256 |
|---|---|---|---|---|---|
| `fit_only_v3.jsonl` | **3,647** | **408** | **465** | **849** | `7824b830dae6501c…` |
| `monitor_only_v3.jsonl` | **240** | **24** | 26 | 39 | `d3c1750940e8385c…` |

All four expected fit figures reconcile exactly, and **reconciliation is a gate**: when the
measured population disagrees with the expected one, nothing is written. A file that exists
but misreconciles is worse than no file, because its hash can be pinned and quoted.

**The two claims are not the same claim, and are now separate functions.**
`assert_no_monitor_in_artifact` is a property of a FILE — necessary and worthless alone,
since a launcher reading a different file satisfies it perfectly; it says so in its own
output. `assert_no_monitor_in_consumed` is a property of a RUN: it reads
`train_log.jsonl`'s `example_ids` and establishes what was actually consumed.

The paper id is carried inside the example id (`TASK|paper_id|episode_uid|hash|rowN`), so
the consumed population needs no side map. The format is **validated, not assumed** —
`paper_from_example_id` raises on a changed layout, because a parser that silently returns
nothing reports a clean separation. Verified on a real log: 60 optimizer steps, 720
examples, 12 distinct papers, **0 monitor papers consumed**.

**Refusals, each tested:** missing log, log with no `example_ids`, unresolvable ids, a
monitor paper actually consumed, an empty monitor set, an empty artifact, and a changed id
layout.

**Positive control passes:** injecting one monitor record into the fit population causes a
refusal (`doc_10521`). A separation check that has never refused anything is
indistinguishable from one that cannot, so the control is part of the evidence rather than
a one-off sanity check — and `positive_control` itself raises when no monitor row is
available to inject, because a control that cannot run is not a control.

**One hole of my own, caught here.** `assert_no_monitor_in_consumed` did **not** refuse an
empty monitor set, while its sibling `assert_no_monitor_in_artifact` did — the same vacuity
hole, one function over, inside the file whose entire subject is vacuous clean results.
Fixed; both now raise.

### Finding 5 — The frozen arms' prompt forbids the tag their parser requires, so they score ~0 by construction

**Date.** 2026-12-25, discovered **before any K=50 score existed** — the only timing at which this can
be raised without it being parser-tuning after seeing a baseline's number.

**Motivation.** Pre-flight characterisation of the M0-Y output stream, done to know what conversion
the `infer_M1.json` artifact needs before the run landed, rather than after.

**Method.** Dumped the prompt actually sent, from the same `build_messages` path the run uses, and
cross-tabulated attempt status against whether a product was extracted, on the completed k=8 run.

**The prompt.**

```
[system] You are a medicinal chemist.
[user]   Propose one analogue of the input ligand that serves the stated objective.
         Answer with the product only.
         INPUT SMILES: ...
         OBJECTIVE: ...
```

**It does not ask for a `<product>` tag. It explicitly asks for "the product only."**

**Result (368 attempts, 46 × 8).**

| field | value |
|---|---|
| `status = untagged_valid_smiles` | **346 / 368 (94.0%)** |
| `status = unparseable_output` | 22 / 368 |
| `parse_reason = missing_tag:product` | 22 |
| `product_canonical` populated | **0 / 368** |
| `product_raw` populated | **0 / 368** |
| `raw_text` populated | 368 / 368 |

**Interpretation.** The model obeyed the prompt exactly and the parser failed it for omitting
something the prompt told it not to produce. 94% of the rejected `raw_text` values are valid,
parseable SMILES. Nothing is extracted from any of them, so Hit@k is 0 on every query regardless of
chemistry.

**This is not a defect report against the inference path.** Its policy is deliberate and
pre-declared — its own comment records that a non-contract spelling is *"still a failed attempt,"*
diagnostic only. The consequence is specific to **frozen** arms: M1 and M2 are LoRA-trained and
training installs the tag, so they emit it and pass; M0-Y and M0-HSY have nothing that teaches it
and a prompt that actively discourages it. **A frozen-vs-trained comparison on this panel therefore
measures tag emission — which training installs and the prompt forbids — and not design quality.**
The same shape as the standing findings that the pipeline scores its own formatting convention
rather than its chemistry.

**Scope.** The E1a primary contrast **M2 − M1 is unaffected**, since both are trained. Any M0 row
placed in the same table would read as "the frozen model cannot design" when what it cannot do is
emit an untaught tag.

**Pre-existing policy, recorded to establish that the remedy is not an accommodation invented after
seeing a zero.** `src/sarsmith_eval/baselines/lm/parsing.py` has declared a three-tier parse policy
since before this run — `tier1_marker`, `tier2_code_fence`, `tier3_sole_candidate` — and the mode-A
ChemDFM stream *used* tier 3: tier1_marker 2,368, tier3_sole_candidate 6, none 26, of 2,400. On that
panel ChemDFM emitted the marker 98.7% of the time **because the baseline prompt asks for it.** The
two arm families are read by two different parsers, which is itself the comparability problem.

**Decision.** **Escalated to team-lead unscored; neither parser touched.** Options put without a
recommendation: (1) score as-is as an honest instruction-following result, never as a design result;
(2) apply the baselines' pre-declared tier 3 to the frozen arms so both families share one parser,
disclosed as a distinct condition; (3) both, as two conditions, the only option that shows the
effect size; (4) change the frozen prompt to request the tag and regenerate (~100 min of A100 per
arm). The K=50 run was allowed to finish, since its `raw_text` is sufficient under options 2 and 3
and the 2,300-slot reconciliation still applies.

**Limitation.** Measured on the k=8 run, 368 attempts, one arm, one task. The K=50 run will confirm
the rate at 2,300 but is not expected to change it, and the claim is about the prompt/parser
contract rather than about a rate.

**The pattern this extends.** A fifth instance of a correct-looking run that was going to report a
meaningless number. `frozen_backbone`, `adapters_attached: []`, `n_trainable_tensors: 0`,
`resolved_max_new_tokens: 192` and the 0.27% truncation tail were all correct and all verified.
**Not one of those fields can see a prompt that contradicts the parser** — the defect lives between
two subsystems that are each internally consistent.

### Finding 6 — M0-Y under both declared conditions: the tag requirement alone is worth 6/46

**Method.** One generation, two readings. `experiments/covalentformer/v9_3_1/run_end_to_end_frozen.py`
parses the same 2,300 `raw_text` values under `parse_generation(allow_tier3=False)` and
`(allow_tier3=True)`. Nothing regenerated: same tokens, same seed, same checkpoint.

**The invariant, stated in advance, checked before anything was scored.** 46 × 50 = 2,300.
`budget_k` recorded 50, `n_queries` 46, attempts 2,300, uniform 50 per query — **reconciles**.
`budget_k` had to be read from the *output*, because it is absent from `resolved_config.json`
(reported to infer-owner: the one artifact whose purpose is to state what the run was configured
to do cannot answer the question the reconciliation asks).

| condition | Hit@50 | join gate | parse tiers |
|---|---|---|---|
| **`contract_strict`** (PRIMARY) | **0 / 46** | 0 same / 0 cross | none 2,300 |
| `tier3_sole_candidate` | **6 / 46** | 34 same / 0 cross | tier3 2,219, none 81 |

**Result.** 2,187 of 2,300 attempts (95.1%) are valid untagged SMILES; **0 of 2,300 have a product
extracted under the strict reading.** The declared contract converts six genuine hits into zero.

**Interpretation, and the sentence that must travel with the number.** The M1 and M2 prompts are
**identical for frozen and trained arms** and neither mentions the tag, so the gap is attributable
to **training, not to prompt variation**: it measures whether training installs an unstated output
contract. That is a real and reportable finding, and it is **not a chemistry finding**. It must
never sit in a table that reads as design ability. **M2 − M1 is unaffected; both arms are trained.**

**Why two conditions rather than a parser fix.** `contract_strict` stays primary: reporting only
the strict reading would publish a zero that measures tag emission, and reporting only the
permissive one would hide that the contract was not met. Regenerating with a tag-requesting prompt
would cost ~100 min of A100 per arm to answer what the captured `raw_text` already answers, and
changing the prompt is a methodology change nobody here is authorised to make.

**Tier 3 predates this run — the provenance that separates a condition from a rationalisation.**
`parsing.py` declared `tier1_marker` / `tier2_code_fence` / `tier3_sole_candidate` before any
frozen arm ran, and its `parse_generation(allow_tier3=...)` switch exists so the result *"can be
recomputed under the strict reading"* with *"both numbers reportable"* — **the two-condition design
is the parser's documented intent.** The mode-A ChemDFM stream used tier 3 (tier1 2,368 / tier3 6 /
none 26 of 2,400). And this was found **before any K=50 score existed**; after a score it would
have been parser-tuning whatever the dates said.

**E1Dev mode-B, 46 queries, Hit@50.** Never pooled with the legacy mode-A 48-parent panel — they
answer different questions.

| arm | Hit@50 |
|---|---|
| mol2mol + goal_blind | 12 / 46 |
| M0-Y `tier3_sole_candidate` | 6 / 46 |
| **M0-Y `contract_strict`** | **0 / 46** (primary) |
| frequent_edit | 0 / 46 |
| random_edit | 0 / 46 |

**M0-HSY: held, not run.** Tier 3 recovers a product from *one* untagged SMILES, which is why M0-Y
has a meaningful second condition. M0-HSY must emit **three fields in an order given in prose with
no delimiter specified**, so there is nothing for a sole-candidate rule to resolve: it is null under
**both** conditions, not merely the strict one. Spending ~100+ min of A100 on a run that cannot
produce a scoreable number either way is exactly what *convergence over completeness* exists to
prevent. Fixing the frozen prompt is a methodology change and is surfaced to the user as a decision
with its cost, not taken.

**Limitation.** One arm, one task, one panel. The 6/46 is a floor on what a shared parser recovers,
not an estimate of the frozen model's design ability; `n_candidates_seen` is 1 by construction under
a sole-candidate rule, so a generation containing two molecules is still unresolvable.

### Finding 7 — With the contract supplied, M1 ignores it entirely and M2 opens every tag but closes few

**Date.** 2026-12-25. **The format smoke gate failed, and the full generation run was not started.**
Cost: ~4 GPU-minutes of an authorised 250.

**Motivation.** Finding 5 showed the frozen arms were never told the output format. `contract_v1`
supplies it. The gate before spending the budget was two **non-benchmark** queries × 5 attempts,
checking raw output, structural validity and field parsing.

**Method.** Two queries drawn from the train partition and verified absent from E1Dev **by paper id
and by parent SMILES**. Frozen ChemDFM on A, bfloat16, M1 at 192 tokens and M2 at 384.

**Result.** Nothing truncated in either arm (`hit_token_limit` 0/10 both; longest output 696 chars
against a 384-token budget), so none of this is a budget effect.

| tag | M1 / M0-Y | M2 / M0-HSY |
|---|---|---|
| `<hypothesis>` | 0/10 | **10/10** |
| `</hypothesis>` | 0/10 | 1/10 |
| `<strategy>` | 0/10 | **10/10** |
| `</strategy>` | 0/10 | 6/10 |
| `<product>` | 0/10 | **10/10** |
| `</product>` | 0/10 | 2/10 |

**M1 ignores the contract completely — 0/10 tags of any kind**, emitting a complete bare SMILES
(`CC(C)CCc1cccc(C(=O)Nc2c(O)c3ccc(Br)cc3oc2=O)c1`). The instruction is in the prompt and the model
does not act on it; ChemDFM is evidently tuned hard toward bare-SMILES output for a single-molecule
ask. **Writing the format down was necessary and is not sufficient.**

**M2 is the opposite, and the contract demonstrably works structurally**: opening tags are perfect,
**30/30 across all three fields**, on the arm that previously produced undelimited prose with
nothing for any tier to resolve. It cannot reliably *close* them. One attempt emitted `</hustum>`
and another a U+FFFD replacement character, pointing at the tag/value tokenization boundary already
documented at `masking.py:44`.

**Interpretation — the earlier asymmetry inverts under the contract.** M0-HSY was held on the
ground that three undelimited prose fields leave nothing for a sole-candidate rule to resolve. With
the contract, **M0-HSY is the more recoverable arm and M0-Y the less recoverable one**: M2 produces
well-formed opening structure every time, M1 produces none. Any decision made on the pre-contract
asymmetry has to be re-taken on this evidence.

**Decision.** **Escalated; full run not started; no parser and no prompt changed beyond the
contract.** Options put without a recommendation: report as measured (the frozen arms cannot follow
an explicit output contract — now measured on the format axis *with the format supplied*, which is
strictly better evidence than the earlier zero); a format-only placeholder example, which may or
may not fall inside the "no chemical examples, no answers" constraint and is not mine to judge;
accepting an unclosed final tag, which is parser policy and would be tuning after seeing a result;
or stop-sequence/EOS handling, which is the inference owner's.

**Separate observation, flagged not pursued.** M1's attempts 0, 1 and 2 are byte-identical under
`do_sample: True` at temperature 0.9. That is not expected and may mean the sampling path is not
varying per attempt on this arm. It is independent of the contract and should be checked before any
arm is scored on diversity or distinct-yield.

**Limitation.** Two queries, ten attempts per arm, one checkpoint. Sufficient to fail a gate —
0/10 and 30/30 are not marginal — and not sufficient to estimate any rate.

**Process note worth keeping.** The first smoke attempt was **refused by the prompt-boundary
guard**: I had placed `hypothesis` and `strategy` in the panel's `inputs`, and those are gold for
both tasks — M2 is supposed to *generate* them. The guard refused the file rather than dropping the
fields, which is the behaviour that makes it a boundary rather than a filter: *a gold field in an
input file is one careless line away from a prompt.* It caught me, not a hypothetical someone.

### Finding 8 — Removing the prompt's self-contradiction changed M1 by exactly nothing

**Motivation.** Finding 7 showed M1 emitting 0/10 tags under `contract_v1`. The instruction still
ended *"Answer with the product only"* while the contract block beside it required
`<product>…</product>`: the prompt contained two contradictory instructions and the model obeyed
the more direct one. `contract_v2` removes the contradiction from all ten task instructions, so the
derived format block is the single statement of how to answer.

**Method.** The same two non-benchmark queries, 5 attempts each, frozen ChemDFM on A. Only the
prompt differs between the two runs.

| | `<product>` open | `</product>` close |
|---|---|---|
| v1 M1 | 0/10 | 0/10 |
| **v2 M1** | **0/10** | **0/10** |
| v1 M2 | 10/10 | 2/10 |
| **v2 M2** | **10/10** | **0/10** |

**Result and interpretation.** **The contradiction was a real defect and was not the cause.** M1
emits the identical bare SMILES with the contract as the only formatting instruction present.
**A frozen ChemDFM does not follow an explicit output contract even when nothing argues against
it** — measured on the format axis, with the format supplied, across two prompt versions. This is
a controlled comparison rather than a single observation, and it is the honest frozen-control
result: not "the model cannot design", but "the model cannot adopt an unstated-then-stated output
contract without training".

M2 is unchanged: **opening tags 30/30 across all three fields**, closing unreliable, nothing
truncated. The prior flag at `masking.py:44` about the tag/value tokenization boundary predicted
the `</hustum>` and U+FFFD failures observed here; a prior flag that predicts an observed failure
is evidence the flag was right.

**Budget risk, closed with numbers.** Contract cost measured against the real tokenizer: **+40
(M1) / +57 (M2) tokens**, against **1,628 / 1,400 tokens of headroom** to `max_len` 2048.
Empirically `hit_token_limit` is **0/10 in both arms**, longest output 696 chars against a
384-token budget. The contract is not what drives truncation at these lengths.

**Three defects fixed alongside, each a different entry point of the same class.**
1. **The parse-policy fallback.** `inference.py` defaulted M0-Y and M0-HSY to `tags_anywhere` while
   everything else got `strict_tags`. `STATUS.md` records this asymmetry as *"found and removed"*
   and a test refuses any shipped **config** carrying a per-method policy — **the hardcoded
   fallback was never touched**, so every run launched from CLI flags still got it. Measured effect
   on the real M0-Y run: **0 of 2,300 under either policy, identical reason distributions**; the
   bias ran in the frozen arm's favour and cannot have manufactured its zero. Deleted, with a test
   on the fallback path specifically. *A fix verified at one entry point, with the guard written at
   that same entry point, leaves every other path exactly as it was — and the artifact saying
   "removed" is the part that makes it dangerous.*
2. **The resolved config could not answer the audit.** Three times in one day: `k` absent (the
   2,300 reconciliation had to read the output file) and the parse policy absent entirely (so
   "identical primary parsing policy within a matched comparison" could not be checked
   config-to-config as specified). It now records `k`, `budget_k`, `parse_policy_resolved`,
   `output_contract_version` and **`flag_provenance`**, so `budget_k: 50` cannot read as a budget
   someone chose when it is a default that governs nothing. The test asserts a reconciliation is
   possible **from the config alone**.
3. **A backend-operational gate**, refusing rather than writing. `--device-map auto` **exited 0 and
   wrote a 19-second evidence file while every attempt failed** with `input_ids` on CPU against a
   CUDA model. It deliberately does **not** key on parsed products: a gate that did scored a real
   M0-Y run with **110 valid SMILES of 128 as zero-usable and read it as a dead backend**.
   `generated_nothing` is fatal; **generated-but-unparseable is a contract finding, not a hardware
   fault** — conflating them sends someone to debug CUDA.

**Sampling diversity, checked before anything was scored and cleared.** A concern that K=50 might
be one attempt repeated 50 times would have invalidated every Hit@50, diversity and yield number.
Measured on the scored M0-Y run: **1,153 distinct `raw_text` across 2,300 attempts, mean 25.1
distinct per query (median 26, range 9–49)**. Sampling varies; nothing is invalidated. The
triggering observation — three byte-identical attempts in the smoke — was one query drawing 2
distinct of 5, the low tail of that distribution: a real observation generalised from a sample of
three. **The residual finding is that per-query redundancy is high and variable (~50% duplication
on average), which belongs in diversity and unique-yield reporting so a low yield is not misread
as a pipeline defect.**

### Finding 9 — The 12 Mol2Mol hits are not explained by reference count, edit difficulty or scaffold familiarity

**Method.** Per-query analysis of the E1Dev Mol2Mol stream (12 hits / 34 misses), CPU only.

| axis | hits (12) | misses (34) | test |
|---|---|---|---|
| reference count | 5.5 | 6.7 | p = 0.445 two-sided |
| edit difficulty (max parent–reference Tanimoto) | 0.756 | 0.712 | p = 0.254 one-sided |
| scaffold in train | 1/12 (8.3%) | 3/34 (8.8%) | — |

**Result.** A clean negative on all three. The Tanimoto medians differ in the predicted direction
and the test does not support it, so it is **not** reported as a finding — the medians alone would
have invited "hits are closer edits". **Reference count runs the wrong way**: hits have *fewer*
references, so the 12 are not explained by more chances. Misses span 0.29–1.00 parent–reference
similarity while hits sit in a 0.60–0.83 band, so there are misses whose reference is nearly
identical to the parent.

**The more useful number is a panel characteristic.** Only **4 of 46 E1Dev parents (8.7%)** carry a
Murcko scaffold appearing anywhere in the train partition. The panel is largely out-of-scaffold
relative to training. It is flat across hits and misses, so it describes the benchmark rather than
explaining the result — and it should be stated wherever M1/M2 recovery is reported.

**Pretraining overlap: UNKNOWN, recorded as unknown.** The Mol2Mol prior ships as weights; its
training corpus is not distributed and we hold no copy, so whether an E1Dev parent or reference
appeared in it cannot be determined from anything in this repository. **This is not a claim of no
overlap** — the prior is trained on ChEMBL matched pairs and E1Dev comes from the medicinal
chemistry literature, so overlap is plausible and unmeasured. Settling it needs the prior's
training SMILES set, or a documented cutoff plus per-paper publication dates for every reference.

**Limitation.** n = 12 hits. These tests can refuse a claim; they cannot establish absence of an
effect, and a real effect of this size would need roughly an order of magnitude more hits to detect.

**One defect caught by its own output.** The first run recovered **zero** reference SMILES, because
`direct` holds SMILES strings and the extractor filtered on `isinstance(d, dict)`. It surfaced as a
**null median rather than an error** and would have read as "no signal" from an empty join. The
script now refuses to emit an analysis at zero recovery and prints the recovery count first — 295
across 46 queries, matching the panel's 295 exactly — before any statistic is computed.

### Finding 10 — The two parse conditions separate on M0-HSY, which is why the GPU budget went there

**Decision recorded.** After Finding 8 showed M0-Y's behaviour identical under both contract
versions, a 2,300-attempt M0-Y rerun would have reproduced an existing 2,300-attempt run: same
model, same effective instruction, same output. It was **not** re-run. The existing M0-Y stream
stands as the Y-arm frozen reference, labelled with its contract version, with the v2 smoke as the
evidence that the contract does not change it. The budget went to M0-HSY instead.

**Pre-flight, before spending the time rather than after.** The concern was that
`tier3_sole_candidate` accepts a *bare* molecule while M0-HSY emits tagged prose, so both declared
conditions would collapse to zero and the run would buy nothing. Measured on 50 precondition
attempts:

| reading | recovered |
|---|---|
| `contract_strict` (primary) | **0 / 50** — `sole_candidate_rejected_strict_mode` |
| `tier3_sole_candidate` | **50 / 50** — valid SMILES, `status=ok` |
| `<product>` opening tag present | 50 / 50 |

**The concern was wrong in the useful direction:** tier 3 extracts the candidate from inside the
prose and accepts it as the sole one. Return objects were inspected directly rather than trusting
a round number. **So the two conditions separate cleanly on this arm** — a strict zero attributable
to format, and a tier-3 number that measures whether the molecules are any good. M0-Y could not
give that contrast; its molecules were recoverable but it had only one usable reading.

**A distinction that could mislead if collapsed.** The **model-side** parse policy (in
`inference.py`, now uniformly strict) governs what the generator records as parsed; the
**eval-side** parser governs scoring. On the same 50 attempts these read 2/50 and 50/50
respectively. Both are correct. **No scoring number depends on the model-side policy** — a
uniformly strict model-side policy is precisely what preserves the raw text for the evaluator to
read under both declared conditions.

**Opening-tag rate established at scale, not assumed.** Before committing the run, `<product>`
opening was checked at 5× the earlier sample: **50/50 (100%)**, against 10/10 before. Closing
remains unreliable (`</product>` 12%, `</hypothesis>` 18%, `</strategy>` 72%). Nothing truncated.

**A frozen diversity baseline that is per-task, not per-model.** M0-Y (bare SMILES) produces ~26
distinct of 50; M0-HSY (structured) produces **25 distinct of 25, 100%**. Reporting one number for
"the frozen model" would hand the trained arms the wrong yardstick for collapse detection: the
figure depends on output shape, not weights. Both are carried.

**Reasoning characterisation is machine-readable only** (`src/sarsmith_eval/baselines/reasoning_report.py`),
with no model adjudication, so that decision can be made on evidence rather than in place of it.
Its load-bearing metric is **verbatim cross-query hypothesis reuse**: a model emitting the same
hypothesis for unrelated queries is not reasoning about the query. Because **a metric that never
fires is indistinguishable from a clean result**, the test suite constructs the firing case
explicitly and pins the boundary that repetition *within* one query is low diversity rather than
query-independence. Its extraction is tolerant and lives in a separate file from scoring, because
nothing it extracts is ever scored; tuning a parser after seeing its effect on a score is
forbidden, describing text no score reads is a different act, and the separation is structural so
the two cannot be confused.


### Finding 11 — The removed parse asymmetry was inert on both frozen arms, for two different reasons, and the mechanism is now measured rather than assumed

**Motivation.** Finding 8 reported the removed `tags_anywhere`/`strict_tags` asymmetry as having no
measured effect, on the evidence that M0-Y's 2,300 attempts parse to 0 under both policies. That
evidence was sound but under-argued: **M0-Y emits no tags at all**, so a tag-policy axis is inert
there *by construction*. An inert result on an arm that cannot exercise the axis is not evidence
about the axis. The arm that does emit tags — M0-HSY — had not been tested.

**Method.** All 50 M0-HSY precondition attempts re-parsed under both model-side policies, with a
**positive control**: a completion carrying properly closed tags surrounded by prose, which is
exactly the case the two policies are supposed to treat differently.

| | ok | dominant reasons |
|---|---|---|
| `strict_tags` | **2 / 50** | `unclosed_tag:hypothesis` 41, `unclosed_tag:product` 7 |
| `tags_anywhere` | **2 / 50** | identical |
| **control** (closed tags + prose), `strict_tags` | **rejected** | `text_outside_tags` |
| **control** (closed tags + prose), `tags_anywhere` | **accepted** | — |

**Result.** `tags_anywhere` relaxes **position** (text outside the tags), not **closure**. M0-HSY
fails on closure, which neither policy relaxes; M0-Y emits no tags at all. **So the asymmetry was
inert on both frozen arms, for two different reasons, and neither reason generalises.** On a model
that emitted closed tags in loose positions it would have mattered a great deal — the fix was
necessary, it simply did not move these numbers.

**The control is the load-bearing part.** Without it, "identical under both policies" is
indistinguishable from "the two policies are the same thing", which would have made the whole
asymmetry a non-issue rather than a live defect that happened not to bite. The control shows the
test could have detected a difference and did not.

**A defect in the measurement itself, caught only because the control made no sense.** The first
probe called `parse_completion(text, 'M2', ...)`, and the signature takes a **sequence of expected
field names**, so the string `'M2'` was iterated as `['M','2']`. Every attempt returned
`ParsePolicyError: no marker is defined for field(s) ['M','2']` — **50/50 under both policies, a
clean, plausible, entirely fabricated result that was one message away from being reported.** It
was caught because the positive control returned the same error, which it could not legitimately
do. A probe that fails identically on every input, including inputs designed to differ, is
reporting on itself rather than on the data.

**This is the third instance in one day of the same thing** (see Appendix: the partly-vacuous
fixture, the size-proxy assertion, and infer-owner's own probe defect in a single test). The
pattern is not ignorance of the failure mode — it was named and guarded against hours earlier in
each case. **The knowledge does not transfer into the moment of writing the probe.** What catches
it is mechanical: include a case that MUST differ, and treat a uniform result across it as a
defect in the instrument until proven otherwise.

**Correction to a claim made earlier today.** `test_train_loop_runs_logs_and_reduces_loss_on_one_record`
was reported here and to train-owner as **flaky**. It is not. Train-owner measured 13/13 passes on
HEAD with a **34σ margin** on the loss assertion across 10 torch seeds, and identified the real
cause as **cross-file version skew**: the test asserts `accum_budget` / `realized_optimizer_steps`,
which `trainer.py` emits only since `df67f7e`/`3f6e742`, while the test-side assertion arrived in
`007ba08`. An older `trainer.py` against the newer test fails **deterministically** with a bare
`KeyError`. The observation ("fails clean, passes with my changes") was correct and the inference
from it was wrong: it indicated a working copy holding **both halves of a pair that must move
together**, not nondeterminism. Two observations differing is not evidence of randomness.

### Finding 12 — The product-leak check had never executed, and its first run flagged a matched pair

**Context.** DrugAssist Mode A (parent only, 48-parent panel) was already complete, scored and
checkpoint-pinned at 48 × 50 = 2,400 attempts before this work began, and was **not** re-run; a
regeneration would have produced a different seed-run requiring reconciliation against the shipped
file. The gap was **Mode B**, goal-conditioned on the E1Dev panel — the only LM baseline absent
from the mode-B table (mol2mol 12/46, M0-Y 0/46, rules 0/46). **Mode A and Mode B are never
pooled**, so nothing held could stand in for it.

**Prompt-template procedure, binding and followed.** The template was committed and hashed
**before a single attempt generated**, not before scoring. One template, no variants; a weak
result is the result. A second template would be a declared second condition with both shipped,
never a replacement — *a baseline's prompt chosen after seeing its score is not a baseline, and
the asymmetry would run in our favour.*

**There was nothing to author, which is the strongest available answer to the fairness concern.**
`build_messages` already renders mode B generically and refuses mode B without a goal, so
DrugAssist receives **exactly the prompt every other goal-conditioned arm receives**. No
model-specific phrasing, no per-baseline knob, no examples or hints. The objective passes through
`e1dev.prompt_inputs(goal_aware=True)` unmodified — the same boundary accessor Mol2Mol uses, so
"what the model saw" is a property of the code rather than a claim. All 46 rendered prompts are
hashed in `data/baselines/DRUGASSIST_MODEB_TEMPLATE.json`: **46 distinct of 46**.

**The finding: `assert_prompt_clean`'s product-leak loop has never run on a shipped prompt.**
`forbidden_substrings` defaults to `()` and **no production caller anywhere supplies one** (call
graph audited independently by the inference owner across `src/`, `experiments/`, `scripts/`,
`bin/`: zero call sites; supplied only in two test files). The default propagates through three
layers — `run_query(**kw)` → `build_prompt(..., ())` → `assert_prompt_clean(..., ())`. Of the
function's three parts, the empty-prompt refusal and the **hardcoded bibliographic-marker loop**
are live and always were; the **product loop has never executed a comparison**.

The docstring reads: *"Callers pass the reference products for the query's paper."* **It asserts a
caller behaviour that no caller exhibits.** A reader asking whether a product-leak check exists
finds the function, finds that sentence, and stops — exactly as `STATUS.md` stopped the next
reader on the parse asymmetry. The sentence is not false as a statement of intent, which is what
makes it hold.

Fixing the API requires touching every call site and was not done at this hour in a shared file.
**This run supplies the list itself, so the check is live here: 294 reference strings compared
across 46 prompts.**

**Its first execution flagged one query, and the flag is a FALSE POSITIVE with a principled cause.**

```
PARENT     CCOc1cc(-c2c(C)noc2C)cc(C(O)c2ccccc2)c1     ethoxy
REFERENCE   COc1cc(-c2c(C)noc2C)cc(C(O)c2ccccc2)c1     methoxy
same molecule: False        reference is a substructure: True
```

The edit is ethyl→methyl, so **the product's SMILES is the parent's string minus its first
character**. Different molecules, a legitimate matched pair, and the parent is legitimately in the
prompt. **A matched-pair product can be a textual substring of its own parent** — inherent to MMP
panels, not a disclosure. Refusing would have dropped a query and changed the denominator, which
is the over-refusal defect. **Exempted only where the string is contained in the parent, recorded
with its reason, never silently dropped**; any other occurrence still refuses.

Separately and independently: **0 of 46 objectives carry a reference product or any parsable
SMILES-like token**, with a positive control confirming the probe fires. The curated free text —
what the check was actually designed to protect — is clean.

**Mode B now refuses to run without `--scoring-only`, and refuses if it builds zero forbidden
strings**, because an empty list is precisely the silent no-op this closes.

**DrugAssist diversity, measured on the shipped Mode A stream and belonging in the collapse table
rather than in DrugAssist's own row:**

| arm | distinct products per query | budget |
|---|---|---|
| **DrugAssist** | **min 3 / median 14 / max 29** | 50 |
| M0-Y | ~26 median | 50 |
| M0-HSY | 25 / 25 | 25 |

**A model built specifically for molecular editing is the least diverse thing measured.**

**A false defect nearly reported on the Mode A stream.** A first gate run showed `parsed = 0 /
2400`, which reads as a dead parse. **`status` lives in `predictions.jsonl`, not
`raw_log.jsonl`** — the wrong file had been read. The authoritative file gives ok 1,921 / invalid
479. Caught because a clean 0 against 2,400 rows of real generated text is the uniform result the
reachability rule says to distrust.


### Finding 13 — Only one baseline clears the do-nothing null, and MaxTan cannot separate the rest

**Date**: 2026-12-26 · **Motivation**: a zero reported without a do-nothing column cannot
distinguish "the task is hard" from "the model is not doing the task". Approved retroactively
for every baseline by the integration owner. **Method**: rescored the STORED streams only —
no regeneration, no budget or parser touched — adding `parent_baseline_maxtan`, the maximum
Tanimoto of the UNCHANGED parent to the query's reference set, beside every Hit@50 and MaxTan
figure. **Sample**: 46 E1Dev queries, 295 direct references, k=50.
**Script**: `experiments/covalentformer/v9_3_1/add_parent_baseline_column.py`

| arm | Hit@50 | MaxTan median | parent median | beats parent |
|---|---|---|---|---|
| mol2mol + goal_blind | **12 / 46** | 0.737 | 0.717 | **25 / 46** |
| M0-Y `tier3_sole_candidate` | 6 / 46 | 0.703 | 0.717 | 20 / 46 |
| M0-Y `contract_strict` | 0 / 46 | 0.000 | 0.717 | 0 / 46 |
| frequent_edit | 0 / 46 | 0.630 | 0.717 | 5 / 46 |
| random_edit | 0 / 46 | 0.618 | 0.717 | 4 / 46 |
| DrugAssist mode B (19/46, partial) | 0 / 19 | 0.585 | 0.696 | 1 / 19 |

**Results.** *Mol2Mol is the only arm above the null*, and only barely: +0.020 median, 25 of 46
queries. **M0-Y `tier3` recovers 6 references while sitting BELOW the null on median MaxTan**
(0.703 vs 0.717) and beating the parent on only 20 of 46 — exact recovery and average proximity
disagree, and reporting either alone misrepresents the arm. The rule controls are below the null,
which strengthens rather than weakens them as controls. DrugAssist is furthest below.

**Interpretation.** The parent of a matched molecular pair is by construction highly similar to
its product, so **MaxTan ~0.717 is what an arm gets for returning its input unchanged**. Every
arm's MaxTan median falls in 0.585–0.737, a band centred on that null. **MaxTan therefore does
not separate arms at this scale and must not be used to rank them**; exact recovery (Hit@K) is
the only metric here with a meaningful floor. This retroactively weakens any comparison made on
MaxTan alone.

**`contract_strict`'s 0.000 is a parse artifact, not a chemistry result.** The parser rejects
every attempt, so U_K is empty and MaxTan is 0.0 by construction with `failure=True`. It must be
labelled as "nothing was scored", never as "the molecules were poor" — the two are
indistinguishable in the number and opposite in meaning.

**Limitations.** DrugAssist is 19 of 46 queries and those are the front of the query list, so a
position effect is not excluded; it will be rerun on the full panel. The parent baseline uses the
same Morgan r=2 / 2048-bit fingerprint as MaxTan, so it inherits any bias that representation
carries. Three rdkit versions were checked and produce byte-identical canonical forms and
Tanimoto values on this panel, so the scoring host is not a confound.

**Control.** A method filter matching no rows REFUSES rather than reporting 0/46 — the failure
this whole finding is about is a clean zero that reads as a result.

### Finding 14 — DrugAssist on the full E1Dev panel: a clean zero, below the do-nothing null

**Date**: 2026-12-26 · **Method**: DrugAssist-7B (`blazerye/DrugAssist-7B`, float16, V100, batch 1),
Mode B goal-conditioned, 46 E1Dev queries × 50 attempts = 2,300 scheduled and 2,300 delivered.
Scored with `add_parent_baseline_column.py`; positive control verified before reporting
(planting a true reference into an attempt stream yields `exact_identity=True`, `value=1.0`).

| set | n | Hit@50 | MaxTan median | parent median | beats parent |
|---|---|---|---|---|---|
| **full panel** | 46 | **0 / 46** | 0.589 | 0.717 | **2 / 46** |
| the 19 reported partial | 19 | 0 / 19 | 0.585 | 0.696 | 1 / 19 |
| the 27 unseen at that time | 27 | 0 / 27 | 0.592 | 0.722 | 1 / 27 |

**The partial held exactly.** The 19 queries' attempt streams are byte-identical between the
partial and full files, and the 27 queries not yet generated when the partial was reported are
statistically indistinguishable from them. **No query-position effect**; the caution attached to
the partial was appropriate and turned out unnecessary, which is the right order.

**Result.** 0 exact recoveries of 46. Median MaxTan 0.589 against a do-nothing null of 0.717,
beating the unchanged parent on **2 of 46 queries**. Quality: `ok` 1,958 / 2,300 (85.1%),
`tier1_marker` 2,040, `hit_token_limit` 42 (1.8%), `backend_error` 0, U_K median 12 of 50.

**Interpretation.** DrugAssist is **below the echo-the-input null on this task**, matching the
covalent-programmes negative already in the record. Its dominant failure is using the output
marker correctly and then emitting a non-molecule; the quoted-SMILES hypothesis for that was
tested and refuted (6 of 90 quoted, 0 recoverable by stripping).

**Limitations.** Mode B only; never pooled with Mode A. Decoding is the shipped DrugAssist
configuration, not tuned here. The parent baseline uses the same Morgan r=2 / 2048-bit
fingerprint as MaxTan and inherits its biases.

**A defect this run exposed, recorded because the run completed and the record did not.**
Generation finished all 2,300 attempts and then the runner raised
`AttributeError: 'list' object has no attribute 'get'` while writing its run record:
`payload.get("source_manifest")` assumes `--queries` is the `export` subcommand's dict, but a
delivered panel is a bare LIST. **`predictions.jsonl`, `manifest.json` and the report were
never written, for work that had already succeeded** — the attempts survived only because they
are appended incrementally. Fixed via `_queries_provenance()`, which records an absent manifest
as absent with its reason for either shape, with a regression test over both. **A provenance
field must not be able to discard a finished run.**

**And the completion signal could not see it.** The launch wrapper exited 0 because `ssh` plus
`nohup` returns on launch, not on outcome, so "completed (exit code 0)" was reported for a run
whose final stage had crashed. The crash was found only by reading the remote log. **An exit
code from a detached launcher carries no information about the work it launched.**

### Finding 15 — The two stream files share no identifier, and a positional join silently mismatches

**Date**: 2026-12-26 · **Motivation**: four separate times tonight, across two agents, a probe
against a stream file returned a clean zero because it read the wrong one of the pair. Recording
the schema once rather than catching the same error a fifth time.

**The split.** A scored stream is two files of equal length, and **neither carries both
identifiers**:

| file | carries | lacks |
|---|---|---|
| `predictions.jsonl` | `query_id`, `attempt_index`, `status`, `product_smiles_raw` | `raw_text`, `attempt_uid`, `parse_reason`, `parse_tier` |
| `raw_log.jsonl` | `attempt_uid`, `raw_text`, `prompt`, `parse_tier`, `parse_reason`, `backend_error` | `query_id`, `attempt_index`, `status` |

**The join key is the parsed `attempt_uid`**, pipe-delimited as
`method|checkpoint|condition|seed|query_id|attempt_index` — query_id is field 4, index field 5.

**The trap, measured.** On the DrugAssist Mode B stream the two files hold **identical key sets
(2,300 each, set-equal) but are NOT in the same row order.** A positional join therefore returns
2,300 rows, raises nothing, and **pairs each prediction with a different attempt's raw text**.
Nothing in either file announces the reordering.

**The four instances this caused.** (1) `parsed = 0 / 2400` on the Mode A stream — `status` read
from `raw_log`. (2) The integration test paired `e2e_drugassist/raw_log.jsonl` against another
run's manifest; `raw_log` carries `query_id=None` on every row. (3) A probe for a `candidates`
key that the schema does not have, printing `0 of 0 = 0.0%`. (4) A backend gate run against
`predictions.jsonl` with `text_field="raw_text"`, reporting *"2,300 attempts and NOT ONE produced
generated text"* for a stream in which all 2,300 did.

**Interpretation.** Every one of the four produced a **clean, well-formed zero** rather than an
error, because asking a JSON row for a key it does not have is not an error. **The schema is the
control**: a field-name guess against this pair cannot fail loudly, so it must not be guessed.

**Verification of the rebuilt stream, with the join done correctly**: 2,300 attempts, 2,300 with
generated text, 1,958 parsed, 0 backend errors, `generated_nothing=False`. Backend gate PASSES.

### Finding 16 — A cputime-delta liveness check on the LAUNCHER reports a healthy run as dead

**Date**: 2026-12-26 · Raised as a possible stall on M0-HSY's last shard; **no stall existed**.
Recorded because the two instruments that manufactured it are both in active use.

**The sharded driver is a parent that spawns one worker per shard.** Measured on A100-A:

```
157168  elapsed 04:28:30  cputime 00:00:00  python   <- launcher, parent
175660  elapsed    34:49  cputime 00:34:53  python   <- worker, ~100% of one core
```

**A launcher accumulates no cputime, ever.** So a cputime-delta check against it returns
`00:00:00 -> 00:00:00` and reads as "not advancing" for the entire life of a perfectly healthy
run. `pgrep -x python | head -1` returns the LAUNCHER, because the parent is older and sorts
first — so the obvious way to find "the python process" finds precisely the wrong one.
**Select the worker by nonzero cputime or by ppid, never by `head -1`.** This is the third
process-selection error tonight to produce a confident wrong answer about liveness, after
`pgrep -f` self-matching the ssh command carrying its own pattern.

**The second bad instrument, which supplied the motive.** A probe counting
`len(d.get("results", d))` on `shard_NN/infer_M2.json` reported **"queries=20"** for every
shard. The file is a dict whose top-level keys are configuration fields -- `absent_fields`,
`budget_k`, `decoder`, `decoding_fingerprint`, ... -- so the 20 was **the number of metadata
keys**, not a query count. On that number the last shard of a 46-query panel looked like it
held 20 queries and should finish fastest; it was the premise of the whole alarm, and it
measured nothing of the kind. `len()` of the wrong container is not an error either.

**What the evidence next to the conclusion showed.** The run log printed shard_05 loading all
579 weight shards to 100% four lines below my own probe's "advancing: NO". **The contradiction
between the two is what caught it** -- not either reading alone.

**Actual state**: shard_05 started 00:47:11 UTC, 35 min elapsed at the check against 43-47 min
for each prior shard. On schedule, nothing wrong, no action taken.

### Finding 17 — M0-HSY completes the E1Dev panel, and the binding constraint is not the same for every arm

**Date**: 2026-12-26 · Generation 21:43–01:29 UTC in 6 query shards, merged under the
`46 x 50 = 2300` invariant, which refuses a short merge rather than reporting a clean small number.

**The panel, with the do-nothing null beside every arm.** The null is the parent itself: an MMP
parent is by construction similar to its product, so **0.717 is what an arm earns for returning
its input**, and MaxTan cannot rank arms at this scale -- every median falls in 0.589–0.750
around that null. Hit@K is the discriminating column.

| arm | Hit@50 | MaxTan med | parent med | beats parent | U_K med |
|---|---|---|---|---|---|
| mol2mol + goal_blind | **12/46** | 0.737 | 0.717 | 25/46 | — |
| **M0-HSY tier3 (frozen, M2/384)** | **11/46** | **0.750** | 0.717 | **27/46** | **33/50** |
| M0-Y tier3 (frozen, M1/192) | 6/46 | 0.703 | 0.717 | 20/46 | — |
| DrugAssist Mode B | 0/46 | 0.589 | 0.717 | 2/46 | 12/50 |
| frequent_edit | 0/46 | 0.630 | 0.717 | 5/46 | — |
| random_edit | 0/46 | 0.618 | 0.717 | 4/46 | — |
| M0-HSY / M0-Y contract_strict | 0/46 | 0.000 | 0.717 | 0/46 | 0/50 |

**A frozen arm lands within one hit of mol2mol, and beats the null on MORE queries than mol2mol
does** (27/46 against 25/46). No training; the backbone alone.

**The arms are not failing for the same reason, which the Hit column alone hides.**

```
                        parseable/query        U_K (unique, non-parent)      parent copies
M0-HSY tier3            med 47 of 50           med 33 of 50   <20 on  3/46   med 3
DrugAssist Mode B       med 45 of 50           med 12 of 50   <20 on 42/46   med 7
```

Both parse at ~46 of 50. **DrugAssist's failure is COLLAPSE -- it converts a full budget into 12
distinct non-parent molecules; M0-HSY converts a comparable budget into 33.** Reporting Hit@50
alone would credit both arms with the same denominator while they explored chemistry 2.75x apart.
**Hit@50 is reported with U_K beside it, always.**

**M0-HSY vs M0-Y is CONFOUNDED and must not be read as arm quality.** M0-HSY is task M2 at 384
new tokens; M0-Y is task M1 at 192. The 11-vs-6 gap carries task and token budget together with
the arm, and nothing here separates them.

**contract_strict is not a chemistry number, and it measures CLOSURE rather than production.**
*(Corrected 2026-12-26; the superseded figure is in Appendix B.)* The frozen arm **does** emit the
contract's tags -- a product tag is present in **98.4% of attempts** (2,263 of 2,300; team-lead
measured 2,271 with a slightly wider pattern, same conclusion). What fails is termination:

```
unclosed_tag:hypothesis   1597   69.4%
unclosed_tag:product       546   23.7%
None (parsed)              145    6.3%
unparseable                  7    0.3%
missing_tag:strategy         3    0.1%     <- missing tags are 0.1%, not the story
unclosed_tag:strategy        2    0.1%
```

**93.3% of attempts fail on an UNCLOSED tag and 0.1% on a missing one.** So the frozen model has
the contract's vocabulary and lacks its syntax: it opens the full M2-shaped structure and
abandons it. `contract_strict` therefore measures whether training installs **tag closure**, not
whether it installs the output contract. These are different statements about what training
buys, and only the second is supported: *the frozen model knows the format and cannot terminate
it.*

**Our own decoding budget is ruled out as the cause, measured rather than assumed.** The
artifact's `truncated_but_parsed_note` predicts exactly this shape if the budget cut completions
before their closing tag, and the precedence rule would then charge these rows to our decoding
policy rather than to the method:

```
resolved_max_new_tokens 384
unclosed_tag attempts 2145, of which hit_token_limit TRUE: 9  (0.4%)
-> stopped on its own with tags open: 2,136
```

**Nine.** The condition the precedence rule turns on was tested and does not apply, so these rows
are correctly charged to the method. The M1/M2 prompts are identical for frozen and trained arms
and neither mentions the tag, so the frozen-vs-trained gap is attributable to training. It is a
real finding and it must never appear in a table that reads as design ability. **M2 − M1 is
unaffected: both arms are trained.**

Merged stream sha256 `b02b8188…`; shard sizes [8,8,8,8,8,6]; the partition is by QUERY, so an
incomplete run is missing whole queries rather than partial attempt sets.


---

## Appendix B — corrected numbers, preserved

**"The frozen arm emits the product tag once in 2,300 attempts"** (Finding 17, as first written
2026-12-26). **Wrong by roughly 2,263x.** The tag is present in 98.4% of attempts; what fails is
closure, not production. Corrected the same night by team-lead, who measured tag presence
directly from `raw_text`; confirmed independently here before the correction was written.

**Where the wrong number came from, because the mechanism matters more than the number.** The
`contract_strict` scoring run printed `tiers={'none': 2299, 'tier1_marker': 1}` and I read
`tier1_marker: 1` as "the marker appeared once". It is the count of attempts **PARSED AT** tier 1,
not the count of attempts **CONTAINING** a marker. A tag can be present and still fail to parse --
which is precisely what 2,145 unclosed tags are.

**The general form, and it is the fourth instance tonight:** *a count of what the instrument
ACCEPTED is not a count of what is PRESENT.* Compare the metadata-key count read as a query count,
the `status` field read from the file that does not carry it, and the backend gate reporting
"NOT ONE produced generated text" for a stream in which all 2,300 did. **In every case the wrong
reading was a well-formed number that needed no error to produce.**

**Why the correction strengthens the claim rather than weakening it.** "The frozen model does not
know the format" and "the frozen model knows the format and cannot terminate it" are different
statements about what training buys. The first is a vaguer and less interesting claim, and it is
the one the wrong number supported.

### Finding 18 — M1's MaxTan is NOT above the null, and M2 describes edits it does not make

**Date**: 2026-12-26 · Two questions answered as tests rather than tabulated.

**Q1: is M1's median MaxTan of 0.7595 a meaningful improvement?** **No.** Paired per-query,
Wilcoxon signed-rank, K=50:

| contrast | n | median paired diff | wins / losses / ties | p |
|---|---|---|---|---|
| M1 step27 vs parent null | 46 | **+0.0065** | 24 / 18 / 4 | **0.083 — not significant** |
| M1 step27 vs M0-HSY frozen | 46 | **+0.0000** | **16 / 19** / 11 | 0.287 — not significant |
| M0-HSY frozen vs parent null | 46 | +0.0159 | 27 / 17 / 2 | **0.027 — significant** |

**The marginal medians say M1 (0.7595) beats the frozen arm (0.7501); the paired difference is
exactly 0.0000 and M1 LOSES on more queries than it wins.** That is the clearest demonstration
this project has of why an unpaired column cannot rank arms. **M1's 0.04 gap over the null is not
a meaningful improvement**, and the only arm significantly above the do-nothing baseline is the
**frozen** one.

**Q2: why does parent copying rise from 4.3% to 9.3% in M2?** The diagnostic case is real:

```
                         parseable   parent copies   ... whose reasoning DESCRIBES AN EDIT
M1 step27 (46 queries)      2132      72  (3.4%)      0   (0.0% of copies)
M2 step54 (32 queries)      1505     149  (9.9%)     44  (29.5% of copies)
```

**29.5% of M2's parent copies carry a rationale that explicitly describes an edit while the
emitted product is the unchanged parent.** Verbatim: *"Replace the aniline ring with a
bioisosteric ring nitrogen"* — product returned: the parent. **The rationale and the molecule are
decoupled**, which matters more than the copy rate, and is independent confirmation in the v9.3
arms of the earlier `rationale_molecule_independent` result.

**The confound, which must travel with the 0:** **M1 emits no reasoning at all** — its completions
are `<product>…</product>` and nothing else — so it is structurally incapable of this failure.
**M1's 0 is not coherence, it is silence.** Only the M2 figure is a measurement of rationale /
molecule agreement.

**Episode repair is BLOCKED** (see Finding 18b): `matched_core_dev_v1.jsonl` is absent from this
checkout and **only 1 of 295 E1Dev `pair_uids` resolves** in any panel file present. `pair_uid`
formats match (16-hex) and E1Dev's 46 papers have **zero** overlap with `matched_core_train_v3`,
which is correct for a held-out panel and confirms the probe rather than the absence being an
artifact of a bad join.

### Finding 19 — Episode repair, and closure is not validity

**Date**: 2026-12-26 · `matched_core_dev_v1.jsonl` restored (584 rows, sha `b348436e36c23956`,
584 non-null episode ids, 64 episodes, 57 papers). **All 295 E1Dev `pair_uids` resolve, 100%.**

**The earlier conclusion is withdrawn.** "The reference table carries no episode identity" was
wrong; the table *we built* carries none. `e1dev.py`'s `pair_rows()` constructs matched-subset
direct references and does not preserve episode membership, so `episode_uid` arrives
**present-and-None on all 295 rows** and an episode level built from it is empty. **The identity
is dropped in construction, not missing from the data.**

**CONTROL — the repair does not move the baseline:**

```
queries whose DIRECT set is identical after rebuild   46 of 46
total direct references, before / after              295 / 295
```

**Reference-set cardinality** (per query, parent removed): D min 1 / median 3 / max 27, total 295.
E min 1 / median 6 / max 53, total 426. P min 1 / median 6 / max 53, total 454. **No query is
empty at any level.** **S (series) is NOT built**: the authoritative panel has no series field, so
a series level would be manufactured, and an invented reference set is worse than an absent one.

**Incremental recovery, eval_permissive:**

| | M1 step27 | M0-HSY frozen |
|---|---|---|
| K=50 direct | 7/46 | **11/46** |
| K=50 episode | 8/46 | 11/46 |
| K=50 paper | 8/46 | 11/46 |
| recall@50 direct | 0.0767 | **0.1544** |

Episode adds **+1** hit for M1 and **0** for M0-HSY. **The frozen arm outscores the trained M1 at
every K and every level, with 2x the direct recall.** (Confounded: M0-HSY is task M2 at 384 tokens
against M1's task M1 at 192. And M0-HSY's 11 is the unattributed figure; 10 under product-block
attribution.)

**Closure is not validity — the 2x2 the marginal rates hid:**

```
                     valid mol   no valid mol    closure rate
M1 step27   closed       2137         152           99.5%
            unclosed        0          11
M2 step54   closed       1506          90           99.8%
            unclosed        0           4
M0-HSY      closed        326          16           14.9%
            unclosed     1833         125
```

**M1's "92.7% contract met" was closure AND validity collapsed into one rate; its closure alone is
99.5%, and 152 closed tags contain no valid molecule.** A closed tag does not imply a valid
molecule, and the marginals (92.7% / 0.927) could not distinguish that from agreement.

**And the frozen arm's recovery is almost entirely from truncated text: 1,833 of its 2,159
permissive acceptances carry a valid molecule inside an UNCLOSED tag**, against 0 for both trained
arms. So M0-HSY's hits rest on molecules read from completions that never closed their product
block — the same structure that put 1 of its 11 hits in reasoning prose.

**First version of this 2x2 was wrong and is recorded in Appendix B**: validity was read from the
generation parser, which never extracts from an unclosed tag, making the "unclosed and valid" cell
**0 by construction**. A structural zero in the exact cell the 2x2 was built to expose.

**Appendix B, second entry — the 2x2 with a structural zero** (Finding 19, first version,
2026-12-26). Validity was taken from the generation artifact's `product_canonical`, which is
populated only when the GENERATION parser succeeded, and that parser never extracts from an
unclosed tag. So the "tag not closed AND valid molecule" cell read **0 for all three arms** --
by construction, not by measurement -- and that cell is the entire point of the 2x2. Corrected by
assessing validity from an independent permissive parse, after which the cell reads 1,833 for the
frozen arm and 0 for both trained arms, which is the actual finding.

### Finding 20 — The frozen arm's lead exists only under a policy that forgives its own failure

**Date**: 2026-12-26 · **This RETRACTS Finding 19's "the frozen arm outscores the trained arms".**
team-lead predicted the mechanism from the 2x2 and asked for the test before either figure shipped.

**Hit@K (direct) and recall, every arm, BOTH policies, same 46 queries:**

| arm | policy | H@1 | H@5 | H@10 | H@25 | H@50 | rec@50 |
|---|---|---|---|---|---|---|---|
| M1 step27 (trained, M1/192) | contract | 0/46 | 1/46 | 2/46 | 6/46 | **7/46** | 0.0767 |
| M1 step27 | permissive | 0/46 | 1/46 | 2/46 | 6/46 | **7/46** | 0.0767 |
| M0-Y frozen (**matched**, M1/192) | contract | 0/46 | 0/46 | 0/46 | 0/46 | **0/46** | 0.0000 |
| M0-Y frozen | permissive | 1/46 | 2/46 | 5/46 | 6/46 | **6/46** | 0.0628 |
| M2 step54 (trained, M2/384) | contract | 1/32 | 2/32 | 2/32 | 2/32 | **3/32** | 0.0750 |
| M2 step54 | permissive | 1/32 | 2/32 | 2/32 | 2/32 | **3/32** | 0.0750 |
| M0-HSY frozen (M2/384) | contract | 0/46 | 0/46 | 0/46 | 0/46 | **1/46** | 0.0217 |
| M0-HSY frozen | permissive | 1/46 | 4/46 | 6/46 | 6/46 | **11/46** | 0.1544 |

**The trained arms are IDENTICAL under both policies.** M1 is 7/46 either way, M2 is 3/32 either
way, to the last query at every K. **Permissive recovery gains them nothing, because they close
their tags** (99.5% / 99.8%).

**The frozen arms collapse under the contract parser.** M0-HSY **11/46 -> 1/46**, M0-Y
**6/46 -> 0/46**; recall 0.1544 -> 0.0217 and 0.0628 -> 0.0000.

**So the frozen arm leads only under a policy that forgives the exact failure it exhibits**: 14.9%
closure, with 1,833 of its 2,159 acceptances recovered from completions that never closed a
product block. **Under the real contract, training wins decisively** — and the matched pair, which
removes task and token-budget confounds, is the cleanest statement available:

```
MATCHED (both M1 prompt, 192 tokens)    contract     permissive
  M1 step27   trained                    7/46          7/46
  M0-Y        frozen control             0/46          6/46
```

**Training's measurable benefit on this panel is that it produces a parseable contract at all.**
Under recovery the two are nearly tied (7 vs 6); under the contract the frozen control scores
nothing.

**Consequence for Finding 18 (Q1).** The MaxTan paired test was computed under the permissive
policy, so the frozen arm's significance against the null (p=0.027) also rests on those 1,833
recovered molecules. **That result is policy-dependent in the same way and must not be quoted as
a property of the model.** The finding that survives unchanged is the methodological one: the
marginal medians ranked M1 above M0-HSY while the paired difference was exactly 0.0000.

**Reporting rule adopted:** M1-vs-M0-Y is the **matched** result and leads; M1-vs-M0-HSY is a
**cross-task** comparison with both confounds named (task and token budget), and must not lead
merely because it is more striking.

### Finding 21 — The paired MaxTan test under the contract policy, with the policy in the cell

**Date**: 2026-12-26 · Closes the question Finding 18's permissive-only test left open.

**Paired Wilcoxon vs the do-nothing null, K=50, same 46 queries:**

| arm | policy | n | median arm | median null | W/L/T | p |
|---|---|---|---|---|---|---|
| M1 step27 trained | **contract** | 46 | 0.7595 | 0.7169 | 24/18/4 | 0.0833 |
| M1 step27 trained | **permissive** | 46 | 0.7595 | 0.7169 | 24/18/4 | 0.0833 |
| M0-Y frozen (matched) | **contract** | 46 | 0.0000 | 0.7169 | 0/46/0 | <0.0001 |
| M0-Y frozen (matched) | **permissive** | 46 | 0.7025 | 0.7169 | 20/23/3 | 0.7627 |
| M0-HSY frozen | **contract** | 46 | 0.5193 | 0.7169 | 8/37/1 | <0.0001 |
| M0-HSY frozen | **permissive** | 46 | 0.7501 | 0.7169 | 27/17/2 | 0.0266 |

**Arm vs arm, queries where both are scored:**

| policy | contrast | n | median diff | W/L/T | p |
|---|---|---|---|---|---|
| contract | M1 vs M0-Y | 46 | +0.7595 | **46/0/0** | <0.0001 |
| contract | M1 vs M0-HSY | 46 | +0.1462 | 38/6/2 | <0.0001 |
| permissive | M1 vs M0-Y | 46 | +0.0061 | 24/12/10 | 0.0928 |
| permissive | M1 vs M0-HSY | 46 | +0.0000 | 16/19/11 | 0.2870 |

**M1's comparison against the null is IDENTICAL under both policies** — 0.7595, 24/18/4, p=0.0833,
to four decimals. **An arm whose statistic does not move when the parser changes is reporting a
property of the model; an arm whose statistic moves from p=0.76 to p<0.0001 is reporting a
property of the parser.** The identity is the control, not a redundancy.

**AND THE NUMBER THAT STOPS THIS BEING A CHEMISTRY RESULT.** Under the contract policy:

```
                       queries with >=1 molecule   queries with NONE   molecules total
M1 step27 trained               46/46                    0/46               2132
M0-Y frozen (matched)            0/46                   46/46                  0
M0-HSY frozen                   35/46                   11/46                145
```

**M0-Y produced ZERO molecules on all 46 queries.** So its median of 0.0000 and its 0/46 loss
record against the null are **not poor chemistry — they are 46 queries of silence**, and
`max_tan_at_k` returning 0.0 rather than None for an empty stream is the same
`contract_strict 0.000` object this project has now hit three times: **a number that cannot
separate "the molecules were poor" from "nothing was scored."**

**So "M1 beats M0-Y 46/0 under the contract" must be read as "M1 produces a scorable output and
M0-Y does not."** It is an OUTPUT-FORMAT result, which is weaker than and different from a
chemistry result. The earlier error in this project was reading a contract metric as a chemistry
metric; this is the same error available in the opposite direction, and it must not be taken.

The only contrast here resting on real molecules on both sides is **M1 vs M0-HSY under contract**
(38/6/2, p<0.0001) — and even there M0-HSY contributes **145 molecules against M1's 2,132**.

### Finding 22 — Backticks in a `-m` commit message are command substitution

**Date**: 2026-12-26 · Minor, but it silently removed content from the permanent record.

Commit `04403ab` was written with `git commit -m "... \`scored\` is \`not na\` ..."`. In zsh,
backticks inside a double-quoted string are **command substitution**, so the shell ran `scored`
and `not na` as commands and spliced their (empty) output into the message. The commit reads:

```
The real defect is narrower:  is , so a FAILURE counts as scored, ...
```

Two commands "not found" were printed, among expected pytest output, and the commit succeeded.
**The corrected sentence**: *the real defect is narrower: `scored` is `not na`, so a FAILURE
counts as scored, which is right for the macro mean and wrong for a paired test.*

**It is not amended, because `04403ab` was already pushed and amending it would require a
force-push, which this project prohibits without exception.** A follow-up correction in the
record is the cheaper and safer repair.

**Why it did not happen on the other 20 commits tonight:** they used `git commit -F MSG`, reading
the message from a file, where no shell expansion occurs. The one commit that used `-m` with
markdown-style backticks is the one that lost text. **Use `-F` for any message containing
backticks, `$`, or `!`.**

### Finding 23 — The paired table with its population stated, and a halved effect size

**Date**: 2026-12-26 · Finding 21's arm-vs-arm rows are **superseded** by these. Recomputed
through `paired_measured()`, which excludes queries where either arm produced no molecule and
reports how many it excluded.

| policy | contrast | n_paired | excl: b produced nothing | median diff | p |
|---|---|---|---|---|---|
| contract | M1 vs **M0-Y (matched)** | **0** | **46** | — | **NO POPULATION** |
| contract | M1 vs M0-HSY | **35** | 11 | **+0.0784** | <0.0001 |
| permissive | M1 vs M0-Y (matched) | 46 | 0 | +0.0061 | 0.0928 |
| permissive | M1 vs M0-HSY | 46 | 0 | +0.0000 | 0.2870 |

**The matched contract row has no population.** M0-Y produced no molecule on all 46 queries, so
there is nothing to pair. **The p<0.0001 previously reported for it is withdrawn entirely** — not
reported as significant-with-a-caveat, but as a test that cannot be run. A statistic over 46
absences is not a weak result, it is not a result.

**And the surviving contrast shrank by nearly half.** M1 vs M0-HSY under contract was reported as
**n=46, median diff +0.1462**; with the 11 produced-nothing queries excluded it is **n=35, median
diff +0.0784**. The earlier figure was inflated by 11 queries where M0-HSY was scored 0.0 for
silence and M1 was credited the whole distance. **Charging silence as maximal dissimilarity does
not just add noise — it inflates the effect size of whichever arm did produce something.**

It remains significant on the 35 queries where both produced molecules, and it remains thin:
**M0-HSY contributes 145 molecules against M1's 2,132.**

**Both permissive rows are unchanged**, because no attempt fails under sole-candidate recovery —
which is the same parser-invariance that makes the trained arms' rows identical across policies.

### Finding 24 — M2's rationale usually matches its molecule; the examples needed a median, not a tail

**Date**: 2026-12-26 · Corrects the impression Finding 18's 29.5% leaves on its own.

**Read the other way round, the rate is reassuring:**

```
M2 attempts whose reasoning describes an edit        661
  ... and the product DIFFERS from the parent        617   93.3%
  ... and the product IS the parent                   44    6.7%
```

So **93.3% of edit-describing attempts actually changed the molecule.** Finding 18's "29.5% of
parent copies carry an edit-describing rationale" is true and is a different denominator: parent
copies are the rare event, and most of them are not accompanied by a described edit. **Quoting
only the 29.5% implies the model never coheres, which these data do not support.**

**Tanimoto(product, parent) over the 617:** min 0.110 / p25 0.604 / **median 0.771** / p75 0.898 /
max 1.000.

**Both tails are degenerate, in opposite ways, and neither is a usable example:**

- **High tail:** 4 of 617 sit at Tanimoto 1.000 — different canonical SMILES that the RDKit
  fingerprint cannot distinguish. **My first attempt at "the stated edit was made" sorted
  DESCENDING and therefore selected exactly those 4 of 617**, presenting fingerprint-identical
  pairs as the coherent case. Second sort-order error of the session, same shape as the
  quoted-candidate sample earlier.
- **Low tail:** at 0.110 the model emitted a *fragment*, not an edit — "explore substitutions at
  the 3- and 4-positions" returning `Cc1ccc(C2CC2)cc1` from
  `Cc1ccc(SCC(=O)N2CCOCC2)cc1`. Coherent as text, degenerate as chemistry.

**The representative case is the median**, and it is genuinely coherent:

```
query e1_0dff5138a39ad4fe   Tanimoto 0.771
  hypothesis: a bidentate interaction of a ligand with the hydroxyl of Ser212 could raise
              affinity for the allosteric site
  strategy  : Add a group through the free amide nitrogen
  parent    : O=C(NOC[C@H](O)CO)c1oc2ccncc2c1Nc1ccc(I)cc1F
  product   : O=C(CO[C@H](CO)CNC(=O)c1oc2ccncc2c1Nc1ccc(I)cc1F)Nc1ccc(I)cc1F
```

**And the incoherent case, for contrast:**

```
query e1_573ea9bf6ff32dfc
  hypothesis: reduce the potential for oxidative metabolism at the aniline ring by bioisosterism
  strategy  : Replace the aniline ring with a bioisosteric ring nitrogen
  product   : Cn1ccc2cc3c(cc21)CCN3C(=O)Nc1cccnc1    -- identical to the parent
```

**Lesson for the packet:** an example chosen from a sorted tail is an example chosen for being
extreme. **Quote the median case and state the distribution beside it**, or the reader calibrates
on the rarest 0.6% of the data.

### Finding 25 — The arm ranking reverses with K, and scaffold retention inverts the story

**Date**: 2026-12-26 · `experiments/covalentformer/v9_3_1/widened_k_table.py`, common set = **46 of
46 queries for all three arms**. Every paired row carries its population.

**Widened-K paired, M1 against its two frozen controls:**

```
policy      contrast                K  n_pair  excl_b_none  med diff      p
contract    M1 vs M0-Y MATCHED    all       0           46        --  NO POPULATION
contract    M1 vs M0-HSY            1       2           44   +0.0054   1.0000
contract    M1 vs M0-HSY            5      14           32   +0.0698   0.0134*
contract    M1 vs M0-HSY           10      17           29   +0.0789   0.0084*
contract    M1 vs M0-HSY           25      26           20   +0.1277   0.0002*
contract    M1 vs M0-HSY           50      35           11   +0.0784   0.0000*
permissive  M1 vs M0-Y MATCHED      1      43            1   -0.0633   0.0436*
permissive  M1 vs M0-Y MATCHED      5      46            0   -0.0201   0.1667
permissive  M1 vs M0-Y MATCHED     50      46            0   +0.0061   0.0928
permissive  M1 vs M0-HSY            1      37            7   -0.0758   0.2580
permissive  M1 vs M0-HSY           50      46            0   +0.0000   0.2870
```

**THE TRAINED ARM LOSES AT K=1 AND IT IS SIGNIFICANT.** Under the permissive policy M1 is
**0.0633 BELOW its matched frozen control at K=1, p=0.0436** — the only significant result
anywhere in the matched contrast, and it runs against the trained arm. By K=50 the same contrast
is +0.0061 at p=0.0928. **The ranking depends on the budget, so reporting a single K is a choice
that must be declared rather than a neutral summary.** Our headline K=50 happens to be the one
where M1 looks best.

**The contract effect is NOT monotone in K** — +0.0698 at K=5, peaking +0.1277 at K=25, falling to
+0.0784 at K=50. **The population changes at every K** (32 excluded at K=5, 11 at K=50), so the
K=25 peak is not a real optimum and must not be quoted as one. An effect size and its denominator
move together here; neither column is interpretable without the other.

**Per-arm descriptive columns, K=50, common set:**

| arm | policy | unique mols | parent copies | scaffold retention | internal diversity | U_K med |
|---|---|---|---|---|---|---|
| M1 step27 | contract | 1688 | 72 | **0.264** | **0.428** | 38 |
| M0-Y frozen | contract | **0** | 0 | n/a | n/a | 0 |
| M0-HSY frozen | contract | 133 | 0 | 0.489 | 0.318 | 2 |
| M1 step27 | permissive | 1688 | 72 | 0.264 | 0.428 | 38 |
| M0-Y frozen | permissive | 1039 | 72 | 0.346 | 0.319 | 24 |
| M0-HSY frozen | permissive | 1487 | 237 | 0.350 | 0.407 | 32 |

**M1 retains the parent scaffold LEAST — 0.264 against both frozen arms' ~0.35 — and is the most
internally diverse at 0.428.** So on the two columns MaxTan cannot supply, the trained arm is
doing *more* chemistry, not less: it changes scaffolds more often and explores a wider set. That
does not rescue the Hit@K result, but it is the first measurement in E1 where training shows a
clear, consistent advantage on something other than parseability.

**Scaffold retention must be read with the parent-copy column**, because returning the parent
retains the scaffold trivially. M0-HSY permissive has **237 parent copies against M1's 72** — more
than three times as many — so part of its higher retention is the input handed back.

**1,688 is UNIQUE non-parent molecules; the 2,132 quoted earlier is total accepted attempts.**
Different quantities, both correct, and the smaller one is the right denominator for a diversity
or retention rate.

**`eval_strict` is absent from this table by design.** See Finding 26.

### Finding 26 — `eval_strict` demoted to a diagnostic, with the proof measured

**Date**: 2026-12-26 · Documented in `src/sarsmith_eval/baselines/lm/parsing.py`. **Behaviour
deliberately unchanged.**

```
M1 step27, all 2300 attempts
  raw_text contains a CLOSED <product>...</product>   2289   99.5%
  accepted by eval_strict   (allow_tier3=False)          0    0.0%   tiers {'none': 2300}
  accepted by eval_permissive (allow_tier3=True)      2137   92.9%
  artifact status == ok                               2132
```

**An arm that closes its product tag on 99.5% of attempts scores exactly zero under
`eval_strict`**, with every one of the 2,300 attempts landing in tier `none`. `eval_strict`
accepts a TEXT marker of the LM-baseline format and never inspects the `<product>` tag, so it
returns ~0 for any tag-contract arm whatever that arm does.

**A metric a compliant arm fails is not a strict metric, it is the wrong instrument**, and its
zero carries no information about the arm. It is the project's recurring "cannot distinguish
nothing-was-scored from the-molecules-were-poor" object, this time inside a parser rather than a
metric or an empty glob.

**Correction to the figure as previously stated**: the closed-tag count is **2,289 of 2,300
(99.5%)**, not 2,300 of 2,300. The conclusion is unchanged and the measured number is the one to
quote.

**Historical values are preserved, not deleted** — M0-HSY's `contract_strict` 0/46 stays in the
record with the incompatibility stated beside it, because deleting it would hide the size of the
correction.

**The behaviour is not changed, on purpose.** Altering a parser after seeing its effect on the
arms' scores is tuning a parser to a result, which this project forbids. The fix is to stop using
it for tag-contract arms and to say why, not to make it more permissive.

### Finding 27 — The widened-K grid is a FAMILY, and three of my five asterisks were chance

**Date**: 2026-12-26 · Supersedes the significance marks in Finding 25. Flagged by team-lead on
the K=1 row; **recomputing it found two more.**

```
rows printed                 20
rows with NO population       5
tests actually performed     15
Bonferroni, all tests        alpha = 0.0033
Bonferroni, one 5-K family   alpha = 0.0100
expected nominal hits at .05  0.75
nominally significant at .05  5
```

| policy | contrast | K | p | n | verdict |
|---|---|---|---|---|---|
| contract | M1 vs M0-HSY | 5 | 0.0134 | 14 | **FAILS Bonferroni** |
| contract | M1 vs M0-HSY | 10 | 0.0084 | 17 | **FAILS Bonferroni** |
| contract | M1 vs M0-HSY | 25 | 0.0002 | 26 | SURVIVES |
| contract | M1 vs M0-HSY | 50 | 0.0000 | 35 | SURVIVES |
| permissive | M1 vs M0-Y matched | 1 | 0.0436 | 43 | **FAILS Bonferroni** |

**Three of the five asterisks I printed were chance hits, not one.** team-lead caught the K=1 row;
the contract K=5 and K=10 rows fail the same correction and I had reported both as significant.
**With 15 tests the expectation is 0.75 nominal hits at alpha 0.05, and the K=1 row is 0.75 hits.**

**The fix is in the instrument, not the prose.** `widened_k_table.py` no longer prints a bare
`p<0.05` asterisk: significance is marked only after the grid, against a family-wise threshold
computed from the tests actually performed, with the expected-hits figure printed beside the
count. **A bare asterisk over a K-grid marks chance by construction** — the script was manufacturing
the error, and a note in the write-up would have left it there for the next person.

**What survives on the K=1 row is the DIRECTION, because two independent controls agree:**

```
K=1  M1 vs M0-Y MATCHED   -0.0633  p=0.0436  n=43
K=1  M1 vs M0-HSY         -0.0758  p=0.2580  n=37
```

Same sign, neither significant. **A trend, stated as one.**

**The honest summary is the whole column, and it is stronger than either overclaim:**
−0.0633, −0.0201, −0.0066, +0.0000, +0.0061 across K=1…50, **significant at none of them.**
**M1 never significantly beats its matched frozen control at any budget, and the K=50 win was
never significant either.** The finding is *indistinguishability across the curve*.

**"The trained arm loses at K=1" is the same overclaim as our earlier ones with the sign flipped**,
and must not ship. Quoting one K without the curve selects on the outcome whether or not anyone
chose it for that reason: **report the curve.**

**Direction of error, for the record.** This is the first error of the day whose uncorrected
direction pointed at a *smaller* result rather than a larger one. Four toward a bigger claim and
one toward a smaller, all self-caught, which makes the systematic pull recorded earlier **a pull
in the ANALYSIS rather than a property of the data.**

### Finding 28 — M0-Y ran 47 minutes BEFORE the output contract existed

**Date**: 2026-12-26 · **Retracts the interpretation of every M1-vs-M0-Y comparison in Findings
21, 23, 25 and 27.** The numbers stand; what they measure does not.

The user asked for prompt-version disclosure on the matched control. The artifacts store **no
prompt and no prompt version** — 0 of 2,300 attempts carry a `prompt` field in all four arms, and
there is no `prompt_version`, `template` or source fingerprint anywhere in the metadata. So the
question was answered from the code trees and the file times instead.

```
runs/m0y/infer_M1.json          2026-12-25 19:39    <- the artifact we scored, sha fd20750206
src/sarsmith_model/tasks.py     2026-12-25 20:26    <- OUTPUT_CONTRACT_VERSION contract_v2
```

**The control ran 47 minutes before the contract was written.** Local sha of the file I scored
(`fd207502062668921f7681be`) matches `runs/m0y/infer_M1.json` exactly, so there is no ambiguity
about which run this is.

**What M0-Y actually emitted, measured on its 2,300 attempts:**

```
raw_text containing <product>        0   (0.0%)
BARE untagged but VALID SMILES    2219  (96.5%)
parsed under the contract policy     0
```

Its first outputs are bare SMILES: `CC(=O)OC(C)(C)C#CC(=O)[C@](C)(O)[C@H]1...`

**So M0-Y's 0/46 is not a model that cannot produce the output format. It is a model that was
never told the format, obeyed the instruction it was actually given, and was failed by a parser
expecting a tag the prompt never requested.** It produced valid chemistry in 96.5% of attempts.

**`tasks.py` already documents this defect and closes it**, which is how it was found — the
comment at line 95 describes "a frozen arm [that] obeyed 'Answer with the product only', emitted a
bare SMILES, and was failed for it", and states the consequence plainly: *"the comparison measured
whether training installs an unstated output contract, which is a fact about our pipeline and not
about chemistry."* **We reached that conclusion independently today and attributed it to
training; the code attributes it to a missing prompt line.** The code is right.

**Counting note:** the comment records 2,187 of 2,300 (95.1%) valid untagged SMILES; I measure
**2,219 (96.5%)**, taking the first whitespace-delimited token where the comment's author appears
to have required the whole completion to parse. **Same conclusion, different counting rule** —
stated with the pattern, as a presence count must be.

**What this costs, precisely.** "Training installs the output contract, 99.5% closure against the
frozen model's 14.9%" **survives for M0-HSY, which did run with a contract-bearing prompt, and
collapses for M0-Y, which did not.** The matched pair — same prompt family, same 192-token budget
— **was not matched on the prompt**, which is the one axis the comparison existed to hold fixed.
M1 vs M0-Y therefore measures a prompt difference plus a training difference, and the two are not
separable from these artifacts.

**The permissive-policy rows are the ones that remain interpretable**, because sole-candidate
recovery reads the bare SMILES the un-contracted prompt produced. Under that policy M1 vs M0-Y is
+0.0061 at K=50, p=0.0928, and the whole K-curve is non-significant — which was already the
honest reading.

**A matched control must be matched on the PROMPT, and prompt version must be stored in the
artifact.** Neither the arm nor the panel records it; this was recoverable only because one host
still held the tree and the file times, and A100-A is a SPOT instance that cannot be restarted
once lost.

### Finding 29 — Consolidated E1: mol2mol beats every trained arm, and nothing separates from it

**Date**: 2026-12-26 · `experiments/covalentformer/v9_3_1/consolidated_e1_table.py`,
`data/baselines/E1_CONSOLIDATED.json`. **CPU only.** Eight arms, 46 common queries, 2,300 attempts
each, both parse policies, three reference levels.

**Hit@K, direct level, contract policy (identical under permissive for M1/M2/M3):**

| arm | H@1 | H@5 | H@10 | H@25 | **H@50** | recall | valid | par.copy | divers | scaf.ret | U_K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **mol2mol** | 2 | 5 | 7 | 10 | **12/46** | 0.1315 | 0.891 | 0.007 | 0.219 | 0.520 | 21 |
| **M3** | 2 | 2 | 6 | 6 | **9/46** | 0.0950 | 0.933 | 0.049 | 0.414 | 0.230 | 40 |
| M1 | 0 | 1 | 2 | 6 | 7/46 | 0.0767 | 0.927 | 0.031 | 0.428 | 0.264 | 38 |
| M2 | 1 | 3 | 3 | 5 | 7/46 | 0.0965 | 0.938 | 0.077 | 0.365 | 0.238 | 39 |
| M0-HSY | 0 | 0 | 0 | 0 | 1/46 | 0.0217 | 0.063 | 0.000 | 0.318 | 0.489 | 2 |
| M0-Y | 0 | 0 | 0 | 0 | **0/46 SILENT** | — | 0.000 | — | n/a | n/a | 0 |
| drugassist | 0 | 0 | 0 | 0 | 0/46 | 0.0000 | 0.850 | 0.190 | 0.347 | 0.350 | 12 |
| rules | 0 | 0 | 0 | 0 | 0/46 | 0.0000 | 0.896 | 0.000 | 0.233 | 0.388 | 17 |

Under **permissive**, M0-HSY rises to 11/46 and M0-Y to 6/46; **M1, M2 and M3 are byte-identical
across policies at every K** — the parser-invariance that marks a trained arm, now confirmed on
all three.

**Episode level** (available; 428 refs): M3 **11/46**, mol2mol **13/46**, M1 8, M2 8.
**Paper level** (456 refs): same ordering. **Series: UNAVAILABLE** — the authoritative panel
carries no series field, so a series column would be manufactured. Stated as unavailable with the
field and file named, never as 0.

**Multiplicity: 244 tests performed, Bonferroni alpha 0.000205, expected 12.2 nominal hits at
0.05, 59 rows surviving.** The survivors are overwhelmingly "X vs drugassist" and "X vs rules".

**The scientific question, answered: only FIVE trained-vs-control rows survive, and every one is
the contract policy against M0-HSY.**

```
SURVIVES  contract  M1 vs M0-HSY  K=50  p=3.02e-05  n=35
SURVIVES  contract  M2 vs M0-HSY  K=25  p=5.16e-05  n=26
SURVIVES  contract  M2 vs M0-HSY  K=50  p=1.04e-05  n=35
SURVIVES  contract  M3 vs M0-HSY  K=25  p=3.19e-05  n=26
SURVIVES  contract  M3 vs M0-HSY  K=50  p=1.92e-06  n=35
```

**Under the permissive policy NOT ONE trained-vs-control row survives** — the best are M3 vs M0-Y
at p=0.0100 and M2 vs M0-Y at p=0.0117, both two orders of magnitude above the threshold. So the
only surviving separations are exactly the output-format effect, under the policy that penalises
an un-contracted prompt.

**Against mol2mol the median paired difference is EXACTLY +0.0000 for all three trained arms**
(p=0.79, 0.77, 0.68 at K=50, n=45). **The trained arms are indistinguishable from a
non-LM baseline that scores higher than all of them.**

**Paper-clustered bootstrap of MaxTan@50 (direct, permissive), 46 papers — a SEPARATE quantity
from any trajectory wobble, which is not used as an uncertainty estimate anywhere here:**

```
M0-HSY      0.7679  [0.7205, 0.8152]
M3          0.7614  [0.7147, 0.8057]
M1          0.7441  [0.6993, 0.7879]
mol2mol     0.7430  [0.6870, 0.7960]
M2          0.7414  [0.6974, 0.7886]
M0-Y        0.7171  [0.6699, 0.7628]     <- the parent null is 0.7169
rules       0.6349  [0.5938, 0.6739]
drugassist  0.6021  [0.5653, 0.6393]
```

**Every interval from M0-Y to M0-HSY overlaps.** Only drugassist and rules separate downward.
**M0-Y's point estimate (0.7171) is the parent null (0.7169) to three decimals** — under recovery
it is scored almost entirely on handing back molecules indistinguishable from the input.

**mol2mol wins while making the most conservative edits**: scaffold retention 0.520, the highest,
and internal diversity 0.219 and U_K 21, both the lowest. **M3 explores hardest (U_K 40, diversity
0.414, retention 0.230) and still scores below it.** On this panel, conservative edits recover
published compounds better than broad exploration — which is a statement about the metric's
reference set as much as about the arms. ~~since the references are MMP products of the
parent.~~ **THAT CLAUSE IS WITHDRAWN AND WAS NEVER MEASURED -- see Finding 31. Measured from the reference side, only 43.5% of queries are MMP-like and 45.7% share the parent scaffold.** The surviving version is a transformation-size gradient, not an MMP panel.

**The defensible E1 conclusion.** Training installs the output contract and nothing that survives
multiplicity beyond it. M3 is the best trained arm and the ordering M3 > M2 ≈ M1 is consistent
across direct, episode and paper levels, but no trained arm separates from mol2mol, from M0-HSY
under permissive, or from the parent null at the corrected threshold. **Negative on the scientific
question, positive on the engineering one.**

### Finding 30 — Reasoning-product consistency in five classes, and M3's reasoning is in another field

**Date**: 2026-12-26 · `experiments/covalentformer/v9_3_1/reasoning_consistency.py`,
`data/baselines/E1_REASONING_CONSISTENCY.json`.

**THE FIRST RESULT THIS SCRIPT PRODUCED WAS WRONG, in the project's most-repeated way.** Reading
`raw_text` only, M3 reported **100% `no_reasoning_emitted` over 2,146 parseable attempts.** M3 is
a two-stage CHAIN: its reasoning lives in `rows[].plans[]`, joined by each attempt's `plan_index`
(5 plans × 10 products = 50 attempts per query; **230 plans, every one carrying a non-empty
hypothesis AND strategy**). The field was present the whole time, in a different place. **An
absent field scored as a zero, in the exact cell the table exists to measure** — caught only by
checking the attempt keys before reporting, because a chain arm with no reasoning is a claim
extraordinary enough to check.

**Classes, as a share of parseable attempts:**

| class | M1 | M2 | M3 | M0-HSY |
|---|---|---|---|---|
| 1 unchanged despite a proposed modification | 0 | 61 (2.8%) | **18 (0.8%)** | 0 |
| 2+3 changed, edit described | 0 | 905 (42.0%) | 797 (37.1%) | 113 (77.9%) |
| 4 generic / unsupported rationale | 0 | 482 (22.3%) | 542 (25.3%) | 24 (16.6%) |
| 5 design without adequate reasoning | 0 | 642 (29.8%) | 712 (33.2%) | 8 (5.5%) |
| no reasoning emitted | **2132 (100%)** | 0 | 0 | 0 |
| **of proposals, % implemented** | — | **93.7%** | **97.8%** | 100% |

**M1's 100% is genuine and is SILENCE, not coherence** — its task is product-only at a 192-token
budget, so it is structurally incapable of any reasoning class. Printed with its counts so no
reader infers virtue from a zero.

**Classes 2 and 3 are ONE deterministic bucket, by design.** Whether the implemented edit is *the
proposed* edit is not decidable from the artifact; it needs a chemist reading the sentence against
the transformation. A seeded review sample is drawn and stored for that split. **Reporting a
deterministic 2-vs-3 split would be inventing a measurement.**

**Representative cases are the class MEDIAN of Tanimoto(product, parent), never a tail.**

*M3, class 2+3, median of 797 (Tanimoto 0.741) — the stated edit was made:*
```
reasoning: Lowering lipophilicity ... Introduce polarity by placing basic amines at the 7-position
parent   : CC(=O)N1CCN(c2cccc(NC(=O)c3cc4c(F)ccc(C)c4[nH]3)c2)CC1
product  : CC(=O)N1CCN(c2cccc(NC(=O)c3cc4c(F)ccc(NC5CCN(C)CC5)c4[nH]3)c2)CC1
```
A basic amine (N-methylpiperidin-4-ylamino) replaces the methyl. **The stated edit is the edit
performed.**

*M3, class 1, median of 18 — the stated edit was NOT made:*
```
reasoning: ... the amide bond is susceptible to cleavage by carboxyl esterases. Use bioisosteres
           of the amide to replace it.
product  : identical to the parent
```

*M2, class 2+3, median of 905 (Tanimoto 0.787):* "Exchange that hinge-binding part for a
bioisostere" → `...cc2)cc1Br` becomes `...cn2)cc1Br`, a CH→N swap, which **is** a bioisostere.

**The marginal that reverses the earlier reading, for both chain arms: 93.7% (M2) and 97.8% (M3)
of edit-proposing attempts changed the molecule.** The 29.5%-of-parent-copies figure read alone
inverts this, because parent copies are the rare event.

**Class 5 is the largest non-implementing class for both arms (29.8% and 33.2%)** — a chemically
plausible edit with a rationale that states a goal but no operation. That, not incoherence, is
the dominant reasoning-quality failure on this panel.

### Finding 31 — My "MMP products" claim was false, and mol2mol's advantage is SPREAD, not concentrated

**Date**: 2026-12-26 · `experiments/covalentformer/v9_3_1/stratified_recovery.py`,
`data/baselines/E1_STRATIFIED_RECOVERY.json`. Policy: permissive, Hit@50, 46 common queries.

#### The withdrawn claim

**I wrote "the references are MMP products of the parent" in Finding 29 and never measured it.**
team-lead propagated it into `FINDINGS.md`. It was an inference *from the result it was used to
explain* — mol2mol's conservatism won, so the panel was assumed to reward conservatism. That is
backwards: **the property of the data was invented to explain the finding.**

Measured over the 46 queries' closest reference, which is the reference recovery actually succeeds
against:

```
Tanimoto(ref, parent)   min 0.541  p25 0.717  MED 0.914  p75 0.948  max 1.000
|d heavy atoms|         min 0      p25 1      MED 2      p75 4      MAX 14
share sharing the parent Murcko scaffold        21 of 46   45.7%
MMP-LIKE (Tan>=0.6 AND |dHeavy|<=5 AND same scaffold)  20 of 46   43.5%
```

**Fewer than half the queries are MMP-like, and over half change the scaffold.** References are
highly *similar* (median Tanimoto 0.914) but they are not single-point matched pairs: the
heavy-atom delta reaches **14**. team-lead's independent grep of `e1dev.py` found no MMP
requirement, no similarity floor and no transformation-size cap; this is the same conclusion from
the **data side rather than the code side**, which is the cross-check the project's own rule asks
for — two routes sharing no inputs.

#### Recovery stratified five ways (mol2mol / M3 / M1 / M2)

```
scaffold_retention      n_q   mol2mol      M3          M1          M2
  same_scaffold          21   8/21 38%    5/21 24%    6/21 29%    5/21 24%
  diff_scaffold          25   4/25 16%    4/25 16%    1/25  4%    2/25  8%

parent_similarity
  sim>=0.8               29  10/29 34%    8/29 28%    7/29 24%    6/29 21%
  sim_0.6-0.8            13   2/13 15%    1/13  8%    0/13  0%    1/13  8%
  sim_0.4-0.6             4   0/4 THIN    0/4 THIN    0/4 THIN    0/4 THIN

transformation_size
  dHeavy_0                6   0/6   0%    2/6  33%    1/6  17%    1/6  17%
  dHeavy_1-2             21   8/21 38%    5/21 24%    5/21 24%    5/21 24%
  dHeavy_3-5             11   3/11 27%    2/11 18%    1/11  9%    1/11  9%
  dHeavy_6+               8   1/8  12%    0/8   0%    0/8   0%    0/8   0%

reference_multiplicity
  refs_1                 14   2/14 14%    3/14 21%    2/14 14%    3/14 21%
  refs_2-3               10   2/10 20%    1/10 10%    1/10 10%    1/10 10%
  refs_4-8                9   5/9  56%    3/9  33%    2/9  22%    2/9  22%
  refs_9+                13   3/13 23%    2/13 15%    2/13 15%    1/13  8%

reasoning_available      46  -- SINGLE CELL: every query carries reasoning, no variation
```

**The answer to the question the stratification was built for: mol2mol's advantage is SPREAD.** It
leads in 6 of the 9 strata thick enough to compare, by margins between 6 and 23 points, with no
single stratum carrying the result. **It is not that the panel rewards one edit size and mol2mol
happens to sit there.**

**Three things that complicate it, all against the simple story:**

- **mol2mol LOSES the `dHeavy_0` stratum, 0 of 6 against M3's 2 of 6** — where the reference has
  the parent's heavy-atom count, the conservative arm scores nothing and the chain arm scores
  most. n=6 is exactly the reporting floor, so this is reportable and thin.
- **mol2mol and M3 TIE on `diff_scaffold`, 4/25 each**, while M1 (1/25) and M2 (2/25) trail both.
  mol2mol's lead over M3 is entirely within the same-scaffold stratum.
- **Its largest single edge is `refs_4-8`, 56% against 33%** — a multiplicity effect, not a
  chemistry one: more references make a query easier and mol2mol converts that best.

**What survives of the original interpretation, in corrected form: recovery falls monotonically
with transformation size for EVERY arm** (mol2mol 38→27→12%, M3 24→18→0%, M1 and M2 24→9→0%), and
the modal stratum is `dHeavy_1-2` at n=21. So the panel does favour small edits — **but that is a
gradient affecting all arms, not an MMP-only reference set, and it does not by itself explain
mol2mol's lead.**

**`reasoning_available` has no variation to stratify on** — all 46 queries carry a non-empty
hypothesis and strategy. Reported as a single cell rather than as a comparison, because a stratum
with one level is not a stratum.

**Schema was enumerated per arm before any classification** (the mechanical remedy from the M3
near-miss): each arm's attempt keys are printed and an arm missing a required field is REFUSED
rather than silently yielding a clean zero in a stratum.

### Finding 32 — The 0.914 was an undeclared FINGERPRINT, and fixing it reverses Finding 31

**Date**: 2026-12-26 · **Supersedes Finding 31's conclusion**, one hour old. Same data, same code,
one declared policy.

**0.914 is reproduced, not unreproducible. It differs by FINGERPRINT, not aggregation or
chirality:**

| policy | all 295 refs | per-query closest |
|---|---|---|
| **RDKFingerprint (topological) — what my script used** | 0.8412 | **0.9093** |
| Morgan r2/2048 chirality **ON** (scoring standard) | 0.6538 | **0.7169** |
| Morgan r2/2048 chirality **OFF** | 0.6610 | **0.7256** |

Every reviewer figure now lands: 0.661 = Morgan/OFF/all, 0.7256 = Morgan/OFF/closest, 0.7169 =
Morgan/ON/closest, and mine = **RDKFingerprint/closest**. (I printed 0.914 against 0.9093 here; the
third-decimal gap is a canonicalisation detail in the original, not a different quantity.)

**Every similarity number is a (fingerprint, aggregation, chirality) TRIPLE and is meaningless
without all three.** `stratified_recovery.py` now pins Morgan r2/2048/chirality-ON — matching
`scoring/metrics._fp`, so the table is on the same scale as Hit, MaxTan and U_K — and prints both
policies in its header. **The scaffold policy is stated separately and differs: `MolToSmiles`
PRESERVES stereochemistry.** That mismatch — stereo-preserving scaffolds against a chirality-blind
fingerprint — is exactly the 102-vs-97 scaffold discrepancy, and one script applying two chirality
policies to two quantities without declaring either is how both arose.

**Corrected reference geometry** (was: 0.914 / 45.7% / 43.5%):

```
Tanimoto(ref,parent)   min 0.294  p25 0.625  MED 0.722  p75 0.816  max 1.000
|d heavy atoms|        min 0      p25 1      MED 2      p75 5      max 11
shares the parent scaffold                     19 of 46   41.3%
MMP-LIKE (Tan>=0.6 AND |dH|<=5 AND same scaffold)  18 of 46   39.1%
```

**The withdrawn MMP claim stays withdrawn and gets weaker: 39.1%, not 43.5%.**

#### Finding 31's conclusion is REVERSED: the advantage is CONCENTRATED, not spread

**mol2mol leads 9 strata, ties 1, and LOSES 4 of 14 comparable strata.** Finding 31 said "leads 6
of 9, spread, no single stratum carrying the result" — that rested on similarity bins computed
with the wrong fingerprint, which put 29 queries in `sim>=0.8` where Morgan puts **13**.

```
                   n_q   mol2mol    M3      M1      M2
sim>=0.8            13     3/13    5/13    4/13    4/13     <- mol2mol LOSES to M3
sim_0.6-0.8         26     9/26    4/26    3/26    3/26     <- its lead lives HERE
sim_0.4-0.6          6     0/6     0/6     0/6     0/6
dHeavy_0             8     1/8     3/8     2/8     2/8      <- LOSES
dHeavy_1-2          20     7/20    5/20    5/20    5/20
dHeavy_3-5          10     4/10    0/10    0/10    0/10     <- SWEEPS: every trained arm 0
dHeavy_6+            8     0/8     1/8     0/8     0/8      <- LOSES
refs_1              14     2/14    3/14    2/14    3/14     <- LOSES
refs_4-8             9     5/9     3/9     2/9     2/9
```

**mol2mol's advantage is concentrated in the MIDDLE and it loses at both extremes.** It sweeps
`dHeavy_3-5` (4/10 against 0/10 for all three trained arms) and leads `sim_0.6-0.8` 9/26 vs 4/26,
while M3 beats it at high similarity, at zero heavy-atom change, at the largest transformations,
and on single-reference queries.

**So the concentrated-versus-spread question — the one the stratification was built to answer —
has the opposite answer from the one I sent, and the cause was a fingerprint I did not declare.**
That is the third time today an undeclared policy changed a conclusion rather than a decimal.

**Query-level composition and reference-level recovery are separate quantities** and both ship:
composition is 11 all-preserving / 12 mixed / 23 all-changing against the reviewer's 12/12/22, the
one-query gap being a Murcko edge case where a ring-free parent yields an empty scaffold. **A
closest-reference rule cannot recover composition**, so neither substitutes for the other.

### Finding 33 — mol2mol contamination: membership BLOCKED, and three benign explanations refuted

**Date**: 2026-12-26 · Additive; no existing baseline result is changed.

#### The three states, kept distinct

The brief requires that **database membership**, **MMP eligibility** and **confirmed training-pair
inclusion** never be conflated. **I have measured none of the three**, because all three need
ChEMBL 28 and it is unreachable. What follows is a *different* axis: whether the concentration of
mol2mol's recoveries has a benign structural explanation.

#### Membership: blocked, stated plainly

```
checkpoint  ~/Documents/github/REINVENT4/priors/mol2mol_mmp.prior
sha256      840dcd7c3ecf2dff999a9331...        (matches the reviewer's)
bytes       80,191,445
contents    max_sequence_length, metadata, model_type, network_parameter,
            network_state, version, vocabulary(127 tokens)
            -> NO training-pair list, NO dataset manifest, NO source corpus
ChEMBL      10.75.225.7:5432 UNREACHABLE (port probe, single attempt)
local copy  data/chembl_db/ is a pystow placeholder README -- NO DATA
```

**Membership cannot be tested from this host and is not substituted for by eligibility.** The
checkpoint carries a `hash_id` but no corpus, so even with the file in hand the training pairs are
not recoverable from it.

#### The hotspots are real and extreme

```
query                  refs  pairwise-sim  recovered   rate
e1_26cf55d801b8d75f       5         0.685        5/5   100%
e1_8909afef21193dbe      12         0.719       7/12    58%
panel mean over 32 multi-reference queries                12.7%
```

Query 2's five recoveries are all **ester variants** of one scaffold (isopropyl, benzyl,
2-methoxybenzyl, furfuryl); query 1's are all **N-acylated lactams**. Both look exactly like
one-position enumeration.

#### Three benign explanations, each TESTED and each REFUTED

1. **Congeneric reference set** — refuted, and my first instrument was confounded. Both hotspots
   are *multi-scaffold* (3 and 4 distinct Murcko scaffolds). **But a ring-bearing substituent
   changes the Murcko scaffold**, so a benzyl or furfuryl ester registers as a scaffold change
   while being one-position variation — the test cannot detect the very series it was built for,
   and that limitation is stated rather than worked around. Congeneric queries recover *less*
   (0.39/query) than multi-scaffold ones (0.74/query).
2. **Reference count** — refuted. **Pearson r(n_references, n_recoveries) = 0.051** over 46
   queries. More references do not buy more recoveries.
3. **Reference-set tightness** — refuted. **Pearson r(pairwise similarity, recovery rate) =
   0.076.** The hotspots' pairwise similarities (0.685, 0.719) are unremarkable: **26 of 32
   multi-reference queries sit at ≥0.6.** A coarse split does show tight 14.8% against loose 3.3%,
   but with r≈0.08 and n=6 in the loose bin that is a bin artefact, not a gradient.

#### What this licenses, and what it does not

**Contamination is neither established nor excluded.** What changed is the standing of the
hypothesis: **the structural explanations that would have made contamination unnecessary have been
tested and have failed.** A 100% and a 58% recovery rate against a 12.7% panel mean are not
accounted for by reference count, reference-set tightness, or congeneric structure.

**That strengthens the hypothesis without confirming it, and the distinction is the whole point.**
Two queries carrying 12 of 26 recoveries is the shape contamination takes; it is also the shape a
model that happens to enumerate the right position takes. **Only membership separates them, and
membership is blocked.**

**Unaddressed and not blocked by ChEMBL: documented pretraining exposure for ChemDFM and the other
comparison models.** The same question must be asked of our own backbone — asking it only of the
baseline that beat us would be partisan. This needs a documentation review, not database access,
and is outstanding.

### Finding 34 — Membership is 100%, and 100% was guaranteed by construction

**Date**: 2026-12-26 · `experiments/covalentformer/v9_3_1/membership_audit.py`,
`data/baselines/E1_MEMBERSHIP_AUDIT.json`. **Supersedes Finding 33's "membership blocked".**

**The block was my own network, not the service.** `10.75.225.7` is RFC1918 — VPC-internal — so my
port probe reported on the laptop's routing and said nothing about whether ChEMBL was up. **A
reachability verdict must state the host it ran from**, the way a comparison carries its scope and
a grep carries its files.

**And the VPC turned out not to be needed: there is a local ChEMBL 36 SQLite**,
`~/.data/chembl/36/chembl_36.db`, 28 GB, **2,854,815 `compound_structures` rows** with
`standard_inchi_key`, already used by six scripts in this repo. I had reported membership as
unmeasurable while the database sat on the same disk.

#### The result

```
distinct InChIKeys queried (46 parents + 295 references, deduped)      341
found in ChEMBL 36                                             341  100.0%
parents  present 46 / absent 0
products present 295 / absent 0
recovered products present 26 of 26, ABSENT 0
both hotspots: parent present, every recovered product present
```

Matching is by full **standard InChIKey**, not SMILES text, so a toolkit canonicalisation
difference cannot silently undercount.

#### Why this does not answer the question

**ChEMBL 36 ⊋ ChEMBL 28, so absence exonerates and presence confirms nothing. There are ZERO
absences — the one direction this instrument could bound yielded nothing.**

Worse, **the 100% was fixed before any model ran.** E1Dev's references are published compounds
extracted from the literature and keyed to ChEMBL documents (`paper_id = doc_*`). **Being in
ChEMBL is a precondition of entering the panel.** So:

```
observed                                        295 present, 0 absent
expected if mol2mol trained on these pairs      295 present, 0 absent
expected if mol2mol never saw them              295 present, 0 absent
```

**A test whose result is fixed by construction cannot separate the hypotheses.** This is the
reachability error in a second costume: an instrument reporting a property guaranteed by the setup
rather than a fact about the subject. The useful cell — `recovered products ABSENT from ChEMBL`,
which would have been positive evidence of genuine generation — is **structurally empty for this
panel**, not empty as a finding.

#### What would discriminate, and why none of it is available here

- **The actual mmpdb training pair set from ChEMBL 28** under REINVENT4's exact generation
  criteria. The prior ships no pair list, no corpus and no manifest, so this must be
  reconstructed, and a reconstruction is *eligibility*, never *inclusion*.
- **A differential rate: does mol2mol recover MMP-eligible pairs more than ineligible ones?**
  This has no discriminating power either — **mol2mol is an MMP model by design**, so it favours
  single-point transformations whether or not it was trained on these particular ones.

**So the state is unchanged from Finding 33 and the reason is now sharper: membership is measured,
it is 100%, and it was never capable of answering the question.** Contamination remains neither
established nor excluded, the three benign structural explanations remain refuted
(congeneric, r=0.051 reference count, r=0.076 tightness), and **the `dHeavy_3-5` sweep — mol2mol
4/10 against 0/10 for every trained arm — remains the sharpest unexplained signal.**

**Presence counts in this table are an upper bound on exposure and must never be quoted as
evidence of training inclusion.** 295 of 295 is what the panel's own construction requires.

### Finding 35 — The "structurally empty" cell was not empty, and it largely exonerates mol2mol

**Date**: 2026-12-26 · **Corrects Finding 34's central conclusion**, which was mine and was wrong
in the direction that kept the contamination question open.

**Finding 34 said the informative cell — a recovered product ABSENT from the training corpus — is
"structurally empty for this panel".** That is true of ChEMBL **36** and false of ChEMBL **28**,
which is the corpus that matters. **Absence from ChEMBL 28 is measurable without having ChEMBL
28**, via each compound's earliest ChEMBL document year, and the cell has members.

#### The exposure review that produced the instrument

| arm | base | documented corpus | cutoff | could cover E1Dev |
|---|---|---|---|---|
| mol2mol MMP prior | transformer | **ChEMBL 28** + mmpdb-generated pairs | ChEMBL 28, rel. 2021-03 | compound-level |
| **M1/M2/M3 (ChemDFM-v2.0-14B)** | Qwen2.5-14B | domain pretraining over web-scale molecules + reactions; sister corpus ChemFG = 12M literature (79B tok), **30M molecules from PubChem/PubChemQC** (22B tok), 7M reactions (USPTO-FULL) | **NOT DOCUMENTED**; released 2025-10-26 | molecule AND literature |
| ChemDFM v1 (context) | LLaMA-13B | 34B tokens / 3.9M chemical papers + 1.4k books | papers before **Jan 2022** | literature |
| DrugAssist-7B | Llama2-7B-Chat | MolOpt-Instructions (LoRA); molecule provenance **not documented** in available sources | not documented | unknown |
| rules | — | none | — | no |

**The asymmetry, which is the point of asking symmetrically: our own backbone has the LEAST bounded
exposure.** mol2mol's is pinned to one release; ChemDFM-v2.0's has no published cutoff and spans
both molecules and literature. **If ChEMBL-28 exposure disqualifies mol2mol, ChemDFM's documented
exposure is broader and less bounded — and it is ours.**

#### Paper year varies, so it discriminates where membership could not

All 46 papers resolve in ChEMBL 36 `docs`: **years 1994–2024, median 2013, 36 of 46 (78%) before
2022.** Recovery by year, Hit@50 permissive:

```
stratum            n_q   mol2mol    M3        M1        M2        M0-HSY
pre_2022 (<=2021)   36   9/36 25%   7/36 19%  6/36 17%  6/36 17%  1/36  3%
2022_or_later       10   3/10 30%   2/10 20%  1/10 10%  1/10 10%  0/10  0%
```

**No arm shows the pre-2022 advantage that corpus exposure would produce. mol2mol is slightly
BETTER on the post-2022 subset (30% vs 25%)** — the opposite direction to contamination.

#### The decisive cell, per compound rather than per paper

```
paper 2024  earliest ChEMBL doc 2024  POST-ChEMBL-28   O=C1c2cccc3c(Br)ccc(c23)C(=O)N1CCc1ccccc1
paper 2024  earliest ChEMBL doc 2011  could be in 28   O=C1c2cccc3c(Br)ccc(c23)C(=O)N1Cc1ccccc1
paper 2023  earliest ChEMBL doc 2023  POST-ChEMBL-28   N#Cc1cccc(CC(=O)Nc2nnc(N[C@@H]3CCN(...)C3)s2)c1
paper 2023  earliest ChEMBL doc 2023  POST-ChEMBL-28   O=C(Cc1cccc(C(F)(F)F)c1)Nc1nnc(N[C@@H]2CCN(...)C2)s1
paper 2024  earliest ChEMBL doc 2024  POST-ChEMBL-28   Nc1nc(-c2ccccn2)nn1C(=O)c1ccc(NC(=O)c2cccc3ccccc23)cc1

recovered compounds whose EARLIEST ChEMBL appearance is 2022+:  4 of 5
```

**Four compounds mol2mol recovered first appear in ChEMBL in 2023–2024. ChEMBL 28 was released
2021-03. ~~so they cannot have been in it, hence cannot have been in its training pairs. Those
four recoveries are positive evidence of generation, not retrieval.~~ **THAT STRENGTH IS WITHDRAWN
-- see the correction at the end of this finding. Earliest-associated-document year is a TEMPORAL
PROXY and cannot establish corpus membership or training-pair inclusion.**

**And the fifth is why the per-compound check was necessary:** a compound from a **2024** paper whose
earliest ChEMBL document is **2011** — present long before ChEMBL 28. **The paper-year proxy would
have misattributed 1 of 5.** The panel's `paper_id` is the extraction document, not the compound's
first report.

#### Standing of the contamination hypothesis, revised

**Substantially weakened, by a route I had declared impossible.** Combined with the three refuted
benign explanations, the picture is now: mol2mol's recoveries are *not* explained by reference
count, tightness or congeneric structure, *and* four of them have an earliest associated document
in 2023-2024 (a temporal proxy, not a membership record), *and* its advantage does not decay on the
later-published subset.

**What remains unexplained is the `dHeavy_3-5` sweep (4/10 against 0/10 for every trained arm)** —
which, with contamination weakened, is now a **chemistry** question about that transformation-size
band rather than a provenance one.

**Caveats that travel with this:** n=10 post-2022 queries is thin; earliest-ChEMBL-document is a
proxy for corpus inclusion, not a membership record; and a compound absent from ChEMBL 28 could
still have been reachable through another training source.

#### CORRECTION (same day) — three links, collapsed into one

The chain has **three distinct links** and the headline above collapsed them:

```
earliest ChEMBL document year   ->  a PROXY for when the compound entered ChEMBL
historical ChEMBL 28 membership ->  would establish AVAILABILITY in the corpus
actual mmpdb training pair      ->  NOT establishable even from membership
```

**Only a historical ChEMBL 28 membership record can establish historical availability, and even
that cannot establish actual training-pair inclusion.** What the measurement supports is that four
recovered compounds have an **earliest associated document** in 2023-2024 — evidence about the
*document*, not about any corpus.

**The failure mode is specific and it is mine: I wrote "proxy" in the caveats and "provably" in the
headline.** A caveat that contradicts the sentence it qualifies is not a caveat. **Restate at the
strength the instrument supports, in the headline, not only the footnote.**

**What survives untouched is the stratified table, which is the half that does the work:** no arm
shows the pre-2022 advantage corpus exposure would produce, and mol2mol is slightly better on the
post-2022 subset (n=10, thin). **That is a statement about recovery RATES, not about membership**,
so the correction does not reach it.

**And the pattern, second time today on this one question: "membership is unanswerable" was read as
closing it, then a temporal proxy was read as reopening it decisively. Both readings ran ahead of
the instrument, in opposite directions.** The position that has been stable throughout is the one
we keep returning to — **the `dHeavy_3-5` sweep is unexplained and is a chemistry question.**

### Finding 36 — E2Dev: 381 queries, and the ceiling was reported before the target was met

**Date**: 2026-12-26 · `experiments/covalentformer/v9_3_1/build_e2dev.py`, `data/e2dev_panel/`.
**E1Dev's 46 queries are UNCHANGED.** Validation publications only; the held-out test split is
never read by the builder.

#### The exclusion waterfall, published with the panel

```
all pairs, both cohorts                      157,468   papers 4,833  episodes 25,902
paper assigned to VALIDATION                  14,010   papers   470  episodes  2,379
parent_smiles present                         13,404   papers   466
product_smiles present                        13,335   papers   465
structures_resolved == "1"                    13,335
null_edit == "0"                              13,271
use_structural == "1" (proxy filter)          13,001   papers   464  episodes  2,217
duplicate_status == "first"                   12,620
objective present                             10,202   papers   425  episodes  1,574
both RDKit-parseable / canonical parent!=prod 10,202
hypothesis AND strategy present  <- BINDING    1,379   papers   124  episodes    169

E2Dev: 381 queries | 1,379 references | 124 publications | 169 episodes
```

**`strategy` is the binding field by an order of magnitude** — 10,202 pairs to 1,379 — exactly as
the manifest waterfall predicted when it identified strategy as the scarcest reasoning field.

**Two populations, and the choice is forced by the metric set:**

```
GOAL-ONLY         (objective; reasoning optional)   2,973 queries over 425 publications
REASONING-COMPLETE (objective+hypothesis+strategy)    381 queries over 124 publications
```

**E2Dev uses the reasoning-complete population, because reasoning-design alignment is a required
metric and cannot be computed without reasoning.** 381 lands inside the 250–500 target **without
relaxing eligibility** — which was the condition, not the target.

#### Continuity and composition

**45 of E1Dev's 46 queries reappear in E2Dev, so it is very nearly a superset**, plus 336 new
queries. E1Dev is still reported as its own panel; the overlap is stated rather than merged away.

```
scaffold policy: Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED
query-level composition   125 all-preserving | 60 MIXED | 196 all-changing | 0 undefined
reference-level same-scaffold share   465 of 1,379 = 33.7%   (E1Dev: 32.9%)
references per query      median 1, p90 9, max 54; 185 queries carry >=2
```

**Query-level composition and reference-level recovery stay separate quantities.** 60 mixed queries
is precisely the population a closest-reference rule silently converts into whichever kind its
nearest reference happens to be.

#### What is refused rather than supplied

- **Series recovery is UNOBTAINABLE, not zero.** No series or congeneric field exists in `pairs`,
  `episodes`, `papers` or `hypotheses`. Manufacturing one would be inventing a measurement.
- **The inputs carry `parent_smiles` and `objective` and nothing else**, enforced by a structural
  assertion on the key sets.

#### Two instrument failures caught while building it

**1. The pair flags are STRING `"1"`/`"0"`, not booleans.** `structures_resolved == True` took
13,335 rows to **0** with no error, and the whole waterfall below it read zero. Every stage now
compares to the string and **refuses rather than publishing an empty panel**. This is the
project's signature defect — a clean, well-formed zero from a type mismatch — and the only reason
it was caught is the standing rule to print `value_counts` before trusting a filter that returns
zero.

**2. The non-leakage guard fired on its own author, and was the wrong instrument.** It scanned the
serialized inputs for the words `hypothesis`, `strategy`, `direct`, `product` — and failed on
**"direct" inside an objective's own prose**. The objectives are English sentences about
chemistry, so a substring scan over free text cannot tell a leaked FIELD from a vocabulary word.
Replaced with a structural check on the key sets, which answers the question actually asked.
**A guard that cannot distinguish its target from ordinary English is not a weak guard, it is a
different guard.**

### Finding 37 — A stream of refusals is a complete, well-formed baseline of nothing

**Date**: 2026-12-26 · `experiments/covalentformer/v9_3_1/run_e2dev_baselines.py`,
`score_e2dev.py`, `tests/test_e2dev_panel.py`.

**The near-miss, caught before the real run.** With `REINVENT4_ROOT` unset the mol2mol adapter is
merely *not applicable*, so the run does not fail — it **completes**:

```
2 queries x 4 attempts, elapsed 0s, exit 0
statuses {'refused': 8}   reason "not applicable: REINVENT4_ROOT (environment variable is unset)"
a well-formed JSONL that a scorer reads as a legitimate 0.0
```

**A stream of refusals is not a baseline**, and nothing in the artifact says so: the file is
valid, the row count is exactly the schedule, and the arm scores zero for reasons that have
nothing to do with chemistry. This is the project's absent-presenting-as-a-measurement pattern
reaching the *generation* layer, having previously appeared in scoring, in joins and in metrics.
The runner now **refuses up front** when the prior is unverified, proven in both directions
before launch. The prior was on disk the whole time; only the variable was unset.

**Incidental corroboration for the exposure review**: the prior's own metadata carries
`origina_data_source: "ChEMBL 28"`, so the checkpoint confirms its own corpus rather than the
claim resting on the REINVENT4 paper alone.

#### The rules vocabulary is correct and unaffordable, measured rather than extrapolated

```
training publications                      3,529
pairs on training papers                 110,071
mineable after structural filters         97,588   (3,490 papers)
miner's own recorded MCS cost               9.4 s/pair
single process                             10.6 days
n_jobs 8 / 10                           1.3 / 1.1 days
```

`mine_transforms.py`'s own header requires the benchmark vocabulary to come from the **frozen
training partition**, so scoring a validation panel against a development-built vocabulary is a
leak and the provisional build is a labelled compromise, not a substitute. **1.1-1.3 days of CPU
for a control that scored 0/46 on E1Dev is a poor exchange**, so the cost is reported and the
build is NOT started. A sampled vocabulary is explicitly rejected: it would be a third object,
comparable neither to E1Dev nor to the benchmark, carrying its own caveat permanently.

#### The scorer refuses three measurements rather than returning zero for them

- **Series recovery** — `UNOBTAINABLE`, with the four tables checked named.
- **Reasoning-design alignment for a goal-blind arm** — mol2mol has no goal channel and emits no
  reasoning, so it is *structurally incapable* of the measurement. A 0.0 would read as
  incoherence where it is silence: the M1 `no_reasoning_emitted` error and the M0-Y 46/0 error in
  a single cell.
- **Parent-relative similarity** is never printed without the parent null in the **same row**, and
  is not used to rank arms.

A failure is **scored** (0.0, in the macro mean) and excluded only from a paired population.

#### Two guards that now fire on the cases that broke them

The non-leakage guard originally scanned the serialized inputs for `hypothesis`, `strategy`,
`direct`, `product` and **failed on "direct" inside an objective's own prose**. The objectives are
English sentences about chemistry, so a substring scan cannot separate a leaked FIELD from a
vocabulary word. It is now a structural key-set check, and
`test_the_non_leakage_guard_is_not_vacuous` plants each reference field in turn and requires
rejection — **a replacement guard is worthless until it is shown to still fire.** The rule lives
in one function used by both the builder and its test, so they cannot drift by being written
twice. `tests/test_e2dev_panel.py`: **7 passed, 0 skipped, 0 failed.**

#### Finding 37b — I priced a build that was already built, in my own output directory

**Date**: 2026-12-26. Appended to Finding 37.

Having measured the frozen-partition rules vocabulary at **97,588 mineable pairs / 9.4 s per pair
= 1.1-1.3 days**, and having had that cost accepted, the artifact turned out to exist:

```
data/baselines/vocab_train_only_v3.json
   partition  TRAIN_ONLY_train_seed_from_assignment_structural_fgfr4component_excluded
   528 transforms | 432 papers | 3,887 pairs | FGFR4 component excluded
```

**It was in `data/baselines/`, the directory my own baseline outputs are written to.** This is the
local-ChEMBL error from the same night in the same shape: **before pricing a build, check whether
the thing is already built.** The directory was listed only *after* the cost of not having it had
been computed, and the cost was then used to argue for a labelled compromise that was never
needed — the leak was the only thing that compromise existed to cover.

**The partition name is a CLAIM, so the mechanism was read instead**, recovering the contributing
papers from the transforms' own support and looking each up in `SPLIT_ASSIGNMENT`:

```
contributing papers   146
split membership      {'train': 146}        0 validation, 0 test
```

**VERIFIED train-only.** `run_e2dev_baselines.py` now performs that check on every rules run and
**refuses** if any contributing paper is validation or test, so a future run cannot score a
validation panel against a development vocabulary by accident. A file named `train_only` is not
evidence that it is.

**Declared limitation, which is coverage and NOT leakage:** the vocabulary is built from 3,887
pairs over 432 papers against 97,588 mineable pairs over 3,490 training papers. **Partition-correct,
not coverage-complete.** The full rebuild would only enlarge it (528 transforms, likely to several
thousand) and stays on the record as owed with its measured price. Nothing in the current run
requires a "not a benchmark" disclaimer, because that disclaimer existed only to cover the leak.

### Finding 38 — The rules baseline is not a null, and 0/46 never said it was

**Date**: 2026-12-26 · both rule controls on all 381 E2Dev queries, 19,050 scheduled attempts
each, against the **verified train-only** vocabulary. Policies in the header, as published.

```
fingerprint: Morgan r=2, 2048 bits, chirality ON   scaffold: Bemis-Murcko, stereo PRESERVED

arm              K     exact      scaffold    parMaxTan  parentNull  U_K  divers  align
rules_frequent  K=1    3/381       73/381      0.7377     0.7170      1     -      N/A
rules_frequent  K=5    6/381      140/381      0.8113     0.7170      4    0.316   N/A
rules_frequent  K=10  12/381      151/381      0.8305     0.7170      8    0.310   N/A
rules_frequent  K=25  17/381      164/381      0.8462     0.7170     13    0.311   N/A
rules_frequent  K=50  20/381      167/381      0.8500     0.7170     17    0.308   N/A
rules_random    K=50  18/381      168/381      0.8475     0.7170     17    0.316   N/A

stream integrity: 50 attempts x 381 queries exactly, both arms
  frequent  ok 17,137 (90.0%) | no_match 843 | invalid 1,070
  random    ok 17,104 (89.8%) | no_match 805 | invalid 1,141
```

`align` is **N/A because the rule controls have no reasoning channel** — structurally incapable,
not incoherent. A 0.0 there would be the M1/M0-Y silence error.

#### The finding: E1Dev's 0/46 was an OVER-READ, not a conflicting measurement

**Rules has been treated in this project as the arm that recovers nothing.** On 381 queries it
recovers **20 of 381 = 5.2% exact** and **167 of 381 = 43.8% scaffold**. The two panels do not
disagree:

```
E2Dev rules_frequent Hit@50        20/381 = 0.052
E1Dev rules          Hit@50         0/46  = 0.000
P(0 hits in 46 draws at p=0.052)         = 0.084     <- an ordinary outcome
what 0/46 actually bounded:  rate <= 0.077 at 95% one-sided
                             the measured 0.052 sits INSIDE that bound
```

**So there was never a contradiction — only a zero read as an identity.** "An arm that recovers
nothing" and "an arm whose rate is too low to appear in 46 draws" are different claims, and only
the second was ever supported. This is the project's absent-vs-zero rule turned around: not an
absence presented as a measurement, but **a small-sample zero presented as a property**.

**It is also the first scientific payoff of building E2Dev.** A 46-query panel could not
distinguish a 0% arm from a 5% arm; 381 queries can. The same arithmetic bounds how much any
E1Dev contrast could ever have resolved, and that bound applies to the trained arms too.

**Scaffold recovery at 43.8% with `parMaxTan` 0.85 against a parent null of 0.717** says the rule
controls stay very close to the parent — which is what a local-edit vocabulary does, and why the
parent null is printed in the same row rather than in a footnote.

### Finding 39 — E2Dev's first powered comparison, and the rule priors are indistinguishable

**Date**: 2026-12-26 · all three CPU baselines on all 381 E2Dev queries, 19,050 scheduled
attempts each, `data/baselines/E2DEV_SCORES.json`.

```
fingerprint: Morgan r=2, 2048 bits, chirality ON   scaffold: Bemis-Murcko, stereo PRESERVED
series recovery: UNOBTAINABLE    align: N/A for every arm (no reasoning channel)

arm              K=50   exact        scaffold      parMaxTan  parentNull  U_K  divers
mol2mol                 69/381 18.1% 180/381 47.2%  0.8154     0.7170      22   0.353
rules_frequent          20/381  5.2% 167/381 43.8%  0.8500     0.7170      17   0.308
rules_random            18/381  4.7% 168/381 44.1%  0.8475     0.7170      17   0.316

stream integrity, all three: 50 attempts x 381 queries EXACTLY
  mol2mol         ok 16,414 (86.2%) | invalid 2,636
  rules_frequent  ok 17,137 (90.0%) | no_match 843 | invalid 1,070
  rules_random    ok 17,104 (89.8%) | no_match 805 | invalid 1,141
```

#### Paired McNemar, which is the only instrument that can rank these arms

```
contrast                        K      b(A>B)  c(B>A)   p
mol2mol vs rules_frequent       K=1      10       3     9.23e-02
mol2mol vs rules_frequent       K=5      32       5     7.43e-06  *
mol2mol vs rules_frequent       K=10     41      11     3.59e-05  *
mol2mol vs rules_frequent       K=25     56      13     1.68e-07  *
mol2mol vs rules_frequent       K=50     64      15     2.30e-08  *
mol2mol vs rules_random         K=1      10       2     3.86e-02
mol2mol vs rules_random         K=5..50  32-65   5-14   7.4e-06 .. 5.19e-09  *
rules_frequent vs rules_random  K=1..50   1-3     0-1   0.50 .. 1.00

15 tests | Bonferroni alpha 3.33e-03 | expected nominal hits at .05 = 0.75 | 8 SURVIVE (*)
```

**mol2mol beats both rule controls family-wise at every K from 5 upward**, down to p = 5.19e-9.
**This is the best-powered comparison in the project**, and the power is the panel: the same
contrast on 46 queries could not have reached these thresholds.

**At K=1 neither contrast survives** (p = 0.092 / 0.039) — the same budget-dependence seen on
E1Dev, where M1's only nominally significant row was also K=1 and also failed correction.

#### The clean negative: paper-support weighting buys nothing

**`frequent_edit` and `random_edit` are indistinguishable at every K** — 0 to 3 discordant pairs,
p between 0.50 and 1.00. Weighting the transform vocabulary by paper support, against sampling it
uniformly, **makes no measurable difference to recovery**. The two priors are the only thing that
differs between those arms, so this is a direct test of the weighting and it returns nothing.

#### mol2mol edits harder than the rule controls, and the null is why we can see it

**mol2mol's `parMaxTan` at K=1 is 0.6829, BELOW the parent null of 0.7170**, while both rule
controls sit at 0.85, well above it. The rule vocabulary applies single local substitutions, so
its products stay nearer the parent than the references do; mol2mol moves further and recovers
3.5x more. **Printed without the null in the same row, 0.85 would read as the better number.**

### Finding 40 — Consolidated evaluation tables, with the panels separated by construction

**Date**: 2026-12-27 · `experiments/covalentformer/v9_3_1/consolidated_eval_tables.py`,
`data/baselines/CONSOLIDATED_EVAL_TABLES.json`.

**The two panels are never merged, and the separation is structural rather than conventional**:
there is no code path that combines them. 46 and 381 are different denominators, and a merged row
would be a rate without a population.

```
PANEL E2Dev  n=381   3 of 3 CPU baselines complete; 0 of 3 trained arms evaluated;
                     blocked on a GPU decision with the user
fingerprint Morgan r=2/2048/chirality ON   scaffold Bemis-Murcko, stereo PRESERVED

arm             K=50  exact      episode    scaffold    recall  parMaxTan/null  U_K  parcopy
mol2mol              69/381     95/381     180/381     0.1096   0.815/0.717     22   0.004
rules_frequent       20/381     29/381     167/381     0.0334   0.850/0.717     17   0.000
rules_random         18/381     29/381     168/381     0.0290   0.847/0.717     17   0.000

validity    mol2mol 0.862 | rules_frequent 0.900 | rules_random 0.898
duplication mol2mol 0.480 | rules_frequent 0.583 | rules_random 0.596   (median, within budget)
align       N/A for all three -- no reasoning channel
M1 / M2 / M3  INCOMPLETE at every K: not absent, not generated; all GPU hosts TERMINATED
```

**Every cell is marked MEASURED / INCOMPLETE / HYPOTHESIS**, because a reader cannot otherwise
distinguish a computed number from an awaited one. The trained-arm rows are **INCOMPLETE, not
absent** — the panel is built and the scorer is ready.

#### The new column that changes how the budget reads: DUPLICATION

**Every arm repeats roughly half its budget.** Median within-budget duplication is **0.48 for
mol2mol and 0.58-0.60 for the rule controls**, so a nominal 50 attempts delivers ~26 and ~21
distinct molecules. **`U_K` and duplication are the same fact from two directions**, and Hit@50
quoted without either treats an arm that explores 26 molecules and one that explores 21 as having
had the same chance.

#### Episode-level recovery adds ~38% on top of direct

mol2mol 69 -> 95, rules 20 -> 29 and 18 -> 29 at K=50. Widening from the query's own references to
every product in the same episode recovers more, as it must, and is reported as a **separate level
rather than as an improvement** — the same discipline as direct/paper on E1Dev.

#### Three quantities stated rather than filled in

- **Series recovery — UNOBTAINABLE on both panels**, no field in `matched_core_dev_v1.jsonl` or
  any D5K table. Never a zero.
- **Reasoning-design alignment — structurally unavailable** for goal-blind arms and for M1, whose
  **0% is silence, not coherence** (product-only task at 192 tokens), with counts printed beside it.
- **Parent-relative similarity — never without the parent null in the same cell**, and never used
  to rank arms. On E2Dev the rule controls read 0.85 against mol2mol's 0.815 while recovering 3.5x
  less, so the column ranks them backwards on its own.

**Every number carries its parse policy.** The trained arms are policy-invariant; the frozen arms
are not (M0-HSY 1/46 -> 11/46 between contract and permissive).

### Finding 41 — Same-paper recovery (P), and a reproduction that matches on 2 arms of 6

**Date**: 2026-12-27 · `experiments/covalentformer/v9_3_1/paper_level_recovery.py`,
`data/baselines/E1DEV_PAPER_RECOVERY.json`, `E2DEV_PAPER_RECOVERY.json`.

**P is built from the FULL eligible publication corpus**, not the panel subset: 150,656 pairs
after excluding unresolved structures, null edits and the 23 quarantined pair_uids, giving 4,785
papers at a mean of 23.5 references each. **Median eligible paper references per query: 28
(E1Dev) and 30 (E2Dev), against a median of 3 and 1 direct references.**

**So P is a strictly wider target and Hit@K rises mechanically. P is NOT comparable to D or E**,
and it is **not** verified series membership — same-paper co-occurrence and congeneric programme
membership are different claims, and **S remains UNOBTAINABLE and is never rendered as zero.**

```
E2Dev, n=381          D direct    E episode   S series     P paper    P-only beyond D,E
mol2mol        K=50   69/381      92/381      UNOBTAINABLE 152/381    60
rules_frequent K=50   20/381      29/381      UNOBTAINABLE  58/381    29
rules_random   K=50   18/381      29/381      UNOBTAINABLE  54/381    25
```

Parent copies are excluded **per query at scoring time**, since "the parent" is a property of the
query and not of a corpus row — which is why E's counts here differ slightly from the
consolidated table, where that exclusion is not applied.

#### The reproduction: 2 of 6 arms match EXACTLY, 4 are higher

```
arm          reviewer P@50   measured here   verdict
mol2mol         24/46           24/46        EXACT
rules            7/46            7/46        EXACT
M3              17/46           22/46        +5
M1              15/46           23/46        +8
M2              15/46           24/46        +9
DrugAssist       3/46           19/46        +16
```

**The two that reproduce exactly are the two whose streams live in `data/baselines/e1dev_*`.**
The four that differ are the ones whose streams come from the overnight panel artifacts and the
DrugAssist two-file schema.

**Parse policy is NOT the cause, and this was measured rather than assumed:**

```
arm          attempts   permissive admits   contract (status==ok) admits
M1             2,300          2,132               2,132
M3             2,300          2,146               2,146
M2             2,300          2,157               2,157
DrugAssist     2,300          1,958               1,958
```

Identical under both policies for all four — the trained arms' policy-invariance again, and it
rules out the first hypothesis cleanly.

**A narrower reference set is also ruled out by the exact matches**: if my paper sets were wider
than the reviewer's, mol2mol and rules would be high too, and they are exact to the unit. **That
localises the discrepancy to the ARM STREAMS rather than to the metric or its eligibility.**

**The eligibility rules were NOT adjusted to force agreement.** One exclusion the brief names —
"explicitly supplied support compounds" — **could not be applied, because no such field exists.**
The nearest candidates are recorded rather than guessed: `relationship_type=sar_comparison`
(34,320), `parent_basis=sar_comparator` (32,339), `pair_basis=stated_series` (69,949). Picking one
of those because it narrows the gap would be tuning eligibility to a target, which is the move
this project forbids elsewhere. **It is reported UNAPPLIED.**

**What would close it: the reviewer's stream paths for M1, M2, M3 and DrugAssist.** Two arms
reproducing to the unit on a shared corpus is strong evidence the metric agrees; the remaining
gap is almost certainly which generation files were read.

### Finding 42 — Scaffold Hit@K is 85% trivial-pass, and the ALL column hides a 4x gap

**Date**: 2026-12-27 · `experiments/covalentformer/v9_3_1/scaffold_strata.py`,
`data/baselines/E2DEV_SCAFFOLD_STRATA.json`, `E1DEV_SCAFFOLD_STRATA.json`.

**The implementation, stated in full, because the policy is part of the result:**

```
scaffold(x) = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(MolFromSmiles(x)))
              Bemis-Murcko, STEREOCHEMISTRY PRESERVED (MolToSmiles writes it)
              unparseable -> None and COUNTED;  ring-free -> EMPTY STRING, kept distinct from None
fingerprint = Morgan r=2, 2048, chirality ON -- similarity ONLY, never scaffolds
Scaffold Hit@K(q) = scaffold(generated[:K]) intersects scaffold(references(q))
```

The two policies **disagree on stereo by design** — the 102-vs-97 discrepancy. Declared, because
an undeclared fingerprint once *reversed* a stratified conclusion rather than moving a decimal.

#### E2Dev, n=381, K=50

```
strata:  trivial-pass/retaining 185 | changing 196 | novel 256 | ring-free parents 4
         unparseable: parents 0, references 0

arm              ALL         trivial-pass   changing    NOVEL (cannot be earned by conservatism)
mol2mol         184/381      158/185         26/196      45/256
rules_frequent  170/381      160/185         10/196      11/256
rules_random    171/381      160/185         11/196      12/256
```

**The ALL column reads as near-parity — 184 against 170 and 171 — and it is hiding a 4x
difference.** On the NOVEL stratum mol2mol scores **45/256 against 11 and 12**, while on
trivial-pass the rule controls are **slightly ahead** (160 against 158).

**85% of trivial-pass queries are hit by every arm** (158-160 of 185). That stratum is the
scaffold analogue of the parent null at 0.717: **a hit there can be earned by returning the
input.** Aggregated into ALL, it dominates the column and flattens the only comparison that
distinguishes the arms.

#### E1Dev, n=46, K=50 — the same shape at small n

```
strata:  trivial-pass 23 | changing 23 | novel 35

arm        ALL      trivial-pass   changing   NOVEL
mol2mol   24/46        20/23         4/23      6/35
rules     19/46        18/23         1/23      1/35
M1        25/46        23/23         2/23      5/35
M3        27/46        23/23         4/23      8/35
M2        26/46        23/23         3/23      5/35
```

**All three trained arms saturate trivial-pass at 23/23**, so the ALL column is largely that
saturation plus noise. The arms separate only on NOVEL — M3 8, M1 and M2 5, mol2mol 6, rules 1 —
and those counts are small enough that no ranking is claimed from them.

**Conclusion: Scaffold Hit@K must never be reported as a single number.** Without the
trivial-pass split it rewards conservatism, exactly as a MaxTan median does without its null, and
on E2Dev it converts a 4x gap into apparent parity.

**A guard added while building this:** the parent source is now a REQUIRED argument when the
panel lacks `parent_smiles` (E1Dev keeps parents in its inputs file, E2Dev in scoring), and the
builder **refuses** rather than defaulting. Every stratum here is defined relative to the parent,
so a guessed parent silently produces a different stratum wearing the same name.

### Finding 43 — The DrugAssist E2Dev package, and a prompt contract proved before any GPU time

**Date**: 2026-12-27 · `experiments/covalentformer/v9_3_1/prepare_e2dev_drugassist.py`,
`data/baselines/e2dev_drugassist/QUERIES_E2Dev.json`.

**The committed E1Dev generator cannot produce this stream.** `run_end_to_end_drugassist.py`'s
`op_generate` hardcodes `Mode.A` with no objective, while the E1Dev DrugAssist stream is **Mode B
on 2,300 of 2,300 attempts**. Its recorded `generator` sha256 matches the on-disk file, so that
field records the script that wrote the MANIFEST (the score step), **not the one that generated
the attempts** — the Mode B generator predates the repository wipe, and the pinning evidence says
so outright ("NOT a cryptographic proof against the destroyed commit ae10266").

**But the template survived, because the stream stores its prompts.** This is the one arm in the
project that does, and it converts a provenance gap into a measurement:

```
rebuild all 46 E1Dev Mode B prompts from the CURRENT tree
   byte-identical: 46 of 46
   checkpoint    : blazerye/DrugAssist-7B@83337f83d30c
   decoding      : do_sample, max_new_tokens 192, temperature 0.7, top_p 0.9, top_k 40
```

So the Mode B template in this tree **is** the one that produced the reference, demonstrated
rather than assumed. The check runs on CPU in seconds against a `StubBackend` carrying only the
declared checkpoint id — **prompt construction is tested without weights**, so the control cannot
be skipped for being expensive, and a template drift refuses before hours of generation that
would have silently answered a different question.

**`preflight` gates both `export` and `generate`.** All three refusals were made to fire:

```
exit 2  reference stream absent      -> "the prompt contract cannot be checked"   (absent != pass)
exit 4  a goal-less query in the panel -> "a goal-conditioned arm must not silently drop" (380 of 381)
exit 5  a Mode A queries file         -> "this path is Mode B only"
```

#### Measured cost, two routes agreeing to 2 seconds

```
wall_seconds_at_last_query   7,725 s
sum of per-attempt runtime   7,723 s        <- independent of the first
per attempt                  mean 3.36 s, median 3.08, p90 5.07, max 13.84
reference condition          batch_size 1, fp16, Tesla V100-SXM2-16GB, load 331 s

E2Dev  381 queries x 50 = 19,050 attempts  ->  ~17.8 h generation + 331 s load
```

**The budget is not to be fitted quietly.** Batching changes the RNG draw, so a batched run is a
DIFFERENT CONDITION and will not be bit-identical to the reference; reducing K is a separately
declared experiment, because exact prefix continuation needs the RNG state at attempt k and this
path does not checkpoint it. Either is legitimate **declared**; neither is legitimate as a fit to
the clock.

#### The blocker, stated as a blocker

**The weights cannot be verified from here.** They were staged on the V100, whose host is
TERMINATED (disk preserved), and no `weights_dir` field survives in the reference artifacts. The
laptop's HF cache for `blazerye/DrugAssist-7B` is **504 KB — metadata only, not the ~13 GB of
weights**, and is precisely the artifact that could be mistaken for having them.

So the package is **executable pending one check that needs the host up**: that the staged weights
are present and load. Everything that can be settled without a GPU has been.

**Carried forward: the reproduction gap on this arm is the largest of the six** (reviewer 3/46
against 19/46 here, Finding 41), and it is unresolved. Whichever stream is authoritative should be
settled before the E2Dev run, or E2Dev inherits the same ambiguity on a 381-query denominator.

### Finding 44 — One file held TWO arms, and the headline agreement was luck

**Date**: 2026-12-27 · correction to Findings 41 and 42 · `data/baselines/STREAM_PROVENANCE.json`.

Enumerating the exact streams for the reviewer surfaced a defect in my own loaders:

```
data/baselines/e1dev_rules/predictions.jsonl
   4,600 rows over 46 queries = 100 attempts/query
   method_id: frequent_edit 2,300 AND random_edit 2,300, CONCATENATED
   attempt_index 0..49, repeated once per arm
```

**My loader keyed only on `query_id` and appended, so `stream[q]` held 100 attempts from two
different arms and `[:K]` sliced across the boundary.** The E1Dev "rules" row in Findings 41 and
42 was therefore **a stream that is neither arm, reported under one arm's name.**

**The agreement with the reviewer at P@50 was luck.** Corrected, with the arm named:

```
                 P@50 blended   rules_frequent   rules_random
                     7/46           7/46            8/46
```

The blend coincided with `frequent_edit` at K=50 and does not at other K. **A headline that
matches is not evidence the construction is right** — this one matched while being wrong, which is
the only reason it survived two commits.

Scaffold strata, corrected: `rules_frequent` ALL 19/46 (trivial 18/23, changing 1/23, novel 1/35),
`rules_random` ALL 18/46 (18/23, 0/23, 0/35). **Conclusions unchanged** — mol2mol's 4x NOVEL
advantage and the trivial-pass saturation both stand — but the row now names an arm.

**Both scripts now REFUSE a multi-arm file rather than merging it**, requiring `path#method_id`.
Demonstrated on the real file:

```
REFUSED: .../predictions.jsonl holds 2 arms ['frequent_edit', 'random_edit'];
         pass label=path#method_id to pick one. Merging them yields a stream that is neither arm.
```

#### The positional-join near-miss, and my own pre-written verdict

DrugAssist's two-file schema was checked first, as directed. **It is not the cause of that arm's
gap**: `predictions.jsonl` and `attempts.jsonl` BOTH carry `query_id` and `product_smiles_raw`, and
agree on **2,300 of 2,300 rows** when joined on `(query_id, attempt_index)`. Paper recovery needs
only those fields, so it never reads `raw_log.jsonl` — the file with `attempt_uid`, `raw_text` and
no `query_id` at all.

**But their ROW ORDER aligns at only 100 of 2,300 positions, so a positional join between them
would mispair 2,200 of 2,300 = 95.7%** — the documented figure, reproduced on a different pair of
files than the one it was first measured on.

**And my own probe printed "so even a positional join between THESE two would have been safe here"
on the line directly below the 100-of-2300 count that refutes it.** The sentence had been composed
into the script before the number existed. That is the pre-written-verdict failure, in my own
instrument, caught only because the evidence was printed beside the conclusion — which is the
control this file keeps recommending and which keeps being the thing that works.

#### Stream provenance, for the reviewer

```
arm              bytes      sha256 (first 32)                  attempts/queries
mol2mol         727,547    84a5f87b06d7ad07ef091a22163e7abb    2300 / 46
rules           1,461,272  a176e7819771895e71e26a802f01c45b    4600 / 46  (TWO arms)
drugassist      957,018    a0408eeef16255ddd69fb6f3039441c1    2300 / 46
M1              836,406    a95c9bbb0f562b36e05cbacf7da6a57a    2300 / 46
M3              1,750,739  2d40739afc2f8d98b562d3ff666a4da7    2300 / 46
M2              1,482,325  7463a5764f766657912467f00c8706d8    2300 / 46
```

Every join is on the stored `query_id`. **No positional join anywhere.** Eligibility was not
touched and the support-compound exclusion remains UNAPPLIED with its three candidate counts.

### Finding 45 — The "lost" Mode B generator was on the V100's preserved disk

**Date**: 2026-12-27 · `experiments/covalentformer/v9_3_1/run_end_to_end_drugassist.MODE_B_recovered.py`.

Finding 43 recorded that the Mode B generator "predates the repository wipe". **It was never lost.**
It sat on the V100 at `~/sarsmith_da/code/run_end_to_end_drugassist.py` and was found within two
minutes of the host coming up:

```
recovered generator  sha256 fbf9735edeec456fdd31510635d9d511a8704b45   has `if a.mode == "B"`
committed sibling    sha256 ade490ae0057ffcf09c4e0b1323cb98f64...      Mode.A hardcoded
```

**The committed file is a LATER edit that GAINED a provenance fix and LOST the Mode B branch.** Its
own docstring records what the fix was for: `.get()` on a bare list "raised AttributeError AFTER a
full 2,300-attempt generation had succeeded, destroying the run record for work that was already
done." So **neither file is a superset of the other**, and "the newer commit has everything" would
have been wrong in both directions.

**The stream's identity is now closed by hash, not by inference:**

```
on-host  out/drugassist_modeB.jsonl   sha256 51e57830eeb2316a1494f39c5105b03161b0a2c3762e619b23c388b7ee574ed8
local    attempts.jsonl               the SAME sha256 recorded in the pinning evidence
```

So the local artifact is byte-identical to what the V100 wrote, and the reproduction gap on this arm
cannot be a corrupted local copy.

**Fourth instance tonight of measuring the cost of not having something we had** — after the local
ChEMBL SQLite, the per-paper re-score values and the train-only vocabulary. Each was in a place the
searcher already used for that kind of thing. **"List the directory before you price the build"
extends to hosts: a preserved disk is a directory too**, and the instance was stopped, not deleted.

**Committed because an important executable script must never live only on a GPU host.** That rule
exists in this file because `LAUNCH_M1_M2.sh` was believed lost for exactly this reason.

### Finding 46 — A K above the generated budget is not a measurement, it is the budget repeated

**Date**: 2026-12-27 · guard in `paper_level_recovery.py` and `scaffold_strata.py`.

Found by dry-running the scoring path on the **partial** DrugAssist E2Dev stream while generation
was still running — which is why it was found in nine queries rather than after 3.3 hours.

**At K=10, the K=25 and K=50 cells printed numbers.** Slicing `[:50]` of a 10-attempt stream
returns the same 10 molecules, so those cells repeated K=10 **while implying a 50-attempt budget
that was never generated**:

```
before   drugassist K=10  5/9      K=25  5/9      K=50  5/9
after    drugassist K=10  5/9      K=25  UNAVAILABLE: budget is K=10, not sliced up
                                   K=50  UNAVAILABLE
```

This is the absent-versus-zero distinction in the **K column** rather than in a field: the number
is not wrong arithmetic, it is a measurement that did not happen wearing the shape of one. It
would have been read directly against mol2mol's genuine K=50 of 184/381.

**Both scripts now report `UNAVAILABLE` with the generated budget named**, and record
`generated_budget` on the arm. **Regression check: the 50-attempt arms are byte-unchanged** —
mol2mol still 118/156/168/180/184 across K — so the guard discriminates rather than merely
refusing.

**It matters immediately, because tonight's E2Dev arms run at K=10 by decision** (matching the
trained arms' declared budget) while the existing baselines ran at K=50. **A table holding both
must therefore carry UNAVAILABLE cells rather than silently comparing a repeated 10 against a real
50** — the panels-are-not-interchangeable rule, one level down, inside a single panel's K grid.

### Finding 47 — Clustered paired intervals: mol2mol separates, the two rule priors do not

**Date**: 2026-12-27 · `experiments/covalentformer/v9_3_1/paper_clustered_uncertainty.py`,
`data/baselines/E2DEV_CLUSTERED_UNCERTAINTY.json`.

**Resample unit is the PUBLICATION.** E2Dev's 381 queries sit on 124 publications, median 2 and up
to 19 per publication, so a query-level bootstrap would treat 19 queries from one paper as 19
independent observations and report an interval that is too narrow. 10,000 resamples, seed
20261227, K=10 (the budget every arm shares tonight).

```
MARGINAL, clustered on publication          point [95% CI]
mol2mol         D  0.1102 [0.0594, 0.1662]   P  0.2992 [0.2066, 0.3909]
rules_frequent  D  0.0315 [0.0057, 0.0650]   P  0.0945 [0.0542, 0.1393]
rules_random    D  0.0262 [0.0044, 0.0571]   P  0.0735 [0.0374, 0.1165]

PAIRED differences, clustered on publication, 124 papers / 381 queries, 0 excluded
mol2mol - rules_frequent   D  +0.0787 [+0.0206, +0.1412]   excludes 0
mol2mol - rules_frequent   P  +0.2047 [+0.1156, +0.2970]   excludes 0
mol2mol - rules_random     D  +0.0840 [+0.0284, +0.1450]   excludes 0
mol2mol - rules_random     P  +0.2257 [+0.1395, +0.3161]   excludes 0
rules_frequent - rules_random  D  +0.0052 [-0.0050, +0.0158]   SPANS 0
rules_frequent - rules_random  P  +0.0210 [-0.0030, +0.0462]   SPANS 0
```

**The two rule priors remain indistinguishable** — paper-support weighting against uniform sampling
returns nothing, now by a **second instrument** (clustered bootstrap) after the paired McNemar
found the same thing. Two routes, no shared machinery, same negative.

**And the marginals nearly touch where the paired difference is clear:** mol2mol's D interval
starts at 0.0594 and `rules_frequent`'s ends at 0.0650, so a reader comparing marginal intervals
would call that contestable, while the paired difference is `+0.0787 [+0.0206, +0.1412]`.
**Overlapping marginals do not imply no paired difference** — the project's standing rule,
demonstrated here rather than cited.

**Stated as unobtainable rather than zero: same-target recovery.** `target_chembl_id`, `target`,
`assay_id` and `uniprot` are each present on **0 of 381** queries, so there is no attribution to
group by. The brief asked for it "where attribution permits"; it does not permit.

**Exploratory, and labelled so in the script's own output**: no multiplicity correction across the
six level-contrast combinations, and the arms were not pre-registered against one another. **No
trajectory wobble or marginal spread is used as an uncertainty estimate anywhere** — this interval
is computed as its own quantity, which is the correction that produced that rule.

### Finding 48 — A ragged-grid detector that read UNKNOWN as UNIFORM, caught by its own probe

**Date**: 2026-12-27 · `experiments/covalentformer/v9_3_1/report_tables.py`.

Implementing the ratified K rule — lead with K=10, mark K=25/50 as mol2mol-and-rules-only — produced
two defects of mine in one pass, and the second was found only by trying to prove the first was
non-vacuous.

**First: the rule was applied to E1Dev, where every arm ran the full K=50.** "Restricted-budget
row" was printed over complete data — **the inverse of the error the rule exists to prevent.** The
rule is panel-specific, and the first version was not.

**Second, and worse: the fix read an UNKNOWN budget as a UNIFORM one.** Arms whose JSONs predated
the `generated_budget` field carried `None`, so the known set was `{10}`, `min == max`, and the
detector announced **"ALL ARMS RAN THE SAME BUDGET (K=10)"** for a panel holding a synthetic K=10 arm
beside seven real K=50 arms. **An absent value collapsing into agreement, asserting uniformity over a
possibly ragged grid — hiding exactly what the rule exists to surface.**

**It was caught by the non-vacuity probe, not by the table.** The table looked right; the probe built
to prove the restriction language *could* fire reported the opposite. **A guard's non-vacuity check
is the thing that tests the guard's detector, and here it found the detector inverted.**

Now three states, each demonstrated:

```
uniform  "ALL ARMS RAN THE SAME BUDGET (K=50), recorded for every arm"
mixed    the K rule + "measured budgets: ... mol2mol K=50, synthetic_K10 K=10"
unknown  "BUDGET NOT RECORDED for 1 of 7 arms (M1) -- ragged-grid status UNKNOWN,
          so the restricted-budget rule is applied CONSERVATIVELY rather than assumed away"
```

Both panels' recovery JSONs were regenerated so **every arm records its own budget**, making the
uniform branch an assertion backed by recorded values rather than by an empty set.

**The framing that the rule now carries, and it is the part that decides how K=10 is read:** a K=50
stream truncates to K=10 for free, but **a K=10 stream cannot be extended to K=50** — that needs the
RNG state at attempt 10, which the inference path does not checkpoint. **So K=10 is THE COMPARISON,
not a placeholder**, and "pending K=50" would present a real measurement as incomplete.

### Finding 49 — A watcher armed on "process gone" cannot tell a dead process from an unreachable one

**Date**: 2026-12-27 · gcloud credentials expired laptop-wide mid-run.

```
ERROR: (gcloud.compute.instances.list) There was a problem refreshing your current auth
tokens: Reauthentication failed. cannot prompt during non-interactive execution.
```

**Our tooling, not the host.** The DrugAssist E2Dev run keeps generating; we simply cannot see it.
**Last measured healthy at 82/381 queries, 3.27 s/attempt, GPU 13,840 of 16,384 MiB.**

**The run's state during the blackout is `NOT MEASURED`. It is neither failed nor healthy** — an
unmeasurable run is neither, and recording it as either would be inventing a reading.

#### What the monitor actually does under auth failure — measured, not assumed

The concern raised was that a watcher armed on `PROCESS_GONE` would fire falsely. **Measured: it
does not.** The probe's stdout under auth failure is **empty**:

```
stdout captured: []
contains PROCESS_GONE: 0
contains a failure signature: 0
```

`PROCESS_GONE` is emitted by the *remote* command, so an unreachable host produces no stdout at all
and the monitor **degrades to silence rather than to a false alarm.** Better than feared, and it
relocates the defect rather than removing it: **silence now has two causes — healthy-with-no-
milestone, and unreachable — and the instrument cannot separate them.** A watcher cannot distinguish
a dead process from an unreachable one, and that is a property of remote watching, not a
misconfiguration.

The monitor was therefore **stopped rather than left armed**, because its only possible output
during the blackout is a window-elapsed notice reading `at 0/381`, which invites exactly the
misreading the standing instruction forbids.

**No relaunch.** A second process on a 16 GB card with 13.8 GB resident would OOM, the first is
almost certainly still generating, and **the output file is append-only — a relaunch would
interleave two streams into one artifact**, which is precisely the ambiguity this panel has been
built all night to avoid.

**Also caught in the same check, and it is this file's own recorded trap: `gcloud ... | head -4`
reported `exit=0` while printing the auth error.** `$?` after a pipe is `head`'s status. The error
was visible only because the OUTPUT was read; an exit-code check would have passed. Third instance
of the PIPESTATUS trap in this project.

**When auth returns: re-probe before concluding, and compare the row count against 82 rather than
against expectation.** If rows advanced across the blackout that is positive evidence the run was
unaffected, rather than an absence of alarm. **A reading dates itself.**

### Finding 50 — DrugAssist leads the scaffold ALL column and loses every other measure

**Date**: 2026-12-27 · `data/baselines/e2dev_drugassist/e2dev_drugassist_K10.jsonl`,
sha256 `26cd1df791d2ed0838618185c88293a15f3c87dce13028b2b5a4f42fbec5a2d3`, 5,914,603 bytes,
3,810 rows = 381 queries x exactly 10 attempts. Local copy hash-verified against the host.

**The run survived the auth blackout and we have positive evidence, not an absence of alarm:**
rows advanced **82 -> 381** between the last measured reading and the first post-blackout one.
Wall 11,713 s at **3.07 s/attempt**, peak **13.097 GiB of 15.773**, batch_size 1, fp16, Mode B,
prompt contract verified byte-identical.

**The watched figure resolved, with both denominators:**

```
parse rate   n=80    75%          <- flagged as inside noise WHILE it was 75%
             n=640   80%
             n=3,810 82.0%  (3,123 ok)        E1Dev: 85.1% (1,958 of 2,300)
```

Predicted, not accommodated afterwards.

#### The result, and it is the trivial-pass stratum's sharpest demonstration

```
E2Dev, K=10 (the budget every arm here generated). Morgan r=2/2048/chirality ON;
Bemis-Murcko via MolToSmiles, stereo PRESERVED.

arm              scaffold ALL   trivial-pass   changing   NOVEL    parent copies   U_K
drugassist        171/381 (1st)  166/185        5/196      8/256    535 (14.0%)     4
mol2mol           168/381        151/185       17/196     29/256     14  (0.4%)     8
rules_frequent    154/381        150/185        4/196      5/256      0  (0.0%)     8

exact recovery D  drugassist 2/381   mol2mol 42/381   rules_frequent 12/381
paper        P    drugassist 3/381   mol2mol 114/381  rules_frequent 36/381
```

**The ALL column ranks DrugAssist FIRST. Every other measure ranks it LAST.** It reaches the top
of that column by **returning the parent 14.0% of the time** — 535 attempts of 3,810, against
mol2mol's 0.4% and the rule arms' 0.0% — and a returned parent retains the parent scaffold by
construction. Its unique non-parent yield is **4 against 8**, so it explores half as much chemistry.

**This is why Scaffold Hit@K must never be printed as a single number, and why retention needs
parent copies in the same cell.** Both rules were in place before this arm was scored; had the ALL
column shipped alone, DrugAssist would have led the scaffold table of a panel on which it recovers
**2 of 381** references.

Paper-clustered paired intervals, publication as the resample unit, 124 papers / 381 queries:

```
drugassist - mol2mol         D  -0.1050 [-0.1638, -0.0529]   excludes 0
drugassist - mol2mol         P  -0.2913 [-0.3887, -0.1971]   excludes 0
drugassist - rules_frequent  D  -0.0262 [-0.0612, +0.0000]   spans 0 (at the rule null)
drugassist - rules_frequent  P  -0.0866 [-0.1332, -0.0450]   excludes 0
```

**DrugAssist sits at or below the rule baseline on exact recovery and below it at paper level.**
Its K=25 and K=50 cells are **UNAVAILABLE** — a budget never generated, never a zero.

**The decoding confound travels with this number**: temperature 0.7 / top_p 0.9 / top_k 40 are
OURS, not upstream's, since `blazerye/DrugAssist-7B` publishes no recommended sampling
configuration. **A weak DrugAssist result may be ours and not the model's**, and that sentence
belongs in the same paragraph as the figures.

### Finding 51 — The scaffold ALL column nearly INVERTS the recovery ranking on five arms

**Date**: 2026-12-27 · E2Dev, n=381, **K=10 for every arm** — the trained arms generated K=10, and
mol2mol/rules are TRUNCATED from their K=50 streams, which is the free direction. Morgan
r=2/2048/chirality ON; Bemis-Murcko via `MolToSmiles`, stereo PRESERVED.

M1: 12 shards concatenated, **381/381 queries, 0 missing / 0 extra / 0 duplicated**, exactly 10
attempts each. **381 of 381 recomputed prompt sha256 match the stored field** — a hash-verified
cross-check against a stored prompt, which is the stronger of the two provenance routes.

```
arm              D exact   E      P       | scaff ALL  trivial  changing  NOVEL | par.copy  U_K
mol2mol          42/381    61    114      |  168 (3rd)   151      17       29   |   0.4%     8
M1 (trained)     15/381    23     47      |  173 (1st)   159      14       18   |   2.0%     9
rules_frequent   12/381    19     36      |  154 (5th)   150       4        5   |   0.0%     8
rules_random     10/381    17     28      |  155 (4th)   151       4        5   |   0.0%     8
drugassist        2/381     2      3      |  171 (2nd)   166       5        8   |  14.0%     4
```

**The two columns nearly invert.** Scaffold ALL ranks **M1 1st, DrugAssist 2nd, mol2mol 3rd**;
exact recovery ranks **mol2mol 1st and DrugAssist LAST** — 2 of 381 against 42 of 381. DrugAssist
reaches 2nd place in that column by **returning the parent 14.0% of the time**, 7x M1 and 35x
mol2mol, and a returned parent retains the parent scaffold by construction.

**The NOVEL stratum — the one that cannot be earned by conservatism — tracks recovery instead:**
mol2mol 29 > M1 18 > drugassist 8 > rules 5. **That is the stratum doing the job it was specified
for**, and it was specified before any of these arms were scored.

#### The result on the trained arm, with clustered intervals

Paper-clustered paired bootstrap, publication as the resample unit, 124 papers / 381 queries:

```
M1 - drugassist        D  +0.0341 [+0.0118, +0.0613]   excludes 0   M1 WINS
M1 - mol2mol           D  -0.0709 [-0.1325, -0.0101]   excludes 0   M1 LOSES
M1 - rules_frequent    D  +0.0079 [-0.0361, +0.0506]   SPANS 0      INDISTINGUISHABLE
M1 - rules_frequent    P  +0.0289 [-0.0288, +0.0848]   SPANS 0      INDISTINGUISHABLE
```

**M1 is not separable from a rules baseline on exact recovery, and loses to an off-the-shelf MMP
model.** This reproduces E1Dev's finding — mol2mol ahead of every trained arm — on a panel **8.3x
larger**, with paired intervals clustered on the publication rather than a 46-query count, and it
is the first time the trained-vs-rules contrast has had the power to return a real interval rather
than a wide one.

M1 status `ok` **86.4%**, parent copies **2.0%**, U_K median **9**.

**Three things this is NOT.** It is not a K=50 result — M1's K=25/50 cells are **UNAVAILABLE**, a
budget never generated. It is not an architecture comparison — M2 and M3 are still running. And
DrugAssist's weak showing carries its decoding confound: temperature 0.7 / top_p 0.9 / top_k 40 are
**ours**, not upstream's.

### Finding 52 — Parent copies ARE counted, and excluding them moves DrugAssist from 2nd to LAST

**Date**: 2026-12-27 · E2Dev, n=381, K=10. Read from the implementations rather than assumed:

```
scaffold_strata.py:197   gs = {scaffold(g) for g in stream[q][:K]}   NO parent filter
e2dev_full_table.py      got_s = {scaffold(x) for x in got}          NO parent filter
```

**Parent copies are INCLUDED**, so the explanation that DrugAssist's scaffold ALL standing comes
from its 14.0% parent copying is testable rather than vacuous. **Measured, both versions on the
record, with the metric NOT adjusted to make the explanation hold:**

```
arm              scaff INCL   scaff EXCL   delta
mol2mol           168/381      168/381      +0
M1                173/381      167/381      -6
rules_frequent    154/381      154/381      +0
rules_random      155/381      155/381      +0
drugassist        171/381      147/381     -24     <- 2nd place becomes LAST
```

**The explanation is CONFIRMED quantitatively.** DrugAssist loses **24 of 171** scaffold hits to
parent exclusion — 4x M1's loss and the only arm whose rank changes. Excluding parents the order
is mol2mol 168 ~ M1 167 > rules 154/155 > **drugassist 147**, which agrees with every other
measure instead of inverting them.

**And the NOVEL stratum is IMMUNE by construction: identical counts under both rules** (29 / 18 /
5 / 5 / 8). A novel scaffold differs from the parent's by definition, so a parent copy can never
score there. **That is a structural guarantee rather than an empirical observation**, and it is
the reason NOVEL is the parent-copy-proof column.

#### The NOVEL ordering does NOT survive a paired interval

Paper-clustered paired bootstrap, 10,000 resamples, resample unit the publication, 105 papers:

```
M1 - rules_frequent   +0.0508 [+0.0000, +0.1060]   W/L 18/5   SPANS 0
M1 - rules_random     +0.0508 [+0.0048, +0.1049]   W/L 18/5   excludes 0
M1 - drugassist       +0.0391 [+0.0041, +0.0772]   W/L 15/5   excludes 0
mol2mol - M1          +0.0430 [-0.0317, +0.1194]   W/L 24/13  SPANS 0
```

**18 against 5 of 256 reads as a 3.6x ordering and SPANS ZERO against `rules_frequent`.** Quoting
those counts as a ranking was the same move as ranking on a marginal median, and the interval
withdraws it. **mol2mol's 29 against M1's 18 also spans zero.**

**The sharpest evidence that this sits on a boundary rather than near one: `rules_frequent` and
`rules_random` are themselves statistically indistinguishable (established twice, by McNemar and
by clustered bootstrap), yet M1 beats one and not the other on IDENTICAL point estimate +0.0508
and IDENTICAL W/L 18/5.** A verdict that flips between two arms that cannot be told apart is a
property of the boundary, not of M1. Neither direction should be quoted as a finding.

### Finding 53 — M3 partial: a STRIDED systematic sample, and every trained-arm contrast spans zero

**Date**: 2026-12-27 · M3 at 8 of 12 shards, **256 of 381 queries**, K=10.

**The completed set is a STRIDED SYSTEMATIC SAMPLE, not a prefix — checked before describing it.**
Shard 00 holds panel indices 0, 12, 24 … 372; with shards 00–07 done the completed set is
`index mod 12 < 8`, spanning indices **0 to 379** with step sizes {1, 5}.

```
is it a PREFIX?   False
index min/max     0 / 379     (the full panel's span)
```

**That matters for interpretation**: a prefix would sample whatever ordering the panel was built
in, while a stride spans the whole panel, so this partial is far more representative than a
prefix of the same size. The artifacts were also found by SEARCHING rather than by guessing — the
first glob, at the path M1 uses, returned **0 shards**, which is the empty-glob zero; M3 writes to
`/mnt/covfout/e2dev_gen/M3/`.

#### Recovery on the exact 256-query intersection, every arm restricted to it

```
arm              K=1              K=5              K=10
                 D    E    P      D    E    P      D    E    P
mol2mol           9   12   32     22   27   67     27   34   73
M3                1    1    2      7    9   16     12   15   33
M1                0    0    0      5    6   13      7   10   27
rules_frequent    0    1    4      2    5   14      4    8   20
```

**M3 recovers 12 of 256 against M1's 7 — the best trained arm, as on E1Dev — and mol2mol leads
both at 27.**

#### Every trained-arm contrast spans zero

Paper-clustered paired bootstrap, 107 papers / 256 queries:

```
M3 - M1               D  +0.0195 [-0.0041, +0.0468]   SPANS 0
M3 - rules_frequent   D  +0.0312 [+0.0000, +0.0662]   SPANS 0 (boundary)
M3 - mol2mol          D  -0.0586 [-0.1204, +0.0000]   SPANS 0 (boundary)
M3 - mol2mol          P  -0.1562 [-0.2538, -0.0603]   excludes 0  M3 LOSES
```

**So "M3 is the best trained arm" is a POINT ESTIMATE and not an established ordering** — it is not
separable from M1, nor from a rules baseline, and it loses to mol2mol at paper level.

#### The chemistry columns disagree with the recovery ordering, and that is the finding

```
arm              scaff     novel    recall  valid  parcopy  U_K  divers  maxTan  NULL
M3              104/256    7/170    0.0136  0.856   0.045    9   0.588   0.800  0.707
M1              118/256    9/170    0.0073  0.873   0.018    9   0.590   0.797  0.707
mol2mol         115/256   17/170    0.0439  0.866   0.005    7   0.372   0.791  0.707
rules_frequent  100/256    2/170    0.0042  0.891   0.000    8   0.348   0.836  0.707
```

**M3 has ~2x M1's direct recovery and reference recall while scoring BELOW M1 on both scaffold
columns** — 104 against 118 overall and **7 against 9 on NOVEL**. It also copies the parent **2.4x
more often** (4.45% against 1.84%).

**~~Recovering more references and reaching fewer novel scaffolds are not in tension once the
parent-copy column is read beside them.~~ WITHDRAWN -- the direction runs BACKWARDS.** Parent
copies are COUNTED in scaffold recovery (Finding 52), so parent copying INFLATES scaffold ALL. M3
copies 2.4x MORE than M1, so that column pushes M3 **UP**, and it is still 14 below. **The
parent-copy column does not dissolve the tension, it DEEPENS it**: whatever produces the gap must
be large enough to overcome M3's own parent-copy surplus, making the effect bigger than the raw
gap suggests rather than smaller.

**Measured on the same 256 intersection rather than argued:**

```
arm          scaff INCL   scaff EXCL   delta   parcopy
M3            104/256      101/256      -3     0.0445
M1            118/256      113/256      -5     0.0184
mol2mol       115/256      115/256      +0     0.0047
drugassist    118/256      101/256     -17     0.1437

M3 - M1 gap INCLUDING parents  -14  (104 vs 118)
M3 - M1 gap EXCLUDING parents  -12  (101 vs 113)
```

**The gap SURVIVES parent exclusion**, narrowing only from -14 to -12, so parent copying accounts
for at most 2 of the 14 hits. **M1 loses MORE hits to exclusion than M3 in absolute terms (-5
against -3) despite copying less than half as often** -- the binding quantity is whether a parent
copy was the ONLY molecule scoring that query's scaffold, not the copy rate.

**The gap is therefore REAL, about the chemistry, and UNEXPLAINED.** It is recorded as unexplained
rather than given an account composed to dissolve it.

**The shape of the error, since it is this project's most persistent one**: an explanation written
to resolve a tension arrives already feeling checked. This one was better disguised than most
because the number it appealed to was real and sitting in the printed table -- it simply pointed
the other way, and reading the direction took one subtraction that was never done.

**Partial-population caveat in every cell: n=256 of 381, strided, M3 still running.** No
final-superiority claim is made from it.

### Finding 54 — The prompt axis is FINALLY held fixed, and with it fixed M1 ties its frozen control

**Date**: 2026-12-27 · E2Dev, M1 (trained, K=10) against M0-Y (frozen matched control, K=50
truncated to the **K=10 prefix**), exact intersection **n=160 queries**.

#### The schema trap, enumerated before anything was classified

```
predictions.jsonl                  1,600 rows, `smiles` empty on ALL      -> a clean zero
biu-...-shardNN.predictions.jsonl  the NAMED scoreable file; `smiles` ALSO empty
traces.jsonl                       product_canonical 0/1600, untagged_canonical 1382/1600
raw_log.jsonl                      per-attempt prompt text + attempt_uid
```

**Even the file designated as scoreable has no molecules**, because M0-Y emitted **no tagged
product at all**. The molecules exist only in `traces.untagged_canonical`. **So the two parse
policies are not two strictnesses of one reading — they are two different FIELDS**, and both are
applied symmetrically to both arms.

#### The prompt axis is held fixed, verified rather than assumed

```
queries with BOTH prompts stored   160 of 160
byte-identical                     160 of 160
```

**This is the first M1-vs-frozen comparison in the project where the prompt is provably the same
string.** The historical M0-Y comparison was confounded precisely here — that arm ran 47 minutes
before the output contract existed — and the confound is **absent** this time. The comparison is
therefore a matched one by measurement, not by assertion.

#### Training installs the output contract, and the 2x2 separates it from chemistry

```
arm     closed+valid  closed+NOvalid  unclosed+valid  unclosed+none   closure rate
M0-Y          9             0              7009            982        9/8000  = 0.1%
M1         3292             0                 0            518     3292/3810  = 86.4%
```

**M0-Y closes a product tag on 0.1% of attempts while producing a valid molecule on 87.7%.** The
frozen model generates chemistry and will not adopt the format. **M1 closes on 86.4% and has ZERO
unclosed-but-valid attempts**, so its contract and permissive readings coincide exactly. That is
the output-contract finding, reproduced on a second panel with the prompt held fixed.

#### And with the prompt fixed, the chemistry is a TIE

```
                      M1 contract   M0-Y contract   M0-Y permissive
FULL n=160    K=1      0 (0.0%)       0 (0.0%)        2 (1.2%)
              K=5      2 (1.2%)       0 (0.0%)        4 (2.5%)
              K=10     3 (1.9%)       0 (0.0%)        5 (3.1%)
REDUCED n=150 K=10     3 (2.0%)       0 (0.0%)        5 (3.3%)
```

Paired, paper-clustered, 10,000 resamples — **every contrast spans zero:**

```
M1 - M0Y contract    K=10  +0.0187 [+0.0000, +0.0432]  W/L/T 3/0/157  spans 0
M1 - M0Y permissive  K=10  -0.0125 [-0.0380, +0.0122]  W/L/T 2/4/154  spans 0
```

**Under the contract M1 leads 3-0 and under recovery M0-Y leads 4-2, and neither is significant.**

#### The 3.9%-versus-3.9% coincidence does NOT survive the intersection

It was treated as the hypothesis under test, not the background. **On identical queries it fails:**

```
quoted on DIFFERENT populations   M0-Y permissive 5/128 = 3.9%   M1 15/381 = 3.9%
measured on the SAME 160 queries  M0-Y permissive 5/160 = 3.1%   M1  3/160 = 1.9%
```

**M1 falls from 3.9% to 1.9% when restricted to the queries M0-Y also ran, so the agreement was an
artifact of two different denominators.** Two rates agreeing on different populations is exactly
the coincidence this project has been bitten by, and the intersection is what settles it.

**Ceiling saturation: 10 of 160 queries hit the token limit on 100% of attempts** — structurally
unscoreable at a 192-token budget, not evidence about the model. **Both denominators are reported
and NO verdict changes between them** (1.9% -> 2.0%, 3.1% -> 3.3%).

### Finding 55 — WITHDRAWN: "strided therefore representative". A stride covers the index, not the difficulty

**Date**: 2026-12-27. I wrote that M3's strided completed set is "far more representative than a
prefix of the same size". **Withdrawn.** Verified independently on the same artifacts:

```
arm              M3-completed 256    remaining 125      ratio
M1                7/256 =  2.73%     8/125 =  6.40%     2.34x
rules_frequent    4/256 =  1.56%     8/125 =  6.40%     4.10x
mol2mol          27/256 = 10.55%    15/125 = 12.00%     1.14x
drugassist        0/256 =  0.00%     2/125 =  1.60%      n/a
```

**The remaining queries recover at more than twice the rate for M1 and FOUR times for
`rules_frequent`.** The mod-12 breakdown shows the mechanism: M1's 15 hits sit at positions
{1,3,5,6,7,8,9,10,11}, and the four positions belonging to the unrun shards (8,9,10,11) carry 8
of them against 7 across the eight completed positions.

**A stride guarantees coverage of the INDEX SPACE and guarantees nothing about the distribution
of difficulty ALONG it.** The panel's construction order evidently correlates with recovery, so
striding and representativeness are independent properties and I conflated them.

**What survives**: matched intersections remain valid, because both arms face the same queries.
**What does not**: any extrapolation of M3's relative standing to the full panel. **M3's 12 of 256
against M1's 7 is a matched partial and nothing more**, and the absolute rates on this subset are
NOT estimates of the panel's rates.

### Finding 56 — The matched 160-query table, and a `is_parent_copy` field that is vacuously False

**Date**: 2026-12-27 · M0-Y and M1, **both on the exact 160-query intersection at the K=10
prefix** — 1,600 attempts each, same population.

**This replaces an earlier table of mine that compared 8,000 M0-Y attempts (K=50 over 160
queries) against 3,810 M1 attempts (K=10 over 381 queries)** — two unmatched denominators drawn
from two different populations, **the same defect that manufactured the 3.9% coincidence**, in
the table built to analyse it. The complete-panel measurements are preserved separately.

```
arm     attempts  closed  valid  closure  validity  parcopy  U_K  diversity
M0-Y      1,600        2  1,400   0.0013   0.8750   0.0569    6     0.459
M1        1,600    1,353  1,353   0.8456   0.8456   0.0131    9     0.587
```

**Matched, M1's closure is 84.56% and M0-Y's is 0.13%.** M0-Y is the MORE valid arm (87.50%
against 84.56%) and the less formatted one — it generates chemistry and will not adopt the
contract. M1 yields 50% more unique non-parent molecules (9 against 6) and is more internally
diverse.

#### The stored `is_parent_copy` field is vacuously False on every row

```
stored is_parent_copy True    0 of 8,000
canonical comparison True   407 of 8,000
product_canonical non-empty   9 of 8,000
```

**The field is computed on the TAGGED product, which this arm does not emit, so `False` records
that there was nothing to test rather than that no parent was returned.** Trusting it would have
reported **0% parent copying for an arm that copies ~5%** — and a frozen control that never
returns the input is exactly the flattering result nobody would question.

**CORRECTED — the two rates have DIFFERENT BASES and I attached one to the other's count.**
407 of 8,000 is **5.0875%**, not 5.7%; 5.6875% is the MATCHED figure over a different denominator:

```
FULL stream,  K=50, 160 queries   407 of 8,000 = 5.0875%
MATCHED,      K=10 prefix, 160 q   91 of 1,600 = 5.6875%
```

**Both are correct for their own base**, and quoting the matched RATE in the same sentence as the
full-stream COUNT is a rate from one denominator attached to a count from another — the precise
defect corrected one finding earlier, repeated while writing up its correction.

**And the reconciliation yields something neither figure showed alone: the rate RISES in the K=10
prefix (5.69% against 5.09%), so M0-Y's parent copies are FRONT-LOADED** — early attempts return
the input more often than later ones. That is a property of the arm's sampling, visible only
because the two bases were reconciled rather than one being replaced by the other.

Sixth instance of an absence rendering as a measurement, and the first where the misleading value
is a **boolean** rather than a count: `False` has no denominator to print beside it, so the
cheap control that has caught the others — count it a different way and print both — is the only
one available.

### Finding 57 — The peptide scope rule exists, is reasoned, and has NO CALLER anywhere

**Date**: 2026-12-27. The approved rule was RECOVERED, not invented:

```
src/sarsmith_model/data/preflight.py
  SMARTS      [NX3][CX4H1,CX4H2][CX3](=[OX1])[NX3]        backbone amide bonds
  threshold   PEPTIDE_BACKBONE_BOND_THRESHOLD = 10        >= 10 is OUT OF SCOPE
  subject     the PRODUCT
  unparseable -> None (UNKNOWN), never 0
  action      QUARANTINE, never delete
```

Its own comment records why 10 and not 12: at >=12 the catch happens to equal exactly the 19
rows that failed a token budget, **"a criterion whose catch happens to equal the rows that failed
a different test is a list wearing a rule's clothes"**, and `doc_125277` splits 6/3 under it.
`PEPTIDE_SCOPE_NOT_TAKEN` records broader readings (>=3: 183 rows/23 papers; >=5: 87/15) as
measured but deliberately NOT applied.

**The criterion reads the reference STRUCTURE and never any model output**, so applying it cannot
select the benchmark on the outcome.

#### How the peptides got in: nothing calls the rule

```
build_e2dev.py                           references to the rule:  0   (printed, not assumed)
src/sarsmith_model/data/panels.py                                 0
src/sarsmith_model/data/cli.py                                    0
any caller outside preflight.py                                   NONE
```

**A documented constraint with no mechanism** — the shape this project has recorded three times
before, now holding the scope boundary of a small-molecule experiment.

#### The leak is in TRAINING as well as dev, which is the consequential half

```
population                      rows   caught   rate    papers
matched_core_train_v1.jsonl     9,659     177   1.83%      15
matched_core_dev_v1.jsonl         447      21   4.70%       1
dev_regression_v1.jsonl            24       0   0.00%       0
overfit_v1.jsonl                   12       0   0.00%       0
E2Dev panel (queries)             381      28   7.35%       4
```

**177 out-of-scope rows over 15 papers are in the uncapped E2 training population.** 0 unparseable
anywhere, so no row is being silently treated as a small molecule.

#### Representability: the scope rule and the 192-token budget coincide EXACTLY

Reference PRODUCTS tokenized with the pinned `ChemDFM-v2.0-14B` tokenizer. **This measures whether
a budget could ever EXPRESS the answer, separately from whether a model found it. No budget was
changed.**

```
budget                   subset       refs expressible     queries fully expressible
192 (M1 / M0-Y)          small-mol    1292/1292 = 100.0%    353/353 = 100.0%
192 (M1 / M0-Y)          peptide         0/87  =   0.0%      0/28  =   0.0%
384 (M2 / M0-HSY)        small-mol    1292/1292 = 100.0%    353/353 = 100.0%
384 (M2 / M0-HSY)        peptide        40/87  =  46.0%      4/28  =  14.3%

reference product tokens   small-mol  median  37, p90  69, max 135
                           peptide    median 415, p90 557, max 583
```

**At 192 tokens the approved scope rule and the representability boundary are the SAME
partition**: every one of the 353 non-peptide queries is fully expressible and not one of the 28
peptide queries is. **The rule is therefore not only a scope choice at this budget — it coincides
exactly with "could this question be answered at all".**

That the two agree is what makes the 192-token exclusions defensible **without** selecting on the
outcome: the partition is derivable from the references and the tokenizer alone, with no
generation involved. **At 384 they come apart** (46% of peptide references become expressible), so
the coincidence is a property of the 192 budget and must not be stated as a general identity.

**The original 381-query evaluation is preserved intact; the small-molecule-only analysis is an
ADDITION with both denominators carried.**

### Finding 58 — Small-molecule-only re-scoring: every numerator is UNCHANGED

**Date**: 2026-12-27 · The approved peptide rule applied to E2Dev. **Both denominators carried;
the original panel preserved intact and the small-molecule analysis ADDED beside it.**

```
ORIGINAL (preserved)          381 queries, 1,379 references
SMALL-MOLECULE-ONLY (added)   353 queries, 1,292 references
excluded by the approved rule  28 queries,    87 references
```

#### Not one arm recovered a reference on any excluded query

```
arm              hits on the 28 EXCLUDED    rate /381        rate /353
mol2mol               0 of 28               42 = 11.02%      42 = 11.90%
M1                    0 of 28               15 =  3.94%      15 =  4.25%
rules_frequent        0 of 28               12 =  3.15%      12 =  3.40%
rules_random          0 of 28               10 =  2.62%      10 =  2.83%
drugassist            0 of 28                2 =  0.52%       2 =  0.57%
```

**Every numerator is identical. The exclusion moves only the denominator**, so every rate rises
proportionally and **no ranking changes at any K**.

**That zero is the independence requirement coming out right, and it is worth stating as
evidence rather than as a convenience.** The partition was derived from the references and the
tokenizer alone with no generation involved; it then turns out to remove only queries on which
every arm already scored zero. **Had the exclusion removed HITS, that would be the signature of
selecting the benchmark on the outcome** — the failure mode the independence rule exists to
prevent. It removed none.

It also corroborates the representability result from the other direction: **0 of 87 peptide
references are expressible at 192 tokens, and 0 of 87 were recovered.** An arm cannot recover
what its budget cannot emit, and both measurements — one structural, one observed — agree.

**The two peptide counts in circulation are DIFFERENT CRITERIA and both ship, each labelled:**

```
31 queries   parent/reference at >= 150 CHARACTERS       (length proxy)
28 queries   product at >= 10 BACKBONE AMIDE BONDS       (the APPROVED rule, applied here)
```

Neither is wrong; they measure different things, and a reader seeing two counts without their
criteria will assume one is a mistake.

### Finding 59 — M1's edits are the CLOSEST to the literature; mol2mol wins by being MORE conservative than chemists

**Date**: 2026-12-27 · E2Dev n=381, K=10, valid NON-PARENT products only. Morgan r=2/2048/
chirality ON; Bemis-Murcko, stereo preserved. **No new annotation — every number comes from
molecules already generated.**

The question this exists to answer: **is the higher diversity productive exploration or excessive
chemical deviation?** The reference row is the **TARGET** distribution — the parent→reference
transformations medicinal chemists actually published for these same parents — **not a null to
beat.**

```
arm              n_mols  Tanim  dHeavy    dMW  dRings  scafRet  MMPlike  failed
LITERATURE         1379   0.64   +3.00  +33.03    0.00    0.337    0.521      --
mol2mol            3278   0.68    0.00  -10.00    0.00    0.558    0.775     518
M1                 3215   0.61    0.00   +0.99    0.00    0.307    0.514     518
M3                 2077   0.61   +1.00  +16.00    0.00    0.234    0.498     369
rules_frequent     3438   0.73   +2.00  +28.05    0.00    0.401    0.823     372
drugassist         2588   0.68   +4.00  +62.09    0.00    0.479    0.711     687
```

#### The answer: NOT excessive deviation

**M1's edit distribution is the closest to the published literature of any arm on the three axes
that describe the KIND of edit:**

```
                 literature    M1       mol2mol
Tanimoto            0.641     0.61      0.68      M1 |d| 0.031 vs mol2mol 0.038
scaffold retained   0.337     0.307     0.558     M1 nearly exact; mol2mol 1.66x the literature
MMP-like            0.521     0.514     0.775     M1 nearly exact; mol2mol 1.49x the literature
```

**mol2mol recovers 2.8x more references while making edits MORE CONSERVATIVE than the chemists
did** — retaining the parent scaffold on 55.8% of products where the literature retains it on
33.7%, and MMP-like on 77.5% against the literature's 52.1%. **It is not matching the literature
better; it is sitting inside a narrower, safer region that happens to contain the answers.**

**So the "excessive deviation" reading is REFUTED for M1 on edit kind.** M1 is not wandering
outside the space chemists work in — it reproduces that space almost exactly and still lands
less often.

#### Where M1 genuinely differs: the MAGNITUDE, not the kind

```
                 literature    M1
d heavy atoms       +3.00      0.00
d MW              +33.03      +0.99
```

**The literature GROWS the molecule — median +3 heavy atoms and +33 Da — and M1's median edit
changes size not at all.** So M1's edits are literature-like in KIND and smaller in MAGNITUDE:
it swaps rather than extends. **That is a specific, actionable difference**, and it is the
opposite of the deviation hypothesis.

**Stated as a limit rather than glossed**: these are medians over ALL generated molecules, not
over hits, so they describe what each arm PROPOSES and not why a proposal succeeds. **Nothing
here establishes that the size gap CAUSES the recovery gap** — that needs the hit-conditioned
distribution, which is a different measurement. `d_rings` and `d_stereo` are 0 at the median for
every arm including the literature, so neither separates anything on this panel.

Failed attempts are reported beside the molecule counts because **an arm that fails more is not
thereby a more conservative chemist**: DrugAssist's 687 failures and its +62 Da median are
independent facts about it.

### Finding 60 — The shuffled-query control passes, and a GOAL-BLIND arm passes it hardest

**Date**: 2026-12-27 · E2Dev n=381, K=10, **20 independent DERANGEMENTS** (no query keeps its own
parent). Statistic: per-query |arm − literature| on each axis, **equal query weighting**, so a
heavily-referenced publication cannot carry the claim. Morgan r=2/2048/chirality ON; Bemis-Murcko,
stereo preserved.

```
arm              axis        REAL     DERANGED (mean of 20)   ratio    perm p
M1               tanimoto   0.1182    0.5683 +/- 0.0048       4.81x    0.048
                 d_heavy    3.0000    7.6250 +/- 0.4220       2.54x    0.048
                 d_mw      46.0082  114.4518 +/- 7.1185       2.49x    0.048
mol2mol          tanimoto   0.1205    0.5719 +/- 0.0056       4.75x    0.048
                 d_heavy    3.5000    7.6250 +/- 0.3913       2.18x    0.048
rules_frequent   tanimoto   0.0888    0.5780 +/- 0.0043       6.51x    0.048
                 d_heavy    3.0000    9.9000 +/- 0.6245       3.30x    0.048
                 d_mw      49.8420  143.2311 +/- 6.5823       2.87x    0.048
```

`perm p = 0.048` is the FLOOR at 20 derangements (1/21 = 0.0476): **zero of 20 beat the real
pairing** for every arm and axis. The strongest result available at this seed count, and
resolution-limited — more seeds would only lower the floor.

#### The control PASSES, and it does not mean what it appears to

**`rules_frequent` scores the HIGHEST ratios — 6.51x on Tanimoto against M1's 4.81x — and it is
GOAL-BLIND BY CONSTRUCTION.** From the source, not inferred:

```
rules.py generate(vocab, parent_smiles, *, query_id, method, condition, seed, k)
                  ^^^ NO objective parameter of any kind

rules.py:19  "The point is to establish what a method with NO understanding of
              the objective recovers from the same parent"
```

**So this control measures PARENT-ANCHORING, which every parent-conditioned editor passes
trivially, and NOT objective-conditioning.** An arm that reads only the parent and never the goal
passes it more strongly than either model.

**Therefore M1's near-exact marginal match to the literature on Tanimoto, scaffold retention and
MMP-likeness remains UNESTABLISHED as evidence of conditional competence.** The control rules out
one failure mode — generating edits unrelated to the input molecule — and leaves the question the
user actually posed open.

**The control that WOULD answer it: derange the OBJECTIVE while holding the parent FIXED.** That
isolates goal-conditioning from parent-anchoring, and it is only meaningful for arms that read the
objective at all — so `rules` is structurally ineligible and must be reported as such rather than
scored at 0. This is the same shape as the plan-intervention refusal: only M3-M takes the plan as
an input, so a plan swap on the other arms is vacuous by construction.

#### An axis that produced a degenerate zero, reported rather than quoted

`scaffold_retained` returned DERANGED = **0.0000 exactly**, ratio 0.00x, p=1.000 — which reads as
"the derangement matches the literature perfectly". It does not:

```
literature per-query scaffold retention   median 0.0000
queries whose literature retention is EXACTLY 0   196 of 381 = 51.4%
```

Under derangement an arm almost never shares an unrelated parent's scaffold, so its retention is
0; for **the majority of queries the literature retention is ALSO 0**, so |0 − 0| = 0 and the
median distance is 0. **A degenerate agreement between two zeros, not a match.** The axis is
uninformative in this construction and its ratio must never be read as the derangement winning.

**Seventh instance of a zero that is an artifact of the instrument rather than a measurement** —
and this one appeared in the control built to validate the other measurements.

### Finding 61 — The chemical prediction HOLDS: M1 ties mol2mol exactly where the edit is isosteric

**Date**: 2026-12-27 · E2Dev n=381, K=10, Morgan r=2/2048/chirality ON; Bemis-Murcko stereo
preserved. **Strata declared in source before any result was read** and echoed at runtime.

**Multi-reference handling, because 185 of 381 queries (48.6%) carry more than one reference, max
54** — half the panel, not an edge case. A closest-reference rule would convert a MIXED query into
whichever kind its nearest reference happens to be, so instead: **strata are defined on
REFERENCES; a query is SCORED in S iff the arm recovered >= 1 reference lying in S; the
DENOMINATOR of S is queries holding >= 1 reference in S.** Equal query weighting by construction.
Query composition is printed beside every stratum (e.g. `dHeavy_1-2`: 192 members, 94 all-in, 98
mixed). 0 references unmeasurable.

```
stratum         n    mol2mol      M1          M3(256)     rules_freq   drugassist
retained      185  26  14.1%   6   3.2%    6   4.8%    7   3.8%    1  0.5%
changed       256  18   7.0%   9   3.5%    6   3.5%    5   2.0%    1  0.4%
mmp_like      252  35  13.9%  15   6.0%   12   7.3%    9   3.6%    2  0.8%
not_mmp_like  186   8   4.3%   0   0.0%    0   0.0%    3   1.6%    0  0.0%
grow          280  30  10.7%   6   2.1%    4   2.1%    2   0.7%    0  0.0%
isosteric      85   8   9.4%   8   9.4%    4   6.9%   10  11.8%    1  1.2%
shrink        101  10   9.9%   1   1.0%    4   6.5%    0   0.0%    1  1.0%
dHeavy_1-2    192  23  12.0%   5   2.6%    6   4.8%    2   1.0%    0  0.0%
dHeavy_3-5    151  13   8.6%   2   1.3%    2   1.9%    0   0.0%    0  0.0%
dHeavy_6+     122  10   8.2%   0   0.0%    0   0.0%    0   0.0%    1  0.8%
sim<0.4        38   0   0.0%   0   0.0%    0   0.0%    0   0.0%    0  0.0%
sim_0.4-0.6   125   8   6.4%   0   0.0%    0   0.0%    3   2.4%    0  0.0%
sim_0.6-0.8   214  30  14.0%   6   2.8%    4   2.9%    5   2.3%    1  0.5%
sim>=0.8      109   6   5.5%   9   8.3%    8  11.1%    4   3.7%    1  0.9%
```

#### The prediction from Finding 59 is confirmed by an independent measurement

Finding 59 measured that **M1's median edit changes molecular size not at all** (d_heavy 0,
d_MW +0.99) where the literature **grows** the molecule (+3.00, +33.03 Da) — "M1 swaps where
chemists extend". That predicts M1 should land when the answer is a same-size swap and miss when
the answer is an extension. **Paired, paper-clustered, 10,000 resamples:**

```
mol2mol - M1     stratum        diff [95% CI]                W/L     n_pap
                 retained       +0.1081 [+0.0462, +0.1852]   24/4     69   EXCLUDES 0
                 grow           +0.0857 [+0.0330, +0.1418]   28/4     99   EXCLUDES 0
                 shrink         +0.0891 [+0.0233, +0.1604]    9/0     65   EXCLUDES 0
                 dHeavy_1-2     +0.0938 [+0.0394, +0.1554]   21/3     92   EXCLUDES 0
                 dHeavy_3-5     +0.0728 [+0.0131, +0.1518]   13/2     73   EXCLUDES 0
                 dHeavy_6+      +0.0820 [+0.0198, +0.1631]   10/0     58   EXCLUDES 0
                 sim_0.6-0.8    +0.1121 [+0.0388, +0.1909]   26/2     87   EXCLUDES 0
                 isosteric      +0.0000 [-0.1529, +0.1327]    7/7     46   EXACT TIE
                 sim>=0.8       -0.0275 [-0.1351, +0.0714]    6/9     39   M1 LEADS ON POINTS
```

**mol2mol's advantage excludes zero in 9 of 15 strata, and the two exceptions are precisely the
isosteric and high-similarity ones.** On `sim>=0.8` M1 is AHEAD on points (8.3% against 5.5%,
W/L 6/9 in M1's favour) and M3 is highest of any arm anywhere in a similarity stratum at 11.1%.

**Two measurements of different quantities agreeing, where the second was predicted by the first,
is the cross-check this project asks for** rather than one number restated three ways.

#### The deflationary fact sitting in the same column

**`rules_frequent` — GOAL-BLIND by construction (Finding 60) — is the BEST arm in the isosteric
stratum: 10 of 85 = 11.8%, above both M1 and mol2mol at 9.4%.** So the one stratum where M1
reaches parity with an off-the-shelf MMP model is a stratum a vocabulary sampler wins outright.
**That forbids reading M1's isosteric parity as competence**, and it is the same lesson as the
shuffled-query control: the arm's strength lies where goal understanding is least needed.

`M1 - rules_frequent` spans zero in **every one of the 15 strata**, extending the whole-panel
result to every stratum rather than only the aggregate.

**M3 - M1 is separable in NO stratum**; three intervals have lo exactly +0.0000 (`changed`,
`isosteric`, `dHeavy_3-5`), which touches zero and is a boundary case rather than an exclusion.

#### Two properties of the strata themselves, stated so they are not over-read

- **`isosteric` and `dHeavy_0` are the SAME SET by construction** (d_heavy == 0 ⟺ |d_heavy| == 0),
  both 85 members with identical counts. **One observation printed twice, not two independent
  confirmations.**
- **The strata OVERLAP heavily by construction** — a reference in `grow` also lies in a d_heavy
  bin and a similarity bin — so the 9 exclusions are **not 9 independent tests**. Exploratory, no
  multiplicity correction across 15 strata x 3 contrasts; at alpha 0.05 the chance expectation
  over 45 tests is ~2.25 nominal hits, and 9 correlated exclusions concentrated in one contrast
  is a pattern rather than a count.
- **M1 recovers NOTHING in `not_mmp_like` (0/186), `dHeavy_6+` (0/122) and `sim_0.4-0.6` (0/125)**,
  where `rules_frequent` scores 3, 0 and 3. The trained arm never recovers a reference requiring a
  large or dissimilar transformation.

**Carried where it applies**: M0-Y's parent copies are front-loaded (the rate rises in the K=10
prefix, Finding 58-corr), so any K-stratified comparison involving that arm must not read a K=10
prefix rate as a whole-stream rate.

### Finding 62 — 81% of mol2mol's recoveries are UNIQUE to it, and the advantage survives the top publication

**Date**: 2026-12-27 · All 42 mol2mol direct recoveries on E2Dev (n=381, K=10) examined
individually. Morgan r=2/2048/chirality ON; Bemis-Murcko stereo preserved. Full per-query table in
`data/baselines/E2DEV_MOL2MOL_42.json`.

```
mol2mol-UNIQUE (NO other arm recovered that query)   34 of 42 = 81.0%
also recovered by  M1 4 · M3 3 · rules 1 · DrugAssist 1
distinct publications carrying a recovery            21
queries with exactly 1 reference                      8 of 42
reference character found: scaffold retained 26/42, median Tanimoto 0.704, median d_heavy +1
```

**Its advantage is not doing the same things better — it is finding queries nobody else finds.**
Only 8 of its 42 recoveries are shared with any other arm.

#### Concentration measured, and the advantage survives it

```
paper          queries  hits    rate
doc_111516          19     9   47.4%      5.0% of the panel, 21.4% of the hits
doc_71824            4     4  100.0%
doc_105119           6     4   66.7%
doc_62414            7     3   42.9%
panel-wide         381    42   11.0%

EXCLUDING doc_111516:  33 hits / 362 queries = 9.1%   (against M1's 3.9%)
```

**`doc_111516` is genuinely over-represented — 4.3x the panel rate — but removing it entirely
still leaves 9.1%, more than double M1's whole-panel figure.** So the advantage is concentrated
and **not carried by one publication**, which is the distinction a raw top-paper count cannot
make. `doc_71824` at 4 of 4 and `doc_105119` at 4 of 6 are the signature of congeneric series
where enumerating the right position succeeds repeatedly.

#### The attempt budget is NOT generous to mol2mol

```
K<=1   10      K<=4   27      K<=7   34      K<=10  42
K<=2   18      K<=5   33      K<=8   37
K<=3   22      K<=6   33      K<=9   40
```

**Hits accrue steadily all the way to K=10, with 9 of 42 (21.4%) arriving at attempts 6-10.** A
K=5 budget would have cost mol2mol a fifth of its recoveries. Median first hit is attempt 3.
**Stated because the obvious objection — that K=10 flatters the baseline — is refuted by its own
curve**; the arm is still finding new references when the budget ends.

#### Coordination with the overlap audit

The 42 query IDs are published in the JSON and handed to infer-owner as the **shared** definition
of the set, so the two halves of this question meet on the same queries rather than each side
defining them. Its answer is to be read as **OVERLAP, not MEMBERSHIP**: the mol2mol prior ships no
pair list, so any reconstruction yields eligibility and never inclusion.

**Carried from Finding 61**: mol2mol's advantage excludes zero in 9 of 15 strata and vanishes on
`isosteric` and `sim>=0.8`, so this per-query table and the stratified result describe the same
arm from two directions.

### Finding 63 — TWO goal-blind nulls disagree by more than any trained arm departs from them

**Date**: 2026-12-27 · E2Dev n=381, K=10, matched population of 225 queries scored by every arm.
Morgan r=2/2048/chirality ON; Bemis-Murcko stereo preserved. Objective categories **declared in
source before any result was read**; a query may match several and is counted in each.

The shuffled-query control (Finding 60) established PARENT-anchoring only. This asks the goal
question from generations already on disk, on CPU: **if an arm reads the objective, its edits
should differ between objective categories.** Categories: potency 184, selectivity 52, adme_pk 77,
safety_tox 24, physchem 26, synthesis 7, **uncategorised 95 (reported, not dropped)**.

#### mol2mol is a SECOND structural null, and the artifact says so itself

```
data/baselines/e2dev_mol2mol/predictions.jsonl
  goal_blind              True                 on 19,050 of 19,050 rows
  discarded_input_fields  ['objective']        on 19,050 of 19,050 rows
READINESS.md:59  "Goal-blind: it consumes the parent SMILES only"
```

**So two of the four arms cannot read the objective at all**, and 100% of their across-category
spread is parent composition. That was not planned — it was found by checking why mol2mol scored
highest on an axis where a null should not.

#### The two nulls bracket the trained arms, and disagree with each other more

```
arm (role)             tanimoto   d_heavy    d_mw      scafRet
rules_frequent (NULL)   0.0608     2.0000    27.6763    0.1000
mol2mol        (NULL)   0.0436     0.5000    25.4135    0.4000
M1             (trained)0.0827     1.0000    15.4950    0.3750
M3             (trained)0.0613     0.7500     6.0495    0.1333

d_heavy            nulls span 0.5000-2.0000   M1 and M3 INSIDE
scaffold_retained  nulls span 0.1000-0.4000   M1 and M3 INSIDE
d_mw               nulls span 25.41-27.68     both trained arms BELOW both nulls
tanimoto           nulls span 0.0436-0.0608   M1 above by 1.36x; the nulls differ by 1.39x
```

**The two goal-blind arms differ from each other by 4.0x on scaffold retention and 4.0x on
d_heavy — more than any trained arm departs from either of them.** That between-null disagreement
IS this instrument's resolution, and it is wider than the effect being looked for.

**So: no detectable objective-conditioning for any arm, and the test cannot resolve it.** Both
halves must be reported; the second is what stops the first being read as a strong negative.

**On `d_mw` the trained arms vary LESS across objective categories than methods that cannot read
the objective** (15.50 and 6.05 against 25.41 and 27.68) — the opposite direction from
conditioning, though equally inside the resolution limit.

#### The second null is the whole value of the measurement

**With `rules_frequent` alone, M1's scaffold-retention ratio of 3.75x would have read as a
positive signal. mol2mol — equally goal-blind, by its own recorded field — scores 4.00x, higher
than M1.** One null gives a ratio; two nulls give a ratio AND an error bar on the ratio. This is
Finding 60's lesson arriving sharper: there one goal-blind arm passed a control hardest; here two
goal-blind arms bracket the trained arms and disagree with each other by more than the effect.

**Bounded from ABOVE only, stated in the script's own output**: an arm could read the objective and
still propose similar edits, so a low ratio is consistent with weak conditioning OR with
conditioning that does not move these four descriptors. **The decisive test remains an
objective-derangement with the parent held fixed, which requires re-generation on a GPU** and is
structurally meaningless for the two goal-blind arms.

### Finding 64 — The literature distribution REPLICATES across panels, and matching it recovers NOTHING

**Date**: 2026-12-27 · E1Dev n=46 / 295 references, run with the **same script and policy** as the
E2Dev analysis. **Denominators kept separate throughout; the panels are never pooled.** Morgan
r=2/2048/chirality ON; Bemis-Murcko stereo preserved. Valid non-parent products, K=10.

```
E1Dev n=46        n_mols  Tanim  dHeavy    dMW  scafRet  MMPlike  failed
LITERATURE           295   0.63   +4.00  +52.68   0.329    0.529      --
mol2mol              413   0.69   -1.00   -6.82   0.550    0.755      47
M1                   414   0.62   +1.00  +14.03   0.285    0.546      38
rules_frequent       414   0.72   +2.00  +37.97   0.360    0.802      46
drugassist           304   0.67   +4.00  +68.16   0.464    0.724      68
```

#### Both halves of Finding 59 replicate on an independent panel

```
                      E1Dev (n=46)              E2Dev (n=381)
                   lit     M1    mol2mol     lit     M1    mol2mol
Tanimoto          0.633  0.62     0.69      0.641  0.61     0.68
scaffold retained 0.329  0.285    0.550     0.337  0.307    0.558
MMP-like          0.529  0.546    0.755     0.521  0.514    0.775
mol2mol / lit scafRet       1.67x                      1.66x
mol2mol / lit MMPlike       1.43x                      1.49x
```

**The literature's own edit character is nearly identical on two independently built panels**
(scaffold retention 0.329 vs 0.337, MMP-like 0.529 vs 0.521), which is what makes it usable as a
target at all. **M1 tracks it on both** — its E1Dev Tanimoto deviation is **0.008**, essentially
exact — and **mol2mol is more conservative than the chemists on both, at the same ratios.**

#### The qualification, delivered by an arm rather than argued

**DrugAssist has the LOWEST deviation from the literature of any arm on E1Dev** — d_heavy
deviation **0.0**, exactly the literature median, and Tanimoto deviation 0.033 — **and it recovers
0 of 46.**

**So matching the literature's marginal edit distribution is compatible with recovering nothing at
all.** That is the sharpest possible statement of why these marginals cannot establish conditional
competence, and it comes from a measured arm rather than from methodological caution. It also
means M1's near-exact match, replicated though it is, carries no recovery implication by itself.

Three measurements now point the same way and none of them is the others restated: the
shuffled-query control passes hardest for a goal-blind arm (F60); two goal-blind nulls bracket the
trained arms and disagree by more than the effect (F63); and the arm closest to the literature
recovers nothing (here).

#### A guard added to all four analysis scripts, not one

`data/baselines/e1dev_rules/predictions.jsonl` holds `frequent_edit` AND `random_edit`
concatenated — 4,600 rows over 46 queries — so a query-keyed append blends them and `[:K]` slices
ACROSS the arm boundary. That defect shipped once and survived two commits **because its headline
matched the reviewer's figure at K=50 by coincidence**. All four scripts now REFUSE a multi-arm
file without a `path#method_id` selector, proven in four directions:

```
REFUSE a blend                        ok
ACCEPT path#frequent_edit             ok -- 46 queries, 50 attempts
ACCEPT a single-arm file              ok -- NON-VACUITY, or the guard could refuse everything
REFUSE an absent method_id            ok
```

**The guard went into all four rather than the one that hit it**, because a guard present in three
scripts and absent from the fourth is how the defect returns. **E2Dev was verified UNAFFECTED by
counting `method_id` values rather than trusting the filenames**: its rules streams are separate
single-arm files, so Findings 59, 61 and 63 could not have been blended.

### Finding 65 — E1Dev replicates the isosteric/high-similarity pattern, and M1's only two hits BOTH land there

**Date**: 2026-12-27 · E1Dev n=46, K=10, same scripts and declared strata as Finding 61.
**Panels never pooled.** Multi-reference: **32 of 46 (69.6%), max 27** — even more than E2Dev's
48.6%, so reference-level strata with query-level scoring matter more here, not less.

**Stream/panel agreement checked before anything was read off it**: M1's E1Dev direct recovery is
0/1/2/6/**7** of 46 at K=1/5/10/25/50, and **7/46 at K=50 is the figure of record** — so the merged
panel and the generation stream are the objects the earlier work used.

```
E1Dev K=10       n   mol2mol        M1          rules_freq  drugassist
retained        23   4  17.4%    1   4.3%       0  0.0%      0  0.0%
mmp_like        38   6  15.8%    2   5.3%       0  0.0%      0  0.0%
grow            38   6  15.8%    1   2.6%       0  0.0%      0  0.0%
isosteric        9   0   0.0%    1  11.1%       0  0.0%      0  0.0%
dHeavy_3-5      22   5  22.7%    0   0.0%       0  0.0%      0  0.0%
sim_0.6-0.8     35   6  17.1%    0   0.0%       0  0.0%      0  0.0%
sim>=0.8        13   0   0.0%    2  15.4%       0  0.0%      0  0.0%
```

#### The direction replicates, and on E1Dev M1 LEADS those strata outright

```
mol2mol - M1   isosteric    -0.1111 [-0.3333, +0.0000]  W/L 0/1   n=9
               dHeavy_0     -0.1111 [-0.3333, +0.0000]  W/L 0/1   n=9
               sim>=0.8     -0.1538 [-0.3846, +0.0000]  W/L 0/2   n=13
               dHeavy_3-5   +0.2273 [+0.0909, +0.4091]  W/L 5/0   EXCLUDES 0
               sim_0.6-0.8  +0.1714 [+0.0571, +0.3143]  W/L 6/0   EXCLUDES 0
```

**On both panels the ONLY strata where M1 is at or ahead of mol2mol are `isosteric`/`dHeavy_0` and
`sim>=0.8`** — a tie on E2Dev (7/7, +0.0000), an outright lead on E1Dev (1/9 and 2/13 against 0/9
and 0/13). **Both E1Dev intervals have hi exactly +0.0000: they TOUCH zero and are boundary cases,
not exclusions**, on 9 and 13 queries.

**And the sharpest single number: both of M1's two E1Dev K=10 hits fall in `sim>=0.8`.** With only
two hits that is an observation and not a rate, stated as such.

Only 2 strata exclude zero here against 9 on E2Dev — **the difference is power (46 against 381
queries), not a disagreement between panels.** `rules_frequent` and `drugassist` score 0 in every
stratum, consistent with their 0/46 direct recovery of record.

#### The shuffled control replicates INCLUDING both of its defects

```
arm              tanimoto ratio   d_heavy   d_mw    scaffold_retained
M1                    5.43x        3.55x    3.69x       0.06x
mol2mol               5.46x        2.77x    2.33x       0.07x
rules_frequent        5.26x        2.69x    2.41x       0.00x
```

**All three arms pass at the permutation floor (p=0.048, zero of 20 derangements beating real),
and the goal-blind arm is indistinguishable from the trained one — 5.26x against 5.43x.** On E2Dev
the goal-blind arm was HIGHEST; here all three are tied. Either way the control separates nothing,
reproducing Finding 60 on an independent panel.

**The degenerate `scaffold_retained` zero reproduces too (0.00-0.07x), confirming it is a
STRUCTURAL property of the construction rather than an E2Dev accident.** An artifact that appears
on both panels is a property of the instrument, which is a stronger statement than the one-panel
observation it replaces.

### Finding 66 — The trained arms succeed ONLY on zero-size edits; mol2mol's successes look like published ones

**Date**: 2026-12-27 · E2Dev n=381, K=10, per-MOLECULE hit/miss split, parent copies excluded from
both groups. Morgan r=2/2048/chirality ON; Bemis-Murcko stereo preserved. **This is the
measurement Finding 59 named as its own missing piece** — F59 compared whole proposal
distributions and stated that nothing in it established the size gap as a CAUSE.

```
group                     n    Tanim  dHeavy     dMW   scafRet  MMPlike
LITERATURE (target)    1379     0.65   +3.00  +33.03    0.337    0.521
mol2mol HIT              94     0.72   +1.50  +30.03    0.521    0.894
mol2mol MISS           3184     0.69    0.00  -11.48    0.559    0.771
M1      HIT              20     0.78    0.00    0.00    0.450    1.000
M1      MISS           3195     0.62    0.00   +0.99    0.306    0.511
M3      HIT              20     0.82    0.00    0.00    0.350    1.000
M3      MISS           2057     0.62   +1.00  +16.00    0.232    0.493
rules_frequent HIT       16     0.72    0.00  +15.01    0.625    0.812
rules_frequent MISS    3422     0.75   +2.00  +28.05    0.400    0.821
```

#### This resolves the Finding 59 paradox

F59 established that **M1's whole proposal distribution matches the literature better than
mol2mol's**. Conditioning on success inverts the picture:

```
                        literature    mol2mol HIT    M1 HIT    M3 HIT
d MW                      +33.03        +30.03        0.00      0.00
d heavy atoms              +3.00         +1.50        0.00      0.00
MMP-like                   0.521         0.894        1.000     1.000
```

**mol2mol's SUCCESSFUL edits reproduce the literature's size change almost exactly (+30.03 against
+33.03 Da). M1's and M3's successful edits sit at exactly zero.** And **100% of both trained arms'
hits are MMP-like**, against the literature's 52.1%.

**So matching the MARGINAL distribution and matching the distribution of WHAT ACTUALLY WORKS are
different things, and the two arms each do one of them.** M1 proposes a literature-like spread of
edits and converts only the zero-size corner of it; mol2mol proposes a narrower, more conservative
spread and converts the part that looks like a published edit. **That is the mechanism behind the
stratified pattern** (F61/F65: M1 at or ahead of mol2mol only on `isosteric` and `sim>=0.8`), now
visible inside each arm's own output rather than inferred from recovery counts.

**Within-arm separation is large for the trained arms and small for mol2mol**: M1's hits are at
Tanimoto 0.78 against its misses' 0.62, where mol2mol's are 0.72 against 0.69. **mol2mol succeeds
across a wide band of its own output; the trained arms succeed in a narrow corner of theirs.**

Also notable and against the obvious reading: **mol2mol's MISSES shrink the molecule (−11.48 Da)
while its hits grow it (+30.03)** — so its whole-distribution median of −10.00 Da reported in F59
is driven by the part of its output that fails.

#### Limits, stated rather than attached

- **Hit counts are small by construction**: 94, 20, 20, 16. A floor of n=8 was declared in source
  before any result; below it medians are **WITHHELD rather than printed as zero**.
- **The hit group is SELECTED by having matched**, so every difference is a property of what this
  panel rewards as much as of what the arm does. These are descriptive medians, **not a causal
  claim**, and the direction of the F59 correction does not change that.
- `MMP-like = 1.000` on 20 molecules is a real constraint on a small sample, not a rate to quote.

### Finding 67 — Objective-derangement spec, and the matched-seed guarantee was already there

**Date**: 2026-12-27 · `experiments/covalentformer/v9_3_1/OBJECTIVE_DERANGEMENT_SPEC.md`. **Spec
only; nothing run, no GPU consumed.** It is the decisive test the four retrospective findings
could not substitute for.

**Eligibility is DERIVED, not listed**: `'objective' in TASK_SPECS[task][0]`. Eligible M1, M2,
M3-R, M3-M; **structurally ineligible** mol2mol (`goal_blind: True`, `discarded_input_fields:
['objective']` on 19,050 of 19,050 rows), both rule arms (no objective parameter in `generate()`),
and P-XY (`tasks.py`: *"an absent objective must not be read as a blank one"*). **The driver
REFUSES an ineligible arm with no override**, because running it returns a clean null reading as
"the objective does nothing" — the manufactured-zero failure in the one cell the experiment tests.

**The M3 chain has TWO objective consumers**, so "derange the objective" is ambiguous and
`--derange-at {planner,generator,end_to_end}` is required. **`generator` mode — plan held fixed,
objective substituted — is the informative one**: if the product does not move, the objective's
whole contribution is mediated by the plan, which is a positive architectural result rather than a
null.

#### The correction, and it is the claim-versus-decision rule catching the spec's author

My first draft **required a change to seed derivation** so that real and deranged conditions share
their draws. **That change already exists, deliberately, documented twice:**

```
inference.py derive_seed  "``condition_id`` is NOT a part: matched arms must differ by
                           their prompt and by nothing else."
module docstring          "deliberately OUT of the derivation (the same choice
                           baselines.lm.backends.attempt_seed makes and for the same reason)"
```

**I read `attempt_rng_seed` in `src/sarsmith_eval/baselines/ids.py`, which DOES put `condition_id`
in its payload, and generalised it to the trained arms.** Two seed functions exist in this codebase
with opposite choices, and the one I read governs the baseline arms — **every one of which is
structurally ineligible for this experiment.** Measured side by side rather than asserted:

```
baselines attempt_rng_seed, real vs deranged : 4260289437 vs 1338475708   DIFFER
inference  derive_seed, no condition at all  : 4225097510 vs 4225097510   IDENTICAL
```

**A spec is a claim about a mechanism, so every mechanism it asserts must be read, not recalled.**

#### The addition the brief did not name: a REAL-vs-REAL replicate

The between-null spread from F63 is the floor for the **unpaired across-category family** I used
there. It is **not** the floor here, because this design is **paired and within-query** and so is a
more sensitive instrument; importing the unpaired floor would set the bar wrongly high.

**So the experiment must establish its own noise floor, as a REQUIRED arm**: real vs real, same
objective, **different seed**. A real-vs-deranged difference is evidence only insofar as it exceeds
real-vs-real on the same queries. **Without it a difference has no bar at all** — which is F63's
lesson (a single null gives a ratio with no error bar) applied to the experiment that replaces it.
Absence of the replicate is exit code 6.

**Reading pre-registered before any result**, including that `real-vs-deranged < real-vs-real`
means instrument failure and must be investigated rather than reported, and that **a null is a real
result** — the first direct evidence on the question rather than another bound.

**Cost from measured throughput** (M1 6.963 s/attempt, M2 ≈15.7): M1 at K=10 over all 381 queries
is **22.1 h for three generated conditions, or 14.7 h if the existing stream serves as the real
arm** — the latter conditional on re-deriving its root seed and verifying, never assumed from the
docstring. Recommendation: M1 first, then M3-M in `generator` mode.

Eight refusals, **no override flag for any of them**, each because its failure mode produces a
clean well-formed wrong number rather than an error. **No budget raised, no parse policy tuned, no
eligibility altered.**

### Finding 68 — M3 and M1 recover almost DISJOINT molecules: 12 and 7 queries, only 2 in common

**Date**: 2026-12-27 · Prepared for the full 381-query M3 panel; run here on the **matched 256-query
intersection ONLY**. Morgan r=2/2048/chirality ON; Bemis-Murcko stereo preserved.

**The script REFUSES a partial panel unless the exact common-query count is passed**, because the
strided M3 subset recovers **2.34x-4.10x BELOW** the unrun queries, so an absolute rate from it is
not a panel estimate. Matched intersections stay valid; absolute rates do not. Proven in three
directions — refuses the partial, refuses a WRONG count (300 against 256), and **runs on the
correct count**, without which the guard would pass its own test by refusing everything.

```
E2Dev, matched 256 of 381, K=10
  queries recovered            M3 12/256      M1 7/256
  DISTINCT reference products  M3 13          M1 7
  products found by BOTH        2   ·  only M3 11  ·  only M1 5
  UNIQUE query wins            M3 10  ·  M1 5  ·  both 2
  paired (paper-clustered)     +0.0195 [-0.0041, +0.0474]  W/L/T 10/5/241  107 papers  SPANS 0
```

#### The two arms are nearly disjoint in what they find

**19 queries are recovered by one arm or the other and only 2 by both.** A net difference of 5
queries is therefore **10 against 5, not 5 against 0** — which is the distinction this script exists
to make, since those are different findings and a net count cannot separate them. At the product
level it is starker: **13 and 7 distinct published molecules recovered, with only 2 shared.**

**The paired difference still SPANS ZERO**, so M3 is not separable from M1 even here — the
disjointness is a statement about *which* molecules each finds, not about one being better.

#### Both arms' unique wins look the same, and look like Finding 66

```
M3 unique wins (10 mols)   Tanimoto med 0.814 · dHeavy med +0 · scaffold retained 0.60
M1 unique wins ( 5 mols)   Tanimoto med 0.800 · dHeavy med +1 · scaffold retained 0.80
```

**Both arms succeed on high-similarity, near-zero-size edits** — the same corner F66 identified from
the hit/miss split, now visible in the win sets of two arms independently. So the arms differ in
*which* such edits they land, not in the kind of edit they can land.

At K=1 the whole contrast is **1 query against 0**, and the medians are WITHHELD below n=3 rather
than printed from one molecule.

**Everything here is on 256 of 381 queries and is superseded the moment the full panel lands.** The
strided subset must not be extrapolated; only the matched comparison above survives, and it is
reported as matched rather than as a panel figure.

### Finding 69 — PRE-REGISTERED, before the unexposed query list arrives: which of my mol2mol findings survive

**Date**: 2026-12-27 · Written **before** receiving infer-owner's unexposed query IDs and before any
exposure-stratified number exists. Recorded now because every analysis error in this campaign has
pointed toward a bigger result, and because the finding to come — **26 of mol2mol's 42 exact
recoveries are exact directed pairs in its published training corpus, 13.8x exposed-vs-unexposed at
p=1.89e-19, against 0.7x and 0.9x at p=1.00 for both rule arms** — reverses the reference point for
six findings of mine.

#### Affected, with the direction each is expected to move

| Finding | Claim | Expected effect of exposure stratification |
|---|---|---|
| F59 | mol2mol wins by editing **more conservatively than the chemists** | **WEAKENED as a design claim.** If it is returning training pairs, "conservative" may describe its corpus's MMP pairs rather than a design strategy. |
| F61 | mol2mol's advantage **excludes zero in 9 of 15 strata** | **Must be recomputed on unexposed queries only.** Expect the exclusion count to fall; `dHeavy_3-5`, where it swept 4/10 against 0/10, is the stratum most likely to be exposure-driven. |
| F62 | **34 of 42 recoveries unique to mol2mol**; advantage survives removing the top publication | **Largely reattributed.** 26 of 42 exposed means the unique-recovery edge is substantially retrieval. The publication analysis stands — concentration and exposure are separate, and the largest publication is below the panel rate. |
| F65 | E1Dev replicates the stratified pattern | Same recomputation needed; E1Dev's 46 queries will likely lack the power to resolve it. |
| F66 | **mol2mol's HITS reproduce the literature's size change (+30.03 vs +33.03 Da)** | **This is the one that changes most, and it changes MEANING not magnitude.** If 26 of 42 hits are memorised pairs, then "its successful edits look like published edits" is partly a statement that **they ARE published edits it was trained on** — retrieval fidelity, not design competence. |
| F68 | M3 vs M1 | **UNAFFECTED** — no mol2mol term. |

#### Explicitly NOT affected, and these are the load-bearing negatives

- **F63** — two goal-blind nulls bracket the trained arms. mol2mol's **goal-blindness is independent
  of its exposure**; a memorising arm and a non-memorising one are equally unable to read an
  objective. The resolution-limit argument stands untouched.
- **F64 — DrugAssist matches the literature best and recovers 0 of 46.** No mol2mol term. **This
  remains the cleanest demonstration that marginal distribution matching is compatible with
  recovering nothing**, and it does not depend on any baseline's corpus.
- **F60 / F65 shuffled control** — parent-anchoring, passed hardest by a goal-blind arm. Unaffected.
- **F66's M1 and M3 rows** — hits at exactly zero size change, 100% MMP-like. These are properties
  of the trained arms' own output and do not move when mol2mol's interpretation does.
- **Findings 57, 58, 64 (peptides and representability)** — no baseline term at all.

#### What must NOT be concluded, stated before the numbers exist

**Exposure weakening mol2mol does NOT strengthen M1.** The trained arms' absolute recovery is
unchanged by anything learned about a baseline's corpus. **If M1 looks better after stratification it
is because its comparator got worse, and that is a different sentence from M1 improving** — and it is
exactly the direction this project's errors have repeatedly taken. The honest restatement is "the
comparison was against a partly-retrieving baseline", not "M1 is better than we thought".

**And the standing exposure asymmetry runs against us**: ChemDFM-v2.0 publishes **no cutoff** and
spans 12M documents plus 30M molecules, where mol2mol's corpus is pinned to ChEMBL 28. **A finding
that our baseline was exposed does not establish that our own backbone was not.**

**Pre-committed recomputation plan**: F61 and F66 on the unexposed subset only, with the exposed
subset reported beside it rather than discarded, and **both denominators carried**. If the unexposed
subset is too small to resolve the strata, that is reported as insufficient power, not as parity.

### Finding 70 — My fix for the marker hazard reintroduced it, for the ragged tail only

**Date**: 2026-12-27 · Corrected by biu-owner against a recommendation of mine; checker at
`scripts/ops/check_biu_shard_complete.py`, `f5c9a5b`.

Having flagged that BIU shards carry no `infer_*.json` marker, I recommended testing completeness as
**`predictions.jsonl` present AND line count equal to `32 x K`**. The row-count half is right and
strictly stronger than a presence test, which cannot catch a stream that exists and is SHORT. **The
`32` is wrong.**

```
381 queries over 12 shards = 9 shards of 32 + 3 shards of 31
  shards 00-08   32 queries   1,600 rows at K=50
  shards 09-11   31 queries   1,550 rows at K=50
naive 12 x 32 x 50 = 19,200   true 381 x 50 = 19,050   OVERCOUNT 150
```

**A checker hardcoding `32 x K` reads the last three shards as permanently incomplete and
re-dispatches finished work** — the exact failure the flag was about, reintroduced by its own
remedy. **The expected count must come from the shard's own panel, never from a constant.**

**The part that makes this worse than an ordinary off-by-one: the three ragged shards land LAST**, so
the defect is invisible for the whole campaign and surfaces only at the end, on the shards that
complete the panel. A constant that is right for 9 of 12 cases is right for every case anyone tests
early.

**Verified independently rather than accepted**: the split reconstructs 381 exactly, and my own
published figures were audited against it — 192 queries / 9,600 attempts (shards 00-05), M0-HSY
shard00 at 1,600, and the 8,000-attempt four-shard subset are **all correct**, because every shard
quoted so far happens to be a 32-query shard. No script of mine hardcodes 32, 1,600 or 19,200;
`m3_vs_m1.py` derives its query set from the panel. **The exposure was in the advice, not in the
artifacts.**

**Standing correction for the endgame: any full-panel row assertion is 19,050, not 19,200.**

#### Converging on `is_parent_copy` from two routes

biu-owner independently reached **407 parent copies by canonical comparison against 0 stored
`True`**, and reconciled the same two bases I did — 5.0875% on the full 8,000 against 5.6875% on the
matched 1,600 — which is what showed parent copies are **front-loaded**, the rate rising in the K=10
prefix. **Two people measuring the same vacuous boolean a different way and agreeing is the control
the boolean itself cannot supply**, since a `False` carries no denominator to print.

### Finding 71 — REFUTED, my own: F66 SURVIVES exposure stratification, and the exposed stratum is biased by construction

**Date**: 2026-12-27 · `experiments/covalentformer/v9_3_1/exposure_stratified_hits.py` on
infer-owner's split (`a773572`). E2Dev, K=10, Morgan r=2/2048/chirality ON, Murcko stereo preserved.
**Prediction recorded before the measurement ran** (scratchpad `PREREG_F71.txt`); the split's counts
were reproduced independently first — 21 exposed / 23 mixed / 337 unexposed, denominators 44 and
**360**, union 381.

```
group                                  n   Tanim  dHeavy       dMW   scfRet   MMPlk
LITERATURE all refs                 1379   0.652    +3.0    +33.03   0.337   0.521
LITERATURE on unexposed queries     1138   0.660    +3.0    +29.13   0.301   0.499
LITERATURE on exposed queries         41   0.694    +2.0    +30.03   0.756   0.902

mol2mol UNEXPOSED-query hits          18   0.742    +2.5    +35.24   0.444   0.889
mol2mol EXPOSED-query hits            19   0.694    +2.0    +30.03   0.842   0.895
mol2mol MIXED (unattributable)        27   0.648    +1.0    +15.02   0.481   0.778
M1      UNEXPOSED-query hits          13   0.850    +0.0     +0.00   0.308   1.000
rules_f UNEXPOSED-query hits          11   0.765    +0.0    +15.01   0.545   0.727
```

#### My F69 pre-registration is REFUTED on its central axis

F69 predicted F66 "changes MEANING not magnitude" — that mol2mol's literature-matching hit profile
would prove to be retrieval. **It does not. On unexposed references only, mol2mol still grows the
molecule by +35.24 Da against that stratum's own literature target of +29.13, and M1's hits still
sit at exactly +0.00.** The size-change contrast — the substance of F66 — **survives removing every
exposed reference.**

**M1's zero-size-change profile is likewise not an exposure artifact**: 0.850 / +0.00 / +0.00 /
1.000 MMP-like on unexposed hits, against 0.78 / 0.00 / 0.00 / 1.000 panel-wide. And
`rules_frequent`, goal-blind, also sits at dHeavy **+0.0** — **so "swaps rather than extends" is
shared by the trained arm and a vocabulary sampler, and is not a property training installed.**

**I pre-registered in the direction that would have favoured our arm and it came out the other
way.** The honest reading: exposure explains mol2mol's *recovery count*, and does **not** explain
its edit character.

#### The confound infer-owner controlled for, now SIZED

```
literature refs on UNEXPOSED queries   n=1138   scafRet 0.301   MMPlike 0.499
literature refs on EXPOSED   queries   n=  41   scafRet 0.756   MMPlike 0.902
ratio                                           2.51x           1.81x
```

**Being an exact directed pair in an MMP corpus REQUIRES being MMP-like, so the exposed stratum is a
conservative-edit subset by construction** — 2.51x the scaffold retention and 1.81x the MMP-like
share of the unexposed references. **Any arm favouring small conservative edits will therefore look
exposed whether or not it trained on the pairs.** This is exactly the confound infer-owner tested
with the rule arms (0.7x and 0.9x at p=1.00); **that control is what licenses the exposure finding,
and this table measures the size of what it controls for** rather than leaving it as a stated risk.

#### Limits, stated with the numbers

**n=18, 19, 13 and 11 molecules.** These are medians over small cells and are reported as point
estimates, not rates. **Mixed-stratum hits are NOT ATTRIBUTABLE**: the split carries per-query
exposed/unexposed COUNTS, not which individual reference is exposed, so a hit on a mixed query
cannot be assigned — **27 of mol2mol's 64 hit molecules sit there and are reported apart rather than
folded into whichever column improves the story.** Reference-level labels would close this.
DrugAssist is omitted: at 2 of 381 every cell is below `MIN_N` by construction.

**Claim level is PUBLISHED-CORPUS OVERLAP, never verified checkpoint membership, and the unexposed
column is a LOWER BOUND on contamination removal rather than a clean room** — exposure is measured
against the corpus we can read.

### Finding 72 — Per-reference attribution: F71's conclusion holds, its NUMBERS were wrong, and one sub-claim FLIPS

**Date**: 2026-12-27 · infer-owner's reference-level labels (`fa41e79`), re-run with
`--ref-split`. Tally recomputed independently and matched before use: **1,379 references,
`exact_directed` 139 / `both_molecules` 93 / `parent_only` 159 / `product_only` 24 / `neither`
964.** Per-reference attribution removes the unattributable column entirely.

```
group                                  n   Tanim  dHeavy       dMW   scfRet   MMPlk
LITERATURE all refs                 1379   0.652    +3.0    +33.03   0.337   0.521
mol2mol UNEXPOSED hits                20   0.731    +3.0    +44.02   0.400   0.800
mol2mol EXPOSED hits                  44   0.693    +1.0    +19.00   0.659   0.864
M1      UNEXPOSED hits                13   0.850    +0.0     +0.00   0.308   1.000
rules_f UNEXPOSED hits                11   0.765    +0.0    +15.01   0.545   0.727
```

#### What changed in my own F71

```
mol2mol per-QUERY      unexp n=18 dMW +35.24 | exp n=19 dMW +30.03 | mixed n=27 dMW +15.02
mol2mol per-REFERENCE  unexp n=20 dMW +44.02 | exp n=44 dMW +19.00 | mixed GONE
```

**The 27 unattributable molecules redistributed overwhelmingly to EXPOSED — 19 to 44 — while
unexposed moved only 18 to 20. So 44 of 64 hit molecules (68.8%) recover an exposed reference**,
above what the 26-of-42 query figure implied.

**F71's conclusion survives and is STRENGTHENED. Its sub-claim is REFUTED.**

- **SURVIVES, more sharply**: F66 is not explained by retrieval. mol2mol's unexposed hits match the
  literature's heavy-atom change **exactly (+3.0 against +3.0)** and overshoot on mass (+44.02
  against +33.03). M1's unexposed hits remain exactly **+0.00**, and `rules_frequent` — goal-blind —
  also **+0.0**, so "swaps rather than extends" is still not something training installed.
- **REFUTED**: I wrote that mol2mol's exposed and unexposed hits look alike (+30.03 against +35.24).
  **Per-reference they differ sharply: +1.0 heavy atoms and +19.00 Da exposed against +3.0 and
  +44.02 unexposed, with scaffold retention 0.659 against 0.400.** The exposed recoveries are far
  more conservative.

**And that difference is PREDICTED by my own 2.51x / 1.81x result rather than being a new puzzle**:
exposed references are MMP-like by construction, so the hits that recover them must be conservative.
The two findings agree, and the query-level attribution had blurred both by averaging the mixed
column across them.

**The lesson is about the instrument, not the chemistry: a coarser attribution did not merely widen
the error bars, it moved a median by 15 Da and inverted a comparison.** Averaging an unattributable
third of the data across two cells is not a conservative choice — it manufactured an apparent
agreement between columns that genuinely differ.

#### Two controls worth keeping

**`reference_canonical` is the declared join key and the raw panel SMILES is not** — on this panel
they coincide on **0 of 1,379 differing**, so either key works HERE. **Checked rather than assumed,
which is what licenses using it**; the warning remains correct in general.

**The script's header is now mode-aware.** It had announced "mixed-stratum hits are NOT ATTRIBUTABLE
and are reported apart" directly above output with no such column — a printed claim contradicting
the result beneath it, which is the pre-written-verdict failure in a banner.

Unchanged: n=20/44/13/11 are point estimates, not rates; claim level is **published-corpus
overlap**; the unexposed column is a **lower bound**, not a clean room.

### Finding 73 — PRE-REGISTERED: my M3 exposure method, and a prediction that the stratification is nearly a NO-OP for the trained arms

**Date**: 2026-12-27 · Written **before** M3's full panel lands (it sits at 8 of 12 shards, 256
queries) and **before reading infer-owner's independent pass**, which is pre-registered at
`664e60d`. Neither of us looks at the other's numbers first, or the agreement is worthless.

**Method, fixed now**: reference-level attribution on `E2DEV_EXPOSURE_REFERENCE_LEVEL.json`, join on
`reference_canonical`, K=10, denominators **360 / 44** with mixed queries in BOTH strata, matched
intersection against M1 carrying its own n, Morgan r=2/2048/chirality ON, Murcko stereo preserved.
`m3_vs_m1.py` already **refuses a partial panel** unless the exact common-query count is passed, so
the strided-subset rule is mechanical rather than remembered.

**Criterion, adopting infer-owner's so neither of us can slide it**: a point-rate difference on the
unexposed column is NOT a result; a result is the paired publication-clustered interval excluding
zero **with M3's edit character on its unexposed hits in the same cell**, so a reader can see whether
any gap is edit conservatism. Both ship either way.

#### The structural caution, registered as the headline

Exposed references are MMP-like by construction — **scaffold retention 0.756 against 0.301 (2.51x),
MMP-like 0.902 against 0.499 (1.81x)**. **M3 explores hardest of any arm (U_K 40, retention 0.230),
so it is structurally least likely to recover a conservative exposed reference. M3 looking better on
the unexposed column is PREDICTED BY THE CONSTRUCTION and is not chemical merit.**

#### The additional prediction, falsifiable, recorded before the data

```
hit molecules by reference-level exposure, K=10
  mol2mol          64   unexposed  20 (31.2%)   exposed 44 (68.8%)
  M1               15   unexposed  13 (86.7%)   exposed  2 (13.3%)
  rules_frequent   12   unexposed  11 (91.7%)   exposed  1 ( 8.3%)
```

**The trained arm and the rule arm already recover almost entirely UNEXPOSED references; only
mol2mol is concentrated in the exposed column.** So I predict:

**Exposure stratification will barely change the M3-versus-M1 comparison, because exposure is a
mol2mol phenomenon and not a property of the panel's difficulty.** Concretely: M3's and M1's
unexposed-column recovery should sit within ~1-2 queries of their unstratified counts, and their
paired interval should still span zero.

**If that holds, the whole exposure exercise is a correction to the mol2mol reference point and
nearly a no-op for the trained-arm contrast** — which would be worth stating plainly, because the
contamination finding is currently being read as reshaping every comparison. **It reshapes one.**

**If it fails — if M3's unexposed recovery departs materially from its panel-wide figure — that is
the structural bias above biting, not M3 improving**, and must be reported as such.

**I am predicting a null for our own arm's comparison.** The failure direction I am guarding against
is the one where exposure removal flatters M3 and gets read as chemistry.

### Finding 74 — A WITHHELD cell and an EMPTY cell were the same value, in the artifact warning about it

**Date**: 2026-12-27 · Caught in my own summary line one commit after publishing Finding 73.

`summarise()` returned a bare `None` below `MIN_N`, so **a cell withheld for small n and a cell with
no molecules at all were indistinguishable in the artifact.** A probe of mine then rendered it:

```
printed      M1 exposed 0 (0.0%)        rules_frequent exposed 0 (0.0%)
TRUE         M1 exposed 2               rules_frequent exposed 1
cause        nu = u["n"] if u else 0    <- a WITHHELD cell is falsy, so it prints as zero
```

**Eighth instance of an absence rendering as a measurement in this project, and the first inside a
finding that was itself about exposure attribution.** Finding 73's committed table is CORRECT — I
derived those counts by subtraction from the arm totals — so the published numbers stand; **the
manufactured zero was in the probe, not in the record.** Stated plainly because "the audit was right
and my check was wrong" is the opposite of the usual direction and is easy to leave implied.

#### The fix separates two things `MIN_N` had conflated

**`MIN_N` exists because a median over a handful is unreliable. It was never a reason to suppress
the COUNT.** `n=2` is an exact count and a useless median. So:

```
count       ALWAYS ships
medians     withheld below MIN_N, with `withheld` saying why
empty cell  renders "no molecules in this cell at all" -- a THIRD state, distinct from both
```

```
M1 EXPOSED hits                      2  medians WITHHELD (n < 8) -- the COUNT is exact
rules_frequent EXPOSED hits          1  medians WITHHELD (n < 8) -- the COUNT is exact
```

**This is strictly more informative than before**: the exposed counts — M1 **2 of 15**,
`rules_frequent` **1 of 12**, against mol2mol's **44 of 64** — are exactly the quantity Finding 73's
no-op prediction rests on, and they had been suppressed by a threshold aimed at medians. **A
withholding rule applied to the wrong field hides the evidence for the argument it sits inside.**

**Generalisation worth carrying: a suppression threshold must name which STATISTIC it suppresses,
not blank the whole cell.** The denominator discipline this project relies on cannot fire when the
denominator is the thing withheld.

### Finding 75 — M0-Y at 7 of 12 shards: a contract interval CROSSES significance, and it is not chemistry

**Date**: 2026-12-27 · M0-Y shard06 landed; **224 of 381 queries, 11,200 attempts, strided not a
prefix.** Prompt equality verified against stored text on **224 of 224, byte-identical**.

```
MOLECULE CENSUS over the K=10 prefix
  M0-Y contract         7 molecules        <- read this before the contract row
  M0-Y permissive    1992 molecules
  M1   contract      1946 molecules        (M1 closes tags; permissive identical)

FULL intersection n=224        M1 contract   M0-Y contract   M0-Y permissive
  K=1                            0/224          0/224            3/224
  K=5                            4/224          0/224            8/224
  K=10                           6/224          0/224           11/224

PAIRED, paper-clustered, unit = publication
  M1 - M0Y contract    K=10   +0.0268 [+0.0052, +0.0522]  W/L/T 6/0/218  EXCLUDES 0
  M1 - M0Y permissive  K=10   -0.0223 [-0.0504, +0.0000]  W/L/T 3/8/213  spans 0
```

**At n=160 the contract interval spanned zero (+0.0187 [+0.0000, +0.0432]); at n=224 it EXCLUDES
zero. That is the only verdict in this table that changed, and it must not be reported as M1 beating
its frozen control on chemistry.** M0-Y's contract column rests on **7 molecules across 224
queries** — it is the silence-versus-chemistry object at a larger denominator, and the significance
makes it more dangerous to quote, not less. **What it establishes is that M1 produces a parseable
contract and M0-Y does not.**

**Where M0-Y actually produces molecules — 1,992 under permissive — M1 is BEHIND on points at every
K** (−0.0134 / −0.0179 / −0.0223) and every interval spans zero. **The arm's advantage is formatting;
the chemistry remains indistinguishable.** The formatting 2x2 says the same: M0-Y closes a tag on 24
of 11,200 attempts with **9,973 unclosed-but-valid**, against M1's 3,292 closed-and-valid and **zero
unclosed-but-valid**.

**11 of 224 queries hit the token ceiling on 100% of attempts** and are structurally unscoreable at
192 tokens — reported, and the reduced n=213 column changes no verdict.

**Not quotable as panel rates: 224 of 381, and the shards are STRIDED.** My own M0-Y figure has
already moved 7.8% -> 9.4% on one extra sixth.

#### The defect this restatement exposed in my own loader

`load_m0y` globbed `..._shard*`, joined `traces.jsonl` to every match, and **`continue`d when that
path was absent**. BIU delivers shards in two layouts — a directory holding `traces.jsonl` and a flat
`<shard>__traces.jsonl` — and shards 00-04 arrived as both while **05 and 06 are flat-only**.

```
glob matched 33 paths · only 5 had dir/traces.jsonl
-> 5 of 7 shards consumed, reported as n=160 with NO warning
```

**A missing nested path was indistinguishable from a shard that does not exist**, so two complete
shards vanished in silence and the run read as a smaller complete panel. **Reading both layouts would
have been worse: for shards 00-04 the two copies are BYTE-IDENTICAL DUPLICATES, so a path-based glob
double-counts.** The loader now enumerates by **shard INDEX**, takes exactly one file per index, and
**REFUSES** an index readable in neither layout rather than skipping it, printing the shards consumed
and their row counts beside the result.

**No published figure was wrong** — the earlier 192-query numbers came from the standalone M0-Y
scorer, not this intersection — but the next restatement would have been, and it would have looked
like a complete panel.

### Finding 75a — M0-Y at 8 of 12: a SECOND contract cell crosses, on 10 molecules

**Date**: 2026-12-27 · shard07 landed. **256 of 381 queries, 12,800 attempts, strided.** Prompt
equality **256 of 256 byte-identical**. Loader consumed 8 of 8 shards by index, printed.

```
MOLECULE CENSUS, K=10 prefix     M0-Y contract 10 · M0-Y permissive 2274 · M1 contract 2234
                                   M1 contract   M0-Y contract   M0-Y permissive
  K=10                               7/256           0/256           11/256

  M1 - M0Y contract    K=5    +0.0195 [+0.0036, +0.0414]  5/0/251   EXCLUDES 0   <- NEW
  M1 - M0Y contract    K=10   +0.0273 [+0.0079, +0.0518]  7/0/249   EXCLUDES 0
  M1 - M0Y permissive  K=10   -0.0156 [-0.0385, +0.0040]  4/8/244   spans 0
```

**K=5 has now crossed as well. Both "significant" cells rest on M0-Y producing 10 molecules across
256 queries** — not poor chemistry, almost no scoreable output. **Predicted and recorded now: by
12 of 12 the contract column will look strongly significant at every K and will still be measuring
tag closure.** Stating it before the panel completes is the only way that number gets read correctly
when it arrives.

**Where M0-Y produces 2,274 molecules, M1 remains BEHIND at every K** (−0.0117 / −0.0117 / −0.0156),
all spanning zero. **Formatting advantage, chemistry indistinguishable** — unchanged across 128, 160,
192, 224 and 256 queries. 12 of 256 saturate the ceiling; reduced n=244 changes no verdict. **Not
panel rates: 256 of 381, strided.**

### Finding 76 — mol2mol's entire advantage over the trained arms lives in the EXPOSED stratum

**Date**: 2026-12-27 · **M3's full 381-query panel landed**; verified independently on A (12 of 12
shards, 9x32 + 3x31 = 381), pulled as 12 files with **12 distinct hashes**, concatenated with an
exact-cover check — **381 rows, 0 duplicated, 0 missing, 0 extra, all 256 partial queries contained.**
K=10, Morgan r=2/2048/chirality ON. **My prediction in Finding 73 was recorded before this data
existed and it HELD.**

```
arm                         ALL      UNEXPOSED(360)   EXPOSED(44)
mol2mol          42/381 (11.0%)    17/360  (4.7%)   26/44 (59.1%)
M3                19/381  (5.0%)   19/360  (5.3%)    0/44  (0.0%)
M1                15/381  (3.9%)   13/360  (3.6%)    2/44  (4.5%)
rules_frequent    12/381  (3.1%)   11/360  (3.1%)    1/44  (2.3%)

PAIRED, publication-clustered, 10,000 resamples
mol2mol - M1   all       +0.0709 [+0.0108, +0.1344]  38/11  EXCLUDES 0
mol2mol - M1   unexposed +0.0111 [-0.0319, +0.0534]  14/10  spans 0
mol2mol - M1   exposed   +0.5455 [+0.3947, +0.6667]  25/1   EXCLUDES 0
mol2mol - M3   all       +0.0604 [+0.0023, +0.1253]  38/15  EXCLUDES 0
mol2mol - M3   unexposed -0.0056 [-0.0484, +0.0383]  13/15  spans 0
mol2mol - M3   exposed   +0.5909 [+0.4706, +0.7143]  26/0   EXCLUDES 0
```

**mol2mol recovers 59.1% of queries whose reference is an exact directed pair in its published
corpus and 4.7% of the rest — a 12.6x gap. Its panel-wide advantage over BOTH trained arms excludes
zero; on unexposed references alone BOTH contrasts span zero, and against M3 the point estimate is
NEGATIVE.** The 2.8x gap this project has been reporting is an exposed-stratum effect.

#### The pre-registered prediction held, and so did its caution

**Predicted (F73, before the panel): exposure stratification barely moves M3-vs-M1, because exposure
is a mol2mol phenomenon.** Confirmed — M3 19 -> 19 and M1 15 -> 13 queries, and the paired interval
spans zero on ALL (+0.0105) and on unexposed (+0.0167) alike. **The contamination finding reshapes
the baseline comparison and is nearly a no-op for the trained-arm contrast**, which is what was
registered and is now measured.

**The structural caution also landed, and it constrains the good news: M3 recovers 0 of 44 exposed
queries.** Exposed references are MMP-like by construction (2.51x retention, 1.81x MMP-like) and M3
explores hardest of any arm, so **its unexposed-column parity with mol2mol is partly predicted by the
construction rather than earned.** Registered before the numbers precisely so this could not be read
as chemistry afterwards.

**Not claimed: that M3 beats mol2mol.** `mol2mol - M3` on unexposed is −0.0056 with 13 wins against
15 — **indistinguishable, not a reversal.** And `M3 - rules_frequent` spans zero in every stratum, so
**M3 is still not separable from a goal-blind vocabulary sampler.**

#### M3 versus M1 on the full panel

```
K=10   M3 19/381 · M1 15/381 · paired +0.0105 [-0.0145, +0.0384]  W/L/T 14/10/357  spans 0
       DISTINCT products M3 20 · M1 15 · both 5 · only M3 15 · only M1 10
```

**The near-disjointness reported from the strided 256 (12 vs 7, only 2 shared) is milder on the full
panel: 19 and 15 queries with 5 shared, 20 and 15 distinct products.** The strided subset overstated
it, which is the third time a partial-panel figure has not survived completion. **M3 is not separable
from M1 at any K.**

**Claim level: PUBLISHED-CORPUS OVERLAP, never verified checkpoint membership. The unexposed column
is a LOWER BOUND on contamination removal, not a clean room.**

### Finding 77 — Three exposure strata, and exposure-filtered E and P are NOT_EXAMINABLE

**Date**: 2026-12-27 · `exposure_three_strata.py`. **Checkpoint membership reported as UNKNOWN
throughout** — the prior ships no pair list, so published-corpus overlap is the claim and membership
is not available at any confidence.

#### The three strata, with their rules, and the strictest is NOT the most correct

```
full       381  no exposure filter
ref_level  360  >=1 unexposed reference; a MIXED query is INCLUDED and scored only on its
                unexposed references -- the correct denominator for a reference-level metric,
                because exposure is a property of the (parent, reference) PAIR, not of a query
strict     337  NO exposed reference anywhere; discards 23 mixed queries wholesale, including
                their unexposed references -- conservative, bounding from the cautious side
```

```
D (direct)        K=1                      K=5                      K=10
arm        full   ref_lvl strict    full   ref_lvl strict    full    ref_lvl strict
mol2mol    10/381  5/360   5/337    33/381 14/360 12/337    42/381  17/360  15/337
M3          2/381  2/360   2/337    13/381 13/360 13/337    19/381  19/360  19/337
M1          2/381  2/360   2/337     9/381  8/360  8/337    15/381  13/360  13/337
```

**`strict` changes no conclusion anywhere.** Every paired verdict is identical between `ref_level`
and `strict` at every K — so the conservative stratum confirms rather than corrects, which is exactly
what it was asked for.

**M3's count is INVARIANT across all three strata (19/19/19 at K=10) because it recovers 0 exposed
references**; mol2mol falls 42 -> 17 -> 15. The strata separate the arms by construction.

```
PAIRED on D, publication-clustered, a-only/b-only/both counts in the same cell
mol2mol - M1   full       K=1 +0.0210 EXCL · K=5 +0.0630 EXCL · K=10 +0.0709 EXCL
mol2mol - M1   ref_level  K=1 +0.0083 spans · K=5 +0.0167 spans · K=10 +0.0111 spans
mol2mol - M1   strict     K=1 +0.0089 spans · K=5 +0.0119 spans · K=10 +0.0059 spans
mol2mol - M3   ref_level  K=10 -0.0056 spans   strict K=10 -0.0119 spans
M3 - M1        every K, every stratum          spans 0
```

**mol2mol's advantage excludes zero on the unfiltered panel at every K and spans zero on BOTH
filtered strata at every K.** Against M3 the filtered point estimates turn negative. **M3 is not
separable from M1 anywhere.**

#### Exposure-filtered E and P are REFUSED, and the measurement is why

```
level  references  carry an exposure label for THIS query's parent
D            1379  1379  100.0%    -> examinable
E            4213  1379   32.7%    -> 2834 borrowed from sibling queries, and ALL 2834
                                      of those siblings have a DIFFERENT parent
P               -      0    0.0%    -> P draws from the 91,073-row production corpus, a
                                      different reference population never joined to the MMP corpus
```

**Exposure is a property of the PAIR. A label computed for `(sibling_parent -> ref)` cannot be reused
for `(this_parent -> ref)`**, so an exposure-filtered E would be applying 2,834 labels to pairs they
were not computed for. **Exposure-filtered E and P ship as the word `not_examinable`, never as a
number.** The refusal is of the exposure CROSS, not of the level: **unfiltered E and P still ship**.

```
E unfiltered, K=10   mol2mol 61/381 · M3 24/381 · M1 23/381
```

**At E, M3 and M1 are nearly equal (24 vs 23) where at D they are 19 vs 15** — the wider target
compresses the difference, which is the standing warning that D and P are not comparable columns.

**The production-reference substitution stays refused**, as instructed: using the 91,073-row corpus
to manufacture an exposure-filtered P would silently redefine the level.

### Finding 78 — The matched-budget mixture is indistinguishable from M3: the null held

**Date**: 2026-12-27 · Rule frozen and committed at `1488874` **before any scoring**;
`mixture_and_exclusives.py` implements it. **Plan diversity asserted, not assumed: prefix(5) covers
5 distinct plans on 381 of 381 queries**, and the script REFUSES if it does not.

```
K=10                   full(381)      ref_level(360)   strict(337)
M1                   15/381 (3.9%)    13/360 (3.6%)    13/337 (3.9%)
M3                   19/381 (5.0%)    19/360 (5.3%)    19/337 (5.6%)
MIX(M1+M3 5+5)       20/381 (5.2%)    19/360 (5.3%)    19/337 (5.6%)

MIX - M3   K=10 full      +0.0026 [-0.0133, +0.0184]  mix-only 6 · M3-only 5  spans 0
MIX - M3   K=10 ref_level +0.0000 [-0.0157, +0.0153]  mix-only 5 · M3-only 5  spans 0
MIX - M1   K=5  ref_level +0.0139 [+0.0029, +0.0276]  mix-only 5 · M1-only 0  EXCLUDES 0
MIX - M1   K=10 full      +0.0131 [-0.0048, +0.0331]  mix-only 9 · M1-only 4  spans 0
```

**The mixture does not beat its better parent. The pre-stated null — a mixture of two arms each
recovering ~4-5% recovers ~4-5% — is what happened**, and it was written into the frozen rule before
the numbers existed.

**The one thing worth noting, and it is modest: halving M3's budget and filling the other half with
M1 costs nothing** — 19/360 either way on the reference-level stratum. So M3's recoveries are
concentrated in its first five attempts, which is consistent with the round-robin slot map giving one
product per plan there. **It beats M1 only where M1 is weakest (K=5), and the single interval
excluding zero is a comparison against the WORSE parent, not evidence that mixing helps.**

**A mixture is not an architecture**: complementarity on this panel is not a prediction about a
combined model, and nothing here tests whether reasoning caused any gap.

### Finding 79 — The exclusive recoveries differ in DIRECTION of edit, and M1's sit on easier queries

**Descriptive only.** Both sets are small and **selected by having matched**, so every statistic is
conditioned on success and is not evidence about generation in general.

```
set                n mols  Tanim  dHeavy     dMW   scafRet  med refs/query  fully-unexposed
M3-exclusive          14   0.814   -1.0   -14.99    0.71          1              100%
M1-exclusive          10   0.779   +0.5    +8.02    0.60          2               80%
both (M3 side)         6   0.947   +0.0    +0.00    0.00          2              100%
```

**M3's exclusive recoveries SHRINK the molecule (−1.0 heavy atoms, −14.99 Da) while M1's grow it
slightly (+0.5, +8.02).** Against the literature's +3.0 / +33.03, **neither is close, and they miss in
opposite directions** — so "M1 swaps where chemists extend" and "M3 trims" are both departures from
the target rather than one arm being nearer.

**The confound that runs in M1's favour and must travel with its row: M1's exclusive wins sit on
queries with a median of 2 references against M3's 1.** More references is an easier query, so part of
M1's exclusive set is reference multiplicity rather than capability.

**M3's exclusive recoveries are 100% on fully-unexposed queries** against M1's 80% — consistent with
M3 recovering no exposed references at all.

**The `both` row is strange and is reported rather than explained: Tanimoto 0.947 and dHeavy 0 with
scaffold retention 0.00** — near-identical molecules whose Murcko scaffold nonetheless differs, which
a ring-position change produces. n=6; no interpretation offered.

### Finding 80 — Matching on transformation character removes NOTHING: my own confound does not explain the exposure gap

**Date**: 2026-12-27 · `exposure_within_matched.py`, K=10, membership **UNKNOWN** throughout.

I measured that exposed references are MMP-like by construction — scaffold retention 0.756 against
0.301 (**2.51x**), MMP-like share 0.902 against 0.499 (**1.81x**) — and raised it as the confound that
could explain mol2mol's exposure gap without contamination. **Matched on band, it explains none of
it.**

```
band            refs_un refs_ex | mol2mol unexp/exposed | M3 unexp/exposed | M1 unexp/exposed
ALL                1240     139 | 17/360  5% · 26/44 59% | 19/360 5% · 0/44 0% | 13/360 4% · 2/44 5%
mmp_like            613     105 | 13/234  6% · 22/37 59% | 18/234 8% · 0/37 0% | 13/234 6% · 2/37 5%
not_mmp_like        627      34 |  4/181  2% ·  4/10 40% |  1/181 1% · 0/10 0% |  0/181 0% · 0/10 0%
sim_0.6-0.8         528      93 | 12/198  6% · 18/33 55% |  7/198 4% · 0/33 0% |  5/198 3% · 1/33 3%
scaf_retained       386      79 |  6/167  4% · 20/31 65% | 10/167 6% · 0/31 0% |  4/167 2% · 2/31 6%
scaf_changed        854      60 | 11/246  4% ·  8/20 40% |  9/246 4% · 0/20 0% |  9/246 4% · 0/20 0%
refs_1              184      12 |  2/184  1% ·  6/12 50% | 10/184 5% · 0/12 0% |  6/184 3% · 0/12 0%
refs_2-3            200      19 |  6/86   7% ·  7/11 64% |  4/86  5% · 0/11 0% |  3/86  3% · 1/11 9%
refs_4+             856     108 |  9/90  10% · 13/21 62% |  5/90  6% · 0/21 0% |  4/90  4% · 1/21 5%
```

**Within `mmp_like` alone — both columns matched on being MMP-like — mol2mol recovers 59% of exposed
references and 6% of unexposed, a ~10x gap.** The gap holds in every band measured: MMP-like and not,
scaffold retained and changed, and at every reference multiplicity. **Transformation character is not
the mechanism.**

**The per-arm control is what makes this conclusive rather than suggestive.** M3 recovers **0 exposed
references in EVERY band**; M1 is flat between the columns (5% / 5% / 0% / 3% / 6% / 0% / 0% / 9% /
5%). **If exposed references were merely easier, or merely more MMP-like, the other arms would gain
there too. Only the arm whose published corpus defines the split gains.**

**So my own confound is REAL and INSUFFICIENT, and both halves ship.** The 2.51x/1.81x structural bias
is why the rules-arm control was load-bearing; this band table shows the bias does not do the work.
**Stated against my own earlier framing, which offered the confound as a candidate explanation.**

**One band worth flagging for M3, and it is the only place any trained arm leads mol2mol by a wide
margin: `sim>=0.8` unexposed — M3 12/101 (12%) against mol2mol 1/101 (1%).** The exposed side is THIN
(n=9) and withheld. This is the same high-similarity corner the stratified and hit-conditioned
analyses identified, now visible on the contamination-free references.

**Claim level: published-corpus overlap. Checkpoint membership is UNKNOWN — the prior ships no pair
list, so membership is not available at any confidence and is reported nowhere in this table.**

### Finding 81 — M0-Y COMPLETE at 381 queries, and my own prediction was overstated at K=1

**Date**: 2026-12-27 · **12 of 12 shards, 19,050 attempts = 381 x 50.** Reconciled **against
source-side counts taken on BIU**, not locally: the source held 12 and **my local copy held 9 — the
three ragged 31-query shards were missing.** A local pass would have scored 288 queries as a complete
panel. Per-shard counts now match the source on all 12 (9x1600 + 3x1550 = 19,050), 12 distinct hashes.
**Only a count taken from the other side of the connection detects an omission.**

#### The full-panel figure, superseding all five partials

```
M0-Y permissive Hit@K, 381 queries
  K=1  5/381 (1.3%) · K=5 12/381 (3.1%) · K=10 17/381 (4.5%) · K=25 29/381 (7.6%) · K=50 37/381 (9.7%)
partial sequence at K=50:  7.8% (128q) -> 9.4% (192q) -> 8.9% (224q) -> 9.4% (256q) -> 10.1% (288q)
FINAL                      9.7% (381q)
```

**The partials went up, down, up, and the last one overstated the final value.** They were never
converging estimates — the shards are strided, not a prefix — and the full panel is the only quotable
figure.

#### The contract column is SILENCE, with its census in the same cell

```
MOLECULE CENSUS                                     queries producing >=1 molecule
  contract    K=10     19 molecules                  10 of 381
  contract    K=50     71 molecules                  14 of 381
  permissive  K=10   3352 molecules                 369 of 381
  permissive  K=50  16762 molecules                 378 of 381

contract recovery: 0/381 at K=1, 5, 10, 25 AND 50
```

**367 of 381 queries produced no scoreable molecule under contract. The 0/381 is not poor chemistry.**
Formatting 2x2: M0-Y closes a tag on **71 of 19,050 attempts** with **16,762 unclosed-but-valid**,
against M1's 3,292 closed-and-valid and **zero** unclosed-but-valid.

#### My pre-registered prediction, scored honestly — it was OVERSTATED

**Predicted (F75a, at 256 queries): "by 12 of 12 the contract column will look strongly significant at
every K and will still be measuring tag closure."**

```
M1 - M0Y contract   K=1   +0.0052 [+0.0000, +0.0136]  W/L/T  2/0/379  spans 0      <- PREDICTION WRONG
M1 - M0Y contract   K=5   +0.0236 [+0.0091, +0.0401]  W/L/T  9/0/372  EXCLUDES 0
M1 - M0Y contract   K=10  +0.0394 [+0.0158, +0.0714]  W/L/T 15/0/366  EXCLUDES 0
```

**The second half held and the first half did not: K=1 spans zero.** The magnitude at K=10 grew as
predicted (+0.0273 at 256q -> +0.0394 at 381q), and the cells that do exclude zero are still measuring
tag closure, which was the substantive point. **But "at every K" was an overstatement and is corrected
here rather than quietly dropped.** The reason is visible in the census: at K=1 M1 itself recovers only
2 of 381, so there is too little on either side to separate.

#### Where both arms produce molecules, M1 is still behind

```
M1 - M0Y permissive  K=1  -0.0079 [-0.0193, +0.0029]  W/L/T 1/4/376   spans 0
M1 - M0Y permissive  K=5  -0.0079 [-0.0310, +0.0113]  W/L/T 7/10/364  spans 0
M1 - M0Y permissive  K=10 -0.0052 [-0.0238, +0.0125]  W/L/T 9/11/361  spans 0
```

**M1 behind on points at every K, every interval spanning zero — the formatting advantage is real and
the chemistry is indistinguishable, now on the complete panel.** Prompt equality verified against
stored text, **381 of 381 byte-identical**. 15 of 381 queries saturate the 192-token ceiling and are
structurally unscoreable; the reduced n=366 column changes no verdict.

**M0-HSY is a DIFFERENT OBJECT and is not pooled with this.** At its last read 71 of 96 queries
produced molecules, so its contract zero is a genuine chemistry zero while M0-Y's is silence. **The two
arms' zeros must never share a sentence.**

**Ragged-K: both frozen arms are K=50 and the trained arms K=10, so trained-vs-frozen runs on the K=10
prefix and only the frozen arms compare to mol2mol and rules at K=50.**

### Finding 82 — EXPLORATORY, and it DEFLATES: the frozen control matches M3 exactly in the high-similarity corner

**Date**: 2026-12-27 · `highsim_investigation.py`, K=10, exploratory, no multiplicity correction.

#### First, the independence question — and the answer is NO

```
stratified_paired_recovery.py   Morgan r=2/2048/chirality ON · band sim>=0.8
exposure_within_matched.py      Morgan r=2/2048/chirality ON · band sim>=0.8
hit_conditioned_edits.py        Morgan r=2/2048/chirality ON · Tanimoto of hits vs misses
```

**Read from the three scripts: the first two are THE SAME MEASUREMENT** — stratified recovery in the
`sim>=0.8` band — **differing only in denominator** (all references vs unexposed references). The third
asks a different question but shares the fingerprint. **All three share one fingerprint and one cut, so
their agreement is not corroboration.** The three-confirmations-sharing-a-defect lesson, and it applies
to a result of mine.

#### The real independence test: vary the fingerprint AND the cut

```
fingerprint              cut    n_q   M3   M1  mol2mol  rules  M0-Y frozen
morgan_r2_2048_chiral    0.7    198   16   11    11       7        14
morgan_r2_2048_chiral    0.8    101   12    8     1       4        12
morgan_r2_2048_chiral    0.9     35    4    6     0       0         7
rdkit_topological        0.7    284   19   13    14      10        16
rdkit_topological        0.8    246   19   13    12       9        16
rdkit_topological        0.9    188   14   10     9       7        15
```

**mol2mol's 1/101 is the anomaly, not M3's 12.** Under the same fingerprint at 0.7 mol2mol scores 11;
under RDKit at 0.8 it scores 12. **The collapse to 1 exists only at Morgan@0.8**, and a corner that
exists at one (fingerprint, threshold) pair is a property of that pair.

#### The control that ends it: the FROZEN model scores identically

```
HEADLINE POPULATION  Morgan@0.8 unexposed, n=101
   M3              12/101 (11.9%)
   M0-Y frozen     12/101 (11.9%)      <- frozen ChemDFM, NO training
   M1               8/101  (7.9%)
   rules_frequent   4/101  (4.0%)
   mol2mol          1/101  (1.0%)

M3 - M0-Y frozen     +0.0000 [-0.0943, +0.0940]  M3-only 6 · M0-Y-only 6   spans 0
M3 - M1              +0.0396 [-0.0388, +0.1325]  M3-only 8 · M1-only 4     spans 0
M3 - rules_frequent  +0.0792 [-0.0354, +0.1909]  M3-only 12 · rules-only 4 spans 0
M3 - mol2mol         +0.1089 [+0.0241, +0.2030]  M3-only 12 · mol2mol 1    EXCLUDES 0
```

**The frozen backbone matches M3 to the query — 12 and 12, with a 6/6 paired split and a paired
difference of exactly 0.0000.** At Morgan@0.9 the frozen arm is AHEAD of M3, 7 to 4. **So the
high-similarity corner is not something training produced**, and **M3 is separable from exactly one arm:
mol2mol, the arm that collapses there under this fingerprint alone.**

**Reading it as "reasoning helps on high-similarity references" was available for hours and is refuted
by the control. It is a mol2mol weakness in one band under one fingerprint, not a trained-arm
strength.** The paired test against the only matched control returns 0.0000.

#### Publication concentration and leave-one-out, reported either way

```
M3's 12 hits:  doc_60568 3/8 · doc_110897 3/3 · doc_21321 2/11 · doc_124382 1/3 · doc_121951 1/2
excluding doc_60568    M3  9/93 (9.7%)  · M1 3 · mol2mol 1 · rules 4 · M0-Y 6
excluding doc_110897   M3  9/98 (9.2%)  · M1 8 · mol2mol 1 · rules 4 · M0-Y 12
excluding doc_21321    M3 10/90 (11.1%) · M1 7 · mol2mol 1 · rules 4 · M0-Y 12
```

**M3's rate survives every single-publication exclusion (9.2-11.1%), so it is not one congeneric
series.** `doc_110897` at 3 of 3 is fully recovered and is a candidate series; removing it costs M3 three
hits and costs the frozen arm none, which is the one place the two arms come apart. **Not a finding at
n=3.**

**Reasoning-to-edit correspondence is NOT manufactured here.** Whether the implemented edit is THE
PROPOSED edit requires a chemist reading the sentence against the transformation; the deterministic
split is refused for the same reason classes 2 and 3 were kept in one bucket.

**M0-Y is K=50 truncated to its K=10 prefix, the free direction, per the ragged-K rule.**

### Finding 83 — CONSOLIDATED E2Dev, 381 queries, six arms: on unexposed references the FROZEN model is indistinguishable from everything

**Date**: 2026-12-27 · Full panel, K=1/5/10, Morgan r=2/2048/chirality ON, Bemis-Murcko stereo
preserved. **M0-Y was materialised as two standard prediction streams by REPLAYING its existing 19,050
attempts** (permissive from `untagged_canonical`, contract from `product_canonical`; 381 x 50 exactly,
one `method_id` each, molecule counts 16,762 and 71 reproducing the census) — **a replay, not a
regeneration**, so every existing scorer takes it unchanged.

#### Direct recovery, and the stratum that matters is the unexposed one

```
K=10              ALL(381)    UNEXPOSED(360)   EXPOSED(44)
mol2mol          42 (11.0%)    17  (4.7%)      26 (59.1%)
M3               19  (5.0%)    19  (5.3%)       0  (0.0%)
M0-Y frozen      17  (4.5%)    16  (4.4%)       1  (2.3%)
M1               15  (3.9%)    13  (3.6%)       2  (4.5%)
rules_frequent   12  (3.1%)    11  (3.1%)       1  (2.3%)
```

**On contamination-free references five arms sit within 2.2 points of each other — 19, 17, 16, 13, 11 —
and one of them is an UNTRAINED FROZEN BACKBONE and another a goal-blind vocabulary sampler.**

```
PAIRED, publication-clustered, 10,000 resamples, K=10
mol2mol - M0-Y frozen   unexposed +0.0028 [-0.0459, +0.0475]  W/L 14/13  spans 0
mol2mol - M0-Y frozen   exposed   +0.5682 [+0.4524, +0.6905]  W/L 25/0   EXCLUDES 0
mol2mol - M1            unexposed +0.0111 [-0.0319, +0.0534]  W/L 14/10  spans 0
mol2mol - M1            exposed   +0.5455 [+0.3947, +0.6667]  W/L 25/1   EXCLUDES 0
M3 - M1                 unexposed +0.0167 [-0.0088, +0.0452]  W/L 14/8   spans 0
M3 - M1                 exposed   -0.0455 [-0.1351, +0.0000]  W/L 0/2    spans 0
```

**mol2mol's ENTIRE measurable advantage over an untrained frozen model lies in the exposed stratum:
+0.5682 exposed against +0.0028 unexposed, 25 wins to 0 against 14 to 13.** Every unexposed contrast in
the grid spans zero.

#### Scaffold and NOVEL, where the frozen arm does better than the trained ones

```
K=10            scaffold ALL   NOVEL(256)   recall   valid   parcopy   U_K   divers   maxTan   NULL
M1                173/381        18          0.0109  0.8640  0.0202     9    0.5917   0.7959  0.7170
M0-Y frozen       173/381        19          0.0138  0.8799  0.0525     6    0.4661   0.7959  0.7170
mol2mol           168/381        29          0.0464  0.8616  0.0037     8    0.3736   0.7872  0.7170
M3                157/381        13          0.0145  0.8483  0.0451     9    0.5824   0.7963  0.7170
rules_frequent    154/381         5          0.0087  0.8996  0.0000     8    0.3392   0.8333  0.7170
M0-Y contract       0/381         0          0.0000  0.0037  0.0000     0       --    0.6615  0.7170
```

**The frozen arm TIES M1 for first on scaffold ALL (173/381) and BEATS both trained arms on NOVEL (19
against 18 and 13).** NOVEL is the parent-copy-proof column by construction, so that is not bought by
returning the input — though the frozen arm's parent-copy rate is the highest of the real arms (0.0525).

**MaxTan inverts the ranking again, for the second panel: `rules_frequent` is highest at 0.8333 — the
furthest above the 0.7170 parent null — and recovers the least.** Never a ranking.

#### The contract row is a format refusal, with its census in the cell

```
M0-Y contract   0/381 at K=1, 5 AND 10 · validity 0.0037 · 71 molecules · 14 of 381 queries scoreable
```

**367 of 381 queries produced nothing scoreable.** The 0/381 beside mol2mol's 42/381 reads as a
chemistry defeat and records a format refusal. **The `divers` figure for this row is computed on 71
molecules over 14 queries and is not reportable; `U_K` 0 is why.**

**Ragged K: M0-Y, mol2mol and rules are K=50 (truncated to the K=10 prefix, the free direction); M1 and
M3 are K=10 and cannot be extended. K=10 is THE comparison and leads every table.** Series recovery
**UNOBTAINABLE**; exposure-filtered E and P **not_examinable** (F77).

### Finding 84 — THE CUMULATIVE TABLE: twelve metrics, four populations, and FOUR distinct non-numbers

**Date**: 2026-12-27 · `cumulative_table.py`. **It recomputes NOTHING** — it renders
`E2DEV_POP_<pop>.json` (chemistry, via a new `--restrict` on `e2dev_full_table.py` so the population
columns run the SAME metric code as the full panel) and `E2DEV_DEP_FOUR_POPULATIONS.json` (D/E/P).
**A population column therefore cannot drift from the full-panel column beside it, and the table is
not a second implementation of any metric.**

#### The four populations, printed with every number

```
full_381            every query; no filter
small_molecule_353  full MINUS the 28 parents matching the approved peptide backbone-bond rule
                    (SMARTS [NX3][CX4H1,CX4H2][CX3](=[OX1])[NX3], >=10 matches, preflight.py).
                    ORDINARY, NOT exposure-derived; scored against ALL its references.
ref_filtered_360    >=1 UNEXPOSED reference; MIXED queries INCLUDED, scored on unexposed only
strict_337          NO exposed reference anywhere; the 23 mixed queries dropped WITH their
                    unexposed references. CONSERVATIVE, and NOT more correct.
```

**28 of 381 caught, reproducing the recorded figure exactly; 381 − 28 = 353; containment verified by
row membership.** `--restrict` **REFUSES an id not on the panel** (proven) and the accept direction is
proven by four differing denominators.

#### FOUR non-numbers, each with a different cause — the distinction a twelve-metric table loses

```
UNOBTAIN      verified series recovery. No series field exists on either panel. Never 0, never blank.
not_exam      the EXPOSURE-FILTERED metric is not examinable. E's labels cover 1379 of 4213 (32.7%)
              and the other 2834 are BORROWED from siblings that ALL have a DIFFERENT PARENT;
              exposure is a property of the (parent, reference) PAIR. P draws from the 91,073-row
              corpus with no labels at all.
ord           an ORDINARY metric on that population's query ids -- NOT exposure-filtered. A blank
              here would conflate "ordinary, restricted" with "exposure-filtered, unobtainable".
input_absent  ordinary same-paper recovery, computable in principle, but its corpus (d5k/tables) is
              not on this machine. A THIRD state, distinct from not_exam and from 0.
*             computed on the FULL panel, so its denominator is 381 and NOT this population's n.
              Printed with its own denominator rather than relabelled.
```

**D's exposure labels cover 1379 of 1379 (100%), so filtered D is examinable on every population;
E and P are not.** That asymmetry is the whole reason the table needs more than one absence marker.

#### K=10, direct recovery across the populations

```
arm              full_381   small_mol_353   ref_filt_360   strict_337
mol2mol           42/381      42/353         17/360         15/337
M3                19/381      19/353         19/360         19/337
M0-Y frozen       17/381      17/353         16/360         16/337
M1                15/381      15/353         13/360         13/337
rules_frequent    12/381      12/353         11/360         11/337
M0-Y contract      0/381       0/353          0/360          0/337
```

**M3's count is invariant across all four (19/19/19/19) because it recovers no exposed reference;
mol2mol falls 42 -> 17 -> 15. In the strict column M3 is the HIGHEST arm, 19 against mol2mol's 15** —
and every paired interval in that column still spans zero, so it is not a lead.

#### The rules this table does not break

```
scaffold ALL vs NOVEL, K=10 full:  M1 173/381 & 18/256 · M0-Y 173/381 & 19/256 · mol2mol 168/381 & 29/256
                                   M3 157/381 & 13/256 · rules 154/381 & 5/256
maxTan vs NULL, K=10 full:         rules 0.8333 vs 0.7170  <- HIGHEST, recovers LEAST
                                   M3 0.7963 · M1 0.7959 · M0-Y 0.7959 · mol2mol 0.7872
contract census:                   71 valid molecules of 19,050 attempts, rate 0.0037, 14 queries
```

**Scaffold ALL ranks M1 and the FROZEN arm joint first while mol2mol leads NOVEL 29 to 19 and 18** —
the ALL column cannot rank arms and NOVEL is the parent-copy-proof column. **MaxTan inverts again,
with both rule arms highest above the null while recovering least; it never ranks.** The contract row
carries its census in the cell: **0/381 over 14 scoreable queries is a format refusal.**

**Distributional medians are WITHHELD as `thin` below 100 valid molecules while COUNTS stay exact** —
a diversity median over 71 molecules from 14 queries is not a rate.

#### An unanticipated finding: the peptide queries depress validity for EVERY arm

```
validity, K=10     full_381   small_molecule_353
mol2mol             0.8616        0.9093
M3                  0.8483        0.9136
M1                  0.8640        0.9289
M0-Y frozen         0.8799        0.9291
rules_frequent      0.8996        0.9005
```

**Removing 28 peptide parents raises validity by 4.5-6.5 points for every generative arm and barely
moves the rule arm (0.8996 -> 0.9005).** The rule baseline applies a stored transformation and does not
have to emit a long SMILES, so it is the control that shows the effect is about GENERATION LENGTH
rather than about the queries being intrinsically harder. **Not a separately designed experiment — it
fell out of reporting the population as a named column rather than as a note.**

**Eligibility is DERIVED from `TASK_SPECS`, never listed.** No objective- or reasoning-shaped metric
appears in this table: those belong to `reasoning-owner`'s lane, and nothing here is scored against a
rationale.

### Finding 85 — CORRECTED FRAMING: equal aggregate performance with DIFFERING recovered molecules

**Date**: 2026-12-27 · The user's framing of the high-similarity result is more precise than the one
I committed in F82, and **it replaces "refuted" in place.** Measured at molecule level, which is where
the claim actually lives:

```
HIGH-SIMILARITY UNEXPOSED, Morgan r=2/2048/chirality ON @ 0.8, n=101 queries, K=10

QUERY level       M3 12/101 · M0-Y frozen 12/101 · both 6 · M3-only 6 · frozen-only 6
MOLECULE level    M3 13     · M0-Y frozen 13     · both 7 · M3-only 6 · frozen-only 6
OVERLAP           of the union of 19 recovered molecules, 12 (63%) are found by ONE arm only
```

**Identical counts at BOTH levels — 12/12 queries and 13/13 molecules — while 63% of the union is
exclusive to one arm.** So the correct statement is **equal aggregate performance with differing
recovered molecules**, not that the two arms are doing the same thing.

**Both halves must travel together.** Two arms finding different molecules at the same rate is a real
property and is not nothing. **And it still does not rescue a training claim: an untrained backbone
reaching the same rate by a different route is still an untrained backbone reaching the same rate.**
My "refuted" was too blunt about the first half; the training conclusion is unchanged.

### Finding 86 — The complete table is now the deliverable, with reasoning columns PENDING and a family-wise reading

**Date**: 2026-12-27 · `cumulative_table.py` extended. **The exact-hit table is no longer carried
forward as the scientific update; the twelve-metric grid is the deliverable.**

**Reasoning columns are PRINTED AS `pending`, not omitted** — `plaus`, `coher`, `strat_impl` appear on
every row so the gap is visible in the table itself and the two halves join on a named column rather
than someone discovering later that a column was silently absent. **They are `reasoning-owner`'s and
nothing here is scored against a rationale.**

#### The family-wise reading, inherited rather than reinvented

`widened_k_table.py` stopped printing a bare `p<0.05` asterisk because **a bare marker over a K-grid
marks chance by construction.** The same discipline now governs this grid:

```
intervals computed                         36
intervals EXCLUDING zero                    0
expected to exclude by chance at 95%        1.80
Bonferroni-equivalent level for the grid   0.0014 (0.05 / 36)
```

**Zero of 36 intervals exclude zero, against 1.80 expected by chance.** Across every trained-vs-frozen
and M3-vs-M1 contrast, at every K, on all four populations, **nothing separates** — and this is the
cleanest form that statement has taken, because the grid is large enough that a chance exclusion was
the expected outcome and none appeared.

**The non-independence is printed with the threshold rather than hidden by it: the four populations
are NESTED SUBSETS (337 inside 360, both inside 381) and K is nested on ONE ordered stream (K=1 inside
K=5 inside K=10).** So 36 is an **upper bound** on the number of independent tests and the implied
correction is conservative. Stating that beside the level is the difference between a correction and a
ritual.

**Four standing rules verified unrelaxed in the wider table**: S renders `UNOBTAIN` on every row;
scaffold ships ALL and NOVEL together; maxTan never appears without the parent null in the same cell
and ranks nothing; the four populations carry their definitions, are never pooled, and
exposure-filtered metrics are distinguished from ordinary metrics on the same ids by `ord` /
`not_exam` / `input_absent` / `*`.

### Finding 87 — Representative chemical examples, selected by a rule frozen BEFORE selection

**Date**: 2026-12-27 · `representative_examples.py`, implementing
`EXAMPLE_SELECTION_RULE.v1.frozen.md` (**committed at `e0ff376` before any example was chosen**).
Seven cases, each the **MEDIAN** of its candidate set, with the set size, chosen index, sort axis and
axis value printed beside the molecule.

```
case                                      n_cands  idx  axis value   range
1 trained-arm recovery (M3)                   52    26    0.8219   0.6250..1.0000
2 FROZEN-arm recovery (M0-Y permissive)       33    16    0.8169   0.6250..1.0000
3 mol2mol recovery, EXPOSED reference         59    29    0.6939   0.5357..1.0000
4 mol2mol recovery, unexposed reference       35    17    0.7586   0.5000..0.8182
5 parent copy                                463   231  453.52 Da  186.26..1079.32
6 peptide query                                2     1   134 heavy atoms   THIN
7 near-miss (clears the null, matched none) 1207   603    0.7703   0.7172..1.0000
```

**The rule demonstrably did its job, and case 7 is the proof: the near-miss set's MAXIMUM is Tanimoto
1.0000** — products fingerprint-indistinguishable from a reference that are nonetheless not a
canonical match. **That is precisely the "4 of 617 at exactly 1.000" population a descending sort
reached last time.** The median rule returned 0.7703 instead. The tail still exists; it was simply
not selected.

**Case 6 is reported THIN (2 candidates, both 134 heavy atoms) rather than dropped** — a median over
2 is not a median, and the peptide population rarely yields a recovery, copy or near-miss at all.

#### Two defects in my own renderer, caught before shipping

- **A manufactured `nan`.** Case 5 printed "best similarity to any reference nan" because a parent
  copy is not a near-miss candidate and never had that quantity computed. **A `float('nan')` in the
  cell is the absent-presenting-as-a-measurement pattern inside the examples script itself.** It now
  says the quantity was NOT COMPUTED for that case, with the reason.
- **A SMILES printed under a `RATIONALE` heading.** The first version fell back to `raw_text`, so the
  frozen arm's bare untagged SMILES, and the parent copy's own product, appeared as though they were
  reasoning. **Printing a molecule under a reasoning heading would read as reasoning the arm never
  produced.** Each arm now states what it actually emits: M1 is product-only (**a zero there is
  SILENCE, not incoherence**), mol2mol is goal-blind by its own recorded field and emits no text, and
  the frozen arm's `raw_text` is a bare SMILES.
- **And M3's reasoning was nearly under-reported the same way**: it is a chain, so its hypothesis and
  strategy live in `rows[].plans[]` joined through `plan_index`, not on the attempt. The loader now
  performs that join, with the reason in its docstring — **the error that once reported a chain arm
  at 100% `no_reasoning_emitted` over 2,146 attempts.**

**NO RATIONALE IS ADJUDICATED AGAINST ITS MOLECULE.** Case 1's plan text and its edit are both shown;
whether the implemented edit is the proposed one needs a chemist and stays in `reasoning-owner`'s
lane. Every case carries its parse policy, its exposure label and its populations.

**These are ILLUSTRATIONS, NOT EVIDENCE** — stated in the script, the frozen rule and the artifact. No
rate, ranking or conclusion is drawn from seven molecules.

### Finding 88 — WHICH identifier is missing for verified series, and exactly what an upstream build must emit

**Date**: 2026-12-27 · The user asked not merely that series recovery is UNOBTAINABLE but **which
identifiers are missing, which tables were checked, the key that would join, and what upstream would
have to emit.** All four, measured.

#### Tables checked, with their keys

```
matched_core_dev_v1.jsonl     n=  447  series-like keys: NONE
  keys: engine, episode_uid, hypothesis, objective, pair_uid, paper_id, parent_smiles,
        partition, plan_id, product, strategy
matched_core_train_v1.jsonl   n=9,659  series-like keys: NONE   (same key set)
dev_query_inputs_v1.jsonl     n=   16  series-like keys: NONE
E2Dev_scoring_only.json       n=  381  series-like keys: NONE
  keys: direct, engine, episode_uids, n_references, objective, pair_uids, paper_id,
        parent_smiles, reasoning
```

Searched for `series, congener, chemotype, cluster, analog(ue), scaffold_id, set_id, family,
group_id, sar_series, series_id, series_label`. **None present in any panel-side table.**

#### The field that DOES exist upstream — and why it still cannot key a series

`v9_2_all_pairs.csv` (3,021 pairs / 97 papers) carries a v9.3 field the checker hard-errors on:

```
pair_basis       explicit 1197 · systematic 941 · stated_series 883
parent_basis     stated_series_parent 1245 · explicit_reference 1012 · sar_comparator 672
relationship_type design_analogue 2064 · sar_comparison 790 · synthetic_relationship 90

pair_basis == 'stated_series':  883 rows over 63 papers · median 10 per paper, MAX 77
```

**`stated_series` is a BASIS FLAG, not a series IDENTITY.** It records that a pair was formed on the
basis of a series the authors stated; **it does not record WHICH series.** With a median of 10 and up
to 77 such pairs in one publication, nothing distinguishes series A from series B. Candidate keys
checked among those 883 rows:

```
episode_id          160 distinct   a design EPISODE, not a series: episodes can share a series and
                                   one episode can span series
table_ref           237 distinct   closest practical proxy -- papers often tabulate one series per
                                   table -- but it is a LOCATION, and a series can span tables
parent_label        121 distinct   a series is defined by a common core, not by one parent
naming_convention     8 distinct   paper-level, far too coarse
figure_scope          1 distinct   useless
```

**Using `table_ref` would MANUFACTURE a series rather than verify one**, which is the whole reason S
stays UNOBTAINABLE instead of being approximated — the same refusal as declining to build a sampled
rules vocabulary that would need a permanent caveat.

#### What an upstream build must emit

**A `series_id` per pair, author-stated, scoped within a publication, with the quote that names the
series** — i.e. wherever the extractor already writes `pair_basis=stated_series` it must also write
WHICH stated series, and the span of text that says so. The join would then be
`(paper_id, series_id)`, and verified series recovery becomes computable without any new chemistry.

**And the flag does not even reach the panel: `pair_basis` is absent from every panel-side table
above.** So two things are needed, not one — emit the identity upstream, and propagate it into the
panel build.

### Finding 89 — Reporting reset: exact recovery is now a SECONDARY column

**Date**: 2026-12-27 · `cumulative_table.py` reordered. **Everything built stays; the column order and
the headline change, and the change is substantive rather than cosmetic.**

The table now leads with **same-paper, series, episode, reference recall, scaffold, novel scaffold and
chemical quality**, with **D exact at the right-hand end behind a `|`**.

```
K=10, MAIN population
arm             P(paper)  S(series)  E(epis)  recall  scafALL   NOVEL   valid  parcpy  U_K  | D exact
mol2mol          114/381   UNOBTAIN   61/381  0.0464  168/381  29/256  0.8616  0.0037   8  |  42/381
M1                47/381   UNOBTAIN   23/381  0.0109  173/381  18/256  0.8640  0.0202   9  |  15/381
rules_frequent    36/381   UNOBTAIN   19/381  0.0087  154/381   5/256  0.8996  0.0000   8  |  12/381
M0-Y frozen     input_abs  UNOBTAIN   28/381  0.0138  173/381  19/256  0.8799  0.0525   6  |  17/381
M3              input_abs  UNOBTAIN   24/381  0.0145  157/381  13/256  0.8483  0.0451   9  |  19/381
```

**The reorder matters because the arms rank differently in the leading columns than in exact
recovery**: scaffold ALL puts M1 and the FROZEN arm joint first at 173/381 while mol2mol leads NOVEL
29 to 19 and 18, and exact recovery puts mol2mol 42 against M1's 15. **A reader who saw exact recovery
first read the whole matrix through it.**

**Populations are now MAIN plus SENSITIVITY, not peers.** `full_381` **is** the canonical split's
validation side — its 124 publications come from the 470 validation publications — so it is labelled
`MAIN (canon. dev)` and the other three are labelled `sens:`. **They stop being presented as separate
datasets. TEST OUTCOMES STAY SEALED: the canonical split's test side is counts only and is scored
nowhere here.**

**Ordinary metrics LEAD and exposure-adjusted figures are the sensitivity analysis.** The `ord` /
`not_exam` / `input_absent` / `*` distinction already implemented this; the change is which one leads,
and **the ordinary table was never delayed waiting for exposure labels.**

### Finding 90 — The exclusive pair, as cases: equal aggregate, different molecules, made concrete

Two cases added under the frozen rule, both medians of their sets:

```
8. Recovered by the FROZEN arm, NOT by M3   n=10  idx 5  Tanimoto 1.0000 (range 0.8000..1.0000)
   parent  Cc1ccc(S(=O)(=O)N2CCC(C(=O)NC3CCCCCC3)CC2)c(C)c1
   product Cc1ccc(S(=O)(=O)N2CCC(C(=O)NC3CCCCC3)CC2)c(C)c1     reference EXPOSED, matched
   edit    d_heavy -1 · d_MW -14.03 · scaffold CHANGED

9. Recovered by M3, NOT by the frozen arm   n=13  idx 6  Tanimoto 0.8219 (range 0.7500..1.0000)
   edit    d_heavy -1 · d_MW -17.99 · scaffold RETAINED        reference unexposed, matched
```

**Case 8 is a cycloheptyl-to-cyclohexyl ring contraction with Tanimoto 1.0000 and a CHANGED Murcko
scaffold** — fingerprint-identical, structurally different. It is a concrete demonstration that the
similarity policy and the scaffold policy disagree **by design**, and that a reader comparing the two
columns is comparing two different instruments.

**The frozen arm's exclusive recoveries are concentrated at fingerprint-identical edits (median
exactly 1.0000 over 10 candidates) while M3's sit at 0.8219.** Both are medians, not tails. **No
conclusion is drawn from 10 and 13 candidates.**

### Finding 91 — The P column is CLOSED, and on the metric that now leads the matrix the FROZEN arm is SECOND

**Date**: 2026-12-27 · Same-paper recovery became the leading metric while reading `input_absent` for
M0-Y frozen and M3 — **the two most load-bearing rows in the campaign.** The corpus was recovered and
the column is complete.

#### The search, in the order the record prescribes, and the first two steps both paid

1. **The repo's own code already reached a pairs corpus.** `w2_denominators.py:47` reads
   `data/v93_production_reference/tables/pairs.parquet`, which **exists locally**. **It is the WRONG
   corpus and the check that caught it is the waterfall:**

   ```
                                    found      recorded
   pairs_all                       91,073     157,468    DIFFERENT
   after_resolved_and_not_null     86,511     150,677    DIFFERENT
   papers_with_references           2,843       4,785    DIFFERENT
   ```

   **91,073 is EXACTLY the GPT-3K cohort alone.** The "production reference" is half the corpus, and
   using it would have silently dropped the entire Claude cohort (66,395 pairs) while producing a
   clean, plausible, non-comparable P for every arm. **The substitution my own earlier finding
   refused, now measured rather than argued.**

2. **The recovery archive was in `~/Downloads`, not `~/Documents`, and the tables were one level
   down** — `SARsmith_recovery_20261225.zip -> archives/CovalentFormer_D5K_review_v1.zip ->
   tables/CF-v93-Claude-2K/pairs.parquet` and `tables/CF-v93-GPT-3K/pairs.parquet`, the exact two
   cohorts `COHORTS` names. **Found by LISTING the archive's nested entries rather than searching for
   a remembered path**, which is the same move that found the claude2k cohort under its export name.

3. **Hosts checked and negative**: neither A nor B carries a `CF-v93-*` directory or any
   `pairs.parquet`.

#### Comparability PROVEN, not assumed — which is what licenses using it

```
waterfall    157,468 -> 150,677 -> 150,656 -> 4,785 papers   EVERY STAGE MATCHES the recorded stats
identity     arms present in BOTH artifacts, P at K=1/5/10:  9 of 9 IDENTICAL
             M1 5/26/47 · mol2mol 48/103/114 · rules 7/23/36
```

**A P computed on a differently-built reference set is not comparable to the numbers already in the
table**, so the control was run before any new figure was quoted. All nine match to the unit.

#### The closed column, K=10, and the result in it

```
arm              P(paper)   E(epis)   D(exact)   P-only beyond D,E
mol2mol           114/381    61/381     42/381          53
M0-Y frozen        61/381    28/381     17/381          33      <- SECOND
M1                 47/381    23/381     15/381          24
M3                 45/381    24/381     19/381          21
rules_frequent     36/381    19/381     12/381          17
M0-Y contract       0/381     0/381      0/381           0
```

**On the metric that now LEADS the matrix, the untrained frozen backbone ranks SECOND — 61/381,
above both trained arms (M1 47, M3 45).** It also leads them on `P-only beyond D,E` (33 against 24
and 21). **This is the same conclusion the exact-recovery column reached, arriving from the column
the reorder promoted, and it is the fourth independent measurement to put the frozen arm level with
or above the trained ones.**

**Note also that D and P rank M3 and M1 in OPPOSITE orders** — D has M3 ahead 19 to 15, P has M1
ahead 47 to 45. Neither difference is separable, and **an arm order taken from one column alone would
have been reported differently depending on which column led.** That is the reorder's point,
demonstrated on our own arms.

**P remains a far WIDER target — mean 23.5 references per paper against a median of 1 direct — and is
never to be called verified series membership.** S is still UNOBTAINABLE (F88).

### Finding 92 — PHASE B WORKBOOK on the frozen 100: every arm's median edit moves AWAY from the published compound

**Date**: 2026-12-27 · `phase_b_workbook.py`, Sections A and B, K=1/5/10/20. Panel
`E2Dev_REASONING_100_v1`, **`query_ids_sha256 ddbe10b2dc13b7cc` VERIFIED by recomputation** —
newline-joining the sorted ids reproduces the pin — **and NOT rebuilt**, because it was frozen at
K-agnostic query level and committed before two arms had any results, so the selection is provably
independent of them. 100 queries / 66 publications / max 5 per paper / 9 cells all non-empty /
**containment in `small_molecule_353` verified 100 of 100.**

Definitions for the two new metrics were **frozen and committed BEFORE computation**
(`METRIC_DEFINITIONS_B.v1.frozen.md`).

```
K=10, n=100     S series   P paper  E episode   recall  D exact | valid   U_K  divers  parcpy  scafALL  NOVEL  maxTan/NULL     impr_r  impr_med  tdiv
mol2mol         UNOBTAIN    31/100    11/100    0.0239  10/100  | 0.9472    8  0.3648  0.0030   57/100   8/68  0.8000/0.7368   0.1000  -0.1437   3.0
M0-Y frozen     UNOBTAIN    15/100     4/100    0.0065   3/100  | 0.9552    6  0.4571  0.0620   52/100   4/68  0.8095/0.7368   0.0916  -0.1628   4.0
M3              UNOBTAIN     9/100     3/100    0.0065   3/100  | 0.9390    9  0.5571  0.0370   46/100   3/68  0.8043/0.7368   0.0488  -0.1892   5.0
M1              UNOBTAIN     9/100     1/100    0.0022   1/100  | 0.9290    9  0.5884  0.0190   45/100   3/68  0.8000/0.7368   0.0451  -0.1984   5.0
rules_frequent  UNOBTAIN     7/100     2/100    0.0043   2/100  | 0.9014    7  0.3490  0.0000   39/100   0/68  0.8367/0.7368   0.0263  -0.1518   3.0
rules_random    UNOBTAIN     6/100     3/100    0.0043   2/100  | 0.9020    7  0.3511  0.0000   42/100   0/68  0.8246/0.7368   0.0242  -0.1547   3.0
drugassist      UNOBTAIN     0/100     0/100    0.0000   0/100  | 0.8870    4  0.4525  0.1600   52/100   2/68  0.7576/0.7368   0.0069  -0.1695   2.0
```

#### Improvement over parent: NEGATIVE for every arm, and the asymmetry is the reason

**`impr_med` is negative for all seven arms (−0.1437 to −0.1984) and `impr_rate` runs 0.7% to 10.0%.**
So **the median proposed edit moves the molecule FURTHER from the published compound than the parent
already was**, and fewer than one product in ten moves toward it.

**This is close to the expected outcome and the metric's dynamic range is why**, which belongs beside
the number rather than after it: **the parent null on this panel is 0.7368, so there is at most 0.263
of headroom above and 0.737 of room below.** An edit that is not the right edit must move away.
**So `impr_*` is mostly measuring "did the edit happen to be the correct one", which is exact recovery
in a continuous coat** — and the two columns do rank the arms nearly identically (mol2mol > frozen >
M3 ≈ M1 > rules > drugassist). **Reported as a structural proxy with no potency content, exactly as
the frozen definition required.**

**mol2mol leads `impr_rate` at 0.0999 and the FROZEN arm is second at 0.0916, above both trained
arms** — the fifth independent measurement placing the frozen backbone level with or above them.

#### Transformation diversity: the trained arms apply the MOST kinds of edit and recover least

```
tdiv at K=10   M3 5.0 · M1 5.0 · M0-Y frozen 4.0 · mol2mol 3.0 · rules 3.0 · drugassist 2.0
```

**M1 and M3 apply the most distinct transformation kinds (5 signatures per query) and sit below
mol2mol and the frozen arm on every recovery column.** Consistent with their higher internal
diversity (0.588 / 0.557 against mol2mol's 0.365): **exploration is not these arms' binding
constraint**, which is the opposite of the remedy a low recovery number alone would suggest. **`tdiv`
is a LOWER BOUND and deliberately not a chemical taxonomy.**

#### Ragged K, handled as three states

**K=20 is a free prefix of the K=50 streams and UNAVAILABLE for M1, M3 and DrugAssist** — rendered
`UNAVAIL` with the reason, never 0 and never repeated from K=10. At K=20 the frozen arm's `tdiv`
rises to 5.0, above mol2mol's 4.0.

#### What is PENDING rather than absent, with reasons

```
M4, M5                      do not exist yet
MolOptAgent-7B, Qwen3-8B    no E2Dev stream on this machine
M0-HSY frozen reasoning     PARTIAL: 8 of 12 shards, reconciled 8-for-8 against the SOURCE;
                            not scored, and NO zero characterised until the panel completes
M2                          no E2Dev stream: the only M2 panel file is E1Dev -- 46 queries, K=50,
                            ZERO overlap with the E2Dev panel -- despite being named
                            PANEL_M2_complete.json
Sections C/D                reasoning-owner's: plausibility, coherence, strategy implementation,
                            intervention -- PENDING columns, never omitted
Section E                   train-owner's -- PENDING
```

**`PANEL_M2_complete.json` is a filename making a claim its contents do not support** — complete for
E1Dev, and not an E2Dev stream at all. Checked by intersecting its query ids with the panel (0 of 46)
rather than by reading the name.

**DrugAssist's 0/100 IS a chemistry zero and may be characterised: its panel is complete** (381
queries at K=10) and it produced molecules on this subset (validity 0.8870, U_K 4). **That is the
distinction M0-Y's silence lacked.**

**Test-Full and Test-Clean are SEALED and appear nowhere in this workbook.**

#### Two defects caught in my own plumbing

- **`--restrict` was ACCEPTED AND IGNORED.** A patch asserted mid-way and never wrote the application
  code, so the flag parsed and did nothing — **the run reported `/381` denominators under the
  `REASONING_100` panel name** and would have been read as the 100-panel. Caught by reading the
  denominator rather than the arm names. **The ignored-flag trap, in my own hands, hours after
  recording `--out` as its canonical instance.**
- **A stale artifact rendered a present arm as UNAVAIL.** The first Section-A run used a nonexistent
  DrugAssist path; the workbook then showed `UNAVAIL` for an arm whose real figures are 0/100 at every
  K. **An absent INPUT presenting as an unavailable METRIC** — fixed by pointing at the real stream
  and re-running, not by special-casing the renderer.

### Finding 93 — The DrugAssist `--mode` merge, taken from biu-owner's implementation after the ownership hook refused their commit

**Date**: 2026-12-27 · `run_end_to_end_drugassist.py`. **The implementation is biu-owner's; the commit
is mine, because the path is my claim.** They implemented and tested the merge, the pre-commit hook
refused the commit, **and they reverted rather than using `ALLOW_SHARED_TREE_COMMIT`** — restoring my
committed version and reverting their rename with the bytes verified unchanged
(`4c11869e33e5582e` before and after). **Two owners committing to one file under one message is how an
author line stops meaning anything**, and declining the override was the right call.

**They were also right that the work was outstanding rather than done.** Verified against my own
commit: **`ec99f40` touched only `CLAUDE.md`** (23 insertions, one file) — it records the diagnosis and
prescribes the merge while the runner was unchanged, `mode=Mode.A` still hardcoded at line 220. **My
own entry described a fix that did not exist in the code**, which is the documentation-ahead-of-
mechanism failure recorded in this file, now committed by me.

#### What the merge does

```
--mode  REQUIRED on generate, choices (A, B), NO DEFAULT
        a default cannot distinguish "not set" from "set to A"
_MODE   resolved ONCE before the 28 GB load; Mode B passes goal_text=q["objective"]
record  carries mode, mode_provenance "declared_on_command_line", and a note saying why
```

**The field-name detail was checked against the artifact that actually produced the stream, not
recalled**: `GenerationQuery.goal_text` is the dataclass field (`interface.py:102`) while the panel key
is `objective`, and the recovered Mode B variant does `goal_text=q["objective"]` at line 297.
biu-owner had it wrong first and corrected it against that file.

**The pre-load refusal is biu-owner's addition and is kept.** A `--mode B` run on an objective-less
panel would otherwise `KeyError` with 28 GB resident — **and this file exists partly because an
`AttributeError` after a completed 2,300-attempt generation destroyed that run's record.** Refusing
before the load is the same discipline as running `--help` in a deployed tree.

#### Verified in FOUR directions by me, not accepted on the handoff

```
1  no --mode                        exit 2  "the following arguments are required: --mode"
2  --mode B, objective-less panel   exit 1  REFUSING --mode B: 2 of 2 queries carry no objective
3  --mode B, WITH objectives        exit 1  "mode: B (declared on the command line)" -> HFValidationError
4  --mode A, objective-less panel   exit 1  "mode: A (declared on the command line)" -> HFValidationError
regression  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m pytest tests/sarsmith_eval/test_lm_adapters.py -q
            -> 69 passed, 0 skipped, 0 failed
```

**Cases 3 and 4 are the non-vacuity half and they are proven by reaching the WEIGHTS LOADER**: the gate
let them through, so it is not a guard that refuses everything. Case 4 matters on its own — **Mode A on
an objective-less panel is legitimate and must not be refused.**

#### Two instrument errors in my own verification, both caught by redoing it

- **My first run of cases 2-4 was INCONCLUSIVE and I nearly read it as a result**: all three died on
  `--weights` before reaching the mode logic, so nothing about the gate was tested. **A refusal for the
  wrong reason looks identical to the refusal you were testing for.**
- **`echo "exit=$?"` after a pipe reported `exit=0` on an argparse failure** — the PIPESTATUS trap, for
  the fourth time in this project, in the one place where the exit code was the verdict. Re-run
  without a pipe.
- And the probe panel was a bare LIST where the loader wants `{"queries": [...]}`, which produced
  `TypeError: list indices must be integers` — **my fixture was wrong, not the code**, and reading the
  real `QUERIES_E2Dev.json` shape settled it in one command.

### Finding 94 — The two FROZEN arms are different objects: the frozen-parity result is M0-Y's alone, and M0-HSY sits BELOW the parent null

**Date**: 2026-12-27 · M0-HSY scored as a PARTIAL column from the 8 shards biu-owner placed in
`data/baselines/e2dev_m0hsy/` at reasoning-owner's request. **8 of 12 shards · 12,800 attempts · 256
of 381 queries · 50 attempts per query on all of them · 256 of 256 on the panel.**

**Its denominator is 66, NOT 100.** It covers 66 of the frozen 100, so it is scored on that
intersection and reported beside the arms that ran the same 66 — **scoring the 34 queries it never
ran as misses would report 66 queries of performance over a denominator of 100.** The intersection
is a SYSTEMATIC sample rather than a prefix, because the shards are strided over panel positions.

```
n=66, K=10                 valid    U_K  divers  parcpy  scafALL  NOVEL  recall  maxTan vs NULL
M0-HSY frozen reasoning † 0.0561      0  0.4535  0.0000     9/66   0/45  0.0033  0.7451 vs 0.7460
M0-HSY permissive       † 0.0561      0  0.4535  0.0000     9/66   0/45  0.0033  0.7451 vs 0.7460
mol2mol                   0.9324      8  0.3526  0.0045    39/66   4/45  0.0300  0.8039 vs 0.7460
M3                        0.9485      9  0.5662  0.0379    35/66   3/45  0.0100  0.8085 vs 0.7460
M1                        0.9348      9  0.5901  0.0182    33/66   2/45  0.0000  0.8043 vs 0.7460
M0-Y frozen               0.9615      6  0.4540  0.0742    38/66   3/45  0.0100  0.8103 vs 0.7460
```

#### The headline: "frozen" is not one arm

**M0-Y and M0-HSY are both the frozen backbone and they are not comparable objects.** M0-Y runs the
M1 prompt at 192 tokens; M0-HSY runs the M2 reasoning contract at 384. On the same 66 queries:

```
M0-Y    validity 0.9615 · U_K 6 · scaffold 38/66 -- statistically alongside mol2mol's 39/66
M0-HSY  validity 0.0561 · U_K 0 · scaffold  9/66 -- maxTan BELOW its own parent null
```

**So the repeated finding that the untrained backbone performs level with the trained arms is M0-Y's
ALONE and does NOT generalise to the frozen model as such.** Asked for the reasoning contract, the
same weights produce a molecule in 5.6% of attempts and a median of ZERO unique non-parent molecules
per query. **The frozen backbone's competitiveness is a property of the PROMPT it is given**, which
is a sharper claim than "frozen does as well" and cuts against the flattering reading in both
directions.

**M0-HSY is the only arm in the table below its own parent null (0.7451 vs 0.7460)** — printed in the
same cell, as the standing rule requires, because 0.7451 read alone says nothing.

#### Policy-invariance confirmed MECHANICALLY, not inferred

**Contract and permissive are identical at every K, to the last query** — and the field census says
why rather than leaving it to be assumed:

```
FIELD CENSUS, 12,800 attempts
   product_canonical  non-empty   658   (a CLOSED tag)
   untagged_canonical non-empty     0   (NO tag at all -- what sole-candidate recovery reads)
   both                             0
```

**M0-HSY's failures are UNCLOSED tags, which are neither field: recovery has nothing to recover.**
This now holds at eight times the denominator at which it was first reported.

#### A zero I manufactured in the exact cell under test

**My first build read `untagged_canonical` ALONE for the permissive stream and produced 0 molecules
of 12,800** — in the cell whose entire purpose is to compare the two policies. A clean, well-formed,
plausible zero for an arm that produces 658 molecules. **Permissive is the UNION** (`product_canonical
or untagged_canonical`), and the census now prints beside every count so the next reader cannot
repeat it. **Tenth instance of this shape in the campaign and the second of mine inside an instrument
built to measure the very thing the zero concerned.**

#### Two annotations, because they are two defects

M0-HSY's column carries **both** `*` PARTIAL (8 of 12 shards; the denominator is still growing, so no
figure is a panel rate) and **`†` SELECTED** (any rate computed over the molecules it DID emit is
conditioned on its own 5.6% format success). **Neither implies the other**, and **no zero of its is
characterised** — `NOVEL 0/45` and `parcpy 0.0000` are reported with their denominators and nothing
more, because four zeros in this campaign have stopped being zero once their denominator grew.

**Stream provenance**: the in-repo copy is biu-owner's, placed before they knew the directory was my
claim; my durable copy is out-of-repo at `~/Documents/SARsmith_artifacts_20261227/biu_m0y/`. **8 of 8
reconciled against the SOURCE**, which is the only check that detects an omission.

### Finding 95 — The split was RE-RUN WITHOUT ITS FORCED RESERVATIONS: 35.7% of publications moved, 520 historical TEST are now TRAIN, and every NEW training population is contaminated while every COMPLETED run is clean

**Date**: 2026-12-27 · **This was never a 311-row disagreement.** The reviewer's historical
`SPLIT_ASSIGNMENT.json` was retrieved from the archives and **verified by sha256 on arrival**
(`fad5355…0cbd6`) in **three** of the named packages — `SARsmith_launch_candidate_v1.zip`,
`SARsmith_gateA_v1.zip`, `SARsmith_preflight_v1.zip`, all at `panel/SPLIT_ASSIGNMENT.json`, 136,928
bytes — **and the copy already recovered into the tree from `SARsmith_recovery_20261225.zip::E1/panel/`
is BYTE-IDENTICAL to it.** Found by listing nested entries, not by searching for a remembered name.

#### The 3x3 migration matrix, by publication ID

```
POSITIVE CONTROL   matched publication IDs: 4705 of 4705 historical / 4705 current
                   only-historical 0 · only-current 0     (identical for BOTH repo copies)

                     current:  train   validation   test        (rows = HISTORICAL)
   historical train            2839          247     443
   historical validation        170          111     189
   historical test              520          112      74
   publications that MOVED: 1681 of 4705 = 35.7%
```

**Only 74 of 706 historical TEST publications are still test. 520 of them are current TRAIN.**

#### The cause, identified rather than inferred

```
                        HISTORICAL        CURRENT
   seed                 20261222          20261222      IDENTICAL
   marginals            3529/470/706      3529/470/706  IDENTICAL
   forced_reservations  188 entries       {}  EMPTY     <- THE CAUSE
      175  "W4 calibration / adjudication evidence"
       13  "v9.3.1 external production-readiness cohort (FRESH_50)"
   ALL 188 were assigned TEST historically; 142 are TRAIN now, 17 validation, 29 still test
```

**Identical seed and identical proportions over different publications is a re-run of the splitter, not
a re-proportioning** — and the one input that changed is the reserve. **1,522 NON-reserved publications
also moved, so removing the reserve cascaded through the whole assignment stream** rather than editing
188 entries locally.

**This project's own record already documents the mechanism**: `build_reserve` raised on an assignment
with no `closures` and **the handler wrote `[]`**, with the note that *"an empty reserve is never an
all-clear"*. **The empty reserve then propagated into the split.** The record existed; nothing
connected it to the assignment. **No commit, no audit entry and no CLAUDE.md line records a deliberate
re-split**, so under the standing rule — *the historical assignment is presumptively canonical unless a
documented scientific correction explains its replacement* — **the historical assignment governs.**

#### Exposure audit — METADATA ONLY, no test example read or scored

```
population                      rows    pubs   histTEST pubs/rows   histVAL pubs/rows   of which RESERVED
expanded scoped v2 (9,271)      9271     882        132 / 1345           29 /  357      36 pubs /  458 rows
M5-H (23,561)                  23561    2016        314 / 3797           83 /  819      97 pubs / 1401 rows
uncapped v1 (9,659)             9659     913        136 / 1410           30 /  372      38 pubs /  501 rows
M4 frac010                       934     100         19 /  228            3 /   31       5 pubs /   65 rows
M4 frac025                      2327     224         37 /  444            8 /   74      11 pubs /  194 rows
M4 frac050                      4637     441         67 /  827           15 /  137      19 pubs /  310 rows
M4 frac100                      9271     882        132 / 1345           29 /  357      36 pubs /  458 rows
```

**Every new training population is contaminated**, and the contamination includes publications pinned
to TEST as **W4 adjudication evidence** — the chemist panel's own calibration set — and the **FRESH_50
external production-readiness cohort.**

#### Which assignment governed which run — and the COMPLETED runs are CLEAN

```
fit_only_v3.jsonl      3,647 rows · 408 pubs · matched 408 · hist TEST 0 · hist VAL 0 · reserved 0
monitor_only_v3.jsonl    240 rows ·  24 pubs · matched  24 · hist TEST 0 · hist VAL 0 · reserved 0
```

**The four completed production arms (M1, M2, M3-R, M3-M) consumed ZERO historical test and ZERO
historical validation publications. Their checkpoints are not contaminated and every result measured
on them stands.** With 75% of publications being historical-train, 408 of 408 clean cannot be chance,
**so the capped panel was built under the HISTORICAL assignment** — that is the measurement, not an
inference from dates.

**The 512-episode cap, which this project has repeatedly treated as a limitation, was PROTECTIVE**: it
held the production arms inside the historical train set. The contamination enters only with the
UNCAPPED expansion, which is the one change the expanded campaign exists to make. **This is the
monitor-disjointness finding again and worse: a verified-clean property that was a consequence of the
cap, not of the design.**

#### Publication-safe intersections, prepared immediately under the pre-authorization

```
population                        in     kept  dropped  %kept   sha256(16)
matched_core_train_v2_scoped    9271     7569     1702  81.6%   dad618c8784aa13a
m5h_train_v1                   23561    18945     4616  80.4%   9bf3751e5e9bc6a1
matched_core_train_v1           9659     7877     1782  81.6%   b063fbbe50b471f6
train_frac010/025/050/100        ...      675/1809/3673/7569     72.3-81.6%
```

**Rule: keep iff the publication is assigned TRAIN by the HISTORICAL assignment.** A publication
**ABSENT** from the assignment is a THIRD STATE and is **EXCLUDED, never defaulted into train**.

**Verified non-vacuously**: every safe set's publication namespace matches the assignment
(`matched == pubs`, e.g. 1,619 of 1,619) and **historical test/validation publications remaining = 0**.
A zero-test count over an unmatched join would have been meaningless.

**Both assignments are preserved and neither is replaced.** The historical artifact's hash is recorded
in the manifest so the basis of every safe set is checkable.

### Finding 96 — A reserved-publication COUNT is not a joinable fact: the audit shipped 36 and 458 with no IDs, so the quantity that mattered most was NOT EXAMINABLE

**Date**: 2026-12-27 · **Reported by train-owner against my artifact, correctly.**
`HISTORICAL_SPLIT_EXPOSURE_AUDIT.json` recorded `forced_reservation_pubs: 36` and
`forced_reservation_rows: 458` **as counts, with no publication ID list** — while listing
`hist_test_pub_ids` and `hist_val_pub_ids` in full. So **consumed reserved rows could not be computed
from it**, and train-owner reported that cell as `NOT EXAMINABLE` rather than inferring it from the
counts, which is the right refusal.

**That is the specific number that matters most on this whole finding**, because the reserved set IS
the W4 adjudication evidence — the calibration material for our own human evaluation. **I supplied the
counts for the cell and withheld the key that makes the cell answerable.**

**This is the absent-vs-measured distinction one level in: not a missing number, but a number present
without the identifier that makes it joinable.** A count answers "how many"; only the IDs answer
"which", and every downstream question here is a *which*. Same family as `quarantined_pair_uids` being
a dict keyed by engine — `len()` gave 2 against 23 actual uids — except there the count was wrong and
here the count is right and still not usable.

Fixed: every population now carries `forced_reservation_pub_ids`, `forced_reservation_rows_by_pub`
and `forced_reservation_reasons`, plus a standalone `data/baselines/FORCED_RESERVATION_IDS.json` with
all 188 IDs split by reason. **Each ID list is asserted against the recorded count and the recorded
row total**, so a list that silently disagreed with the figure it explains would refuse rather than
publish.

```
forced reservations 188, ALL historically TEST (verified, not assumed: the assignment gives 'test'
                                                for every one of the 188)
   175  W4 calibration / adjudication evidence
    13  v9.3.1 external production-readiness cohort (FRESH_50)

population                  reserved pubs   reserved rows   ID list reconciles
expanded scoped v2 (9,271)             36             458   yes
M5-H (23,561)                          97           1,401   yes
uncapped v1 (9,659)                    38             501   yes
M4 frac010/025/050/100          5/11/19/36    65/194/310/458 yes
```

#### Two owners found ONE defect from opposite directions, and neither route alone found the cause

train-owner reported the partition disagreement six hours earlier — ours 9,659/1,174/1,656 against the
reviewer's 9,398/1,124/1,967 — with **our two sources agreeing internally on every row**, and
correctly called that internally consistent rather than right. **Both of our sources agreed because
both descend from the re-run assignment.** The split comparison found the *cause*; the panel exposure
audit found the *consequence*; **the agreement of two independent sources was the thing that made the
defect invisible from their side**, which is this project's standing warning about confirmations that
share a defect, arriving from a new direction.

#### Consumed-row figures, measured on `example_ids` rather than on panel contents (train-owner)

```
run                   records   hist TEST   hist VAL   TEST pubs   not-hist-train
M3-R @72 SELECTED       1,152         188         33          97            19.2%
M3-R @216 STOP          2,308         362         72         132            18.8%
M3-M stopped (step 45)    672         113         24          69            20.4%
```

**M3-R's SELECTED checkpoint consumed 188 historical-test records across 97 publications**, and by its
stop it had reached all 132 historical-test publications in the panel. **Consumption is the right
instrument here and panel membership is not**: a panel can contain a publication the optimizer never
drew, and at step 45 M3-M had reached 69 of its 132.

train-owner used the `__HISTORICAL_SAFE` panel itself as the instrument — kept means historically
train, dropped means not — rather than rebuilding the assignment, and it cross-checks against
`hist_test_pub_ids` exactly. **Two artifacts, one join, independent construction.**

### Finding 97 — EXPLORATORY structure-defined series surrogate: it does NOT collapse, and it separates arms that exact recovery ties

**Date**: 2026-12-27 · `series_structural_surrogate.py`, frozen 100, K=1/5/10/20. **This is NOT
verified series recovery and level S remains UNOBTAINABLE** — no series field exists in any panel-side
table, and `pair_basis == 'stated_series'` is a BASIS FLAG without a series IDENTITY.

```
S_struct(query) = references in the SAME PUBLICATION sharing a Bemis-Murcko scaffold with at least
                  one of that query's own direct references
```

A structural widening of D, not a bibliographic one. Scaffold policy in the header: Bemis-Murcko via
`MolToSmiles`, **stereo PRESERVED**; ring-free yields the EMPTY STRING, kept distinct from `None`.

#### The controls, which are the reason the numbers mean anything

```
publication join        66 of 66 panel publications matched   (zero would REFUSE: every S_struct
                        would be empty, indistinguishable from a surrogate that adds nothing)
containment             D subset S_struct subset P ASSERTED per query, and D <= S <= P asserted on
                        every recovery count -- not assumed
group size median/max   D 2/54      S_struct 8/55      P 32/76
COLLAPSE CHECK          S_struct == P on 5 of 100 queries
ring-free 0 · unparseable 0, counted separately and never merged
```

**The collapse check is the one that had to pass**: a surrogate that drifts into P is same-paper
recovery wearing a new name and says nothing new. **Median 8 against D's 2 and P's 32 puts it
genuinely between them** on 95 of 100 queries.

#### Result, K=10, counts over 100 queries

```
arm              D exact   S_struct   P paper
mol2mol            10/100     20/100    31/100
M0-Y frozen         3/100     16/100    23/100
M3                  3/100     12/100    21/100
M1                  1/100     10/100    17/100
rules_frequent      2/100      6/100     7/100
```

**S_struct separates arms that D ties.** At K=10 exact recovery puts M0-Y and M3 level at 3 and ranks
`rules_frequent` (2) above M1 (1); the surrogate orders them 16 > 12 > 10 > 6. **Three recoveries is
too few to rank arms, and D at this n cannot — the widening buys resolution that the exact column does
not have at 100 queries.**

**And the frozen arm is SECOND again**, consistent with its second place on same-paper recovery
(61/381). That is now the sixth measurement placing the untrained backbone above both trained arms —
**and per Finding 94 it is specifically M0-Y, the frozen arm under the M1 prompt, not "the frozen
model".**

#### What this metric cannot do, stated in its own output rather than as a caveat

**No agreement figure against an author-stated series is offered in either direction**, because the
identity that would check it is exactly what the panel lacks. The surrogate can **over-group** (two
distinct series on one scaffold merge) and **under-group** (an author-stated series whose members
change scaffold splits apart), and **neither error is estimable here.** It is reported as a structural
widening of D and must never be printed in the S column.

### Finding 98 — The preflight is a MECHANISM in the builder, and a stub that cannot vary its token count cannot test the thing the metric turns on

**Date**: 2026-12-27 · Two CPU deliverables, neither touching a GPU.

#### 1. The historical-assignment preflight — `src/sarsmith_eval/splits/historical_assignment.py`

**It is in the builder rather than in a checklist for the reason today demonstrated twice: a clean
property that is a SIDE EFFECT has no mechanism keeping it clean.** The monitor's disjointness and
`fit_only_v3`'s 408-of-408 were both consequences of the 512-episode cap, and both stopped holding the
moment it was lifted.

```
load_historical()  verifies the artifact BY HASH, not by path -- a file at the expected path is not
                   the right file, and the current in-tree assignment differs from the historical one
                   in 35.7% of publications while carrying the SAME seed and the SAME marginals, so
                   the two are INDISTINGUISHABLE BY SHAPE
audit()            'absent' is a THIRD STATE, never defaulted into train
                   POSITIVE CONTROL: 0 namespace matches REFUSES rather than reporting zero exposure
                   every bucket ships its ID LIST, because a count is not a joinable fact
assert_clean()     raises, naming test / validation / absent counts and the reserved reasons
```

**Verified against the real populations, and it reproduces the standalone audit exactly** — expanded
scoped v2: `clean=False`, 132 test / 29 validation publications, 1,345 / 357 rows, 36 reserved;
`__HISTORICAL_SAFE`: `clean=True`, 721 train publications, 7,569 rows, 0 reserved. **An independent
reimplementation agreeing with the first audit on every figure is a genuine cross-check**, not the
same measurement restated — the two share no code.

Six guards, **each with its non-vacuity pair**, `PYTHONPATH=src python -m pytest
tests/sarsmith_eval/test_historical_assignment_preflight.py -q` -> **6 passed, 0 skipped, 0 failed**.
The hash test asserts the refusal AND that the same file loads with the check waived, so the refusal
is demonstrably about the HASH and not about an unreadable file.

#### 2. The likelihood harness — CPU-side, prepared not run

Both design constraints are recorded **in the artifact** rather than in comments:

```
ELIGIBLE CHECKPOINTS   the four COMPLETED arms only; a tag matching expanded_ / _v2_scoped /
                       uncapped is REFUSED, because those runs consumed publications the historical
                       assignment reserved for test
FROZEN REFERENCE       DERIVED from the shared prompt, never chosen:
                         M1, M3-M -> M0-Y   (M1 task prompt, 192)
                         M2       -> M0-HSY (M2 reasoning contract, 384)
                         M3-R     -> M0-HSY (256)
                       M0-Y and M0-HSY are the SAME WEIGHTS under different prompts, validity 0.9615
                       against 0.0561 on a shared 66 queries, and are NOT interchangeable
```

Three directions proven: a contaminated tag refuses naming the matched marker; `--backend peft`
refuses naming why it needs a GPU; the stub path runs (the accept case, without which a harness that
refused everything would pass its own test).

**The gap that mattered, found by reading the stub's own output rather than its code.** The first
stub counted tokens with `len(completion.split())`, and a SMILES has no spaces — **so every product
was exactly ONE token and `product tokens median 1 (min 1, max 1)`.** That leaves the span handling
and the per-sequence-versus-per-token distinction **completely unexercised, in a harness whose entire
point is that a per-sequence sum is confounded with product LENGTH.** A stub that cannot vary the
token count cannot test the thing the metric turns on.

Fixed by attaching the **real tokenizer — tokenizer only, no weights, no GPU**, the same move that
made the prompt reconstruction checkable. Token counts are now genuine (**median 38, min 21, max
133**), and the confound is then **demonstrated rather than asserted**:

```
a CONSTANT per-token difference of +0.25
   per-token  median +0.2500      <- the figure to read
   per-sequence median +9.5000    <- same effect, 21 to 133 tokens: a 6x range from LENGTH alone
```

**An absent tokenizer is reported in the header and recorded as `token_counts_are_real: false`**,
never silently skipped — a fallback that quietly disables the length handling is the same shape as a
fixture default that makes a guard skip everywhere.

**Every stub artifact carries `IS_STUB: true` and a disclaimer stating that no number in it is a
result about any model.** A stand-in backend may never produce a reported result.

### Finding 99 — CONSUMED reserved publications, NAMED and split by reason: 36 were in the panel, 23 were drawn

**Date**: 2026-12-27 · train-owner's one-pass computation on the IDs from Finding 96, `1683bb0ac163`,
with the two reservation reasons kept separate because they are two different exposures.

```
run                  W4 adjudication            FRESH_50
M3-R @72 SELECTED    23 pubs /  39 records      4 pubs /  6 records
M3-R @216 STOP       31 pubs /  83 records      5 pubs / 14 records
M3-M stopped @45     17 pubs /  28 records      3 pubs /  5 records
```

**The checkpoint that would have been promoted — M3-R step 72 — consumed these 23 of the 175 W4
adjudication publications:**

```
doc_103769 doc_103970 doc_112719 doc_113658 doc_114119 doc_116452 doc_12041  doc_121054
doc_126781 doc_126786 doc_126961 doc_12926  doc_129296 doc_12957  doc_13977  doc_15540
doc_17521  doc_36138  doc_54803  doc_7318   doc_74131  doc_91522  doc_97579
```

and 4 of the 13 FRESH_50: `doc_104323 doc_12021 doc_53989 doc_93181`.

**36 reserved publications are IN the panel and 23 were CONSUMED by the selected checkpoint; M3-M at
step 45 had reached 17 of 36 rather than all.** Panel membership is a property of the FILE and
consumption is a property of the RUN, and only the second is a fact about a model. **This is the
distinction that justified computing it at all** rather than reporting the panel's 36 as the exposure.

**Bounding it from the other side, which keeps the finding from being over-read: of the 175 W4
publications, 144 were never in this panel at all.** The exposure is 23 of 175 at the selected step
and 31 by the stop — serious, and not the whole calibration set.

#### What the count-without-IDs defect actually was

train-owner's reading is sharper than mine and is the one to keep. **The count was CORRECT and
carried the right control** — each ID list is asserted against the count it explains, so a silently
disagreeing list refuses. **The failure was that a right number can be unusable: a reader cannot tell
a count that answers their question from one that cannot, by looking at it.** That is strictly
different from `quarantined_pair_uids`, where the count was WRONG (2 keys against 23 uids): **there
the number was false, here it was true and not joinable.**

**The step most tempting to skip was verifying per-ID that all 188 are `test` in the assignment rather
than trusting the `forced_reservations` label** — and that is what makes the reason-split trustworthy
rather than nominal, since the whole finding rests on those two reasons being real categories.

#### Relaunch provenance, verified by the receiving owner rather than inherited

**train-owner verified `dad618c8784aa13a…` on A themselves rather than inheriting my check of my own
upload**, which is the right instrument: a transfer tool reports on its invocation, and an uploader
confirming their own upload is one party to the transfer.

```
M3-M relaunched on matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl · 7,569 rows
budget RE-DERIVED by the preflight: 600 steps · 120/epoch · 1,909 prompt groups · eval_at [60..600]
   not the 720 carried across, and not my ~590 estimate either
frozen step-0 monitor 0.5818 against the recorded production M3-M value 0.581791
peak VRAM 30.83 GiB   (the 39,410 MiB figure was nvidia-smi memory.used -- the allocator's RESERVED
                       pool, not live tensors)
```

**The frozen monitor reproducing to four decimals is a provenance check the safe panel passes**: the
backbone and monitor are the same objects the production arms were measured against, established by
measurement rather than by assertion. **And my own ~590-step estimate was wrong** — the preflight
derived 600 from the panel's own prompt-group count, which is why the standing instruction was to
re-derive rather than carry a figure across.

### Finding 100 — The governing reference is committed, which is what makes the build gate testable in the ACCEPT direction

**Date**: 2026-12-27 · `data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json`, sha256
`fad535588f312a56…`, 136,928 bytes, with `PROVENANCE.md` recording the three archive paths beside the
bytes rather than in a message.

**The gate it unblocks was one-directional.** train-owner wired the preflight into
`build_m5h_panel.py` before the write and it refuses correctly — exit 8, nothing written — **but it
could be proven only where it REFUSES, because `load_historical()` verifies by hash and a synthetic
fixture is therefore refused BY CONSTRUCTION.** That is indistinguishable from a gate that refuses
everything, which is the defect this campaign has been flagging all day.

**The worse failure mode it removes: a guard whose reference lives only where somebody ran a copy by
hand refuses or skips on every fresh clone.** This repository already carries five resume tests that
skip by default for exactly that reason, one guarding a partial adapter restore — *a test that skips
everywhere is a test nobody has*, and **a build gate that refuses everywhere is a gate nobody can use.
It will be bypassed rather than fixed the first time it blocks someone under time pressure.**

**The hash verification is what makes committing the file safe: a wrong copy cannot pass.** Verified
after the commit, not before.

Three accept-direction tests now exist that could not have existed before, taking the file from
6 passed to **9 passed, 0 skipped, 0 failed** (`PYTHONPATH=src python -m pytest
tests/sarsmith_eval/test_historical_assignment_preflight.py -q`):

```
the committed artifact PASSES the real hash check    4,705 pubs · 3529/470/706 · seed 20261222
all 188 reservations are TEST, verified PER ID       175 W4 + 13 FRESH_50, label matched to the
                                                     assignment for every one
the IN-TREE assignment is REFUSED by the same loader  and then, with the check waived, is shown to
                                                      carry IDENTICAL marginals while 1,681 of 4,705
                                                      publications differ
```

**That third test is the one that makes the accept case mean something.** It asserts the two files are
**indistinguishable by shape** — same seed, same marginals, same size — so **nothing a path-based check
could observe would reveal it opening the wrong one.** The hash is not a convenience; it is the only
discriminator.

**Both assignments stay preserved.** The in-tree artifact (`ef43021ff9f0ba9c…`) is untouched where it
is; this ADDS the historical one. Under the standing rule the historical assignment is presumptively
canonical: nothing records a deliberate re-split, and the cause is a `build_reserve` failure whose
handler wrote `[]`.

### Finding 101 — A STALLED transfer caught by the documented instrument, with `sha256('')` as the tell, and byte-identity that confirms a FILTER rather than a population

**Date**: 2026-12-27 · Three items, two of them corrections to things I said.

#### The stalled transfer, separated from a slow one by measurement

train-owner, verifying each M4 subset as it landed rather than waiting on my confirmation, read:

```
train_frac010   58f9b55c9f611818   675 rows   MATCHES
train_frac025   e3b0c44298fc1c14     0 rows   <- sha256('') at 16 chars: the EMPTY-FILE SENTINEL
```

**`e3b0c44298fc1c14` is the same sentinel this project documents from the manifest's `strategy_hash`,
here appearing in a FILE MID-TRANSFER rather than in a column** — and **a presence check would have
counted it as landed.** Worth recognising by sight now in two unrelated contexts.

**It was a genuine stall, not slowness, and only the documented instrument separates them**: take the
SIZE TWICE with real time between the readings.

```
reading 1   0 bytes at 18:51:48Z
reading 2   0 bytes at 18:52:33Z     45 s apart, scp process ALIVE throughout (PID 60199)
```

Two earlier panels of 6 MB and 13 MB had gone through in about a minute each; this 1.5 MB file moved
**zero bytes in ~27 minutes while its process stayed healthy.** A single reading, however careful,
cannot tell a wedged tunnel from a slow one.

**Handling, in order**: stop the stuck task rather than launching a second copy alongside it; **rename
the 0-byte file to `*.EMPTY_STALLED_TRANSFER_DO_NOT_USE` rather than deleting it**, so a presence check
cannot count it and the sentinel stays visible; retry each remaining file under an `alarm` so a stall
cannot hang again. All four then verified **on A**:

```
frac010  675 rows 58f9b55c9f611818 · frac025 1809 rows 716c902108bdbaf3
frac050 3673 rows f5b277f2aef261bb · frac100 7569 rows 075966a83809ded6
files 4 · DISTINCT HASHES 4   (catches the identically-named collapse recurring)
```

#### Byte-identity that confirms a FILTER, not a population — train-owner's correction, and it is right

train-owner's `--historical-safe-only` produces a panel byte-identical to mine (`9bf3751e…`, 18,945
rows) **and they declined to call it two independent routes.** Correct: **I filtered THEIR builder's
output by the publication rule, and their safe-only mode applies that rule to the same dataframe — two
implementations of one restriction over ONE SOURCE.** It confirms the filter and says nothing about the
population. **A shared source is a shared defect waiting to happen**, and three confirmations once
agreed in this project for exactly that reason.

**What IS a real cross-check is the one they identified instead: the gate, reached through the builder,
reproduces my standalone audit exactly** — 314 test publications, 83 validation, 97 forced-reserved on
M5-H, exit 9, panel not rewritten. **Different code path, same figures.**

#### Two of my own statements corrected

- **`frac100` stays its own file.** Row-identical to the main safe panel and hash-different is a state
  worth keeping on the record rather than collapsing; pointing it at the other file would delete the
  example. **And train-owner verified the equivalence by comparing rows via `pair_uid`, not bytes: a
  file hash answers "same bytes" and only a row comparison answers "same population"**, which is what
  a population question asks.
- **The ~590-step estimate was quoted by both of us** and the preflight's 600 corrected us both —
  **the argument for deriving rather than estimating, landing on its two authors at once.**

**The general form worth keeping, from their reading: one party to a transfer cannot verify it.** That
is why the per-host checks are not duplication, and why an uploader confirming their own upload
establishes less than it appears to.

### Finding 102 — A representative reasoning monitor: 6.15x duplication to 1.00x, and the new one is held out BY PARTITION where the old one never was

**Date**: 2026-12-27 · `build_reasoning_monitor.py`. **The existing 240-row monitor is UNTOUCHED and
byte-unchanged** — a new monitor is a NEW INSTRUMENT, historical M3-R figures stay comparable to
themselves, and the two are reported side by side with their own denominators.

#### The defect, reproduced with the right field names on the second attempt

```
arm                          distinct combos / 240   duplication
M1 / M2 / M3-M  (p,o)->prod         240 / 240            1.00x
M3-R            (p,o)->H,S           39 / 240            6.15x
M5-H            (p,o)->H             39 / 240            6.15x
26 distinct hypotheses · max repeats 48 · one publication is 48 of 240 rows (20.0%)
```

**STRUCTURAL rather than a build defect**: those arms' targets are reasoning only, and the panel
carries ~4.3 products per prompt, so **the PRODUCT is what makes the other arms' rows distinct.**

**My first reproduction used `hypothesis_text` and `product_smiles`, which this schema does not have,
and returned 39/240 for ALL THREE arms** — every field resolved to `None` uniformly, so the
duplication looked identical everywhere. **I nearly confirmed a colleague's figure with a broken
instrument, and the agreement is what would have made it convincing.** The schema is `hypothesis` and
`product`; with the right keys the product arms are 240/240 and the figures reproduce exactly.

#### The built monitor, with the acceptance test AS the test

```
                          existing          new        
rows                        240             240
DISTINCT COMBINATIONS        39             240        <- the unit, never the row
duplication                6.15x           1.00x
distinct hypotheses          26             157
max hypothesis repeats       48               5
publications                 24             100
rows per publication    min 1 med 4 max 48   min 1 med 2 max 5
largest publication    48 of 240 = 20.0%    5 of 240 = 2.1%
preflight                                   {'validation': 100}
sha256                                      11a92b9a039f9b76
```

**The distinct-combination count is the acceptance test and the builder REFUSES above 1.00x**, rather
than reporting duplication as a diagnostic afterwards. It also refuses if the selection reaches any
partition but historical validation, and refuses to overwrite an existing monitor at all.

#### What changes IN KIND, not only in diversity

**The existing monitor's 24 publications are ALL historical TRAIN — 0 test, 0 validation, verified.
It was a held-out SELECTION, not a held-out PARTITION.** Drawing from historical VALIDATION makes the
new monitor held out **by partition**, which is a different and stronger property. **It must be stated
rather than quietly inherited by figures measured on the old one**, since every published M3-R monitor
value was measured against a train-partition instrument.

#### Owed, and explicitly not done here

**The frozen step-0 diagnostic must be recomputed on this monitor, or the provenance check that has
validated three relaunched arms stops working.** That needs a GPU forward pass; it is recorded in the
report as `owed` rather than left to be discovered. **Until it exists, this monitor has no frozen
reference and no value measured on it can be checked against the production arms' backbone.**

### Finding 103 — The worst-deteriorating papers carry DUPLICATED reasoning, conflicts are rare, and GPT supervision is half the length and 1.55x more generic

**Date**: 2026-12-27 · `overfitting_error_analysis.py`. **Two defects in my own instrument were caught
by reading its output and both would have inverted a conclusion.**

#### 1. Duplicate supervision ACTUALLY PRESENTED to the optimizer

From logged `example_ids` joined on `pair_uid` (the THIRD field, never `rowN`):

```
run                       draws  distinct  mean rep  max rep
s2_M3-R_grouped_s28         896       263     3.41x        4
s2_M3-M_grouped_s28         896       510     1.76x        4
s2_M3-R_row_uniform_s28     896       896     1.00x        1
s2_M3-M_row_uniform_s28     896       896     1.00x        1
```

**Grouped sampling presents M3-R rows 3.41x and M3-M rows 1.76x; row-uniform presents each once.** The
reasoning arm takes nearly twice the repetition of the generator arm **under the same sampler**,
because its target carries no product to distinguish rows.

**`unresolved` is a PANEL-SCOPE figure, not a join defect** — every run is joined against `fit_only_v3`,
so a run trained on a different panel resolves poorly by construction (the `expanded_*` runs use the
9,271-row panel, the `r0*_overfit_*` probes 12-16 rows). **My first version printed "unresolved > 0
would mean the join is wrong", which would have read 2,428 unresolved as a broken instrument rather
than as the wrong reference panel.**

#### 2. Deterioration SELECTED -> STOP, with the sign corrected

```
arm   selected -> stop                                papers deteriorating
M1    snapshot_best_027 (0.23698) -> ck_081 (0.24953)        14 of 24
M2    snapshot_best_054 (1.31396) -> ck_108 (1.37236)        22 of 24
M3-M  snapshot_best_054 (0.22000) -> ck_108 (0.22641)        16 of 24
M3-R  snapshot_best_054 (1.61404) -> ck_108 (1.69015)        18 of 24
```

**My first version compared `step_0_frozen` -> final, where every delta is NEGATIVE because training
works, and printed the BEST-IMPROVING papers under a "worst deterioration" heading.** The frozen
reference is the untrained backbone, so a frozen-to-final delta is dominated by training happening at
all and **its sign is the opposite of deterioration.** The sign convention is now recorded in the
artifact: positive = loss increased = deterioration.

**NOT DERIVABLE, checked rather than assumed: the 30 worst deteriorating EXAMPLES.** The re-score
carries `paper_values` with 24 entries and no per-example values — the only row-level keys are
`rows_scored` and `rows_excluded`, which are counts. **24 papers is the finest granularity that
exists**, and per-example losses need a re-score at example granularity, which needs a GPU.

#### 2b. The worst papers are dominated by DUPLICATED reasoning — read individually

```
doc_129370   4 monitor rows · ALL FOUR carry the SAME hypothesis   DUPLICATE(x4), DUPLICATE(input x4)
doc_129426   3 monitor rows · ALL THREE carry the SAME hypothesis  DUPLICATE(x3), DUPLICATE(input x3)
doc_91182    1 row · GENERIC (states a goal, names no operation)
doc_71993 · doc_10521 · doc_120979   1 row each · none of the three
```

**The two worst-deteriorating papers with more than one monitor row carry identical reasoning on every
row** — which is the duplication mechanism visible at the level of the individual example rather than
inferred from a rate. **The per-example LOSS is unavailable; the per-example CLASSIFICATION is
derivable**, and each is tagged as duplicate, generic or conflicting because **those imply different
remedies: deduplication, supervision quality, adjudication.**

#### 3. GPT- vs Claude-extracted supervision

```
engine   rows   pubs   hypothesis words (median)   GENERIC (goal, no operation)
claude   2639    295              32                330 = 12.5%
gpt      1008    113              17                196 = 19.4%
```

**GPT hypotheses are HALF the length and 1.55x more often generic**, while Claude supplies 2.6x the
volume. The monitor inherits the same skew (174 claude / 66 gpt). **Lexical markers: vocabulary, not
semantics.**

#### 4. Conflicting labels — and the reasoning tasks are the CLEAN ones

```
task                        inputs   >1 target        rows affected     max targets
M1 / M3-M  (p,o)->product      849   415 (48.9%)      3210 (88.0%)              64
M3-R       (p,o)->H,S          849    12 ( 1.4%)        61 ( 1.7%)               2
M5-H       (p,o)->H            849    11 ( 1.3%)        40 ( 1.1%)               2
```

**This is the load-bearing contrast for the premature-convergence question.** The product task's 48.9%
is the known ~4.3-products-per-prompt structure and is not a defect — several published products from
one parent are legitimate. **But for the reasoning tasks conflicts are RARE (1.3-1.4%) while
duplication is HIGH (3.41x presented).** So the reasoning arms' problem is **repetition of the SAME
text, not contradiction between different texts** — and those have different remedies: a repetition
cap addresses the first and adjudication would address the second, which is largely absent here.

### Finding 104 — My own monitor shipped 141 of 240 rows with a NULL TARGET, and the distinct-combination test passed anyway

**Date**: 2026-12-27 · **A defect in the instrument I built as the fix, found by checking a colleague's
figure against my own artifact instead of inheriting it.**

team-lead reported the new monitor as **157 distinct hypotheses and 61 distinct strategies**. I measured
**62**. Chasing the one-off difference:

```
strategy value counts, reasoning_monitor_v1
   141 rows   None          <- 58.75% of the monitor
     5 rows   "Replace the lead's original core heterocyclic ring with larger fused h..."
     5 rows   "Scan the whole sequence, placing the two anchoring residues at each ca..."
   distinct strategies EXCLUDING the sentinel: 61   <- team-lead's figure was right; mine counted None
```

**141 of 240 rows have `strategy = None`. For M3-R, whose target is (hypothesis, strategy), that is
58.75% of the monitor supervised toward a NULL TARGET** — the absence-rendering-as-a-value defect,
**in the TARGET rather than in the prompt**, where `OBJECTIVE: None` was the same shape in the input.

**And my acceptance test passed anyway: 240 distinct (parent, objective, hypothesis, strategy)
combinations, 1.00x duplication.** It passed BECAUSE the hypothesis varies — the tuple is distinct even
when one of its members is uniformly null. **My builder checked that the fields were PRESENT AS KEYS
and never that they held a VALUE**, which is the distinction this project already has a rule for and I
re-broke in the builder written to enforce rigour.

**A distinct-combination count cannot detect a uniformly-null member. The check had to be per field.**
Non-emptiness is now an ACCEPTANCE TEST — printed per field and refusing on any non-zero count — rather
than a filter whose effect goes unreported.

#### The rebuild, and the trade-off it exposes is real rather than a cost

```
                    rows   pubs   distinct hypotheses   hypothesis non-empty   strategy non-empty
v1  (shipped)        240    100           157                   240                    99
v2  (non-empty)      117     46            60                   117                   117
```

**Requiring a non-empty strategy costs more than half the panel**, because most eligible validation rows
carry a hypothesis and no strategy.

**So the honest resolution is per TASK, not one compromise monitor** — the two arms have different
target field sets and therefore different eligibility:

```
M5-H   target (hypothesis)             v1 is VALID: 0 empty hypotheses in 240 rows, 100 publications
M3-R   target (hypothesis, strategy)   v1 is INVALID: 141 of 240 rows have a null target
                                       v2 is VALID at 117 rows / 46 publications
```

**v1 is not withdrawn and v2 does not replace it**: v1 remains the larger, better-powered instrument
for the hypothesis-only task and is unusable for the pair task. **Both ship with their eligibility
stated per task, because a single monitor that satisfied both would be the smaller one imposed on the
arm that does not need it.**

**The original 240-row monitor remains untouched throughout** — `d3c1750940e8385c`, matching the value
already on the record.

### Finding 105 — Aggregate stopping DOES cut off a still-improving component, and it is FORMATTING in both cases, never content

**Date**: 2026-12-27 · `aggregate_stop_vs_component.py`, **no GPU** — reads the per-field values
already recorded in the monitor re-score. Criterion fixed before the numbers were read: a component is
cut off if its OWN minimum sits at a LATER checkpoint than the aggregate's by more than the stop rule's
own 0.5% relative threshold.

```
arm   aggregate min at   field        own min at     value at agg min   verdict
M1    best_step_000027   _structure   best_027         0.01704          not cut off
                         product      best_027         0.45693          not cut off
M2    best_step_000054   _structure   ck_000108        0.04524 -> 0.03382   CUT OFF by 25.24%
                         hypothesis   ck_000040        2.54018          not cut off (EARLIER)
                         product      best_054         0.43006          not cut off
                         strategy     best_054         2.24035          not cut off
M3-M  best_step_000054   _structure   best_054         0.01449          not cut off
                         product      best_054         0.42550          not cut off
M3-R  best_step_000054   _structure   ck_000108        0.02843 -> 0.02435   CUT OFF by 14.35%
                         hypothesis   ck_000040        2.55442          not cut off (EARLIER)
                         strategy     best_054         2.25926          not cut off

COMPONENTS CUT OFF: 2 of 12 examined -- M2/_structure and M3-R/_structure
```

**The answer is YES and it is the OPPOSITE of the feared defect.** The concern was that a product field
still falling could be cut off by a saturated formatting field. **Measured, it runs the other way:
formatting is the only field still improving when the aggregate stops, by 25.24% and 14.35%, while
every CONTENT field — product, hypothesis, strategy — has its own minimum at or before the aggregate's.**

**So the aggregate stop is not costing us chemistry.** What it truncates is continued improvement in
tag formatting, which is not a capability worth extending training for — and the project's own earlier
finding that formatting is 95.1% of the validation loss reduction is the same observation from the
other side.

**A second pattern, not asked for and sharper than the one that was: `hypothesis` reaches its own
minimum at step 40 in BOTH M2 and M3-R — EARLIER than the aggregate's step 54.** So the aggregate does
not cut hypothesis off; it selects a checkpoint at which hypothesis has already begun to deteriorate.
**That is the reviewer's memorization mechanism visible in the selection itself**, and it bears on
checkpoint choice rather than on run length.

**Stated limit, which bounds the whole finding: the evaluation points are sparse — 27, 40, 54, 80, 108
— so a component improving BETWEEN them is invisible here.** This is a statement about the checkpoints
that EXIST, not about every step.

#### Resolved without a GPU: a null strategy is neither skipped nor scored — it REFUSES

team-lead asked whether `monitor_value()` skips a null strategy span or scores an empty target, since
if nulls were skipped the 240-row v1 monitor would give more power on both fields. **Neither. Tested
on the real tokenizer and the real records:**

```
render_completion(record with strategy=None, 'M3-R')
  -> FieldMissing: "M3-R supervises strategy and the record has none;
                    an absent field is not an empty target"
```

**So an M3-R re-score against v1 would CRASH rather than silently mis-score**, and the v2 instruction
was right. The mechanism already encodes the exact distinction this project has a rule for, in the
error message. **Checked by rendering rather than by reading the stop rule**, and
`collate.py:152` independently refuses a zero-width span with `field %r matched no tokens`, so there
are two layers and neither one silently accepts an empty target.

### Finding 106 — The counterfactual table beside the hypothesis result, and a gap I reported as unavailable that one `find` closed

**Date**: 2026-12-27 · Two artifacts, and one correction to my own reporting.

#### The counterfactual table, RECOMPUTED rather than quoted

```
arm    ACTUAL (aggregate)   equal-field   content-only   product-only   hypothesis-only
M1     best_027             best_027      best_027       best_027       n/a
M2     best_054             best_054      best_054       best_054       ck_040
M3-M   best_054             best_054      best_054       best_054       n/a
M3-R   best_054             best_054      best_054       n/a            ck_040

criteria that CHANGE the selected checkpoint: 2 -- hypothesis-only, in BOTH arms that have the field
```

**This reproduces the recorded counterfactual result for M3-R and extends it to M2**, so it is a
pattern across both arms carrying a hypothesis field rather than one arm's quirk. **It is printed
BESIDE the hypothesis finding deliberately: three plausible criteria change nothing and one changes
something, and a reader given only the changing column would take "selection is wrong" from it.**

**The actionable form: the aggregate selects a checkpoint at which the hypothesis field has already
begun deteriorating, in both arms where it could be checked. That is about checkpoint CHOICE, not run
LENGTH** — and hypothesis-only is the ONLY criterion among those examined that would have changed
anything.

#### Unique supervision consumed AT THE SELECTED CHECKPOINT

```
arm   step  records  prompts  papers  distinct hyp  distinct strat  distinct products
m1      27      432      432     272           289             289                419
m2      54      849      849     408           462             462                805
m3r     54      849      849     408           462             462                803
m3m     54      861      849     408           463             464                817
```

**The records / prompts / papers / products columns reproduce the project's recorded exposure figures
exactly**, which makes this a cross-check on the join rather than a new assertion. The distinct
hypothesis and strategy columns are new.

~~**The figure that bears on premature convergence: M3-R's selected checkpoint has seen 462 distinct
hypotheses of the 1,239 in the panel — 37%.**~~ **CORRECTED in Finding 109: the denominator is from a
DIFFERENT population. M3-R trained on `fit_only_v3`, which holds 463 distinct hypotheses, so the figure
is 462 of 463 = 99.8%. 1,239 is the canonical train split over 9,659 rows.** Its target is reasoning only, so that is the whole of
what it was trained on, and it is selected at the point where its hypothesis field has already turned.

#### The correction: I reported a gap that one `find` closed

I told team-lead that "unique supervision at the minimum" was **unavailable for any arm whose training
log lives only on a GPU host**, and they offered to `scp` them. **The production logs were already in
the repository** at `review_packages/training_review_v5.1/runs/{m1,m2,m3r,m3m}/train_log.jsonl`. I
checked `data/covf_v93_runs/` — where the other runs live — found them absent, and declared the gap.

**Fifth instance in this campaign of pricing the absence of something we had**, after the ChEMBL
SQLite, the per-paper re-score, the train-only vocabulary and the Mode B generator. **The standing rule
is "list the directory before you price the build", and it needs one more clause: the review packages
are a directory too.** A deliverable assembled for someone else is exactly where a canonical artifact
gets a second home, and it is not the place anyone looks for an input.

**Nobody spent anything on it** — team-lead offered the transfer and I found the files before taking
it — but a gap reported as structural when it is a search failure is the same defect as a zero
reported as a property when it is a denominator.

### Finding 107 — The generalization gap QUADRUPLES on reasoning and barely moves on product: overfitting is field-specific

**Date**: 2026-12-27 · `component_table.py`. **Primary readouts are held-out content loss and the
generalization gap; `||dW||` is demoted to descriptive and appears nowhere here**, because a
weight-norm change says how far the adapter moved and not whether what it learned generalises.

Gap = validation MINUS train on the SAME field at matched steps. **Never across fields**, which have
different scales and different denominators.

```
M3-R  hypothesis  s27 +0.57  s40 +0.31  s54 +0.94  s80 +1.68  s108 +2.37      <- 4.2x
                  train 1.992 -> 0.336          validation 2.562 -> 2.707
      strategy    s27 +0.46  s40 +0.50  s54 +1.00  s80 +1.60  s108 +1.96      <- 4.3x
                  train 1.837 -> 0.377          validation 2.295 -> 2.339
M2    hypothesis  s27 +0.54  s40 +0.27  s54 +0.86  s80 +1.61  s108 +2.29      <- 4.2x
      strategy    s27 +0.40  s40 +0.44  s54 +0.93  s80 +1.48  s108 +1.88
      product     s27 +0.19  s40 +0.05  s54 +0.15  s80 +0.24  s108 +0.30      <- 1.6x
                  train 0.240 -> 0.127          validation 0.432 -> 0.430  FLAT
M1    product     s27 +0.20  s40 +0.07            s80 +0.27  s81 +0.27
                  train 0.260 -> 0.209          validation 0.457 -> 0.474
M3-M  product     s27 -0.07  s40 +0.10  s54 +0.15  s80 +0.24  s108 +0.15
                  train 0.506 -> 0.284          validation 0.436 -> 0.437  FLAT
```

**OVERFITTING IS FIELD-SPECIFIC AND IT IS THE REASONING FIELDS. The reasoning gaps quadruple while the
product gaps move 1.6x or less** — and the mechanism is visible in the two series rather than inferred
from one: **train reasoning loss collapses by 1.5-1.9 nats while held-out reasoning loss is FLAT to
RISING.** This is the reviewer's memorization mechanism measured per component.

**And the product column says something different rather than something reassuring: held-out product
loss is flat at 0.43 from the FIRST trained checkpoint to the last, in all three arms that have it.**
It is not overfitting; **it is not improving on held-out data either.** A field can fail to generalise
without overfitting, and the gap column alone cannot tell those apart — the validation series beside it
can.

**A train curve alone cannot distinguish overfitting from saturation**, which is the whole reason this
table carries both series. Saturation would hold the gap flat while train flattened; here train keeps
falling and the gap opens.

#### Component table, with the denominator that the aggregate hides

```
arm    field        frozen     best    best step    final    monitor rows / prompts
M3-R   hypothesis  3.21182  2.54161   ck_000040   2.70678        240 rows / 39 prompts
       strategy    3.05952  2.25926   best_054    2.33933
       _structure  0.18598  0.02435   ck_000108   0.02435
M3-M   product     0.51520  0.42550   best_054    0.43734        240 rows / 39 prompts
M1     product     0.56311  0.45693   best_027    0.47431        240 rows / 39 prompts
```

**`dedupe_plans` collapses the monitor from 240 ROWS to 39 PROMPTS, and that is invisible in the
aggregate** — so every M3-R per-field validation figure above is an average over **39 prompts, not
240 rows**. Printed per evaluation, as required.

#### The monitors are NOT nested — my "matched by construction" assumption was wrong

```
v1 240 rows · v2 117 rows
v2 subset of v1?  FALSE   shared 95 · only-in-v2 22 · only-in-v1 145
all 95 shared rows sit inside v1's 99 strategy-non-empty rows (so 4 of those 99 are not in v2)
```

**v2 was built independently from the source pool, not filtered from v1.** The matched M3-R-vs-M5-H
hypothesis comparison therefore runs on the **95-row intersection**
(`reasoning_monitor_INTERSECTION_v1v2.jsonl`, sha `75d6af6492050e59`, 95 rows / 46 publications,
hypothesis and strategy non-empty on all 95), **with that size printed beside it.** The launch
assignment is unaffected.

### Finding 108 — Content-only gap: 4.21x on the reasoning arm, 1.35x on the product control, and a ratio across a sign change is not a ratio

**Date**: 2026-12-27 · `CONTENT_ONLY_GAP.json`. **Content-only is the headline quantity rather than the
aggregate**, because formatting is ~95% of the aggregate's movement and the aggregate gap therefore
measures mostly the thing we do not care about.

```
arm    content fields   gap at s27     gap at last      ratio    what the arm is
M3-R   hyp + strat        +0.5144    +2.1667 (s108)     4.21x    reasoning-only target
M2     hyp+strat+prod     +0.3761    +1.4916 (s108)     3.97x    mixed
M1     product            +0.1972    +0.2657  (s81)     1.35x    PRODUCT-ONLY CONTROL
M3-M   product            -0.0698    +0.1535 (s108)     see below
```

**The control behaves as a control should.** M1 is the product-only arm and its content-only gap moves
1.35x where the reasoning arm's moves 4.21x — **so the widening gap is not a property of training on
this panel, it is a property of training on REASONING targets.** Without the product-only arm in the
same column, 4.21x would be consistent with "everything overfits here".

**It also replicates across runs: team-lead measured +0.4238 -> +1.3890 (3.28x) over s58-s176 on the
EXPANDED M3-R, and the production M3-R gives 4.21x over s27-s108.** Different runs, different panels,
different step ranges, same shape.

#### A ratio across a sign change is not a ratio

**M3-M's content-only gap starts NEGATIVE (-0.0698 at s27: train loss ABOVE validation) and ends
positive (+0.1535).** My script printed `-2.20x` for it, which is arithmetic rather than a measurement —
**a multiplicative ratio is undefined through zero**, and the figure reads as "the gap shrank by a
factor" when the gap in fact crossed from one side to the other. It is reported as an absolute change
(`-0.0698 -> +0.1535`) with no ratio.

**And the negative starting gap is itself informative rather than an anomaly**: at step 27 M3-M's train
product loss (0.5059) is WORSE than its validation product loss (0.4360). M3-M is handed the gold
hypothesis and strategy in its PROMPT, so its training examples are harder than the monitor's at that
point. **A gap column that reported only magnitudes would have hidden the crossing.**

#### The train side uses train-owner's file, not one of mine

```
TRAIN_DIAGNOSTIC_core_v1.jsonl   sha256 6e0659ab852f5b9b   240 rows of 7,569 · 177 publications
seeded over SORTED pair_uids, so every arm scores IDENTICAL rows
scored in eval mode through the SAME monitor_value() the validation side uses
```

**It is NOT a second validation set — those rows ARE trained on, which is exactly what makes it the
train side** — and its builder refuses any output name without `TRAIN_DIAGNOSTIC` so it cannot later be
mistaken for a holdout. **Building my own would have given the two sides of the gap different
denominators**, which is the one thing a gap cannot survive.

#### A false positive against my launcher, recorded because the shape recurs

train-owner's launcher-parse test flagged a defect in `run_rescore_new_monitor.sh`: it matched the
string `cli monitor-score` **inside the comment on line 6** — the comment explaining why the script
reuses that entry point — and parsed the following prose as arguments. **A true predicate about the
wrong property: the string is present and it is not an invocation.** Their extractor now skips comment
lines; my script needed no change. **Same family as the `__`-placeholder grep that returned 0 and
passed, and as a count that cannot tell a command from the comment about it.**

### Finding 109 — Exposure SATURATES while the gap triples: the campaign's central hypothesis refuted on this panel, and my own 37% was a wrong denominator

**Date**: 2026-12-27 · `EXPOSURE_X_GENERALIZATION.json`. Exposure and generalization plotted as a PAIR
at the same steps, which the campaign rests on and which had never been done.

#### The denominator correction, which INVERTS my own reading

```
fit_only_v3.jsonl            3,647 rows ·   463 distinct hypotheses   <- what M3-R TRAINED ON
matched_core_train_v1.jsonl  9,659 rows · 1,239 distinct hypotheses   <- the canonical train split
```

**I took the numerator from one population and the denominator from another. 462 of 463 = 99.8%, not
462 of 1,239 = 37%**, and Finding 106's figure is struck in place above rather than deleted.

**The correction makes the result STRONGER and less comfortable.** At 37% the available story was "it
has not seen enough yet"; **at 99.8% that explanation is closed.**

#### Exposure against generalization, frozen leftmost

```
M3-R   step    train     valid      gap      uniq hyp     uniq prod
     frozen       --    3.1357       --        0/463        0/3467
         27    1.9141    2.4285   +0.5144    289/463      418/3467
         40    2.0253    2.4305   +0.4052    373/463      611/3467
         54    1.4355    2.4068   +0.9713    462/463      803/3467
         80    1.0007    2.6422   +1.6415    462/463      807/3467
        108    0.3563    2.5231   +2.1667    463/463      815/3467
```

**Hypothesis exposure SATURATES at 462-463 of 463 by step 54, and the gap then TRIPLES from +0.97 to
+2.17 while essentially no new hypotheses arrive.** So on this panel:

> **"Improved held-out content learning with greater unique supervision exposure" is REFUTED: exposure
> reaches 100% and held-out content does not improve.**

More unique reasoning cannot be the remedy **on this population**, because there is none left to give.
The open question moves to a LARGER population (M5-H carries 5,562 distinct P-H combinations against the
core panel's 1,896), not to more epochs over this one.

#### The frozen column, and why its absence misled me

```
arm    frozen content-only -> first trained       improvement
M3-R   3.1357 -> 2.4285                              22.6%
M2     2.2433 -> 1.7614                              21.5%
M1     0.5631 -> 0.4569                              18.9%
M3-M   0.5152 -> 0.4360                              15.4%
```

**Every arm learned 15-23% of its content loss and then stopped.** My Finding 107 reading — "not
overfitting, and not improving on held-out data either" — **was wrong: the improvement happened BEFORE
the first evaluation point.**

**My component table already carried the frozen column and I read the series from its second point.**
That is the sibling of the sign-change ratio I caught an hour earlier: **a series read from its second
point onward is not the series**, and in both cases the information needed to avoid it was already in
my own output. Frozen is now the leftmost point of every series.

**Two corrections in two hours, both about reading a series from the wrong starting point, both caught
by someone else.** The cheap control is mechanical: **print the frozen/zero point in the row, so a
trajectory cannot be read as flat when its drop preceded the window.**

### Finding 110 — The backtick trap is not a commit-message problem, and a push error is as unreliable as a push success

**Date**: 2026-12-27 · Two instrument notes, both of which have bitten this project before in a
different costume.

#### A backtick inside `python3 -c "..."` is command substitution

Finding 109's strike-in-place was applied by a `python3 -c` with the replacement text in **double
quotes**, containing `` `fit_only_v3` ``. zsh substituted it before Python ever saw the string, and
the sentence landed as:

```
DIFFERENT population. M3-R trained on , which holds 463 distinct hypotheses, so the figure
```

**The project record says "use `-F` for every commit message containing backticks", and I did — this
was not a commit message.** The rule had been filed as a COMMIT-MESSAGE rule and the mechanism is
`zsh`: **any double-quoted shell string carrying backticks is substituted, whatever the string is for.**
`-F` with a quoted heredoc fixes commit messages and does nothing for a `-c` argument.

**The general form: write any text containing backticks to a FILE with a QUOTED heredoc, then have the
tool read the file** — the same mechanical fix, now applied to script arguments rather than only to
commit messages. The corrected script also asserts the placeholder is present and the fix is not
already applied, so it refuses rather than writing blind or double-applying.

It was caught because the shell printed `command not found: fit_only_v3` **beside** the success
message — the evidence next to the conclusion, again.

#### A push error is as unreliable as a push success

```
git push   ->  "failed to push some refs"
gh api commits/eb3efaae1469           -> returns it
git merge-base --is-ancestor <sha> origin/<branch>   -> YES
git rev-list --count origin/<branch>..HEAD           -> 0
```

**The commit had landed.** A concurrent ref update from another agent in this shared checkout produced
the error AFTER the push succeeded. The standing rule is to verify a push with an independent query
rather than assuming success; **this is the second time today it has saved a re-push after an apparent
FAILURE.** In a shared tree a push error and a push success are equally unreliable, and only the remote
settles either — **and `--is-ancestor` plus a zero ahead-count is the stronger check than reading
whether `gh api` returns the sha at all.**

### Finding 111 — Overfitting begins when the POOL IS EXHAUSTED, at ~99% coverage, at both scales measured

**Date**: 2026-12-27 · `diversity_ladder.py`, `DIVERSITY_LADDER.json`. Validation HYPOTHESIS loss
against UNIQUE HYPOTHESES CONSUMED — the pairing the diversity question asks for, which had never been
plotted. Nothing pooled; each arm against its own denominator, **read from its panel.**

**The onset rule was fixed BEFORE the numbers and applied identically to both arms**: the first
validation point after the minimum at which the gap exceeds its value at the minimum. A rule chosen
after seeing the curves would have been chosen to fit them.

```
historical M3-R   panel fit_only_v3 (463 unique hypotheses)
    step     train     valid       gap      uniq hyp   coverage
  frozen        --    3.2118        --         0/463       0.0%
      27    1.9915    2.5621   +0.5706       289/463      62.4%
      40    2.2314    2.5416   +0.3102       373/463      80.6%   <- MINIMUM
      54    1.6159    2.5544   +0.9385       462/463      99.8%   <- ONSET
      80    1.1470    2.8274   +1.6804       462/463      99.8%
     108    0.3362    2.7068   +2.3706       463/463     100.0%

expanded M3-R     panel core_v2_scoped (1,196 unique hypotheses)  *** CONTAMINATED ***
    step     train     valid       gap      uniq hyp   coverage
  frozen        --    3.2118        --        0/1196       0.0%
      72    1.9160    2.4786   +0.5626      756/1196      63.2%   <- MINIMUM
     144    1.1402    2.4802   +1.3401     1184/1196      99.0%   <- ONSET
     216    1.0689    2.6188   +1.5500     1189/1196      99.4%
```

**ONSET LANDS AT 99.8% AND 99.0% COVERAGE OF EACH ARM'S OWN POOL.** The arm keeps improving while fresh
hypotheses are still arriving and turns when they stop. **That is a mechanistic statement about
exhaustion rather than about step count**, and it is the first thing in this campaign to connect the
plateau to a measurable property of the data stream rather than to the optimizer.

**And it REFUTES my own framing from Finding 109.** I wrote that saturation at 99.8% closes the "it has
not seen enough" explanation. **A 2.6x larger pool moved the minimum from 373 to 756 absolute unique
hypotheses and from step 40 to step 72** — so the pool size does move where the minimum falls. **What
it did not move is the COVERAGE at which overfitting begins.** Saturating a small pool does not
establish that a larger pool is no better; it establishes that THIS pool was exhausted.

#### What is NOT established, stated before anyone reads the minima as a result

- **The middle rung is CONTAMINATED.** It trained on the 9,271-row panel carrying historically
  held-out publications (18.8% of consumed records). **Its 2.4786 minimum against the historical arm's
  2.5416 is a 2.5% improvement that may be partly held-out-publication exposure**, and 2.5% sits inside
  the documented 1.7-9.7% checkpoint-to-checkpoint wobble. **A point estimate, not a result.**
- The clean middle rung — core safe v2, **983 unique hypotheses** — is the running arm and is the
  comparison that will settle it.
- Both arms' validation is averaged over **39 prompts** (`dedupe_plans` collapses 240 rows), which is
  thin for any of these figures.

#### The panel was identified by MEASUREMENT, not from the run directory's name

`expanded_m3r/` carries no `resolved_config.json`, so the panel is not named in its artifacts.
Identified by `pair_uid` resolution against four candidates:

```
fit_only_v3              699 of 2308 =  30.3%
core_safe_v2            1874 of 2308 =  81.2%
core_v2_scoped_UNSAFE   2308 of 2308 = 100.0%   <- the panel it trained on
m5h_safe                1799 of 2308 =  78.0%
```

**A panel assigned from a run's name would have been wrong here**: the run directory is
`expanded_m3r_20261227T171828Z`, which the record associates with the expanded reference, and the
denominator question is settled only by which panel contains every uid it consumed. The script
REFUSES to assign a denominator below 99.9% resolution rather than taking the best match.

#### Two denominator corrections to the ladder as briefed

```
briefed             measured from the panel
~983                983   core safe v2          CONFIRMED
3,744              2,977   m5h safe              CORRECTED
```

**3,744 is the figure for the M5-H population BEFORE the publication quarantine**; the panel M5-H is
actually training on holds **2,977**. The ladder is 463 -> 983 -> 2,977, not 463 -> 983 -> 3,744.

#### A loose-digit step extraction that produced a plausible number

The first run read the step by taking every digit from the checkpoint path, and the run directory is
timestamped — so it reported a step of **`320261227171828000072`** and sorted the series by it. The
step now comes from a `step_NNNNNN` token only, with the epoch-to-step scale DERIVED from an entry
carrying both a step-bearing checkpoint and an epoch, and **a refusal when no such anchor exists**
rather than a hardcoded 144. **A timestamp in a path supplies digits that read as a step number**, and
the only reason it was visible is that the number was absurd; a shorter directory name would have
produced a plausible wrong step.

#### PRE-REGISTERED, before M5-H produces a validation point

**If diversity is the axis**: M5-H's minimum falls at a HIGHER absolute unique-hypothesis count than
756 and LATER in exposure, and its gap at MATCHED COVERAGE (compare at ~63% and ~99%, not at matched
steps) is SMALLER than the expanded arm's.

**If diversity is NOT the axis at this scale**: M5-H's onset also lands at ~99% coverage of its own
2,977, and its gap at matched coverage is no smaller. **On the evidence so far this is the outcome to
expect** — onset has tracked exhaustion at both scales measured, and nothing yet shows the coverage
threshold moving.

**The figure that would settle it against both**: onset coverage. If it stays ~99% across a 6.4x range
of pool sizes (463 -> 2,977), **overfitting onset is a property of EXHAUSTION rather than of pool
size**, and the remedy is a pool that cannot be exhausted within the budget rather than a larger finite
one.

### Finding 112 — M3-R's diversity ceiling is ~983, not 1,196, and the M5-H panel gives it 987: a 0.4% gain

**Date**: 2026-12-27 · `eligible_pools.py`. **A task's pool is its OWN required+output fields, never the
panel's row count** — measured per task on every panel rather than taken from either owner's figure.

```
panel                               rows  hyp+strat  uniq hyp (M5-H)  uniq hyp (M3-R)
fit_only_v3                         3647       3647              463              463
core_safe_v2  (7,569)               7569       7569              983              983
core_v2_scoped UNSAFE (9,271)       9271       9271             1196             1196
m5h_safe (18,945)                  18945       7344             2977              987
m5h_full (23,561)                  23561       9050             3689             1203
```

**THE SUBSTANTIVE FINDING IS CONFIRMED AND IS SHARPER THAN BRIEFED: M3-R on the M5-H panel gets 987
unique hypotheses against 983 on the core safe panel — a 0.4% difference, which is NO diversity gain at
all.** 11,601 of the M5-H panel's rows carry no strategy, so `eligible_tasks` drops them and its
hypothesis+strategy subset (7,344 rows) is smaller than the core panel's.

**M3-R is capped at ~983-987 by its TWO-FIELD TARGET, not by panel choice. The 3x diversity test is
available only to a hypothesis-only task.**

#### Both owners' numbers were wrong, in opposite directions, and the cause is one mislabelled panel

```
I reported          983   for "core safe v2"   -- CORRECT for the 7,569-row SAFE panel
team-lead reported  1,196 for "core safe 9,271 rows" -- 9,271 IS THE UNSAFE PANEL
```

**9,271 rows is `matched_core_train_v2_scoped`, the contaminated panel; the safe one is 7,569 rows.**
So "the ~983 figure I gave you was wrong — it is 1,196" is itself wrong: **983 is right for the panel
the running arm trains on, and 1,196 belongs to the panel that was quarantined.** Measuring both
panels under both task definitions is what separated them; neither owner's single number could.

**And it moves the ladder's own multiplier.** The clean M3-R step is:

```
historical M3-R   463      fit_only_v3
expanded  M3-R    983      core safe v2   = 2.12x   <- the arm RUNNING on A
(contaminated)   1196      core v2 scoped = 2.58x   <- the arm MEASURED in Finding 111
M5-H             2977      m5h safe       = 6.43x over historical, hypothesis-only
```

**Finding 111's "2.6x larger pool" is the CONTAMINATED comparison. The clean one is 2.12x**, and its
numbers do not exist yet.

#### The consequence for the table: these are TWO tasks, not one ladder

**Reported separately, and never as a single column implying one arm scaling:**

- **463 -> 983 is a real 2.12x diversity test within M3-R's own task**, running on A, and **983 is
  M3-R's CEILING** — no panel available raises it, because the ceiling is the strategy requirement.
- **2,977 is a DIFFERENT TASK.** M5-H supervises hypothesis only, so its pool is not comparable to
  M3-R's; it is the only arm that can test diversity above ~1,000 at all.

**A "463 -> 983 -> 2,977" column would imply one arm scaling 6.4x when the first two points are one
task at its ceiling and the third is another task.** Finding 111's ladder framing is corrected here;
its onset-coverage measurements stand, since each arm was already measured against its own denominator.

#### What this does NOT change

The onset-at-~99%-coverage result is unaffected: both arms were measured against their own pools, and
the pools are confirmed correct for the task each arm trains (M3-R hyp+strat on both). **The
pre-registered prediction also stands, with its pool corrected: M5-H's test is 2,977 against M3-R's
~983 ceiling**, and whether onset coverage holds at ~99% across that range remains the deciding figure.

### Finding 113 — Exhaustion marks WHERE the turn happens; the degradation AFTER it tracks REPETITION, not unique supply

**Date**: 2026-12-27 · `three_axis_mechanism.py`, `saturated_region.py`,
`verify_scaling_subsets.py`.

#### The three axes move together, so the rank correlations cannot separate them

```
historical M3-R    Spearman(validation, axis)  unique +0.462 · repeated +0.600 · steps +0.600  n=5
expanded   M3-R    Spearman(validation, axis)  unique +1.000 · repeated +1.000 · steps +1.000  n=3
```

**An honest negative: at 3-5 points, with all three axes rising together, no rank correlation can say
which one validation tracks.** Reported as a description rather than a verdict.

#### THE SATURATED REGION IS THE ONLY SEGMENT WHERE THE AXES DISAGREE, and it decides it

```
historical M3-R    steps  54 -> 108   (3 points at >=99% of max coverage)
    unique hypotheses       462 -> 463        +1   (+0.2%)
    repeated presentations  387 -> 1235     +848   (3.19x)
    validation           2.5544 -> 2.7068  +0.1524  WORSENS

expanded M3-R      steps 144 -> 216   *** CONTAMINATED ***
    unique hypotheses      1184 -> 1189       +5   (+0.4%)
    repeated presentations 1107 -> 2254    +1147   (2.04x)
    validation           2.4802 -> 2.6188  +0.1386  WORSENS
```

**In both arms, validation worsens while unique exposure is FLAT BY CONSTRUCTION. So the degradation
after the turn cannot be attributed to unique supply — it tracks REPETITION or STEPS.**

**This REFINES Finding 111 rather than contradicting it, and the two halves must be stated together:**

> **Exhaustion marks WHERE the turn happens — onset at 99.8% and 99.0% coverage. What drives the
> degradation AFTER the turn is repetition, not the loss of fresh supply.**

Finding 111 established only the first half and was open to being read as the second. **The saturated
region is the only segment in which the three axes disagree**, which is why it carries the whole
distinction: everywhere else, "ran out of new hypotheses", "repeated the old ones more" and "took more
steps" are the same event.

**It replicates across a 2.6x pool difference**, which is the strongest form available with two arms —
though one of them is contaminated and both are correlational. **The nested rungs are what convert it
into a test.**

#### The nested rungs are verified and give a 9.5x ladder WITHIN M3-R's own task

Hash and row count asserted against the expected values FIRST, then nesting by **row membership**:

```
subset     rows  % of 7569   uniq hyp (M3-R)   % of 983   uniq prompts   sha16
frac010     675       8.9%               103      10.5%            178   58f9b55c9f611818
frac025    1809      23.9%               236      24.0%            437   716c902108bdbaf3
frac050    3673      48.5%               499      50.8%            916   f5b277f2aef261bb
frac100    7569     100.0%               983     100.0%           1858   075966a83809ded6

NESTING, by pair_uid membership: frac010 ⊂ frac025 ⊂ frac050 ⊂ frac100, 0 rows absent at every step
```

**All four hashes match the expected values, and 103 -> 236 -> 499 -> 983 is a 9.5x unique-hypothesis
ladder inside M3-R's own task** — larger than the 2.12x the panel step offers, and **the rungs already
exist.** So the diversity test M3-R is capped out of at the panel level is available at the subset
level, with no new data and no task change.

**Worth stating because it was not guaranteed: the rungs are nested by ROW and the unique-hypothesis
counts come out almost exactly proportional (10.5 / 24.0 / 50.8 / 100.0%).** A row-nested ladder could
easily have been hypothesis-skewed; measured, it is not. **The M5-H pools, which do not exist, must
still be nested by unique HYPOTHESIS rather than by row** — that proportionality is a property of this
panel, not a guarantee.

#### Both owners' panel question settled by a third instrument

A's `command.txt` records `--records matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl`, 7,569 rows,
sha `dad618c8784aa13a`. **That is the run's own invocation rather than either owner's recollection**,
and it confirms 983. The deciding evidence was neither of our measurements but the command the job
actually ran with — **the same class of instrument as identifying a panel by `pair_uid` resolution
instead of by a directory name.**

### Finding 114 — 1,836 is M3-R's unit count on the M5-H panel: the diversity arm may be training the wrong task

**Date**: 2026-12-27 · `find_unit_count.py`, `m5h_eligibility_gate.py`. B's preflight reported **1,836
units per epoch** against an M5-H safe panel holding 5,475 `(parent, objective)` prompt groups and 2,977
distinct hypotheses. **No grouping reproduced it, so it was escalated as an anomaly. It is a defect.**

```
M5-H SAFE PANEL (18,945 rows)     rows   (parent,obj) groups   uniq hypotheses
  hypothesis only                18945                  5475              2977
  hypothesis AND strategy         7344                  1836  <-- 1836     987
```

**1,836 is `(parent, objective)` groups restricted to rows carrying hypothesis AND strategy.** Twelve
grouping keys were tried against every panel in the tree and **nothing else yields it**, on any panel.

**And `M5-H` IS NOT A TASK NAME**: `grep -c "'M5-H'" tasks.py` returns **0**. The hypothesis-only task is
`P-H`, `required=('parent_smiles','objective')`, `outputs=('hypothesis',)` — **requiring no strategy**,
giving 5,475 groups. The tasks whose eligibility needs BOTH hypothesis and strategy with
`required=(parent, objective)` are **M2 and M3-R**; `sampling.py:106` drops any row missing a field in
`required + outputs`.

#### The consequence, and a second quantity that independently predicts it

```
reachable hypothesis pool       987, not 2,977
core safe v2 M3-R pool          983   -> the diversity test becomes 987 vs 983 = +0.4%
maximum attainable coverage     33.2% of the intended pool, EVER
```

**The reported 27.9% coverage at step 90 is 831 unique hypotheses — 84.2% of a 987 pool.** That is an
arm approaching exhaustion of 987, not an arm a quarter of the way through 2,977. **Two independent
quantities — a unit count and a coverage figure — both point at the same gate, which is what makes this
a measurement rather than a conjecture.**

~~**So the 3x diversity test may not be running, and the arm may be training M3-R under M5-H's name: a
healthy log of the wrong experiment.**~~ **REFUTED in Finding 115: B's `command.txt` reads `--tasks
P-H`. The task and the panel are both correct; the restriction is `shared_episodes`.** That class of
failure already has four instances in this campaign (`--tasks M2` under Stage A's name, the stale-launcher 720-step arm, the weighting arms that
were "prepared" and not expressible, the rules vocabulary that was priced and already built).

#### What is NOT established

**B's actual `--tasks` value.** That is one `command.txt` read on the owning host and it settles the
question; nothing on B was touched. **The panel question this morning was settled by exactly that
instrument against both owners' measurements**, which is why it is the right one here too.

#### What it costs the record, and what it does not

- **The onset-at-~99%-coverage result is UNAFFECTED**: it was measured on two M3-R arms against their
  own M3-R-eligible pools, both of which are correct for the task those arms train.
- **It removes the 2.8x coverage asymmetry's force entirely**, which is what the anomaly was escalated
  for.
- **It leaves the nested-subset ladder (103 -> 236 -> 499 -> 983, 9.5x, hashes verified, nesting
  verified by row membership) as the only diversity ladder currently available** — and that one needs
  no new data and no task change.

**A unit count that no grouping reproduces is not a curiosity to note and move past.** It was the
cheapest available signal that a run was configured against a different task than its name, and the
check cost one CPU pass over panels already on disk.

### Finding 115 — `shared_episodes` intersects across ARMS, not the trained task, and silently caps a single-arm diversity experiment

**Date**: 2026-12-27 · `arms_union_restriction.py`, `sampler_group_count.py`. **Finding 114's
identification of 1,836 was right and its inferred CAUSE was wrong; the correct cause is here and the
wrong one is struck in place above.**

`cli.py:2357` builds the sampler from `eligible = shared_episodes(recs, arms, a.max_episodes, a.seed)`
— **not from the panel.** `shared_episodes` keeps a row only if it carries every field required OR
output by **every arm in `arms`**, a UNION across arms rather than the fields of the task being trained.

Measured on the running host's own panel, byte-identical to the local copy:

```
arms                      rows kept   P-H groups   uniq hypotheses
P-H                           18945         5475             2977
P-H,M3-R                       7344         1836              987   <-- 1836
M1,M2,M3-R,M3-M                7344         1836              987   <-- 1836
M3-R                           7344         1836              987   <-- 1836
M2                             7344         1836              987   <-- 1836
```

**Any `arms` value whose union requires `strategy` yields exactly 1,836 groups and 987 unique
hypotheses. Only `arms = ('P-H',)` alone yields 5,475 / 2,977.** So the stream is restricted to 33.2% of
the intended pool and **no amount of training can exceed it.**

#### THIS IS NOT A BUG IN `shared_episodes`, AND THAT IS THE POINT

Its docstring states the intent: *"a reduced panel that all four arms share is a valid comparison; a
larger panel that only some arms complete is not."* **That reasoning is correct for the matched
four-arm comparison it was written for. Its SCOPE does not cover a single-arm diversity experiment**,
where intersecting across arms caps the pool at the intersection and the coverage ceiling becomes a
property of the OTHER arms' field requirements.

**A documented decision whose scope does not cover the current use is a different object from a defect,
and the claim-versus-decision rule says to read the record** — which here explains exactly why the
mechanism does what it does, and does not license using it for this.

#### What was ruled out first, and in what order

```
panel          host copy BYTE-IDENTICAL to local: 18,945 rows, sha 9bf3751e5e9bc6a1   NOT a stale upload
--tasks        command.txt reads `P-H`                                                 NOT a wrong task
prompt_group_key  hashes the rendered BODY, but for P-H gives 5,475 == the tuple count NOT a collapse
shared_episodes   union across `arms` requires strategy -> 1,836                        <-- THE CAUSE
```

**Candidate 1 was mine and plausible — `prompt_group_key` really does hash the rendered prompt body
rather than an identifier tuple — and it is refuted by measurement: for P-H on this panel the sampler's
own key returns 5,475, equal to the `(parent, objective)` count.** A mechanism that COULD explain an
anomaly is not the one that does.

#### The correction to Finding 114, and why the order of checks mattered

I inferred from "1,836 is M3-R's unit count" that the arm was training M3-R, and proposed a relaunch.
**`--tasks P-H` refutes it, and the proposed relaunch was what was already running.** The evidence was
already on disk when I sent the theory.

**What makes this recoverable rather than costly is that the message demanded the `command.txt` read
BEFORE acting, and named it as the check that settles it.** The arithmetic was sound, uniquely
consistent, and corroborated by a second independent quantity — and still identified the wrong cause.
**A number reproduced exactly and uniquely by one hypothesis is evidence for that hypothesis and not
proof of it**, which is the same shape as three confirmations agreeing because they shared a defect:
here one figure agreed with a mechanism that was not operating.

#### What survives

- **1,836, 987 and 33.2% all stand**, and the coverage cross-check (27.9% of 2,977 = 831 = 84.2% of
  987) stands as the second quantity that pointed here.
- **The run is VALID and is measuring a 987-hypothesis pool.** It is a measurement-scope problem, not a
  wrong experiment.
- **The onset-at-~99% result is untouched**, measured on two M3-R arms against their own correct pools.
- **The nested-subset ladder remains the only diversity ladder currently available** — and being
  single-task and row-nested, it is not subject to this restriction.

### Finding 116 — Presented-stream audit: near-duplicates are ~ZERO, and the reasoning arm re-presents each (input,target) pair twice as often as the product arm

**Date**: 2026-12-27 · `presented_stream_audit.py`. Measured on the PRESENTED stream from logged
`example_ids`, each arm against its own panel identified by `pair_uid` resolution.

```
arm              panel          presentations  distinct rows  repeat  exact (input,target) dup
historical M3-R  fit_only_v3             1698            861   1.97x        837  (49.3%)
historical M2    fit_only_v3             1698           1267   1.34x        435  (25.6%)
historical M1    fit_only_v3             1281           1057   1.21x        227  (17.7%)
expanded M3-R    core_v2_scoped          3443           2308   1.49x       1135  (33.0%)
```

**M3-R and M2 consume the IDENTICAL 1,698 presentations from the IDENTICAL panel, and M3-R's exact
(input,target) duplicate rate is 49.3% against M2's 25.6% and M1's 17.7%.** The cause is structural:
**M3-R's target omits the product, so rows differing only in their product collapse into one
(input,target) pair.** The reasoning arm therefore sees each distinct supervision pair about twice as
often as the product arm does, **on the same stream** — not because of the sampler, but because of what
its target does not include.

**That is the arm asymmetry measured on the presented stream rather than inferred from the panel**, and
it is the quantitative form of the earlier observation that a reasoning target carries no product to
distinguish its rows.

#### NEAR-DUPLICATES ARE ESSENTIALLY ZERO ON THE PRESENTED STREAM

```
arm              distinct texts   pairs      >=0.5   >=0.7   >=0.9
historical M3-R             463  106,953        0       0       0
historical M2               463  106,953        0       0       0
historical M1               462  106,491        0       0       0
expanded M3-R              1189  706,266        3       0       0
```

**3 pairs of 706,266 at the loosest threshold, and 0 at 0.7 or above anywhere.** The templates-negative
result was previously established on the PANEL; this establishes it on the stream the optimizer actually
saw, which is the unit that matters and the one two interventions have already been killed by.

**Token Jaccard over DISTINCT TEXTS, never over rows.** A row-level sweep weights each text by how many
rows carry it — the same amplification that made a per-attempt reasoning distribution a function of
products per plan.

#### Repeated publications, which is the repetition that IS present

```
arm              distinct papers   mean presentations   median   max
historical M3-R              408                 4.16        2    56
historical M2                408                 4.16        2    56
historical M1                408                 3.14        2    43
expanded M3-R                882                 3.90        2    50
```

**One publication supplies up to 56 presentations.** So the repetition in this stream is at the
PUBLICATION level, not the text level: **the same paper recurs many times carrying different reasoning,
while no two reasoning texts resemble each other.** Those are compatible and they point at different
mechanisms — which is why both columns ship.

**The near-duplicate sweep is O(n^2) and REPORTS AS SKIPPED above a stated cap rather than silently
sampling**, so a missing row cannot be read as a zero.

### Finding 117 — Loss normalization, masking and causal shift verified BY MECHANISM, each with its non-vacuity pair

**Date**: 2026-12-27 · `verify_loss_mechanism.py`. Every property established by EXERCISING
`field_losses` on constructed tensors with known answers, **never by reading a config field** — the
standing example being `monitor_weights_differ_from_training_numerically`, which cannot detect the
regression it appears to guard.

```
MASKING          a corrupted position OUTSIDE every span moves NO field loss        A 0.0  B 20.0  OK
NORMALIZATION    uniform rescale 1.0 -> 5.0 is a NO-OP                        10.000 -> 10.000  OK
                 NON-uniform (A 1.0, B 0.1) DOES move it                      10.000 ->  1.818  OK
                 weighted mean lies between the field values                  10.0 in [0, 20]   OK
NO DILUTION      IGNORE_INDEX inside a span is excluded from that field's mean                  OK
DIFFERENTIABLE   _weighted_mean.grad_fn present                                           True  OK
                 gradient reaches the supervised positions                                True  OK
                 gradient is EXACTLY ZERO everywhere else                             0.00e+00  OK
CAUSAL SHIFT     logit position t1-1 = 4 MOVES field A                                   moved  OK
                 logit position t1   = 5 does NOT move field A                         unmoved  OK
```

**EVERY CHECK SHIPS WITH ITS NON-VACUITY PAIR, which is what distinguishes this from a suite that would
pass against a broken implementation:**

- the uniform no-op is paired with a **non-uniform reweighting that DOES move the mean** — without it,
  an implementation that ignored weights entirely would pass;
- "gradient reaches the supervised positions" is paired with **"gradient is exactly zero everywhere
  else"** — without it, an implementation that back-propagated through every position would pass;
- the causal shift is tested in **both directions** — position `t1-1` must move the field and position
  `t1` must not. Testing only one direction cannot distinguish a correct shift from an absent one.

**The normalization result confirms by mechanism the trap this project has recorded twice: `field_losses`
divides by the weight sum, so a reweighting routed through a uniform factor is a knob that appears to
work while doing nothing.** 10.000 -> 10.000 under a 5x uniform rescale, and 10.000 -> 1.818 under
`(A 1.0, B 0.1)` — which is exactly `(1.0x0 + 0.1x20) / 1.1`. **Previously cited from the docstring;
now measured.**

**One gap reported rather than papered over: `_counts` is not exposed in the returned metrics, so
per-field supervised token counts are verified only INDIRECTLY, through the dilution test.** A direct
count assertion needs that key; it is named here rather than left as an unstated limit.

The script **exits non-zero on any failure and prints the computed value next to the expected one on
every line** — a verification that reports its own success without the numbers is the thing being
guarded against.

### Finding 118 — The cumulative evidence table, with the underfitting rule in the row rather than the header

**Date**: 2026-12-27 · `cumulative_table.py` -> `data/baselines/CUMULATIVE_TABLE.{txt,json}`.
**Recomputes nothing**: every cell is extracted from an artifact already on disk and the artifact is
named, so a cell cannot drift from the finding it displays.

```
configuration            panel              frozen   train   valid  best  uniq cov@best     gap  runtime
M1 historical            fit_only_v3        0.5631  0.2597  0.4569    27         62.4%  +0.1972     915s
M2 historical            fit_only_v3        2.2433  1.0904  1.7369    54         99.8%  +0.6465    1207s
M3-M historical          fit_only_v3        0.5152  0.2774  0.4255    54        100.0%  +0.1481    1247s
M3-R historical          fit_only_v3        3.1357  1.4355  2.4068    54         99.8%  +0.9713    1211s
M3-R expanded (contam)   core_v2_UNSAFE        --   1.9160  2.4786    72         63.2%  +0.5626    2464s
M3-M expanded (contam)   core_v2_UNSAFE  pending_gen                                              2054s
M3-R expanded (clean)    core_safe_v2    pending_gen                                          not_exam
P-H (M5-H) 987 pool      m5h arms-restr  pending_gen                                          not_exam
```

**THE UNDERFITTING RULE IS A MECHANISM IN THE ROW, NOT A SENTENCE IN THE HEADER.** A configuration whose
held-out loss is not better than its OWN frozen reference is printed as **UNDERFIT** on the line beneath
it, so a small gap there cannot be read as regularization. **The nested-subset rungs will produce
exactly that** — a 103-hypothesis rung will have a small gap because it has learned little — and the gap
column alone cannot distinguish it from genuine regularization. The absolute held-out loss sits beside
every gap in the same row.

#### Three defects found by RENDERING the table, not by reading it

1. **`coverage_pct` is not a key of the exposure artifact.** The first run crashed on it. Coverage is
   now DERIVED from `unique_hypotheses` over the panel total, and a series row lacking that field
   **prints its own key list** rather than yielding a blank. Guessing a key name is how a clean zero gets
   made; here it crashed instead, which was luck.
2. **A FALSE ABSENCE: the expanded arms read `pending_gen` for measurements I already had.** Their data
   is in the ladder artifact; the row had no re-score key, so the lookup missed. **Reporting
   `pending_gen` for a measurement that exists is the same defect as a zero for an absence, pointing the
   other way** — and it is the more dangerous direction here, because a reader sees a gap in the
   evidence rather than a wrong number.
3. **The fallback's first implementation matched arm names by fuzzy substring and silently failed.**
   `"expandedm3r" in "m3rexpanded(contam)"` is False — the word order differs. Replaced with an
   **explicit `LADDER:<arm>` mapping that NAMES the arm and prints the available keys on a miss.** A
   string heuristic that fails silently is indistinguishable from an absent measurement.

#### The comparability note travels in the row

The expanded arm's cells are its **HYPOTHESIS** field from the ladder, while the historical rows are
**content-only** means. **Those are different quantities and the row says so**, rather than leaving a
reader to compare 2.4786 against 1.7369 as though they were the same column.

#### What the table cannot show, stated rather than left blank

- **Reasoning quality and lightweight generation — rank 2 of the five criteria — are `pending_gen` for
  EVERY row.** No generation has been run against any of these checkpoints. A table that silently
  omitted rank 2 would read as though ranks 1 and 3 were the whole comparison.
- **S (verified series recovery) is UNOBTAIN**: no series field exists in any panel.
- **Runtime EXCLUDES model load**, with the measured warm load (22.1-23.0 s, 2.5% of wall) named and the
  cold load stated as unmeasured by any artifact here.
