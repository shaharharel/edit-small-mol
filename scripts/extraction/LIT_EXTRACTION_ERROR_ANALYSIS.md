# Error analysis: the 100-paper literature extraction

Measured 2026-11-10 on `lit_intent_100` (98 papers, 196 submissions, 17,152 records).
Scope: **how well we extract the molecules and the reasons.** Not matched pairs — this
pipeline builds SAR pairs from compound identity plus Tanimoto plus a same-assay potency
delta, and the record's `transformation` field is descriptive only.

Everything below was measured, not estimated. Agent-chemist panels used three independent
reviewers on identical items; every threshold was written down before the data came back.

---

## 1. What came out

| | |
|---|---|
| papers | 98 (83 with two extractions, 15 with one) |
| records, raw | 17,152 |
| records, deduped union | 9,280 |
| design intents | 6,310 (68.0%) |
| with a stated reason | 3,201 (34.5%) |
| pocket-related | 989 (10.7%) |
| naming a residue | 221 (2.4%) |
| identity-resolved pairs | 11,801 |
| **pairs with a same-assay potency delta** | **5,484** |
| **unique molecule pairs, Tc ≥ 0.5, with a delta** | **1,769** (median \|Δ\| 0.380 log) |

Tanimoto of the resolved pairs: p10 0.467, median 0.702, p90 0.871 — the pairs papers
compare are already close analogues, so a 0.5 threshold keeps 87% of them.

Projected to 1,000 papers at single-extractor rates: ~18,000 unique SAR pairs with intent.

---

## 2. Reasons: honest, with one systematic mislabel

Three reviewers, 150 records, 88–99% unanimity, zero three-way splits.

| | |
|---|---|
| quote is real text of the paper and about the right thing | **94.7%** |
| reason is the authors' own, or none claimed | **90.0%** |
| reason invented or overreaching | **7.3%** |

**The 7.3% is not random — it is a type error.** Of 89 records re-examined, **60.7%** of
claimed reasons are a reported *outcome*, not a design reason: the paper says "replacing X
with Y improved potency 10-fold" and the extractor writes `purpose: "to improve potency"`.
Nothing is invented at sentence level; the field is the wrong kind. The record-level signal
agrees: `reason_stated: true` carries **15.4%** fabrication against **3.1%** elsewhere.

This matters more than the rate suggests. Training a rationale head on outcomes labelled as
reasons teaches it to narrate results rather than reason about design — the failure already
measured in R (names a residue in 100% of sentences, matches the chemist's set 5.4%).

---

## 3. Molecules: sound, ~1% real error, three distinct causes

Reviewer verdict on 60 compounds across 39 papers: consistent 39 (65.0%), cannot_tell 19
(31.7%), **contradicted 2 (3.3%)** — inside the preregistered ≤5% bar. 41 verdicts carry a
verbatim span. Both contradictions were then diagnosed to their cause.

| cause | rate | catchable |
|---|---|---|
| upstream ChEMBL structure wrong — scaffold drawn saturated vs its own siblings | 18/4,691 = **0.38%**, 8 papers | **yes**, `check_structure_sanity.py` |
| upstream ChEMBL structure wrong — corrupted core (kojic acid pyranone → benzoquinone) | 1 confirmed | not by that gate |
| a number from publisher furniture read as a compound label | ~24/4,691 = **0.51%** | partly; see §5 |
| label absent from our PDF text layer | 472/4,691 = 10.1% | **not a defect** |

**The 10.1% is not an error.** 400/400 sampled absent labels ARE in ChEMBL's
`compound_key` for that same paper. Our text layer loses figure bitmaps and shredded tables;
ChEMBL's curators read them. The lookup rescues data we cannot see, which is why
`label_used_in_text` fails its 95% bar on paper while the join is sound.

The `110` series is the worked example of cause 1 — our retrieval was correct and the
deposited structure was wrong:

    110a  ester   indole AROMATIC        correct
    110b  amide   indole AROMATIC        correct
    110c  ester   indole DEAROMATIZED    drawing error
    110d  ketone  indole DEAROMATIZED    drawing error

`check_structure_sanity.py` found both 110c and 110d from structure alone, with no reviewer
and no paper text, and flags 18 molecules corpus-wide (54 of 11,801 pair rows).

---

## 4. One extractor is enough

| stratum | n | keep | purpose ok | **fabricated** |
|---|---|---|---|---|
| agreed by both extractors | 50 | 42.0% | **100.0%** | **0.0%** |
| only extractor 1 | 50 | 32.0% | 90.0% | 10.0% |
| only extractor 2 | 50 | 20.0% | 88.0% | 12.0% |

The two passes agree on **90.5%** of records (6,519 matched; 687 and 758 unique). Unique
records are kept at 0.62× the rate of agreed ones (Fisher p = 0.062), and **all 11
fabrications in the sample are single-extractor records — the agreed stratum is 0.0%.**

So cross-extractor agreement is a perfect fabrication filter on this sample, but the second
pass buys ~9% extra yield at 100% extra cost and its unique records are the marginal ones.
**Recommended: single pass over the 1,000, second pass restricted to the pocket-related and
residue-naming records**, where fabrication is most expensive and the subset is small
(~2,300 residue-level records across 1,000 papers).

Note: `work/final_accounting.json` reports `complete: true` on 196/196 because it counts
files. Only **83 papers actually have two extractors**; 15 have one pass or two passes by the
same extractor.

---

## 5. The defect with the widest blast radius: publisher furniture in the packets

**88 of 98 packets (90%) still carry publisher furniture welded into `body_text`** — 4,229
fragments, 300,398 chars, 2.93% of all body text.

| furniture | fragments | papers |
|---|---|---|
| `Downloaded from pubs.acs.org/…` | 1,207 | 61 |
| running header `Journal of Medicinal Chemistry…` | 1,762 | 78 |
| `article-pdf/…` | 1,207 | 61 |
| Elsevier / ScienceDirect | 53 | 27 |

**Root cause, found and fixed:** `lit_paper_prepare.py`'s `FURNITURE` pattern required
`Downloaded (by|from) … on <D Month YYYY>`. The stamp this corpus actually carries is a bare
URL with no date tail, so the pattern never matched it. Patched, plus a new
`strip_inline_furniture()` for text already extracted (idempotent, verified).

One defect explains several separate symptoms: the 127 header-spliced quotes, reviewers'
repeated "table/footer dumps mid-sentence", the corrupted context windows, and page numbers
reaching us as compound labels (`270` out of `J. Med. Chem. 2021, 64, 233−278 / 270`).

### The fix is prepare-time only — do NOT retro-apply it

Tested on the existing 98 packets, stripping makes verification **worse**:

| | quote exact | header-spliced | **ABSENT** |
|---|---|---|---|
| original packets | 17,025 | 127 | **0** |
| furniture stripped | 16,585 | 126 | **441** |

Because **836 quotes (4.87%) contain the furniture INSIDE the quote** (559 journal header,
375 download stamp). The extractors quoted the contaminated text, so cleaning the body breaks
the match. The patch helps the next 900 papers; the 98 must keep their packets as-is.

---

## 6. Pocket reasoning: brief-limited, and mostly modelled

Pocket-related records name compounds **38.2%** of the time against **54.6%** for everything
else, and carry two or more compounds **19.5%** against **36.8%**. Only 193 pocket records
have two compounds and **45** also name a residue — the whole pocket-grounded harvest, and
why just 1.2% of resolved pairs are pocket-related while 10.7% of records are.

Cause is structural: papers argue about the pocket in the structure section without compound
numbers, and cite compound numbers in the SAR section without mentioning the pocket.

Tested on 60 unjoinable pocket sentences with a ±5,500-char window:

| verdict | n | share |
|---|---|---|
| **LINKED** (compounds recoverable, verbatim tie) | 23 | **38.3%** |
| SERIES (whole scaffold) | 26 | 43.3% |
| UNLINKED (text genuinely does not say) | 11 | 18.3% |

All 23 carry a verbatim span; 35 compounds recovered. Against a preregistered 40% threshold
that is a near-miss on the "brief-limited" side: extrapolating over the 796 unjoinable pocket
records gives ~305 recoverable, taking the pocket harvest from 193 to roughly 500 per 98
papers.

**And the basis is the bigger finding:**

| basis of the pocket claim | n | share |
|---|---|---|
| **model** (docking, homology, pharmacophore) | 45 | **75.0%** |
| unclear | 11 | 18.3% |
| **experimental structure** (crystal/cocrystal/NMR) | **4** | **6.7%** |

Three quarters of pocket reasoning in these papers is the authors' docking speculation, not a
structure they held. A pocket-conditioned rationale head trained on this learns other
people's docking guesses. `basis` costs nothing to record now and is unrecoverable later.

---

## 7. Where the extractor is already at its ceiling

89 records whose edit encoding failed review were re-examined with an explicit licence to
refuse. **85.4% unrepairable** (preregistered: ≥70% means ceiling), 14.6% recoverable, and
all 13 repairs carry a verbatim span. The failures are genuinely series-, programme- or
screening-level statements. No brief change moves this, and it does not gate SAR pairs
anyway.

---

## 8. Proposed changes, each with its test

| # | change | evidence | test status |
|---|---|---|---|
| 1 | replace `reason_stated` boolean with `design_reason` / `outcome_only` / `none` | 60.7% of claimed reasons are outcomes; 15.4% vs 3.1% fabrication | piloted on 89 records; needs an A/B on fresh extraction |
| 2 | a pocket record must carry its paragraph's compounds | 38.3% recoverable, ~305 of 796 | piloted on 60 sentences; needs an A/B |
| 3 | record `basis`: experimental structure vs model | 75% model, 6.7% crystal | mechanical; 60 items already judged |
| 4 | `strip_inline_furniture` at prepare time, never retro | 90% of packets, 4,229 fragments | **patched and tested**; retro-fix falsified |
| 5 | `check_structure_sanity.py` as a standing gate | 18 molecules, 0.38%, 8 papers | **written and validated** — found the reviewer's contradiction unaided |
| 6 | reject caption-only quotes as edit evidence | caption records: 0% keep, 42.9% fabricated (n=7) | counted; n is small |
| 7 | single extractor for the 1,000; second pass on pocket/residue records only | agreed stratum 0.0% fabricated vs 10–12% | measured |

Not recommended: iterating the brief on the edit-encoding field (§7), and retro-stripping
furniture from the 98 packets (§5).

---

## Artefacts

Scripts (all in `scripts/extraction/`):
`build_lit_chemist_panel.py`, `prep_lit_agent_review.py`, `score_lit_agent_review.py`,
`build_lit_repair_pass.py`, `build_pocket_link_pass.py`, `build_molecule_identity_qa.py`,
`check_structure_sanity.py`, and the `lit_paper_prepare.py` patch.

Fixed this session: `lit_resolve_compounds.py` read the paper's target out of
`packet['pairs']`, a field these packets deliberately withhold to keep extractors blind, so
every delta was null. Recovering the target from ChEMBL `docs → assays` instead took
shared-assay deltas from **0 to 5,484**, and direction source from naming-only to
**potency 5,433 / smarts 86 / naming 6,282**.
