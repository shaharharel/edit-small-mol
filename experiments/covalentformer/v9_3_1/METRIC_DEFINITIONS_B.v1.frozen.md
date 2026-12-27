# Section B: two new metric definitions, frozen BEFORE computation

**Frozen 2026-12-27, committed before `phase_b_workbook.py` was run.** Panel pinned at
`E2Dev_REASONING_100_v1`, `query_ids_sha256 = ddbe10b2dc13b7cc` — **verified by recomputation**, not
read off the label: newline-joining the sorted 100 query ids reproduces the pin exactly.

---

## 1. IMPROVEMENT OVER PARENT — it can only be a STRUCTURAL PROXY, and that is in the definition

**This panel carries NO potency outcome.** `E2Dev_scoring_only.json` holds `direct`, `engine`,
`episode_uids`, `n_references`, `objective`, `pair_uids`, `paper_id`, `parent_smiles`, `reasoning` —
there is no measured activity, no assay value, and no endpoint for any product an arm proposes. **So
"improvement" cannot mean improved potency here and must not be named as though it could.**

**DEFINITION (reference-directed structural improvement):**

```
improvement(product) = maxTan(product, references) - maxTan(parent, references)
```

the maximum Tanimoto from the product to any direct reference, minus the same quantity for the
parent. Morgan r=2 / 2048 bits / chirality ON. Reported as:

- **`impr_rate`** — the share of an arm's valid non-parent products with improvement > 0
- **`impr_med`** — the median improvement over those products

**WHAT IT MEANS:** the edit moved the molecule **closer in fingerprint space to a compound the
publication actually reported**. That is a proxy for "the edit went in the published direction".

**WHAT IT DOES NOT MEAN**, stated here rather than in a footnote: it is **not** a potency improvement,
**not** a property improvement, and **not** evidence the edit is good chemistry. A molecule can move
toward a reference and be worse on every axis a chemist cares about. **The parent is the zero point BY
CONSTRUCTION**, so the metric carries its own null and a value near 0 means "no movement", never
"no improvement in activity".

**Known bias, declared now:** any arm that edits conservatively starts closer to everything, so a small
edit is more likely to register a small positive. **This metric must therefore never be read beside
scaffold retention without both being present**, and it is reported with `impr_rate` and `impr_med`
together so a high rate of tiny movements cannot pass as a large effect.

---

## 2. TRANSFORMATION DIVERSITY — diversity of EDIT KINDS, not of molecules

Internal diversity already measures how different an arm's molecules are from one another. **This is a
different question: how many different KINDS of transformation does an arm apply to a single parent?**
An arm can emit ten distinct molecules by making the same kind of edit ten times.

**DEFINITION:** for one query, each valid non-parent product gets a deterministic **transformation
signature**

```
signature = ( sign(d_heavy_atoms), d_rings, scaffold_changed )
    sign(d_heavy)     -1 / 0 / +1   shrink, same size, grow
    d_rings           integer       ring count of product minus parent
    scaffold_changed  bool          Bemis-Murcko via MolToSmiles, stereo PRESERVED
```

`trans_div` = the **median across queries** of the number of DISTINCT signatures among that query's
valid non-parent products at budget K. `trans_div_norm` = the same divided by the number of valid
non-parent products, so a large K cannot inflate it.

**Deliberately coarse, and deliberately NOT chemical.** The signature uses only quantities computable
without judgement. **It does NOT classify an edit as bioisosteric, a ring contraction, an
N-methylation or anything else requiring a chemist to read a structure** — this project's standing
rule is that such a split needs a chemist, and inventing a reaction-class taxonomy here would be
manufacturing a measurement.

**Known limit:** the signature cannot distinguish two different same-size scaffold-preserving
substitutions, so `trans_div` UNDER-counts genuine variety. It is a lower bound and is reported as
one. The opposite error — a taxonomy fine enough to call every edit unique — would make the metric
vacuous.

---

## Both metrics, and every metric in Section B

Reported at **K=1/5/10/20** per the ragged-K rule: **K=20 is a free prefix of the K=50 streams
(mol2mol, rules, M0-Y, M0-HSY) and is UNAVAILABLE for the K=10 arms (M1, M2, M3, DrugAssist)** — it is
rendered `UNAVAIL`, never 0 and never quietly repeated from K=10. Paired comparisons use
publication-clustered uncertainty. **Series and publication-level recovery stay distinct. Test-Full and
Test-Clean are sealed and appear nowhere.** M4 and M5 render `pending`, not absent.
