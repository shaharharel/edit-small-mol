# Baseline registry — eight comparators

Status as of 2026-12-06. `runnable` means public code AND public weights, so we can score it on
OUR test set rather than quoting its paper's numbers.

| # | method | venue | task shape | code | weights | runnable on our set |
|---|---|---|---|---|---|---|
| 1 | **Delete** (Deep lead optimization enveloped in protein pocket) | Nat Mach Intell 2025 | hit + 3D pocket → optimized analogue | [odinzhang/Delete](https://github.com/odinzhang/Delete) ★80 | in repo `models/` | **YES** |
| 2 | **Incremental CLM** (Hörmann/Merk) | Nat Commun 2026 | SAR series → more potent member, NO pocket | [AkMerk/incremental-clm](https://github.com/AkMerk/incremental-clm) ★20 | **yes** — `pparg_2l_rnd.h5` 23 MB + [zenodo](https://doi.org/10.5281/zenodo.18773078) | **YES** |
| 3 | **Diffleop** | Brief Bioinform 2025 | fragment + 3D pocket → decorated/linked molecule | [biomed-AI/Diffleop](https://github.com/biomed-AI/Diffleop) ★17 | [zenodo 14210941](https://zenodo.org/records/14210941) | **YES** |
| 4 | **PROBE** (Probe Before You Edit) | arXiv 2606.00555 | LLM agent, pocket site-map + EditManual | not found | n/a (no training) | reimplement |
| 5 | **MedChemBench** | OpenAI tech report | 99 problems, scores *scientific rationale* | not found | n/a | evaluate against |
| 6 | ~~Analog design from transformation data~~ | JCIM 66(15) 8908 | transformation data → analogue, no pocket | none found | none | **DROPPED** |
| 7 | **SMDD-Bench** | arXiv 2605.21740 | agentic benchmark, high-Tanimoto lead-opt tasks | [t7rs/SMDD-Bench](https://github.com/t7rs/SMDD-Bench) | n/a | **YES (as benchmark)** |
| 8 | **TRACE** | arXiv 2605.28862 | LLM agent, minimal localized edits | not found | n/a (no training) | reimplement |

## The comparability problem, stated once

NONE of the eight produce a design rationale as their product. Only MedChemBench *scores* rationale
text. So a head-to-head splits in two and the two halves have different fields:

* MOLECULES — exact / series recovery on our 1,176-row literature held-out set, against the two
  nulls (echo-the-input 0.0%, random analogue 4.1% series). Entrants: 1, 3, and reimplementations
  of 2 and 6. This is the comparison where we can lose, and should run it honestly.
* RATIONALE — nobody else generates one. Against MedChemBench's rubric we would be the only
  entrant, which is a weaker claim than it sounds and must be presented as such.

## Scope decision, 2026-12-07

Compare only against models that SHIP TRAINED WEIGHTS, or methods that need no training at all.
Training a competitor ourselves costs GPU we need for our own arms, and what we would be measuring
is our reimplementation rather than their model.

* trained weights, runnable: **1 Delete, 2 incremental-clm, 3 Diffleop**
* zero-shot, no weights exist: **4 PROBE, 8 TRACE** — a faithful prompt reimplementation IS the
  method here, so nothing is lost. ChemDFM first, a frontier LLM only if it looks interesting.
* benchmarks to be measured against: **5 MedChemBench, 7 SMDD-Bench**
* **6 JCIM: DROPPED** — no repository, no weights, no archive found.

  **We are not doing MMP, and no note in this repo should say we are.** Our pairs are ChEMBL
  DESIGN pairs: an LLM reads a paper and names the compounds the authors went between, those
  labels resolve to structures through ChEMBL `compound_key`, and both ends must carry a potency
  in the SAME assay. No fragmentation step, no enumerated single transformation. That is why the
  direction is the extractor's reading of the narrative (~84% correct where checkable) rather
  than a property of the pair, and why 19% of pairs are `7a -> 7b` series members with no
  direction at all. This paper is a neighbour in intent, not in data construction.

## Test set

Ours: `data/v6_eval/v6_heldout_eval.jsonl`, 1,176 rows / 56 papers, each row = input molecule +
5 A pocket contact table + reference analogue + the paper's own rationale.

CrossDocked2020 is the common ground for 1, 3, 4 and 7 but carries NO potency and NO rationale, so
neither of our metrics can be computed on it. Running their models on our set needs a pocket in
their expected form: Delete wants a surface/pdb pocket, Diffleop wants pocket pdb + fragment sdf +
an anchor index. We hold 24,151 cofold poses, so the pockets exist; the adapter work is converting
them, not generating them.
