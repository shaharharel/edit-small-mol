# Evaluating M1–M4 — the plan, written before the models finish

Four models, one benchmark, and a question that loss cannot answer. The columns are the ones in
`v6/STATUS.md` §2 so a new row drops straight into that table; the three sections after them are
new, and they are the ones this round exists to answer.

| | training data | who wrote the rationale |
|---|---|---|
| **M1** | 13,292 single-protein literature triplets | the papers' own authors |
| **M2** | 5,667 of those where the analogue is MORE potent | the papers' own authors |
| **M3** | the 24k W4 packets (ON HOLD — rebuild under v15) | our labelling agents |
| **M4** | M3 then fine-tuned on M2's data | both, in sequence |

Everything else is held fixed: ChemDFM-14B, LoRA r16, 5 Å contact table + 5 Å residue block, P3
offsets, `inv_k`, the same 202-prompt eval. **The only variable is who wrote the prose.**

---

## 1. The automatic columns — no judge required

Straight from `score_lit_eval.py`, one row per model, directly comparable to the 15 arms already
in the table:

| column | what it catches | reference band |
|---|---|---|
| validity | RDKit-parseable SMILES | 1.000 |
| uniq | distinct canonical SMILES / valid | low = canned answers |
| novelty | absent from that arm's training completions | — |
| echo mol ↓ | output identical to input | 0.000 |
| TC→in | Tanimoto to the input | **band** ≈ 0.68, not higher-is-better |
| warhead | covalent warhead retained | 0.76 in real analogues |
| scaffold retention | Murcko preserved | **band** 0.389 |
| heavyΔ MAE | heavy atoms added vs reference | — |
| invented chem ↓ | per-sentence fabrication rate | g3+g4 best so far, 42.0% |

And the grounding family, which is where the pocket work shows up:

| column | note |
|---|---|
| grounded | named residues present in the contact table. **Reads 1.000 while chemists reject the sentence** — necessary, not sufficient |
| selectivity | overlap with the reference sentence's residues. The zero-parameter "name the nearest table residue" baseline scores **0.5625**; below that is worse than a distance sort |
| attrib 1a / 1b | cited distance exists / (residue, distance) co-occur in one row. 1b's reference labels score 0.709, so that is its noise floor |
| **elem/dir vs OWN** | does the prose describe the edit **the model actually made**. Reference-free, and the honest reading |
| elem/dir vs REF | the same against the crystallographer's analogue. Penalises a model for proposing a *different valid* analogue, so it is not a fair primary metric |

> The two elem/dir families must never be quoted interchangeably — they have already disagreed in
> sign: against the reference ChemDFM g2 looked worse than SmileyLlama on direction (0.582 vs
> 0.598), against its own output it was far better (0.935 vs 0.782).

---

## 2. "Is the reasoning about the molecule, or is it wallpaper?"

The question behind `elem/dir vs OWN`, asked three ways so one metric cannot carry it alone.

**2a. Does the prose track the edit that was made?** `elem/dir vs OWN` on every generation.

**2b. The molecule-swap control.** Pair each rationale with a DIFFERENT model-generated analogue
for the same input and re-score `elem/dir vs OWN`. A rationale that scores as well against someone
else's molecule as against its own is not describing anything — it is template text that happens to
be chemically fluent. **The gap between 2a and 2b is the signal.** This control does not exist yet
and is the single most informative thing in this plan.

**2c. Specificity.** Fraction of generated rationales that name (i) a concrete atom or group of the
edit, (ii) a direction, (iii) a residue. A sentence with none of the three is generic regardless of
how sensible it reads.

---

## 3. "How much of the reasoning is pocket-dependent?"

Three prompts, same model, same input molecule — the full pocket, another protein's pocket, and no
pocket at all. Pocket-dependence is how much the output moves.

| arm | prompt | what it proves |
|---|---|---|
| **full** | 5 Å table + 5 Å block, the true target | the baseline |
| **swapped** | the SAME ligand against ANOTHER protein's pocket | a model reading the pocket names the swapped residues; a model reciting pretrained target knowledge names the real ones. **Naming the swapped residues is the positive control, not a failure** |
| **ablated (P0)** | no pocket at all | if the prose barely changes, the pocket was decoration |

Measured on each: residue-citation overlap with the prompt, block-only citation rate
(`score_block_uptake.py`), and sentence-level similarity between the full and swapped generations.

**The headline number**: *share of generated rationales whose residue content changes when the
pocket changes.* High = the pocket is being read. Near zero = we have been paying to cofold 11,247
structures to decorate a prompt. Both answers are publishable; only one is comfortable.

A prior ablation at cohort scale already found the wrong pocket costs only 0.013 Tc — prose grounded,
molecules not. This is the generation-side version of that test, and it should be read with the
same suspicion.

---

## 4. The chemist panel — run by agents, but calibrated first

`sensible` and `reasoning` are the two columns no script produces. Running them with agent judges is
the plan, with one precondition.

**The precondition.** A previous agent-judgement round on 613 candidates scored `would_make` at 0.61
but `explanation sound` at **0.08** — the agents agreed about molecules and disagreed about prose,
which is exactly the axis this panel is for. So agent scores are not trusted until calibrated.

**The calibration, which costs nothing new.** There is already a human panel: ChemDFM g2 vs g3, three
blind reviewers, 16 pairs, 48 judgements, side randomised, unblinded 2026-10-16, where humans
preferred g3 **31 to 13**. Run the agent panel on those same 16 pairs under the same contract and
measure agreement with the human verdict. Report that agreement number **next to** every agent-scored
cell in the table. If the agents reproduce the human preference, their M1–M4 scores mean something;
if they do not, the column is reported as uncalibrated and the models go to real chemists.

**The panel itself**: blind, pairwise, side randomised, full contact table + residue block shown, one
judgement per (pair, judge), ≥3 independent judges per pair. Each judgement returns

- `sensible` — would a medicinal chemist make this molecule for this reason?
- `reasoning` — is the stated reason correct AND specific to this edit and this pocket?
- `edit identified` / `attribution ok` — the two diagnostics from the human panel, kept so the
  columns stay comparable
- a one-line justification, which is what gets spot-checked

**Scored blind to which model produced which.** M1 vs M2 is the data-regime comparison, M2 vs M3 is
the one the programme is actually about: *literature rationales versus machine rationales, trained
separately, competing on the same task.*

---

## 5. Order of operations

1. M1 and M2 finish → generate on the 202-prompt eval, the swap eval, and the P0 ablation
2. automatic columns + block uptake (minutes, scripted)
3. the molecule-swap control (2b) — new, needs writing
4. agent panel calibration on the 16 human-scored pairs — **gate**
5. agent panel on M1 vs M2 if the gate passes
6. M3 after the v15 relabelling, M4 after M3; re-run 1–5 unchanged

Nothing in 1–3 depends on a judge, so the table's automatic half is available the day the models
stop. The chemist half waits for the gate, and says so in the cell rather than quietly shipping a
number we have already measured to be unreliable at 0.08.
