# Algorithmic options beyond vanilla LoRA SFT

ML expert memo, 2026-11-13. The agent had no Write tool, so this was relayed as text; the second
half was requested separately and is appended below when it arrives. GPU-hour figures are the
author's estimates for a 14B LoRA on one A100, not measurements, and are labelled as such.

## Ranked summary

1. **Verifier-filtered best-of-N** — targets the 43.4% zero-heavy-atom-delta rate and out-of-band
   samples. ~1 day, ~10 GPU-h.
2. **Computed edit-tag control tokens** — integer-property steerability and a verifiable
   interface. ~2 days, ~25 GPU-h.
3. **Sibling-contrastive margin loss with an SFT anchor** — targets steerability; mergeable with
   (2) into one run. ~3 days, ~50 GPU-h.
4. **Instruction-subset upweighting for M** — matches training to the authored-instruction test.
   ~0.5 day, ~12 GPU-h.
5. **Condition dropout + CFG-style logit mixing** — tests whether the pocket signal can be
   amplified. ~2 days, ~15 GPU-h, high risk.
6. **On-policy RPO/DPO** — rejected = zero-delta / echo / out-of-band generations, chosen = the
   real analogue. ~3 days, ~40 GPU-h.
7. **Sibling-potency preference for R** — weak evaluation path. ~4 days, ~50 GPU-h.
8. **Per-span loss weights** — log the per-span val losses first; free, and decides whether it is
   worth running at all.
9. **Cap rows per input molecule** — modest generalisation gain, no extra compute.
10. **Oversample large-edit pairs** — check the zero-delta rate at T=0.9 first; probably a greedy
    mode-seeking artefact that (1) fixes more cheaply. CONFIRMED: at T=0.9 we see 4.13 distinct
    molecules per input and 78.9% in-band, so this is indeed largely a greedy artefact.

## What dictation does to this list

The reference intents name the changed group in 86.1% of rows, so they largely dictate the edit.
Three consequences:

**Inflated metrics.** TC→reference, residue specificity against reference-cited residues, and any
reranker using reference similarity are all inflated. The only arm beating the any-real-analogue
null is the dictated one, and best-of-5 (0.809 against a 0.848 null) shows selection does not beat
the null either. **No item below may claim a TC→reference gain.** Primary metrics should be: the
zero-delta rate, the in-band rate, direction agreement, flip-rate on the integer axes, residue
specificity at matched k, and every test clustered per input molecule.

**Items that benefit.** The M-side contrastive, tag and upweighting items work *because* the intent
carries the edit. That produces instruction-following, not design skill, and should be described
that way.

**Items it cannot fix.** R is the bottleneck, and its training target is product-leaked prose that
is not predictable from the complex — consistent with R emitting 97 templates over 349 prompts. No
loss over the current sentences gives R a design signal. Only items 2 and 7 touch R at all.

## 1. Verifier-filtered best-of-N

Sample N=8–16 at T≈0.9 and keep a candidate only if it is valid, is not an echo, has a non-zero
heavy-atom delta, sits in the Tanimoto band against the input, has property directions in its own
sentence that match RDKit-computed directions on its own molecule, and cites only residues present
in the table. Rank survivors by self-consistency and diversity (cluster them) — **not** by
reference similarity.

Expected: zero-delta 43.4% → under 10%; in-band 78.9% → over 95%; distinct molecules per input
rises as duplicates are filtered. TC→reference will not move beyond the null.
Cost ~1 day, ~10 GPU-h, reusing the existing 404×5 samples. Risk low.

**Risk: low** — applied at decode time, trained weights unchanged. Dictation does not defeat it:
the direction-agreement check compares the model's own sentence with the model's own molecule
through RDKit and never touches the reference. Rank survivors by clustering and take a
representative of the largest cluster — never the most reference-like one.

## 2. Computed edit-tag control tokens

Supplement the prose intent, do not replace it: the prose stays as the rationale for the reader,
the tags become the control interface. Plain-text tokens, so no embedding resize and no LoRA
complication. Eight axes:

| axis | encoding |
|---|---|
| dHBD, dHBA, dRing, dAromRing, dRotB | exact integer delta, clipped to [-2, +2] |
| dHA | exact integer delta, clipped to [-4, +4] |
| dLogP | sign with a dead zone, abs < 0.3 -> 0 |
| dTPSA | sign with a dead zone, abs < 10 -> 0 |
| dMW | sign with a dead zone, abs < 14 -> 0 |

**Placement:** in the prompt, after the pocket table, as `Requested edit: dHBD=-1 dRing=? ...`.
The response stays `<sentence>\nSMILES: ...`. Each axis is independently masked to `?` with p~0.5
during training, and in ~25% of rows the whole line is masked so the model still works with no
request at all.

**At training** the tags are RDKit deltas between input and analogue — deterministic, no agent
labelling. **At inference there is no target, so the chemist supplies them**: a UI with
dropdowns, a small rule-based parser mapping our six steerability phrases to tags, or an all-`?`
request in which case the model proposes the edit as it does today.

The prose steerability test then becomes a tag test: sample a requested tag set from a different
row of the same target, restrict to feasible inputs (dHBD=-1 only where the input has a donor),
and score satisfaction with RDKit. **Report flip-same rate, satisfaction, validity and in-band
together** — satisfying tags by emitting junk is the obvious cheat — with a shuffled-tag control
at matched width.

**Risk:** the tags are a function of the product, so performance given true tags is dictation
exactly as it is for the reference intents. Report it as controllability, never as design skill.

## 3-4. Sibling-contrastive loss; instruction-subset upweighting

Fold (3) into the (2) run if compute is tight and ablate each with the tag line masked. Run (4)
first regardless — it is the cheapest steerability change and sets the baseline for (2) and (3).

## 5. CFG-style logit mixing — inference only, no training

Confirmed: with `chemdfm_potency_21k` and `chemdfm_potency_21k_blind` both trained on the same
corpus, this needs no new training. Hold one base model with both adapters loaded and two KV
caches; each adapter receives its own prompt, the pocket prompt with the table and the blind
prompt without.

**Exact combination** — work in log-probabilities and renormalise:

    log p_guided(t) = log p_pocket(t) + w * ( log p_pocket(t) - log p_blind(t) )   then softmax

w=0 reproduces the pocket model, w=-1 the blind model. Sweep w in {0, 0.25, 0.5, 1.0, 2.0}; the
w=0 run is a sanity check that must reproduce current outputs token for token under greedy
decoding. **Always apply a plausibility mask** keeping only tokens with
p_pocket(t) >= 0.1 * max p_pocket — without it, amplified tail tokens break SMILES validity almost
immediately. Cost is ~2x per token (one forward pass per adapter); both adapters share a tokenizer
so token ids line up, and the blind adapter must be teacher-forced to the same prefix at the span
switch so the two caches stay aligned.

**Where to apply it — three arms, and the second is the one that matters.** Our shuffle control
says the pocket signal lives in the sentence (own table 1.000 vs random table 0.045, chance 0.044)
and TC->reference says it does not live in the molecule. So:

1. **sentence span only**, w=0 after the `SMILES:` marker — the main sweep
2. **SMILES span only** — cheap, and *the only direct test of whether the molecule can use the
   pocket at all*
3. whole completion — adds little and confounds the other two

**Expected:** sentence-span guidance moves residue specificity modestly, 0.278 -> perhaps 0.30-0.33
at w~0.5-1 then a plateau, and it also moves residues-per-sentence, so specificity must be held at
matched k. Direction agreement and integer-axis flip-rate may move slightly since sentence content
feeds the molecule. Zero-delta and in-band stay roughly flat for sentence-only guidance; for
SMILES-only they stay flat or degrade. Validity falls with w, especially SMILES-only above w~1.
**TC->reference is not a success metric here.**

**The sanity prediction, which is the valuable part.** If SMILES-span guidance moves none of
zero-delta, in-band, direction agreement or flip-rate at any w, then the pocket-conditioned and
blind adapters assign nearly the same distribution over molecule tokens. That is a stronger
statement than "TC->reference is flat": it would mean the molecule head does not use the contact
table, and the table serves only as a source for the sentence. **That result is publishable** — the
pocket is usable for the intent text but not demonstrably usable for the molecule. If only validity
moves, that is a failed amplification and tells us nothing.

**Gating check first, before any sweep:** compare pocket against blind at n=404 on the new primary
metrics, clustered per input. NOTE FOR US: this requires blind generations at n=404, which we do
NOT hold — the blind arm exists only at n=200 over 38 inputs. That is ~40 minutes of one GPU and is
the prerequisite for item 5.

## 6-10

As in the ranked summary: on-policy RPO/DPO with zero-delta/echo/out-of-band generations as
rejected and the real analogue as chosen; sibling-potency preference for R (weak evaluation path);
per-span loss weights (log the per-span val losses first, it is free); capping rows per input
molecule; and oversampling large-edit pairs — **item 10 is now withdrawn**, since the measurement
below shows the zero-delta rate is a greedy artefact that item 1 fixes more cheaply.

## Measured confirmation of item 1 (2026-11-13, free, on samples already held)

| | zero heavy-atom delta |
|---|---|
| greedy, 1 per input (n=389) | **43.4%** of generations |
| sampled, 5 per input at T=0.9 (n=1,927) | 38.2% of generations |
| …but inputs where **all five** samples are zero-delta | **9.4%** |

90.6% of inputs have at least one non-degenerate edit among five samples, so a best-of-N filter
that rejects zero-delta candidates takes the effective rate from 43.4% to 9.4% — the predicted
"under 10%", with no training and no GPU.
