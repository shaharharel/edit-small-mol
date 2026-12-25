# CovalentFormer v9.3 — execution order 02 status

One page. Actual results, open blockers, hardware use, next commands.
Nothing here is a benchmark result. Nothing here is a scientific claim.

## The one-line verdict

The machinery is built and the first real-weight gate passes, on **memorization of
hand-written records**. No generalization result exists. Every inference backend
exercised outside the GPU gates is a deterministic fake or a tiny random-weight
GPT-2. The head-to-head M1 / M2 / M3 comparison has **not** been run.

## Actual results

| What | Result | On what | Not what it shows |
|---|---|---|---|
| M1 one-Adam-step, four-adapter gate | 672/672 intended LoRA tensors changed, 0/579 frozen backbone tensors moved; loss 3.3379 → 2.2543 | real ChemDFM-v2.0-14B, A100-B | M2/M3-R/M3-M still running |
| M3-M real-weight overfit | **exact_recovery 1.0** (threshold 0.8), PASS | same 16 hand-written records, A100-B | memorization, as above |
| M1 real-weight overfit | **16/16 greedy exact product recovery** (threshold 80%); loss 2.9004 → 2.24e-05; structure loss 5.17 → 0; greedy replay after save+reload identical | 16 **hand-written** training-only records (`engine=handwritten`, `HW-*` ids) | memorization on training data. NOT generalization. Rerun on the real panel owed |
| Template | ChatML renders byte-identically under transformers 4.46.3 and 5.9.0; no Alpaca path in the shipped modules | pinned checkpoint | — |
| Field spans | `_structure` mask verified on the real tokenizer; straddling token inside the field; tags and EOS trained exactly once | pinned Qwen2 BPE vocabulary | — |
| Panels | all 7 reconciliation targets reproduce exactly, no count forced: 4,886 papers / 139,360 pair rows / 133,372 structural / 42,737 +G+H / 15,504 G/H/S / 13,465 quantitative over 1,749 episodes | D5K snapshot | 2 of the 7 have no published definition; every admissible reading is reported |
| Splits | 0.7501 / 0.0999 / 0.1501, largest component 50 papers (1.06%), zero parent/product/molecule/directed-pair/rendered-prompt overlap | 4,886 papers, seed 20261222, grouped by paper | PROVISIONAL. Splits are not frozen |
| Baseline replay | `report.md` and `report.json` byte-identical on re-run; Hit@50 **10 / 8 / 4** recounted independently, and again through the model-side path | 48 queries × K=50, three methods | **mode A** (parent only). NOT a head-to-head with goal-conditioned models |
| Prefix stability | direct arms unconditional; chain stable only while `n_plans` fixed; **NOT** stable across 5×10 → 10×10 | measured | `assert_prefix_compatible` raises rather than plotting it |
| Multi-reference scoring | frequent_edit 0.219 ambiguous vs 0.063 single-answer; random_edit reverses (0.063 vs 0.125) | real baseline data | pooling would have averaged this away |
| Edit region E | map coverage **77.2%** (772/1,000), 72.3% with a confident positive; 100% of pairs preserved for the core tasks | 1,000 random real D5K pairs, seed 20261222 | DISABLED by default. **A second ceiling multiplies with the first** — see below |
| Contrastive | **0 eligible of 3,086 screened** (same_paper_campaign 2,874, different_objective 212) | 14,042 episodes, Claude ingest | scoped to that ingest, NOT established for D5K. Retained as evaluation only |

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
- **E is roughly two-fifths usable, not three-quarters.** Map coverage is 77.2%, but
  against the pinned tokenizer **54.5% of atoms (5,844/10,726) share a BPE token with a
  neighbour** and are therefore indistinguishable to a per-atom head. The two ceilings
  multiply: about 42% of atoms are both mapped and separately addressable. A reader who
  sees 77.2% alone will believe E is three times more usable than it is. The core is kept
  independent of E, which section 7 explicitly allows.
- **Salt handling is a cross-cutting weakness**, found independently from two directions:
  71 unresolved salts unscored in E, and 2 of 48 baseline parents dead for the same reason.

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
