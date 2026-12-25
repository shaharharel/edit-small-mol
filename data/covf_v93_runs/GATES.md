# v9.3 model gates — status and evidence paths

Training owner, 2026-12-25. Every PASS below is a measured run on the pinned frozen
ChemDFM-v2.0-14B at `/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B`, on
A100-B, unless the row says CPU. Nothing here is a scientific claim.

**The overfit records are HAND-WRITTEN** (`data/covf_v93_panels/handwritten_overfit_v1.jsonl`,
every row `engine="handwritten"`, `HW-*` paper IDs). They establish that the model can
learn, mask, stop, save, reload and generate. They say nothing about generalization and
the gate must be rerun on the data owner's panel.

| gate | status | evidence | key numbers |
|---|---|---|---|
| Real tokenizer / template (Fix 5) | **PASS** | `r02_probe/probe_backbone.json`, `src/covalentformer_model/RUN_CONFIG.md`, `tests/covalentformer_model/test_tokenizer_real.py` (36 CPU tests) | ChemDFM's own ChatML template; chat_template sha256 `44d5f08f…`, rendered-probe sha256 `73051183…`, **identical under transformers 4.46.3 and 5.9.0**; no Alpaca path (asserted by a test that greps the package); `<\|im_start\|>`=151644, `<\|im_end\|>`=151645, `<\|endoftext\|>`=151643 |
| Span computation verified / replaced | **PASS (defect found)** | `tests/…/test_tokenizer_real.py::test_prefix_counting_mis_spans_the_real_tokenizer`, FAILURE_LEDGER #1 | prefix-counting mis-spans 46/76 adversarial values; offset-mapping spans used instead; straddling-token rule documented in `collate.py` |
| Separators and stopping trained once | **PASS (defect found)** | `r02_probe` decoded span table, FAILURE_LEDGER #2 | `_structure` covers `<hypothesis>`, `</hypothesis><strategy>`, `</strategy><product`, `</product><\|im_end\|>`; `_structure` loss 5.17 → 0.0 in r04 |
| Length report / no truncation | **PASS** | `r01_lengths/length_report.json` | 64 examples, 0 excluded, median 129 / p95 157 / max 168 tokens at pocket_mode=none; over-length examples are refused and logged, never clipped |
| Collation + CPU gate | **PASS** | `tests/covalentformer_model/test_trainer_cpu.py` (17 tests) | loss invariant to padding; masked prompt labels contribute nothing; missing target yields no field entry; shift verified; no cross-example packing; per-field gradient path non-zero; base frozen; only the intended adapter updates; adapter switch restores bit-identical weights; no KV cache or conversation state across queries |
| Four independent adapters | **PASS** | `r03_adapters/adapters_gate.json` | all four arms: 137,625,600 trainable params / 672 tensors / 0.92%; 672/672 intended LoRA tensors changed; **0 of 579 frozen backbone tensors moved**; 0 inactive-adapter tensors moved; probe logits and target losses captured before/after (M1 3.3379→2.2543, M2 1.6598→1.2052, M3-R 1.9354→1.4223, M3-M 2.7278→1.9712) |
| Real-weight overfit, M1 | **PASS** | `r04_overfit_M1/` | **16/16 greedy exact product recovery** (threshold 0.8); parse 1.0, valid 1.0; loss 2.9004 → 2.24e-05; LoRA max\|Δ\| 0.00174–0.00237 over 672 tensors; frozen unmoved; reload replay identical; 619 s, 10.3 s/step, 30.2 GiB |
| Real-weight overfit, M3-M | **PASS** | `r05_overfit_M3-M/` | **16/16 exact recovery**; loss 2.5270 → 1.14e-05; frozen unmoved; reload replay identical; 613 s |
| Real-weight overfit, M2 | **PASS** | `r06_overfit_M2/` (gate JSON pending collection) | **16/16 exact recovery and well-formed plans**; loss 1.9116 → 6.94e-05; per-field final: hypothesis 1.18e-04, strategy 8.37e-05, product 2.13e-05, `_structure` 5.46e-05; sample output carries `<hypothesis>…</hypothesis><strategy>…</strategy><product>…</product><\|im_end\|>` |
| Real-weight overfit, M3-R | **RAN, NOT COLLECTED** | `r07_overfit_M3-R/` on B | gcloud auth expired before collection |
| Resume gate, real weights | **RAN, NOT COLLECTED** | `r08_resume/` on B | passed on CPU bit-identically (below) |
| Resume gate, CPU | **PASS** | `tests/covalentformer_model/test_checkpoint_resume.py` (5 tests) | fresh-process resume matches the uninterrupted control **step for step**: identical sample IDs, loss within 1e-6, grad norm within 1e-6, LR within 1e-12, greedy output identical after reload; refuses a changed template or dataset fingerprint; a partial adapter restore is refused |
| One-to-many stress | **RAN, NOT COLLECTED** | `r09_onetomany/` on B | CPU mechanics verified; grouped vs row-uniform, `realized_exposures()` recorded, sampled (not only greedy) decoding |
| M3 autonomous chain | **RAN, NOT COLLECTED** (command path verified on CPU) | `r10_m3_chain/` on B | handoff properties asserted on CPU: perturbing the decoded plan moves M3-M's input tokens; changing hidden gold product/outcome/provenance leaves them byte-identical; a malformed plan is a failed slot with no fallback. The exact `infer --tasks M3 --adapter-path M3-R=… M3-M=…` command was then run end-to-end on CPU against two saved tiny adapters: both loaded by name, R decoded, all 16 malformed plans accounted as failed slots with no resample and no fallback, `m_input_prompt` recorded per row. So the B command path is sound; only its numbers are uncollected. |

## Collecting the uncollected runs

Needs `gcloud auth login` first (the token expired at ~03:40 local on 2026-12-25).

    gcloud compute ssh ai-gpu-a100-b --zone us-central1-b --project braided-course-312015 \
      --command 'cd /mnt/bescratch/covf_v93_runs && find . -maxdepth 2 \
        \( -name "*.json" -o -name "*.jsonl" -o -name "*.txt" \) \
        -not -path "*/adapter_final/adapter/*" | tar czf /tmp/covf_evidence.tgz -T -'
    gcloud compute scp --zone us-central1-b --project braided-course-312015 \
      ai-gpu-a100-b:/tmp/covf_evidence.tgz /tmp/
    tar xzf /tmp/covf_evidence.tgz -C data/covf_v93_runs/
    PYTHONPATH=src python -m covalentformer_model.cli resume-compare --run-dir data/covf_v93_runs/r08_resume

## Adapters kept on B (checksums only, per the packaging rule)

| run | file | bytes | sha256 |
|---|---|---|---|
| r04_overfit_M1 | `adapter_final/adapter/M1/adapter_model.safetensors` | 550,593,184 | recorded in that run's `MANIFEST.json` on B |
| r05_overfit_M3-M | `adapter_final/adapter/M3-M/adapter_model.safetensors` | 550,593,184 | `a3675f41bafa581337fe8f1e3488bef57a58fe4fb75d2adf47e65b24ae4e9442` |

Each `adapter_final/` also holds `meta.json` (step, adapter name, template ID, data
fingerprint, sampler state, consumed example IDs, config), `trainer_state.pt`
(optimizer / scheduler / RNG) and `MANIFEST.json` with a SHA256 per file.

---

## Update 2026-12-25 — interface contract, real panels, one chain

### What changed in the code

| Change | Why | Evidence |
|---|---|---|
| `cli.py` takes `--config`; `train` subcommand with `--resume`; resolved config echoed and written to `<run_dir>/resolved_config.json` | `bin/covf` dispatches every operation through one config file | verified on CPU against the real 4,026-row train panel: `bin/covf train` steps 0-3, checkpoint at 2 and 4; `bin/covf resume ... ck_step_000002` reproduced the control **bit-identically** (11.7307 / gnorm 0.577, then 11.6601 / 0.465) |
| `op_infer --tasks M3` delegates to `inference.decode_chain` | two chain implementations disagreed on the budget — ours drew 1 greedy plan where the scored profile draws `n_plans` and allocates K round-robin | CPU smoke, 12 real records at 2x2: slot map `(0,0) (1,0) (0,1) (1,1)`, 48/48 slots spent as `plan_malformed` with no backfill, adapter ids stamped `step3` |
| Adapter checkpoint ids stamped with the **training step**, not a content hash | a scored row then names a training step; step 400 cannot be averaged with step 1200 | `adapter_checkpoint_ids` in `infer_M3.json` |
| `load_records` accepts a comma-separated list and the group-structured `ONETOMANY_PANEL.json` | run the real one-to-many groups together with the labelled synthetic imbalance | combined load: 43 rows, 20 prompt groups, max_fanout 4, engines `{claude: 18, gpt: 4, handwritten: 21}` |
| One-to-many report marks every group `corpus` or `synthetic_handwritten`, with `raw_rows_per_reference` and `max_rows_on_one_reference` | the corpus supplied no real imbalance >=3; the sub-gate is neither dropped nor promoted | `repeated_label_imbalance` block in `onetomany_gate.json` |
| `run_gates_v2.sh` runs `python -u` | v1's `gates.log` went 10 minutes without a line while the run was healthy; a reader concludes the job died | ledger #10 |

### Tests

`tests/covalentformer_model/` — **432 passed**. My three files alone: **67 passed** (36
tokenizer + 26 trainer CPU + 5 resume). New this round:

- `MergingStubTokenizer` — a tokenizer-free analogue of the BPE straddle, so the CPU
  suite catches the span defect with no staged assets. `>` merges with the following
  character and a non-space character merges with a following `<`, reproducing `>C` and
  `O<` where Qwen2 produces `>[` and `]</`. The non-space condition is what keeps it
  faithful: Qwen2 does not merge the prompt's trailing newline with the first tag.
- `test_offset_spans_are_right_where_prefix_counting_is_wrong` — asserts BOTH halves:
  prefix counting starts one token late AND loses the value's first character, offset
  mapping covers the whole value. Fails on either implementation being wrong.
- `test_generation_passes_the_trained_eos_not_the_config_value` — spies on
  `model.generate` with `config.eos_token_id` deliberately set to the checkpoint's wrong
  151643, and asserts `eos_token_id == [151645]` and `pad_token_id == 151643` reach it.
- `test_generation_without_explicit_eos_is_visible_not_silent` — the helper must not
  invent an EOS when none was given, so a caller that forgot is detectable rather than
  silently using the stale config value.
- `test_a_malformed_plan_is_a_failed_slot_not_a_fallback` — rewritten. It used to read
  `cli.op_infer`'s source for a string; it now drives `decode_chain` with a scripted
  backend and asserts all 6 slots of a 2x3 are accounted, plan 0's 3 slots are spent with
  **no** generation call, no product is recovered from a failed slot, and the plan that
  entered M is the decoded one.

### Gate status after this round

| Gate | Panel | Status |
|---|---|---|
| Real tokenizer / template | n/a | PASS — `r02_probe/probe_backbone.json` |
| Four independent adapters | n/a | PASS — `r03_adapters/adapters_gate.json`, ALL_PASS |
| Overfit M1 / M3-M / M2 | hand-written | PASS 16/16 — **memorisation of records we wrote**, not a learning claim |
| Overfit M1 / M3-M / M2 / M3-R | **real `overfit_v1.jsonl`** | NOT RUN — r11..r14 in `run_gates_v2.sh`, blocked on gcloud auth |
| Resume vs uninterrupted control | CPU + hand-written | PASS on CPU (bit-identical steps 3,4,5); r08 on B RAN, NOT COLLECTED; r15 on the real panel NOT RUN |
| One-to-many stress | hand-written | r09 RAN, NOT COLLECTED; r16 on real + labelled synthetic NOT RUN |
| M3 autonomous chain | hand-written | command path verified on CPU through `decode_chain`; r10 RAN, NOT COLLECTED; r17 at the scored 5x10 NOT RUN |

### To run everything owed, once `gcloud auth login` is done

```bash
# 1. collect the four stranded v1 runs
gcloud compute ssh ai-gpu-a100-b --zone us-central1-b --project braided-course-312015 \
  --command 'cd /mnt/bescratch/covf_v93_runs && find . -maxdepth 2 \
    \( -name "*.json" -o -name "*.jsonl" -o -name "*.txt" \) \
    -not -path "*/adapter_final/adapter/*" | tar czf /tmp/covf_evidence.tgz -T -'
gcloud compute scp --zone us-central1-b --project braided-course-312015 \
  ai-gpu-a100-b:/tmp/covf_evidence.tgz /tmp/
tar xzf /tmp/covf_evidence.tgz -C data/covf_v93_runs/
PYTHONPATH=src python -m covalentformer_model.cli resume-compare \
  --run-dir data/covf_v93_runs/r08_resume

# 2. push the code and the REAL panels up, then run the v2 gates
gcloud compute scp --recurse --zone us-central1-b --project braided-course-312015 \
  src/covalentformer_model data/covf_v93_panels data/covf_v93_runs/run_gates_v2.sh \
  ai-gpu-a100-b:/tmp/cfm_upload/
gcloud compute ssh ai-gpu-a100-b --zone us-central1-b --project braided-course-312015 \
  --command 'cp -r /tmp/cfm_upload/covalentformer_model ~/edit-small-mol/src/ && \
             cp -r /tmp/cfm_upload/covf_v93_panels /mnt/bescratch/ && \
             cp /tmp/cfm_upload/run_gates_v2.sh /mnt/bescratch/covf_v93_runs/ && \
             cd /mnt/bescratch/covf_v93_runs && \
             nohup bash run_gates_v2.sh > gates_v2.log 2>&1 &'
```

At the measured 10.8 s/step the four real-panel overfit arms are ~11 min each, so
r11..r17 is roughly 1.5 h end to end. `train_log.jsonl` per run is the live signal.

---

## Dev-run shape and the M3-R supervision figure (2026-12-25)

Per the lead's call: **reduced panel, all four arms on the same episodes.** 128 episodes,
capped at the EPISODE level and kept only where all four arms are eligible — otherwise M1
(needs a product) would train on episodes M2 (needs hypothesis, strategy and product) had
to skip, and the arms would not be running the same experiment. Selection is a
deterministic shuffle of the sorted episode ids under seed 20261222, verified identical
across two calls. `data/covf_v93_runs/run_dev.sh`, ~1.5 h per arm, ~6 h sequential.

### What M3-R actually sees — measured on the shared 128-episode panel

`cli train` now emits `target_repetition` beside every result, because the fanout number
is the wrong axis:

| Arm | Distinct targets | Rows | p50 | p90 | p99 | max | Targets answering ≥10 rows | Share of rows on them |
|---|---|---|---|---|---|---|---|---|
| M1 | 900 | 927 | 1 | 1 | 2 | 3 | **0** | 0% |
| M2 | 900 | 927 | 1 | 1 | 2 | 3 | **0** | 0% |
| M3-M | 900 | 927 | 1 | 1 | 2 | 3 | **0** | 0% |
| **M3-R** | **128** | 927 | 4 | 18 | 33 | **76** | **30** | **64.3%** |

M3-R has **7× fewer distinct targets than the other three arms on the same rows**, and
**two thirds of its rows sit on 30 rationales**. The mechanism is visible in the first
column: 128 distinct targets for 128 episodes is exactly one rationale per episode — the
plan is an EPISODE-level label, not a pair-level one, so every pair in an episode shares
it. A plan loss that looks healthy can be fitting one string, and this table goes beside
the result rather than the 98.6%-single-answer fanout. `realized_exposures()` and the
fanout report are written into the same evidence file.

### r11–r14 accumulation, stated as required

The real-panel overfit gates run at **accum 12**, not the 16 the hand-written run used.
With 12 records, accum 16 puts duplicate records inside one optimizer step. **Loss values
are therefore NOT comparable between the hand-written run (accum 16) and the real-panel
run (accum 12), and nothing downstream reads those curves.** The gate's verdict is
pass/fail on greedy exact product recovery, which is unaffected by step composition.

---

## Generation budget: measured, and M2 is the arm that truncates (2026-12-25)

The inference owner flagged that `chemdfm_base` caps `max_new_tokens` at **192**, cut from
the model card's 1024 for run cost, and that a truncated *plan* loses its closing tag,
parses as malformed, and spends all ten of its product slots with no backfill. That is
the right thing to check before a 5×10. Measured it on the real panels with the pinned
tokenizer, counting the rendered completion plus its stop token:

| Panel | Task | n | p50 | p90 | p99 | max | **over 192** |
|---|---|---|---|---|---|---|---|
| `overfit_v1` (gate) | M1 | 12 | 41 | 47 | 49 | 52 | 0 |
| `overfit_v1` (gate) | M3-M | 12 | 41 | 47 | 49 | 52 | 0 |
| `overfit_v1` (gate) | M3-R | 12 | 54 | 68 | 70 | **71** | **0 (0.0%)** |
| `overfit_v1` (gate) | M2 | 12 | 95 | 106 | 107 | 115 | 0 |
| `matched_core_train_v1` | M1 | 4026 | 45 | 71 | 142 | 527 | 19 (0.5%) |
| `matched_core_train_v1` | M3-M | 4026 | 45 | 71 | 142 | 527 | 19 (0.5%) |
| `matched_core_train_v1` | M3-R | 4026 | 74 | 122 | 172 | 200 | 17 (0.4%) |
| **`matched_core_train_v1`** | **M2** | 4026 | 121 | **185** | **247** | **607** | **326 (8.1%)** |

**The planner is fine and M2 is not.** On the gate panel M3-R's gold tops out at 71
tokens, a 2.7× margin under 192, so the plan-truncation risk in r17 is low — the preflight
runs anyway (r16b, M3-R alone at K=5) because gold is a floor, not a ceiling, for what a
model emits. But **M2 on the training corpus exceeds 192 in 8.1% of rows**, p90 185 and
p99 247, because M2 emits hypothesis + strategy + product in one completion and so needs
roughly the sum of what the split arms need.

That matters beyond run cost: **M2 is the joint arm being compared against the M3 chain.**
At a single 192-token budget, roughly one M2 attempt in twelve would be cut and scored as
malformed for a reason that has nothing to do with the model, biasing the headline
comparison against exactly the arm the comparison is about.

So the budget is **per task**, at roughly 3× the gate panel's gold maximum:

| Task | `--max-new-tokens` | Gold max (gate panel) | Gold p99 (corpus) |
|---|---|---|---|
| M1 | 192 | 52 | 142 |
| M3-M | 192 | 52 | 142 |
| M3-R | 256 | 71 | 172 |
| M2 | 384 | 115 | **247** |

Was M1 64 / M3-M 64 / M2 160 / M3-R 128 in `run_gates_v2.sh` — above the gate panel's
gold maxima but with as little as 12 tokens of headroom on M1, which is not enough for a
model that is more verbose than its target. A gate that fails because of our token budget
is a gate that tested our budget.

---

## The row-uniform comparator probes two axes, and M3-M is only one of them (2026-12-25)

Corrected after the lead overruled running the comparator on M3-M alone. Grouped-vs-
row-uniform bites on **two** axes and "the arm where the samplers differ most" has two
answers; I had picked one without naming which. Measured per arm on the shared
128-episode panel (927 rows):

| Arm | Prompt groups | Completions/plan | max_fanout | Distinct targets | Rows/target p90 | Rows/target max |
|---|---|---|---|---|---|---|
| M1 | 221 | 4.19 | 64 | 900 | 1 | 3 |
| M2 | 221 | 4.19 | 64 | 900 | 1 | 3 |
| M3-M | 221 | 4.19 | 64 | 900 | 1 | 3 |
| **M3-R** | 221 | **1.00** | **1** | **128** | **18** | **76** |

Comparator runs: **M3-M for the completion-fanout axis, M3-R for the target-repetition
axis.** M1 and M2 skipped. Each run records `comparator_axis` in its own evidence file so
the pair cannot be read as one control run twice.

**One correction to the premise, in the lead's favour but worth stating:** M3-M is not the
*extreme* of the fanout axis, it is a *representative* of it. On this panel M1, M2 and
M3-M are byte-identical on both axes (4.19 / 64 / max 3). So a fanout result on M3-M
generalises to M1 and M2 rather than being a property of M3-M — which is the stronger
reading, and is why skipping M1 and M2 costs nothing. M3-R is the only arm that differs
from the other three on **either** axis, and it is the inverse on both.

## The truncation preflight is BLOCKING, not advisory

`op_infer` now emits `truncated_by_our_token_budget` with a machine-readable `verdict`,
and `run_gates_v2.sh` **aborts** on `RAISE_MAX_NEW_TOKENS_AND_RERUN` rather than printing
a warning and proceeding. A full 5×10 whose plan failures are mostly our own token budget
would be read as a result about the planner, so the driver refuses to spend it.

Verified end to end on CPU: the randomly-initialised stand-in never emits EOS, so all 24
attempts hit the 192-token cap and the block came out as

```json
{"plans_truncated": 24, "plans_truncated_and_unparseable": 24,
 "slots_spent_by_truncated_plans": 240, "verdict": "RAISE_MAX_NEW_TOKENS_AND_RERUN",
 "action": "24 plan(s) were cut by max_new_tokens and spent 240 product slots. RAISE
            max_new_tokens AND RERUN before reading any number from this run: the planner
            was not given room to finish."}
```

That is the machinery proven, not a measurement of ChemDFM. On real weights the count
should be 0 — gold M3-R on this panel maxes at 71 tokens against a 192 cap — and r16b is
what confirms it rather than assumes it.

---

## Two corrections to the budget work (2026-12-25, from the inference owner)

**1. My direct `decode_*` calls were bypassing the budget resolver.** The per-task budget
lives on `MethodSpec` and is applied by `inference.run_method`; `op_infer` calls
`decode_direct` / `decode_chain` straight, so it would have decoded **every arm at the
profile's single 192** — including M2, which truncates ~8% of gold rows there. Fixed:
`op_infer` resolves `decoding_for_method(base_decoding, spec)` per task, and for the chain
passes the **generator's** budget while `decode_chain` resolves the planner's 256 itself.
`--max-new-tokens` is deliberately NOT passed to any infer run: the number lives beside its
recorded reason and a driver flag could only disagree with it.

Verified on CPU — the planner decoded at **256**, not 192, with
`max_new_tokens_reason` carried into the artifact.

**2. The budget is keyed on the TASK, not the method — and that is what protects the
control.** `M0-HSY` is the frozen control for M2 and runs the **M2 task**. My table gave M2
384 and left M0-HSY at 192, which would have truncated the *control* while the arm it is
compared against ran with room — the same defect I had just found, pointed backwards.

Resolved budgets and fingerprints across all eight methods:

| Method | Task | Budget | Decoding fingerprint |
|---|---|---|---|
| M1 | M1 | 192 | `8159bd8735c141df` |
| M0-Y | M1 | 192 | `8159bd8735c141df` |
| M3 | M3-M | 192 | `8159bd8735c141df` |
| M3-M | M3-M | 192 | `8159bd8735c141df` |
| M3-M-supplied | M3-M | 192 | `8159bd8735c141df` |
| **M2** | **M2** | **384** | **`162583979838de08`** |
| **M0-HSY** | **M2** | **384** | **`162583979838de08`** |
| M3-R | M3-R | 256 | `f3be88bbc45783a2` |

**A control and its arm share a fingerprint by design** — matched arms must differ by their
*prompt*, not by how they were decoded. Three distinct fingerprints across eight methods,
one per task. A control and its arm differing there is a defect upstream of both of us.

**3. The rerun signal is a RATE, not a nonzero count.** Gold corpus lengths run to 527
tokens (M1/M3-M) and 607 (M2), far above their p99s, so even at the raised budgets a few
long rows truncate at the tail. My driver aborted on any unparseable truncation, which
would have refused every real run. `_truncation_verdict` now reports
`plan_truncation_rate` / `product_truncation_rate` against a 1% `tail_rate_threshold` and
emits three verdicts — `OK`, `KNOWN_TAIL` (recorded, expected, proceed) and
`RAISE_MAX_NEW_TOKENS_AND_RERUN` (the budget is shaping the result) — and the driver
proceeds on the first two.

A truncation that still **parsed** is counted but does not trigger: the completion
survived, so our budget did not cost us the attempt. Tested in both directions, plus an
assertion that every method on a task shares that task's budget so the list cannot drift.

---

## Does the M2 parser reject a product-less completion? Measured: yes on the scored path, no on the gate path (2026-12-25)

The lead's question behind `truncated_but_parsed`. Measured rather than argued, with the
complete completion as a negative control so the test is shown able to tell them apart.

| Completion | `decode.parse_completion` (SCORED) | `trainer.parse_fields` (GATE, before fix) |
|---|---|---|
| `<hypothesis>H</hypothesis><strategy>S</strategy><product>CCOc1ccccc1</product>` | `ok=True`, product returned | product returned, `malformed: []` |
| `<hypothesis>H</hypothesis><strategy>S</strategy>` (cut before product) | **`ok=False`, `reason='missing_tag:product'`, `fields={}`** | **`product: None`, `malformed: []`** ← the hole |
| `…<product>CCOc1cc` (cut mid-product) | **`ok=False`, `reason='unclosed_tag:product'`, `fields={}`** | `malformed: ['product: opening tag with no close']` |

**So the inference holds on the scored path and I'll adopt it as the rule.** A product-less
M2 cannot reach scoring as a parsed row: strict policy rejects it *and* returns an **empty**
field dict, so not even the hypothesis and strategy it did produce come back — a partial
record cannot be assembled downstream from a rejected completion. `truncated_but_parsed`
there really does mean the completion survived.

**But the lead's worry was correct about the gate path, which I own.** `trainer.parse_fields`
returned the truncated M2 as a clean partial record with `malformed: []`. No scored number
was at risk — `product_recovery` scores `product=None` as a miss — but the gate's
`parse_rate` would have shown a truncated M2 as *parsed*, which is the same "plausible row
from a step that silently dropped part of its job" one level down.

Fixed: `parse_fields(raw, expected)` takes the **task's** completion fields, because absence
is correct for M1 (no hypothesis) and a failure for M2, and nothing in the raw text says
which. A required field that is absent now lands in `malformed`, and `ok` is set.
`product_recovery` and `plan_quality` take `expected` and report
**`contract_failure_rate` separately from `parse_rate`**, so "it parsed" cannot stand in for
"it answered". Every gate call site passes `TASK_SPECS[task][1]`.

---

## One-to-many gate verified end to end on CPU with the combined panel (2026-12-25)

Last uncovered gate path, run after `load_records` and the report structure changed.
`onetomany --records ONETOMANY_PANEL.json,handwritten_onetomany_v1.jsonl`, M3-M, both
samplers. Report came out correct:

- **10 multi-reference groups: 6 corpus + 4 synthetic**, split and counted separately.
- **Repeated-label imbalance sub-gate: exactly 1 group, `provenance:
  synthetic_handwritten`**, with its row distribution visible (6 rows on one reference,
  1 each on two others). The corpus supplied none at this size and the artifact says so
  rather than the gate silently having nothing to report.
- `references_were_presented`: grouped drew 49 distinct rotation buckets.

Recall is 0.0 throughout because the stand-in is randomly initialised — this verified the
**path and the report**, not any learning.

**One defect found by reading the output rather than the code.** The row-uniform arm's
rotation-bucket count was reported as `0`. Rotation buckets are a `GroupedSampler`
concept and the comparator has no sampler, so the true value is *not applicable* — but a
`0` reads as "no reference was ever presented", the opposite of what it means, on exactly
the arm whose exposure spread is the question being asked. Now a named string pointing at
`per_sampler.row_uniform.per_query_sampled`, with a test that the `or 0` cannot come back.

---

## `truncated_but_parsed` is surprising on a strict run, not routine (2026-12-25)

The inference owner measured what actually parses after a cut, and the result narrows how
my own counter should be read:

| Completion | `strict_tags` | `tags_anywhere` |
|---|---|---|
| cut mid-SMILES | FAIL `unclosed_tag` | FAIL `unclosed_tag` |
| complete, then a cut second answer | FAIL `unclosed_tag` | FAIL `unclosed_tag` |
| cut exactly after the closing tag | **OK** | **OK** |
| complete, then cut trailing prose | FAIL `text_outside_tags` | **OK** |

**The closing tag is the sentinel.** A value cut mid-content loses it and fails under every
policy, so "parsed despite the cut" is positive evidence the answer completed — not an
assumption. My free bucket is genuinely free.

But row four is the catch: under `strict_tags` a complete answer followed by cut-off prose
fails on `text_outside_tags`, so the **only** completion that parses despite a cut is one
where the cut landed exactly after the final closing tag. **A nonzero
`truncated_but_parsed` on a strict run is therefore surprising and more likely a
parse-policy question than a budget one.** Surfaced in the block rather than left to be
subtracted, with `parse_policy` recorded beside it, because the interpretation depends on
the policy and the number alone does not carry it.

The bucket also stops being free if the parser is ever relaxed to recover unclosed output
— the recurring untagged-but-valid-molecule question — because a truncated SMILES would
then score as the model's answer: silently wrong rather than visibly failed. The inference
owner pinned a test that fires if the policy is relaxed, so my driver's abort rule cannot
be quietly invalidated from two files away.

## The artifact, not the return value

`test_the_resolved_budget_reaches_the_ARTIFACT_not_just_the_return_value` runs `op_infer`
end to end on the stand-in and **reads the JSON file**, asserting the planner's resolved
**256** appears there while `chemdfm_base` still says 192, that `max_new_tokens_reason`
travelled with it, and that `resolved_config.json` was written.

**Mutation-tested**: reverting `op_infer` to the raw profile — the bug as it was — fails it
with `assert 192 == 256`. So it tests the call path's effect, not the fix's existence.

This is the fifth instance this week of the code path that *runs* differing from the one
that is *tested*, and the inference owner hit the same shape the same day: their `score()`
attached every caveat to its return value, their tests read that return value, and the
shipped `report.json` has two keys. Both of us tested the object the code produced rather
than the artifact a reader opens.

---

## The two-counter cross-check, run on the stand-in — and it found two defects in MINE (2026-12-25)

Run before the preflight rather than after it, per the lead. One decode of a 2×3 chain
where plan 0 is cut mid-strategy and plan 1 completes; both counters computed over the
*same* attempts and plans.

**Every quantity agreed**: `plans_truncated` 1, `plans_truncated_and_unparseable` 1,
`slots_spent_by_truncated_plans` 3, `products_truncated` 0, plan rate 0.5, and both called
for a rerun. So neither of us was counting a different thing.

**But their block had moved on, and the comparison exposed two real defects in mine:**

**1. My denominator was the scheduled budget.** A slot whose owning plan failed to parse
spends its place in the budget but makes **no generation call**, so it cannot possibly have
been truncated — counting it dilutes the rate. Their measurement: on a 5×10 with one plan
in five malformed, 40 of 200 scheduled slots never generated, and 2 truncations read as
**1.0% over 200 (inside a 1% threshold) versus 1.2% over 160 (outside it)**. The
denominator alone flips the verdict. Mine now counts only attempts that called the
backend, and reports `attempts_scheduled` and `attempts_that_called_the_backend`
separately so the two cannot be confused.

**2. My single 1% rule is wrong on a gate panel.** A rate rule and a small panel do not
mix. On the 12-record panel gold tops out at 71 tokens against a 256 cap, so **one**
truncation is an anomaly rather than a tail — and 1 in 12 is 8.3%, which a 1% rule catches
only by accident, while 1 in 12 on a 200-row panel slips under it. Adopted their two
regimes: **zero tolerance at or below `GATE_PANEL_MAX_QUERIES` (16), the 1% rate above it.**
Concretely my preflight runs on 12 records, so the correct rule there is zero tolerance,
and at 10 plans per record my old rule would have returned `KNOWN_TAIL` on a real
truncation (1/120 = 0.83%) and proceeded.

My block now also carries a top-level `abort` boolean matching theirs, so the two are
comparable on the **decision** and not only on the counts, and the test asserts
`mine['abort'] is theirs['abort']` across all three regimes.

**This is the cross-check paying for itself before a single GPU second.** Both defects were
mine, both would have produced a plausible verdict, and neither was visible from inside my
own file — the counts were right and the *rule over them* was wrong.

### Same denominator defect, found independently on both sides

The inference owner checked their denominator the same hour I checked mine, without
either of us seeing the other's fix, and **both were over the scheduled budget**. Their
measurement and mine agree to the digit: on a 5×10 with one plan in five malformed, 40 of
200 slots never generate, and 2 truncations read **1.0% over 200 (OK) versus 1.2% over 160
(ABORT)** — at exactly the threshold the coordinator set. Both now count slots that called
the backend, with the scheduled figure reported beside it.

Worth recording that two independent implementations made the *same* wrong choice: the
scheduled budget is the obvious denominator because it is the one scoring uses. Scoring
asks "did this method answer", for which every scheduled slot counts; truncation asks a
different question and takes a different denominator. Nothing about either number says so,
which is why both of us had to be told by the other.

### Zero out of zero is not a pass — adopted, with a negative control

Their further find: a run where **every** plan failed reported a clean zero truncations.
Mine had the identical hole — `verdict: OK` on a run that generated nothing, which reads as
"nothing was truncated" when the truth is "nothing was generated". Adopted their
`NOT_EXAMINABLE` as a distinct verdict with `not_examinable: true` and an action line
ending **THIS IS NOT A PASS**.

The negative control matters and is asserted in the cross-check: a *genuine* 0 of 160
still reads `OK`. Otherwise the fix is just a gate nothing can pass — which is the same
mistake as the abort-on-any-truncation rule from earlier today, and the reason it is
tested in both directions.

### The cross-check would have broken on the arm most likely to be added

The inference owner checked what their block emits for a **direct** arm: no `plans` key at
all — present only for the chain. My cross-check read `theirs['plans']['verdict']`, so it
passed on M3 and would have raised `KeyError` the moment M2 joined it. **M2 is the arm most
likely to be added**, being the one truncating 8% of gold rows at 192. Drift arriving
through a key that was never there rather than one that changed.

Mine had the same omission from the other side: on a direct arm my block reported
`plans_truncated: 0, plan_truncation_rate: 0.0` — **a measured zero for a stage that does
not exist.**

Three states now, in both blocks, none permitted to collapse into another:

| State | Meaning | Is it a pass? |
|---|---|---|
| `not_applicable` | a direct arm has no planning stage | by design, not a measurement |
| `not_examinable` | a chain whose plans all died generated nothing | **no** — absence of evidence |
| measured zero | plans ran, none truncated | yes, a genuine pass |

A chain with dead plans must not claim the direct arm's exemption, or the failure
disappears into a shrug. Asserted in both directions, and the cross-check now runs M1 and
M2 as well as the chain.

**One assertion of mine was wrong and the code was right:** I first asserted the three
states were three distinct `plans_state` values. They are not — they are distinguished by a
**pair** of fields on different axes. `plans_state` says whether a planning stage exists;
`verdict` says whether its products were examinable. The dead chain and the clean chain
both have `plans_state: measured`, because plans really were drawn in both, and are told
apart by `NOT_EXAMINABLE`. Asserting one field would have forced two axes into one value —
the very collapse the states exist to prevent.

### The limit of the cross-check, recorded

From the inference owner, and it should stay attached to every number this produced:
**two implementations converging is evidence of agreement, not of correctness.** We agreed
on the wrong denominator for several hours. What settled it was reasoning about *which
question the number answers*, not the comparison. Same caution as the standing one in this
project — agreement between Claude extractors is not evidence about human extractors.

What the cross-check is genuinely good for is the thing neither of us could do alone:
produce the same number from different code and notice when they differ. It is a detector
of divergence, not a proof of either side.

### A rate of zero against a threshold reads as a pass

The inference owner's two-axis follow-up found that their 0/0 case rendered word for word
like a genuine 0 of 160. **Mine had the same shape on the product axis:** with nothing
examinable it reported `product_truncation_rate: 0.0` against `tail_rate_threshold: 0.01`
— and anything reading the rate rather than the verdict sees `0.0 < 0.01` and concludes a
pass, even though `verdict` said `NOT_EXAMINABLE` two fields away.

Fixed the same way: the rate is **`None`, never `0.0`**, when nothing was measured, with
`product_truncation_rate_is_unmeasured` stating it outright, and the threshold shown only
for an axis that was actually rated.

| Case | verdict | prod rate | threshold | abort |
|---|---|---|---|---|
| chain, plans drawn, no product examinable | `NOT_EXAMINABLE` | `None` | `0.01` | `False` |
| nothing rated on either axis | `NOT_EXAMINABLE` | `None` | `None` | `False` |
| genuine clean run | `OK` | `0.0` | `0.01` | `False` |

**Correction to my own first draft of this table**, made within the minute and left visible
rather than rewritten: I wrote `threshold: None` for the first row. It is `0.01`, because
in that case five plans *were* drawn and the plan axis *was* rated — the threshold really
did apply to something. The threshold goes `None` only when neither axis was rated. I
asserted a value I had not re-read, in a table about numbers that mislead, which is the
fourth instance today and the only one I committed before catching.

**`abort` stays `False` in both.** Nothing to examine is *unknown*, not a failure, and
conflating those makes a gate nothing can pass — the same mistake as this morning's
abort-on-any-truncation rule. The `verdict` and `not_examinable` carry the problem; the
abort flag carries only "stop the run". Both directions asserted, including the negative
control that a genuine clean run keeps a real rate and a real threshold.

This is the third time today a number was correct as a value and wrong as a statement —
after the rotation-bucket `0` and the direct arm's `plan_truncation_rate: 0.0`. All three
were found by reading the artifact as a reader would, not by any test.

### The rule, stated once instead of per axis

Checking the correction above found a fourth instance in the same function: with no plans
drawn, `plan_truncation_rate` still printed `0.0`. Each of these was fixed where it was
found, which is why there were four of them.

**One rule, applied to both axes: a rate whose denominator is zero is `None`, never
`0.0`.** Plus `*_is_unmeasured` flags stating it outright, and the threshold shown only
when at least one axis was rated.

| Case | plan rate | product rate | threshold |
|---|---|---|---|
| neither axis rated | `None` | `None` | `None` |
| genuine clean run | `0.0` | `0.0` | `0.01` |

Spelling the rule per-axis is what produced four separate instances of one defect in a
single day — the rotation-bucket `0`, the direct arm's plan rate, the unexaminable product
rate, and the undrawn-plans rate. The general form is worth keeping: **a value computed
from nothing is not a measurement of zero, and the only durable fix is one rule rather
than four patches.**

### The rule's scope: zero TRIALS, not zero content — and two more sites, one of them the gate's own verdict

The inference owner nearly shipped a wrong change by applying our shared rule one site too
far: they dropped empty plans from a disclosure denominator, reasoning as we both had
about never-generated slots. **An empty plan handed to a generator is a real trial with a
real outcome** — the generator was given nothing and genuinely did not leak. Dropping those
would *overstate* the leak rate by discarding precisely the honest non-leaks. A test named
for the decision caught it.

So the rule is about **zero trials, not zero examinable content.** Auditing my own sites
against that scope found two more, and the first is the gate's own pass/fail metric:

| Site | Before | After |
|---|---|---|
| `product_recovery([])` | `exact_recovery: 0.0` | `None` + `vacuous: true` |
| `plan_quality([])` | `hypothesis_rate: 0.0` | `None` + `vacuous: true` |

`max(1, len(gens))` was fabricating the denominator. **`exact_recovery` IS the overfit
gate's threshold metric**, so a run that generated nothing read as "the model recovered
nothing" rather than "nothing was generated" — a FAIL for the wrong reason, sending the
next reader to look at the model instead of at the empty run.

The gate now has a third state. `GATE_not_examinable` is reported, `PASS` is `False`
without comparing `None` to a threshold (which would raise), and the console prints:

```
[overfit] NOT EXAMINABLE: no generations were produced, so exact_recovery is
unmeasured. This is NOT a pass and NOT a fail -- look at the run, not at the model.
```

**Both directions asserted**, because converting a real zero to `None` erases evidence as
surely as a fabricated zero invents it:

- zero trials → `exact_recovery: None`, `vacuous: true`
- two generations that both failed → `exact_recovery: 0.0`, `contract_failure_rate: 1.0`
- one truncated M2 attempt → a trial, keeps its `0.0`

**Running total: six instances of one defect across two owners in a day**, every one found
by the other person or by applying their finding to a new site, and one *false* positive
caught only by a test whose name recorded a decision. The durable lesson is not the rule —
it is that the rule has a boundary, and the boundary is "did a trial happen", which no
amount of staring at a zero will tell you.

**Caveat on that total, before anyone quotes it** (the inference owner's correction to my
framing, accepted): all six were in code written *today*, under time pressure, by two
people handing each other sharpened versions of the same idea. "None were found by our own
test suites" is true and misleading — a suite catches regressions in settled code and none
of this was settled. The honest claim is narrower: **the cross-check found defects in new
code faster than either owner could alone.** That is a claim about velocity and
independence, not about tests being useless, and the stronger version argues for writing
fewer tests, which is wrong.

What the six genuinely have in common is better than a count: **every one was a
presentation defect — arithmetically correct, semantically wrong. Not one was a calculation
error.** Tests check calculations well and presentation badly, which is why they were
quiet, and why each fix was a sentence in the artifact rather than a changed number.

### `PASS: False` let an absent result impersonate a real failure

The inference owner found their `prefix_stability` returning `stable: False` for two empty
streams — collapsing into the same value as a deliberate finding they ship on purpose
(the chain is genuinely not prefix-stable across a change of `n_plans`). **My `PASS` field
had the identical collapse**, one commit after I added `GATE_not_examinable` beside it: a
run that generated nothing still reported `PASS: False`, the same value as a model that
genuinely missed the threshold.

Theirs could fabricate a finding about the architecture; mine could fabricate a failure of
the model. Same defect, opposite signs — and in my case I had *just* added the field that
records the distinction and still left the headline value collapsed, because I fixed the
metric and not the verdict computed from it.

`PASS` is now `None` when nothing was examinable. Three states a reader or a consumer can
tell apart:

| | `PASS` | `GATE_not_examinable` |
|---|---|---|
| gate passed | `True` | `False` |
| model missed the threshold | `False` | `False` |
| nothing was generated | `None` | `True` |

The driver does not read `PASS`, so nothing downstream breaks; a consumer treating `None`
as falsy still fails safe, and one that checks can now distinguish.

## Two framings that belong in the artifact, in words

The coordinator asked for both of these to be stated here rather than left for a reader to
infer from a number. Each is a case where the figure is correct and reads wrong alone.

**Equal epochs is what produced unequal steps.** The sampler comparison ran 221 grouped
units against 927 row-uniform rows at the same accumulation, which is **six optimizer
steps against twenty-eight** — a comparison of step counts wearing a sampler's name. The
budget looked matched on the axis someone chose to equalize. Steps, effective batch and
the LR schedule are now set once from `--steps` and shared, so selection is the only
difference.

**The supervised-token difference is a consequence of selection, not a budget mismatch.**
A matched pair still reports different supervised-token totals (2547 vs 2306 on the CPU
check) because the examples each sampler chose differ in length. Without this sentence the
next reader sees two unequal numbers under a heading that claims a match, and discounts
the result for a mismatch that is not there.

**Why a uniform row count can hide a non-uniform effect.** The connectivity exclusion
removes 2.9% of rows from every arm — a figure that looks reassuringly uniform and is. But
M3-R carries **128 distinct targets over 927 rows** where M1, M2 and M3-M each carry ~900
with at most 3 rows apiece, so **any episode-level operation hits M3-R about 7× harder per
unit than the other three.** Measured here: M3-R loses 17 of 512 distinct targets (3.3%)
against 2.9% elsewhere, which is small only because this particular exclusion turns out to
be pair-level — an episode loses rows rather than vanishing. The generalisation is the
point: the row count is uniform, the structural cost is not, and the row count alone will
never tell a reader that. Per-arm counts are therefore reported separately for anything
episode-level, not only for exclusions.

## Arm M0 cannot be served by the baselines panel, and the reason is the populations

The frozen-ChemDFM baseline runs **2,400 attempts = 48 records × 50** on the baselines
panel — the same 48 that gave DrugAssist 1-of-48. Arm M0 is **16 dev queries × 50 = 800
attempts**. Same frozen backbone, different populations, so one cannot stand in for the
other whatever the prompts say. Wired up on the strength of "it is the same frozen
backbone", the control in the matched table would have been scored on a different query set
from the three trained arms beside it — **and every arm would still have had a number.**

The workable version is one load emitting two separately-written streams, which is better
than two loads because it cannot drift between them. Conditions are recorded in
`M0_PROMPT_CONTRACT.json` so they can be checked rather than inferred:

| | check | on mismatch |
|---|---|---|
| prompt bytes | 32 per-row sha256 + aggregate `60ec2074…` | different control; M0 runs here |
| decoding | resolved config per method, recorded | same |
| dtype | **realized**, not requested | same |

**The trap named in that file:** M0-Y resolves to `max_new_tokens` 192 and **M0-HSY to
384**, because M0-HSY runs the M2 task and M2 exceeds 192 in 8.1% of gold corpus rows. A
run applying a flat 192 to both truncates the M0-HSY stream relative to my arm **while
still producing a number for every query.** This is the defect I already shipped once — a
budget keyed on the METHOD instead of the TASK — so it is named in the contract rather than
left to be rediscovered by whoever reads the table.

## Two step points, and the operating point is above both

The sampler smoke runs **both 6 and 28 steps**, not one. 28 matches row-uniform's natural
epoch on this panel and makes grouped cycle ~4×; 6 matches grouped's and truncates
row-uniform to a fifth of its rows. **Picking either hands one sampler its best case and
calls the result a sampler comparison** — a choice wearing a measurement's clothes. 6 is a
fifth of 28, so both points cost ~1.2× one run, and after r09 (two samplers byte-equal at
0.9167) a single point is especially unsafe.

Stated before the numbers exist, so the reading is not chosen after seeing them:

| outcome | reading |
|---|---|
| same ranking at both | robust to the budget choice — stronger than either point alone supports |
| ranking flips | "which sampler is better" is **ill-posed at a single budget**. That is the finding, not a failed experiment |
| identical at both | still underpowered, per r09. **Not** "no effect" |

**Neither point is the operating point.** The real runs are 512 episodes / accum 16 / 3
epochs = **169 grouped steps**, where both samplers repeat. 6 and 28 sit below that region
on both samplers, so nothing in the smoke settles the sampler question for the 512-episode
run. If the two points disagree, that argues for measuring the curve at the real budget,
not for extrapolating from either end.

### A dormant instance of the same trap, found while checking that 169

On the post-exclusion 512-episode panel:

| sampler | units/epoch | accum 16 × 3 epochs |
|---|---|---|
| grouped | 906 | **169 steps** |
| row_uniform | 3,911 | **733 steps** |

Stage 3 is safe **only because every arm in it runs `--sampler grouped`**. Adding a
row-uniform comparator there while keeping `--epochs 3` would recreate the exact defect
item 3 exists to fix — **169 steps against 733, a 4.3× mismatch** — at the real budget
rather than the smoke budget. The trap is not in any current run; it is in the *shape of
the specification*, which still measures work in epochs. Recorded in the launcher at the
point of use, because the next person to add a comparator there will be reaching for
`--epochs`, not reading this file.


## My salt/defect split was wrong in the same direction theirs had been

The data owner supplied the connectivity lists with a recommendation: **exclude on the
product, flag the parent.** The product is the supervision target, so a disconnected
product trains the model to emit exactly what `accept_generated` always rejects. The
parent is an input the model is handed, and `accept_generated` is a generation-side rule;
their decisive case is `doc_16427`, a salt parent with **ten clean references**, which a
naive "disconnected → exclude" rule would have dropped for an input property. Excluding
both sides costs ~287 of 4,610 rows (6.2%) to buy nothing. Adopted as recommended.

Cross-checking my own derivation against their lists produced the useful result:

| | mine | theirs | agree |
|---|---|---|---|
| **which rows** (148 corpus-wide) | 148 | 148 | **yes, exactly** |
| **the salt/defect label** | 87 / 28 | 114 / 1 | **no — 31 rows** |

**Membership agreed perfectly and the labels did not.** My split keyed on "second-largest
fragment ≤ 6 heavy atoms", so a 7-heavy-atom counterion sitting beside a 43-atom drug came
back as a *multi-fragment extraction defect*. It is not; it is a published salt.

The part worth recording is that **this is the same error, in the same direction, as the
one they had already found and fixed in their own classifier** — they called 8 formate
solvates likely defects because RDKit's `SaltRemover` ships 15 definitions and formic acid
is not among them, and rebuilding from the panel's actual fragment vocabulary took the
genuine defect surface from 22 records to 4. Two independent implementations, the same
over-calling of defects, because **a size threshold cannot distinguish a published
counterion from a broken extraction.** Only the vocabulary can.

So the classification is now **consumed from their artifact, never recomputed**, with a
test pinning that no heavy-atom cutoff creeps back in. What survives of my implementation
is the half that was worth having: an independent **membership** cross-check, which agrees
148/148 and is reported per panel.

I had already sent the 28 to the data owner as evidence their detector "fires on real
corpus data". It does not — the real product-side defect count is **1** on the training
panel. Retracted to them directly. The number was wrong in the direction that would have
made their defect surface look seven times larger than it is, which is the direction that
wastes their time, and I had quoted it to them as support.

### The contested formate call cannot move the training population

The coordinator flagged that the salt/defect boundary is now **contested** — the data
owner's reclassification makes formic acid a counterion, the inference owner's classifier
still calls it substantive — and told both not to settle it by one adopting the other's
list. Since I had just adopted the data owner's lists, I checked whether that put me on a
side of an unsettled question. **It does not, for two independent reasons, and the second
holds even if the first stops being true.**

| panel | excluded | formate-bearing |
|---|---|---|
| `matched_core_train_v1` | 115 | **0** |
| `matched_core_dev_v1` | 33 | 8 |

1. **The disputed rows are not on the training panel at all.** All 8 formate cases sit on
   the dev panel. The matched training comparison is untouched by the judgement either way.
2. **Membership is decided by `n_fragments > 1`, which the judgement does not move.** A
   formate solvate is a disconnected product under both readings; the dispute is over what
   to *call* the second fragment, not over whether there is one. So the contested call
   moves the reported salt/defect **breakdown** and never the set of rows trained on.

This is worth stating because it is the opposite of the usual situation: a disagreement
that looks like it should block a dependent run and provably cannot. **Reporting it as
"unaffected" without the second reason would have been luck rather than an argument** — if
a formate row later appears on the training panel, point 1 fails and point 2 still holds.

Nothing here resolves the dispute, and this file takes no position on it. The reported
breakdown for the dev panel should be read as provisional until they produce the criterion
the coordinator asked for.

### My mechanical staleness rule has a ~100% false-positive rate — withdrawn

I proposed flagging **"any artifact whose generator has been edited since it was last
written"** as a mechanical check. The coordinator ran it. It flags **472 of 472** artifacts
under `data/baselines` and **37 of 37** under `data/covf_v93_runs`, including vendored
tokenizer files (`vocab.json`, `special_tokens_map.json`) that no generator of ours ever
wrote.

**A detector with a ~100% false-positive rate is indistinguishable from no detector** —
the same shape as a rate computed from nothing, this time arriving in a staleness check.
**Timestamps say when a file was touched; they never say whether the output contract
moved.** Withdrawn as a gate; worth running by hand once, which is how the real finding
(12 of 17 panel artifacts older than `panels.py`) was obtained.

Worth noting what I did wrong, because it is not the rule's content: **I proposed a
detector confidently without measuring its false-positive rate**, in the same message where
I was flagging someone else's unmeasured claim. The rule sounded mechanical, which is
exactly the property that made it feel like it needed no measurement.

**The implementable version is narrow and is what caught the first instance: a key-set test
per consumed artifact, naming its consumer.** `DEV_QUERIES.json` was found by a `KeyError`
on a key the stale artifact lacked. `CONNECTIVITY.json` had no such test, and this
consumption is deliberately narrow enough not to notice a missing field — which is why the
staleness was invisible from here and was found only by going looking after a message
claimed the field existed.

`test_connectivity_artifact_carries_the_keys_THIS_consumer_reads` now asserts the key set
for `CONNECTIVITY.json`, **names `derive_connectivity_exclusions` as the consumer and the
exact fields it reads**, and says in the docstring that widening the consumption means
widening the assertion. A key set is only a contract while it matches what someone actually
depends on. Mutation-tested — dropping either list key, dropping `reason` from a row, or
injecting an unknown reason value each fail it; the last matters because an unrecognised
reason would otherwise vanish from the salt/defect split silently rather than raising.

**The scoring cascade does not reach my arms, verified rather than assumed.**
`sampling.canonical_product` keys on the whole canonical SMILES with no fragment selection
of any kind, so the tartrate defect (the corrected cascade still picking tartaric acid as
the molecule) cannot move my distinct-product counts. Doubly so, since disconnected
products are excluded from the training population before they reach a count.

### The regeneration landed, and an audit of their rule — with one correction to my own credit

`CONNECTIVITY.json` was regenerated while this was being written: **148/148 excluded rows
now carry `counterion_fragments` and `unrecognised_fragments`**, and the first rows visible
are tartrate salts with tartaric acid named as the counterion and the drug as unrecognised.
The consumer-named key-set test passes; membership still agrees 148/148 on both panels and
the 114/1 split is unchanged.

Their published fragments make their criterion independently auditable, so it was audited:

| check | result |
|---|---|
| **salt iff exactly one unrecognised fragment** | **148/148, zero violations** |
| rows where the counterion is LARGER than the drug | **0** |

**That second number corrects something in my favour that I should not keep.** The
coordinator credited my retraction with a stronger reason than I had given — not "my
number was too low" but "a number cannot do this" — on the strength of the tartrate case,
where tartaric acid at 10 heavy atoms beats ethoxybenzene at 8 and **inverts the ordering,
so no cutoff whatsoever would classify it.**

That is true in general and **it is not demonstrated on this panel.** Zero of my 148
excluded rows have a counterion larger than its drug, so a correctly-tuned size threshold
would have labelled every one of them right. My 31 mislabels were all the "cutoff set too
low" kind. The inverted case that proves a size rule *cannot* work lives on the evaluator's
path, not in my exclusion set.

So the honest version: **a size rule is the wrong instrument, and my own error was not the
evidence for that.** I take the weaker reason for my retraction and the stronger claim
stands on the inference owner's tartrate finding, which earned it. Recording this because
the upgrade arrived unprompted and in my favour, and an unexamined credit is still an
unmeasured claim.

### The key-set test earned itself within the hour

The consumer-named test for `CONNECTIVITY.json` was written at ~14:30 and fired the same
hour, on a real contract change: the reason vocabulary moved from
`{salt_or_counterion, multiple_substantive_fragments}` to
`{formulation_artifact, extraction_or_encoding_error}`.

My consumer read those names with `.get(..., 0)` defaults. Under the new vocabulary it
reported:

```
excluded=115  salt=0  defect=0
```

**Membership stayed exactly right and both named counts silently became zero.** A reader
meeting "115 excluded, 0 salt, 0 defect" has no way to tell that from a measurement — it
says the pipeline excluded 115 products and none of them were salts, which is both false
and the precise opposite of the truth (114 of 115 are). The breakdown was not wrong by an
arithmetic error; **it was a vocabulary mismatch wearing a measured zero**, which is the
family this repo keeps finding, arriving this time through a dependency rather than
through my own code.

Fixed by making the mapping explicit and **raising on an unmapped reason** rather than
defaulting it. Mutation-tested: injecting `a_third_vocabulary_nobody_told_us_about` fires
the guard. `reason_counts` and `reason_vocabulary_seen` are now reported verbatim beside
the named buckets, so the buckets can be checked against the source rather than trusted,
and the test asserts the buckets account for **every** excluded row — which is what makes a
future silent-zero impossible rather than merely unlikely.

Split restored and unchanged from the original measurement: **114 salt / 1 defect on
train, 33 / 0 on dev.**

The general lesson is narrower than "test your artifacts". It is that **a consumer reading
a vocabulary by name must fail closed**, because the failure mode of reading by name is not
an error, it is a zero — and a zero is the one wrong answer that looks like a result.

### The prompt contract verified on B: one check, three claims

Computed the 32-prompt M0 aggregate **on A100-B**, under transformers **5.9.0**, using the
**real 14B checkpoint's own tokenizer** — against the local value computed under **4.46.3**
with the pinned tokenizer copy.

```
local  (4.46.3, pinned copy)  60ec20748add519b77cdc2644b1c689d47fe1a2bf139c2722e1d7fb0fa4a1124
A100-B (5.9.0, real ckpt)     60ec20748add519b77cdc2644b1c689d47fe1a2bf139c2722e1d7fb0fa4a1124
```

**Identical.** Three things this settles that were previously assumed:

1. **R01's claim that the official ChatML render holds byte-identically on 5.9.0 as on
   4.46.3.** That claim is mine, so it needed checking by a run and not by its author —
   the asymmetry that has caught every other instance this week.
2. **That the pinned tokenizer copy is faithful to the real checkpoint's.** Every gate in
   this repo has implicitly relied on it; none of them tested it.
3. **That condition 1 of the M0 contract is satisfiable across environments** — a control
   produced by a separate process on a different transformers version is *checkable*, not
   merely hoped for.

Point 3 is the evidence for the scheduling argument rather than a restatement of it. *A
verified condition is strictly more useful than a shared resource, because it survives the
resource being unavailable* — and it also survives the resource being **wrong**, which
co-location does not. One shared process would have produced two streams that agreed with
each other whether or not either matched the contract.

### RETRACTED as an incident: the path I called empty does not exist

~~I reported that `/mnt/bescratch/_lm_ckpt/ChemDFM-v2.0-14B` has zero shards and that my
launcher's `config.json` check "would have passed" on it.~~ **Both halves are wrong, and
the second is impossible:** a `config.json` check cannot pass on a path that does not
exist, because there is no file to find. The coordinator could not reproduce it because
there is nothing to reproduce — both real copies are complete at six shards.

**How I produced the zero, reproduced exactly:**

```
$ ls /mnt/bescratch/_lm_ckpt/ChemDFM-v2.0-14B/*.safetensors 2>/dev/null | wc -l
0
$ ls /mnt/bescratch/_lm_ckpt/ChemDFM-v2.0-14B/*.safetensors
ls: cannot access '...': No such file or directory          (exit 2)
```

**My own `2>/dev/null` converted "that path does not exist" into "0 shards", and I read the
zero as a measurement.** It is the day's sentence in my own command line — a suppressed
error becoming a confident number — and I wrote it while reporting the same family in four
other places. Suppressing stderr to keep output tidy is exactly a defaulted read: it cannot
distinguish *empty* from *absent*, and only one of those is a count.

**And the path was CONSTRUCTED, not copied.** I was sent
`/mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B` twice. I took the directory from that
message, appended the model name I already knew from my dispatch path, and **dropped the
`OpenDFM__` vendor prefix** — pattern-matching on the model rather than copying the string.
The coordinator asked which of these it was because the template version recurs: the same
construction applied to the other staged model gives `Qwen3-8B`, where the real directory
is `Qwen__Qwen3-8B`. So the template is the defect, and it is live for the next model, not
just for this one.

**What stands and what does not.** `require_checkpoint` stays: verifying against the
index's own `weight_map` plus the byte total catches a **truncated or still-downloading
shard**, which `config.json` genuinely cannot see. But it is now labelled a **reasoned
precaution, not an observed incident**, and its citation is the baselines owner's real one
— `hf download --include` exiting 0 having fetched 5 MB and none of six shards. That is the
measured version of what I hypothesised.

A measured defect and a hypothesised one are both worth fixing and are not interchangeable
in a record. The precedent is my own withdrawn staleness rule, one section above.

### Why require_checkpoint exists (reasoned, not observed)

Both staged copies are complete: `_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B` and
`_lm_checkpoints_baselines/ChemDFM-v2.0-14B`, six shards each. The check guards a hazard
that is real on other grounds — a partial download leaves `config.json` present and shards
missing or truncated, and `config.json` cannot see either.

`require_checkpoint` now verifies against the index's own `weight_map` (the only thing that
knows how many shards there should be) **and** the byte total, catching a truncated or
still-downloading shard as well as a missing one. Mutation-tested against a
config-present/shards-absent directory: blocked, with the reason named. Verified on B:
**6/6 shards, 29.5 GB, index-consistent.**

### RETRACTED: the stamp was never stale — I reimplemented the producer's hash

~~Reported `USABLE_PROVENANCE_STALE` on the strength of a recomputed source hash.~~ The
stamp is correct. `panels.dev_query_inputs` stamps **`json.dumps(dev, sort_keys=True)`** —
sorted keys, default separators — and I hashed **the file's raw bytes**, which is a
different quantity the stamp never claimed.

```
stamp on file                                   4d328699e4c88fcff6da6cf5
re-derived via panels.dev_query_inputs          4d328699e4c88fcff6da6cf5   MATCH
raw file bytes (my method)                      4fe5f0bed0b7361653451693   different quantity
```

**Two owners reached that same false conclusion independently today**, which is exactly
what a reimplemented hash is for. The coordinator tried raw bytes, canonical-compact and
queries-only before calling the producer's own function. Mine was worse in one respect:
**it was about to be written into a verdict the run records**, so a false staleness would
have travelled.

`verify_projection` now **re-derives through `panels.dev_query_inputs`** rather than
reimplementing the hash, and reports `stamp_convention` so the comparison is inspectable. A
hash stamp is only checkable if its convention travels with it. Current verdict: **`OK`**.

A fourth state was added at the same time, because the failure mode of calling someone
else's function is an exception, not a mismatch: **`USABLE_STAMP_UNCHECKABLE`**, with
`source_stamp_matches: None`. **Unknown is not unequal** — the same distinction as
`NOT_EXAMINABLE` against a real fail, and the fifth costume of the defaulted-return
sentence if it had been left to raise into a `False`. Tested by patching the producer to
throw.

### The verdict machinery, which was sound — two verdicts, not one

Taking the coordinator's advice to assert the stamp **in the consumer** rather than trust
the publisher's test (which compares two fresh computations and never reads the published
file, so it would pass unchanged if the shipped artifact were stale). Measured within the
hour of their by-hand check:

```
recomputed source sha256 : 4fe5f0bed0b73616…
stamped   source sha256 : 4d328699e4c88fcf…   MISMATCH
recomputed loadable sha256 : 6f6fa6d8c6950391…  MATCH
renderable-field mismatches across all 16 queries : NONE
query_ids absent from source : NONE
```

The part of this that was real and still matters: **all 16 renderable fields are identical
and no `query_id` is absent from source**, which is what actually licenses the run. That
check was sound; only the stamp comparison feeding the verdict was wrong.

**One boolean would have to pick which lie to tell.** `stale: True` blocks a sound run;
`ok: True` waves through an unsound one; and which it did would depend on how a reader felt
about the word. `verify_projection` returns three verdicts:

| verdict | meaning | action |
|---|---|---|
| `OK` | stamp and inputs both agree | proceed |
| `USABLE_PROVENANCE_STALE` | source regenerated without touching a renderable field | **proceed, fix the stamp** |
| `NOT_USABLE_INPUTS_DIFFER` | a renderable field or a `query_id` moved | rebuild before running |

Tested in the direction that matters: a **changed renderable field with a stamp that
agrees** is `NOT_USABLE`. A matching hash is not evidence that the inputs are right, only
that the bytes are the ones that were hashed.

Verified identically on B: `USABLE_PROVENANCE_STALE`, 16/16, and connectivity `114 salt /
1 error` under the renamed vocabulary.

### Waiting on a PID, and a count that lied for the same reason

Stage 1 is chained to the baselines owner's M0 generation (PID 238756) with
`tail --pid`, **not** a `pgrep` pattern — a pattern matches the script, its own shell and
any sibling wait-loop, so a pattern-based wait never exits.

Then the check that the chain had not duplicated reported **4 processes**, which was
alarming because four chains would mean four stage-1 runs contending for one card. There is
exactly **one** (PID 244973). The count was inflated by `grep -c` matching the wrapper's
own command line, which contains the pattern twice, plus the grep itself. **The same
self-match hazard, arriving in a count rather than in a wait**, and caught only by asking
`ps -eo pid,ppid,sid` what the processes actually were. A count derived from a pattern is
not evidence about processes; the process table is.


### The loadable artifact is the flat JSONL, and the guarantee changed shape with it

`load_queries` **cannot read** the nested `{join_keys, inputs}` JSON at all; the flat
`dev_query_inputs_v1.jsonl` loads fine. The launcher now points at the JSONL and verifies
the JSON separately as provenance.

Worth stating because it is a quiet weakening: in the nested JSON, `join_keys` was a
**separate object**, so a renderer reading `inputs` could not reach `paper_id` even by
mistake — a **structural** guarantee, which is what the R-arm measurement demanded after
85.4% of an apparent specificity gap turned out to be paper identification. The flat rows
put `paper_id` beside the inputs, so the guarantee now rests on **the renderer not reading
it** — **behavioural, and therefore weaker.**

It holds today and is now **asserted rather than assumed**: the launcher renders all 16
prompts and fails if any contains a `doc_[0-9]+` token. Measured: 16 load, **zero leaks**.
Checked by rendering and searching the output, not by reading the renderer and concluding
it would not — the same reason the tokenizer check was worth running on the box.

### Calling their verdict, not comparing their numbers

The data owner shipped `panels.verify_source_stamp(dev, artifact)` and `source_stamp(dev)`
as the single implementation, with the convention carried **in the result** so a mismatch
is diagnosable without reading their source. Switched to it.

**One more instance on the way, and the three-state design caught it.** My first call took
`_v['expected']` — a key that does not exist; theirs is `expected_source_sha256`. That made
`got` come back `None`, and the verdict read **`USABLE_STAMP_UNCHECKABLE`** rather than a
false `USABLE_PROVENANCE_STALE`. **A wrong key name in my own code produced "I could not
check" instead of "their artifact is stale"** — which is exactly what the fourth state was
added for, one message earlier, for a different reason.

The fix went further than the key: the consumer now takes **their `fresh` verdict** rather
than re-deriving the comparison over their numbers. Re-deriving the *comparison* is the
same mistake one level up from re-deriving the *hash*. Current verdict: **`OK`**, stamp
fresh, 16/16.

The test was changed with it. It had asserted `'producer' in stamp_convention` — a
substring of a message I do not own and they may reword. It now asserts **their verdict
object came back** (`producer_verdict['fresh'] is True`), which is the thing that proves
their function was called rather than a string that happens to describe it.

### Two files, one loadable, and the manifest says so

| file | role |
|---|---|
| `dev_query_inputs_v1.jsonl` | **the input** — flat rows, what `load_queries` reads |
| `DEV_QUERY_INPUTS.json` | **the manifest** — provenance, field contract, stamp. Deliberately NOT loadable |

The manifest keeps `{join_keys, inputs}` nested precisely so join keys stay structurally
out of the renderer's reach, which is why it cannot be fed to `load_queries`. A launcher
resolving the JSON fails in a way that looks like a loader bug rather than a path mistake —
so it now carries `THIS_FILE_IS_NOT_AN_INPUT`, with a test that actually feeds it to the
loader and asserts refusal. **The claim is verified, not written.** My launcher resolves
the JSONL for queries and the JSON for provenance, which is the intended split.

### The tokenizer pin, promoted from luck to a test

The order requires the tokenizer/template hash as a recorded pin. The fields already
existed in `tokenizer_evidence`; what was missing was a test that fails when they move.
Pinned to values measured identically on this machine (4.46.3, pinned copy) and on A100-B
(5.9.0, the real checkpoint's own):

```
template_id            chemdfm-official-v1
chat_template_sha256   44d5f08f3f72b837eaad09f13a54c1f9f4eb58d75240334548b7fd52a5437fa5
rendered_probe_sha256  7305118314e0c1cf7251f9b79cc6b9222e9d2d4a5ff501a082e74634385061fa
tokenizer_class        Qwen2TokenizerFast   is_fast True
```

`rendered_probe_sha256` is the load-bearing one: **a tokenizer or template substitution
moves the render even when the version string does not**, which is why hashing the render
beats naming the template. `is_fast` is asserted too — a slow tokenizer has no offsets, so
spans would fall back to the prefix counting this repo measured wrong on 46 of 76
adversarial values.

## E1Dev: verified on arrival, and the separation is stronger than advertised

### The supplied panel does not load, and the fix feeds their guard rather than replacing it

`E1Dev_inputs.json` is a JSON **array** of nested `{inputs, join_keys}` records.
`inference.load_queries` reads **line-delimited** JSON, so it fails on the file **twice
over** — not JSONL, and nested:

```
load_queries('data/e1dev_panel/supplied/E1Dev_inputs.json')
  → JSONDecodeError: Expecting value: line 1 column 2 (char 1)
```

So "point arm M0 at `E1Dev_inputs.json`" would have failed the same way
`DEV_QUERY_INPUTS.json` did — the manifest-versus-input confusion recurring in a new
delivery. `load_queries` is the inference owner's file and is not edited here.

`cli.e1dev_to_jsonl` reshapes the array into JSONL and then **feeds `load_queries`**. That
choice matters more than the reshaping: **their guard is the valuable part.** A field is
allowed because it is a KNOWN INPUT, not refused because someone enumerated its name — the
fix after their blocklist missed `reference_products` (plural) and *accepted* a
gold-bearing record, with nothing reaching the prompt only because the constructor happened
to drop unknown keys. **Constructing `Query` objects here would silently discard the fixed
check and reinstate exactly that accident.** Tested both ways: a gold key at top level
raises here, and one smuggled inside `inputs` is refused by **their** loader.

### The paper-identity guarantee is absolute on this panel, not structural

| | generation side | scoring side |
|---|---|---|
| `query_id` | `e1_<hash>`, opaque | key |
| `paper_id` | **absent entirely** | present |
| references | — | 295 |

`join_keys` on the supplied panel contains **only `query_id`**, and `paper_id` is `None` on
every one of the 46 `Query` objects. This is stronger than the nested-versus-flat
distinction that was worth arguing about an hour ago: **the generation side cannot identify
the paper because the identifier is not in the artifact at all**, and `e1_<hash>` does not
encode `doc_NNNNN`. The R-arm measurement put 85.4% of an apparent specificity gap down to
paper identification; on this panel that channel is closed by construction rather than by
convention.

Asserted by **rendering all 46 prompts and searching the output** for `doc_[0-9]+` and
`e1_[0-9a-f]{6,}` — **zero leaks** — rather than by reading the renderer and concluding it
would not. Join verified total: 46 input ids = 46 scoring ids. Panel stats reproduce
independently: **46 queries / 46 papers / 295 references / 32 multi-reference.**

### SHA256SUMS: three files OK, one relocated, one absent

```
E1Dev_inputs.json        OK
E1Dev_scoring_only.json  OK
panel_stats.json         OK
build_panel.py           listed but not in supplied/ -- moved to builder/.
                         Content matches its listed hash exactly: f2d7017a7d3ed2c9…
START_HERE.md            listed and ABSENT from the delivery
```

So **four of five verify by content** and the manifest's layout assumption was broken by
reorganising `supplied/` and `builder/` after it was written. Not a data problem — but
`shasum -c` reports two failures, and an external extractor following the handoff would
read that as a corrupt delivery. Worth saying precisely: **the panel is verified; its
checksum manifest is not runnable as shipped.**

### The option they deferred is already in force on the primary panel

The data owner laid out three options for the `paper_id` guarantee — flat (behavioural),
nested (structural), or **drop the field entirely** (strongest) — and declined to pick
unilaterally because the third costs `writer_bridge._queries_block` its paper grouping.

**Measured: option 3 is already in force on E1Dev, and the cost is already paid.**

```
_queries_block(E1Dev queries) → n=46, distinct paper_id values: {None}
grouping possible from the INPUT side: False
paper_id on the SCORING side, keyed by query_id: 46 distinct
```

The supplied panel carries no `paper_id` at any level, so the manifest's paper grouping is
**already gone on the panel the primary comparison runs on** — not as a decision anyone
took, but as a consequence of the artifact we were handed. The trade table describes a
choice about the 16-query plumbing panel while the 46-query panel has already made it.

So this is **not a trade-off to weigh, it is a gap to close**: `_queries_block` writes
`paper_id: None` for all 46 rows, and the value it wants is available on the scoring side
keyed by `query_id`. That is the inference owner's file and their call; what changes is that
the question is no longer "should we accept this cost" but "the cost is live on the primary
panel, here is where the value is".

Worth noting which way the error would have gone: had nobody measured this, the manifest
would have recorded `paper_id: null` for every E1Dev row and a downstream reader would have
seen **a field that is present and empty**, not a field that was deliberately withheld.
**An absence with no note is indistinguishable from an omission** — the same shape as the
defaulted return, one artifact further downstream.

### My own workaround became the hazard, so it is deleted rather than deprecated

The inference owner taught `load_queries` the nested shape. Verified:

```
load_queries('data/e1dev_panel/supplied/E1Dev_inputs.json')  ->  n=46, paper_id {None}
gold smuggled inside `inputs`                                ->  REFUSED (InferenceError)
paper_id PLANTED in `join_keys`                              ->  Query.paper_id is None
```

That makes `cli.e1dev_to_jsonl` **not merely redundant but harmful**: it lifted `join_keys`
into the row, which is **exactly the flattening that moved the paper_id guarantee from
structural to behavioural** — the thing I had argued against an hour earlier and then
reimplemented myself as a workaround. Keeping it as dead code would leave a path that
silently undoes the fix the moment someone reaches for it, so it is **deleted**, with a
comment where it stood saying why.

Worth stating plainly: **I wrote the regression I had just finished arguing against.** The
workaround was correct against the loader as it stood and became wrong when the loader
improved, which is the ordinary way a local fix turns into a trap — it does not announce
the moment it stops being needed.

The guarantee is now structural again and pinned by a test that **plants** a `paper_id` in
`join_keys` and asserts it does not arrive. The render-and-grep pin stays; three pins from
three sides is what makes a guarantee safe to stop thinking about.

**One gap, low severity, recorded not fixed:** `join_keys` is an unvalidated compartment.
Gold placed there is **accepted and discarded** rather than refused — nothing reaches the
Query or the prompt, so the safety property holds, but a producer who put a reference there
expecting a refusal would get silence instead. Not worth a guard, worth knowing.

### `bash -n` passed on a broken launcher, and I had reported that pass as evidence

Repointing arm M0 at E1Dev by text substitution left **orphaned Python from the old
16-query preflight** sitting after the new block's `PYEOF`, introduced by a stray `PYEOF'`
— a heredoc terminator with a quote glued to it. The file then contained two preflights,
the second referring to `DEV_QUERY_INPUTS.json` and asserting `len(qs) == 16`.

**`bash -n` passed. Before the fix and after it.** The stray quote opened a shell string
that swallowed the orphaned block, so the file was *syntactically valid shell* describing
something that would have failed or misbehaved at run time. I had already reported
"launcher parses" in two messages as if that settled it.

A syntax check answers "is this parseable", and I had been reading it as "does this do what
I just changed it to do". Those differ exactly when an edit leaves debris, which is the case
a syntax check is least able to see.

**Replaced with execution.** The preflight block is now extracted from the script and run
against the real panel:

```
[panel] 46 prompts rendered, no identifier leak, paper_id absent entirely
```

Also corrected in passing: the header still documented **1,600 attempts and ~1.5 h** from
the 32-cell plumbing panel. Now 46 x 50 = **2,300 per arm, 4,600 across both, ~2.2 h per
arm**. A stale comment that flatters the cost is worse than none — the figure a reader
plans against lived four lines above the loop that no longer matches it.

### The absent-field stamp

`absent_fields` now goes into every inference manifest. For E1Dev it records that
`paper_id` is null on all 46 rows **by design**, that the value lives in
`E1Dev_scoring_only.json` keyed by `query_id`, and **whether this manifest joined it** —
`--scoring-only` flips `this_manifest_joined_it`, so a manifest written before the join and
one written after are distinguishable in evidence rather than by file date.

The half that keeps this from becoming the thing it prevents: **a field null on SOME rows
is not stamped.** That is missing data, not a design decision, and calling it "absent by
design" would be the defaulted return wearing a new costume inside the function written to
stop it. Pinned by mutating one row to carry a `paper_id` and asserting the stamp goes
empty. The 16-query panel, which does carry the field, correctly stamps nothing.

### A second `covf` substring hazard: the data paths, and it fails the other way

The coordinator found `covft` (548 occurrences) — renamed consistently on both sides of a
before/after comparison, so **every execution gate passes while stored column names are
corrupted.** Measured a second one in my own files:

```
covf_v93_panels   29 references    data/covf_v93_panels   24 tracked files
covf_v93_runs     18 references    data/covf_v93_runs     52 tracked files
```

A `covf` → `sars` substring rewrite renames these in code. Locally that is survivable — the
directories are **tracked**, so the same commit can move them and code and disk stay in
step. (I wrote "NOT moved: untracked" into the check's own output before measuring it; the
same command disproved it two lines later. A claim typed next to the measurement that
refutes it is still a claim made without measuring.)

**The failure lives on B.** `/mnt/bescratch/covf_v93_panels` and
`/mnt/bescratch/covf_v93_runs` are a **non-git snapshot** — nothing a commit does can
rename them. After the migration, local code resolves `sars_v93_*` while B still holds
`covf_v93_*`, so **the next code re-sync to B breaks every stage-2 and stage-3 launcher.**

**It fails in the opposite direction to `covft`, which is why it needs a different fix.**
A renamed path raises `FileNotFoundError` immediately; renamed columns agree with
themselves forever. `covft` needs a literal exclusion from the substitution. The paths need
either an exclusion **or** a coordinated move on B — a choice, not a defect, and cheap only
if made before the re-sync rather than discovered during it.

### Their exclusion is prose, so the part that affects me is now a gate

`packaging/MIGRATION_MAPPING.md` excludes the path literals correctly and cites the exact
counts. It is **82 lines of prose with no executable mapping** — and a claim in a file is
only as good as the thing that checks it, which is why `THIS_FILE_IS_NOT_AN_INPUT` got a
test that actually feeds the manifest to the loader.

`test_every_data_path_literal_in_my_files_resolves_on_disk` asserts every `data/...`
reference in my files names a directory that exists. **Deliberately brand-agnostic:** a
test asserting the string `covf` would have to be edited by the very substitution it exists
to police, and **a test the migration rewrites cannot police the migration.** This one
catches a rename in either direction and survives the rename itself.

Mutation-tested both ways and restored byte-identical:

```
cli.py           covf_v93_panels -> sars_v93_panels   FAILS correctly
run_00_arm_m0.sh covf_v93_runs   -> sars_v93_runs     FAILS correctly
```

**Widening the scan taught the sharper lesson.** A quoted-literal scan found 19 of 47
references and would have reported a clean pass over the launchers — the files the hazard
is actually about, since `require_file data/covf_v93_runs/...` and
`PANELS=${PANELS:-data/covf_v93_panels}` carry no quotes. So I widened it to bare literals,
**and it started matching English**: a docstring's own `data/...` ellipsis, and the phrase
"the v9.3 data/sampling panels" in another owner's test, reported as two missing
directories.

That is the opposite failure to the one I was fixing, and it is worse in practice: **a check
that fires on prose gets switched off**, taking its real coverage with it. Resolved by
scoping per language — quoted only in Python, where bare `data/` appears in prose; bare but
comment-stripped in shell, where a bare path *is* a reference. 29 literals, zero false
positives, launchers covered.

Also worth recording: **I reported "28 of 47 missed" inside the comment that widened the
scan, before checking whether the widened version was sound.** It was not. The count was
right and the conclusion drawn from it was premature in the same sentence.

### RETRACTED before sending: a 13-hour ETA that was a line count

Checking whether the armed chain was waiting on progress or on a hang, I computed the
waited-on job's remaining time as **789 minutes (13.1 hours)** and was about to report that
stage 1 would not fire until tomorrow morning.

**Wrong by a factor of ten.** I took the query count from `wc -l` on `queries_m0.jsonl`,
which is **pretty-printed JSON** — 262 was its line count, not its record count. The file
holds a dict whose `queries` list has **48** records:

```
wc -l queries_m0.jsonl              262   <- LINES of pretty-printed JSON
json.load(...)['queries']            48   <- records
n_queries (the file's own field)     48   <- and it says so itself
```

```
48 x 50 = 2,400 attempts | 1,250 done at 4.05 s/attempt -> ~78 min remaining, not 789
```

**The file states `n_queries: 48` in its own header and I counted lines instead of reading
it.** That is the same error I was retracted on this morning — `ls ... 2>/dev/null | wc -l`
turning a missing directory into the number 0 — and the same shape as everything else
today: **a count taken from the wrong unit, which arrives looking exactly like a
measurement.** `wc -l` returned a true fact about the file and a false fact about the
panel.

It is also the error the coordinator and I had just finished naming. The authority for
"how many queries" was **in the artifact, published by its producer**, and I derived it
myself from a proxy. *When an artifact states a quantity, the only safe comparison is the
one computed by whoever stated it.*

**What was true and still is:** the job is alive (`Rl`, 100% CPU, GPU 55%), writing, and
not hung. Writes arrive in **per-query blocks of 50** — 1,250 is exactly 25 x 50 — so a
25-second window showing no growth is expected and is NOT evidence of a stall. Confirming
across a window longer than one block (~200 s) before drawing any conclusion about progress.

**Their panel is mode A, 48 queries, `q_<hash>` ids, and carries NO `objective` field**,
sourced from `data/baselines/e2e_rules/manifest.json`. So it is a different axis from the
46-query objective-conditioned E1Dev comparison, not a superseded version of it — worth
stating because my first reading of "262 queries, no objectives" was heading toward
reporting that their run was on the wrong panel.

**Resolved: the job publishes its own progress, and I derived it twice from proxies.**

```
[24/48] 4748s (3.96s/attempt) {'ok': 1003, 'invalid': 197}
[25/48] 4943s (3.95s/attempt) {'ok': 1045, 'invalid': 205}
240 s observation: attempts 1250 -> 1350 (+100, two query blocks)
```

Its log states `[25/48]` and its own s/attempt. I had computed both from `wc -l` on an
output file and a line count of a pretty-printed input — **the third proxy in one
investigation for a quantity the producer was already publishing.** Not hung; writes arrive
in per-query blocks of 50, so the 25-second flat window was expected. ~23 queries left at
3.95 s/attempt is **~76 minutes**, matching the corrected figure and not the 789 I nearly
sent.

Incidental, theirs not mine: **`invalid` is running at 205/1250 = 16.4%** on the frozen M0
mode-A baseline.

### Auditing the other launchers found the same debris in stage 2

`bash -n` is necessary and not sufficient, so I audited all four launchers for the defect
class rather than the instance. **`run_02_matched_smoke.sh` had it too** — a line that was
exactly `PYEOF'`, followed by the **old single-step-point report block** that my two-point
rewrite replaced and did not delete. It read `s2_<task>_<samp>` while the loop creates
`s2_<task>_<samp>_s<STEPS>`.

Stage 2 would have failed after stage 1 completed — loudly, with `FileNotFoundError`, which
is the only reason it was survivable. **Replaced with a block that loops both points and
asserts steps, effective batch and example budget from each artifact.**

**My audit grep was wrong on its first form.** `grep -c "PYEOF'$"` counts legitimate
openers, because `$PY - ... <<'PYEOF'` also ends in `PYEOF'`. It reported "2 stray" on a
file I had just repaired. The discriminator is a line that is *only* a terminator:
`^[A-Z]+'$`. Corrected audit across all five files: **zero**.

### A no-op flag in one path is not a no-op flag

`run_01` passes `--max-new-tokens` per task (M1 192, M3-M 192, M2 384, M3-R 256) and **it is
honoured there**: `op_overfit` passes `a.max_new_tokens` straight to `generate_greedy`. The
no-op I measured and documented in `run_00` is specific to `op_infer`, which resolves the
budget from the MethodSpec through `inference.decoding_for_method`.

**The risk runs the wrong way from what the comment implies.** A reader who takes "the flag
is a no-op" as general would delete it from `run_01`, M2 would silently fall back to 192,
products would truncate, and **exact recovery would drop for a reason that reads as the
model failing.** Noted in `run_01` itself, next to the loop that depends on it, rather than
only here.

Verified while there: all four CLI subcommands `run_01` calls are registered, and all five
`lib_gate.sh` helpers it uses are defined.

### `hit_token_limit` per arm — and reconciling it exposed two rates, not one

Added per the coordinator's reporting instruction: `hit_token_limit` now rides in every
truncation block with its count, its invalid count, the budget that was hit, and the
attribution rule.

**Reconciling against the baseline owner's figure looked like a disagreement and was not.**
They measured 10 of 550 rows at the 192 ceiling = **1.82%**; this function reported
**1.45%** on identical inputs. Cause:

```
exposure_rate  (n_plan_trunc + n_prod_trunc) / attempts  = 10/550 = 1.82%  <- theirs
cost_rate      n_*_trunc_BAD / attempts                  =  8/550 = 1.45%  <- drives the verdict
```

`worst` counts truncations that **cost an attempt**; theirs counts rows that **hit the
ceiling**. **Neither is wrong — quoting one as the other is.** Both are now emitted and
labelled, because they drive different decisions: equating them would abort runs over rows
that truncated and still parsed, while reporting cost as exposure understates how many
completions the budget touched — which is the number that says whether two arms at
different budgets had the same chance of emitting a parseable product.

My first version of the column had `'rate': worst`, i.e. **it shipped the conflation**. The
test now pins both, including the case where 10 rows truncate and none fail: `cost_rate` 0,
`exposure_rate` still 10/550, so a budget that touched ten completions cannot report clean.

### Attribution order, recorded as a rule

A row that is **both** truncated and `rdkit_unparseable` is charged to **truncation**: a
SMILES cut in half is unparseable *because* it was cut, and the remedy is the budget.
Classifying on `parse_reason` first would charge all 8 of those rows to ChemDFM's chemistry
and **hide the confound inside the method's own column.** **Classification order decides
attribution, and only one order is causal.**

Also recorded, and deliberately not acted on: **do not raise an arm's budget to equalise
exposure.** The per-task budgets came from task-specific reasoning; changing them after
seeing a truncation figure is tuning a parameter until the comparison looks clean. M1 and
M3-M at 192 have live exposure, M2 at 384 and M3-R at 256 have headroom — **that is a
finding to report with both numbers.**

Their full split on the partial stream: **8 ours (decoding policy), 99 the method's, 0
backend errors — 92.5% of invalid attempts are ChemDFM's own output.** So the 16.4% I
flagged is mostly real and mostly not ours, which cuts against my worry rather than for it.
The honest line is *"7.5% of the invalid rate is our configuration, and here is which
7.5%"*, not *"the invalid rate is a confound"*.

### Three denominators, not two — the third was the one relayed to me

```
exposure_rate     10 / 550 attempts  = 1.82%   rows that hit the ceiling
cost_rate          8 / 550 attempts  = 1.45%   truncations that cost an attempt (verdict)
share_of_invalid   8 / 107 invalids  = 7.48%   truncation's share of the invalid rate
```

**The same 8 rows, three ways.** Nothing was mislabelled when it was relayed — each figure
carried its denominator where it was written — but `1.82%` and `7.5% of the invalid rate`
sat in one paragraph, over different populations, and **my column was one line from
collapsing them.**

All three are now emitted, and the denominator is **in the key name** rather than only in
the note, because the remaining risk is a later reader quoting one bare. Quoting
`share_of_invalid` as either of the others **inflates our contribution five-fold**.

`share_of_invalid` is `None`, not `0`, when the invalid total was not supplied — **an
unmeasured share is not a zero share**, which is the defaulted return in the one place it
would be easiest to excuse.

### Two rules now sit in the artifact, because a refactor reverses both silently

1. **Attribution order**: truncated-and-unparseable is charged to truncation, because a
   SMILES cut in half is unparseable *because* it was cut.
2. **Denominator discipline**: each rate is quoted with its population, every time.

Neither survives as a convention. Both are in the emitted block.

### The generalisation worth keeping over either instance

*A figure reported at the precision of an impression when the measured one was one command
away.* Their rounded `≈0%`, my 789-minute ETA, and the coordinator's `shasum` claim about a
directory the files had already left — **three people, one day, and in every case the
producer was publishing the exact number.**

And its sibling, from my 16.4% flag: **an explanation that fits is not evidence, and the
absence of a competing explanation is not support for the one you have.** I inferred
configuration from the absence of a training explanation on a frozen backbone; the
measurement came back **92.5% against me.**

## The 2-query CPU smoke found that arm M0 could not run at all

The order requires a tiny smoke on 2 queries before launching anything. Run on CPU against a
tiny on-disk Qwen2 with the real tokenizer, on 2 records drawn from the **real supplied
panel** so the shape is the real shape. It failed immediately:

```
load_records('E1Dev_inputs.json')
  AttributeError: 'list' object has no attribute 'get'   (at panel.get('groups', []))
```

**`op_infer` had no query path at all** — no `--queries` flag, and `load_queries` was never
called anywhere in `cli.py`. Arm M0 would not have produced a single token. Queries and
records are different artifacts with different loaders, and the generating arms run on
queries.

**How it escaped the preflight is the more useful half.** My preflight validated the panel
with `load_queries`; the run called `load_records`. So the preflight **proved the panel was
good for a loader the run does not use.** That is the same drifted scope as `bash -n`, one
layer up: a check whose subject is adjacent to, but not identical with, the thing it
licenses. **A preflight that exercises a different code path than the run is not a
preflight.**

Fixed: `--queries` reads the panel through `inference.load_queries` (so its input-only guard
still runs) and maps `Query.record()`. Supplying both `--queries` and `--records` raises
rather than preferring one — a silent winner would make the manifest's record of its own
input unreliable.

**Full arm M0 path now verified end to end on CPU, both invocations:**

```
M0-Y   (task M1)  method=M0-Y    budget=192  frozen=True  adapters=[]  trainable=0
M0-HSY (task M2)  method=M0-HSY  budget=384  frozen=True  adapters=[]  trainable=0
absent_fields.paper_id: n_rows 2, absent_by_design, this_manifest_joined_it True
```

The task-keyed budgets resolve correctly and differ, which is the thing the CLI flag cannot
instruct and the artifact therefore has to assert. **Launcher corrected from `--records` to
`--queries`** — as written it would have failed on its first invocation after the preflight
printed a clean bill of health.

## Post-migration: gates 1, 2 and 4 all PASS

Run with identical parameters through the launchers' own entry point, now
`python -m sarsmith_model.cli infer`:

```
GATE 1  M0-Y    budget 192 -> 192   e1_661ce4... 7a0372ae...  MATCH
                                    e1_f3cb0a... 0b6725b7...  MATCH
        M0-HSY  budget 384 -> 384   e1_661ce4... 75f620eb...  MATCH
                                    e1_f3cb0a... eb3879b6...  MATCH
GATE 2  grouped epoch_order MATCH | row_uniform_order MATCH   (12 records, seed 20261225)
GATE 4  M0-Y 16 -> 16 | M0-HSY 16 -> 16, statuses identical
PIN     chemdfm-official-v1 | chat_template 44d5f08f | rendered_probe 73051183
```

**The rename did not change what the model reads.** Four prompt hashes byte-identical, both
task-keyed budgets still resolving, sampler sequence identical as emitted, attempt
accounting identical, tokenizer and template pins unmoved.

Checked for the coordinator's coarse line-skip defect in my own files — a line carrying both
a preserved `covf_v93_*` literal and a renameable module name: **zero**. All eight launcher
invocations now name `sarsmith_model.cli`; `RUN_CONFIG.md` carries no stale module
reference; all four launchers parse and still resolve `lib_gate.sh`; the launcher path
literal `experiments/covalentformer/v9_3_launch` exists. **548 passed, 1 skipped** under
`tests/sarsmith_model`, unchanged from the pre-migration count.

**My first check for that defect was wrong and said so confidently.** I grepped for lines
containing both tokens, and `grep -rn` prints the FILE PATH — which here is
`experiments/covalentformer/...`, so every hit matched on the path rather than the content.
I printed nine hits and annotated them "none above = clean" in the same breath. Stripping
the path with `grep -rh` gives the real answer, **0**. Same family as the self-matching
`pgrep` and the self-matching `PYEOF'` audit: **the search found itself**, and this time the
corpus was the filename.

### B's snapshot is stale by eight commits — and stage 1 is still correct to run

M0 reached 44/48 with the chain still armed, so I checked whether B's snapshot had drifted
from local before letting it fire. It has:

```
run_01_gates.sh   B: a8181450…   local: 8e786c30…   (17 lines differ)
```

The whole diff is **my 7-line `--max-new-tokens` scope comment plus the module rename**
`covalentformer_model.cli` → `sarsmith_model.cli`. **B's snapshot is self-consistent**: it
holds `src/covalentformer_model` and its launcher calls that name, imports verified under
transformers 5.9.0 on the box. So it is a complete pre-migration tree, not a half-renamed
one — which is the failure the snapshot's lack of a `.git` protects against.

**Decision: let stage 1 run.** Its gate verdicts — overfit exact recovery, resume logit
deltas, one-to-many plan parsing — are produced by code paths none of the eight intervening
commits touch. What stage 2 and 3 gate on is `resume_comparison.json: PASS` and the four
overfit verdicts, and those are unaffected.

**What the stale tree does cost**, stated rather than discovered later: its artifacts will
lack `hit_token_limit` and the three-denominator block I added at `fe8e1d2`/`682796b`, which
the coordinator asked for as a per-arm reporting column. Stage 1's gates do not read it, so
this is missing enrichment, not a wrong number.

**Re-sync goes before stage 2, not before stage 1.** The chain runs `run_01_gates.sh` and
nothing after it — verified on the box — so stage 2 is a separate launch and the window to
sync is after stage 1 lands. That is also where my fixes actually matter: stage 2's report
block was the orphaned old version, and its artifacts are the ones that carry the truncation
columns. **Syncing an untested renamed tree to B minutes before a run, to gain a column
stage 1 does not read, would be trading a real risk for a cosmetic gain.**

### Two instructions taken, one executable now and one queued

**1. The absent column is declared in the artifacts, not in a message.** `stamp_absent_columns`
writes `ABSENT_COLUMNS.json` into a run directory naming each missing column, **the commit
that introduced it**, what it would have held, and `is_not: 'a measured zero'`. Keyed on the
commit because *absent* is only meaningful against a tree that was supposed to have it.

An unrecorded column **raises** rather than being stamped with a blank reason — declaring an
absence without saying what should have filled it is the exact absence the function exists
to prevent. Stamped into the stage-1 run directories as soon as the chain lands:

```
hit_token_limit   fe8e1d2   per-arm truncation exposure/cost/share block
prompt_sha256     00cd469   per-row rendered-prompt hash
```

The reason this had to be in the file and not in a message: **the failure mode is someone
reading stage 1 and stage 2 side by side in a month and taking a missing column for a zero.**
A chat log is not attached to the artifact a future reader opens.

**2. Queued — one stage-1 gate re-run on the migrated tree, before stage 2.** The coordinator
is right that this is the only thing my plan left unpinned: **every local gate that passed on
the migrated tree is a rendering-side check.** Prompt hashes, sampler sequence and attempt
accounting all exercise the renderer and the artifact writer. **Nothing has driven the
renamed tree through a GPU training path**, so if stage 2 behaves oddly we could not separate
its content from the rename.

The resume comparison is the right single gate: it emits **logit deltas**, so the differential
is a number rather than a pass, and it is cheap. One gate, one differential, and the rename
stops being a confound for everything downstream. **If it disagrees we have found it on a
gate whose answer we already know, rather than inside stage 2's results** — which is the
whole argument for spending the minutes.

### A word-boundary that protected evidence and refused an instruction

Recorded from the coordinator because it generalises: `\bCovalentFormer\b` does not match
`CovalentFormer_code_review_v3`, since `_` is a word character. **The same boundary is why
`~/Downloads/covalentformer_labelling_task` survived across 37 references.** One mechanism
preserved evidence in one direction and silently refused an instruction in the other, and the
dry run reported neither — because a dry run shows what *will* change and is blind to what
*should have* changed and did not. **A diff cannot show an omission.**

### The archive skip construction, applied to my six sites

A gate that cannot go green is not a gate, and `pytest.skip` on a bare `exists()` is the
wrong repair because it cannot tell *deliberately excluded* from *lost*. `_require_input`
gates on the **archive's positive declaration**, never on the filesystem:

```
present                                  -> run. Any wrongness FAILS; the skip never
                                            reached the read.
absent + archive DECLARES dir excluded   -> SKIP, declaration quoted.
absent + no such declaration              -> FAIL.
PROVENANCE.json present but unreadable    -> FAIL (an exclusion that cannot be confirmed
                                            does not excuse an absence).
```

Mutation-tested in a copied tree, all four states:

```
present                      47 passed
declared excluded            SKIPPED "...'data' is declared excluded by PROVENANCE.json"
declared, dir not listed      FAILED  "no archive declares 'data' excluded"
no PROVENANCE.json at all     FAILED  "declaration source: none found"
```

**The leakage-adjacent test does not get a bare skip.** `_require_input(..., guarantee=...)`
makes the skip read:

> `GUARANTEE NOT VERIFIED IN THIS ARCHIVE: no paper_id planted in join_keys reaches the
> rendered Query. It was verified in build b-2026-12-25-01; this skip is a disclosure, not a
> pass.`

**A skip that points at its own evidence elsewhere is a disclosure; a skip that points
nowhere is an absence with better manners.** Same discipline as `ABSENT_COLUMNS.json` keying
on the introducing commit — the identity of the build where it *was* verified is what makes
the difference checkable rather than asserted.

**One correction on scope.** The two tests named in the ruling —
`test_the_shipped_inputs_jsonl_is_loadable_and_gold_free` and
`test_no_paper_id_reaches_a_prompt_rendered_from_the_SHIPPED_inputs` — are both in
`tests/sarsmith_model/test_panels.py`, **the data owner's file, which I do not edit.** My
own filesystem-gated sites number **six, not four**: the one-to-many panel, CONNECTIVITY,
the projection pair, and three on E1Dev. The construction is applied to mine; the two named
ones still need their owner.

## STAGE 1 COMPLETE — six gates PASS — and the rename differential is IDENTICAL

```
g1_overfit_M1     PASS  exact_recovery        1.000  (threshold 0.80)
g1_overfit_M3-M   PASS  exact_recovery        1.000
g1_overfit_M2     PASS  exact_recovery        1.000   <- at max_new_tokens 384
g1_overfit_M3-R   PASS  well_formed_plan_rate 1.000
                        all four: GATE_not_examinable = False
g2_resume         PASS  4 steps, logit deltas EXACTLY 0.0 both pairs, top-5 ids match,
                        greedy identical, per-step sample ids identical
g3_onetomany      M3-M, 43 records: grouped exact_recovery 0.900, parse 1.000,
                        valid 1.000, contract_failure 0.000,
                        mean_reference_recall 0.733, top_output_share 0.464
```

**M2 passing at 384 is the pinned flag doing its job.** Had anyone deleted `--max-new-tokens`
from `run_01` on the strength of my `run_00` no-op comment, this is the gate that would have
failed — and it would have read as the model failing.

### The rename differential: the only thing that stood between the rename and a GPU path

Same gate, same panel, same seed, on the migrated tree at `/mnt/bescratch/sarsmith_code`
(a **separate directory**, so `covf_code` survives as the control rather than being destroyed
by the thing testing against it):

```
field                          pre-migration   migrated
PASS                           True            True        MATCH
n_steps_compared               4               4           MATCH
final_greedy_identical         True            True        MATCH
greedy_at_reload_identical     True            True        MATCH
next_sample_ids_identical      True            True        MATCH
per_step_sample_ids_identical  [[4,True]...]   [[4,True]…] MATCH
next_step_loss                 abs_diff 0.0    abs_diff 0.0 MATCH
per_step_loss_abs_diff         ...             ...         MATCH
logit deltas                   (0.0,0.0,True)  (0.0,0.0,True)
                                       DIFFERENTIAL: IDENTICAL
```

**The rename is no longer a confound for anything downstream.** Every local gate that passed
on the migrated tree was a rendering-side check; this is the first to drive it through a GPU
training path — optimizer, checkpoint write, fresh-process reload, logit comparison — and it
reproduces to the bit.

### Two interface guesses, each costing a round

I guessed `--control` for the resume flag; it does not exist. **The correct invocation was in
`run_01_gates.sh`, which had just run successfully** — the authority was not merely
published, it was the very thing that produced the artifact I was trying to reproduce. Before
that I printed `?=?` and `{}` reading the stage-1 verdicts, having guessed `exact_recovery`
and `final_step` as key names instead of dumping them.

**Same move twice in ten minutes, on the day I wrote *"when an artifact states a quantity,
the only safe comparison is the one computed by whoever stated it."*** I had scoped that rule
to numbers. **It applies to interfaces identically, and I did not extend it until it cost two
rounds.**

## STAGE 2 COMPLETE — eight cells — and a correction to what I reported from them

```
steps task   sampler       examples  sup_tok  promptC  prodC   loss_1st -> loss_last
6     M3-M   grouped            192     9438    0.738  0.172     2.6798 -> 0.3545
6     M3-M   row_uniform        192     9237    0.392  0.177     2.6317 -> 0.3810
6     M3-R   grouped            192    16005    0.741  0.171     2.6555 -> 1.7718
6     M3-R   row_uniform        192    15389    0.390  0.177     2.7236 -> 1.7074
28    M3-M   grouped            896    45147    1.000  0.424     2.6798 -> 0.1284
28    M3-M   row_uniform        896    42982    0.904  0.798     2.6317 -> 0.1943
28    M3-R   grouped            896    75240    1.000  0.228     2.6555 -> 1.1988
28    M3-R   row_uniform        896    73405    0.903  0.798     2.7236 -> 1.0935
```

Steps, effective batch (32) and example budget identical across samplers at every point;
the launcher ASSERTS the match from the artifact rather than trusting the flags.
Supervised-token differences are a consequence of selection — the chosen examples differ
in length — not a budget mismatch. Connectivity exclusions 115 in every cell.

**The sampler trade, which is the actual result:** grouped reaches every prompt and few
products (1.000 / 0.424 and 0.228); row_uniform reaches more products and misses ~10% of
prompts (0.904 / 0.798). They are not better and worse, they are different coverage.

**Final training loss is NOT a comparison between the arms.** The two samplers train on
different example distributions, so the losses are over different data. M3-M favours
grouped (0.1284 vs 0.1943) and M3-R favours row_uniform (1.0935 vs 1.1988); reading either
as a win would be comparing two numbers that were never measured on the same thing.

### RETRACTED: "the comparison had exposures for one arm and none for the other"

I reported that, and committed it in `83b3870`. **It is false.** `realized_exposure` — my
own field, written by `matched_exposure_report` — is present on **all eight cells for both
samplers**, carrying the distinct-example count, the exposure distribution, prompt coverage
and product coverage. I read `sampler_exposures`, found `{}` for row_uniform (legitimately:
it is a `GroupedSampler` passthrough), and **inferred the absence without dumping the
artifact's keys.**

Third time in one day that I reached for a key name instead of reading the ones that exist,
and the only one where I then **built a function on top of the mistake.**
`exposures_from_consumed_log` is kept because it reproduces `realized_exposure`'s count
exactly on all eight cells, which makes it independent corroboration — but that is not what
I claimed it was for, and it was not needed.

### Also corrected: "at 6 steps the two samplers are indistinguishable"

Also mine, also wrong. True only of the metric I had computed — distinct examples and
visits, 192/192 for both. **Prompt coverage at 6 steps differs nearly two-fold: 0.738
against 0.392.** The step-point decision is still vindicated, but not for the reason I
gave: s6 does not show "no difference", it shows a *different* difference, and my one
metric was blind to the axis that separates them there.
