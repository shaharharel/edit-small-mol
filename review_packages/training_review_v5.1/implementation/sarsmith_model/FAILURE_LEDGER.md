# v9.3 model development — failure ledger

One line per failure. Smallest reproducing case, classification, cause, fix, regression
test added, gate rerun. Nothing is deleted; a corrected entry gets a follow-up line.

| # | date | smallest repro | class | cause | fix | regression test | gate rerun |
|---|------|----------------|-------|-------|-----|-----------------|------------|
| 1 | 2026-12-25 | `tok('<product>[NH3+]CC[O-]</product>')` after a chat prompt: prefix-counting span `(30,38)` vs offset span `(29,38)` | software | `masking.encode_example` locates fields by re-tokenizing growing prefixes; Qwen2 BPE merges `>` with the value's first character (`>[`) and the value's last with `</` (`]</`), so the span starts one token late. Since `field_losses` scores only field spans, the FIRST token of every supervised value got no gradient at all. 46/76 adversarial values affected. | `collate.encode_example_offsets` computes spans from `return_offsets_mapping=True` on the full sequence; documented overlap rule assigns a straddling token to the field. masking.py untouched (owned elsewhere) — reported to team-lead. | `test_tokenizer_real.py::test_prefix_counting_mis_spans_the_real_tokenizer` (asserts the defect, so a later upstream fix is noticed) and `::test_offset_spans_cover_the_value_and_nothing_before_the_tag` | r02_probe span table |
| 2 | 2026-12-25 | same file: `field_losses` over field spans alone leaves `</product>` and the appended EOS with zero loss | software | the loss is a weighted mean over field spans only, so separators and stopping were never trained; a trained model would not emit a closing tag or stop | `_structure` spans: every supervised completion token no field claimed, emitted as contiguous runs, entering the weighted mean once at `structure_weight` (default 1.0) | `::test_every_supervised_token_is_scored_exactly_once`, `::test_structure_span_contains_the_tags_and_the_eos` | r02_probe span table shows `</product><|im_end|>` under `_structure` |
| 3 | 2026-12-25 | `cli resume` CPU smoke: control step 3 loss 11.6400, resumed 11.6251, while step-2 loss and grad norm were bit-identical and sample IDs matched | software | `train()` unconditionally called `build_optimizer`, so the resumed run threw away the restored AdamW moments. The gradient matched; the UPDATE did not. Would have shown up as "resume works" on any check that only compares the next loss. | `train(optimizer=, scheduler=)`; `op_resume` builds the optimizer the same way, restores state into it via `load_trainer_state`, and hands it to `train()`, which no longer rebuilds | `test_checkpoint_resume.py::test_resume_matches_the_uninterrupted_control_step_for_step` | CPU resume gate: steps 3,4,5 now bit-identical |
| 4 | 2026-12-25 | `cli resume` run twice with the same seed gave step-1 losses 11.8611 / 11.8671 / 11.8718 | software | LoRA A is kaiming-initialized when the adapter is attached, and the seed was set AFTER `build_arm`. Two "identical" runs started from different adapters. Step 0 matched because LoRA B is zero-initialized, which is exactly what makes this easy to miss. | seed python/torch/cuda at the top of `cli.main`, before anything builds a model | `test_checkpoint_resume.py::test_two_runs_with_the_same_seed_are_identical` | CPU resume gate: two fresh control processes now bit-identical |
| 5 | 2026-12-25 | `cli adapters` on the real 14B: `Killed` during the first arm | software (resource) | `backbone.param_snapshot(model)` cloned every parameter to host float32 — 14.77 B params = 59 GB against 83 GB of RAM also holding the load buffers | `param_fingerprints` / `fingerprint_diff`: a constant-memory per-tensor checksum (float32 sum, abs max, first and last element) for the frozen-weights check; full clones kept only for `lora_` tensors | covered by the gate itself (`n_frozen_tensors_fingerprinted` in `adapters_gate.json`) | r03_adapters rerun |
| 6 | 2026-12-25 | `cli probe` on local CPU: `Qwen2ForCausalLM.__init__() got an unexpected keyword argument 'dtype'` | software | transformers renamed `torch_dtype` to `dtype` between 4.46.3 (local CPU) and 5.9.0 (A100-B) | `load_backbone` retries with `torch_dtype` on that TypeError, so one command runs in both environments | exercised by every CPU test (all run on 4.46.3) and every B run (5.9.0) | all |
| 7 | 2026-12-25 | `backbone.discover_linear_targets` on a model that already has one adapter returned `{'base_layer', 'M3-R', ...}` | software | the discovery walked PEFT-injected modules, so a second `add_fresh_adapter` asked for target modules that do not exist in the unwrapped checkpoint | skip names containing `lora_` and the `base_layer` suffix; report them under `excluded` | `test_trainer_cpu.py::test_discovered_targets_are_the_real_module_names` | CPU adapter tests |

| 8 | 2026-12-25 | `gcloud compute ssh ai-gpu-a100-b` -> "Reauthentication failed. cannot prompt during non-interactive execution" | hardware (ops) | the OAuth token for shaharh@quris.ai expired mid-run. The second account lacks `compute.instances.get`; there is no ADC file; direct ssh with the cached key is refused because gcloud is what provisions it. | none available from here — needs `gcloud auth login` from a human. The gate driver keeps running under nohup, so r07/r08/r09/r10 complete on B and only collection is blocked. Collection command recorded in `data/covf_v93_runs/GATES.md`. | n/a (ops) | pending |
| 9 | 2026-12-25 | `cli infer --tasks M3` and `inference.decode_chain` both existed and both decoded the chain | software | two implementations of one thing. They agreed on the thing that is easy to get right (the decoded plan enters M, gold never does, a malformed plan is a failed slot) and disagreed on the budget: ours drew ONE greedy plan per record, the scored profile draws `n_plans` and allocates K slots round-robin across them. A scored comparison run through the wrong one would have reported a 1x10 stream as a 5x10 result, and nothing in the artifact would have said so. | `op_infer` now calls `inference.decode_chain`/`decode_direct` and only writes the gate's evidence; it raises if `n_plans * n_products != budget_k`. The loading policy stays in `backbone.build_arm` + `checkpoint.load_trainer_state`, wrapped by `PeftAdapterBackend.from_arm`, so the scored run and the adapter gate run the same model. | `test_trainer_cpu.py::test_a_malformed_plan_is_a_failed_slot_not_a_fallback` rewritten: it drives `decode_chain` with a scripted backend, asserts all 6 slots of a 2x3 are accounted, that plan 0's 3 slots are spent with NO generation call, and that `generate_greedy` has left `op_infer` | CPU chain smoke; r17 on B |
| 10 | 2026-12-25 | `gates.log` on B had no line for 10 minutes while `r06_overfit_M2/train_log.jsonl` was 35 KB and growing | software (ops) | the driver ran python without `-u`, so a healthy long step looks like a dead job to anyone reading the log. A reviewer -- or a teammate -- may kill working work on that evidence. | `run_gates_v2.sh` runs `python -u`; the per-run `train_log.jsonl` remains the authoritative live signal and is written line-buffered | n/a (ops) | r11..r17 |


## The pattern worth seeing, not the individual bugs

Entries **1, 2, 3 and 9** are the same failure in four places: *a defect that produces a
plausible-looking loss curve, or a plausible-looking artifact, while silently not doing
part of the job.* None of them crashes, none of them makes a number look wrong, and
three of the four would have passed any check that only asks whether the loss went down.

* **1** -- every supervised value's first token got no gradient. The curve still fell.
* **2** -- no tag and no EOS was ever trained. The curve still fell.
* **3** -- resume discarded the AdamW moments. The gradient and the sample IDs matched,
  so the next-loss check said "resume works".
* **9** -- the chain decoded at 1x10 while the config said 5x10. The predictions file
  would have been well formed and wrong.

What caught each one was comparing against an INDEPENDENTLY computed expectation --
offset mapping against prefix counting, the supervised-token count against the span
tiling, a resumed run against an uninterrupted control, the slot map against the budget
-- not inspecting the output on its own. That is the check worth repeating on anything
new here, and it is why the gates compare rather than merely report.


## Open / accepted

- **masking.py: RESOLVED upstream 2026-12-25.** Entries 1 and 2 were worked around in
  `collate.py` because three other agents depend on `masking.py`. The team lead has since
  wired `masking.encode_example` to delegate to `collate.encode_example_offsets` whenever
  the tokenizer is fast, keeping the prefix path only for slow tokenizers. There is now
  one span implementation and the broken one is unreachable from the real tokenizer.
  `encode_example_offsets` is therefore load-bearing for another module: its signature is
  frozen and it is not to be deleted without telling the team lead first.
- **The overfit gate on hand-written records is memorisation, not a result.** r04/r05/r06
  passed 16/16 on records we wrote ourselves. They prove the machinery learns, masks,
  stops, saves, reloads and generates. `run_gates_v2.sh` reruns the same gates as
  r11..r14 on the data owner's real 12-record panel; until those are collected, no
  learning claim on this corpus is supported.
- **The repeated-label imbalance sub-gate rests on a synthetic group.** The corpus
  supplied no group with a real imbalance of >=3 rows on one reference at this panel
  size, so HWM-04 from the hand-written panel is kept and every group in the report is
  marked `corpus` or `synthetic_handwritten`. The sub-gate is neither dropped nor
  promoted.
- **r07/r08/r09/r10 ran but were not collected** (ledger #8). M3-R overfit, the
  real-weight resume gate, the one-to-many stress test and the M3 autonomous chain all
  started and are not observable until gcloud auth is restored. They are NOT reported as
  passing; `GATES.md` marks them "RAN, NOT COLLECTED".
- **EOS disagreement in the pinned checkpoint.** `tokenizer_config.json` says
  `<|im_end|>` (151645); `config.json` and `generation_config.json` say 151643
  (`<|endoftext|>`, also the pad token). Training appends 151645;
  `backbone.generation_eos_ids` passes it explicitly to `generate`. Not a defect we
  introduced and not one we can fix in the frozen checkpoint, so it is recorded instead.
