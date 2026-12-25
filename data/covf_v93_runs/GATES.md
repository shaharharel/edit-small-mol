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
