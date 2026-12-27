# v9.3 model development — configs, launch commands and caveats (low-token slice)

Nothing here has been trained. This records what the slice assumes so a later run
does not re-derive it.

## Versions of record
- Evaluator commit: **bfdbd1a** (`One method, one checkpoint — and only one copy of the rule`).
  Earlier scored artifacts carry `evaluator_commit` themselves; the rule baselines read
  `bfdbd1ad7b0c57d67d31192625be0e3e84027a84`.
- Backbone: ChemDFM-v2.0-14B, rev `b3b1d2143bb3e307e6b6dae794f6e9b0a83a45ef`,
  staged on A100-B at `/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B`.
- Template: **the pinned model's own chat template** via `apply_chat_template`
  (`TEMPLATE_VERSION = 'chemdfm-official-v1'`), NOT the Alpaca format v6/v6cap3 used.
  This costs comparability with every v6/v7/v8 number — that is a known, accepted cost,
  and `assert_round_trip` plus the prefix assertion in `encode_example` are the checks
  that make the switch safe.
- Split seed: 20261222, grouped by paper/DOI, 75/10/15 target. **Not frozen.**

## Pocket

Six partial-field tasks exist, all disabled by default: P-XY (X→Y, objective-free
transformation warm-up), P-H, P-S, P-HY, P-MH, P-MS.
`pocket_mode ∈ {none, residues, contacts}` is a logged condition, defaulting to **none**.
Both existing serializations are preserved byte-for-byte from their emitters and neither
is extended:
- `residues` — `add_residue_block_to_corpus.py:50`, one line, ~40 tokens.
- `contacts` — `build_w3_pocket_prompts.py:294`, the v6cap3 per-atom table; a real
  v6cap3 prompt runs 2,731 chars / ~960 prompt tokens against ~100 for the answer.
  Reference prompt: `data/pocketpair_lit_v54_cap3/sft_pocket.jsonl`.

## LoRA / optimizer (from the roadmap, unverified against real module names)
rank 32, alpha 64, dropout 0.05, attention+MLP projections; BF16 frozen backbone,
cache disabled while training, microbatch 1, accumulation 16 (smoke) / 32 (dev);
AdamW, LR 1e-4, 3% warm-up, grad-norm clip 1.0. Context 2048 only after measuring real
lengths — `encode_example(max_len=...)` **refuses** an over-length example rather than
truncating a target.

## Launch commands (not yet run)
    # CPU fixtures — the only thing executed so far
    PYTHONPATH=src python -m pytest tests/sarsmith_model -q

    # Real-weight overfit gate, 8–16 short records, before any dev run
    # Target: >=80% greedy exact product recovery, LoRA tensors change, base frozen.
    PYTHONPATH=src python experiments/covalentformer/v9_3_1/train_m.py \
        --model /mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B \
        --task M3-M --pocket-mode none --records <tiny.jsonl> \
        --rank 32 --alpha 64 --lr 1e-4 --microbatch 1 --accum 16 --overfit

## Outstanding data caveats these models must not forget
1. **1,645 contested eligibility rows** (251 publications, 11.0% of passing Claude papers)
   carry `unit_self_contradiction` AND `use_quantitative`; 791 also carry design-reasoning
   eligibility. Shipped as an explicit three-state flag, tables untouched, two regression
   tests intentionally RED. ~95% are detector warnings, not confirmed errors.
2. **Structure mapping is shared between engines**: parent and product SMILES are
   byte-identical on 80/80 paired cases (9,967 chars, zero divergence) including six
   shared WRONG structures. Cross-engine agreement cannot verify the mapper. Structure
   faults run ~6% of audited cases and every one preserves molecular formula exactly,
   so no formula or InChIKey-vs-name check detects them.
3. **FGFR4 exclusions widen on the combined corpus**: 4→8 papers, 99→258 molecules,
   283/157,468 pairs. Apply to training, retrieval, rule vocabularies AND examples.
   Recompute on the final tables before any freeze.
4. **No single `quantitative_eligible` boolean**: 20,039/164,302 outcomes (12.2%) disagree
   across the absolute/relative/directional families.
5. Rule-baseline vocabulary is the development build (9,268 transforms, `is_frozen: false`).

---

# Tokenizer and template evidence (measured 2026-12-25, training owner)

Measured, not assumed. Source of truth:
`/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B` on A100-B.

## Template
- `TEMPLATE_VERSION = 'chemdfm-official-v1'` — the checkpoint's OWN chat template via
  `apply_chat_template`. It is standard Qwen2.5 ChatML; there is no Alpaca path anywhere
  in `src/sarsmith_model/` and
  `test_tokenizer_real.py::test_template_is_the_models_own_and_there_is_no_alpaca_path`
  greps the shipped modules to keep it that way.
- `chat_template` sha256 = `44d5f08f3f72b837eaad09f13a54c1f9f4eb58d75240334548b7fd52a5437fa5`
- rendered probe sha256 = `7305118314e0c1cf7251f9b79cc6b9222e9d2d4a5ff501a082e74634385061fa`
  for `[{system: 'You are a medicinal chemist.'}, {user: 'PROBE'}]`,
  `add_generation_prompt=True`.
- **Both hashes are identical under transformers 4.46.3 (local CPU) and 5.9.0 (A100-B)**,
  so the rendered prompt is byte-identical across the two environments.
- Rendered shape: `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`

## Tokenizer and token IDs
- Class `Qwen2TokenizerFast` (reported as `Qwen2Tokenizer`, `is_fast=True`, on
  transformers 5.9.0). **Fast only** — `collate.encode_example_offsets` refuses a slow
  tokenizer, because offset mapping is what makes the field spans correct.
- `len(tok) = 151665`, `config.vocab_size = 152064`.
- `<|im_start|>` = 151644, `<|im_end|>` = 151645, `<|endoftext|>` = 151643.
- Field markers use EXISTING tokens, no vocabulary additions:
  `<product>` -> `['<','product','>']`, `</product>` -> `['</','product','>']`,
  `<hypothesis>` -> `['<h','ypo','thesis','>']`, `<strategy>` -> `['<','strategy','>']`.

## EOS and stopping — the checkpoint disagrees with itself
- `tokenizer_config.json`: `eos_token = <|im_end|>` (151645). **This is what training
  appends** and what ChatML emits.
- `config.json` and `generation_config.json`: `eos_token_id = 151643` (`<|endoftext|>`),
  which is ALSO `pad_token`. Left in place, `generate` would not stop.
- Resolution: `backbone.generation_eos_ids(tok)` returns `[151645]` and every decode
  passes it explicitly. `pad_token_id` (151643) is distinct from the trained EOS, so
  padding never masks the stop token out of the loss.

## Field spans — how a boundary-straddling token is assigned
`masking.encode_example` derives spans by re-tokenizing growing prefixes. **That is
wrong on this tokenizer** (FAILURE_LEDGER #1): Qwen2 BPE merges `>` with the value's
first character and the value's last with `</`, so 46/76 adversarial values mis-span and
the first token of every supervised value gets no gradient.

`collate.encode_example_offsets` uses `return_offsets_mapping=True` on the full
sequence. **Rule: a token belongs to a field iff its character interval overlaps the
field's VALUE interval by at least one character.** A straddling token is therefore
scored inside the field, and `_structure` (tags + EOS) takes only what no field claimed,
so every supervised token is scored exactly once. Verified on the real weights
(`r02_probe/probe_backbone.json`, `decoded_span_table_example`):

    hypothesis  94-108  'the para ethoxy group is the primary site of O-dealkylation'
    strategy   115-128  'replace the ethoxy with a cyclopropyloxy group'
    product    132-154  '>O(C1CC1)c1ccc(cc1)C(=O)Nc1ccccc1'
    _structure  90-94   '<hypothesis>'
    _structure 108-115  '</hypothesis><strategy>'
    _structure 128-132  '</strategy><product'
    _structure 154-158  '</product><|im_end|>'

## Fetching the tokenizer for CPU tests
About 5 MB, against 28 GB of weights:

    mkdir -p data/covf_v93_runs/_tokenizer/ChemDFM-v2.0-14B
    cd data/covf_v93_runs/_tokenizer/ChemDFM-v2.0-14B
    for f in vocab.json merges.txt tokenizer_config.json special_tokens_map.json \
             added_tokens.json config.json generation_config.json; do
      gcloud compute scp --zone us-central1-b --project braided-course-312015 \
        ai-gpu-a100-b:/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B/$f .
    done

Or point the tests elsewhere with `SARSMITH_CHEMDFM_TOKENIZER=/path/to/tokenizer`.

**On any host that already has the backbone, fetch nothing — point the variable at the weights.**
The real checkpoint directory carries `tokenizer_config.json`, `special_tokens_map.json` and
`added_tokens.json`, which is enough; measured by the coordinator on A100-B against `b93b464`:

    SARSMITH_CHEMDFM_TOKENIZER=/mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B \
      CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m pytest \
      tests/sarsmith_model/test_checkpoint_resume.py -q
    # 5 passed in 19.34 s

`CUDA_VISIBLE_DEVICES=""` so a CPU test can never claim a GPU mid-training.

**These five tests SKIP by default, on every host.** The fallback path
`data/covf_v93_runs/_tokenizer/ChemDFM-v2.0-14B` is under the gitignored `data/` tree and exists
only if somebody ran the copy above, so a fresh clone skips them silently — including
`test_a_partial_adapter_restore_is_refused`, which guards a partial restore being a silently
different model. A test that skips on every machine is a test nobody has, and it reports as a
green run. If you are changing `checkpoint.py`, set the variable: the local suite will not tell
you that the resume path went unexercised.

# Measured hardware numbers (A100-B, 2026-12-25)

| quantity | value |
|---|---|
| weights load | 17.1 s |
| memory after load, BF16 | 28.02 GiB allocated / 28.05 reserved |
| peak, 1 adapter, fwd+bwd+AdamW, 136–168 tok | 30.20 GiB allocated / 30.62 reserved |
| memory with all 4 adapters resident | 35.5 GiB (of 40 GiB) |
| seconds per microbatch (microbatch 1, checkpointing on) | 0.673 s |
| sequence tokens/s | ~220 (fixed overhead dominates at <200 tokens) |
| derived: seconds per optimizer step | ~10.8 s at accum 16, ~21.5 s at accum 32 |
| trainable per arm, rank 32 | 137,625,600 params / 672 tensors / 0.92% |
| frozen | 14,770,033,664 params |
| target modules (discovered) | q,k,v,o_proj + gate,up,down_proj, 48 each; lm_head excluded |
| token lengths, hand-written panel, pocket none | median 129, p95 157, max 168 |

# Runnable commands (all verified)

    # CPU gates (real tokenizer + tiny real Qwen2; ~12 s)
    PYTHONPATH=src python -m pytest tests/sarsmith_model -q

    # On A100-B, PYTHONPATH=src, python = ~/miniconda3/envs/quris/bin/python
    M=/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B
    P=/mnt/bescratch/covf_v93_panels/handwritten_overfit_v1.jsonl
    R=/mnt/bescratch/covf_v93_runs

    python -m sarsmith_model.cli lengths  --records $P --run-dir $R/r01_lengths --max-len 2048
    python -m sarsmith_model.cli probe    --records $P --run-dir $R/r02_probe --tasks M2 --n-probe 6
    python -m sarsmith_model.cli adapters --records $P --run-dir $R/r03_adapters --rank 32 --alpha 64 --lr 1e-4
    python -m sarsmith_model.cli overfit  --records $P --run-dir $R/r04_overfit_M1 --tasks M1 \
        --rank 32 --alpha 64 --lr 1e-4 --accum 16 --steps 40 --max-new-tokens 48 --hand-written --save-adapter
    python -m sarsmith_model.cli resume   --records $P --run-dir $R/r06_resume --tasks M1 --steps 8 --accum 4
    python -m sarsmith_model.cli resume   --records $P --run-dir $R/r06_resume --tasks M1 --steps 8 --accum 4 \
        --resume-from $R/r06_resume/ck_step_004          # a genuinely fresh process
    python -m sarsmith_model.cli resume-compare --run-dir $R/r06_resume
    python -m sarsmith_model.cli onetomany --records /mnt/bescratch/covf_v93_panels/handwritten_onetomany_v1.jsonl \
        --run-dir $R/r07_onetomany --tasks M3-M --steps 20 --accum 8 --k 8
    python -m sarsmith_model.cli infer    --records $P --run-dir $R/r08_m3 --tasks M3 \
        --adapter-path M3-R=$R/r04_overfit_M3-R/adapter_final M3-M=$R/r04_overfit_M3-M/adapter_final

---

## The single configuration path (appended 2026-12-25, training owner)

Every operation now takes ONE config file and is dispatched through `bin/sars`, so a run
is reproducible from the config plus the commit. `cli.py` echoes the resolved
configuration at the start of every run and writes it to
`<run_dir>/resolved_config.json`, so a log says what actually ran rather than what the
default was at the time.

```
bin/sars overfit configs/covf_dev_smoke.json
bin/sars train   configs/covf_dev_smoke.json
bin/sars resume  configs/covf_dev_smoke.json <CKPT_DIR>
bin/sars test
```

An explicitly given flag always overrides the config value, so a one-off override never
requires editing the shared config file. `cli.main` records which flags were actually
typed and only fills the rest from the config.

### The three deliberate nulls, and what enforces each

| Config key | Null means | Enforced by |
|---|---|---|
| `lora.target_modules` | inspect `named_modules()` at load, fail loudly rather than guess | `backbone.discover_linear_targets` enumerates real `nn.Linear` leaves under `.layers.`, skips `lora_*`/`base_layer`, excludes `lm_head`; the discovered list goes into every run's evidence file. Measured on the pinned checkpoint: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, 48 of each. |
| `train.max_seq_len` | measure first; never truncate a target or cut a SMILES | `cli lengths` measures; once a number is set an over-length example is EXCLUDED and written to `excluded_examples.jsonl` with its length. Measured on the dev panel: p50 129, p90 151, p99 158, max 168 tokens — nothing is near 2048. |
| `backbone.allow_alpaca_fallback` | there is no path that can flip it true | `load_config` refuses a config that sets it true; `test_tokenizer_real.py::test_template_is_the_models_own_and_there_is_no_alpaca_path` greps every `.py` in the package for `### instruction` / `### response`. |

`load_config` also refuses a `backbone.template_version` that is not the one this package
renders, and refuses `train.microbatch != 1` (this trainer is microbatch 1 with gradient
accumulation and never packs examples).

### Decoding goes through the inference owner's path

`cli infer` no longer has a decoder of its own. It loads the arm — `backbone.build_arm`
plus `checkpoint.load_trainer_state`, which is the loading policy of record for precision,
quantization, target modules and activation checkpointing — then hands the already-loaded
model to `inference.PeftAdapterBackend.from_arm`, which only decodes, and calls
`inference.decode_chain` / `decode_direct`. One loading policy and one slot/seed/parse
implementation, so a scored run and the adapter gate run the same model under one name.

Adapter checkpoint ids are stamped with the **training step** (`step1200`), read from the
checkpoint's own `meta.json`, not a content hash of the adapter directory. A scored row
therefore names a training step, and step 400 cannot be averaged with step 1200 of the
same arm.

The chain raises unless `n_plans * n_products == budget_k`: the shape IS the budget, and
prefix(50) of a 10x10 run is not the 5x10 run.

### Panels

| Purpose | File | Note |
|---|---|---|
| Overfit gate | `data/covf_v93_panels/overfit_v1.jsonl` | 12 real records, one distinct product per plan group |
| Training | `matched_core_train_v1.jsonl` | 4,026 rows / 512 episodes / 448 papers |
| Dev | `matched_core_dev_v1.jsonl` | 584 rows, publications disjoint from train |
| One-to-many | `ONETOMANY_PANEL.json` **plus** `handwritten_onetomany_v1.jsonl` | `load_records` accepts a comma-separated list; the corpus supplied no real repeated-label imbalance of >=3 rows, so the synthetic group is kept and every group in the report is marked `corpus` or `synthetic_handwritten` |

`load_records` reads the group-structured `.json` panel by expanding each reference to as
many rows as the corpus carried (`raw_rows_per_reference`). Expanding it to one row each
would silently delete the imbalance the gate exists to measure.

---

## Resolved loss weighting, including formatting tokens (2026-12-25)

Documentation of what the code DOES. No loss experiments were run and none are
proposed here.

### The weights, as resolved rather than as configured

All four arms resolve to **uniform 1.0 on every field present in the example**,
verified across 12 runs by calling the trainer's own `field_weights()` rather than
reading the config. `field_losses` takes the mean token cross-entropy *within* each
field, then a weighted mean over the fields **actually present**, normalised by the
sum of the weights of those present fields.

Two consequences of normalising over *present* fields, both deliberate:

- An example missing a field is not penalised for it and does not dilute the others.
- Because the divisor is the present-field weight sum, **a field's share depends on
  how many other fields that example carries.** In M2 (hypothesis, strategy, product)
  each field holds 1/3; in M3-M (product alone) product holds 1/1. The arms therefore
  do not weight `product` equally against each other, and that is a property of the
  task specs, not of the weights table. Reading "uniform 1.0" as "product counts the
  same in M2 and M3-M" is the misreading this paragraph exists to prevent.

### Formatting tokens: labelled, and weighted ZERO by construction

`encode_example` sets `labels = [IGNORE_INDEX] * len(prompt_ids) + ids[len(prompt_ids):]`
— so **every completion token carries a real label**, including the `<product>`-style
tags, the separators between fields, and the appended EOS.

But `field_losses` iterates over `field_spans` and sums only positions inside them.
**The loss is span-indexed, not label-indexed.** A completion token that carries a
label but falls outside every field span is never visited, and so contributes
nothing and receives no gradient.

Verified rather than inferred — with 16 labelled completion positions of which 6 lie
inside the single field span:

```
grad inside  the field span : 1.978
grad outside the field span : 0.000
_token_counts reported      : {'product': 6}
```

So the resolved treatment is:

| token class | label | contributes to loss |
|---|---|---|
| prompt | `IGNORE_INDEX` | no |
| field value (product / hypothesis / strategy) | real | **yes, weight 1.0** |
| tags and separators inside the completion | real | **no — zero gradient** |
| appended EOS | real | **no — zero gradient** |

### The EOS consequence, stated because it is load-bearing

**No arm is trained to emit EOS.** The stop token sits outside every field span and
receives no gradient in any of the four tasks.

Generation nevertheless terminates, and the overfit gates reach 1.000 exact product
recovery. That works because the pinned ChemDFM chat template already emits
`<|im_end|>` (151645) and the base model was trained to produce it — so termination
is **inherited from the backbone, not learned by the adapter.**

This is the same shape as the `--frozen` warning elsewhere in the CLI: "a freshly
initialised LoRA has B=0 and is mathematically the identity, so the outputs would
very likely be right — which is exactly why this must be explicit." Stopping
behaviour is currently correct for a reason we did not arrange, and a reader of the
gate numbers cannot tell that from the numbers. If a future change moves the span
boundary to include the closing tag, or relaxes `strict_tags` parsing, **this is the
assumption that silently stops holding.**

Not proposing a change: the order says document the existing weighting and run no
loss experiments. Recorded so that the next person to touch span construction knows
what is resting on it.
