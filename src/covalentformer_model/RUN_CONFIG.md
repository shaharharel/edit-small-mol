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
    PYTHONPATH=src python -m pytest tests/covalentformer_model -q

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
