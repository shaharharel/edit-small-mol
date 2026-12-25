# Implementation status — v9.3 model development

Commit of record: see `git log` in this package (`COMMIT.txt`).

## Implemented and tested (CPU only, no model loads)
| area | file | state |
|---|---|---|
| Task serialization, 4 complete + 6 partial | `tasks.py` | DONE, 20 tests |
| Completion-only loss masks, boundary assertion | `masking.py` | DONE |
| Per-field loss with explicit causal shift | `masking.py::field_losses` | DONE (takes supplied logits) |
| Tokenizer round-trip guard | `masking.py::assert_round_trip` | DONE |
| Grouped sampling, rotation without replacement | `sampling.py` | DONE |
| Fanout report, sampler state save/load | `sampling.py` | DONE |
| Row-uniform comparator | `sampling.py::row_uniform_order` | DONE |
| Pocket modes none/residues/contacts | `tasks.py::render_pocket` | DONE, both strings verbatim from their emitters |

## NOT implemented
- **No LoRA training loop.** No optimizer step, no PEFT wiring, no adapter attach/detach.
- **No checkpoint saving or reloading.**
- **No inference or generation.** No decode path, no plan→product chaining for M3.
- No real-weight overfit gate, no one-to-many stress test, no dev run.
- No data loader over the real corpus — `Record` is fed by the caller.
- X→Y (`P-XY`) is implemented but **disabled by default**, as are all partial tasks.

`field_losses` computes loss from logits a caller supplies. Nothing here loads a model.

## Gates that must pass before any training claim
1. Real-weight overfit: 8–16 short records, ≥80% greedy exact product recovery, LoRA
   tensors change, frozen parameters do not, reload reproduces output.
2. Adapter switch proven to restore the correct weights, no KV cache carried across queries.
3. One-to-many stress test against a matched single-answer control.
