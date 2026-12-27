# target_modules for this arm, recovered externally because the artifact does not carry it

    --target-modules q_proj v_proj

Read from `/proc/<pid>/cmdline` on ai-gpu-a100 at 2026-12-27T22:4xZ, while the process was alive.

## Why this file exists

`resolved_config.json` in this directory records `rank 32`, `alpha 64`, `dropout 0.05`, `lr 3e-05`
-- **every knob this arm SHARES with the r32 control** -- and the key `target_modules` appears
**0 times**. Not present-with-None: absent. So from the artifact alone this arm is
indistinguishable from the r32 control, while being the Q/V-only arm whose entire identity is
which modules it adapts.

`/proc` was the only route and it closed when the process exited, which is why the value is
written down here rather than left recoverable.

Fixed forward in `cli.py` (commit e8699cd8ff8f): `target_modules` and `train_diagnostic` now enter
both the echoed key list and `flag_provenance`. Every arm launched after that revision records
them; this arm predates it.

## The rest of the configuration, from the artifact

    task        M3-R
    panel       matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl   (core safe, 7,569 rows)
    monitor     reasoning_monitor_v2.jsonl                            (117 rows)
    diagnostic  TRAIN_DIAGNOSTIC_core_v1.jsonl                        (sha 6e0659ab852f5b9b)
    lr 3e-5 explicit · epochs 5 · eval every 10 · patience 1.0 epoch · save-every 150
