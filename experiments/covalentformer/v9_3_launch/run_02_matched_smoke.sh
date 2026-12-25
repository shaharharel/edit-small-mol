#!/usr/bin/env bash
# v9.3 item 5, stage 2: the small MATCHED sampler smoke, gated on stage 1.
#
# Item 3's correction: the previous script ran 221 grouped units against 927 row-uniform
# rows at the same accumulation -- six optimizer steps against twenty-eight. That is a
# comparison of step counts wearing a sampler's name.
#
# Here STEPS, ACCUM and therefore the LR schedule and the example budget are set once and
# used by both arms, so selection is the only difference. A consequence, stated rather
# than hidden: at equal steps grouped cycles its 221 groups about four times while
# row-uniform covers its 927 rows about once. That IS the comparison -- equal gradient
# budget, different selection. Equal EPOCHS is what produces unequal steps.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source experiments/covalentformer/v9_3_launch/lib_gate.sh

export PYTHONPATH=src
R=${R:-/mnt/bescratch/covf_v93_runs}
PANELS=${PANELS:-/mnt/bescratch/covf_v93_panels}
TRAIN=${TRAIN:-$PANELS/matched_core_train_v1.jsonl}
EPISODES=${EPISODES:-128}
STEPS=${STEPS:-28}            # IDENTICAL for both arms
ACCUM=${ACCUM:-32}            # IDENTICAL for both arms

require_disk 20
require_gpu_free
require_file "$TRAIN" "matched training panel"

# STAGE 1 MUST HAVE PASSED. Each is checked, not assumed.
for task in M1 M3-M M2 M3-R; do
  require_verdict "$R/g1_overfit_$task/overfit_gate.json" PASS
done
require_verdict "$R/g2_resume/resume_comparison.json" PASS
log "stage 1 verified: four overfit gates and the resume gate all passed"

# M3-M probes the completion-fanout axis, M3-R the target-repetition axis. M1 and M2 are
# skipped: measured on THIS panel they are identical to M3-M on both axes.
for CMP in M3-M:completion_fanout M3-R:target_repetition; do
  task=${CMP%%:*}; axis=${CMP#*:}
  for samp in grouped row_uniform; do
    d=$R/s2_${task}_${samp}
    log "=== matched smoke: $task / $samp (steps $STEPS, accum $ACCUM, axis $axis) ==="
    $PY -u -m covalentformer_model.cli train --records "$TRAIN" --run-dir "$d" \
        --tasks "$task" --arms M1 M2 M3-R M3-M --max-episodes "$EPISODES" \
        --sampler "$samp" --comparator-axis "$axis" --exclude-disconnected \
        --rank 32 --alpha 64 --dropout 0.05 --lr 1e-4 \
        --accum "$ACCUM" --steps "$STEPS" --save-every 0 2>&1 | grep -vE 'it/s\]|it\]'
    persist_resolved "$d"
    require_file "$d/train_$task.json" "training evidence"
  done
done

# The match is ASSERTED from the artifacts, not trusted from the flags.
$PY - "$R" "$STEPS" "$ACCUM" <<'PYEOF'
import json, sys, os
R, steps, accum = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = []
for task in ('M3-M', 'M3-R'):
    for samp in ('grouped', 'row_uniform'):
        f = os.path.join(R, 's2_%s_%s' % (task, samp), 'train_%s.json' % task)
        d = json.load(open(f))
        m, e = d['matched_comparison'], d['realized_exposure']
        rows.append((task, samp, m, e, d.get('supervised_tokens')))
        assert m['optimizer_steps'] == steps, (f, m['optimizer_steps'])
        assert m['effective_batch'] == accum, (f, m['effective_batch'])
        assert m['examples_consumed'] == steps * accum, (f, m['examples_consumed'])
print('%-6s %-11s %6s %6s %9s %9s %7s %7s' % (
    'task', 'sampler', 'steps', 'batch', 'examples', 'sup_tok', 'promptC', 'prodC'))
for task, samp, m, e, tok in rows:
    print('%-6s %-11s %6d %6d %9d %9s %7.3f %7.3f' % (
        task, samp, m['optimizer_steps'], m['effective_batch'], m['examples_consumed'],
        tok, e['prompt_coverage'], e['product_coverage']))
print('\nBASELINE r09 (hand-written panel, UNMATCHED): grouped and row_uniform both gave')
print('mean_reference_recall 0.9167 -- the old comparison had no power to show a')
print('difference even before the step-count mismatch. Read the matched numbers above')
print('AGAINST that: a difference appearing now is a result, and a difference still')
print('absent is also a result. Neither reads correctly if the old comparison is')
print('mistaken for a fair test that found nothing.')
print('\nMATCH HELD: steps, effective batch and example budget identical across samplers.')
print('Supervised-token differences are a CONSEQUENCE of selection (the chosen examples '
      'differ in length), not a mismatch of budget.')
PYEOF

log "=== STAGE 2 COMPLETE ==="
