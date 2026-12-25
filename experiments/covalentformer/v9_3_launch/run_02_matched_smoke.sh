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
: "${TRAIN:?TRAIN is required and has no default -- pass the panel explicitly}"
EPISODES=${EPISODES:-128}
# BOTH step counts, not one. 28 matches row-uniform's natural epoch on this panel and
# makes grouped cycle ~4x; 6 matches grouped's and truncates row-uniform to a fifth of its
# rows. Picking either hands one sampler its best case and calls the result a sampler
# comparison -- a choice wearing a measurement's clothes. 6 is a fifth of 28, so both
# points cost ~1.2x one run, and after r09 (two samplers byte-equal at 0.9167) a single
# point is especially unsafe.
#
# NEITHER is the operating point. The real runs are 512 episodes / accum 16 / 3 epochs =
# 169 grouped steps, where BOTH samplers repeat. These two are points on a curve whose
# operating region is above both: if they disagree, that argues for looking at the curve
# at the real budget, NOT for extrapolating from either end.
STEP_POINTS=${STEP_POINTS:-"6 28"}
ACCUM=${ACCUM:-32}            # IDENTICAL for both arms at both points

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
for STEPS in $STEP_POINTS; do
for CMP in M3-M:completion_fanout M3-R:target_repetition; do
  task=${CMP%%:*}; axis=${CMP#*:}
  for samp in grouped row_uniform; do
    d=$R/s2_${task}_${samp}_s${STEPS}
    log "=== matched smoke: $task / $samp (steps $STEPS, accum $ACCUM, axis $axis) ==="
    $PY -u -m sarsmith_model.cli train --records "$TRAIN" --monitor "$MONITOR" --run-dir "$d" \
        --tasks "$task" --arms M1 M2 M3-R M3-M --max-episodes "$EPISODES" \
        --sampler "$samp" --comparator-axis "$axis" --exclude-disconnected \
        --rank 32 --alpha 64 --dropout 0.05 --lr 1e-4 \
        --accum "$ACCUM" --steps "$STEPS" --save-every 0 2>&1 | grep -vE 'it/s\]|it\]'
    persist_resolved "$d"
    require_file "$d/train_$task.json" "training evidence"
  done
done
done

# The match is ASSERTED from the artifacts, not trusted from the flags.
$PY - "$R" "$STEP_POINTS" "$ACCUM" <<'PYEOF'
import json, sys, os
R, points, accum = sys.argv[1], [int(x) for x in sys.argv[2].split()], int(sys.argv[3])
print('BASELINE r09 (hand-written panel, UNMATCHED): grouped and row_uniform both gave')
print('mean_reference_recall 0.9167 -- the old comparison had no power to show a')
print('difference even before the step-count mismatch. Read what follows AGAINST that: a')
print('difference appearing now is a result, a difference still absent is also a result,')
print('and neither reads correctly if the old comparison is taken for a fair test that')
print('found nothing.')
print()
print('%-6s %-6s %-11s %6s %6s %9s %9s %7s %7s' % (
    'steps', 'task', 'sampler', 'steps', 'batch', 'examples', 'sup_tok', 'promptC',
    'prodC'))
seen = {}
for steps in points:
    for task in ('M3-M', 'M3-R'):
        for samp in ('grouped', 'row_uniform'):
            f = os.path.join(R, 's2_%s_%s_s%d' % (task, samp, steps),
                             'train_%s.json' % task)
            d = json.load(open(f))
            m, e = d['matched_comparison'], d['realized_exposure']
            # The match is ASSERTED from the artifact, not trusted from the flags.
            assert m['optimizer_steps'] == steps, (f, m['optimizer_steps'])
            assert m['effective_batch'] == accum, (f, m['effective_batch'])
            assert m['examples_consumed'] == steps * accum, (f, m['examples_consumed'])
            seen[(steps, task, samp)] = (m, e, d.get('supervised_tokens'))
            print('%-6d %-6s %-11s %6d %6d %9d %9s %7.3f %7.3f' % (
                steps, task, samp, m['optimizer_steps'], m['effective_batch'],
                m['examples_consumed'], d.get('supervised_tokens'),
                e['prompt_coverage'], e['product_coverage']))
print()
print('MATCH HELD at every point: steps, effective batch and example budget identical')
print('across samplers. Supervised-token differences are a CONSEQUENCE of selection (the')
print('chosen examples differ in length), not a mismatch of budget.')
print()
print('TWO POINTS, NOT ONE. 28 matches row_uniform\'s natural epoch on this panel and')
print('makes grouped cycle ~4x; 6 matches grouped\'s and truncates row_uniform to a fifth')
print('of its rows. Either alone hands one sampler its best case.')
print('  same ranking at both  -> robust to the budget choice, a stronger claim than')
print('                           either point supports alone')
print('  ranking flips         -> "which sampler is better" is ill-posed at a single')
print('                           budget. That is the FINDING, not a failed experiment.')
print('  identical at both     -> still underpowered, per r09 above. NOT "no effect".')
print()
print('NEITHER POINT IS THE OPERATING POINT. The real runs are 512 episodes / accum 16 /')
print('3 epochs = 169 grouped steps, where BOTH samplers repeat; 6 and 28 sit below that')
print('region on both. So nothing here settles the sampler question for the 512-episode')
print('run. If the two points disagree, that argues for measuring the curve at the real')
print('budget, not for extrapolating from either end.')
PYEOF

# The match is ASSERTED from each artifact, never trusted from the flags that produced it.
# Both step points are read, because picking one hands an arm its best case and calls the
# result a sampler comparison.
$PY - "$R" "$STEP_POINTS" "$ACCUM" <<'PYEOF'
import json, os, sys
R, points, accum = sys.argv[1], [int(x) for x in sys.argv[2].split()], int(sys.argv[3])
print('%-6s %-11s %5s %6s %6s %9s %9s %7s %7s' % (
    'task', 'sampler', 'pt', 'steps', 'batch', 'examples', 'sup_tok', 'promptC', 'prodC'))
for steps in points:
    for task in ('M3-M', 'M3-R'):
        for samp in ('grouped', 'row_uniform'):
            # The run dir carries the step-point suffix the loop created. An earlier copy of
            # this block read s2_<task>_<samp> with no suffix and would have raised
            # FileNotFoundError -- loudly, which is the only reason it was survivable.
            f = os.path.join(R, 's2_%s_%s_s%d' % (task, samp, steps),
                             'train_%s.json' % task)
            d = json.load(open(f))
            m, e = d['matched_comparison'], d['realized_exposure']
            assert m['optimizer_steps'] == steps, (f, m['optimizer_steps'])
            assert m['effective_batch'] == accum, (f, m['effective_batch'])
            assert m['examples_consumed'] == steps * accum, (f, m['examples_consumed'])
            print('%-6s %-11s %5d %6d %6d %9d %9s %7.3f %7.3f' % (
                task, samp, steps, m['optimizer_steps'], m['effective_batch'],
                m['examples_consumed'], d.get('supervised_tokens'),
                e['prompt_coverage'], e['product_coverage']))
print()
print('MATCH HELD at every point: steps, effective batch and example budget identical')
print('across samplers. Supervised-token differences are a CONSEQUENCE of selection -- the')
print('chosen examples differ in length -- and not a mismatch of budget.')
PYEOF

log "=== STAGE 2 COMPLETE ==="
