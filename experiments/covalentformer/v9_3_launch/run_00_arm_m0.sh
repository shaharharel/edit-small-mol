#!/usr/bin/env bash
# v9.3 arm M0: FROZEN ChemDFM on the 16-query development panel.
#
# TWO INVOCATIONS, not one, because the two M0 methods need different budgets:
#
#     M0-Y     runs task M1  -> 192
#     M0-HSY   runs task M2  -> 384
#
# because M2 exceeds 192 in 8.1% of gold corpus rows. One invocation covering both would
# truncate the M0-HSY stream while still producing a number for every query -- the
# budget-keyed-on-method-not-task defect, which this repo has already shipped once.
#
# The budget is NOT passed on the command line. It resolves from the MethodSpec through
# inference.decoding_for_method, and measured, the --max-new-tokens flag is a NO-OP
# against that resolution: passing 8 still yields 192. So this script asserts the resolved
# value from each artifact rather than instructing it -- an explicit flag would read as
# control the script does not have, and would look reassuring precisely when the
# resolution had gone wrong.
#
# 32 (query, method) cells x 50 attempts = 1,600 attempts, ~1.5 h at the measured
# 3.39 s/attempt. NOT 800: M0-Y and M0-HSY are two methods over 16 queries.
#
# --frozen attaches NO adapter. Without it the task name becomes an adapter name and a
# fresh LoRA is attached, whose B=0 init makes it the identity -- so the numbers would
# look right for a reason that is PEFT's default rather than our intent.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source experiments/covalentformer/v9_3_launch/lib_gate.sh

export PYTHONPATH=src
R=${R:-/mnt/bescratch/covf_v93_runs}
PANELS=${PANELS:-/mnt/bescratch/covf_v93_panels}
# Verified on B by index weight_map and byte total: 6/6 shards, 29.5 GB.
# NOT /mnt/bescratch/_lm_ckpt/ChemDFM-v2.0-14B -- that path has no shards; the
# staged copy is one level down under OpenDFM__ChemDFM-v2.0-14B.
CKPT=${CKPT:-/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B}
# E1Dev, the primary objective-conditioned panel. 46 queries x 50 = 2,300 slots per arm.
# The 16-query mode B panel is plumbing only under the new order.
#
# The supplied artifact is a JSON ARRAY of nested {inputs, join_keys} records.
# inference.load_queries reads LINE-DELIMITED json, so it fails on this file twice over --
# not JSONL, and nested. cli.e1dev_to_jsonl reshapes it and then FEEDS load_queries rather
# than bypassing it: their input-only guard is the valuable part (a field is allowed
# because it is a KNOWN INPUT, not refused because someone enumerated its name), and
# constructing Query objects ourselves would silently discard that check.
SUPPLIED=${SUPPLIED:-$PANELS/e1dev/E1Dev_inputs.json}
QUERIES=${QUERIES:-/mnt/bescratch/covf_v93_runs/e1dev_inputs.jsonl}
N=${N:-50}

require_disk 20
require_gpu_free
require_checkpoint "$CKPT"
require_file "$QUERIES" "dev queries"
require_file data/covf_v93_runs/M0_PROMPT_CONTRACT.json "M0 prompt contract"

# Reshape, then let THEIR loader validate. Then assert the separation by rendering.
$PY - "$SUPPLIED" "$QUERIES" <<'PYEOF'
import json, re, sys
from covalentformer_model.cli import e1dev_to_jsonl
from covalentformer_model.inference import load_queries, PromptRenderer, METHODS
from covalentformer_model.backbone import load_tokenizer
supplied, out = sys.argv[1], sys.argv[2]
rep = e1dev_to_jsonl(supplied, out)
print('[panel] %d records -> %s | inputs=%s join_kept=%s'
      % (rep['n_records'], out, rep['input_fields'], rep['join_keys_kept']))
qs = load_queries(out)                      # their input-only guard runs here
assert len(qs) == 46, 'expected 46 E1Dev queries, got %d' % len(qs)

# The paper-identity guarantee, asserted by RENDERING and searching the output rather than
# by reading the renderer and concluding. The R-arm measurement put 85.4% of an apparent
# specificity gap down to paper identification, so this is not cosmetic.
R = PromptRenderer(load_tokenizer(sys.argv[3] if len(sys.argv) > 3
                                 else '/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B'))
leak = [q.query_id for q in qs
        if re.search(r'(doc_[0-9]+|e1_[0-9a-f]{6,})',
                     R.render(q.record(), METHODS['M0-Y'].task))]
if leak:
    raise SystemExit('ABORT: an identifier reached the rendered prompt for %s' % leak)
# Stronger than separation: the generation-side artifact carries NO paper_id at all.
assert all(q.paper_id is None for q in qs), 'paper_id present on a generation-side Query'
print('[panel] 46 prompts rendered, no identifier leak, paper_id absent entirely')
PYEOF'
import sys
from covalentformer_model.cli import verify_projection
from covalentformer_model.inference import load_queries, PromptRenderer, METHODS
P = sys.argv[1]
r = verify_projection(P + '/DEV_QUERY_INPUTS.json', P + '/DEV_QUERIES.json')
print('[projection] %s | stamp %s via %s' % (r['verdict'], r['source_stamp_matches'],
                                             r['stamp_convention']))
if not r['USABLE']:
    raise SystemExit('ABORT: projection NOT USABLE: %s' % r['renderable_mismatches'])
# Behavioural check of the guarantee the flat rows no longer make structurally.
import re
from covalentformer_model.backbone import load_tokenizer
qs = load_queries(P + '/dev_query_inputs_v1.jsonl')
assert len(qs) == 16, len(qs)
R = PromptRenderer(load_tokenizer(sys.argv[2] if len(sys.argv) > 2 else P + '/../_lm_checkpoints_baselines/ChemDFM-v2.0-14B'))
leaked = [q.query_id for q in qs
          if re.search(r'doc_[0-9]+', R.render(q.record(), METHODS['M0-Y'].task))]
if leaked:
    raise SystemExit('ABORT: paper_id reached the rendered prompt for %s. The R-arm '
                     'measurement put 85.4%% of an apparent specificity gap down to paper '
                     'identification, so this is not cosmetic.' % leaked)
print('[projection] 16 queries load; no doc_ id reaches any rendered prompt')
PYEOF

for MB in M0-Y:M1:192 M0-HSY:M2:384; do
  method=${MB%%:*}; rest=${MB#*:}; task=${rest%%:*}; mnt=${rest#*:}
  d=$R/a0_${method}
  log "=== arm M0 / $method (task $task, max_new_tokens $mnt, $N attempts/query) ==="
  $PY -u -m covalentformer_model.cli infer \
      --model "$CKPT" --records "$QUERIES" --run-dir "$d" \
      --tasks "$task" --method "$method" --frozen \
      --dtype bfloat16 --device-map auto \
      --decoding chemdfm_base --n-products "$N" 2>&1 | grep -vE 'it/s\]|it\]'
  persist_resolved "$d"
  require_file "$d/infer_${task}.json" "decoded stream"
  # NO --max-new-tokens is passed. The budget resolves from the MethodSpec via
  # inference.decoding_for_method, and measured, the CLI flag is a NO-OP against it --
  # passing 8 still yields 192. An explicit flag here would read as control this script
  # does not have, so the budget is ASSERTED from the artifact instead of instructed.
  $PY - "$d/infer_${task}.json" "$mnt" "$method" <<'PYEOF'
import json, sys
f, want, method = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = json.load(open(f))
got = d.get('resolved_max_new_tokens')
assert got == want, ('%s resolved max_new_tokens %r, expected %d. The per-TASK budget did '
                     'not reach this run; M0-HSY runs task M2 and must get 384 or its '
                     'stream is truncated while still producing a number for every query.'
                     % (method, got, want))
assert d.get('frozen_backbone') is True, 'not recorded as frozen: %r' % d.get('frozen_backbone')
assert d.get('adapters_attached') == [], d.get('adapters_attached')
assert d.get('n_trainable_tensors') in (0, None), d.get('n_trainable_tensors')
be = d.get('backbone_evidence', {})
assert be.get('dtype_realized') == 'torch.bfloat16', (
    'realized dtype is %r, not bfloat16. dtype is a confound: the V100 that ran DrugAssist '
    'used fp16, and two numbers in one table would read as a clean comparison.'
    % be.get('dtype_realized'))
print('  %s verified: budget %d, frozen, 0 trainable, realized %s'
      % (method, got, be.get('dtype_realized')))
PYEOF
done

# The comparison this arm must REFUSE, asserted rather than left to a reader.
$PY - "$R" <<'PYEOF'
import json, os, sys
R = sys.argv[1]
for method, task in (('M0-Y', 'M1'), ('M0-HSY', 'M2')):
    f = os.path.join(R, 'a0_%s' % method, 'infer_%s.json' % task)
    d = json.load(open(f))
    d['arm'] = 'M0 (frozen ChemDFM, no adapter)'
    d['panel_mode'] = 'B'
    d['NOT_COMPARABLE_TO'] = {
        'artifact': 'the baselines owner\'s 48-record frozen-ChemDFM M0',
        'why': ('that panel is MODE A, parent-only; every dev query here carries an '
                'objective, so this panel is MODE B. These are not two populations, they '
                'are two QUESTIONS, and the two M0 numbers cannot be compared in either '
                'direction. Stated here because a reader meeting two numbers both labelled '
                '"frozen ChemDFM M0" will assume they are comparable unless told they are '
                'not.'),
        'also': ('different n: 1,600 attempts over 32 (query, method) cells here against '
                 '2,400 over 48 records there'),
    }
    json.dump(d, open(f, 'w'), indent=1)
    print('%s: stamped mode B and the refused comparison' % method)
PYEOF

log "=== ARM M0 COMPLETE -- verify prompt hashes against M0_PROMPT_CONTRACT.json ==="
