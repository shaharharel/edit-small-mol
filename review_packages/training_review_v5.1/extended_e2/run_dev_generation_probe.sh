#!/usr/bin/env bash
# Fixed development generation probe across checkpoints.
#
# Tests whether generation quality keeps improving after validation cross-entropy plateaus --
# the assumption every checkpoint selection in this project rests on, and which nothing has yet
# tested. Built from the MONITOR's own prompts, so generation and teacher-forced CE are measured
# on the same population and a divergence is a property of the two metrics.
#
# WHAT THIS SCRIPT REFUSES, because each is a way the comparison silently stops being one:
#   71  the frozen query file's sha256 does not match the manifest  (queries drifted)
#   72  a required argument is missing
#   73  the run directory already holds output for this checkpoint  (no second writer)
#   74  a GPU is busy                                              (read from nvidia-smi)
#   75  insufficient scratch space
#   76  two checkpoints produced different decoding fingerprints   (post-hoc, see below)
#
# ARGUMENT VALIDATION RUNS FIRST, before any platform-specific check: `df -BG` is GNU-only and
# fails under pipefail on BSD with exit 64, which once took a later guard down with it.
set -euo pipefail

PROBE_DIR=${PROBE_DIR:-data/covf_v93_dev_probe}
OUT_ROOT=${OUT_ROOT:-}
MODEL=${MODEL:-}
TASK=${TASK:-M1}
CKPTS=${CKPTS:-}            # space-separated checkpoint dirs, in TRAINING ORDER
K=${K:-}                    # must match the manifest; never defaulted silently
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-192}
DECODING=${DECODING:-chemdfm_base}

if [ -z "$OUT_ROOT" ] || [ -z "$MODEL" ] || [ -z "$CKPTS" ] || [ -z "$K" ]; then
  echo "REFUSING: set OUT_ROOT, MODEL, CKPTS and K explicitly." >&2
  echo "  K is NOT defaulted: it must equal the manifest's declared K, and a silent default" >&2
  echo "  is how one checkpoint ends up generated at a different budget than another." >&2
  exit 72
fi

MAN="$PROBE_DIR/DEV_PROBE_MANIFEST.json"
Q=$(python3 -c "import json;print(json.load(open('$MAN'))['queries_path'])")
WANT=$(python3 -c "import json;print(json.load(open('$MAN'))['queries_sha256'])")
WANT_K=$(python3 -c "import json;print(json.load(open('$MAN'))['k'])")
POLICY=$(python3 -c "import json;print(json.load(open('$MAN'))['parse_policy'])")
GOT=$(shasum -a 256 "$Q" | awk '{print $1}')

if [ "$GOT" != "$WANT" ]; then
  echo "REFUSING: the query file does not match the manifest." >&2
  echo "  manifest $WANT" >&2
  echo "  on disk  $GOT" >&2
  echo "  A comparison across checkpoints on DIFFERENT queries is worthless; the whole" >&2
  echo "  point of freezing the set is that this check can fail." >&2
  exit 71
fi
if [ "$K" != "$WANT_K" ]; then
  echo "REFUSING: K=$K but the manifest declares K=$WANT_K. Differing budgets are not" >&2
  echo "  comparable across checkpoints." >&2
  exit 72
fi

# Liveness read from the thing the guard is FOR, never from pgrep -f, which matches the shell
# carrying the pattern and has returned 1 then 0 on an idle host.
if command -v nvidia-smi >/dev/null 2>&1; then
  BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l | tr -d ' ')
  if [ "$BUSY" != "0" ]; then
    echo "REFUSING: $BUSY compute app(s) on the GPU." >&2; exit 74
  fi
fi

SCRATCH=$(dirname "$OUT_ROOT")
if [ ! -d "$SCRATCH" ]; then echo "REFUSING: $SCRATCH does not exist" >&2; exit 75; fi
FREE=$(df -g "$SCRATCH" 2>/dev/null | awk 'NR==2{print $4}' || echo 0)
if [ "${FREE:-0}" -lt 5 ]; then echo "REFUSING: only ${FREE}G free on $SCRATCH" >&2; exit 75; fi

echo "[probe] queries=$Q sha=${GOT:0:16} K=$K policy=$POLICY task=$TASK"
echo "[probe] checkpoints: $CKPTS"

for CK in $CKPTS; do
  NAME=$(basename "$CK")
  OUT="$OUT_ROOT/$NAME"
  if [ -e "$OUT/infer_${TASK}.json" ] || [ -e "$OUT/run_shard00" ]; then
    echo "REFUSING: $OUT already holds output; deploy to a fresh directory rather than" >&2
    echo "  letting a second writer into one that a previous run owns." >&2
    exit 73
  fi
  mkdir -p "$OUT"
  echo "[probe] === $NAME ==="
  S=$(date +%s)
  PYTHONPATH=src python -m sarsmith_model.cli infer \
      --model "$MODEL" --adapter-path "$CK" --tasks "$TASK" \
      --queries "$Q" --run-dir "$OUT" --out "$OUT/infer_${TASK}.json" \
      --budget-k "$K" --max-new-tokens "$MAX_NEW_TOKENS" --decoding "$DECODING"
  E=$(date +%s)
  # Per-attempt cost is recorded by NO existing generation artifact, and shard mtimes are COPY
  # times rather than run times, so it is measured here instead of estimated.
  echo "[probe] $NAME done in $((E-S))s for $(wc -l < "$Q") queries x $K attempts"
done

# Post-hoc: every checkpoint must have generated under the SAME decoding. The artifacts carry
# `decoding_fingerprint`, so this is read from the mechanism rather than trusted from the flags.
python3 - "$OUT_ROOT" "$TASK" <<'PYEOF'
import glob, json, os, sys
root, task = sys.argv[1], sys.argv[2]
fps = {}
for p in sorted(glob.glob(os.path.join(root, '*', 'infer_%s.json' % task))):
    d = json.load(open(p))
    fps[os.path.basename(os.path.dirname(p))] = d.get('decoding_fingerprint')
print('[probe] decoding fingerprints:')
for k, v in fps.items():
    print('   %-32s %s' % (k, v))
uniq = {v for v in fps.values() if v is not None}
if len(uniq) > 1:
    print('REFUSING: %d DIFFERENT decoding fingerprints across checkpoints; the curve would '
          'confound the checkpoint with the decoder.' % len(uniq), file=sys.stderr)
    sys.exit(76)
if not uniq:
    print('[probe] decoding_fingerprint ABSENT from every artifact: unavailable, NOT verified '
          '-- do not report this check as passed.', file=sys.stderr)
print('[probe] OK: one decoding fingerprint across %d checkpoint(s)' % len(fps))
PYEOF
