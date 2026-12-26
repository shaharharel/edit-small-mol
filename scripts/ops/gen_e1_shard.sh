#!/bin/bash
# M1 generation, ONE shard named by argument. Shard 0 was run by hand and verified
# before any other was queued, because the first artifact of a never-run path does not
# get produced unattended.
#
#   usage: gen_e1_shard.sh <shard-index 0..5>
#
# The index was hardcoded in five places while only shard 0 existed. Parameterised
# rather than copied, because six near-identical scripts is six places for one fix to
# miss -- which is how the pgrep fail-open reached B and never reached A.
# does not get produced by an unattended cron.
#
# Flags verified against canonical HEAD, not inferred:
#   --adapter-path is NAME=PATH (cli.py:1438 splits on '='). A bare path raises ValueError
#   AFTER argparse succeeds, so it would claim the GPU and then die.
#   NAME, --tasks and --adapter must all say M1: adapters = tuple(sorted(set(tasks))).
#   The path is the PEFT subdirectory holding adapter_config.json, not its parent.
#   --max-new-tokens is NOT passed: cli.py:1557 resolves the budget from the MethodSpec
#   (_BUDGET_BY_TASK M1=192), and the flag's 160 default never reaches this path.
set -euo pipefail
R=/mnt/bescratch/covf_v93_runs
# The VERSIONED tree carrying b93b464 (load_adapter_weights extraction). Not the live tree:
# M3-M is executing out of /mnt/bescratch/sarsmith_code right now, and overwriting source
# under a running experiment is the rule I broke once tonight with run_one_arm.sh.
CODE=/mnt/bescratch/sarsmith_code_b93b464
CKPT=/mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B
# The SNAPSHOT directory, not the PEFT subdirectory. checkpoint.py:160 reads
# <ckpt_dir>/meta.json, then navigates to <ckpt_dir>/adapter/<meta.adapter_name> itself.
# Pointing at adapter/M1 gives FileNotFoundError on meta.json AFTER argparse succeeds.
# The shard index is an ARGUMENT and is validated, not defaulted. A missing argument must
# refuse: defaulting it to 0 would regenerate shard 0 over a verified artifact.
SH="${1:-}"
case "$SH" in
  0|1|2|3|4|5) ;;
  "") echo "REFUSED: no shard index given. usage: $(basename "$0") <0..5>"; exit 4 ;;
  *)  echo "REFUSED: shard index '$SH' is not 0..5"; exit 4 ;;
esac
SS=$(printf '%02d' "$SH")
AD=$R/m1/snapshot_best_step_000027
IN=$R/gen_shards/shard${SS}_of06.json
OUT=$R/gen_m1/m1_shard${SS}.json
LOG=$R/gen_m1/m1_shard${SS}.log
PY=$HOME/miniconda3/envs/quris/bin/python

# Refuse before claiming the GPU, not after.
[ -f "$AD/meta.json" ] || { echo "REFUSED: no meta.json at $AD"; exit 4; }
[ -f "$AD/adapter/M1/adapter_config.json" ] || { echo "REFUSED: no adapter/M1/adapter_config.json under $AD"; exit 4; }
[ -f "$IN" ] || { echo "REFUSED: shard input absent: $IN"; exit 4; }
# The CLI writes <run-dir>/infer_<TASK>.json, NOT --out. Shard 0 proved it: --out was
# never created and a check against it reported a successful 400-attempt run as
# "artifact NOT written". Guard the path that is actually produced, or the guard is
# vacuous and would happily overwrite a verified artifact.
RUNDIR=$(dirname "$OUT")/run_shard${SS}
ART=$RUNDIR/infer_M1.json
[ -e "$ART" ] && { echo "REFUSED: $ART already exists; refusing to overwrite a produced artifact"; exit 4; }
[ -d "$CKPT" ] || { echo "REFUSED: backbone absent: $CKPT"; exit 4; }
# `pgrep -c` PRINTS 0 and EXITS 1 when nothing matches. Under `set -e` the assignment
# inherits that status and the script DIES SILENTLY before any refusal prints -- which is
# how this script first failed. `|| true` keeps the printed 0 without the exit status;
# `|| echo 0` would append a SECOND zero and break the integer test instead.
n=$(pgrep -c -x python 2>/dev/null || true)
case "$n" in (*[!0-9]*|"") echo "REFUSED: python count unreadable"; exit 4 ;; esac
[ "$n" -eq 0 ] || { echo "REFUSED: $n python process(es) still running"; exit 4; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "$used" -lt 2000 ] || { echo "REFUSED: GPU holds ${used} MiB"; exit 4; }
$PY $HOME/bin/check_adapter_trained.py "$AD/adapter/M1" || { echo "REFUSED: adapter is not demonstrably trained"; exit 4; }

mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"            # a partial file from a previous attempt is NOT a resume point
echo "launching M1 shard $SH -> $ART"
cd "$CODE"
PYTHONPATH=src "$PY" -u -m sarsmith_model.cli infer \
  --model "$CKPT" --tasks M1 --adapter M1 --adapter-path "M1=$AD" \
  --queries "$IN" --scoring-only "$CODE/data/e1dev_panel/supplied/E1Dev_scoring_only.json" \
  --method M1 --k 50 --dtype bfloat16 --device-map cuda:0 \
  --run-dir "$RUNDIR" \
  --out "$OUT" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}      # PIPESTATUS, not $? -- the pipe into tee makes $? tee's status,
                         # which is 0 even when generation aborted.
echo "infer exit: $rc"
exit "$rc"
