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
# Host paths are OVERRIDABLE because A and B do not share a layout: B keeps everything under
# /mnt/bescratch, A under /mnt/covfout. They defaulted to B's values while B was the only host
# running generation, and a hardcoded /mnt/bescratch on A fails at the first refusal check --
# which is the good case. The bad case is a path that EXISTS on both and means different things.
R=${GEN_R:-/mnt/bescratch/covf_v93_runs}
# The VERSIONED tree carrying b93b464 (load_adapter_weights extraction). Not the live tree:
# M3-M is executing out of /mnt/bescratch/sarsmith_code right now, and overwriting source
# under a running experiment is the rule I broke once tonight with run_one_arm.sh.
CODE=${GEN_CODE:-/mnt/bescratch/sarsmith_code_b93b464}
CKPT=${GEN_CKPT:-/mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B}
# The SNAPSHOT directory, not the PEFT subdirectory. checkpoint.py:160 reads
# <ckpt_dir>/meta.json, then navigates to <ckpt_dir>/adapter/<meta.adapter_name> itself.
# Pointing at adapter/M1 gives FileNotFoundError on meta.json AFTER argparse succeeds.
# The shard index is an ARGUMENT and is validated, not defaulted. A missing argument must
# refuse: defaulting it to 0 would regenerate shard 0 over a verified artifact.
SH="${1:-}"
case "$SH" in
  0|1|2|3|4|5) ;;
  "") echo "REFUSED: no shard index given. usage: $(basename "$0") <0..5> <M1|M2|M3>"; exit 4 ;;
  *)  echo "REFUSED: shard index '$SH' is not 0..5"; exit 4 ;;
esac
SS=$(printf '%02d' "$SH")

# The TASK is an argument for the same reason the shard index is: defaulting it to M1 would
# generate from the wrong adapter into a path named for the right one, and the artifact would
# look correct. Each task's checkpoint step is the one its OWN trainer selected with
# anchor_and_restore_agree true -- M1 at 27, the rest at 54 -- so the step is not a parameter
# to choose either. M1 peaking earliest is consistent with its max|B| of 0.00219 being about
# half the others': it is the arm that overfit soonest, not one that was loaded wrong.
TASK="${2:-}"
case "$TASK" in
  M1) ARMS="m1:M1:000027" ;;
  M2) ARMS="m2:M2:000054" ;;
  # --tasks M3 attaches M3-R and M3-M TOGETHER (cli.py:1422). Both --adapter-path entries are
  # mandatory: supply one and the other attaches FRESH (B=0, the identity) while
  # checkpoint_for returns a stamp for the one that loaded, so the run produces a complete,
  # plausible artifact with half the pipeline frozen. That is why both legs are listed here
  # and each is checked below before the GPU is claimed.
  M3) ARMS="m3r:M3-R:000054 m3m:M3-M:000054" ;;
  "") echo "REFUSED: no task given. usage: $(basename "$0") <0..5> <M1|M2|M3>"; exit 4 ;;
  *)  echo "REFUSED: task '$TASK' is not M1, M2 or M3"; exit 4 ;;
esac

TL=$(echo "$TASK" | tr 'A-Z' 'a-z')
IN=$R/gen_shards/shard${SS}_of06.json
OUT=$R/gen_${TL}/${TL}_shard${SS}.json
LOG=$R/gen_${TL}/${TL}_shard${SS}.log
PY=$HOME/miniconda3/envs/quris/bin/python

# Build --adapter-path NAME=PATH for every leg, and refuse per leg rather than once.
APATH=""
for leg in $ARMS; do
  d=${leg%%:*}; rest=${leg#*:}; nm=${rest%%:*}; st=${rest##*:}
  AD=$R/$d/snapshot_best_step_$st
  [ -f "$AD/meta.json" ] || { echo "REFUSED: no meta.json at $AD (leg $nm)"; exit 4; }
  [ -f "$AD/adapter/$nm/adapter_config.json" ] || { echo "REFUSED: no adapter/$nm/adapter_config.json under $AD"; exit 4; }
  "$PY" $HOME/bin/check_adapter_trained.py "$AD/adapter/$nm" >/dev/null || { echo "REFUSED: $nm at $AD is not demonstrably trained"; exit 4; }
  echo "  leg $nm -> $AD (trained)"
  APATH="$APATH $nm=$AD"
done

# Refuse before claiming the GPU, not after. The adapter legs were checked above.
[ -f "$IN" ] || { echo "REFUSED: shard input absent: $IN"; exit 4; }
# The CLI writes <run-dir>/infer_<TASK>.json, NOT --out. Shard 0 proved it: --out was
# never created and a check against it reported a successful 400-attempt run as
# "artifact NOT written". Guard the path that is actually produced, or the guard is
# vacuous and would happily overwrite a verified artifact.
RUNDIR=$(dirname "$OUT")/run_shard${SS}
ART=$RUNDIR/infer_${TASK}.json
[ -e "$ART" ] && { echo "REFUSED: $ART already exists; refusing to overwrite a produced artifact"; exit 4; }
[ -d "$CKPT" ] || { echo "REFUSED: backbone absent: $CKPT"; exit 4; }
# `pgrep -c` PRINTS 0 and EXITS 1 when nothing matches. Under `set -e` the assignment
# inherits that status and the script DIES SILENTLY before any refusal prints -- which is
# how this script first failed. `|| true` keeps the printed 0 without the exit status;
# `|| echo 0` would append a SECOND zero and break the integer test instead.
# A process check by NAME is not a check that the GPU is free. On A a boltz job held 29,404
# MiB while `pgrep -x python` AND `pgrep -x python3.10` both returned 0, because
# /proc/PID/comm is "boltz" -- the kernel name is not python at all even though argv[0] is
# the quris python3.10. Counting by comm is the rule that was supposed to be safe here and it
# misses an entire GPU-occupying job. The GPU itself is the authority; the process count stays
# only as a second, weaker signal that cannot produce a false GO on its own.
n=$(pgrep -c -f "[p]ython" 2>/dev/null || true)
case "$n" in (*[!0-9]*|"") echo "REFUSED: python count unreadable"; exit 4 ;; esac
[ "$n" -eq 0 ] || echo "NOTE: $n python-ish process(es) present; deciding on the GPU, not on this"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "$used" -lt 2000 ] || { echo "REFUSED: GPU holds ${used} MiB"; exit 4; }

# M3 derives 5 plans x 10 products = 50 from cli.py defaults and raises if the triple
# disagrees, so passing --k there would be a second source of truth for one number. M1 and M2
# take --k because its default is 8.
case "$TASK" in M3) KFLAG="" ;; *) KFLAG="--k 50" ;; esac
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"            # a partial file from a previous attempt is NOT a resume point
echo "launching $TASK shard $SH -> $ART"
cd "$CODE"
PYTHONPATH=src "$PY" -u -m sarsmith_model.cli infer \
  --model "$CKPT" --tasks "$TASK" --adapter-path $APATH \
  --queries "$IN" --scoring-only "$CODE/data/e1dev_panel/supplied/E1Dev_scoring_only.json" \
  --method "$TASK" $KFLAG --dtype bfloat16 --device-map cuda:0 \
  --run-dir "$RUNDIR" \
  --out "$OUT" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}      # PIPESTATUS, not $? -- the pipe into tee makes $? tee's status,
                         # which is 0 even when generation aborted.
echo "infer exit: $rc"
exit "$rc"
