#!/bin/bash
# queue_runner.sh -- advance the E1 queue on THIS host, one job per invocation.
# Reads an ordered job list; launches the FIRST eligible job. Cron-driven, survives any
# session. Cannot duplicate a running job or restart a completed one.
#
# Job file format, one per line:   <id> <kind> <args...>
#   kind=train : <id> train <TASK>
#   kind=gen   : <id> gen <TASK> <ADAPTER_DIR>
# A job is COMPLETE when its done-marker exists. A job is SKIPPED while any python runs.
set -u
ROOT="${ROOT:?ROOT}"; CODE="${CODE:?CODE}"; CKPT="${CKPT:?CKPT}"
# RUNS must be overridable: on host A the health ledger watches $ROOT/runs, and an arm
# writing anywhere else is INVISIBLE to it -- the ledger then reports run=NONE and
# step=UNMEASURED while training is perfectly healthy. Same defect repaired on B at 22:16.
RUNS="${RUNS:-$ROOT/covf_v93_runs}"; JOBS="$RUNS/QUEUE.txt"; LOCK="$RUNS/.queue.lock"
PANELS=/mnt/covfout/sarsmith_e1/panels
TRAIN=$PANELS/fit_only_v3.jsonl; MONITOR=$PANELS/monitor_only_v3.jsonl
QUERIES="$CODE/data/e1dev_panel/as_delivered/E1Dev_inputs.json"
SCORING="$CODE/data/e1dev_panel/as_delivered/E1Dev_scoring_only.json"
PY="$HOME/miniconda3/envs/quris/bin/python"
log(){ echo "[$(date -u +%H:%M:%S)] $*" >> "$RUNS/queue_runner.log"; }

[ -f "$JOBS" ] || { log "no QUEUE.txt at $JOBS"; exit 0; }
mkdir "$LOCK" 2>/dev/null || exit 0
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

# Busy? Nothing to decide. pgrep -c PRINTS 0 and EXITS 1, so capture stdout only.
# pgrep -c PRINTS 0 and EXITS 1 when nothing matches, so capture stdout only and never
# use the exit status. And do NOT default the empty case here: ${n:-0} would rewrite an
# unreadable count as "no python running" BEFORE the guard below could see it, which
# made the guard's own "" branch unreachable and turned a failed probe into a launch.
# An unexecutable pgrep must refuse, not read as idle.
n=$(pgrep -c -x python 2>/dev/null)
case "$n" in (*[!0-9]*|"") log "REFUSED: python count unreadable '$n'"; exit 0 ;; esac
[ "$n" -eq 0 ] || { log "busy: $n python process(es) running"; exit 0; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
[ -n "$used" ] || { log "REFUSED: cannot read GPU"; exit 0; }
[ "$used" -lt 2000 ] || { log "waiting: GPU holds ${used} MiB"; exit 0; }
[ -f "$ROOT/USER_TRAINING_APPROVAL.json" ] || { log "REFUSED: no approval artifact"; exit 0; }

while read -r id kind task extra; do
  case "$id" in ''|\#*) continue ;; esac
  case "$kind" in
    train)
      # "train_log.jsonl exists" means STARTED, not FINISHED. A job that died at step 3
      # after writing 3 lines satisfied the old predicate and was skipped forever with
      # nothing logged -- the same object as a detached launcher's exit 0 reporting on a
      # crash it cannot see. early_stopping.json is written AT STOP, so it is the only
      # artifact here that means finished. The busy check above guarantees no python is
      # running by the time we reach this line, so train_log without early_stopping is a
      # run that is NOT alive.
      if [ -s "$RUNS/$id/early_stopping.json" ]; then
        continue
      elif [ -s "$RUNS/$id/train_log.jsonl" ]; then
        # Visible, and deliberately NOT auto-relaunched: a fresh launch starts from step 0
        # and would overwrite the partial run, while resuming needs the latest COMPLETE
        # checkpoint, which is a different command. A loud skip beats a silent one and
        # beats a wrong repair.
        log "ATTENTION: $id has $(wc -l < "$RUNS/$id/train_log.jsonl" 2>/dev/null | tr -d ' ') train_log rows, NO early_stopping.json, and no live python -- it started and did not finish. NOT relaunching (that would restart from step 0); needs a resume from its latest ck_step_*."
        continue
      fi
      log "LAUNCHING train $task as $id (gpu ${used} MiB)"
      cd "$ROOT" || exit 1
      ROOT="$ROOT" RUNS="$RUNS" CODE="$CODE" CKPT="$CKPT" EPOCHS=3 ACCUM=16 \
        SAVE_EVERY=40 MIN_FREE_GB=20 COVF_PYTHON="$PY" \
        nohup bash "$CODE/experiments/covalentformer/v9_3_launch/run_one_arm.sh" \
          "$id" "$task" "$TRAIN" "$MONITOR" >> "$RUNS/${id}_launch.log" 2>&1 &
      log "launched pid $!"; exit 0 ;;
    gen)
      # VERIFIED against canonical HEAD, not guessed:
      #  - --adapter-path is NAME=PATH (cli.py:1438 does spec.split('=',1)). A bare path
      #    raises ValueError AFTER argparse succeeds, so it would claim the GPU then die.
      #  - NAME, --tasks and --adapter must all say the same thing: the attach list is
      #    adapters = tuple(sorted(set(tasks))).
      #  - The path is the PEFT subdirectory (holding adapter_config.json), not its parent.
      #  - Budget comes from the MethodSpec via cli.py:1557 decoding_for_method, NOT from
      #    --max-new-tokens, which never reaches this path. M1/M3-M 192, M3-R 256, M2 384.
      out="$RUNS/gen_$id/infer_${task}.json"
      [ -s "$out" ] && continue
      ad="$extra"
      [ -f "$ad/adapter_config.json" ] || { log "SKIP gen $id: no adapter_config.json at $ad"; continue; }
      [ -f "$QUERIES" ] || { log "SKIP gen $id: queries panel absent: $QUERIES"; continue; }
      mkdir -p "$RUNS/gen_$id"
      log "LAUNCHING gen $task as $id from $ad"
      cd "$CODE" || exit 1
      PYTHONPATH="$CODE/src" nohup "$PY" -u -m sarsmith_model.cli infer \
        --model "$CKPT" --tasks "$task" --adapter "$task" \
        --adapter-path "${task}=${ad}" \
        --queries "$QUERIES" --scoring-only "$SCORING" \
        --method "$task" --k 50 --dtype bfloat16 --device-map cuda:0 \
        --out "$out" >> "$RUNS/gen_${id}.log" 2>&1 &
      log "launched pid $!"
      exit 0 ;;
    *) log "REFUSED: unknown kind '$kind' for $id"; continue ;;
  esac
done < "$JOBS"
log "queue exhausted: no eligible job"
