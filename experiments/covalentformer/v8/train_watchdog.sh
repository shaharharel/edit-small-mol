#!/bin/bash
# Self-healing watchdog + arm queue for the v8 training runs on machines A and B.
#
# WHY IT EXISTS. Each arm is ~10 h on PREEMPTIBLE A100s, and us-central1 has preempted this
# project's spot GPUs about once every 90 minutes under load. Without recovery a 10 h run never
# finishes. With it, a preemption costs at most the steps since the last checkpoint: the arms save
# every 450 optimizer steps (~52 min) WITH optimizer state, and chain_v8_train.sh passes
# --resume auto, so a relaunch continues the schedule rather than restarting it.
#
# ONE QUEUE PER MACHINE, in /tmp/v8_queue_{A,B}.txt, one arm per line:
#     run:corpus:reason_weight:patience:eval_every_steps:epochs:init_adapter:extra_flags
#   Fields after `patience` are optional. `init_adapter` is `-` for a fresh LoRA. `extra_flags`
#   goes straight to train_sft.py, e.g. `--lr 5e-5`, and must contain no colon.
# The last two fields are optional and default to EVERY and EPOCHS below. A small arm needs a finer cadence: on
# 4.4k rows an epoch is 545 optimizer steps, so the default 450 would give barely one reading an
# epoch and patience would be counted in units of almost a whole epoch.
# The watchdog only ever works on the FIRST line. When that arm ends -- either because the chain
# wrote "trained" or because PATIENCE was exceeded -- the line is popped, and on the next cycle the
# "no trainer" branch launches whatever is now first. That is the whole scheduler: adding an arm is
# `echo spec >> /tmp/v8_queue_A.txt`, and cancelling one is deleting its line. An empty queue means
# the machine is idle and the watchdog says so once instead of relaunching anything.
#
# PATIENCE IS ENFORCED HERE, NOT IN THE TRAINER. chain_v8_train.sh runs --select keep_all, which
# removes EarlyStoppingCallback entirely, because eval loss ANTI-SELECTS R checkpoints: within one
# v6 arm the loss-best checkpoint scored +0.003 on the same-document specificity gap and a later,
# worse-loss one +0.020. Checkpoint selection therefore still happens by GENERATION afterwards and
# nothing here calls pick_best_checkpoint.py. What patience buys is only the MACHINE back: an arm
# whose eval loss has not improved for PATIENCE evaluations has almost certainly produced every
# checkpoint worth scoring, so the GPU is better spent on the next arm. Every checkpoint it did
# produce is kept. Patience is counted in EVALUATIONS (PATIENCE * EVERY optimizer steps), which is
# what EarlyStoppingCallback counts and is NOT epochs -- at 450 steps on a 1,788-step epoch,
# patience 5 is 1.26 epochs of grace past the best reading.
#
# IT NEVER STARTS A SECOND RUNNER. A relaunch kills the tmux session first, and a machine with a
# live `train_sft.py` is left alone -- two trainers on one GPU would OOM and lose both.
#
# TRAPS INHERITED from cofold_watchdog.sh, all already paid for:
#   * ps | grep "train_sft.py" matches the shell running the check. Use awk with !/awk/.
#   * the probe must match train_multiref.py TOO. A multiref arm seen through a train_sft-only
#     probe reads as trainers=0, and the relaunch branch then starts a second trainer on the same
#     GPU, which OOMs and loses both.
#   * after a laptop reboot the ssh-agent is empty, so every ssh call names the GCE key directly.
#   * a restarted instance gets a new external IP; the cached /tmp/ip_{A,B}.txt is refreshed here.
#
# Run it detached and keep the laptop awake:
#   nohup caffeinate -i bash experiments/covalentformer/v8/train_watchdog.sh >/dev/null 2>&1 &
# Watch it with: tail -f /tmp/v8_train_watchdog.log
set -u
LOG=/tmp/v8_train_watchdog.log

# ONE LOOP ONLY. Two loops both decide independently whether an arm needs launching, and both
# relaunch benches and prune checkpoints; worse, a stale second loop made `pkill -f train_watchdog`
# look like it had worked when it had not, and the campaign then missed a real preemption for 40
# minutes. The lock is a pid file checked against a live process, so a crashed loop leaves no
# stale lock behind -- kill(0) fails for a pid that is gone and the new loop takes over.
LOCK=/tmp/v8_train_watchdog.pid
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
  echo "$(date '+%m-%d %H:%M:%S') refusing to start: pid $(cat "$LOCK") already holds $LOCK" >> "$LOG"
  exit 0
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT INT TERM
KEY=$HOME/.ssh/google_compute_engine
SSHO="-i $KEY -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=no"
EPOCHS=3           # default epoch budget; a queue line may override it per arm
EVERY=450          # default eval/save cadence; a queue line may override it per arm
MACHINES=(
  "A:ai-gpu-a100:us-central1-a:/tmp/ip_A.txt:/tmp/v8_queue_A.txt"
  "B:ai-gpu-a100-b:us-central1-b:/tmp/ip_B.txt:/tmp/v8_queue_B.txt"
)
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }

relaunch() {  # $1 ip  $2 run  $3 corpus  $4 reason weight  $5 cadence  $6 epochs  $7 init  $8 extra
  ssh -n $SSHO shaharh_quris_ai@"$1" "
    mountpoint -q /mnt/covfout || { sudo mkdir -p /mnt/covfout;
      sudo mount -o discard,defaults /dev/disk/by-id/google-covfout /mnt/covfout;
      sudo chown -R \$USER:\$USER /mnt/covfout; }
    ln -sfn /mnt/covfout/v8_corpora ~/covf_v6/v8arms
    mkdir -p /mnt/covfout/v8_runs/$2
    ln -sfn /mnt/covfout/v8_runs/$2 ~/covf_v6/sft_runs/$2
    tmux kill-session -t $2 2>/dev/null
    tmux new-session -d -s $2 \"bash ~/covf_v6/chain_v8_train.sh $2 v8arms/$3 $6 $4 $5 '$7' '$8'\" 
    sleep 12
    printf 'trainers=%s ckpts=%s' \
      \"\$(ps -eo cmd --no-headers | awk '/train_sft.py|train_multiref.py/ && !/awk/ {c++} END{print c+0}')\" \
      \"\$(ls -d /mnt/covfout/v8_runs/$2/checkpoint-* 2>/dev/null | wc -l | tr -d ' ')\"" 2>/dev/null
}

# Prints "best_step last_step n_evals best_loss" from the newest checkpoint's trainer_state, or
# nothing if no checkpoint has been written yet. The eval history lives in the checkpoint rather
# than the log because the trainer's stdout is tqdm, which is CR-mangled and loses eval dicts.
patience_state() {  # $1 ip  $2 run
  ssh -n $SSHO shaharh_quris_ai@"$1" "
    L=\$(ls -d /mnt/covfout/v8_runs/$2/checkpoint-* 2>/dev/null | sed 's#.*-##' | sort -n | tail -1)
    [ -z \"\$L\" ] && exit 0
    python3 -c \"
import json
s=json.load(open('/mnt/covfout/v8_runs/$2/checkpoint-\$L/trainer_state.json'))
e=[(h['step'],h['eval_loss']) for h in s['log_history'] if 'eval_loss' in h]
if e:
    b=min(e,key=lambda x:x[1])
    print(b[0],e[-1][0],len(e),round(b[1],4))
\"" 2>/dev/null
}

finish() {  # $1 ip  $2 run  $3 queue file  $4 why
  ssh -n $SSHO shaharh_quris_ai@"$1" "
    tmux kill-session -t $2 2>/dev/null
    pkill -f 'train_sft.py' 2>/dev/null
    pkill -f 'train_multiref.py' 2>/dev/null
    sleep 5
    echo \"\$(date '+%m-%d %H:%M:%S') stopped: $4\" >> ~/covf_v6/chain_$2.log" >/dev/null 2>&1
  sed -i '' '1d' "$3" 2>/dev/null || sed -i '1d' "$3" 2>/dev/null
}

say "watchdog started (pid $$) for ${#MACHINES[@]} machines, patience from the queue files"
while true; do
  for spec in "${MACHINES[@]}"; do
    IFS=: read -r N NM ZN IPF QF <<< "$spec"
    IP=$(cat "$IPF" 2>/dev/null || echo "")

    ARM=$(grep -v '^[[:space:]]*$' "$QF" 2>/dev/null | head -1)
    if [ -z "$ARM" ]; then
      # A benchmark generation is not in the training queue, so an empty queue must not be read as
      # a free machine. gen_from_prompts.py keys --resume on the prompt, so relaunching after a
      # preemption continues from what is already on disk rather than regenerating it.
      # A machine with an empty queue still has to survive preemption if it is carrying a bench or
      # a long generation: the sentinel is the only record that work is in flight. Without this the
      # branch below reaches `continue` and the instance stays TERMINATED forever, which is exactly
      # how a 16-hour run was lost. Restart first, then fall through to the bench guard.
      BST=$(gcloud compute instances list --filter="name=$NM" --format="value(status)" 2>/dev/null)
      if [ -n "$BST" ] && [ "$BST" != "RUNNING" ] && [ -f "$QF.bench" ]; then
        r=$(gcloud compute instances start "$NM" --zone="$ZN" 2>&1)
        nip=$(echo "$r" | grep -oE "external IP is [0-9.]+" | awk '{print $4}')
        if [ -n "$nip" ]; then
          say "$N: was $BST while carrying bench work, started at $nip"
          echo "$nip" > "$IPF"; ssh-keygen -R "$nip" >/dev/null 2>&1; sleep 45; IP="$nip"
        else
          # A spot A100 often cannot be restarted because the zone has no capacity. Without this
          # branch the start failure is silent and the tick falls through to "queue empty - machine
          # idle", which reads as a free machine rather than one waiting on capacity. The marker is
          # deliberately left in place so every later tick retries.
          why=$(echo "$r" | grep -oiE "does not have enough resources|ZONE_RESOURCE_POOL_EXHAUSTED|quota|Permission|not found" | head -1)
          say "$N: restart FAILED (${why:-see gcloud output}); still $BST, bench marker kept, will retry"
        fi
      fi
      if [ -n "$IP" ] && ssh -n $SSHO shaharh_quris_ai@"$IP" "test -f ~/covf_v6/BENCH_SENTINEL" 2>/dev/null; then
        touch "$QF.bench"
        BN=$(ssh -n $SSHO shaharh_quris_ai@"$IP" "cat ~/covf_v6/BENCH_SENTINEL" 2>/dev/null | tr -d '\r')
        # pgrep -fc, not ps|awk: the && in an awk guard cannot survive this nested ssh quoting.
        # The bracket in gen_from_prompt[s] stops the pattern matching the shell that ssh starts to
        # run this very probe -- without it the count never reaches 0 and the guard never fires,
        # so a generation killed by a preemption would stay dead with the log looking healthy.
        # Count the SCORING and CHAIN processes too, not just the generator. Between a generation
        # finishing and its scoring finishing there is no gen_from_prompts process, and a probe that
        # watched only for that concluded the bench had died and restarted the whole chain mid-score.
        # train_sft and chain_rm_train MUST be in this pattern. A sentinel-wrapped chain whose work
        # is a TRAINING run, not a generation, showed none of the process names below, so the guard
        # concluded the bench had died and relaunched the chain every tick -- restarting v6R from
        # step 0 three times in 11 minutes and leaving zero checkpoints on disk.
        BP=$(ssh -n $SSHO shaharh_quris_ai@"$IP" "pgrep -fc 'gen_from_prompt[s]|run_benc[h]|score_benc[h]|chain_benc[h]|bigru[n]|train_sf[t]|chain_rm_trai[n]|chain_v8_trai[n]|zap70_ru[n]' || true" 2>/dev/null | tr -dc '0-9')
        if [ "${BP:-0}" = "0" ] && [ -n "$BN" ]; then
          say "$N: bench '$BN' not running, relaunching (gen resumes from disk)"
          ssh -n $SSHO shaharh_quris_ai@"$IP" "tmux kill-session -t bench 2>/dev/null; tmux new-session -d -s bench \"bash ~/covf_v6/$BN\"" >/dev/null 2>&1
        fi
        rm -f "$QF.idle"
        continue
      fi
      # Clear the bench marker ONLY when the machine answered and genuinely has no sentinel. The
      # ssh test above also fails when the instance is TERMINATED -- clearing on that path wiped the
      # marker at exactly the moment it was needed, so the SECOND preemption of a bench machine went
      # unrecovered while the first was fixed.
      if [ -n "$IP" ] && ssh -n $SSHO shaharh_quris_ai@"$IP" true 2>/dev/null; then
        rm -f "$QF.bench"
      fi
      [ -f "$QF.idle" ] || { say "$N: queue empty - machine idle, nothing to launch"; touch "$QF.idle"; }
      continue
    fi
    rm -f "$QF.idle"
    IFS=: read -r RUN DATA RW PAT EV EP IN XTRA <<< "$ARM"
    PAT=${PAT:-5}
    EV=${EV:-$EVERY}
    EP=${EP:-$EPOCHS}
    IN=${IN:--}
    XTRA=${XTRA:-}

    ST=$(gcloud compute instances list --filter="name=$NM" --format="value(status)" 2>/dev/null)
    if [ -z "$ST" ]; then
      say "$N/$RUN: gcloud unavailable (auth?) - cannot check or recover"
      continue
    fi
    if [ "$ST" != "RUNNING" ]; then
      r=$(gcloud compute instances start "$NM" --zone="$ZN" 2>&1)
      if echo "$r" | grep -q "external IP is"; then
        nip=$(echo "$r" | grep -oE "external IP is [0-9.]+" | awk '{print $4}')
        say "$N/$RUN: was $ST, started at $nip"
        echo "$nip" > "$IPF"
        ssh-keygen -R "$nip" >/dev/null 2>&1
        sleep 45
        say "$N/$RUN: relaunch -> $(relaunch "$nip" "$RUN" "$DATA" "$RW" "$EV" "$EP" "$IN" "$XTRA")"
      else
        say "$N/$RUN: $ST, start refused ($(echo "$r" | grep -oE 'reason: [a-zA-Z_]+' | head -1))"
      fi
      continue
    fi

    aip=$(gcloud compute instances describe "$NM" --zone="$ZN" \
           --format="value(networkInterfaces[0].accessConfigs[0].natIP)" 2>/dev/null)
    if [ -n "$aip" ] && [ "$aip" != "$IP" ]; then
      say "$N/$RUN: ip $IP -> $aip"
      echo "$aip" > "$IPF"; ssh-keygen -R "$aip" >/dev/null 2>&1; IP=$aip
    fi
    [ -z "$IP" ] && continue

    st=$(ssh -n $SSHO shaharh_quris_ai@"$IP" "
          printf '%s %s %s' \
            \"\$(ps -eo cmd --no-headers | awk '/train_sft.py|train_multiref.py/ && !/awk/ {c++} END{print c+0}')\" \
            \"\$(grep -c 'trained' ~/covf_v6/chain_$RUN.log 2>/dev/null)\" \
            \"\$(ls -d /mnt/covfout/v8_runs/$RUN/checkpoint-* 2>/dev/null | wc -l | tr -d ' ')\"" 2>/dev/null)
    [ -z "$st" ] && { say "$N/$RUN: ssh failed at $IP (rebooting?)"; continue; }
    run=$(echo "$st" | cut -d' ' -f1)
    done_=$(echo "$st" | cut -d' ' -f2)
    ck=$(echo "$st" | cut -d' ' -f3)

    if [ "${done_:-0}" -gt 0 ] 2>/dev/null; then
      say "$N/$RUN: FINISHED its epoch budget ($ck checkpoints) - popping the queue"
      finish "$IP" "$RUN" "$QF" "epoch budget reached"
      continue
    fi

    # Patience: stop an arm whose eval loss has not improved for PAT evaluations and hand the
    # machine to the next queued arm. Checked BEFORE the relaunch branch so a run that is already
    # past patience when it dies is retired rather than resumed.
    ps_=$(patience_state "$IP" "$RUN")
    if [ -n "$ps_" ]; then
      bs=$(echo "$ps_" | cut -d' ' -f1); ls_=$(echo "$ps_" | cut -d' ' -f2)
      bl=$(echo "$ps_" | cut -d' ' -f4)
      stale=$(( (ls_ - bs) / EV ))
      if [ "$stale" -ge "$PAT" ] 2>/dev/null; then
        say "$N/$RUN: PATIENCE $PAT reached - best $bl at step $bs, no gain through $ls_ ($stale evals); stopping, $ck checkpoints kept"
        finish "$IP" "$RUN" "$QF" "patience $PAT (best $bl at step $bs)"
        continue
      fi
    fi

    if [ "${run:-0}" -eq 0 ] 2>/dev/null; then
      # An arm that cannot start at all must not hold the machine. chain_v8_train.sh writes
      # "TRAINING FAILED" once per failed attempt, so counting those lines counts crash-loops; at 3
      # the arm is dropped and the queue moves on, rather than relaunching it until morning.
      FAILS=$(ssh -n $SSHO shaharh_quris_ai@"$IP" "grep -c 'TRAINING FAILED' ~/covf_v6/chain_$RUN.log 2>/dev/null || true" 2>/dev/null | tr -dc '0-9')
      if [ "${FAILS:-0}" -ge 3 ] 2>/dev/null && [ "$ck" = "0" ]; then
        say "$N/$RUN: FAILED ${FAILS}x with no checkpoint - dropping from queue, see chain_$RUN.log"
        finish "$IP" "$RUN" "$QF" "crash-looped ${FAILS}x, dropped"
        continue
      fi
      say "$N/$RUN: no trainer ($ck ckpts), launching -> $(relaunch "$IP" "$RUN" "$DATA" "$RW" "$EV" "$EP" "$IN" "$XTRA")"
    elif [ "${run:-0}" -gt 1 ] 2>/dev/null; then
      say "$N/$RUN: WARNING $run trainers racing"
    elif ! [ "${run:-}" -eq "${run:-}" ] 2>/dev/null; then
      # A non-numeric trainer count fails BOTH tests above and used to fall through silently, so a
      # machine could sit with no trainer while the log looked healthy. Say so and treat it as zero
      # on the next cycle rather than guessing from a probe that did not parse.
      say "$N/$RUN: trainer probe returned '${run:-}' (unparseable) - not launching this cycle"
    fi

    # Reclaim the dead two thirds of every closed checkpoint: 526 MB of Adam state against a
    # 263 MB adapter, and only the NEWEST checkpoint's state is ever read again (by --resume
    # auto). Safe against the live run for the same reason -- older checkpoint directories are
    # closed and immutable, and the pruner never touches the newest. Adapters are all kept: they
    # are what generation scoring reads, and eval loss has anti-selected checkpoints on this
    # project before, so a loss-ranked prune would discard the ones worth generating from.
    freed=$(ssh -n $SSHO shaharh_quris_ai@"$IP" "
      cd ~/covf_v6 && source ~/miniconda3/etc/profile.d/conda.sh && conda activate quris &&
      python prune_checkpoints.py /mnt/covfout/v8_runs/$RUN --stale-optimizer --apply 2>/dev/null \
        | grep -oE 'freed [0-9.]+[BKMGT]' | tail -1" 2>/dev/null)
    case "$freed" in ''|'freed 0.0B') : ;; *) say "$N/$RUN: pruned stale optimizer state, $freed" ;; esac
  done
  sleep 300
done
