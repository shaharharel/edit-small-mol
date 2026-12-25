#!/usr/bin/env bash
# Supervise the sarlitA ChemDFM run across SPOT preemptions, then evaluate.
#
# ai-gpu-a100 is a SPOT instance with automaticRestart=false, so a preemption both kills the run
# AND leaves the VM stopped -- the first attempt died two minutes in. train_sft.py was written for
# this (`save_strategy="epoch"` + `--resume auto`), but nothing was driving the restart, so the
# designed recovery never fired. This loop is that driver: bring the VM back, resume from the last
# completed epoch, repeat until the adapter exists, then run the eval on the frozen benchmark.
#
# Deliberately NOT converting the instance to on-demand. An epoch is ~7 minutes, so a preemption
# costs at most that much work, and the run is ~70 minutes -- paying ~3.5x the hourly rate to avoid
# re-doing seven minutes is the wrong trade. If preemptions become frequent enough to stall it,
# that shows up as a rising attempt count here and is a decision to take then, with evidence.
set -u

ZONE=us-central1-a
VM=ai-gpu-a100
# Quoted so the tilde reaches the REMOTE shell. Unquoted, the local shell expanded it to
# /Users/shaharharel/... and every launch cd'd into a path that does not exist on the VM,
# printed "started", and ran nothing -- the supervisor looked alive for two hours while idle.
PY='~/miniconda3/envs/quris/bin/python'
V6='~/edit-small-mol/experiments/covalentformer/v6'
RUN=sft_runs/chemdfm_pocket_sarlitA
MAXTRY=${MAXTRY:-12}

ssh_do() { gcloud compute ssh "$VM" --zone "$ZONE" --command "$1" 2>&1 | grep -v 'xattr\|^Warning'; }

ensure_up() {
    local st
    st=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format='value(status)' 2>/dev/null)
    if [ "$st" != RUNNING ]; then
        echo "[$(date +%H:%M:%S)] VM is $st -- starting"
        gcloud compute instances start "$VM" --zone "$ZONE" >/dev/null 2>&1
        # SSH comes up well after the API reports RUNNING; poll rather than guess a sleep.
        for _ in $(seq 1 40); do
            ssh_do true >/dev/null 2>&1 && break
            sleep 15
        done
    fi
}

for try in $(seq 1 "$MAXTRY"); do
    ensure_up
    if ssh_do "test -f $V6/$RUN/adapter/adapter_model.safetensors && echo YES" | grep -q YES; then
        echo "[$(date +%H:%M:%S)] adapter present -- training complete after $((try-1)) restart(s)"
        break
    fi
    # Attach to a run that is already going rather than starting a rival one. Two ChemDFM-14B
    # processes would not merely waste the GPU, they would write the same checkpoint directory.
    if ssh_do "pgrep -f 'train_sft.py.*sarlitA' >/dev/null && echo ALIVE" | grep -q ALIVE; then
        echo "[$(date +%H:%M:%S)] attempt $try: training already running -- attaching"
    else
    echo "[$(date +%H:%M:%S)] attempt $try: launching/resuming training"
    # `nohup ... &` alone is NOT enough here. The first attempt died 22 minutes in with no
    # traceback -- the log stops mid progress-bar, which is a kill, not a crash -- and gcloud's
    # SSH channel closing is the only thing that fits. nohup blocks SIGHUP to the process but the
    # child still shares the session's process group and keeps the channel's stdin, so a teardown
    # can still reach it. setsid puts it in a session of its own and </dev/null detaches stdin,
    # which is what actually makes it survive the SSH exit.
    ssh_do "cd $V6 && setsid nohup $PY train_sft.py --model chemdfm --arm pocket --seed 0 \
        --data-dir sft_out_sarlitA --max-length 2560 --resume auto --out $RUN \
        </dev/null >> ~/train_sarlitA.log 2>&1 & echo started"
    sleep 90    # let it get past model load before the first liveness poll
    # Assert the launch actually produced a process. Without this the loop treats "the SSH call
    # returned" as "training is running", which is how a tilde expanded on the wrong host burned
    # two hours of idle A100: every attempt cd'd into a missing path, echoed "started", ran nothing,
    # and the watcher kept polling a process that had never existed.
    if ! ssh_do "pgrep -f 'train_sft.py.*sarlitA' >/dev/null && echo ALIVE" | grep -q ALIVE; then
        echo "[$(date +%H:%M:%S)] LAUNCH PRODUCED NO PROCESS -- aborting instead of polling a ghost"
        ssh_do "tail -5 ~/train_sarlitA.log"
        exit 2
    fi
    fi
    # Wait for the process to end (completion) or for SSH/VM to vanish (preemption). A failed SSH
    # is NOT evidence the process stopped, which is how the first watcher reported a false finish,
    # so the VM status is what breaks the wait.
    while :; do
        sleep 60
        st=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format='value(status)' 2>/dev/null)
        [ "$st" != RUNNING ] && { echo "[$(date +%H:%M:%S)] PREEMPTED (status=$st)"; break; }
        out=$(ssh_do "pgrep -f 'train_sft.py.*sarlitA' >/dev/null && echo RUN || echo DONE")
        case "$out" in
            *DONE*) echo "[$(date +%H:%M:%S)] process ended"; break ;;
            *RUN*)  ssh_do "tail -c 200 ~/train_sarlitA.log | tr '\r' '\n' | tail -1" ;;
        esac
    done
done

ensure_up
if ! ssh_do "test -f $V6/$RUN/adapter/adapter_model.safetensors && echo YES" | grep -q YES; then
    echo "TRAINING DID NOT PRODUCE AN ADAPTER after $MAXTRY attempts -- stopping before eval"
    ssh_do "tail -25 ~/train_sarlitA.log"
    exit 1
fi

echo "[$(date +%H:%M:%S)] === EVAL on the frozen 262-pair benchmark ==="
ssh_do "cd $V6 && $PY eval_sft.py --model chemdfm --arm pocket --adapter $RUN/adapter \
    --data-dir sft_out_sarlitA --split val --max-length 2560 \
    --out ${RUN}/eval 2>&1 | tail -40"
