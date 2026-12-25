#!/bin/bash
# Run this machine's bench steps in order, as ONE unit the watchdog can resurrect.
#
# WHY A CHAIN. The watchdog relaunches whatever BENCH_SENTINEL names. With the control job and the
# big generation in two separate tmux sessions, a preemption killed both but only the sentinel's
# job came back -- the big run stayed parked on its "waiting for the GPU" loop forever. Naming the
# chain in the sentinel means one restart brings back whichever step was in flight.
#
# EVERY STEP MUST BE RESUMABLE, because a restart re-runs the chain from the top: gen_from_prompts
# --resume skips prompts already on disk, so a completed step costs seconds to re-verify and a
# half-finished one continues where it stopped. The sentinel is rewritten before each step and
# removed only at the very end, so protection never lapses mid-chain.
set -u
WHICH=$1
S=~/covf_v6/BENCH_SENTINEL
LOG=/mnt/covfout/v8_bench/chain_$WHICH.log
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }

case "$WHICH" in
  A)
    say "=== chain A: cross-family control, then M_oracle x64 ==="
    echo "chain_bench.sh A" > $S
    bash ~/covf_v6/fam_eval.sh >> /mnt/covfout/v8_bench/fam_eval.log 2>&1
    say "control done (exit $?)"
    echo "chain_bench.sh A" > $S
    bash ~/covf_v6/bigrun.sh M_oracle64 /mnt/covfout/adapters/v8bM_ck1200 \
      /mnt/covfout/v8_bench/prompts/M_oracle.jsonl 8 8
    say "big run done (exit $?)"
    ;;
  B)
    say "=== chain B: ck1500 replication, then R_dmix x64 ==="
    echo "chain_bench.sh B" > $S
    bash ~/covf_v6/dmix15_eval.sh >> /mnt/covfout/v8_bench/dmix15_eval.log 2>&1
    say "replication done (exit $?)"
    echo "chain_bench.sh B" > $S
    bash ~/covf_v6/bigrun.sh R_dmix64 /mnt/covfout/adapters/v8bR_dmix_ck600 \
      /mnt/covfout/v8_bench/prompts/R.jsonl 8 8
    say "big run done (exit $?)"
    ;;
  *) say "unknown chain '$WHICH'"; exit 1 ;;
esac
rm -f $S
say "chain complete, sentinel cleared"
