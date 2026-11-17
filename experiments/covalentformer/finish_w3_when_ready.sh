#!/usr/bin/env bash
# Close the W3 loop: wait for the box's chain, pull the generations, score them.
#
# Without this the chain would end with a jsonl sitting on a machine that is about to be
# stopped, which is the same as not having run it. The scorer itself was validated against
# synthetic generations before any GPU time was spent (planted late members, planted inputs,
# planted decoys, planted early siblings -- all four tiers fire correctly), so the only thing
# left to find out here is what the model actually did.
#
# Deliberately does NOT stop the box: stop_a100_when_idle.sh owns that, and two things racing
# to stop one instance is how you get a confusing failure instead of a stopped machine.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ZONE=us-central1-a
BOX=ai-gpu-a100
REMOTE=/home/shaharh_quris_ai/w3
LOG=data/tier4_scored/sec7_145_progress.log
PY=/opt/miniconda3/envs/quris/bin/python
DEADLINE=$(( $(date +%s) + 22*3600 ))
say() { echo "$(date -u +'%F %H:%M:%S') | [w3finish] $*" | tee -a "$LOG"; }

say "waiting for $REMOTE/W3_CHAIN.DONE"
while :; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { say "22h deadline, giving up on W3 generation"; exit 1; }
  st=$(gcloud compute instances describe "$BOX" --zone "$ZONE" --format='value(status)' 2>/dev/null)
  if [ "${st:-}" = "TERMINATED" ]; then
    # the box went away; if it got far enough the file may already be here
    [ -f experiments/covalentformer/v6/retrospective_gens.jsonl ] && break
    say "box TERMINATED before generations were pulled -- W3 generation did not finish"
    exit 1
  fi
  if gcloud compute ssh "$BOX" --zone "$ZONE" \
       --command "test -f $REMOTE/W3_CHAIN.DONE" 2>/dev/null; then
    say "chain marker present"
    break
  fi
  sleep 300
done

# pull whatever the chain produced, including the logs, so a failure is diagnosable later
for f in retrospective_gens.jsonl train_blind.log gen_retro.log w3_chain.log; do
  gcloud compute scp "$BOX":"$REMOTE/$f" experiments/covalentformer/v6/ --zone "$ZONE" \
    >>data/tier4_scored/sec7_w3_pull.log 2>&1 && say "pulled $f" || say "no $f"
done

G=experiments/covalentformer/v6/retrospective_gens.jsonl
if [ ! -s "$G" ]; then
  say "no generations -- training or sampling failed; see train_blind.log / gen_retro.log"
  exit 1
fi
say "scoring $(wc -l <"$G") prompts"
$PY experiments/covalentformer/score_retrospective_series.py \
    --gens "$G" \
    --out results/paper_evaluation/sec7_retrospective_hits.json \
    >data/tier4_scored/sec7_w3_score.log 2>&1 \
  && say "W3 SCORED -> results/paper_evaluation/sec7_retrospective_hits.json" \
  || say "scoring FAILED (see sec7_w3_score.log)"

# the headline lines, so the progress log alone tells you the answer
grep -E "EXACT_LATE|shot-matched|model -|sweep" data/tier4_scored/sec7_w3_score.log \
  2>/dev/null | head -20 | tee -a "$LOG"
say "W3 done"
