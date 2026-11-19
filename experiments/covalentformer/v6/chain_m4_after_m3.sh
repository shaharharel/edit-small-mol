#!/usr/bin/env bash
# M4 starts the minute M3 stops. One machine, no idle hour in between.
#
# M4 IS NOT A THIRD CORPUS. It is M3's own adapter, fine-tuned again on M2's data -- the machine
# labels first, then the papers' own rationales on top -- so it needs M3's best checkpoint to
# exist before it can begin, and it is the one arm in the programme that cannot be launched in
# parallel with the others. Hence a watcher rather than a queue: the chain writes ~/<NAME>.DONE
# as its last act, and that file is the only reliable signal that generation finished too.
#
#   nohup bash chain_m4_after_m3.sh > ~/covf_v6/m4_watch.log 2>&1 < /dev/null & disown
#
# WHY THE SCRIPT IS SWAPPED IN HERE. bash reads a script incrementally, so overwriting
# chain_lit_train.sh while the M3 chain is still executing it makes the running shell resume at a
# byte offset that now points into different text. The new version with --init-adapter therefore
# sits beside it as chain_lit_train_next.sh and is moved into place only after M3's chain has
# exited.
set -u
cd ~/covf_v6 || exit 1
M3=M3_w4_v15
M4=M4_m3_then_m2
L=~/covf_v6/m4_watch.log
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> $L; }

say "waiting for ~/${M3}.DONE"
while [ ! -f ~/${M3}.DONE ]; do
  # A PREEMPTION MUST NOT BE READ AS COMPLETION. If training is gone and the sentinel is not
  # there, the chain died -- say so and stop rather than starting M4 from a half-trained adapter.
  if ! pgrep -f "[t]rain_sft|[g]en_from_prompts|[c]hain_lit_train" > /dev/null; then
    sleep 120
    if [ ! -f ~/${M3}.DONE ] && ! pgrep -f "[t]rain_sft|[g]en_from_prompts|[c]hain_lit_train" > /dev/null; then
      say "M3 chain is NOT running and ${M3}.DONE is absent -- it died. NOT starting M4."
      exit 1
    fi
  fi
  sleep 60
done
say "${M3}.DONE seen"

BEST=~/covf_v6/sft_runs/${M3}/adapter_best
if [ ! -f $BEST/adapter_model.safetensors ]; then
  say "no adapter at $BEST -- M3 did not produce a best checkpoint. NOT starting M4."
  exit 1
fi
cp chain_lit_train_next.sh chain_lit_train.sh
say "starting $M4 from $BEST on sft_out_M2f"
bash chain_lit_train.sh $M4 ~/covf_v6/sft_out_M2f 10 $BEST
say "=== $M4 chain returned $? ==="
