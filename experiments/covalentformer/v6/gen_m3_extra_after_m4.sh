#!/usr/bin/env bash
# The two benchmarks M3 never generated, queued behind M4 so the GPU is never shared.
#
# WHY M3 IS MISSING THEM. M3's chain ran the version of chain_lit_train.sh that scores only the
# 202-prompt literature eval and its pocket swap. The version that also generates the 262-pair
# crystal benchmark and M2's held-out test papers was deliberately held back while M3 was still
# executing the old one -- bash reads a script incrementally, so overwriting it mid-run makes the
# running shell resume at a byte offset pointing into different text. M4 got the new chain; M3
# needs these two runs after the fact, on the SAME prompt files, or the two arms cannot be put in
# one table.
#
#   nohup bash gen_m3_extra_after_m4.sh > ~/covf_v6/m3_extra.log 2>&1 < /dev/null & disown
set -u
cd ~/covf_v6 || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate quris
L=~/covf_v6/m3_extra.log
A=~/covf_v6/sft_runs/M3_w4_v15/adapter_best
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> $L; }

say "waiting for M4's chain to finish before touching the GPU"
while [ ! -f ~/M4_m3_then_m2.DONE ]; do
  if ! pgrep -f "[t]rain_sft|[g]en_from_prompts|[c]hain_lit_train" > /dev/null; then
    sleep 120
    if [ ! -f ~/M4_m3_then_m2.DONE ] && ! pgrep -f "[t]rain_sft|[g]en_from_prompts|[c]hain_lit_train" > /dev/null; then
      say "M4 chain gone and no sentinel -- it died. Generating M3's two benchmarks anyway, "\
"since they only need M3's adapter and the GPU is now free."
      break
    fi
  fi
  sleep 60
done

run(){
  [ -f $2 ] || { say "$2 absent -- skipping $1"; return; }
  python gen_from_prompts.py --model chemdfm --adapter $A \
      --prompts $2 --out ~/covf_v6/gens_${1}.jsonl --max-new 256 --resume >> $L 2>&1 \
    && say "$1 done ($(wc -l < ~/covf_v6/gens_${1}.jsonl) rows)" || say "$1 FAILED"
}
run M3_w4_v15_on262  eval262.jsonl
run M3_w4_v15_testM2 testset_M2.jsonl
say "=== M3 extras done ==="
touch ~/M3_EXTRA.DONE
